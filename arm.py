"""Safe local controller & primitives for SO-ARM101 follower arm (LeRobot 0.7).

Safety boundaries enforced locally (never delegated to VLM):
1. Pre-syncs Goal_Position = Present_Position BEFORE enabling torque (prevents power-on snap).
2. Enforces calibrated joint limits with margin + cable-safe wrist_roll limits (default +/-95 deg).
3. Speed-limited 30 Hz cosine-eased interpolation + contact-guarded gravity-sag settling.
4. Multi-link tilted tabletop floor check (TCP, wrist_flex, elbow_flex) before executing waypoints.
5. Overhead ArUco pinhole parallax correction + single-moving-jaw asymmetric offset compensation.
6. Firm hold (`actual - 10%`), calibrated empty-jaw grasp classification, and post-lift slip check.
7. Phase 4 close-range wrist-camera local Jacobian visual servoing (`center_on_wrist`) + `grab_here`.
8. Single-process lock on serial access.

CLI utilities:
    python arm.py --diagnose       # 100% read-only health + joint degrees + FK TCP (no torque!)
    python arm.py --set-home       # Read-only save current pose as Home in config.json
    python arm.py --go-home        # Smoothly move to saved Home pose
    python arm.py --test-nudge     # Gentle +8 deg -> 0 deg wrist_roll & gripper smoke test
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from kinematics import ARM_JOINTS, SO101Kinematics, TablePinholeModel

HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "config.json"
CALIB_TABLE_FILE = HERE / "table_calibration.local.json"

ALL_JOINTS = ARM_JOINTS + ["gripper"]
DEFAULT_PORT = "/dev/ttyACM0"
DEFAULT_ROBOT_ID = "so101_f"

# Conservative defaults for safe tabletop work (overridable via config.json)
LIMIT_MARGIN_DEG = 3.0
DEFAULT_WRIST_ROLL_LIMITS = (-95.0, 95.0)  # protects wrist camera cable from twisting
JOINT_SPEED_DEG_S = 35.0
CART_SPEED_M_S = 0.055
MIN_MOVE_S = 0.8
CONTROL_HZ = 30
FLOOR_MARGIN_M = 0.002       # TCP stays at least 2 mm above fitted table plane
WRIST_FLOOR_MARGIN_M = 0.015 # wrist_flex stays at least 15 mm above table
ELBOW_FLOOR_MARGIN_M = 0.020 # elbow_flex stays at least 20 mm above table
CONTACT_GUARD_Z_M = 0.003    # skip downward sag push if present TCP is >3 mm above goal (contact!)
HOVER_M = 0.068              # approach hover height above table
SAFE_TRANSIT_LOW_Z_M = 0.038 # lift to HOVER_M first if starting below this height & moving >3 cm
OPEN_PCT = 55.0              # default release/general open % (avoids >60% rotary tip Z-lift!)
GRASP_EMPTY_MARGIN_PCT = 3.5 # gripper % above calibrated empty-closed reading -> object held
HOLD_SQUEEZE_PCT = 10.0      # firm hold under LeRobot's soft P=16 / Max_Torque=500 gripper config
CONTACT_LAG_PCT = 6.0        # encoder lag + stall threshold detecting symmetric contact mid-close
GRIPPER_SETTLE_S = 0.45      # allow STS3215 gripper to finish closing before reading aperture
DEFAULT_WRIST_JAW_MASK_Y_FRAC = 0.64  # bottom 36% of wrist view contains jaws (excluded from tracking)
MAX_TILT_DEG = 30.0
MARKER_COLORS = (
    ("blue", (90, 110, 120), (118, 255, 255)),
    ("yellow", (18, 90, 120), (40, 255, 255)),
)
# ArUco DICT_4X4_50 corner indices pointing inward to the 190x110 mm workspace rectangle:
# ID 0 (TL) -> BR(2), ID 1 (TR) -> BL(3), ID 2 (BR) -> TL(0), ID 3 (BL) -> TR(1)
ARUCO_INNER_CORNER_IDX = {0: 2, 1: 3, 2: 0, 3: 1}


def load_config() -> dict[str, Any]:
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
    return {
        "port": DEFAULT_PORT,
        "robot_id": DEFAULT_ROBOT_ID,
        "bridge_url": "http://127.0.0.1:8765",
        "wrist_roll_limits_deg": list(DEFAULT_WRIST_ROLL_LIMITS),
    }


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    cfg = load_config()
    cfg.update(updates)
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cfg


def load_table_calibration() -> dict[str, Any] | None:
    if not CALIB_TABLE_FILE.exists():
        return None
    t = json.loads(CALIB_TABLE_FILE.read_text(encoding="utf-8"))
    t["H"] = np.array(t["H"], dtype=float)
    return t


def save_table_calibration(table: dict[str, Any]) -> None:
    payload = dict(table)
    if isinstance(payload.get("H"), np.ndarray):
        payload["H"] = payload["H"].tolist()
    CALIB_TABLE_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _build_raw_bus(port: str):
    from lerobot.motors import Motor, MotorNormMode, SerialMotorsBus

    return SerialMotorsBus(
        port=port,
        motors={j: Motor(i + 1, "sts3215", MotorNormMode.DEGREES) for i, j in enumerate(ALL_JOINTS)},
    )


@contextmanager
def serial_access(port: str):
    """Share one nonblocking serial ownership lock across the WSL command-line tools."""
    import fcntl

    key = hashlib.sha256(str(Path(port).resolve()).encode()).hexdigest()[:16]
    lock_path = Path(tempfile.gettempdir()) / f"so101-{key}.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Serial port {port} is in use by another robot_arm process.") from exc
        yield


def _sync_goals_to_present(bus) -> None:
    present = bus.sync_read("Present_Position", normalize=False)
    bus.sync_write("Goal_Position", present, normalize=False)
    if bus.sync_read("Goal_Position", normalize=False) != present:
        raise RuntimeError("Goal_Position readback differs from Present_Position. Torque stays disabled.")


def _configure_follower_without_torque(robot) -> None:
    # LeRobot's configure() enables torque on exit, before we can sync the final pose.
    bus = robot.bus
    bus.disable_torque()
    bus.configure_motors()
    for motor in bus.motors:
        bus.set_operating_mode("position", motor)
        bus.write("P_Coefficient", motor, robot.config.position_p_coefficient)
        bus.write("I_Coefficient", motor, robot.config.position_i_coefficient)
        bus.write("D_Coefficient", motor, robot.config.position_d_coefficient)
    bus.write("Max_Torque_Limit", "gripper", 500)
    bus.write("Protection_Current", "gripper", 250)
    bus.write("Overload_Torque", "gripper", 25)


@contextmanager
def raw_bus_session(port: str):
    bus = _build_raw_bus(port)
    bus.connect(handshake=False)
    try:
        yield bus
    finally:
        bus.disconnect(disable_torque=False)


def read_only_diagnose(port: str = DEFAULT_PORT, robot_id: str = DEFAULT_ROBOT_ID) -> dict[str, Any]:
    with serial_access(port):
        return _read_only_diagnose(port, robot_id)


def _read_only_diagnose(port: str, robot_id: str) -> dict[str, Any]:
    """100% read-only health check & calibrated pose read (never enables torque, moves nothing)."""
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    kin = SO101Kinematics()
    robot = SO101Follower(
        SO101FollowerConfig(
            port=port,
            id=robot_id,
            cameras={},
            use_degrees=True,
            disable_torque_on_disconnect=False,
        )
    )
    robot.bus.connect(handshake=False)
    try:
        regs = (
            "Present_Position",
            "Goal_Position",
            "Present_Voltage",
            "Present_Temperature",
            "Present_Load",
            "Torque_Enable",
            "Min_Position_Limit",
            "Max_Position_Limit",
        )
        motors: dict[str, dict[str, Any]] = {}
        for j in ALL_JOINTS:
            row: dict[str, Any] = {}
            for r in regs:
                try:
                    row[r] = int(robot.bus.read(r, j, normalize=False))
                except Exception as e:
                    row[r] = f"err:{type(e).__name__}"
            motors[j] = row

        calibrated = bool(robot.calibration)
        pose_deg: dict[str, float] | None = None
        tcp_cm: list[float] | None = None
        tilt_deg: float | None = None
        if calibrated:
            robot.bus.calibration = robot.calibration
            obs = robot.bus.sync_read("Present_Position", normalize=True)
            pose_deg = {j: round(float(obs[j]), 2) for j in ALL_JOINTS}
            q_vec = np.array([float(obs[j]) for j in ARM_JOINTS], dtype=float)
            tcp_cm = [round(float(v) * 100.0, 2) for v in kin.tcp(q_vec)]
            tilt_deg = round(kin.tilt_from_down_deg(q_vec), 1)

        return {
            "port": port,
            "robot_id": robot_id,
            "calibrated_file_found": calibrated,
            "pose_deg": pose_deg,
            "tcp_cm": tcp_cm,
            "tilt_from_down_deg": tilt_deg,
            "motors": motors,
        }
    finally:
        robot.bus.disconnect(disable_torque=False)


class SO101Arm:
    """Single-owner safe execution controller for SO-ARM101."""

    def __init__(
        self,
        port: str | None = None,
        robot_id: str | None = None,
        disable_torque_on_disconnect: bool = False,
        position_p_coefficient: int | None = None,
    ) -> None:
        self.cfg = load_config()
        self.port = port or self.cfg.get("port", DEFAULT_PORT)
        self.robot_id = robot_id or self.cfg.get("robot_id", DEFAULT_ROBOT_ID)
        self.disable_torque_on_disconnect = disable_torque_on_disconnect
        self.position_p_coefficient = position_p_coefficient
        self.kin = SO101Kinematics()
        self._lock = threading.Lock()
        self._connection: ExitStack | None = None
        self._robot: Any = None
        self._gripper_goal: float | None = None
        self._held = False
        self._limits: dict[str, tuple[float, float]] = {}
        self._home: dict[str, float] | None = None
        self._table: dict[str, Any] | None = load_table_calibration()
        self._H_now: np.ndarray | None = None
        self._pinhole: TablePinholeModel | None = None
        self._active_jaw_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._active_pre_open_pct: float | None = None
        self._active_object_height_cm: float = 2.0
        self._close_step_dt: float = 0.075
        self._limp_mode = False
        self._init_pinhole_from_table()

    def connect(self) -> "SO101Arm":
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        with self._lock:
            if self._robot is not None:
                return self
            with ExitStack() as connection:
                connection.enter_context(serial_access(self.port))
                fcfg_kw: dict[str, Any] = dict(
                    port=self.port,
                    id=self.robot_id,
                    cameras={},
                    use_degrees=True,
                    disable_torque_on_disconnect=self.disable_torque_on_disconnect,
                )
                if self.position_p_coefficient is not None:
                    fcfg_kw["position_p_coefficient"] = int(self.position_p_coefficient)
                robot = SO101Follower(SO101FollowerConfig(**fcfg_kw))
                robot.bus.connect()
                connection.callback(
                    robot.bus.disconnect, disable_torque=self.disable_torque_on_disconnect
                )
                if not robot.is_calibrated:
                    raise RuntimeError(
                        f"Robot '{self.robot_id}' is not calibrated. Run lerobot-calibrate first."
                    )
                self._robot = robot
                try:
                    self._build_limits()
                    self.reload_table()
                    _configure_follower_without_torque(robot)
                    pose = self._read_pose()
                    self._home = dict(self.cfg.get("home") or pose)
                    self._gripper_goal = pose["gripper"]
                    _sync_goals_to_present(robot.bus)
                    robot.bus.enable_torque()
                except BaseException:
                    self._robot = None
                    raise
                self._connection = connection.pop_all()
                self._limp_mode = False
                self._held = False
                self._active_pre_open_pct = None
            return self

    def disconnect(self) -> None:
        with self._lock:
            if self._connection is not None:
                connection, self._connection = self._connection, None
                self._robot = None
                self._limp_mode = False
                connection.close()

    def __enter__(self) -> "SO101Arm":
        return self.connect()

    def __exit__(self, *exc: object) -> None:
        self.disconnect()

    def _build_limits(self) -> None:
        limits: dict[str, tuple[float, float]] = {}
        for j in ARM_JOINTS:
            if j == "wrist_roll":
                lo, hi = self.cfg.get("wrist_roll_limits_deg", DEFAULT_WRIST_ROLL_LIMITS)
                limits[j] = (float(lo), float(hi))
                continue
            c = self._robot.calibration[j]
            half = (c.range_max - c.range_min) / 2.0 * 360.0 / 4095.0
            limits[j] = (-half + LIMIT_MARGIN_DEG, half - LIMIT_MARGIN_DEG)
        limits["gripper"] = (0.0, 100.0)
        self._limits = limits

    def _ik_limits(self) -> list[tuple[float, float]]:
        return [self._limits[j] for j in ARM_JOINTS]

    def _clamp(self, joint: str, val: float) -> float:
        if not math.isfinite(val):
            raise ValueError(f"Non-finite target for {joint}.")
        lo, hi = self._limits[joint]
        return float(min(max(val, lo), hi))

    def _read_pose(self) -> dict[str, float]:
        obs = self._robot.get_observation()
        return {j: float(obs[f"{j}.pos"]) for j in ALL_JOINTS}

    def _send(self, pose: dict[str, float]) -> None:
        act = {f"{j}.pos": float(pose[j]) for j in ALL_JOINTS}
        self._robot.send_action(act)
        self._gripper_goal = pose["gripper"]

    def _current_gripper_goal(self, pose: dict[str, float]) -> float:
        return pose["gripper"] if self._gripper_goal is None else self._gripper_goal

    @staticmethod
    def _arm_vec(pose: dict[str, float]) -> np.ndarray:
        return np.array([pose[j] for j in ARM_JOINTS], dtype=float)

    def _gripper_span_deg(self) -> float:
        """Physical angular travel of the moving jaw (deg) from calibrated gripper range."""
        if self._robot is not None and "gripper" in getattr(self._robot, "calibration", {}):
            c = self._robot.calibration["gripper"]
            span = (c.range_max - c.range_min) * 360.0 / 4095.0
        else:
            span = float(self.cfg.get("gripper_span_deg", 115.0))
        if not 0.0 < span < 360.0:
            raise ValueError("Invalid calibrated gripper angular span.")
        return span

    def _jaw_offset_vec(
        self,
        aperture_pct: float,
        jaw_offset_x_m: float | None = None,
    ) -> tuple[float, float, float]:
        """Symmetric open-jaw capture center offset in gripper_link local coords (+x toward moving jaw).

        The nominal rotary jaw midpoint uses the calibrated aperture span.
        """
        if jaw_offset_x_m is not None:
            return (float(jaw_offset_x_m), 0.0, 0.0)
        if "jaw_offset_x_m" in self.cfg and float(self.cfg["jaw_offset_x_m"]) <= 0.0:
            return (0.0, 0.0, 0.0)
        mid_x = self.kin.jaw_kinematics(aperture_pct, span_deg=self._gripper_span_deg())["mid_x_m"]
        return (mid_x, 0.0, 0.0)

    def _recommended_grasp_height_m(self, object_height_cm: float, pre_open_pct: float) -> float:
        """Deep-pocket arc-safe grasp height above table (m).

        Short objects (<=3.5 cm) are gripped low (`min_arc_safe_grasp_z`, ~0.75 cm fixed tip so
        moving jaw skims ~2.5 mm above table) to seat inside the jaw pocket below COM; taller
        objects are gripped near ~40% of their height (capped at 3.2 cm).
        """
        min_arc = self.kin.min_arc_safe_grasp_z(pre_open_pct, span_deg=self._gripper_span_deg())
        h_m = max(0.0, float(object_height_cm)) / 100.0
        if h_m <= 0.035:
            return float(min_arc)
        return float(max(min_arc, min(0.032, h_m * 0.40)))

    def _safe_plane_grasp_z(
        self,
        xy: np.ndarray | list[float],
        grasp_h_m: float,
        roll: float,
        jaw_off: tuple[float, float, float],
        pre_open_pct: float,
        seed: np.ndarray,
    ) -> float:
        """Check the modeled full closing arc at the planned grasp pose."""
        grasp_z = self.table_z(xy) + grasp_h_m
        for _ in range(4):
            seed = self._solve_ik(
                [float(xy[0]), float(xy[1]), grasp_z], roll, seed, jaw_offset_m=jaw_off
            )
            clearance = min(self._floor_clearances(seed, 0.0, pre_open_pct).values())
            if clearance >= 0.0015:
                return float(grasp_z)
            grasp_z += 0.002 - clearance
        raise RuntimeError("Unable to find a grasp height with clearance for the closing jaws.")

    def _read_gripper_load(self) -> float | None:
        if self._robot is None:
            return None
        try:
            raw = self._robot.bus.read("Present_Load", "gripper", normalize=False)
            return float(raw) if raw is not None else None
        except Exception:
            return None

    def classify_grasp(
        self,
        aperture_pct: float,
        load: float | None = None,
        *,
        goal_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Look for a closing obstruction above both the empty-stop and commanded aperture."""
        empty_pct = float(self.cfg.get("gripper_empty_pct", 0.0))
        margin = float(self.cfg.get("grasp_empty_margin_pct", GRASP_EMPTY_MARGIN_PCT))
        threshold = max(empty_pct, goal_pct) + margin
        ap = float(aperture_pct)
        held = bool(ap > threshold)
        return {
            "held": held,
            "aperture_pct": round(ap, 1),
            "threshold_pct": round(threshold, 1),
            "load": round(float(load), 1) if load is not None else None,
            "reason": "aperture" if held else "closed_on_air",
        }

    # --- Table plane, homography & pinhole parallax helpers ---

    def _init_pinhole_from_table(self) -> None:
        self._pinhole = None
        if not self._table:
            return
        img_size = tuple(self._table.get("image_size", [640, 480]))
        hfov_cfg = self.cfg.get("front_hfov_deg")
        all_c = self._table.get("aruco_all_corners_px")
        if all_c and len(all_c) >= 2:
            try:
                corners_by_id = {int(k): np.asarray(v, dtype=np.float64) for k, v in all_c.items()}
                self._pinhole = TablePinholeModel.from_aruco_corners(
                    corners_by_id, (int(img_size[0]), int(img_size[1])), hfov_deg=hfov_cfg
                )
                return
            except Exception:
                pass
        try:
            self._pinhole = TablePinholeModel.from_homography(
                self._table["H"],
                (int(img_size[0]), int(img_size[1])),
                hfov_deg=float(hfov_cfg if hfov_cfg is not None else 70.0),
            )
        except Exception:
            self._pinhole = None

    def reload_table(self) -> dict[str, Any] | None:
        self._table = load_table_calibration()
        self._H_now = None
        self._init_pinhole_from_table()
        return self._table

    def table_z(self, xy: np.ndarray | list[float]) -> float:
        """Fitted tilted plane height z = a + b*x + c*y at table point (x, y) metres."""
        if not self._table:
            return -1.0
        if "plane_abc" in self._table:
            a, b, c = self._table["plane_abc"]
            return float(a + b * xy[0] + c * xy[1])
        pts = self._table.get("points") or []
        if len(pts) >= 3:
            p = np.array([pt["xyz"] for pt in pts], dtype=float)
            a_mat = np.column_stack([np.ones(len(p)), p[:, 0], p[:, 1]])
            a, b, c = np.linalg.lstsq(a_mat, p[:, 2], rcond=None)[0]
            return float(a + b * float(xy[0]) + c * float(xy[1]))
        return float(self._table["table_z"])

    def pixel_to_xy(self, u: float, v: float, *, height_m: float = 0.0) -> np.ndarray:
        """Map front-camera pixel (u, v) to table XY (metres), optionally correcting overhead parallax."""
        if not self._table:
            raise RuntimeError("Table not calibrated yet. Run calibrate.py first.")
        uu, vv = float(u), float(v)
        if height_m > 0.0 and self._pinhole is not None:
            uu, vv = self._pinhole.parallax_correct_pixel(uu, vv, float(height_m))
        H = self._H_now if self._H_now is not None else self._table["H"]
        p = H @ np.array([uu, vv, 1.0], dtype=float)
        return p[:2] / p[2]

    @staticmethod
    def detect_tape_markers(img_bgr: np.ndarray) -> list[tuple[str, float, float]]:
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        found: list[tuple[str, float, float]] = []
        kernel = np.ones((3, 3), np.uint8)
        for color, lo, hi in MARKER_COLORS:
            mask = cv2.morphologyEx(cv2.inRange(hsv, lo, hi), cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                area = cv2.contourArea(c)
                if 120 < area < 35000:
                    m = cv2.moments(c)
                    if m["m00"] > 0:
                        found.append((color, m["m10"] / m["m00"], m["m01"] / m["m00"]))
        return found

    @staticmethod
    def detect_aruco_all_corners(img_bgr: np.ndarray) -> dict[int, np.ndarray]:
        """Detect ArUco IDs 0..3 (DICT_4X4_50) and return all 4 sub-pixel corners (4x2) per marker."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        detector = cv2.aruco.ArucoDetector(aruco_dict, params)
        corners, ids, _ = detector.detectMarkers(gray)
        out: dict[int, np.ndarray] = {}
        if ids is None:
            return out
        for c, mid_val in zip(corners, ids.ravel()):
            mid = int(mid_val)
            if mid in ARUCO_INNER_CORNER_IDX:
                out[mid] = np.asarray(c[0], dtype=np.float64).reshape(4, 2)
        return out

    @staticmethod
    def detect_aruco_corners(img_bgr: np.ndarray) -> dict[int, tuple[float, float]]:
        """Detect ArUco IDs 0..3 (DICT_4X4_50) and return exact inner workspace vertex (u, v)."""
        all_c = SO101Arm.detect_aruco_all_corners(img_bgr)
        return {
            mid: (float(pts[ARUCO_INNER_CORNER_IDX[mid]][0]), float(pts[ARUCO_INNER_CORNER_IDX[mid]][1]))
            for mid, pts in all_c.items()
        }

    def refresh_camera_shift(self, front_img_bgr: np.ndarray) -> dict[str, Any]:
        """Re-anchor homography & update live pinhole parallax model from overhead frame."""
        if not self._table or front_img_bgr is None:
            return {"mode": "fixed"}

        h_img, w_img = front_img_bgr.shape[:2]
        if self._table.get("image_size") and [w_img, h_img] != list(self._table["image_size"]):
            raise RuntimeError("Front image resolution differs from the table calibration.")
        all_aruco = self.detect_aruco_all_corners(front_img_bgr)

        # 1. Preferred: ArUco 4-corner mat re-anchor (sub-pixel, lighting-invariant)
        ref_aruco = self._table.get("aruco_px")
        if ref_aruco and len(ref_aruco) >= 4:
            cur = {
                mid: (float(pts[ARUCO_INNER_CORNER_IDX[mid]][0]), float(pts[ARUCO_INNER_CORNER_IDX[mid]][1]))
                for mid, pts in all_aruco.items()
            }
            pairs = []
            for mid_str, (rx, ry) in ref_aruco.items():
                mid = int(mid_str)
                if mid in cur:
                    pairs.append(((float(rx), float(ry)), cur[mid]))
            info: dict[str, Any] = {}
            if len(pairs) >= 4:
                src = np.float32([p[1] for p in pairs]).reshape(-1, 1, 2)
                dst = np.float32([p[0] for p in pairs]).reshape(-1, 1, 2)
                T, _ = cv2.findHomography(src, dst, 0)
                shift = float(np.max(np.linalg.norm(src.reshape(-1, 2) - dst.reshape(-1, 2), axis=1)))
                if T is not None and shift > 1.0:
                    H = self._table["H"] @ T
                    hfov = self._pinhole.hfov_deg if self._pinhole else self.cfg.get("front_hfov_deg")
                    self._pinhole = TablePinholeModel.from_aruco_corners(
                        all_aruco, (w_img, h_img), hfov_deg=hfov
                    )
                    self._H_now = H
                elif T is not None and self._H_now is not None:
                    self._H_now = None
                    self._init_pinhole_from_table()
                info = {"mode": "aruco_reanchored" if self._H_now is not None else "fixed",
                        "view_shift_px": round(shift, 1)}
            else:
                info = {"mode": "last_reanchor" if self._H_now is not None else "fixed", "aruco_seen": len(pairs)}
            if self._pinhole is not None:
                info["pinhole"] = self._pinhole.summary()
            return info

        # 2. Fallback: colored tape markers
        ref = self._table.get("markers_px")
        if not ref:
            return {"mode": "fixed", **({"pinhole": self._pinhole.summary()} if self._pinhole else {})}
        cur_tape = self.detect_tape_markers(front_img_bgr)
        pairs = []
        for color, rx, ry in ref:
            near = [(float(np.hypot(cx - rx, cy - ry)), cx, cy) for c, cx, cy in cur_tape if c == color]
            near = [n for n in near if n[0] < 40.0]
            if near:
                _, cx, cy = min(near)
                pairs.append(((rx, ry), (cx, cy)))
        if len(pairs) < 4:
            return {"mode": "fixed", "marks_seen": len(pairs)}
        src = np.float32([p[1] for p in pairs]).reshape(-1, 1, 2)
        dst = np.float32([p[0] for p in pairs]).reshape(-1, 1, 2)
        T, _ = cv2.findHomography(src, dst, 0)
        shift = float(np.max(np.linalg.norm(src.reshape(-1, 2) - dst.reshape(-1, 2), axis=1)))
        if T is not None and shift > 1.5:
            H = self._table["H"] @ T
            hfov = self._pinhole.hfov_deg if self._pinhole else float(self.cfg.get("front_hfov_deg", 70.0))
            self._pinhole = TablePinholeModel.from_homography(H, (w_img, h_img), hfov_deg=hfov)
            self._H_now = H
        elif T is not None and self._H_now is not None:
            self._H_now = None
            self._init_pinhole_from_table()
        return {"mode": "tape_reanchored", "view_shift_px": round(shift, 1)}

    # --- Safety checks & smooth motion ---

    def _floor_clearances(self, q_arm: np.ndarray, start_pct: float, end_pct: float) -> dict[str, float]:
        f = self.kin.frames(q_arm)
        clearances = {}
        for label, frame, margin in (
            ("fixed jaw", "gripper_frame_joint", FLOOR_MARGIN_M),
            ("wrist_flex", "wrist_flex", WRIST_FLOOR_MARGIN_M),
            ("elbow_flex", "elbow_flex", ELBOW_FLOOR_MARGIN_M),
        ):
            x, y, z = f[frame][:3, 3]
            clearances[label] = z - self.table_z([x, y]) - margin
        base_z = self.table_z([0.0, 0.0])
        normal = np.array([base_z - self.table_z([1.0, 0.0]), base_z - self.table_z([0.0, 1.0]), 1.0])
        local_normal = f["wrist_roll"][:3, :3].T @ normal
        clearances["moving jaw"] = clearances["fixed jaw"] + self.kin.jaw_arc_min(
            local_normal, start_pct, end_pct, self._gripper_span_deg()
        )
        return clearances

    def _send_path(self, waypoints: list[dict[str, float]], dt: float, *, recover_floor: bool = False) -> None:
        if self._limp_mode:
            raise RuntimeError("Arm is in limp/calibration mode. Re-enable torque first.")
        if self._table is None:
            raise RuntimeError("Table calibration is required for powered motion. Run calibrate.py --table first.")
        pose = self._read_pose()
        q = self._arm_vec(pose)
        periods = []
        measured = pose["gripper"]
        aperture = [measured, self._current_gripper_goal(pose), *(wp["gripper"] for wp in waypoints)]
        lo, hi = min(aperture), max(aperture)
        start = self._floor_clearances(q, measured, measured)
        for wp in waypoints:
            target_q = self._arm_vec(wp)
            delta = float(np.max(np.abs(target_q - q)))
            periods.append(max(dt, delta / JOINT_SPEED_DEG_S))
            steps = max(1, math.ceil(delta))
            for i in range(1, steps + 1):
                sample = q + (i / steps) * (target_q - q)
                for label, clearance in self._floor_clearances(sample, lo, hi).items():
                    # Only an explicit vertical retreat can start below the floor margin.
                    threshold = min(0.0, start[label]) if recover_floor else 0.0
                    if clearance < threshold - 1e-5:
                        raise RuntimeError(f"Motion refused by floor guard: {label} clearance {clearance*1000:.1f} mm")
            q = target_q
        for wp, period in zip(waypoints, periods):
            self._send(wp)
            time.sleep(period)

    def _joint_move(self, goal: dict[str, float], duration_s: float | None = None, settle: bool = True) -> dict[str, float]:
        goal = {j: self._clamp(j, goal[j]) for j in ALL_JOINTS}
        start = self._read_pose()
        start["gripper"] = self._current_gripper_goal(start)
        biggest = max(abs(goal[j] - start[j]) for j in ARM_JOINTS)
        if duration_s is None:
            duration_s = max(MIN_MOVE_S, biggest / JOINT_SPEED_DEG_S)
        else:
            duration_s = max(0.25, float(duration_s))
        steps = max(1, int(duration_s * CONTROL_HZ))
        waypoints = []
        for k in range(1, steps + 1):
            # Cosine easing for smooth acceleration & deceleration
            alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / steps)))
            waypoints.append({j: start[j] + alpha * (goal[j] - start[j]) for j in ALL_JOINTS})
        self._send_path(waypoints, duration_s / steps)
        time.sleep(0.25)

        actual = self._read_pose()
        if settle:
            goal_z = float(self.kin.tcp(self._arm_vec(goal))[2])
            cmd = dict(goal)
            for _ in range(3):
                err = {j: goal[j] - actual[j] for j in ARM_JOINTS}
                if max(abs(v) for v in err.values()) < 0.6:
                    break
                # Contact guard (Ekumen): if TCP stopped >3 mm ABOVE goal, arm likely touched
                # the table or object; skip pushing harder into contact.
                present_z = float(self.kin.tcp(self._arm_vec(actual))[2])
                if present_z - goal_z > CONTACT_GUARD_Z_M:
                    break
                for j in ARM_JOINTS:
                    offset = max(-6.0, min(6.0, (cmd[j] - goal[j]) + err[j]))
                    cmd[j] = self._clamp(j, goal[j] + offset)
                self._send_path([cmd], 0.25)
                time.sleep(0.18)
                actual = self._read_pose()
        return actual

    def _solve_ik(
        self,
        xyz: np.ndarray | list[float],
        roll_deg: float,
        seed: np.ndarray,
        point_down: bool = True,
        max_tilt_deg: float = MAX_TILT_DEG,
        jaw_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        if not np.all(np.isfinite(xyz)) or not np.all(np.isfinite(jaw_offset_m)):
            raise ValueError("Non-finite Cartesian target.")
        q, pos_err, ang_err = self.kin.ik(
            xyz,
            seed,
            roll_deg,
            self._ik_limits(),
            point_down=point_down,
            jaw_offset_m=jaw_offset_m,
        )
        if pos_err > 0.006 or (point_down and ang_err > max_tilt_deg):
            raise RuntimeError(
                f"Target ({xyz[0]*100:.1f}, {xyz[1]*100:.1f}, {xyz[2]*100:.1f}) cm unreachable "
                f"(pos_err={pos_err*100:.1f} cm, tilt={ang_err:.0f} deg)."
            )
        return q

    def _cartesian_move(
        self,
        target_xyz: np.ndarray | list[float],
        roll_deg: float,
        gripper_pct: float,
        point_down: bool = True,
        max_tilt_deg: float = MAX_TILT_DEG,
        jaw_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        settle: bool = True,
        recover_floor: bool = False,
    ) -> dict[str, float]:
        pose = self._read_pose()
        roll_deg = self._clamp("wrist_roll", roll_deg)
        gripper_pct = self._clamp("gripper", gripper_pct)
        q0 = self._arm_vec(pose)
        start_xyz = self.kin.grasp_center(q0, jaw_offset_m)
        target = np.asarray(target_xyz, dtype=float)
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(jaw_offset_m)):
            raise ValueError("Non-finite Cartesian target.")

        dist = float(np.linalg.norm(target - start_xyz))
        n = max(2, int(dist / 0.01) + 1)
        sols: list[np.ndarray] = []
        seed = q0
        for k in range(1, n + 1):
            frac = k / n
            p = start_xyz + frac * (target - start_xyz)
            roll = float(q0[4] + frac * (roll_deg - q0[4]))
            sol, pe, tilt = self.kin.ik(
                p, seed, roll, self._ik_limits(), point_down=point_down,
                iters=40, warm_only=True, jaw_offset_m=jaw_offset_m,
            )
            if pe > 0.006 or (k == n and point_down and tilt > max_tilt_deg):
                raise RuntimeError(f"Cartesian path unreachable at waypoint {k}/{n} ({pe*1000:.1f} mm error).")
            sols.append(sol)
            seed = sol

        duration = max(MIN_MOVE_S, (math.pi / 2.0) * dist / CART_SPEED_M_S)
        steps = max(len(sols), int(duration * CONTROL_HZ))
        g0 = self._current_gripper_goal(pose)
        path: list[dict[str, float]] = []
        for k in range(1, steps + 1):
            alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / steps)))
            s = alpha * len(sols)
            i = min(len(sols) - 1, max(0, int(np.ceil(s)) - 1))
            prev = q0 if i == 0 else sols[i - 1]
            frac = min(1.0, max(0.0, s - i))
            arm_q = prev + frac * (sols[i] - prev)
            wp = {j: float(arm_q[ix]) for ix, j in enumerate(ARM_JOINTS)}
            wp["gripper"] = g0 + alpha * (gripper_pct - g0)
            path.append(wp)
        self._send_path(path, duration / steps, recover_floor=recover_floor)
        return self._joint_move(dict(path[-1]), duration_s=0.35, settle=settle)

    # --- Public primitives ---

    def report(self, pose: dict[str, float] | None = None) -> dict[str, Any]:
        pose = pose or self._read_pose()
        q = self._arm_vec(pose)
        return {
            "pose_deg": {j: round(v, 1) for j, v in pose.items()},
            "tcp_cm": [round(float(v) * 100.0, 2) for v in self.kin.tcp(q)],
            "tilt_from_down_deg": round(self.kin.tilt_from_down_deg(q), 1),
            "table_calibrated": self._table is not None,
        }

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            return self.report()

    def set_home(self) -> dict[str, Any]:
        with self._lock:
            pose = self._read_pose()
            self._home = dict(pose)
            self.cfg = save_config({"home": {j: round(v, 2) for j, v in pose.items()}})
            return {"home_saved": {j: round(v, 1) for j, v in pose.items()}}

    def go_home(self) -> dict[str, Any]:
        with self._lock:
            pose = self._read_pose()
            tcp = self.kin.tcp(self._arm_vec(pose))
            if self._table is not None and tcp[2] < self.table_z(tcp[:2]) + HOVER_M:
                self._safe_lift_before_transit(tcp[:2], self.table_z(tcp[:2]), always=True)
            assert self._home is not None
            goal = {**self._home, "gripper": self._current_gripper_goal(pose)}
            actual = self._joint_move(goal, settle=False)
            self._active_pre_open_pct = None
            if not self._held:
                self._active_jaw_offset = (0.0, 0.0, 0.0)
            return self.report(actual)

    def _move_to_solved_hover(
        self,
        target: list[float] | np.ndarray,
        q_hover: np.ndarray,
        gripper_pct: float,
        jaw_offset_m: tuple[float, float, float],
    ) -> dict[str, float]:
        """Approach a solved overhead pose through floor-checked, speed-limited joint motion."""
        xy = target[:2]
        self._safe_lift_before_transit(xy, self.table_z(xy))
        goal = dict(zip(ARM_JOINTS, map(float, q_hover)))
        goal["gripper"] = gripper_pct
        actual = self._joint_move(goal)
        measured = self._arm_vec(actual)
        error = np.linalg.norm(self.kin.grasp_center(measured, jaw_offset_m) - target)
        tilt = self.kin.tilt_from_down_deg(measured)
        if not (error <= 0.006 and tilt <= MAX_TILT_DEG):
            raise RuntimeError(f"Hover did not settle: position error {error*1000:.1f} mm, tilt {tilt:.1f} deg.")
        return actual

    def calibration_hover(self, xy: np.ndarray, aperture_pct: float, jaw_offset_x_m: float) -> None:
        """Hold the measured roll and align over a calibration mark before vertical descent."""
        with self._lock:
            pose = self._read_pose()
            roll = self._clamp("wrist_roll", pose["wrist_roll"])
            target = np.array([*xy, self.table_z(xy) + HOVER_M])
            offset = (jaw_offset_x_m, 0.0, 0.0)
            q = self._solve_ik(target, roll, self._arm_vec(pose), jaw_offset_m=offset)
            actual = self._move_to_solved_hover(target, q, aperture_pct, offset)
            self._check_pre_open(actual, aperture_pct)

    def move_to(
        self,
        x_cm: float,
        y_cm: float,
        z_cm: float,
        point_down: bool = True,
        jaw_offset_x_m: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            pose = self._read_pose()
            actual = self._cartesian_move(
                [x_cm / 100.0, y_cm / 100.0, z_cm / 100.0],
                pose["wrist_roll"],
                self._current_gripper_goal(pose),
                point_down=point_down,
                jaw_offset_m=(float(jaw_offset_x_m), 0.0, 0.0),
            )
            return self.report(actual)

    def set_gripper(self, percent_open: float) -> dict[str, Any]:
        with self._lock:
            goal = self._read_pose()
            goal["gripper"] = self._clamp("gripper", float(percent_open))
            self._held = False
            self._active_pre_open_pct = None
            self._active_jaw_offset = (0.0, 0.0, 0.0)
            actual = self._joint_move(goal, duration_s=0.8, settle=False)
            return self.report(actual)

    def turn_wrist(self, delta_deg: float) -> dict[str, Any]:
        with self._lock:
            goal = self._read_pose()
            goal["gripper"] = self._current_gripper_goal(goal)
            goal["wrist_roll"] = goal["wrist_roll"] + float(delta_deg)
            actual = self._joint_move(goal, duration_s=1.0, settle=True)
            return self.report(actual)

    def set_limp(self, limp: bool) -> dict[str, Any]:
        """Disable torque for hand-guided calibration, or safely hold current pose when re-enabling."""
        with self._lock:
            if limp:
                self._limp_mode = True
                self._robot.bus.disable_torque()
                return {"torque": "OFF", "note": "Hold the arm while motors are limp."}
            pose = self._read_pose()
            _sync_goals_to_present(self._robot.bus)
            self._robot.bus.enable_torque()
            self._gripper_goal = pose["gripper"]
            self._limp_mode = False
            return {"torque": "ON", **self.report(pose)}

    def _roll_for_image_angle(
        self,
        xy: np.ndarray,
        angle_deg: float | None,
        u: float,
        v: float,
        *,
        jaw_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> float:
        if angle_deg is None:
            want = xy / max(1e-6, float(np.linalg.norm(xy)))
        else:
            a = np.radians(angle_deg)
            p1 = self.pixel_to_xy(u, v)
            p2 = self.pixel_to_xy(u + 20.0 * np.cos(a), v + 20.0 * np.sin(a))
            axis = (p2 - p1) / max(1e-9, float(np.linalg.norm(p2 - p1)))
            want = np.array([-axis[1], axis[0]], dtype=float)
        seed = self._arm_vec(self._read_pose())
        lo, hi = self._limits["wrist_roll"]
        z0 = self.table_z(xy)
        hover = [float(xy[0]), float(xy[1]), z0 + HOVER_M]
        grasp_chk = [float(xy[0]), float(xy[1]), z0 + 0.008]
        best_roll: float | None = None
        best_err = 9.0
        for r in np.arange(np.ceil(lo / 5.0) * 5.0, hi + 0.1, 5.0):
            q, pe, ae = self.kin.ik(
                hover,
                seed,
                float(r),
                self._ik_limits(),
                point_down=True,
                iters=50,
                jaw_offset_m=jaw_offset_m,
            )
            if pe > 0.006 or ae > MAX_TILT_DEG:
                continue
            # Also verify reachability at grasp depth (both open straddle and closed endpoint)
            q_g, pe_g, ae_g = self.kin.ik(
                grasp_chk,
                q,
                float(r),
                self._ik_limits(),
                point_down=True,
                iters=35,
                warm_only=True,
                jaw_offset_m=(0.5 * jaw_offset_m[0], 0.0, 0.0),
            )
            reach_pen = 0.0 if (pe_g <= 0.006 and ae_g <= MAX_TILT_DEG) else 0.15
            # Slight preference for keeping wrist_roll away from cable limits
            limit_pen = 0.03 * abs(float(r)) / max(1.0, max(abs(lo), abs(hi)))
            err = (
                1.0
                - abs(float(self.kin.jaw_axis_xy(q) @ want))
                + 0.015 * abs(float(r) - seed[4]) / 180.0
                + limit_pen
                + reach_pen
            )
            if err < best_err:
                best_roll, best_err = float(r), err
                seed = q
        return best_roll if best_roll is not None else self._clamp("wrist_roll", 0.0)

    def _safe_lift_before_transit(
        self, target_xy: np.ndarray | list[float], z0: float, *, always: bool = False
    ) -> None:
        """Raise the fixed tip before a low transit and verify the measured clearance."""
        pose = self._read_pose()
        tcp = self.kin.tcp(self._arm_vec(pose))
        cur_z0 = self.table_z(tcp[:2])
        horiz_dist = float(np.hypot(float(target_xy[0]) - float(tcp[0]), float(target_xy[1]) - float(tcp[1])))
        transit_z = max(cur_z0, z0)
        if always or (tcp[2] < transit_z + SAFE_TRANSIT_LOW_Z_M and horiz_dist > 0.03):
            actual = self._cartesian_move(
                [float(tcp[0]), float(tcp[1]), transit_z + HOVER_M],
                pose["wrist_roll"],
                self._current_gripper_goal(pose),
                point_down=self.kin.tilt_from_down_deg(self._arm_vec(pose)) <= MAX_TILT_DEG,
                settle=False,
                recover_floor=True,
            )
            q_actual = self._arm_vec(actual)
            apertures = (actual["gripper"], self._current_gripper_goal(actual))
            if (self.kin.tcp(q_actual)[2] < transit_z + SAFE_TRANSIT_LOW_Z_M
                    or min(self._floor_clearances(q_actual, *apertures).values()) < 0.0):
                raise RuntimeError("Pre-transit lift did not reach clearance. Horizontal move cancelled.")

    def _coordinated_close_lift_and_verify(
        self,
        center_xy: np.ndarray | list[float],
        grasp_z: float,
        roll: float,
        pre_open_pct: float,
        jaw_offset_open: tuple[float, float, float],
        *,
        squeeze_boost_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Track the nominal jaw midpoint during closure, then lift at the same squeeze setting."""
        span = self._gripper_span_deg()
        z0 = self.table_z(center_xy)
        pose0 = self._read_pose()
        q_cur = self._arm_vec(pose0)
        g_start = self._check_pre_open(pose0, pre_open_pct)
        use_vp = bool(self.cfg.get("virtual_parallel_close", True)) and jaw_offset_open[0] > 1e-4
        mid_start = self._jaw_offset_vec(g_start)[0]
        attained = self.kin.grasp_center(q_cur, jaw_offset_open)
        if abs(attained[2] - grasp_z) > 0.006:
            raise RuntimeError("Grasp descent did not reach the planned height.")

        n_steps = max(8, int(round(g_start / 3.0)))
        prev_actual_g = float(pose0["gripper"])
        stall_streak = 0
        contact_detected = False
        contact_pct = 0.0
        vp_steps = 0

        for k in range(1, n_steps + 1):
            pct_k = g_start * (1.0 - k / n_steps)
            if use_vp:
                # Follow the measured aperture from the preceding step.
                track_pct = float(np.clip(prev_actual_g, 0.0, g_start))
                mid_x = jaw_offset_open[0] + self._jaw_offset_vec(track_pct)[0] - mid_start
                if stall_streak == 0:
                    q_next, pe, tilt = self.kin.ik(
                        attained, q_cur, roll, self._ik_limits(),
                        iters=30, warm_only=True, jaw_offset_m=(mid_x, 0.0, 0.0),
                    )
                    if pe > 0.003 or tilt > MAX_TILT_DEG:
                        raise RuntimeError("Coordinated closing waypoint unreachable.")
                    q_cur = q_next
                    vp_steps += 1

            wp = {j: self._clamp(j, float(q_cur[i])) for i, j in enumerate(ARM_JOINTS)}
            wp["gripper"] = self._clamp("gripper", pct_k)
            self._send_path([wp], self._close_step_dt)

            actual_g = float(self._read_pose()["gripper"])
            lag = actual_g - pct_k
            delta_g = abs(actual_g - prev_actual_g)
            if k >= 2 and lag >= CONTACT_LAG_PCT and delta_g < 0.8:
                stall_streak += 1
            else:
                stall_streak = 0
            prev_actual_g = actual_g

            if stall_streak >= 2:
                contact_detected = True
                contact_pct = actual_g
                break

        # Smooth steady clamp ramp (XY frozen so gripped object is never dragged or popped out)
        squeeze = float(self.cfg.get("hold_squeeze_pct", HOLD_SQUEEZE_PCT)) + float(
            np.clip(squeeze_boost_pct, 0.0, 8.0)
        )
        clamp_target = max(0.0, contact_pct - squeeze) if contact_detected else 0.0
        pose_hold = self._read_pose()
        pose_hold["gripper"] = clamp_target
        self._joint_move(pose_hold, duration_s=0.40, settle=False)
        time.sleep(GRIPPER_SETTLE_S)

        g_after = float(self._read_pose()["gripper"])
        load_close = self._read_gripper_load()
        cls_close = self.classify_grasp(g_after, load_close, goal_pct=clamp_target)

        # Strictly vertical lift from actual current FK XY (zero lateral drag on breakaway)
        pose_lift0 = self._read_pose()
        tcp_now = self.kin.tcp(self._arm_vec(pose_lift0))
        lift_z = max(float(tcp_now[2]) + 0.055, z0 + HOVER_M)
        self._cartesian_move(
            [float(tcp_now[0]), float(tcp_now[1]), lift_z],
            roll,
            clamp_target,
            jaw_offset_m=(0.0, 0.0, 0.0),
            settle=False,
        )
        time.sleep(0.25)

        g_lift = float(self._read_pose()["gripper"])
        load_lift = self._read_gripper_load()
        cls_lift = self.classify_grasp(g_lift, load_lift, goal_pct=clamp_target)
        dropped_on_lift = bool(cls_close["held"] and not cls_lift["held"])
        held_final = bool(cls_close["held"] and cls_lift["held"])
        reason = "dropped_on_lift" if dropped_on_lift else cls_lift["reason"]
        if not cls_close["held"]:
            reason = "closed_on_air"

        # Track actual held object center inside closed jaws for accurate place_px
        if held_final:
            self._active_jaw_offset = (
                float(self.kin.jaw_kinematics(g_lift, span_deg=span)["mid_x_m"]),
                0.0,
                0.0,
            )
        else:
            self._active_jaw_offset = (0.0, 0.0, 0.0)
        self._held = held_final

        retry_hint = None
        if reason == "closed_on_air":
            retry_hint = (
                "Jaws closed on empty air. Inspect fresh front/wrist image, re-center over the object "
                "from hover, and retry."
            )
        elif reason == "dropped_on_lift":
            squeeze_hint = "Try squeeze_boost_pct=5.0 or " if clamp_target > 0.0 else "Try to "
            retry_hint = f"Aperture fell during lift. {squeeze_hint}rotate angle_deg to grip across the narrower flat axis."

        out: dict[str, Any] = {
            "held": held_final,
            "hold_evidence": "encoder_aperture",
            "dropped_on_lift": dropped_on_lift,
            "grasp_reason": reason,
            "contact_detected": contact_detected,
            "virtual_parallel_steps": vp_steps,
            "gripper_after_close": round(g_after, 1),
            "gripper_after_lift": round(g_lift, 1),
            "gripper_hold_goal_pct": round(clamp_target, 1),
            "threshold_pct": cls_lift["threshold_pct"],
            "load_after_close": cls_close["load"],
        }
        if retry_hint is not None:
            out["retry_hint"] = retry_hint
        return out

    @staticmethod
    def _check_pre_open(pose: dict[str, float], target_pct: float) -> float:
        actual = pose["gripper"]
        if abs(actual - target_pct) > 4.0:
            raise RuntimeError(f"Gripper failed to reach pre-open aperture ({actual:.1f}% vs {target_pct:.1f}%).")
        return actual

    def _require_gripper_baseline(self) -> None:
        if not 0.0 <= float(self.cfg.get("gripper_empty_pct", -1)) < 100.0:
            raise RuntimeError("Run calibrate.py --calibrate-gripper before grasping.")

    def _require_held_object(self) -> dict[str, float]:
        pose = self._read_pose()
        if not self._held or not self.classify_grasp(
            pose["gripper"], goal_pct=self._current_gripper_goal(pose)
        )["held"]:
            self._held = False
            raise RuntimeError("Gripper has no verified object. Inspect the wrist camera and re-pick.")
        return pose

    def hover_px(
        self,
        u: float,
        v: float,
        *,
        angle_deg: float | None = None,
        object_height_cm: float = 2.0,
        object_width_cm: float | None = None,
        hover_height_cm: float | None = None,
        jaw_offset_x_m: float | None = None,
        front_img_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Stage 1 (Closed-Loop Grasp): hover symmetrically over parallax-corrected target at optimal pre-grasp aperture."""
        with self._lock:
            if self._held:
                raise RuntimeError("Place the held object before starting a new grasp.")
            self._active_pre_open_pct = None
            view = self.refresh_camera_shift(front_img_bgr) if front_img_bgr is not None else {"mode": "fixed"}
            parallax_h_m = max(0.0, float(object_height_cm) * 0.75) / 100.0
            xy_raw = self.pixel_to_xy(u, v, height_m=0.0)
            xy = self.pixel_to_xy(u, v, height_m=parallax_h_m)
            z0 = self.table_z(xy)
            span = self._gripper_span_deg()
            pre_open = self.kin.pre_grasp_open_pct(
                (float(object_width_cm) / 100.0) if object_width_cm else None,
                span_deg=span,
            )
            jaw_off = self._jaw_offset_vec(pre_open, jaw_offset_x_m)
            roll = self._roll_for_image_angle(xy, angle_deg, u, v, jaw_offset_m=jaw_off)
            hover_h_m = (float(hover_height_cm) / 100.0) if hover_height_cm is not None else HOVER_M
            hover_h_m = max(0.035, hover_h_m, object_height_cm / 100.0 + 0.02)
            hover = [float(xy[0]), float(xy[1]), z0 + hover_h_m]

            q_hover = self._solve_ik(hover, roll, self._arm_vec(self._read_pose()), jaw_offset_m=jaw_off)
            actual = self._move_to_solved_hover(hover, q_hover, pre_open, jaw_off)
            self._check_pre_open(actual, pre_open)
            self._active_jaw_offset = jaw_off
            self._active_pre_open_pct = pre_open
            self._active_object_height_cm = float(object_height_cm)

            shift_mm = float(np.linalg.norm(xy - xy_raw) * 1000.0)
            jk = self.kin.jaw_kinematics(pre_open, span_deg=span)
            return {
                "hover_target_cm": [round(float(xy[0]) * 100.0, 2), round(float(xy[1]) * 100.0, 2)],
                "hover_height_cm": round(hover_h_m * 100.0, 1),
                "parallax_shift_mm": round(shift_mm, 1),
                "pre_open_pct": pre_open,
                "pre_open_gap_mm": round(jk["gap_x_m"] * 1000.0, 1),
                "jaw_offset_cm": round(jaw_off[0] * 100.0, 2),
                "wrist_roll_deg": round(float(roll), 1),
                "view": view,
            }

    @staticmethod
    def _clahe_grad_map(img_bgr: np.ndarray) -> np.ndarray:
        """Compute local-contrast Sobel gradient magnitude (boosts edge/shadow signal on white-on-white objects)."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
        gx = cv2.Sobel(clahe, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(clahe, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    @staticmethod
    def track_wrist_patch(
        ref_bgr: np.ndarray,
        cur_bgr: np.ndarray,
        ref_uv: tuple[float, float],
        *,
        patch_half: int = 38,
        search_half: int = 130,
        jaw_mask_y_frac: float = DEFAULT_WRIST_JAW_MASK_Y_FRAC,
    ) -> tuple[float, float, float]:
        """Multi-cue (BGR + CLAHE-Sobel gradient) patch tracker excluding the lower jaw region."""
        h, w = ref_bgr.shape[:2]
        y_limit = int(round(h * float(np.clip(jaw_mask_y_frac, 0.35, 0.98))))
        ru, rv = int(round(ref_uv[0])), int(round(ref_uv[1]))

        if cur_bgr.shape != ref_bgr.shape or not (0 <= ru < w and 0 <= rv < y_limit):
            return float(ref_uv[0]), float(ref_uv[1]), 0.0
        y_max_tpl = y_limit
        ph = min(patch_half, max(12, min(ru, w - 1 - ru, rv, y_max_tpl - 1 - rv)))
        x0, x1 = max(0, ru - ph), min(w, ru + ph + 1)
        y0, y1 = max(0, rv - ph), min(y_max_tpl, rv + ph + 1)
        tpl_bgr = ref_bgr[y0:y1, x0:x1]
        th, tw = tpl_bgr.shape[:2]
        if th < 10 or tw < 10:
            return float(ref_uv[0]), float(ref_uv[1]), 0.0

        ref_grad = SO101Arm._clahe_grad_map(ref_bgr)
        tpl_grad = ref_grad[y0:y1, x0:x1]
        bgr_std = float(np.max(np.std(tpl_bgr, axis=(0, 1))))
        grad_std = float(np.std(tpl_grad))
        if bgr_std < 3.5 and grad_std < 12.0:
            return float(ref_uv[0]), float(ref_uv[1]), 0.0

        sx0 = max(0, ru - search_half)
        sy0 = max(0, rv - search_half)
        sx1 = min(w, ru + search_half + 1)
        sy1 = min(y_max_tpl, rv + search_half + 1)
        if sy1 - sy0 < th or sx1 - sx0 < tw:
            sx0, sy0, sx1, sy1 = 0, 0, w, y_max_tpl
        roi_bgr = cur_bgr[sy0:sy1, sx0:sx1]
        if roi_bgr.shape[0] < th or roi_bgr.shape[1] < tw:
            return float(ref_uv[0]), float(ref_uv[1]), 0.0

        cur_grad = SO101Arm._clahe_grad_map(cur_bgr)
        roi_grad = cur_grad[sy0:sy1, sx0:sx1]

        if grad_std >= 12.0:
            res = cv2.matchTemplate(roi_grad, tpl_grad, cv2.TM_CCOEFF_NORMED)
        if bgr_std >= 3.5:
            res_bgr = cv2.matchTemplate(roi_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
            res = 0.5 * res_bgr + 0.5 * res if grad_std >= 12.0 else res_bgr

        _, max_val, _, max_loc = cv2.minMaxLoc(res)
        mx, my = int(max_loc[0]), int(max_loc[1])

        dx_sub, dy_sub = 0.0, 0.0
        if 0 < mx < res.shape[1] - 1:
            denom = float(res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1])
            if abs(denom) > 1e-6:
                dx_sub = float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
        if 0 < my < res.shape[0] - 1:
            denom = float(res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx])
            if abs(denom) > 1e-6:
                dy_sub = float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))

        new_u = sx0 + mx + dx_sub + (ru - x0)
        new_v = sy0 + my + dy_sub + (rv - y0)
        return float(new_u), float(new_v), float(max_val)

    def center_on_wrist(
        self,
        obj_u: float,
        obj_v: float,
        read_wrist_fn: Callable[[], np.ndarray],
        *,
        jaw_target_px: tuple[float, float] | None = None,
        probe_cm: float = 1.0,
        tol_px: float = 12.0,
        max_iters: int = 4,
        min_corr: float = 0.55,
        max_step_cm: float = 2.5,
        max_total_cm: float = 5.0,
    ) -> dict[str, Any]:
        """Phase 4 online 1 cm local-Jacobian IBVS: align wrist pixel (obj_u, obj_v) to jaw_target_px.

        The local Jacobian is measured at the current hover. The anchor is a reference pixel from calibration.
        If template correlation drops below `min_corr` (e.g. textureless white-on-white object),
        aborts cleanly so System 2 can issue a direct `nudge_xy` using the wrist image.
        """
        with self._lock:
            if self._active_pre_open_pct is None:
                raise RuntimeError("Hover over the target before wrist alignment.")
            tgt = jaw_target_px or self.cfg.get("jaw_target_px")
            if not tgt or len(tgt) != 2:
                raise RuntimeError("Wrist jaw_target_px not calibrated yet. Run `python calibrate.py --wrist-anchor`.")
            p_tgt = np.array([float(tgt[0]), float(tgt[1])], dtype=float)
            mask_y = float(self.cfg.get("wrist_jaw_mask_y_frac", DEFAULT_WRIST_JAW_MASK_Y_FRAC))
            jaw_off = self._active_jaw_offset

            pose0 = self._read_pose()
            roll = float(pose0["wrist_roll"])
            grip = self._current_gripper_goal(pose0)
            start_xyz = self.kin.grasp_center(self._arm_vec(pose0), jaw_off)
            cur_xyz = start_xyz.copy()

            img_ref = read_wrist_fn()
            p_cur = np.array([float(obj_u), float(obj_v)], dtype=float)
            if not all(
                0 <= p[0] < img_ref.shape[1] and 0 <= p[1] < round(img_ref.shape[0] * mask_y)
                for p in (p_tgt, p_cur)
            ):
                return {"aligned": False, "reason": "point_outside_tracking_region"}
            err0 = float(np.linalg.norm(p_tgt - p_cur))
            if err0 <= tol_px:
                return {
                    "aligned": True,
                    "err_px": round(err0, 1),
                    "iters": 0,
                    "min_corr": 1.0,
                    "total_shift_cm": [0.0, 0.0],
                    "last_obj_px": [round(float(p_cur[0]), 1), round(float(p_cur[1]), 1)],
                    "reason": "already_aligned",
                }

            # Probe +X and +Y by probe_cm to estimate local 2x2 image Jacobian J = dp / dxy
            d_probe = float(probe_cm) / 100.0
            J = np.zeros((2, 2), dtype=float)
            min_sc = 1.0
            for axis_i, delta_vec in enumerate(([d_probe, 0.0, 0.0], [0.0, d_probe, 0.0])):
                # Flip probe sign if near workspace edge so IK stays comfortable
                step_vec = np.array(delta_vec, dtype=float)
                cand = cur_xyz + step_vec
                try:
                    self._solve_ik(cand, roll, self._arm_vec(self._read_pose()), point_down=True, jaw_offset_m=jaw_off)
                except RuntimeError:
                    step_vec = -step_vec
                    cand = cur_xyz + step_vec
                prev_xyz = cur_xyz.copy()
                prev_p = p_cur.copy()
                self._cartesian_move(cand, roll, grip, point_down=True, jaw_offset_m=jaw_off, settle=True)
                time.sleep(0.15)
                cur_xyz = self.kin.grasp_center(self._arm_vec(self._read_pose()), jaw_off)
                img_now = read_wrist_fn()
                nu, nv, sc = self.track_wrist_patch(img_ref, img_now, (prev_p[0], prev_p[1]), jaw_mask_y_frac=mask_y)
                min_sc = min(min_sc, sc)
                if sc < min_corr:
                    return {
                        "aligned": False,
                        "err_px": round(float(np.linalg.norm(p_tgt - prev_p)), 1),
                        "iters": 0,
                        "min_corr": round(min_sc, 3),
                        "total_shift_cm": [
                            round(float(cur_xyz[0] - start_xyz[0]) * 100.0, 2),
                            round(float(cur_xyz[1] - start_xyz[1]) * 100.0, 2),
                        ],
                        "last_obj_px": [round(nu, 1), round(nv, 1)],
                        "reason": "low_texture_confidence_during_probe",
                    }
                actual_d = float(cur_xyz[axis_i] - prev_xyz[axis_i])
                if abs(actual_d) < 1e-4:
                    actual_d = float(step_vec[axis_i])
                p_next = np.array([nu, nv], dtype=float)
                J[:, axis_i] = (p_next - prev_p) / actual_d
                img_ref = img_now
                p_cur = p_next

            if abs(float(np.linalg.det(J))) < 1e2:
                return {
                    "aligned": False,
                    "err_px": round(float(np.linalg.norm(p_tgt - p_cur)), 1),
                    "iters": 0,
                    "min_corr": round(min_sc, 3),
                    "total_shift_cm": [
                        round(float(cur_xyz[0] - start_xyz[0]) * 100.0, 2),
                        round(float(cur_xyz[1] - start_xyz[1]) * 100.0, 2),
                    ],
                    "last_obj_px": [round(float(p_cur[0]), 1), round(float(p_cur[1]), 1)],
                    "reason": "singular_jacobian",
                }

            iters_done = 0
            reason = "max_iters"
            max_step_m = float(max_step_cm) / 100.0
            max_total_m = float(max_total_cm) / 100.0
            for it in range(1, max_iters + 1):
                err_vec = p_tgt - p_cur
                err_px = float(np.linalg.norm(err_vec))
                if err_px <= tol_px:
                    reason = "converged"
                    break
                # Damped Gauss-Newton step: J @ dxy = p_tgt - p_cur
                lam = 1e-4 * float(np.trace(J.T @ J)) + 1e-6
                dxy = np.linalg.solve(J.T @ J + lam * np.eye(2), J.T @ err_vec)
                step_norm = float(np.linalg.norm(dxy))
                if step_norm > max_step_m:
                    dxy = dxy * (max_step_m / step_norm)
                next_xy = cur_xyz[:2] + dxy
                total_vec = next_xy - start_xyz[:2]
                total_norm = float(np.linalg.norm(total_vec))
                if total_norm > max_total_m:
                    next_xy = start_xyz[:2] + total_vec * (max_total_m / total_norm)
                    dxy = next_xy - cur_xyz[:2]
                if float(np.linalg.norm(dxy)) < 0.001:
                    reason = "step_clamped"
                    break

                prev_xyz = cur_xyz.copy()
                prev_p = p_cur.copy()
                target_3d = np.array([next_xy[0], next_xy[1], start_xyz[2]], dtype=float)
                try:
                    self._cartesian_move(target_3d, roll, grip, point_down=True, jaw_offset_m=jaw_off, settle=True)
                except RuntimeError:
                    reason = "ik_limit_reached"
                    break
                time.sleep(0.15)
                cur_xyz = self.kin.grasp_center(self._arm_vec(self._read_pose()), jaw_off)
                img_now = read_wrist_fn()
                nu, nv, sc = self.track_wrist_patch(img_ref, img_now, (prev_p[0], prev_p[1]), jaw_mask_y_frac=mask_y)
                min_sc = min(min_sc, sc)
                iters_done = it
                if sc < min_corr:
                    reason = "low_texture_confidence"
                    break
                p_next = np.array([nu, nv], dtype=float)
                # Broyden rank-1 Jacobian update for faster convergence
                s_vec = cur_xyz[:2] - prev_xyz[:2]
                s_sq = float(np.dot(s_vec, s_vec))
                if s_sq > 1e-8:
                    y_vec = p_next - prev_p
                    J = J + np.outer(y_vec - J @ s_vec, s_vec) / s_sq
                img_ref = img_now
                p_cur = p_next
                if float(np.linalg.norm(p_tgt - p_cur)) <= tol_px:
                    reason = "converged"
                    break

            final_err = float(np.linalg.norm(p_tgt - p_cur))
            return {
                "aligned": bool(final_err <= tol_px),
                "err_px": round(final_err, 1),
                "iters": iters_done,
                "min_corr": round(min_sc, 3),
                "total_shift_cm": [
                    round(float(cur_xyz[0] - start_xyz[0]) * 100.0, 2),
                    round(float(cur_xyz[1] - start_xyz[1]) * 100.0, 2),
                ],
                "last_obj_px": [round(float(p_cur[0]), 1), round(float(p_cur[1]), 1)],
                "reason": reason,
            }

    def nudge_xy(self, dx_cm: float, dy_cm: float, dz_cm: float = 0.0) -> dict[str, Any]:
        """Safe small relative Cartesian shift (clamped to +/-5 cm XY, +/-4 cm Z) for visual fine-tuning."""
        with self._lock:
            dx = float(np.clip(dx_cm, -5.0, 5.0)) / 100.0
            dy = float(np.clip(dy_cm, -5.0, 5.0)) / 100.0
            dz = float(np.clip(dz_cm, -4.0, 4.0)) / 100.0
            pose = self._read_pose()
            jaw_off = self._active_jaw_offset
            cur = self.kin.grasp_center(self._arm_vec(pose), jaw_off)
            tgt = cur + np.array([dx, dy, dz], dtype=float)
            actual = self._cartesian_move(
                tgt, pose["wrist_roll"], self._current_gripper_goal(pose), point_down=True, jaw_offset_m=jaw_off
            )
            return {
                "shifted_cm": [round(dx * 100, 2), round(dy * 100, 2), round(dz * 100, 2)],
                **self.report(actual),
            }

    def grab_here(
        self,
        grasp_height_cm: float | None = None,
        *,
        jaw_offset_x_m: float | None = None,
        squeeze_boost_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Stage 3: descend straight down, run virtual parallel-jaw coordinated close, lift, and verify."""
        with self._lock:
            if self._active_pre_open_pct is None:
                raise RuntimeError("Hover over the target before closing the gripper.")
            self._require_gripper_baseline()
            pre_open = self._active_pre_open_pct
            self._active_pre_open_pct = None
            pose = self._read_pose()
            roll = float(pose["wrist_roll"])
            self._check_pre_open(pose, pre_open)
            jaw_off = (
                self._jaw_offset_vec(pre_open, jaw_offset_x_m)
                if jaw_offset_x_m is not None
                else self._active_jaw_offset
            )
            cur = self.kin.grasp_center(self._arm_vec(pose), jaw_off)
            xy = cur[:2]
            z0 = self.table_z(xy)
            if grasp_height_cm is None:
                grasp_h_m = self._recommended_grasp_height_m(self._active_object_height_cm, pre_open)
            else:
                grasp_h_m = max(0.004, float(grasp_height_cm) / 100.0)

            grasp_z = self._safe_plane_grasp_z(xy, grasp_h_m, roll, jaw_off, pre_open, self._arm_vec(pose))
            if grasp_z >= cur[2]:
                raise RuntimeError("Grasp height must be below the current hover.")
            grasp_xyz = [float(xy[0]), float(xy[1]), grasp_z]

            self._cartesian_move(grasp_xyz, roll, pre_open, jaw_offset_m=jaw_off)
            verdict = self._coordinated_close_lift_and_verify(
                xy,
                grasp_z,
                roll,
                pre_open,
                jaw_off,
                squeeze_boost_pct=squeeze_boost_pct,
            )
            return {
                "target_cm": [round(float(xy[0]) * 100.0, 2), round(float(xy[1]) * 100.0, 2)],
                "pre_open_pct": round(pre_open, 1),
                "grasp_height_cm": round((grasp_z - z0) * 100.0, 2),
                "jaw_offset_cm": round(jaw_off[0] * 100.0, 2),
                **verdict,
            }

    def pick_px(
        self,
        u: float,
        v: float,
        *,
        angle_deg: float | None = None,
        grasp_height_cm: float | None = None,
        object_height_cm: float = 2.0,
        object_width_cm: float | None = None,
        jaw_offset_x_m: float | None = None,
        squeeze_boost_pct: float = 0.0,
        front_img_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Single-step pick: parallax compensation + optimal rotary pre-open + virtual parallel-jaw close + slip check."""
        with self._lock:
            self._require_gripper_baseline()
            if self._held:
                raise RuntimeError("Place the held object before starting a new grasp.")
            self._active_pre_open_pct = None
            view = self.refresh_camera_shift(front_img_bgr) if front_img_bgr is not None else {"mode": "fixed"}
            parallax_h_m = max(0.0, float(object_height_cm) * 0.75) / 100.0
            xy_raw = self.pixel_to_xy(u, v, height_m=0.0)
            xy = self.pixel_to_xy(u, v, height_m=parallax_h_m)
            z0 = self.table_z(xy)
            span = self._gripper_span_deg()
            pre_open = self.kin.pre_grasp_open_pct(
                (float(object_width_cm) / 100.0) if object_width_cm else None,
                span_deg=span,
            )
            jaw_off = self._jaw_offset_vec(pre_open, jaw_offset_x_m)
            roll = self._roll_for_image_angle(xy, angle_deg, u, v, jaw_offset_m=jaw_off)
            if grasp_height_cm is None:
                grasp_h_m = self._recommended_grasp_height_m(object_height_cm, pre_open)
            else:
                grasp_h_m = max(0.004, float(grasp_height_cm) / 100.0)
            hover = [float(xy[0]), float(xy[1]), z0 + max(HOVER_M, object_height_cm / 100.0 + 0.02)]
            q_hover = self._solve_ik(hover, roll, self._arm_vec(self._read_pose()), jaw_offset_m=jaw_off)
            grasp_z = self._safe_plane_grasp_z(xy, grasp_h_m, roll, jaw_off, pre_open, q_hover)
            grasp = [float(xy[0]), float(xy[1]), grasp_z]
            if grasp_z >= hover[2]:
                raise RuntimeError("Grasp height must be below the pre-grasp hover.")

            actual = self._move_to_solved_hover(hover, q_hover, pre_open, jaw_off)
            self._check_pre_open(actual, pre_open)
            self._cartesian_move(grasp, roll, pre_open, jaw_offset_m=jaw_off)

            verdict = self._coordinated_close_lift_and_verify(
                xy,
                grasp_z,
                roll,
                pre_open,
                jaw_off,
                squeeze_boost_pct=squeeze_boost_pct,
            )
            shift_mm = float(np.linalg.norm(xy - xy_raw) * 1000.0)
            return {
                "target_cm": [round(float(xy[0]) * 100.0, 2), round(float(xy[1]) * 100.0, 2)],
                "parallax_shift_mm": round(shift_mm, 1),
                "pre_open_pct": pre_open,
                "jaw_offset_cm": round(jaw_off[0] * 100.0, 2),
                "grasp_height_cm": round((grasp_z - z0) * 100.0, 2),
                "view": view,
                **verdict,
            }

    def place_px(
        self,
        u: float,
        v: float,
        *,
        release_height_cm: float = 2.0,
        turn_deg: float = 0.0,
        front_img_bgr: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Carry held object over front-image pixel (u, v), lower, release, and lift."""
        with self._lock:
            pose = self._require_held_object()
            view = self.refresh_camera_shift(front_img_bgr) if front_img_bgr is not None else {"mode": "fixed"}
            xy = self.pixel_to_xy(u, v, height_m=0.0)
            z0 = self.table_z(xy)
            roll = self._clamp("wrist_roll", pose["wrist_roll"] + turn_deg)
            g_hold = self._current_gripper_goal(pose)
            jaw_off = self._active_jaw_offset
            release_open = min(100.0, max(OPEN_PCT, pose["gripper"] + 15.0))
            hover = [float(xy[0]), float(xy[1]), z0 + HOVER_M]
            q_hover = self._solve_ik(hover, roll, self._arm_vec(pose), point_down=True, jaw_offset_m=jaw_off)
            release_z = self._safe_plane_grasp_z(
                xy, max(0.006, float(release_height_cm) / 100.0), roll, jaw_off,
                release_open, q_hover,
            )
            if release_z >= hover[2]:
                raise RuntimeError("Release height must be below the place hover.")

            self._move_to_solved_hover(hover, q_hover, g_hold, jaw_off)
            self._require_held_object()
            self._cartesian_move(
                [float(xy[0]), float(xy[1]), release_z],
                roll,
                g_hold,
                jaw_offset_m=jaw_off,
            )

            p = self._require_held_object()
            before_release = p["gripper"]
            p["gripper"] = release_open
            self._held = False
            actual = self._joint_move(p, duration_s=0.8, settle=False)
            if actual["gripper"] <= before_release + 3.0:
                raise RuntimeError("Gripper did not open during release. Inspect before moving again.")
            self._cartesian_move(hover, roll, release_open, jaw_offset_m=jaw_off, settle=False)
            self._active_jaw_offset = (0.0, 0.0, 0.0)
            return {
                "placed_cm": [round(float(xy[0]) * 100.0, 2), round(float(xy[1]) * 100.0, 2)],
                "release_height_cm": round((release_z - z0) * 100.0, 2),
                "view": view,
            }


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 safe controller CLI")
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--id", type=str, default=None)
    parser.add_argument("--diagnose", action="store_true", help="100% read-only health + FK TCP check")
    parser.add_argument("--set-home", action="store_true", help="Save current pose as Home (read-only)")
    parser.add_argument("--go-home", action="store_true", help="Smoothly return to saved Home")
    parser.add_argument("--test-nudge", action="store_true", help="Gentle +8 deg -> 0 wrist_roll + gripper test")
    args = parser.parse_args()

    cfg = load_config()
    port = args.port or cfg.get("port", DEFAULT_PORT)
    robot_id = args.id or cfg.get("robot_id", DEFAULT_ROBOT_ID)

    if args.diagnose:
        info = read_only_diagnose(port=port, robot_id=robot_id)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return

    if args.set_home:
        info = read_only_diagnose(port=port, robot_id=robot_id)
        if not info.get("pose_deg"):
            raise SystemExit("Robot is not calibrated yet.")
        save_config({"port": port, "robot_id": robot_id, "home": info["pose_deg"]})
        print("Saved Home pose (read-only):", info["pose_deg"])
        return

    if args.go_home:
        with SO101Arm(port=port, robot_id=robot_id) as arm:
            print(json.dumps(arm.go_home(), indent=2, ensure_ascii=False))
        return

    if args.test_nudge:
        with SO101Arm(port=port, robot_id=robot_id) as arm:
            print("Initial:", arm.get_state())
            print("Wrist +8 deg:", arm.turn_wrist(8.0))
            print("Wrist -8 deg:", arm.turn_wrist(-8.0))
            p0 = arm.get_state()["pose_deg"]["gripper"]
            print("Gripper open 50%:", arm.set_gripper(50.0))
            print(f"Gripper back to {p0}%:", arm.set_gripper(p0))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
