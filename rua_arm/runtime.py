"""Non-privileged SO-101 simulation backend, typed-job runtime, and loopback HTTP server/client.

Implements Hebbian-style control invariants over MuJoCo (`sim_env.SO101SimEnv`) with zero
privileged ground-truth leakage into model-facing observations or control decisions:
- `SimRobotBackend`: EGL-thread-safe non-privileged robot/camera/calibration adapter
- `RuaRuntime`: thread-safe typed-job admission, durable SQLite/in-memory ledger, fencing,
  slew-limited 20 Hz execution, and strict observation whitelisting
- `RuaHttpServer` / `RuaHttpClient`: stdlib loopback HTTP transport preserving 200/202/409/422
"""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import queue
import sqlite3
import threading
import time
from typing import Any, Callable, Literal, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np
from pydantic import ValidationError

from kinematics import ARM_JOINTS, SO101Kinematics, TablePinholeModel
from rua_arm.protocol import (
    ALLOWED_ARM_JOINTS,
    ActPickSkillStep,
    ArmMode,
    CameraFrameMeta,
    ControlCommandRequest,
    GripperStep,
    JobRunPhase,
    JobRunRecord,
    KnownCommandOutcome,
    MovePixelStep,
    MovePoseStep,
    MoveRelativeStep,
    PosePreviewRequest,
    PosePreviewResult,
    PoseQuery,
    RehomeStep,
    RejectionReason,
    StepReceipt,
    SubmitJobRequest,
    ToolProfile,
    WhitelistedArmState,
    WhitelistedObservation,
    sanitize_observation,
)
from sim_env import ALL_JOINTS, DEFAULT_HOME_DEG, GRIPPER_SPAN_DEG, SO101SimEnv
from rua_arm.perception import detect_scene_marks
from visual_prompt_bridge import build_sim_empty_table_calibration

__all__ = [
    "ARM_LIMITS",
    "StepBudgetExceeded",
    "SimRobotBackend",
    "safe_rehome_backend",
    "RuaRuntime",
    "RuaHttpServer",
    "RuaHttpClient",
]

# Conservative SO-101 arm joint limits (deg): [pan, lift, elbow, wrist_flex, wrist_roll]
ARM_LIMITS: list[tuple[float, float]] = [
    (-105.0, 105.0),
    (-95.0, 95.0),
    (-92.0, 92.0),
    (-92.0, 92.0),
    (-95.0, 95.0),
]

# Floor clearance margins matching arm.py
FLOOR_MARGIN_M = 0.002
WRIST_FLOOR_MARGIN_M = 0.015
ELBOW_FLOOR_MARGIN_M = 0.020
FLOOR_TOL_M = 1e-4

# Reachability & motion parameters
MAX_IK_POS_ERR_M = 0.006
MAX_DOWN_TILT_DEG = 30.0
OPEN_JAW_OFFSET_THRESHOLD = 0.18  # normalized opening above Home (0.12) uses open-jaw capture center
SAFE_REHOME_LOW_Z_M = 0.038
SAFE_REHOME_LIFT_Z_M = 0.070
JPEG_QUALITY = 85
_KEEP_DB = object()


class StepBudgetExceeded(Exception):
    """Raised before stepping when an episode exhausts its configured physics step budget."""


class _FloorGuardError(RuntimeError):
    """Internal runtime signal when a mid-trajectory floor clearance check fails."""

    def __init__(self, message: str, steps_executed: int = 0) -> None:
        super().__init__(message)
        self.steps_executed = int(steps_executed)


def _release_egl_context() -> None:
    """Release MuJoCo's current EGL context on the calling thread (no-op on non-EGL backends)."""
    try:
        import mujoco.egl as mj_egl  # type: ignore[import-untyped]
        from OpenGL import EGL  # type: ignore[import-untyped]

        disp = getattr(mj_egl, "EGL_DISPLAY", None)
        if disp is not None:
            EGL.eglMakeCurrent(
                disp,
                EGL.EGL_NO_SURFACE,
                EGL.EGL_NO_SURFACE,
                EGL.EGL_NO_CONTEXT,
            )
    except Exception:
        pass


class _SimThreadExecutor:
    """Dedicated single-thread actor serializing all MuJoCo stepping and EGL rendering."""

    def __init__(self, name: str = "rua-sim-actor") -> None:
        self._q: queue.Queue[tuple[Callable[[], Any], list[Any], threading.Event] | None] = queue.Queue()
        self._closed = False
        self._state_lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, box, done = item
            try:
                box[0] = fn()
            except BaseException as exc:
                box[1] = exc
            finally:
                done.set()

    def run(self, fn: Callable[[], Any]) -> Any:
        if threading.get_ident() == self._thread.ident:
            return fn()
        with self._state_lock:
            if self._closed:
                raise RuntimeError("SimRobotBackend actor thread is closed.")
            done = threading.Event()
            box: list[Any] = [None, None]
            self._q.put((fn, box, done))
        if not done.wait(timeout=60.0):
            raise TimeoutError("SimRobotBackend actor thread did not respond within 60 s.")
        if box[1] is not None:
            raise box[1]
        return box[0]

    def close(self) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            self._q.put(None)
        if threading.get_ident() != self._thread.ident:
            self._thread.join(timeout=5.0)


def _encode_bgr_jpeg_b64(bgr: np.ndarray, quality: int = JPEG_QUALITY) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode camera frame as JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _clamp_joints(target_deg: dict[str, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, j in enumerate(ARM_JOINTS):
        val = float(target_deg[j])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite target angle for {j}: {val!r}")
        lo, hi = ARM_LIMITS[idx]
        out[j] = float(min(hi, max(lo, val)))
    g_val = float(target_deg["gripper"])
    if not math.isfinite(g_val):
        raise ValueError(f"Non-finite gripper target: {g_val!r}")
    out["gripper"] = float(min(100.0, max(0.0, g_val)))
    return out


class SimRobotBackend:
    """Strictly non-privileged simulation backend for `RuaRuntime`.

    Serializes all MuJoCo stepping and EGL rendering on a single dedicated actor thread so
    concurrent HTTP observations and asynchronous job execution never race on `MjData` or
    trigger Linux EGL cross-thread `EGL_BAD_ACCESS` errors.
    """

    def __init__(
        self,
        env: SO101SimEnv,
        *,
        calibration: dict[str, Any] | None = None,
        step_observer: Callable[[int], None] | None = None,
        max_episode_steps: int | None = None,
    ) -> None:
        self.env = env
        self.kin = SO101Kinematics()
        self.episode_steps_executed: int = 0
        self.max_episode_steps: int | None = max_episode_steps
        self._step_observer: Callable[[int], None] | None = step_observer
        self._powered: bool = False
        self._saved_actuator_gains: tuple[np.ndarray, np.ndarray] | None = None
        self.last_commanded_gripper_pct: float | None = None
        self._closed: bool = False

        self.last_raw_front_bgr: np.ndarray | None = None
        self.calibration: dict[str, Any] = {}
        self._H_px_to_m: np.ndarray | None = None
        self._calib_w: int = int(getattr(env, "width", 640))
        self._calib_h: int = int(getattr(env, "height", 480))
        self._plane_abc: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._pinhole: TablePinholeModel | None = None
        self.table_calibrated: bool = False

        # Release any EGL context bound on the caller thread before spinning up the actor.
        _release_egl_context()
        self._actor = _SimThreadExecutor()

        if calibration is None:
            calib = self._actor.run(self._build_empty_table_calibration)
        else:
            calib = calibration
        self._apply_calibration(calib)

    @property
    def is_powered(self) -> bool:
        return self._powered

    def _build_empty_table_calibration(self) -> dict[str, Any]:
        env = self.env
        has_zones = hasattr(env, "set_zones_visible") and callable(getattr(env, "set_zones_visible"))
        saved_zones_visible = bool(getattr(env, "zones_visible", getattr(env, "_zones_visible", True)))
        if has_zones:
            ret = env.set_zones_visible(False)
            if isinstance(ret, bool):
                saved_zones_visible = ret
        try:
            import mujoco
            from sim_env import gripper_pct_to_rad

            calib = build_sim_empty_table_calibration(env)
            saved = env.data.qpos.copy()
            mat = env._mat_geom_id
            alpha = env.model.geom_rgba[mat, 3]
            try:
                for i, addr in enumerate(env._obj_qpos.values()):
                    env.data.qpos[addr:addr + 3] = (-2, 2 + i * .25, -2)
                for joint in ARM_JOINTS:
                    env.data.qpos[env._jnt_qpos[joint]] = np.deg2rad(
                        DEFAULT_HOME_DEG[joint] - env._joint_offset_deg[joint])
                env.data.qpos[env._jnt_qpos["gripper"]] = gripper_pct_to_rad(DEFAULT_HOME_DEG["gripper"])
                env.model.geom_rgba[mat, 3] = 0
                mujoco.mj_forward(env.model, env.data)
                calib["empty_table_bgr"] = env.render_camera("front").copy()
                return calib
            finally:
                env.data.qpos[:] = saved
                env.model.geom_rgba[mat, 3] = alpha
                mujoco.mj_forward(env.model, env.data)
        finally:
            try:
                if has_zones:
                    env.set_zones_visible(saved_zones_visible)
            finally:
                _release_egl_context()

    def _apply_calibration(self, calib: dict[str, Any] | None) -> None:
        self.calibration = dict(calib) if calib is not None else {}
        self._H_px_to_m = None
        self._pinhole = None
        self._calib_w = int(getattr(self.env, "width", 640))
        self._calib_h = int(getattr(self.env, "height", 480))
        self._plane_abc = (0.0, 0.0, 0.0)

        empty = self.calibration.pop("empty_table_bgr", None)
        self.empty_table_bgr = None if empty is None else np.asarray(empty, dtype=np.uint8).copy()
        if not self.calibration:
            self.table_calibrated = False
            return

        if "H" in self.calibration and self.calibration["H"] is not None:
            self._H_px_to_m = np.asarray(self.calibration["H"], dtype=np.float64).reshape(3, 3)

        img_sz = self.calibration.get("image_size")
        if img_sz is not None and len(img_sz) == 2:
            self._calib_w, self._calib_h = int(img_sz[0]), int(img_sz[1])

        abc = self.calibration.get("plane_abc")
        if abc is not None and len(abc) == 3:
            self._plane_abc = (float(abc[0]), float(abc[1]), float(abc[2]))
        elif "table_z" in self.calibration and self.calibration["table_z"] is not None:
            self._plane_abc = (float(self.calibration["table_z"]), 0.0, 0.0)

        pin = self.calibration.get("pinhole")
        if isinstance(pin, TablePinholeModel):
            self._pinhole = pin
        else:
            corners_raw = self.calibration.get("aruco_all_corners_px")
            if corners_raw:
                try:
                    corners = {int(k): np.asarray(v, dtype=np.float64) for k, v in corners_raw.items()}
                    self._pinhole = TablePinholeModel.from_aruco_corners(
                        corners, (self._calib_w, self._calib_h)
                    )
                except Exception:
                    self._pinhole = None
            if self._pinhole is None and self._H_px_to_m is not None:
                try:
                    self._pinhole = TablePinholeModel.from_homography(
                        self._H_px_to_m, (self._calib_w, self._calib_h)
                    )
                except Exception:
                    self._pinhole = None

        self.table_calibrated = self._H_px_to_m is not None

    def table_z(self, x_m: float, y_m: float) -> float:
        """Calibrated non-privileged table plane height z(x, y) in metres."""
        a, b, c = self._plane_abc
        return float(a + b * float(x_m) + c * float(y_m))

    def read_state(self) -> dict[str, Any]:
        """Return strictly non-privileged joint readings, sim clock, and power flag."""

        def _do() -> dict[str, Any]:
            raw_deg = self.env.get_perceived_joint_deg()
            joint_deg = {j: float(raw_deg[j]) for j in ALLOWED_ARM_JOINTS}
            return {
                "joint_deg": joint_deg,
                "sim_time_s": float(self.env._sim_time),
                "powered": bool(self._powered),
            }

        return self._actor.run(_do)

    def capture_cameras(self, names: Sequence[str] = ("front", "wrist")) -> dict[str, np.ndarray]:
        """Render requested RGB cameras (`front`, `wrist`) safely on the EGL-owning thread."""
        cam_names = tuple(names)

        def _do() -> dict[str, np.ndarray]:
            try:
                out: dict[str, np.ndarray] = {}
                for name in cam_names:
                    if name not in ("front", "wrist"):
                        raise ValueError(f"Unsupported camera name: {name!r}")
                    out[name] = self.env.render_camera(name).copy()
                    if name == "front":
                        self.last_raw_front_bgr = out[name].copy()
                return out
            finally:
                _release_egl_context()

        return self._actor.run(_do)

    def capture_snapshot(
        self,
        names: Sequence[str] = ("front", "wrist"),
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
        """Atomically read joint state + sim clock and render cameras in a single actor tick."""
        cam_names = tuple(names)

        def _do() -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
            try:
                raw_deg = self.env.get_perceived_joint_deg()
                joint_deg = {j: float(raw_deg[j]) for j in ALLOWED_ARM_JOINTS}
                t_before = float(self.env._sim_time)
                frames: dict[str, np.ndarray] = {}
                for name in cam_names:
                    if name not in ("front", "wrist"):
                        raise ValueError(f"Unsupported camera name: {name!r}")
                    frames[name] = self.env.render_camera(name).copy()
                    if name == "front":
                        self.last_raw_front_bgr = frames[name].copy()
                t_after = float(self.env._sim_time)
                max_skew = (1.0 / max(1.0, float(getattr(self.env, "control_hz", 20)))) + 1e-6
                if abs(t_after - t_before) > max_skew:
                    raise RuntimeError(
                        f"Camera frame freshness check failed: state/image skew {abs(t_after - t_before):.4f}s."
                    )
                state = {
                    "joint_deg": joint_deg,
                    "sim_time_s": t_after,
                    "powered": bool(self._powered),
                }
                return state, frames, t_after
            finally:
                _release_egl_context()

        return self._actor.run(_do)

    def step_joints_safe(self, target_deg: dict[str, float], steps: int = 1) -> int:
        """Advance physics one control tick at a time, enforcing power & `max_episode_steps`."""
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be non-negative, got {n_steps}")
        if n_steps == 0:
            return 0
        clamped = _clamp_joints(target_deg)

        def _do() -> int:
            if not self._powered:
                raise RuntimeError("Cannot step joints while arm is disabled (powered=False).")
            executed = 0
            for _ in range(n_steps):
                if (
                    self.max_episode_steps is not None
                    and self.episode_steps_executed >= self.max_episode_steps
                ):
                    exc = StepBudgetExceeded(
                        f"Episode step budget exhausted ({self.episode_steps_executed}/{self.max_episode_steps})."
                    )
                    exc.steps_executed = executed  # type: ignore[attr-defined]
                    raise exc
                self.env.step_joints(clamped, steps=1)
                self.last_commanded_gripper_pct = float(clamped["gripper"])
                self.episode_steps_executed += 1
                executed += 1
                if self._step_observer is not None:
                    self._step_observer(self.episode_steps_executed)
            return executed

        return self._actor.run(_do)

    def set_powered(self, powered: bool) -> None:
        """Enable or disable actuator torque in MuJoCo (`disable` truly drops torque)."""
        flag = bool(powered)

        def _do() -> None:
            model = getattr(self.env, "model", None)
            if model is not None and hasattr(model, "actuator_gainprm") and hasattr(model, "actuator_biasprm"):
                if not flag:
                    if self._saved_actuator_gains is None:
                        self._saved_actuator_gains = (
                            model.actuator_gainprm[:, 0].copy(),
                            model.actuator_biasprm[:, 1].copy(),
                        )
                    model.actuator_gainprm[:, 0] = 0.0
                    model.actuator_biasprm[:, 1] = 0.0
                else:
                    if self._saved_actuator_gains is not None:
                        gain0, bias1 = self._saved_actuator_gains
                        model.actuator_gainprm[:, 0] = gain0
                        model.actuator_biasprm[:, 1] = bias1
                        self._saved_actuator_gains = None
            if not flag:
                self.last_commanded_gripper_pct = None
            self._powered = flag

        self._actor.run(_do)

    def sync_goal_to_present(self) -> dict[str, float]:
        """Synchronize actuator goals to current perceived joint positions (anti-whip hold)."""

        def _do() -> dict[str, float]:
            raw_deg = self.env.get_perceived_joint_deg()
            pose = {j: float(raw_deg[j]) for j in ALLOWED_ARM_JOINTS}
            if hasattr(self.env, "data") and hasattr(self.env, "_jnt_qpos"):
                q_ctrl = np.array(
                    [float(self.env.data.qpos[self.env._jnt_qpos[j]]) for j in ALL_JOINTS],
                    dtype=float,
                )
                self.env.data.ctrl[:] = q_ctrl
                delay_q = getattr(self.env, "_delay_queue", None)
                if delay_q is not None:
                    q_len = max(1, len(delay_q))
                    delay_q.clear()
                    for _ in range(q_len):
                        delay_q.append(q_ctrl.copy())
            return pose

        return self._actor.run(_do)

    def get_calibration_projection(self) -> tuple[np.ndarray | None, Any | None, tuple[int, int]]:
        H = self._H_px_to_m
        return (None if H is None else H.copy(), self._pinhole, (self._calib_w, self._calib_h))

    def table_xy_m_to_pixel_norm(self, x_m: float, y_m: float, object_height_m: float = 0.0) -> tuple[float, float]:
        if self._H_px_to_m is None:
            raise RuntimeError("Table homography calibration is not available.")
        uvw = np.linalg.inv(self._H_px_to_m) @ [x_m, y_m, 1.]
        if abs(uvw[2]) < 1e-9:
            raise ValueError("Degenerate inverse projection")
        target = uvw[:2] / uvw[2]
        uv = target.copy()
        if self._pinhole is not None and object_height_m > 1e-4:
            for _ in range(3):
                uv += target - self._pinhole.parallax_correct_pixel(*uv, height_m=object_height_m)
        x, y = np.clip(uv * 1000 / [self._calib_w, self._calib_h], 0, 1000)
        return float(y), float(x)

    def pixel_to_table_xy_m(
        self,
        y_norm: float,
        x_norm: float,
        object_height_m: float = 0.025,
    ) -> tuple[float, float]:
        """Project normalized [0..1000] front pixel to table (x_m, y_m) via pinhole + homography."""
        if self._H_px_to_m is None:
            raise RuntimeError("Table homography calibration is not available.")
        y_n = float(y_norm)
        x_n = float(x_norm)
        h_m = float(object_height_m)
        if not (math.isfinite(y_n) and math.isfinite(x_n) and math.isfinite(h_m)):
            raise ValueError("Pixel coordinates and object_height_m must be finite.")

        width = float(getattr(self.env, "width", self._calib_w))
        height = float(getattr(self.env, "height", self._calib_h))
        px = (min(1000.0, max(0.0, x_n)) / 1000.0) * width
        py = (min(1000.0, max(0.0, y_n)) / 1000.0) * height

        u_cal = px * (float(self._calib_w) / max(1.0, width))
        v_cal = py * (float(self._calib_h) / max(1.0, height))
        if self._pinhole is not None and h_m > 1e-4:
            u_cal, v_cal = self._pinhole.parallax_correct_pixel(u_cal, v_cal, height_m=h_m)

        vec = self._H_px_to_m @ np.array([u_cal, v_cal, 1.0], dtype=np.float64)
        denom = float(vec[2])
        if abs(denom) < 1e-9:
            raise RuntimeError("Degenerate homography projection (w ~= 0).")
        return float(vec[0] / denom), float(vec[1] / denom)

    def workspace_bounds_mm(self) -> dict[str, list[float]]:
        """Nominal safe tabletop Cartesian bounds in SO-101 base frame (mm)."""
        return {
            "x_mm": [120.0, 340.0],
            "y_mm": [-200.0, 200.0],
            "z_mm": [4.0, 260.0],
        }

    def run_on_actor(self, fn: Callable[[], Any]) -> Any:
        """Execute an evaluator-owned setup/reset callback on the single MuJoCo actor thread."""
        return self._actor.run(fn)

    def refresh_calibration(self) -> None:
        self.last_raw_front_bgr = None
        self._apply_calibration(self._actor.run(self._build_empty_table_calibration))

    def reset_episode_state(
        self,
        *,
        max_episode_steps: int | None = None,
        step_observer: Callable[[int], None] | None = None,
        rebuild_calibration: bool = True,
        calibration: dict[str, Any] | None = None,
    ) -> None:
        """Reset per-episode step budget/observer and refresh non-privileged table calibration."""
        self.episode_steps_executed = 0
        self.max_episode_steps = max_episode_steps
        self._step_observer = step_observer
        self._saved_actuator_gains = None
        self.last_commanded_gripper_pct = None
        self.last_raw_front_bgr = None
        if not rebuild_calibration and calibration is None:
            return
        if calibration is None:
            calib = self._actor.run(self._build_empty_table_calibration)
        else:
            calib = calibration
        self._apply_calibration(calib)

    def floor_clearances_m(
        self,
        q_arm: np.ndarray,
        start_pct: float,
        end_pct: float,
    ) -> dict[str, float]:
        """Compute clearances (m) above calibrated table plane for key arm links and rotary jaw arc."""
        q5 = np.asarray(q_arm, dtype=float)[:5]
        frames = self.kin.frames(q5)
        clearances: dict[str, float] = {}
        for label, frame_name, margin in (
            ("fixed_jaw", "gripper_frame_joint", FLOOR_MARGIN_M),
            ("wrist_flex", "wrist_flex", WRIST_FLOOR_MARGIN_M),
            ("elbow_flex", "elbow_flex", ELBOW_FLOOR_MARGIN_M),
        ):
            x, y, z = frames[frame_name][:3, 3]
            clearances[label] = float(z - self.table_z(float(x), float(y)) - margin)

        base_z = self.table_z(0.0, 0.0)
        normal = np.array(
            [base_z - self.table_z(1.0, 0.0), base_z - self.table_z(0.0, 1.0), 1.0],
            dtype=float,
        )
        n_norm = float(np.linalg.norm(normal))
        if n_norm > 1e-12:
            normal = normal / n_norm
        local_normal = frames["wrist_roll"][:3, :3].T @ normal
        clearances["moving_jaw_arc"] = float(
            clearances["fixed_jaw"]
            + self.kin.jaw_arc_min(local_normal, float(start_pct), float(end_pct), GRIPPER_SPAN_DEG)
        )
        return clearances

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        def _cleanup_renderers() -> None:
            for attr in ("_renderer", "_calib_renderer"):
                r = getattr(self.env, attr, None)
                if r is not None:
                    try:
                        r.close()
                    except Exception:
                        pass
                    setattr(self.env, attr, None)
            _release_egl_context()

        try:
            self._actor.run(_cleanup_renderers)
        except Exception:
            pass
        self._actor.close()

    def __enter__(self) -> "SimRobotBackend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def safe_rehome_backend(
    backend: SimRobotBackend,
    home_deg: dict[str, float] = DEFAULT_HOME_DEG,
    *,
    is_fenced: Callable[[], bool],
    max_steps: int | None = None,
    open_gripper: bool = True,
    speed_scale: float = 1.0,
) -> tuple[int, bool, str | None]:
    """Lift first if low above table, then floor-guarded slew to `home_deg`.

    Returns `(steps_executed, fenced, error_message_or_none)`.
    """
    st_init = backend.read_state()["joint_deg"]
    cmd: dict[str, float] = {j: float(st_init[j]) for j in ALL_JOINTS}
    if not open_gripper and backend.last_commanded_gripper_pct is not None:
        cmd["gripper"] = float(backend.last_commanded_gripper_pct)

    total_steps = 0
    max_arm_step = 4.5 * float(speed_scale)
    max_grip_step = 12.0 * float(speed_scale)

    def _guarded_slew(
        cur_cmd: dict[str, float],
        target_deg: dict[str, float],
        settle_ticks: int,
    ) -> tuple[dict[str, float], int, bool, str | None]:
        target = _clamp_joints(target_deg)
        c = dict(cur_cmd)
        q_start = np.array([c[j] for j in ARM_JOINTS], dtype=float)
        start_clrs = backend.floor_clearances_m(q_start, c["gripper"], c["gripper"])
        steps = 0

        init_arm_delta = max(abs(target[j] - c[j]) for j in ARM_JOINTS)
        init_grip_delta = abs(target["gripper"] - c["gripper"])
        needed = max(
            1,
            int(math.ceil(init_arm_delta / max(1e-6, max_arm_step))) + 16,
            int(math.ceil(init_grip_delta / max(1e-6, max_grip_step))) + 16,
        )
        eff_max = min(640, needed)

        for _ in range(eff_max):
            if is_fenced():
                return c, steps, True, None
            arm_deltas = {j: target[j] - c[j] for j in ARM_JOINTS}
            max_arm_delta = max(abs(v) for v in arm_deltas.values())
            grip_delta = target["gripper"] - c["gripper"]
            if max_arm_delta < 0.05 and abs(grip_delta) < 0.1:
                break
            if max_steps is not None and (total_steps + steps) >= int(max_steps):
                return c, steps, False, f"Safe rehome exhausted max_steps={int(max_steps)} budget."

            arm_alpha = min(1.0, max_arm_step / max_arm_delta) if max_arm_delta > 1e-9 else 1.0
            next_c = {j: c[j] + arm_alpha * arm_deltas[j] for j in ARM_JOINTS}
            grip_step = max(-max_grip_step, min(max_grip_step, grip_delta))
            next_c["gripper"] = float(min(100.0, max(0.0, c["gripper"] + grip_step)))
            next_c = _clamp_joints(next_c)

            q_next = np.array([next_c[j] for j in ARM_JOINTS], dtype=float)
            clrs = backend.floor_clearances_m(q_next, c["gripper"], next_c["gripper"])
            for label, clr in clrs.items():
                thresh = min(0.0, start_clrs[label])
                if clr < thresh - FLOOR_TOL_M:
                    return (
                        c,
                        steps,
                        False,
                        f"Floor guard refused rehome step on {label} ({clr*1000.0:.1f} mm clearance).",
                    )
            try:
                backend.step_joints_safe(next_c, steps=1)
            except StepBudgetExceeded as exc:
                exc.steps_executed = total_steps + steps  # type: ignore[attr-defined]
                raise
            c = next_c
            steps += 1

        for _ in range(max(0, int(settle_ticks))):
            if is_fenced():
                return c, steps, True, None
            if max_steps is not None and (total_steps + steps) >= int(max_steps):
                break
            st_now = backend.read_state()["joint_deg"]
            if (
                max(abs(target[j] - float(st_now[j])) for j in ARM_JOINTS) < 1.0
                and abs(target["gripper"] - float(st_now["gripper"])) < 2.0
            ):
                break
            try:
                backend.step_joints_safe(c, steps=1)
            except StepBudgetExceeded as exc:
                exc.steps_executed = total_steps + steps  # type: ignore[attr-defined]
                raise
            steps += 1

        return c, steps, False, None

    # 1. Lift first if low above table so joint-space rehome never sweeps across the table or placed objects
    q_cur = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
    cur_tcp = backend.kin.tcp(q_cur)
    cur_z_above = float(cur_tcp[2]) - backend.table_z(float(cur_tcp[0]), float(cur_tcp[1]))
    if cur_z_above < SAFE_REHOME_LOW_Z_M:
        lift_target = np.array(
            [
                float(cur_tcp[0]),
                float(cur_tcp[1]),
                backend.table_z(float(cur_tcp[0]), float(cur_tcp[1])) + SAFE_REHOME_LIFT_Z_M,
            ],
            dtype=float,
        )
        q_lift, pe, _ = backend.kin.ik(lift_target, q_cur, float(q_cur[4]), ARM_LIMITS, point_down=True)
        if pe > 0.015:
            q_lift, pe, _ = backend.kin.ik(lift_target, q_cur, float(q_cur[4]), ARM_LIMITS, point_down=False)
        if q_lift is None or not np.all(np.isfinite(q_lift)) or not pe <= 0.020:
            return total_steps, False, "Safe lift IK failed; Home motion refused."
        else:
            lift_deg = {j: float(q_lift[i]) for i, j in enumerate(ARM_JOINTS)}
            lift_deg["gripper"] = float(cmd["gripper"])
            cmd, n_lift, fenced, err = _guarded_slew(cmd, lift_deg, settle_ticks=1)
            total_steps += n_lift
            if fenced or err is not None:
                return total_steps, fenced, err

    # 2. Floor-guarded slew to target home_deg
    home_target = {j: float(home_deg[j]) for j in ARM_JOINTS}
    home_target["gripper"] = float(home_deg["gripper"]) if open_gripper else float(cmd["gripper"])
    cmd, n_home, fenced, err = _guarded_slew(cmd, home_target, settle_ticks=2)
    total_steps += n_home
    return total_steps, fenced, err


class _JobLedger:
    """Durable SQLite (or in-memory) ledger of admitted `JobRunRecord` entries."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._conn: sqlite3.Connection | None = None
        self._by_run_id: dict[str, JobRunRecord] = {}
        self._run_id_by_req_id: dict[str, str] = {}

        if db_path is not None:
            path = Path(db_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_runs (
                    run_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    request_fingerprint TEXT NOT NULL,
                    phase TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    updated_at_s REAL NOT NULL
                )
                """
            )
            self._conn.commit()
            rows = self._conn.execute("SELECT record_json FROM job_runs").fetchall()
            for (rec_json,) in rows:
                rec = JobRunRecord.model_validate_json(rec_json)
                self._by_run_id[rec.run_id] = rec
                self._run_id_by_req_id[rec.request_id] = rec.run_id

    def get_by_request_id(self, request_id: str) -> JobRunRecord | None:
        run_id = self._run_id_by_req_id.get(request_id)
        if run_id is None:
            return None
        rec = self._by_run_id.get(run_id)
        return None if rec is None else rec.model_copy(deep=True)

    def get_by_run_id(self, run_id: str) -> JobRunRecord | None:
        rec = self._by_run_id.get(run_id)
        return None if rec is None else rec.model_copy(deep=True)

    def upsert(self, record: JobRunRecord) -> None:
        copied = record.model_copy(deep=True)
        self._by_run_id[copied.run_id] = copied
        self._run_id_by_req_id[copied.request_id] = copied.run_id
        if self._conn is not None:
            self._conn.execute(
                """
                INSERT INTO job_runs (run_id, request_id, request_fingerprint, phase, record_json, updated_at_s)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    phase = excluded.phase,
                    record_json = excluded.record_json,
                    updated_at_s = excluded.updated_at_s
                """,
                (
                    copied.run_id,
                    copied.request_id,
                    copied.request_fingerprint,
                    copied.phase.value,
                    copied.model_dump_json(),
                    time.time(),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class RuaRuntime:
    """Thread-safe server-owned typed-job runtime with revision fencing and durable ledger."""

    def __init__(
        self,
        backend: SimRobotBackend,
        *,
        tool_profile: ToolProfile = ToolProfile.GEOMETRIC_ONLY,
        db_path: Path | str | None = None,
        act_skill_runner: Callable[[SimRobotBackend, ActPickSkillStep, Callable[[], bool]], StepReceipt] | None = None,
        home_deg: dict[str, float] | None = None,
    ) -> None:
        self.backend = backend
        self.tool_profile = tool_profile
        self.home_deg: dict[str, float] = dict(home_deg or DEFAULT_HOME_DEG)
        self._act_skill_runner = act_skill_runner

        self._lock = threading.RLock()
        self.mode: ArmMode = ArmMode.DISABLED
        self.revision: int = 0
        self._last_raw_front_bgr: np.ndarray | None = None
        self._last_raw_front_obs_seq: int | None = None
        self._job_front = None
        self._job_marks = []
        self.obs_seq: int = 0
        self.fencing_token: int = 0
        self.act_skill_invocations: int = 0

        self._db_path: Path | str | None = db_path
        self._ledger = _JobLedger(db_path)
        self._active_run_id: str | None = None
        self._active_thread: threading.Thread | None = None
        self._active_cancel_event: threading.Event | None = None
        self._active_stop_mode: str | None = None
        self._run_events: dict[str, threading.Event] = {}
        self._last_job_camera_metas: dict[Literal["front", "wrist"], CameraFrameMeta] = {}
        self._last_job_raw_obs: dict[str, Any] | None = None
        self._last_job_summary: dict[str, Any] | None = None

    # --- Geometry helpers ---

    def _jaw_offset_for_opening(self, opening_01: float, *, continuous: bool = False) -> tuple[float, float, float]:
        op = max(0.0, min(1.0, float(opening_01)))
        if continuous or op >= OPEN_JAW_OFFSET_THRESHOLD:
            span_fn = getattr(self.backend, "gripper_span_deg", None)
            span_deg = float(span_fn()) if callable(span_fn) else GRIPPER_SPAN_DEG
            mid_x = self.backend.kin.jaw_kinematics(op * 100.0, span_deg=span_deg)["mid_x_m"]
            return (float(mid_x), 0.0, 0.0)
        return (0.0, 0.0, 0.0)

    def _check_workspace_bounds(
        self,
        xyz_m: np.ndarray,
        *,
        enforce_all: bool = True,
    ) -> str | None:
        bounds = self.backend.workspace_bounds_mm()
        x_mm, y_mm, z_mm = float(xyz_m[0]) * 1000.0, float(xyz_m[1]) * 1000.0, float(xyz_m[2]) * 1000.0
        x_lo, x_hi = float(bounds["x_mm"][0]), float(bounds["x_mm"][1])
        y_lo, y_hi = float(bounds["y_mm"][0]), float(bounds["y_mm"][1])
        z_lo, z_hi = float(bounds["z_mm"][0]), float(bounds["z_mm"][1])
        if x_mm < x_lo:
            return (
                f"Target ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm violates inner base clearance "
                f"(x_mm={x_mm:.1f} < {x_lo:.1f} mm)."
            )
        if enforce_all and (
            x_mm > x_hi or y_mm < y_lo or y_mm > y_hi or z_mm < z_lo or z_mm > z_hi
        ):
            return (
                f"Target ({x_mm:.1f}, {y_mm:.1f}, {z_mm:.1f}) mm outside workspace_bounds_mm "
                f"(x:[{x_lo:.0f},{x_hi:.0f}], y:[{y_lo:.0f},{y_hi:.0f}], z:[{z_lo:.0f},{z_hi:.0f}])."
            )
        return None

    def _build_arm_state(self, raw_obs: dict[str, Any] | None = None) -> WhitelistedArmState:
        obs = raw_obs if raw_obs is not None else self.backend.read_state()
        joint_deg = {j: float(obs["joint_deg"][j]) for j in ALLOWED_ARM_JOINTS}
        q5 = np.array([joint_deg[j] for j in ARM_JOINTS], dtype=float)
        tcp_m = self.backend.kin.tcp(q5)
        tilt_deg = float(self.backend.kin.tilt_from_down_deg(q5))
        with self._lock:
            return WhitelistedArmState(
                mode=self.mode,
                revision=self.revision,
                sim_time_s=float(obs["sim_time_s"]),
                measured_joint_deg=joint_deg,
                gripper_opening=max(0.0, min(1.0, joint_deg["gripper"] / 100.0)),
                perceived_tcp_mm=[float(tcp_m[0] * 1000.0), float(tcp_m[1] * 1000.0), float(tcp_m[2] * 1000.0)],
                tilt_from_down_deg=tilt_deg,
                table_calibrated=bool(self.backend.table_calibrated),
                active_run_id=self._active_run_id,
            )

    def _stop_active_job(
        self,
        *,
        stop_mode: str,
        reason: str,
        target_run_id: str | None = None,
        join_timeout_s: float = 10.0,
    ) -> None:
        with self._lock:
            run_id = self._active_run_id
            if target_run_id is not None and run_id != target_run_id:
                return
            self.fencing_token += 1
            thread = self._active_thread
            cancel_ev = self._active_cancel_event
            if run_id is not None:
                self._active_stop_mode = stop_mode
                rec = self._ledger.get_by_run_id(run_id)
                if rec is not None and not rec.phase.is_terminal:
                    rec.phase = JobRunPhase.CANCELING if stop_mode == "cancel" else JobRunPhase.STOPPING
                    if reason and not rec.error:
                        rec.error = reason
                    self._ledger.upsert(rec)
                if cancel_ev is not None:
                    cancel_ev.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=join_timeout_s)
        with self._lock:
            self.backend.last_commanded_gripper_pct = None

    # --- Control & Observation ---

    def control(self, req: ControlCommandRequest) -> WhitelistedArmState:
        """Execute lifecycle commands (`enable`, `disable`, `stop`, `clear_fault`)."""
        cmd = req.command
        if cmd == "enable":
            with self._lock:
                # Never clobber an actively moving job's ctrl / delay queue
                if self._active_run_id is None and self.mode != ArmMode.MOVING:
                    on_enable = getattr(self.backend, "on_runtime_enable", None)
                    if callable(on_enable):
                        on_enable()
                    else:
                        self.backend.sync_goal_to_present()
                        self.backend.set_powered(True)
                    if self.mode == ArmMode.DISABLED:
                        self.mode = ArmMode.HOLDING
                    self.revision += 1
            return self._build_arm_state()

        if cmd == "disable":
            self._stop_active_job(stop_mode="disable", reason=req.reason or "arm_disabled")
            with self._lock:
                self.backend.set_powered(False)
                self.mode = ArmMode.DISABLED
                self.revision += 1
            return self._build_arm_state()

        if cmd == "stop":
            self._stop_active_job(stop_mode="stop", reason=req.reason or "arm_stopped")
            with self._lock:
                self.backend.last_commanded_gripper_pct = None
                on_stop = getattr(self.backend, "on_runtime_stop", None)
                if callable(on_stop):
                    on_stop()
                    self.mode = ArmMode.HOLDING if self.backend.is_powered else ArmMode.DISABLED
                else:
                    self.backend.sync_goal_to_present()
                    self.backend.set_powered(True)
                    self.mode = ArmMode.HOLDING
                self.revision += 1
            return self._build_arm_state()

        if cmd == "clear_fault":
            with self._lock:
                self.backend.last_commanded_gripper_pct = None
                if self.mode == ArmMode.FAULTED:
                    self.mode = ArmMode.HOLDING if self.backend.is_powered else ArmMode.DISABLED
                self.revision += 1
            return self._build_arm_state()

        raise ValueError(f"Unknown control command: {cmd!r}")

    def get_last_raw_front_bgr(self) -> tuple[int | None, np.ndarray | None]:
        with self._lock:
            frame = self._last_raw_front_bgr
            return self._last_raw_front_obs_seq, None if frame is None else frame.copy()

    def get_calibration_projection(self):
        return self.backend.get_calibration_projection()

    def _detect_marks(self, front):
        custom_detect = getattr(self.backend, "detect_scene_marks", None)
        if callable(custom_detect):
            return custom_detect(front)
        empty = getattr(self.backend, "empty_table_bgr", None)
        if front is None or empty is None or not self.backend.table_calibrated:
            return []
        H, pin, size = self.get_calibration_projection()
        return detect_scene_marks(front, empty, H, pin, calib_size=size)

    def observe(self, source: Literal["current", "last_job_run"] = "current") -> WhitelistedObservation:
        """Return a strictly whitelisted observation with atomic JPEG front/wrist snapshots."""
        with self._lock:
            front, marks = self._job_front, self._job_marks
            cached_cams = dict(self._last_job_camera_metas) if source == "last_job_run" else {}
            cached_raw = dict(self._last_job_raw_obs) if (source == "last_job_run" and self._last_job_raw_obs is not None) else None

        eff_source: Literal["current", "last_job_run"] = source
        cameras: dict[Literal["front", "wrist"], CameraFrameMeta] = {}
        if source == "last_job_run" and cached_cams and cached_raw is not None:
            raw_obs = cached_raw
            cameras = {k: v.model_copy(deep=True) for k, v in cached_cams.items()}
        else:
            eff_source = "current"
            raw_obs, frames, captured_at_s = self.backend.capture_snapshot(("front", "wrist"))
            front = frames["front"]
            marks = self._detect_marks(front)
            for cam_name in ("front", "wrist"):
                frame = frames[cam_name]
                h, w = frame.shape[:2]
                cameras[cam_name] = CameraFrameMeta(
                    name=cam_name,
                    width=int(w),
                    height=int(h),
                    captured_at_s=captured_at_s,
                    jpeg_base64=_encode_bgr_jpeg_b64(frame),
                )

        joint_deg = raw_obs["joint_deg"]
        q5 = np.array([joint_deg[j] for j in ARM_JOINTS], dtype=float)
        tcp_m = self.backend.kin.tcp(q5)
        perceived_tcp_mm = [float(tcp_m[0] * 1000.0), float(tcp_m[1] * 1000.0), float(tcp_m[2] * 1000.0)]
        tilt_deg = float(self.backend.kin.tilt_from_down_deg(q5))

        with self._lock:
            self.obs_seq += 1
            obs_seq = self.obs_seq
            self._last_raw_front_bgr = front
            self._last_raw_front_obs_seq = obs_seq if front is not None else None
            revision = self.revision
            mode = self.mode
            active_run_id = self._active_run_id
            last_summary = dict(self._last_job_summary) if self._last_job_summary is not None else None

        return sanitize_observation(
            raw_obs=raw_obs,
            obs_seq=obs_seq,
            revision=revision,
            mode=mode,
            perceived_tcp_mm=perceived_tcp_mm,
            tilt_from_down_deg=tilt_deg,
            table_calibrated=self.backend.table_calibrated,
            active_run_id=active_run_id,
            cameras=cameras,
            workspace_bounds_mm=self.backend.workspace_bounds_mm(),
            source=eff_source,
            scene_marks=marks,
            som_obs_seq=obs_seq if front is not None else None,
            last_job_summary=last_summary,
        )

    # --- Pure-math pose preview ---

    def preview_poses(self, req: PosePreviewRequest) -> list[PosePreviewResult]:
        """Evaluate IK reachability and tabletop clearances without stepping physics."""
        state = self.backend.read_state()
        q_seed = np.array([state["joint_deg"][j] for j in ARM_JOINTS], dtype=float)
        cur_grip_pct = float(state["joint_deg"]["gripper"])

        results: list[PosePreviewResult] = []
        for query in req.poses:
            results.append(self._preview_single_pose(query, q_seed, cur_grip_pct))
        return results

    def _preview_single_pose(
        self,
        query: PoseQuery,
        q_seed: np.ndarray,
        cur_grip_pct: float,
    ) -> PosePreviewResult:
        if query.x_mm is not None and query.y_mm is not None and query.z_mm is not None:
            x_m = float(query.x_mm) / 1000.0
            y_m = float(query.y_mm) / 1000.0
            z_m = float(query.z_mm) / 1000.0
        else:
            assert (
                query.y_norm is not None
                and query.x_norm is not None
                and query.z_above_table_mm is not None
            )
            try:
                x_m, y_m = self.backend.pixel_to_table_xy_m(
                    query.y_norm,
                    query.x_norm,
                    object_height_m=float(query.object_height_mm) / 1000.0,
                )
            except Exception as exc:
                return PosePreviewResult(
                    reachable=False,
                    rejection_reason=RejectionReason.INVALID_TARGET,
                    advice=f"Pixel-to-table projection failed: {exc}",
                )
            z_m = self.backend.table_z(x_m, y_m) + float(query.z_above_table_mm) / 1000.0

        resolved_xyz_mm = [round(x_m * 1000.0, 2), round(y_m * 1000.0, 2), round(z_m * 1000.0, 2)]
        eff_open = float(query.gripper_opening) if query.gripper_opening is not None else (cur_grip_pct / 100.0)
        target_pct = eff_open * 100.0
        jaw_off = self._jaw_offset_for_opening(eff_open)
        point_down = query.approach == "down"

        q_sol, pos_err_m, tilt_err_deg = self.backend.kin.ik(
            [x_m, y_m, z_m],
            q_seed,
            float(query.jaw_yaw_deg),
            ARM_LIMITS,
            point_down=point_down,
            jaw_offset_m=jaw_off,
        )
        actual_tilt_deg = float(self.backend.kin.tilt_from_down_deg(q_sol))
        clearances = self.backend.floor_clearances_m(q_sol, target_pct, target_pct)
        min_label = min(clearances, key=lambda k: clearances[k])
        min_clr_m = float(clearances[min_label])

        pos_err_mm = round(pos_err_m * 1000.0, 2)
        tilt_out = round(actual_tilt_deg, 2)
        clr_mm = round(min_clr_m * 1000.0, 2)

        if pos_err_m > MAX_IK_POS_ERR_M:
            return PosePreviewResult(
                reachable=False,
                pos_err_mm=pos_err_mm,
                tilt_from_down_deg=tilt_out,
                min_floor_clearance_mm=clr_mm,
                resolved_xyz_mm=resolved_xyz_mm,
                rejection_reason=RejectionReason.UNREACHABLE,
                advice=(
                    f"Target exceeds IK tolerance (pos_err={pos_err_mm:.1f} mm > 6.0 mm). "
                    "Move closer to x=[140..300] mm, y=[-160..160] mm, or adjust z_mm / jaw_yaw_deg."
                ),
            )
        if point_down and tilt_err_deg > MAX_DOWN_TILT_DEG:
            return PosePreviewResult(
                reachable=False,
                pos_err_mm=pos_err_mm,
                tilt_from_down_deg=tilt_out,
                min_floor_clearance_mm=clr_mm,
                resolved_xyz_mm=resolved_xyz_mm,
                rejection_reason=RejectionReason.UNREACHABLE,
                advice=(
                    f"Top-down tilt {tilt_out:.1f} deg exceeds 30.0 deg limit. "
                    "Increase z_mm, move closer to workspace center, or set approach='any'."
                ),
            )
        if min_clr_m < -FLOOR_TOL_M:
            needed_mm = max(2.0, -min_clr_m * 1000.0 + 2.0)
            return PosePreviewResult(
                reachable=False,
                pos_err_mm=pos_err_mm,
                tilt_from_down_deg=tilt_out,
                min_floor_clearance_mm=clr_mm,
                resolved_xyz_mm=resolved_xyz_mm,
                rejection_reason=RejectionReason.FLOOR_VIOLATION,
                advice=(
                    f"Floor clearance violation on {min_label} ({clr_mm:.1f} mm). "
                    f"Raise z by at least {needed_mm:.1f} mm."
                ),
            )
        return PosePreviewResult(
            reachable=True,
            pos_err_mm=pos_err_mm,
            tilt_from_down_deg=tilt_out,
            min_floor_clearance_mm=clr_mm,
            resolved_xyz_mm=resolved_xyz_mm,
            rejection_reason=None,
            advice="Pose is reachable and clears tabletop margins.",
        )

    # --- Pre-compilation & Job Submission ---

    def _reject_record(
        self,
        req: SubmitJobRequest,
        fp: str,
        reason: RejectionReason,
        error: str,
        now_s: float,
    ) -> JobRunRecord:
        return JobRunRecord(
            run_id=f"rej-{uuid.uuid4().hex[:12]}",
            request_id=req.request_id,
            request_fingerprint=fp,
            purpose=req.purpose,
            phase=JobRunPhase.CANCELED,
            expected_revision=req.expected_revision,
            obs_seq=req.obs_seq,
            start_revision=self.revision,
            end_revision=self.revision,
            rejection_reason=reason,
            error=error,
            started_at_s=now_s,
            finished_at_s=now_s,
        )

    def _validate_steps_before_admission(
        self,
        req: SubmitJobRequest,
        cur_joint_deg: dict[str, float],
    ) -> tuple[RejectionReason, str] | None:
        planned_q5 = np.array([cur_joint_deg[j] for j in ARM_JOINTS], dtype=float)
        meas_grip_pct = float(cur_joint_deg["gripper"])
        planned_grip_pct = (
            float(self.backend.last_commanded_gripper_pct)
            if self.backend.last_commanded_gripper_pct is not None
            else meas_grip_pct
        )

        for idx, step in enumerate(req.steps):
            if isinstance(step, ActPickSkillStep):
                if self.tool_profile != ToolProfile.HYBRID_ACT_SKILL:
                    return (
                        RejectionReason.POLICY_DISABLED,
                        f"Step {idx}: act_pick_skill is disabled under tool_profile={self.tool_profile.value!r}.",
                    )
                if self._act_skill_runner is None:
                    return (
                        RejectionReason.POLICY_DISABLED,
                        f"Step {idx}: act_pick_skill runner is not configured.",
                    )
                continue

            if isinstance(step, MovePoseStep):
                eff_open = (
                    float(step.gripper_opening)
                    if step.gripper_opening is not None
                    else (planned_grip_pct / 100.0)
                )
                target_grip_pct = eff_open * 100.0
                jaw_off = (
                    self._jaw_offset_for_opening(max(eff_open, meas_grip_pct / 100.0), continuous=True)
                    if step.gripper_opening is None
                    else self._jaw_offset_for_opening(eff_open)
                )
                point_down = step.approach == "down"
                pts_m = [
                    np.array([wp[0] / 1000.0, wp[1] / 1000.0, wp[2] / 1000.0], dtype=float)
                    for wp in step.waypoints_mm
                ]
                pts_m.append(
                    np.array([step.x_mm / 1000.0, step.y_mm / 1000.0, step.z_mm / 1000.0], dtype=float)
                )

                for wp_idx, xyz_m in enumerate(pts_m):
                    bounds_err = self._check_workspace_bounds(xyz_m, enforce_all=False)
                    if bounds_err is not None:
                        return (
                            RejectionReason.INVALID_TARGET,
                            f"Step {idx} point {wp_idx}: {bounds_err}",
                        )
                    q_sol, pos_err_m, tilt_err_deg = self.backend.kin.ik(
                        xyz_m,
                        planned_q5,
                        float(step.jaw_yaw_deg),
                        ARM_LIMITS,
                        point_down=point_down,
                        jaw_offset_m=jaw_off,
                    )
                    if pos_err_m > MAX_IK_POS_ERR_M or (point_down and tilt_err_deg > MAX_DOWN_TILT_DEG):
                        return (
                            RejectionReason.UNREACHABLE,
                            (
                                f"Step {idx} point {wp_idx}: unreachable "
                                f"(pos_err={pos_err_m*1000.0:.1f} mm, tilt={tilt_err_deg:.1f} deg)."
                            ),
                        )
                    cur_clrs = self.backend.floor_clearances_m(planned_q5, planned_grip_pct, planned_grip_pct)
                    clrs = self.backend.floor_clearances_m(q_sol, target_grip_pct, target_grip_pct)
                    cur_z = float(self.backend.kin.tcp(planned_q5)[2])
                    moving_up = float(self.backend.kin.tcp(q_sol)[2]) > cur_z + 0.002
                    for label, clr in clrs.items():
                        thresh = min(0.0, cur_clrs[label]) if moving_up else 0.0
                        if clr < thresh - FLOOR_TOL_M:
                            return (
                                RejectionReason.FLOOR_VIOLATION,
                                f"Step {idx} point {wp_idx}: floor violation on {label} ({clr*1000.0:.1f} mm).",
                            )
                    planned_q5 = q_sol
                    planned_grip_pct = target_grip_pct
                    if step.gripper_opening is not None and target_grip_pct > meas_grip_pct:
                        meas_grip_pct = target_grip_pct
                continue

            if isinstance(step, MovePixelStep):
                try:
                    x_m, y_m = self.backend.pixel_to_table_xy_m(
                        step.y_norm,
                        step.x_norm,
                        object_height_m=float(step.object_height_mm) / 1000.0,
                    )
                except Exception as exc:
                    return (
                        RejectionReason.INVALID_TARGET,
                        f"Step {idx}: move_pixel projection failed: {exc}",
                    )
                z_m = self.backend.table_z(x_m, y_m) + float(step.z_above_table_mm) / 1000.0
                eff_open = (
                    float(step.gripper_opening)
                    if step.gripper_opening is not None
                    else (planned_grip_pct / 100.0)
                )
                target_grip_pct = eff_open * 100.0
                jaw_off = (
                    self._jaw_offset_for_opening(max(eff_open, meas_grip_pct / 100.0), continuous=True)
                    if step.gripper_opening is None
                    else self._jaw_offset_for_opening(eff_open)
                )
                q_sol, pos_err_m, tilt_err_deg = self.backend.kin.ik(
                    [x_m, y_m, z_m],
                    planned_q5,
                    float(step.jaw_yaw_deg),
                    ARM_LIMITS,
                    point_down=True,
                    jaw_offset_m=jaw_off,
                )
                if pos_err_m > MAX_IK_POS_ERR_M or tilt_err_deg > MAX_DOWN_TILT_DEG:
                    return (
                        RejectionReason.UNREACHABLE,
                        (
                            f"Step {idx}: move_pixel target ({x_m*1000:.1f}, {y_m*1000:.1f}, {z_m*1000:.1f}) mm "
                            f"unreachable (pos_err={pos_err_m*1000.0:.1f} mm, tilt={tilt_err_deg:.1f} deg)."
                        ),
                    )
                cur_clrs = self.backend.floor_clearances_m(planned_q5, planned_grip_pct, planned_grip_pct)
                clrs = self.backend.floor_clearances_m(q_sol, target_grip_pct, target_grip_pct)
                cur_z = float(self.backend.kin.tcp(planned_q5)[2])
                moving_up = float(self.backend.kin.tcp(q_sol)[2]) > cur_z + 0.002
                for label, clr in clrs.items():
                    thresh = min(0.0, cur_clrs[label]) if moving_up else 0.0
                    if clr < thresh - FLOOR_TOL_M:
                        return (
                            RejectionReason.FLOOR_VIOLATION,
                            f"Step {idx}: floor violation on {label} ({clr*1000.0:.1f} mm).",
                        )
                planned_q5 = q_sol
                planned_grip_pct = target_grip_pct
                if step.gripper_opening is not None and target_grip_pct > meas_grip_pct:
                    meas_grip_pct = target_grip_pct
                continue

            if isinstance(step, MoveRelativeStep):
                cur_tcp = self.backend.kin.tcp(planned_q5)
                target_xyz = cur_tcp + np.array([step.dx_mm, step.dy_mm, step.dz_mm], dtype=float) / 1000.0
                bounds_err = self._check_workspace_bounds(target_xyz, enforce_all=True)
                if bounds_err is not None:
                    return (
                        RejectionReason.INVALID_TARGET,
                        f"Step {idx}: move_relative {bounds_err}",
                    )
                target_yaw = float(np.clip(float(planned_q5[4]) + float(step.dyaw_deg), -95.0, 95.0))
                target_grip_pct = planned_grip_pct
                point_down = step.approach == "down"
                q_sol, pos_err_m, tilt_err_deg = self.backend.kin.ik(
                    target_xyz,
                    planned_q5,
                    target_yaw,
                    ARM_LIMITS,
                    point_down=point_down,
                    jaw_offset_m=(0.0, 0.0, 0.0),
                )
                if pos_err_m > MAX_IK_POS_ERR_M or (point_down and tilt_err_deg > MAX_DOWN_TILT_DEG):
                    return (
                        RejectionReason.UNREACHABLE,
                        (
                            f"Step {idx}: move_relative target ({target_xyz[0]*1000:.1f}, {target_xyz[1]*1000:.1f}, "
                            f"{target_xyz[2]*1000:.1f}) mm unreachable (pos_err={pos_err_m*1000.0:.1f} mm, tilt={tilt_err_deg:.1f} deg)."
                        ),
                    )
                cur_clrs = self.backend.floor_clearances_m(planned_q5, planned_grip_pct, planned_grip_pct)
                clrs = self.backend.floor_clearances_m(q_sol, target_grip_pct, target_grip_pct)
                cur_z = float(cur_tcp[2])
                moving_up = float(self.backend.kin.tcp(q_sol)[2]) > cur_z + 0.002
                for label, clr in clrs.items():
                    thresh = min(0.0, cur_clrs[label]) if moving_up else 0.0
                    if clr < thresh - FLOOR_TOL_M:
                        return (
                            RejectionReason.FLOOR_VIOLATION,
                            f"Step {idx}: move_relative floor violation on {label} ({clr*1000.0:.1f} mm).",
                        )
                planned_q5 = q_sol
                planned_grip_pct = target_grip_pct
                continue

            if isinstance(step, GripperStep):
                target_grip_pct = float(step.gripper_opening) * 100.0
                cur_clrs = self.backend.floor_clearances_m(planned_q5, planned_grip_pct, planned_grip_pct)
                arc_clrs = self.backend.floor_clearances_m(planned_q5, planned_grip_pct, target_grip_pct)
                opening_up = target_grip_pct > planned_grip_pct + 1.0
                for label, clr in arc_clrs.items():
                    thresh = min(0.0, cur_clrs[label]) if opening_up else 0.0
                    if clr < thresh - FLOOR_TOL_M:
                        return (
                            RejectionReason.FLOOR_VIOLATION,
                            f"Step {idx}: gripper motion violates floor margin on {label} ({clr*1000.0:.1f} mm).",
                        )
                planned_grip_pct = target_grip_pct
                if target_grip_pct > meas_grip_pct:
                    meas_grip_pct = target_grip_pct
                continue

            if isinstance(step, RehomeStep):
                planned_q5 = np.array([self.home_deg[j] for j in ARM_JOINTS], dtype=float)
                if step.open_gripper:
                    planned_grip_pct = float(self.home_deg["gripper"])
                    meas_grip_pct = planned_grip_pct
                continue

        return None

    def _check_admission_preconditions_locked(
        self,
        req: SubmitJobRequest,
        fp: str,
        now: float,
    ) -> tuple[JobRunRecord, int] | None:
        existing = self._ledger.get_by_request_id(req.request_id)
        if existing is not None:
            if existing.request_fingerprint == fp:
                return existing, 200
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.IDEMPOTENCY_CONFLICT,
                    f"request_id {req.request_id!r} already used with a different request payload.",
                    now,
                ),
                409,
            )
        if self.mode == ArmMode.DISABLED:
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.NOT_ENABLED,
                    "Arm is disabled; call enable before submitting jobs.",
                    now,
                ),
                409,
            )
        if self.mode == ArmMode.FAULTED:
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.NOT_ENABLED,
                    "Arm is faulted; call clear_fault before submitting jobs.",
                    now,
                ),
                409,
            )
        if self._active_run_id is not None or self.mode == ArmMode.MOVING:
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.ARM_BUSY,
                    f"Arm is currently executing run {self._active_run_id!r}.",
                    now,
                ),
                409,
            )
        if req.expected_revision is not None and req.expected_revision != self.revision:
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.STALE_REVISION,
                    f"expected_revision={req.expected_revision} does not match current revision={self.revision}.",
                    now,
                ),
                409,
            )
        if req.obs_seq is not None and req.obs_seq != self.obs_seq:
            return (
                self._reject_record(
                    req,
                    fp,
                    RejectionReason.STALE_REVISION,
                    f"obs_seq={req.obs_seq} does not match latest observation obs_seq={self.obs_seq}.",
                    now,
                ),
                409,
            )
        return None

    def submit_job(self, req: SubmitJobRequest) -> tuple[JobRunRecord, int]:
        """Admit a typed job with idempotency, revision/obs_seq fencing, and lock-free IK pre-validation."""
        fp = req.canonical_fingerprint()
        now = time.time()

        # Fast-path precondition check under lock
        with self._lock:
            early = self._check_admission_preconditions_locked(req, fp, now)
            if early is not None:
                return early

        # Pre-compile & validate IK / floor safety OUTSIDE _lock so stop/disable never stalls
        cur_state = self.backend.read_state()
        validation_err = self._validate_steps_before_admission(req, cur_state["joint_deg"])
        if validation_err is not None:
            reason, detail = validation_err
            with self._lock:
                return self._reject_record(req, fp, reason, detail, now), 422

        # Re-verify preconditions atomically before committing & starting worker
        with self._lock:
            recheck = self._check_admission_preconditions_locked(req, fp, now)
            if recheck is not None:
                return recheck

            run_id = f"run-{uuid.uuid4().hex[:12]}"
            start_rev = self.revision
            record = JobRunRecord(
                run_id=run_id,
                request_id=req.request_id,
                request_fingerprint=fp,
                purpose=req.purpose,
                phase=JobRunPhase.PREPARING,
                expected_revision=req.expected_revision,
                obs_seq=req.obs_seq,
                start_revision=start_rev,
                started_at_s=now,
            )
            self._ledger.upsert(record)

            self.revision += 1
            self.mode = ArmMode.MOVING
            record.phase = JobRunPhase.DISPATCH_INTENT
            self._ledger.upsert(record)

            token = self.fencing_token
            cancel_event = threading.Event()
            done_event = threading.Event()
            self._active_run_id = run_id
            self._active_cancel_event = cancel_event
            self._active_stop_mode = None
            self._run_events[run_id] = done_event

            worker = threading.Thread(
                target=self._execute_job,
                args=(run_id, req, token, cancel_event, done_event),
                name=f"rua-job-{run_id}",
                daemon=True,
            )
            self._active_thread = worker
            response_copy = record.model_copy(deep=True)
            worker.start()
            return response_copy, 202

    # --- Server-owned asynchronous execution ---

    def _achieved_pose_summary(self) -> tuple[list[float], float]:
        st = self.backend.read_state()
        jdeg = st["joint_deg"]
        q5 = np.array([jdeg[j] for j in ARM_JOINTS], dtype=float)
        tcp_m = self.backend.kin.tcp(q5)
        tcp_mm = [round(float(tcp_m[0] * 1000.0), 2), round(float(tcp_m[1] * 1000.0), 2), round(float(tcp_m[2] * 1000.0), 2)]
        opening = round(max(0.0, min(1.0, float(jdeg["gripper"]) / 100.0)), 4)
        return tcp_mm, opening

    def _slew_move(
        self,
        prev_cmd: dict[str, float],
        target_deg: dict[str, float],
        *,
        speed_scale: float,
        is_fenced: Callable[[], bool],
        check_floor: bool = True,
        recover_floor: bool = False,
        settle_ticks: int = 3,
        max_ticks: int = 240,
    ) -> tuple[dict[str, float], int, bool]:
        """Smooth `prev_cmd` slew-limited interpolation with per-step floor & fence checks."""
        target = _clamp_joints(target_deg)
        max_arm_step = 4.5 * float(speed_scale)
        max_grip_step = 12.0 * float(speed_scale)

        cmd = dict(prev_cmd)
        q_start = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
        start_clrs = self.backend.floor_clearances_m(q_start, cmd["gripper"], cmd["gripper"])
        steps_executed = 0

        init_arm_delta = max(abs(target[j] - cmd[j]) for j in ARM_JOINTS)
        init_grip_delta = abs(target["gripper"] - cmd["gripper"])
        needed_ticks = max(
            int(max_ticks),
            int(math.ceil(init_arm_delta / max(1e-6, max_arm_step))) + 16,
            int(math.ceil(init_grip_delta / max(1e-6, max_grip_step))) + 16,
        )
        eff_max_ticks = min(640, needed_ticks)

        for _ in range(eff_max_ticks):
            if is_fenced():
                return cmd, steps_executed, True

            arm_deltas = {j: target[j] - cmd[j] for j in ARM_JOINTS}
            max_arm_delta = max(abs(v) for v in arm_deltas.values())
            grip_delta = target["gripper"] - cmd["gripper"]
            if max_arm_delta < 0.05 and abs(grip_delta) < 0.1:
                break

            arm_alpha = min(1.0, max_arm_step / max_arm_delta) if max_arm_delta > 1e-9 else 1.0
            next_cmd = {j: cmd[j] + arm_alpha * arm_deltas[j] for j in ARM_JOINTS}
            grip_step = max(-max_grip_step, min(max_grip_step, grip_delta))
            next_cmd["gripper"] = float(min(100.0, max(0.0, cmd["gripper"] + grip_step)))
            next_cmd = _clamp_joints(next_cmd)

            if check_floor:
                q_next = np.array([next_cmd[j] for j in ARM_JOINTS], dtype=float)
                clrs = self.backend.floor_clearances_m(q_next, cmd["gripper"], next_cmd["gripper"])
                for label, clr in clrs.items():
                    thresh = min(0.0, start_clrs[label]) if recover_floor else 0.0
                    if clr < thresh - FLOOR_TOL_M:
                        raise _FloorGuardError(
                            f"Floor guard refused step on {label} ({clr*1000.0:.1f} mm clearance).",
                            steps_executed=steps_executed,
                        )

            try:
                self.backend.step_joints_safe(next_cmd, steps=1)
            except StepBudgetExceeded as exc:
                exc.steps_executed = steps_executed  # type: ignore[attr-defined]
                raise
            cmd = next_cmd
            steps_executed += 1

        # Brief settle ticks so soft STS3215 servos track to the final target
        for _ in range(max(0, int(settle_ticks))):
            if is_fenced():
                return cmd, steps_executed, True
            st = self.backend.read_state()["joint_deg"]
            arm_err = max(abs(target[j] - float(st[j])) for j in ARM_JOINTS)
            grip_err = abs(target["gripper"] - float(st["gripper"]))
            if arm_err < 1.0 and grip_err < 2.0:
                break
            try:
                self.backend.step_joints_safe(cmd, steps=1)
            except StepBudgetExceeded as exc:
                exc.steps_executed = steps_executed  # type: ignore[attr-defined]
                raise
            steps_executed += 1

        return cmd, steps_executed, False

    def _execute_move_cartesian(
        self,
        step_index: int,
        action_name: str,
        prev_cmd: dict[str, float],
        waypoints_m: list[np.ndarray],
        jaw_yaw_deg: float,
        approach: Literal["down", "any"],
        gripper_opening: float | None,
        speed_scale: float,
        is_fenced: Callable[[], bool],
        *,
        jaw_offset_override: tuple[float, float, float] | None = None,
    ) -> tuple[dict[str, float], StepReceipt, bool]:
        eff_open = float(gripper_opening) if gripper_opening is not None else (prev_cmd["gripper"] / 100.0)
        target_grip_pct = eff_open * 100.0
        if jaw_offset_override is not None:
            jaw_off = jaw_offset_override
        elif gripper_opening is None:
            # Carrying mode: keep commanded grip force (`target_grip_pct`), and smoothly aim the
            # physical mid-jaw object center (`measured_opening`) with zero discontinuity near 0.18!
            meas_open = float(self.backend.read_state()["joint_deg"]["gripper"]) / 100.0
            jaw_off = self._jaw_offset_for_opening(max(eff_open, meas_open), continuous=True)
        else:
            jaw_off = self._jaw_offset_for_opening(eff_open)
        point_down = approach == "down"

        cmd = dict(prev_cmd)
        q_init = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
        init_tcp = self.backend.kin.tcp(q_init)
        start_z_above = float(init_tcp[2]) - self.backend.table_z(float(init_tcp[0]), float(init_tcp[1]))
        total_steps = 0
        fenced = False
        moving_up = False
        target_deg: dict[str, float] = dict(cmd)

        for wp_idx, wp_m in enumerate(waypoints_m):
            if is_fenced():
                fenced = True
                break
            q_seed = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
            q_sol, pos_err_m, tilt_err_deg = self.backend.kin.ik(
                wp_m,
                q_seed,
                float(jaw_yaw_deg),
                ARM_LIMITS,
                point_down=point_down,
                jaw_offset_m=jaw_off,
            )
            if pos_err_m > MAX_IK_POS_ERR_M or (point_down and tilt_err_deg > MAX_DOWN_TILT_DEG):
                tcp_mm, ach_open = self._achieved_pose_summary()
                return (
                    cmd,
                    StepReceipt(
                        step_index=step_index,
                        action=action_name,
                        outcome=KnownCommandOutcome.FAILED,
                        steps_executed=total_steps,
                        achieved_tcp_mm=tcp_mm,
                        achieved_gripper_opening=ach_open,
                        detail=f"IK failed at waypoint {wp_idx} (pos_err={pos_err_m*1000.0:.1f} mm).",
                    ),
                    False,
                )
            target_deg = {j: float(q_sol[i]) for i, j in enumerate(ARM_JOINTS)}
            target_deg["gripper"] = target_grip_pct
            cur_z = float(self.backend.kin.tcp(q_seed)[2])
            moving_up = float(self.backend.kin.tcp(q_sol)[2]) > cur_z + 0.002
            settle = 3 if wp_idx == len(waypoints_m) - 1 else 0
            cmd, n_steps, fenced = self._slew_move(
                cmd,
                target_deg,
                speed_scale=speed_scale,
                is_fenced=is_fenced,
                check_floor=True,
                recover_floor=moving_up,
                settle_ticks=settle,
            )
            total_steps += n_steps
            if fenced:
                break

        # Optional real-hardware encoder-feedback gravity-sag trim (no-op on SimRobotBackend).
        if not fenced and waypoints_m:
            trim_fn = getattr(self.backend, "cartesian_trim_target", None)
            if callable(trim_fn):
                trim_deg = trim_fn(waypoints_m[-1], cmd, float(jaw_yaw_deg), jaw_off, point_down)
                if trim_deg is not None:
                    trim_clamped = _clamp_joints(trim_deg)
                    q_cur = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
                    q_trim = np.array([trim_clamped[j] for j in ARM_JOINTS], dtype=float)
                    trim_up = float(self.backend.kin.tcp(q_trim)[2]) > float(self.backend.kin.tcp(q_cur)[2]) + 0.001
                    cmd, n_trim, fenced = self._slew_move(
                        cmd,
                        trim_clamped,
                        speed_scale=min(0.6, speed_scale),
                        is_fenced=is_fenced,
                        check_floor=True,
                        recover_floor=moving_up or trim_up,
                        settle_ticks=2,
                        max_ticks=16,
                    )
                    total_steps += n_trim
                    target_deg = trim_clamped

        tcp_mm, ach_open = self._achieved_pose_summary()
        cmd_rem = (
            max(abs(target_deg[j] - cmd[j]) for j in ARM_JOINTS)
            if waypoints_m and not fenced
            else 0.0
        )
        truncated = (not fenced) and (cmd_rem > 1.0)

        # Post-lift 6-tick physical hold stabilization (0.30 s @ 20 Hz):
        # verifies lifted objects do not slip before returning post-job snapshots.
        if not fenced and not truncated and waypoints_m:
            q_end = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
            end_tcp = self.backend.kin.tcp(q_end)
            end_z_above = float(end_tcp[2]) - self.backend.table_z(float(end_tcp[0]), float(end_tcp[1]))
            lifted_up = end_z_above >= 0.048 and (end_z_above > start_z_above + 0.015)
            holding_closed = (target_grip_pct <= 25.0) and (0.02 <= ach_open <= 0.85)
            if lifted_up and holding_closed:
                for _ in range(6):
                    if is_fenced():
                        fenced = True
                        break
                    try:
                        self.backend.step_joints_safe(cmd, steps=1)
                    except StepBudgetExceeded as exc:
                        exc.steps_executed = total_steps  # type: ignore[attr-defined]
                        raise
                    total_steps += 1
                tcp_mm, ach_open = self._achieved_pose_summary()
        if fenced:
            outcome = (
                KnownCommandOutcome.CANCELED
                if self._active_stop_mode == "cancel"
                else KnownCommandOutcome.STOPPED
            )
            detail = "Interrupted by stop/cancel."
        elif truncated:
            outcome = KnownCommandOutcome.STOPPED_SHORT
            detail = f"Move truncated with {cmd_rem:.1f} deg remaining."
        else:
            outcome = KnownCommandOutcome.COMPLETED
            detail = ""
        receipt = StepReceipt(
            step_index=step_index,
            action=action_name,
            outcome=outcome,
            steps_executed=total_steps,
            achieved_tcp_mm=tcp_mm,
            achieved_gripper_opening=ach_open,
            stopped_short=truncated,
            detail=detail,
        )
        if not fenced:
            on_done = getattr(self.backend, "on_cartesian_step_done", None)
            if callable(on_done):
                try:
                    on_done(step_index, action_name, receipt)
                except Exception:
                    pass
        return cmd, receipt, fenced

    def _execute_gripper_step(
        self,
        step_index: int,
        step: GripperStep,
        prev_cmd: dict[str, float],
        is_fenced: Callable[[], bool],
    ) -> tuple[dict[str, float], StepReceipt, bool]:
        start_opening = float(self.backend.read_state()["joint_deg"]["gripper"]) / 100.0
        target_opening = float(step.gripper_opening)
        target_pct = target_opening * 100.0
        is_closing = target_opening < start_opening - 0.05
        opening_up = target_opening > start_opening + 0.01

        target_deg = dict(prev_cmd)
        target_deg["gripper"] = target_pct

        cmd, total_steps, fenced = self._slew_move(
            prev_cmd,
            target_deg,
            speed_scale=step.speed_scale,
            is_fenced=is_fenced,
            check_floor=True,
            recover_floor=opening_up,
            settle_ticks=0,
        )

        # Hold up to 14 settle ticks after reaching target command; require >=3 consecutive low-delta ticks
        # (< 0.012/tick vs ~0.043/tick free-air speed under S4 kp=0.20) so free-air lag never false-positives
        # while genuine object contact reliably triggers stopped_short and builds grip force.
        history: list[float] = [float(self.backend.read_state()["joint_deg"]["gripper"]) / 100.0]
        stalled = False
        if not fenced:
            for tick in range(14):
                if is_fenced():
                    fenced = True
                    break
                try:
                    self.backend.step_joints_safe(cmd, steps=1)
                except StepBudgetExceeded as exc:
                    exc.steps_executed = total_steps  # type: ignore[attr-defined]
                    raise
                total_steps += 1
                cur_open = float(self.backend.read_state()["joint_deg"]["gripper"]) / 100.0
                history.append(cur_open)
                if tick >= 2 and abs(cur_open - target_opening) <= 0.03 and abs(history[-1] - history[-2]) < 0.012:
                    stalled = True
                    break
                if tick >= 3 and len(history) >= 4:
                    d1 = abs(history[-1] - history[-2])
                    d2 = abs(history[-2] - history[-3])
                    d3 = abs(history[-3] - history[-4])
                    if d1 < 0.012 and d2 < 0.012 and d3 < 0.012:
                        stalled = True
                        if abs(cur_open - target_opening) <= 0.03:
                            break
                        if is_closing and (cur_open - target_opening) > 0.04:
                            break

        tcp_mm, ach_open = self._achieved_pose_summary()
        if fenced:
            outcome = (
                KnownCommandOutcome.CANCELED
                if self._active_stop_mode == "cancel"
                else KnownCommandOutcome.STOPPED
            )
            return (
                cmd,
                StepReceipt(
                    step_index=step_index,
                    action=step.action,
                    outcome=outcome,
                    steps_executed=total_steps,
                    achieved_tcp_mm=tcp_mm,
                    achieved_gripper_opening=ach_open,
                    stopped_short=False,
                    detail="Interrupted by stop/cancel.",
                ),
                True,
            )

        stopped_short = bool(is_closing and stalled and (ach_open - target_opening) > 0.04)
        outcome = KnownCommandOutcome.STOPPED_SHORT if stopped_short else KnownCommandOutcome.COMPLETED
        detail = (
            f"Stopped short at opening={ach_open:.3f} vs commanded={target_opening:.3f}."
            if stopped_short
            else ""
        )
        receipt = StepReceipt(
            step_index=step_index,
            action=step.action,
            outcome=outcome,
            steps_executed=total_steps,
            achieved_tcp_mm=tcp_mm,
            achieved_gripper_opening=ach_open,
            stopped_short=stopped_short,
            detail=detail,
        )
        on_done = getattr(self.backend, "on_cartesian_step_done", None)
        if callable(on_done):
            try:
                on_done(step_index, step.action, receipt)
            except Exception:
                pass
        return cmd, receipt, False

    def _execute_rehome_step(
        self,
        step_index: int,
        step: RehomeStep,
        prev_cmd: dict[str, float],
        is_fenced: Callable[[], bool],
    ) -> tuple[dict[str, float], StepReceipt, bool]:
        cmd = dict(prev_cmd)
        total_steps = 0
        fenced = False

        # Safely lift first if currently low above calibrated table
        q_cur = np.array([cmd[j] for j in ARM_JOINTS], dtype=float)
        cur_tcp = self.backend.kin.tcp(q_cur)
        cur_z_above = float(cur_tcp[2]) - self.backend.table_z(float(cur_tcp[0]), float(cur_tcp[1]))
        if cur_z_above < SAFE_REHOME_LOW_Z_M:
            lift_target = np.array(
                [
                    float(cur_tcp[0]),
                    float(cur_tcp[1]),
                    self.backend.table_z(float(cur_tcp[0]), float(cur_tcp[1])) + SAFE_REHOME_LIFT_Z_M,
                ],
                dtype=float,
            )
            q_lift, pe, _ = self.backend.kin.ik(
                lift_target, q_cur, float(q_cur[4]), ARM_LIMITS, point_down=True
            )
            if pe > 0.015:
                q_lift, pe, _ = self.backend.kin.ik(
                    lift_target, q_cur, float(q_cur[4]), ARM_LIMITS, point_down=False
                )
            if q_lift is None or not np.all(np.isfinite(q_lift)) or not pe <= 0.020:
                tcp_mm, opening = self._achieved_pose_summary()
                return cmd, StepReceipt(
                    step_index=step_index, action=step.action, outcome=KnownCommandOutcome.FAILED,
                    steps_executed=0, achieved_tcp_mm=tcp_mm, achieved_gripper_opening=opening,
                    detail="Safe lift IK failed; Home motion refused.",
                ), False
            else:
                lift_deg = {j: float(q_lift[i]) for i, j in enumerate(ARM_JOINTS)}
                lift_deg["gripper"] = float(cmd["gripper"])
                cmd, n_steps, fenced = self._slew_move(
                    cmd,
                    lift_deg,
                    speed_scale=step.speed_scale,
                    is_fenced=is_fenced,
                    check_floor=True,
                    recover_floor=True,
                    settle_ticks=1,
                )
                total_steps += n_steps

        if not fenced:
            home_target = {j: float(self.home_deg[j]) for j in ARM_JOINTS}
            home_target["gripper"] = (
                float(self.home_deg["gripper"]) if step.open_gripper else float(cmd["gripper"])
            )
            cmd, n_steps, fenced = self._slew_move(
                cmd,
                home_target,
                speed_scale=step.speed_scale,
                is_fenced=is_fenced,
                check_floor=True,
                recover_floor=True,
                settle_ticks=3,
            )
            total_steps += n_steps

        tcp_mm, ach_open = self._achieved_pose_summary()
        outcome = (
            KnownCommandOutcome.CANCELED
            if fenced and self._active_stop_mode == "cancel"
            else (KnownCommandOutcome.STOPPED if fenced else KnownCommandOutcome.COMPLETED)
        )
        return (
            cmd,
            StepReceipt(
                step_index=step_index,
                action=step.action,
                outcome=outcome,
                steps_executed=total_steps,
                achieved_tcp_mm=tcp_mm,
                achieved_gripper_opening=ach_open,
                detail="" if not fenced else "Interrupted by stop/cancel.",
            ),
            fenced,
        )

    def _execute_job(
        self,
        run_id: str,
        req: SubmitJobRequest,
        token: int,
        cancel_event: threading.Event,
        done_event: threading.Event,
    ) -> None:
        def is_fenced() -> bool:
            return cancel_event.is_set() or (self.fencing_token != token)

        receipts: list[StepReceipt] = []
        error_msg: str | None = None
        fenced_stop = False
        had_failure = False

        try:
            with self._lock:
                rec = self._ledger.get_by_run_id(run_id)
                assert rec is not None
                rec.phase = JobRunPhase.RUNNING
                self._ledger.upsert(rec)

            prev_cmd = dict(self.backend.read_state()["joint_deg"])
            # Preserve commanded gripper closure across consecutive jobs so held objects never relax mid-transport
            if self.backend.last_commanded_gripper_pct is not None:
                prev_cmd["gripper"] = float(self.backend.last_commanded_gripper_pct)

            for idx, step in enumerate(req.steps):
                if is_fenced():
                    fenced_stop = True
                    break

                try:
                    if isinstance(step, MovePoseStep):
                        wps = [
                            np.array([wp[0] / 1000.0, wp[1] / 1000.0, wp[2] / 1000.0], dtype=float)
                            for wp in step.waypoints_mm
                        ]
                        wps.append(
                            np.array(
                                [step.x_mm / 1000.0, step.y_mm / 1000.0, step.z_mm / 1000.0],
                                dtype=float,
                            )
                        )
                        prev_cmd, rcpt, fenced = self._execute_move_cartesian(
                            idx,
                            step.action,
                            prev_cmd,
                            wps,
                            step.jaw_yaw_deg,
                            step.approach,
                            step.gripper_opening,
                            step.speed_scale,
                            is_fenced,
                        )
                        receipts.append(rcpt)
                        if fenced:
                            fenced_stop = True
                            break
                        if rcpt.outcome == KnownCommandOutcome.FAILED:
                            had_failure = True
                            error_msg = rcpt.detail
                            break

                    elif isinstance(step, MovePixelStep):
                        x_m, y_m = self.backend.pixel_to_table_xy_m(
                            step.y_norm,
                            step.x_norm,
                            object_height_m=float(step.object_height_mm) / 1000.0,
                        )
                        z_m = self.backend.table_z(x_m, y_m) + float(step.z_above_table_mm) / 1000.0
                        prev_cmd, rcpt, fenced = self._execute_move_cartesian(
                            idx,
                            step.action,
                            prev_cmd,
                            [np.array([x_m, y_m, z_m], dtype=float)],
                            step.jaw_yaw_deg,
                            "down",
                            step.gripper_opening,
                            step.speed_scale,
                            is_fenced,
                        )
                        receipts.append(rcpt)
                        if fenced:
                            fenced_stop = True
                            break
                        if rcpt.outcome == KnownCommandOutcome.FAILED:
                            had_failure = True
                            error_msg = rcpt.detail
                            break

                    elif isinstance(step, MoveRelativeStep):
                        q_cur = np.array([prev_cmd[j] for j in ARM_JOINTS], dtype=float)
                        cur_tcp = self.backend.kin.tcp(q_cur)
                        target_xyz = cur_tcp + np.array([step.dx_mm, step.dy_mm, step.dz_mm], dtype=float) / 1000.0
                        bounds_err = self._check_workspace_bounds(target_xyz, enforce_all=True)
                        if bounds_err is not None:
                            tcp_mm, ach_open = self._achieved_pose_summary()
                            receipts.append(
                                StepReceipt(
                                    step_index=idx,
                                    action=step.action,
                                    outcome=KnownCommandOutcome.FAILED,
                                    steps_executed=0,
                                    achieved_tcp_mm=tcp_mm,
                                    achieved_gripper_opening=ach_open,
                                    detail=f"move_relative {bounds_err}",
                                )
                            )
                            had_failure = True
                            error_msg = f"move_relative {bounds_err}"
                            break
                        target_yaw = float(np.clip(float(q_cur[4]) + float(step.dyaw_deg), -95.0, 95.0))
                        prev_cmd, rcpt, fenced = self._execute_move_cartesian(
                            idx,
                            step.action,
                            prev_cmd,
                            [target_xyz],
                            target_yaw,
                            step.approach,
                            None,
                            step.speed_scale,
                            is_fenced,
                            jaw_offset_override=(0.0, 0.0, 0.0),
                        )
                        receipts.append(rcpt)
                        if fenced:
                            fenced_stop = True
                            break
                        if rcpt.outcome == KnownCommandOutcome.FAILED:
                            had_failure = True
                            error_msg = rcpt.detail
                            break

                    elif isinstance(step, GripperStep):
                        prev_cmd, rcpt, fenced = self._execute_gripper_step(
                            idx, step, prev_cmd, is_fenced
                        )
                        receipts.append(rcpt)
                        if fenced:
                            fenced_stop = True
                            break

                    elif isinstance(step, RehomeStep):
                        prev_cmd, rcpt, fenced = self._execute_rehome_step(
                            idx, step, prev_cmd, is_fenced
                        )
                        receipts.append(rcpt)
                        if fenced:
                            fenced_stop = True
                            break

                        if rcpt.outcome == KnownCommandOutcome.FAILED:
                            had_failure = True
                            error_msg = rcpt.detail
                            break

                    elif isinstance(step, ActPickSkillStep):
                        with self._lock:
                            self.act_skill_invocations += 1
                        runner = self._act_skill_runner
                        if runner is None:
                            tcp_mm, ach_open = self._achieved_pose_summary()
                            receipts.append(
                                StepReceipt(
                                    step_index=idx,
                                    action=step.action,
                                    outcome=KnownCommandOutcome.FAILED,
                                    steps_executed=0,
                                    achieved_tcp_mm=tcp_mm,
                                    achieved_gripper_opening=ach_open,
                                    detail="act_skill_runner is not configured.",
                                )
                            )
                            had_failure = True
                            error_msg = "act_skill_runner is not configured."
                            break
                        rcpt = runner(self.backend, step, is_fenced)
                        if rcpt.step_index != idx:
                            rcpt = rcpt.model_copy(update={"step_index": idx})
                        receipts.append(rcpt)
                        prev_cmd = dict(self.backend.read_state()["joint_deg"])
                        if self.backend.last_commanded_gripper_pct is not None:
                            prev_cmd["gripper"] = float(self.backend.last_commanded_gripper_pct)
                        if is_fenced() or rcpt.outcome in (
                            KnownCommandOutcome.CANCELED,
                            KnownCommandOutcome.STOPPED,
                        ):
                            fenced_stop = True
                            break
                        if rcpt.outcome in (KnownCommandOutcome.FAILED, KnownCommandOutcome.TIMED_OUT):
                            had_failure = True
                            error_msg = rcpt.detail or f"act_pick_skill ended with {rcpt.outcome.value}"
                            break

                except StepBudgetExceeded as exc:
                    tcp_mm, ach_open = self._achieved_pose_summary()
                    receipts.append(
                        StepReceipt(
                            step_index=idx,
                            action=step.action,
                            outcome=KnownCommandOutcome.TIMED_OUT,
                            steps_executed=int(getattr(exc, "steps_executed", 0)),
                            achieved_tcp_mm=tcp_mm,
                            achieved_gripper_opening=ach_open,
                            detail=str(exc),
                        )
                    )
                    had_failure = True
                    error_msg = str(exc)
                    break

                except _FloorGuardError as exc:
                    tcp_mm, ach_open = self._achieved_pose_summary()
                    receipts.append(
                        StepReceipt(
                            step_index=idx,
                            action=step.action,
                            outcome=KnownCommandOutcome.FAILED,
                            steps_executed=int(getattr(exc, "steps_executed", 0)),
                            achieved_tcp_mm=tcp_mm,
                            achieved_gripper_opening=ach_open,
                            detail=str(exc),
                        )
                    )
                    had_failure = True
                    error_msg = str(exc)
                    break

        except Exception as exc:
            had_failure = True
            error_msg = f"Unexpected execution error: {exc}"

        finally:
            captured_b64: dict[str, str] = {}
            captured_metas: dict[Literal["front", "wrist"], CameraFrameMeta] = {}
            captured_raw_obs: dict[str, Any] | None = None
            job_front: np.ndarray | None = None
            job_marks: list[SceneMarkModel] = []
            if req.capture_cameras:
                try:
                    st_now, frames, sim_t = self.backend.capture_snapshot(req.capture_cameras)
                    captured_raw_obs = st_now
                    job_front = frames.get("front")
                    job_marks = self._detect_marks(job_front)
                    for cam_name in req.capture_cameras:
                        frame = frames[cam_name]
                        b64 = _encode_bgr_jpeg_b64(frame)
                        captured_b64[cam_name] = b64
                        h, w = frame.shape[:2]
                        captured_metas[cam_name] = CameraFrameMeta(
                            name=cam_name,
                            width=int(w),
                            height=int(h),
                            captured_at_s=sim_t,
                            jpeg_base64=b64,
                        )
                except Exception as cam_exc:
                    if error_msg is None:
                        error_msg = f"Camera capture failed: {cam_exc}"

            with self._lock:
                rec = self._ledger.get_by_run_id(run_id)
                if rec is not None:
                    if fenced_stop or is_fenced():
                        terminal = (
                            JobRunPhase.CANCELED
                            if self._active_stop_mode == "cancel"
                            else JobRunPhase.STOPPED
                        )
                    elif had_failure:
                        terminal = JobRunPhase.STOPPED
                    else:
                        terminal = JobRunPhase.COMPLETED

                    self.revision += 1
                    rec.phase = terminal
                    rec.end_revision = self.revision
                    rec.step_receipts = receipts
                    if error_msg is not None:
                        rec.error = error_msg
                    rec.finished_at_s = time.time()
                    rec.captured_cameras = captured_b64
                    self._ledger.upsert(rec)

                    if captured_metas:
                        self._job_front, self._job_marks = job_front, job_marks
                        self._last_job_camera_metas = captured_metas
                        self._last_job_raw_obs = captured_raw_obs
                    self._last_job_summary = {
                        "run_id": rec.run_id,
                        "request_id": rec.request_id,
                        "purpose": rec.purpose,
                        "phase": rec.phase.value,
                        "end_revision": rec.end_revision,
                        "error": rec.error,
                        "step_receipts": [r.model_dump(mode="json") for r in rec.step_receipts],
                    }

                if self._active_run_id == run_id:
                    self._active_run_id = None
                    self._active_thread = None
                    self._active_cancel_event = None
                    self._active_stop_mode = None
                if self.mode == ArmMode.MOVING:
                    self.mode = ArmMode.HOLDING if self.backend.is_powered else ArmMode.DISABLED

                done_event.set()

    # --- Job inspection, waiting, cancellation, lifecycle ---

    def get_job(self, run_id: str) -> JobRunRecord | None:
        with self._lock:
            return self._ledger.get_by_run_id(run_id)

    def wait_job(self, run_id: str, timeout_s: float = 30.0) -> JobRunRecord | None:
        with self._lock:
            rec = self._ledger.get_by_run_id(run_id)
            if rec is None:
                return None
            if rec.phase.is_terminal:
                return rec
            ev = self._run_events.get(run_id)
        if ev is not None:
            ev.wait(timeout=max(0.0, float(timeout_s)))
        return self.get_job(run_id)

    def cancel_job(self, run_id: str, reason: str = "client_cancel") -> JobRunRecord | None:
        with self._lock:
            rec = self._ledger.get_by_run_id(run_id)
            if rec is None:
                return None
            if rec.phase.is_terminal:
                return rec
            is_active = self._active_run_id == run_id
        if is_active:
            self._stop_active_job(stop_mode="cancel", reason=reason, target_run_id=run_id)
        return self.get_job(run_id)

    def reset_episode(
        self,
        *,
        db_path: Any = _KEEP_DB,
    ) -> None:
        """Stop any running job cleanly and reset per-episode runtime state without losing durable DB config."""
        self._stop_active_job(stop_mode="stop", reason="episode_reset", join_timeout_s=15.0)
        with self._lock:
            if self._active_thread is not None and self._active_thread.is_alive():
                raise RuntimeError("Previous job worker did not exit cleanly before episode reset.")
            next_db = self._db_path if db_path is _KEEP_DB else db_path
            if next_db != self._db_path or next_db is None:
                self._ledger.close()
                self._db_path = next_db
                self._ledger = _JobLedger(next_db)
            self.backend.set_powered(False)
            self.backend.last_raw_front_bgr = None
            self.mode = ArmMode.DISABLED
            self.revision = 0
            self._last_raw_front_bgr = self._last_raw_front_obs_seq = None
            self._job_front, self._job_marks = None, []
            self.obs_seq = 0
            self.fencing_token += 1
            self.act_skill_invocations = 0
            self._active_run_id = None
            self._active_thread = None
            self._active_cancel_event = None
            self._active_stop_mode = None
            self._run_events.clear()
            self._last_job_camera_metas = {}
            self._last_job_raw_obs = None
            self._last_job_summary = None

    def close(self) -> None:
        self._stop_active_job(stop_mode="stop", reason="runtime_closed")
        with self._lock:
            self._ledger.close()
        self.backend.close()

    def __enter__(self) -> "RuaRuntime":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Loopback HTTP Server & Client (stdlib only)
# ---------------------------------------------------------------------------


class _RuaThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class RuaHttpServer:
    """Loopback `ThreadingHTTPServer` exposing `RuaRuntime` over typed JSON endpoints."""

    def __init__(
        self,
        runtime: RuaRuntime,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.runtime = runtime
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

        handler_cls = self._make_handler_class(runtime)
        self._httpd = _RuaThreadingHTTPServer((host, int(port)), handler_cls)
        bound_host, bound_port = self._httpd.server_address[:2]
        self.host = str(bound_host)
        self.port = int(bound_port)
        self.base_url = f"http://{self.host}:{self.port}"

    @staticmethod
    def _make_handler_class(runtime: RuaRuntime) -> type[BaseHTTPRequestHandler]:
        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
                try:
                    self.send_response(int(status))
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    return

            def _read_json_body(self, *, allow_empty: bool = False) -> dict[str, Any]:
                raw_len = self.headers.get("Content-Length")
                length = int(raw_len) if raw_len is not None else 0
                if length <= 0:
                    if allow_empty:
                        return {}
                    raise ValueError("Empty request body.")
                raw = self.rfile.read(length)
                data = json.loads(raw.decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object.")
                return data

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                parts = [p for p in path.split("/") if p]

                try:
                    if path == "/health":
                        self._send_json(
                            200,
                            {
                                "status": "ok",
                                "mode": runtime.mode.value,
                                "revision": runtime.revision,
                                "tool_profile": runtime.tool_profile.value,
                                "table_calibrated": runtime.backend.table_calibrated,
                            },
                        )
                        return

                    if len(parts) == 2 and parts[0] == "job-runs":
                        run_id = urllib.parse.unquote(parts[1])
                        rec = runtime.get_job(run_id)
                        if rec is None:
                            self._send_json(404, {"error": f"run_id {run_id!r} not found"})
                            return
                        self._send_json(200, rec.model_dump(mode="json"))
                        return

                    if len(parts) == 3 and parts[0] == "job-runs" and parts[2] == "completion":
                        run_id = urllib.parse.unquote(parts[1])
                        qs = urllib.parse.parse_qs(parsed.query)
                        timeout_s = 30.0
                        if "timeout_s" in qs and qs["timeout_s"]:
                            try:
                                timeout_s = max(0.0, float(qs["timeout_s"][0]))
                            except ValueError:
                                self._send_json(400, {"error": f"Invalid timeout_s: {qs['timeout_s'][0]!r}"})
                                return
                        rec = runtime.wait_job(run_id, timeout_s=timeout_s)
                        if rec is None:
                            self._send_json(404, {"error": f"run_id {run_id!r} not found"})
                            return
                        self._send_json(200, rec.model_dump(mode="json"))
                        return

                    self._send_json(404, {"error": f"Unknown GET route: {path}"})
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                path = parsed.path.rstrip("/") or "/"
                parts = [p for p in path.split("/") if p]

                try:
                    if path == "/commands":
                        body = self._read_json_body()
                        req = ControlCommandRequest.model_validate(body)
                        state = runtime.control(req)
                        self._send_json(200, state.model_dump(mode="json"))
                        return

                    if path == "/observations":
                        body = self._read_json_body(allow_empty=True)
                        source = body.get("source", "current")
                        if source not in ("current", "last_job_run"):
                            self._send_json(
                                400,
                                {
                                    "error": f"Invalid observation source: {source!r}",
                                    "rejection_reason": RejectionReason.MALFORMED.value,
                                },
                            )
                            return
                        obs = runtime.observe(source=source)
                        self._send_json(200, obs.model_dump(mode="json"))
                        return

                    if path == "/pose_previews":
                        body = self._read_json_body()
                        req = PosePreviewRequest.model_validate(body)
                        results = runtime.preview_poses(req)
                        self._send_json(200, {"results": [r.model_dump(mode="json") for r in results]})
                        return

                    if path == "/job-runs":
                        body = self._read_json_body()
                        req = SubmitJobRequest.model_validate(body)
                        rec, status_code = runtime.submit_job(req)
                        self._send_json(status_code, rec.model_dump(mode="json"))
                        return

                    if len(parts) == 3 and parts[0] == "job-runs" and parts[2] == "cancel":
                        run_id = urllib.parse.unquote(parts[1])
                        body = self._read_json_body(allow_empty=True)
                        reason = str(body.get("reason", "client_cancel"))
                        rec = runtime.cancel_job(run_id, reason=reason)
                        if rec is None:
                            self._send_json(404, {"error": f"run_id {run_id!r} not found"})
                            return
                        self._send_json(200, rec.model_dump(mode="json"))
                        return

                    self._send_json(404, {"error": f"Unknown POST route: {path}"})
                except ValidationError as exc:
                    self._send_json(
                        422,
                        {
                            "error": str(exc),
                            "rejection_reason": RejectionReason.MALFORMED.value,
                        },
                    )
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(
                        400,
                        {
                            "error": str(exc),
                            "rejection_reason": RejectionReason.MALFORMED.value,
                        },
                    )
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})

        return _Handler

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                kwargs={"poll_interval": 0.05},
                name=f"rua-http-{self.port}",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            self._thread = None
        try:
            self._httpd.shutdown()
        except Exception:
            pass
        try:
            self._httpd.server_close()
        except Exception:
            pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> "RuaHttpServer":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()


class RuaHttpClient:
    """Stdlib `urllib.request` client for `RuaHttpServer` (bypasses env HTTP proxies)."""

    def __init__(self, base_url: str, timeout_s: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        # Bypass HTTP_PROXY/HTTPS_PROXY for loopback connections (critical in WSL2).
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        allowed_error_codes: tuple[int, ...] = (),
    ) -> tuple[Any, int]:
        url = f"{self.base_url}{path}"
        data: bytes | None = None
        headers: dict[str, str] = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        eff_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        try:
            with self._opener.open(req, timeout=eff_timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw), int(resp.status)
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            if int(err.code) in allowed_error_codes:
                return json.loads(raw), int(err.code)
            raise RuntimeError(f"HTTP {err.code} on {method} {path}: {raw}") from err

    def health(self) -> dict[str, Any]:
        data, _ = self._request_json("GET", "/health")
        return dict(data)

    def control(
        self,
        req: ControlCommandRequest | Literal["enable", "disable", "stop", "clear_fault"],
        reason: str = "",
    ) -> WhitelistedArmState:
        cmd_req = req if isinstance(req, ControlCommandRequest) else ControlCommandRequest(command=req, reason=reason)
        data, _ = self._request_json("POST", "/commands", cmd_req.model_dump(mode="json"))
        return WhitelistedArmState.model_validate(data)

    def observe(self, source: Literal["current", "last_job_run"] = "current") -> WhitelistedObservation:
        data, _ = self._request_json("POST", "/observations", {"source": source})
        return WhitelistedObservation.model_validate(data)

    def preview_poses(self, req: PosePreviewRequest) -> list[PosePreviewResult]:
        data, _ = self._request_json("POST", "/pose_previews", req.model_dump(mode="json"))
        return [PosePreviewResult.model_validate(item) for item in data["results"]]

    def submit_job(self, req: SubmitJobRequest) -> tuple[JobRunRecord, int]:
        data, status = self._request_json(
            "POST",
            "/job-runs",
            req.model_dump(mode="json"),
            allowed_error_codes=(409, 422),
        )
        return JobRunRecord.model_validate(data), status

    def get_job(self, run_id: str) -> JobRunRecord | None:
        encoded = urllib.parse.quote(run_id, safe="")
        data, status = self._request_json("GET", f"/job-runs/{encoded}", allowed_error_codes=(404,))
        if status == 404:
            return None
        return JobRunRecord.model_validate(data)

    def wait_job(self, run_id: str, timeout_s: float = 30.0) -> JobRunRecord | None:
        encoded = urllib.parse.quote(run_id, safe="")
        t_wait = max(0.0, float(timeout_s))
        data, status = self._request_json(
            "GET",
            f"/job-runs/{encoded}/completion?timeout_s={t_wait:.3f}",
            timeout_s=max(self.timeout_s, t_wait + 5.0),
            allowed_error_codes=(404,),
        )
        if status == 404:
            return None
        return JobRunRecord.model_validate(data)

    def cancel_job(self, run_id: str, reason: str = "client_cancel") -> JobRunRecord | None:
        encoded = urllib.parse.quote(run_id, safe="")
        data, status = self._request_json(
            "POST",
            f"/job-runs/{encoded}/cancel",
            {"reason": reason},
            allowed_error_codes=(404,),
        )
        if status == 404:
            return None
        return JobRunRecord.model_validate(data)
