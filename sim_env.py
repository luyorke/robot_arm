"""MuJoCo digital twin for SO-ARM101 + unified RobotEnv interface + Realism Perturbation Suite.

Uses the official MuJoCo Menagerie SO-101 MJCF (`assets/so101_mjcf/so101.xml`, Apache-2.0)
whose kinematic chain matches `assets/so101_new_calib.urdf` to <0.005 mm, with realistic
STS3215 servo dynamics, decomposed single-moving-jaw collision pads, oblique overhead
`front` camera (~50 cm height, ~38 deg tilt, 71 deg HFOV), and wrist camera (`wrist_cam`).

Serves all 4 Sim-First stages with one flat module:
- Stage 1: Quantitative 4A autopsy (plugs directly into existing `arm.SO101Arm` via `Sim4AArmHandle`).
- Stage 2: Zero-teleop privileged expert data factory with pixel-exact GT target masks & DR.
- Stage 3: Closed-loop policy / VLA evaluation (`step_delta_eef` / `step_joints`) on frozen test suites.
- Stage 4: Drop-in interface mirrored for real hardware.

Quick smoke test & sample render (WSL2):
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python sim_env.py --smoke
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import mujoco
import numpy as np

from kinematics import ARM_JOINTS, MAT_MARKER_MM, MAT_RECT_H_MM, MAT_RECT_W_MM, SO101Kinematics

HERE = Path(__file__).resolve().parent
MJCF_PATH = HERE / "assets" / "so101_mjcf" / "so101.xml"
ALL_JOINTS = ARM_JOINTS + ["gripper"]

# Official MJCF gripper joint range: [-10 deg, +100 deg] -> LeRobot [0%, 100%] (110 deg span)
GRIPPER_MIN_DEG = -10.0
GRIPPER_SPAN_DEG = 110.0

# Workspace center matches real A4 ArUco mat in front of SO-101 base
MAT_CENTER_XY = np.array([0.240, 0.000], dtype=float)
DEFAULT_HOME_DEG: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -65.0,
    "elbow_flex": 58.0,
    "wrist_flex": 48.0,
    "wrist_roll": 0.0,
    "gripper": 12.0,
}

# Physical object catalog (covers smooth/rounded, flat, tall, cylindrical, and standard blocks)
OBJECT_CATALOG: dict[str, dict[str, Any]] = {
    "earbuds_case": {
        "zh": "白色耳机盒",
        "en": "white earbuds case",
        "shape": "rounded_box",
        "size": (0.022, 0.028, 0.0115),  # 4.4 x 5.6 x 2.3 cm (half-extents)
        "height_m": 0.023,
        "width_m": 0.044,
        "mass": 0.045,
        "friction": (0.34, 0.005, 0.0005),
        "rgba": (0.94, 0.94, 0.92, 1.0),
    },
    "red_cube": {
        "zh": "红色方块",
        "en": "red cube",
        "shape": "box",
        "size": (0.015, 0.015, 0.015),  # 3.0 x 3.0 x 3.0 cm
        "height_m": 0.030,
        "width_m": 0.030,
        "mass": 0.025,
        "friction": (0.78, 0.015, 0.002),
        "rgba": (0.88, 0.18, 0.16, 1.0),
    },
    "blue_cylinder": {
        "zh": "蓝色圆柱",
        "en": "blue cylinder",
        "shape": "cylinder",
        "size": (0.016, 0.022),  # radius 1.6 cm, half-height 2.2 cm (3.2 x 4.4 cm)
        "height_m": 0.044,
        "width_m": 0.032,
        "mass": 0.035,
        "friction": (0.50, 0.008, 0.001),
        "rgba": (0.16, 0.42, 0.88, 1.0),
    },
    "yellow_eraser": {
        "zh": "黄色橡皮",
        "en": "yellow eraser",
        "shape": "box",
        "size": (0.013, 0.026, 0.0075),  # 2.6 x 5.2 x 1.5 cm (flat!)
        "height_m": 0.015,
        "width_m": 0.026,
        "mass": 0.022,
        "friction": (0.68, 0.012, 0.0015),
        "rgba": (0.95, 0.80, 0.14, 1.0),
    },
    "green_block": {
        "zh": "绿色积木",
        "en": "green block",
        "shape": "box",
        "size": (0.015, 0.022, 0.019),  # 3.0 x 4.4 x 3.8 cm
        "height_m": 0.038,
        "width_m": 0.030,
        "mass": 0.032,
        "friction": (0.68, 0.012, 0.0015),
        "rgba": (0.18, 0.68, 0.30, 1.0),
    },
    "orange_capsule": {
        "zh": "橙色圆瓶",
        "en": "orange smooth capsule",
        "shape": "capsule_horiz",
        "size": (0.014, 0.015),  # radius 1.4 cm, half-length 1.5 cm -> 2.8 x 5.8 cm lying down
        "height_m": 0.028,
        "width_m": 0.028,
        "mass": 0.030,
        "friction": (0.34, 0.004, 0.0005),
        "rgba": (0.95, 0.46, 0.12, 1.0),
    },
}

# Held-out UNSEEN objects (never included in Stage 2 training; reserved for Stage 3 zero-shot eval!)
UNSEEN_OBJECT_CATALOG: dict[str, dict[str, Any]] = {
    "purple_block": {
        "zh": "紫色长块",
        "en": "purple rectangular block",
        "shape": "box",
        "size": (0.014, 0.024, 0.016),  # 2.8 x 4.8 x 3.2 cm
        "height_m": 0.032,
        "width_m": 0.028,
        "mass": 0.034,
        "friction": (0.45, 0.008, 0.001),
        "rgba": (0.56, 0.24, 0.78, 1.0),
    },
    "teal_bottle": {
        "zh": "青色小瓶",
        "en": "teal small cylinder bottle",
        "shape": "cylinder",
        "size": (0.015, 0.024),  # diam 3.0 cm, height 4.8 cm
        "height_m": 0.048,
        "width_m": 0.030,
        "mass": 0.038,
        "friction": (0.38, 0.006, 0.0008),
        "rgba": (0.12, 0.68, 0.68, 1.0),
    },
}

ALL_OBJECTS_CATALOG: dict[str, dict[str, Any]] = {**OBJECT_CATALOG, **UNSEEN_OBJECT_CATALOG}


@dataclass
class PerturbationConfig:
    """Real-world degradation switches (Realism Perturbation Suite).

    All defaults are clean/ideal (0.0 / False / 1.0) so each real-world error source
    can be ablated individually or combined into a full cruel-exam cocktail.
    """

    lens_k1: float = 0.0                 # barrel radial distortion (real wide USB cam ~ -0.26)
    joint_zero_offset_deg: float = 0.0   # per-joint motor zero bias U[-x, +x] deg (real ~ 2.0)
    servo_kp_scale: float = 1.0          # scale STS3215 position gain (soft P=16 sag ~ 0.15)
    gripper_max_torque: float = 2.94     # N*m (LeRobot Max_Torque_Limit=500 ~ 1.0..1.3)
    control_delay_steps: int = 0         # 30 Hz action delay steps (1 step = 33 ms)
    friction_scale: float = 1.0          # scale object + gripper friction (slick PLA ~ 0.55)
    camera_jitter: bool = False          # +/-1.5 cm pos & +/-2.5 deg orientation on front cam
    table_tilt_deg: float = 0.0          # random tabletop tilt up to +/-x deg
    visual_dr: bool = False              # randomize table/lighting/noise (Stage 2 DR)
    show_aruco_mat: bool = True          # render printed A4 ArUco mat on tabletop


def _build_aruco_mat_texture(width: int = 840, height: int = 594) -> np.ndarray:
    """Render an A4 landscape calibration mat (297 x 210 mm) with exact 190 x 110 mm ArUco layout.

    Returns RGB uint8 array shaped (height, width, 3) mapped so image +u -> -y (right) and
    image +v -> -x (near robot), matching `assets/calibration_mat_A4.pdf` & `arm.py`.
    """
    canvas = np.full((height, width, 3), 246, dtype=np.uint8)
    mm_to_px_x = width / 297.0
    mm_to_px_y = height / 210.0
    cx, cy = width / 2.0, height / 2.0
    half_w = (MAT_RECT_W_MM / 2.0) * mm_to_px_x
    half_h = (MAT_RECT_H_MM / 2.0) * mm_to_px_y
    m_w = int(round(MAT_MARKER_MM * mm_to_px_x))
    m_h = int(round(MAT_MARKER_MM * mm_to_px_y))
    m_px = min(m_w, m_h)

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # Inner vertices of the 190x110 mm workspace rectangle in image (u, v):
    # ID 0 (TL): BR corner touches (cx - half_w, cy - half_h)
    # ID 1 (TR): BL corner touches (cx + half_w, cy - half_h)
    # ID 2 (BR): TL corner touches (cx + half_w, cy + half_h)
    # ID 3 (BL): TR corner touches (cx - half_w, cy + half_h)
    placements = {
        0: (int(round(cx - half_w - m_px)), int(round(cy - half_h - m_px))),
        1: (int(round(cx + half_w)), int(round(cy - half_h - m_px))),
        2: (int(round(cx + half_w)), int(round(cy + half_h))),
        3: (int(round(cx - half_w - m_px)), int(round(cy + half_h))),
    }
    for mid, (x0, y0) in placements.items():
        marker = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        canvas[y0 : y0 + m_px, x0 : x0 + m_px] = marker[:, :, None]

    # Workspace border & center V cross
    pt1 = (int(round(cx - half_w)), int(round(cy - half_h)))
    pt2 = (int(round(cx + half_w)), int(round(cy + half_h)))
    cv2.rectangle(canvas, pt1, pt2, (165, 165, 165), 1)
    cv2.drawMarker(canvas, (int(round(cx)), int(round(cy))), (60, 60, 60), cv2.MARKER_CROSS, 18, 2)
    return canvas


def _lookat_xyaxes(pos: np.ndarray, target: np.ndarray, up: np.ndarray | None = None) -> np.ndarray:
    """Compute MuJoCo camera `xyaxes` (6-vector: right_x, up_y) looking from `pos` to `target`."""
    up_v = np.array([0.0, 0.0, 1.0], dtype=float) if up is None else np.asarray(up, dtype=float)
    z_cam = pos - target  # MuJoCo camera looks along -Z
    z_cam = z_cam / np.linalg.norm(z_cam)
    x_cam = np.cross(up_v, z_cam)
    x_cam = x_cam / np.linalg.norm(x_cam)
    y_cam = np.cross(z_cam, x_cam)
    return np.concatenate([x_cam, y_cam])


def _xyaxes_to_quat(xyaxes: np.ndarray) -> np.ndarray:
    x = xyaxes[:3]
    y = xyaxes[3:6]
    z = np.cross(x, y)
    mat = np.column_stack([x, y, z]).reshape(9)
    quat = np.zeros(4, dtype=float)
    mujoco.mju_mat2Quat(quat, mat)
    return quat


def _euler_xyz_to_quat(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = np.cos(rx / 2), np.sin(rx / 2)
    cy, sy = np.cos(ry / 2), np.sin(ry / 2)
    cz, sz = np.cos(rz / 2), np.sin(rz / 2)
    return np.array(
        [
            cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
        ],
        dtype=float,
    )


_DISTORT_MAP_CACHE: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}


def _apply_barrel_distortion(img: np.ndarray, k1: float, *, nearest: bool = False) -> np.ndarray:
    """Apply radial lens distortion (`k1 < 0` barrel) to an image or binary mask (cached maps)."""
    if abs(k1) < 1e-6:
        return img
    h, w = img.shape[:2]
    key = (h, w, round(float(k1), 3))
    maps = _DISTORT_MAP_CACHE.get(key)
    if maps is None:
        f = 0.85 * max(h, w)
        cx, cy = w * 0.5, h * 0.5
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        xn = (xs - cx) / f
        yn = (ys - cy) / f
        r2 = xn * xn + yn * yn
        # Inverse warp: output pixel (xn, yn) samples undistorted pinhole at (xn/(1+k1*r2), ...)
        scale = 1.0 / np.clip(1.0 + float(k1) * r2, 0.45, 2.0)
        map_x = (xn * scale * f + cx).astype(np.float32)
        map_y = (yn * scale * f + cy).astype(np.float32)
        maps = (map_x, map_y)
        if len(_DISTORT_MAP_CACHE) < 64:
            _DISTORT_MAP_CACHE[key] = maps
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.remap(img, maps[0], maps[1], interp, borderMode=cv2.BORDER_REPLICATE)


def gripper_pct_to_rad(pct: float) -> float:
    return float(np.deg2rad(GRIPPER_MIN_DEG + np.clip(pct, 0.0, 100.0) * (GRIPPER_SPAN_DEG / 100.0)))


def gripper_rad_to_pct(rad: float) -> float:
    return float(np.clip((np.rad2deg(rad) - GRIPPER_MIN_DEG) * (100.0 / GRIPPER_SPAN_DEG), 0.0, 100.0))


def apply_visual_prompt(
    bgr: np.ndarray,
    mask: np.ndarray | None,
    *,
    rng: np.random.Generator | None = None,
    augment: bool = False,
) -> np.ndarray:
    """Render Route-A visual prompt overlay (electric magenta tint + crisp contour).

    Electric magenta (BGR 255, 0, 255) maximizes visual contrast against tabletop objects
    and both yellow/white SO-101 arms without occluding the object's interior geometry.
    When `augment=True` (Stage 2 training), applies Mask DR (morphological jitter, contour
    roughening, alpha/thickness jitter) so the policy transfers cleanly to real SAM2 masks.
    """
    out = bgr.copy()
    if mask is None:
        return out
    m = (mask > 127).astype(np.uint8) * 255
    if int(cv2.countNonZero(m)) < 12:
        return out

    alpha = 0.22
    thickness = 2
    color = (255, 0, 255)  # Electric magenta in BGR

    if augment and rng is not None:
        # Simulate real-world segmentation mask dilation/erosion jitter
        k_delta = int(rng.choice([-3, -1, 0, 0, 1, 3, 5]))
        if k_delta > 0:
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_delta, k_delta))
            m = cv2.dilate(m, kern)
        elif k_delta < 0:
            ks = abs(k_delta)
            kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
            eroded = cv2.erode(m, kern)
            if int(cv2.countNonZero(eroded)) >= 12:
                m = eroded
        alpha = float(rng.uniform(0.16, 0.30))
        thickness = int(rng.choice([1, 2, 2, 3]))
        # Slight hue/intensity jitter around magenta
        color = (int(rng.integers(225, 256)), int(rng.integers(0, 45)), int(rng.integers(225, 256)))

    fg = m > 0
    overlay = np.empty_like(out)
    overlay[:] = color
    out[fg] = cv2.addWeighted(out[fg], 1.0 - alpha, overlay[fg], alpha, 0)

    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if augment and rng is not None and float(rng.random()) < 0.35:
        eps = float(rng.uniform(1.0, 3.0))
        contours = [cv2.approxPolyDP(c, eps, True) for c in contours]
    cv2.drawContours(out, contours, -1, color, thickness, cv2.LINE_AA)
    return out


def make_wrist_zoom(wrist_img: np.ndarray, out_size: int = 224) -> np.ndarray:
    """Create aspect-preserving close-up crop covering both jaws and open-jaw capture center.

    In SO-101's wrist camera, the moving jaw swings rightward, placing centered hover/grasp
    targets across x=[0.52..0.99], y=[0.18..0.99]. Cropping x=[0.34..1.00], y=[0.06..0.95]
    yields a ~1:1 square (211x214 on 320x240) with top margin during offset hover and zero right clip.
    """
    h, w = wrist_img.shape[:2]
    y0, y1 = int(round(h * 0.06)), int(round(h * 0.95))
    x0, x1 = int(round(w * 0.34)), w
    crop = wrist_img[y0:y1, x0:x1]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


class SO101SimEnv:
    """Unified MuJoCo SO-101 tabletop environment with dual cameras, GT masks & perturbations."""

    def __init__(
        self,
        *,
        perturbation: PerturbationConfig | None = None,
        width: int = 640,
        height: int = 480,
        control_hz: int = 30,
        seed: int = 0,
    ) -> None:
        if not MJCF_PATH.exists():
            raise FileNotFoundError(
                f"Official SO-101 MJCF not found at {MJCF_PATH}. Run asset fetch first."
            )
        self.cfg = perturbation or PerturbationConfig()
        self.width = int(width)
        self.height = int(height)
        self.control_hz = int(control_hz)
        self.rng = np.random.default_rng(seed)
        self.kin = SO101Kinematics()

        self._mat_tex_path = HERE / "assets" / "so101_mjcf" / "_aruco_mat_sim.png"
        self._ensure_mat_texture()
        self.model = self._compile_model()
        self.data = mujoco.MjData(self.model)

        self._sim_dt = float(self.model.opt.timestep)
        self._substeps = max(1, int(round((1.0 / self.control_hz) / self._sim_dt)))

        # Cache joint, actuator, camera, body, geom IDs (attached arm uses "arm_" prefix)
        self._jnt_qpos = {j: int(self.model.joint(f"arm_{j}").qposadr[0]) for j in ALL_JOINTS}
        self._jnt_dof = {j: int(self.model.joint(f"arm_{j}").dofadr[0]) for j in ALL_JOINTS}
        self._act_id = {j: int(self.model.actuator(f"arm_{j}").id) for j in ALL_JOINTS}
        self._arm_body_id = int(self.model.body("arm_gripper").id)
        self._table_body_id = int(self.model.body("table_body").id)
        self._table_geom_id = int(self.model.geom("table_top").id)
        self._table_mat_id = int(self.model.material("table_mtl").id)
        self._mat_geom_id = int(self.model.geom("aruco_mat").id)
        self._arm_pla_mat_ids = [
            mid
            for mid in range(self.model.nmat)
            if self.model.mat(mid).name.startswith("arm_") and "sts3215" not in self.model.mat(mid).name
        ]
        self._front_cam_id = int(self.model.camera("front").id)
        self._wrist_cam_id = int(self.model.camera("arm_wrist_cam").id)
        self._obj_body_ids = {name: int(self.model.body(f"obj_{name}").id) for name in ALL_OBJECTS_CATALOG}
        self._obj_qpos = {name: int(self.model.joint(f"free_{name}").qposadr[0]) for name in ALL_OBJECTS_CATALOG}
        self._obj_qvel = {name: int(self.model.joint(f"free_{name}").dofadr[0]) for name in ALL_OBJECTS_CATALOG}
        self._obj_geom_ids: dict[str, list[int]] = {}
        for name, bid in self._obj_body_ids.items():
            self._obj_geom_ids[name] = [
                gid for gid in range(self.model.ngeom) if int(self.model.geom_bodyid[gid]) == bid
            ]
        self._gripper_geom_ids = [
            gid
            for gid in range(self.model.ngeom)
            if self.model.geom(gid).name
            and (
                "fixed_jaw_" in self.model.geom(gid).name
                or "moving_jaw_" in self.model.geom(gid).name
            )
        ]

        # Save clean baseline physics arrays so reset() cleanly re-applies perturbations
        self._base_gainprm = self.model.actuator_gainprm.copy()
        self._base_biasprm = self.model.actuator_biasprm.copy()
        self._base_forcerange = self.model.actuator_forcerange.copy()
        self._base_geom_friction = self.model.geom_friction.copy()
        self._base_front_pos = self.model.cam_pos[self._front_cam_id].copy()
        self._base_front_quat = self.model.cam_quat[self._front_cam_id].copy()
        self._base_geom_rgba = self.model.geom_rgba.copy()
        self._base_mat_rgba = self.model.mat_rgba.copy()
        self._base_table_rgba = self.model.geom_rgba[self._table_geom_id].copy()
        self._base_light_dir = self.model.light_dir.copy()
        self._base_light_diffuse = self.model.light_diffuse.copy()

        # Per-episode perturbation state
        self._joint_offset_deg = {j: 0.0 for j in ALL_JOINTS}
        self._delay_queue: deque[np.ndarray] = deque()
        self._active_objects: list[str] = []
        self._target_object: str = "earbuds_case"
        self._place_xy: np.ndarray = np.array([0.24, 0.11], dtype=float)
        self._table_tilt_quat: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._renderer: mujoco.Renderer | None = None
        self._mask_renderer: mujoco.Renderer | None = None
        self._frame_seq = 0
        self._sim_time = 0.0

        self.reset(seed=seed)

    def _ensure_mat_texture(self) -> None:
        if not self._mat_tex_path.exists():
            rgb = _build_aruco_mat_texture()
            # MuJoCo PNG loader expects BGR when saved via cv2.imwrite
            cv2.imwrite(str(self._mat_tex_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def _compile_model(self) -> mujoco.MjModel:
        # Oblique front-side overhead camera (~49.5 cm high, ~38.5 deg tilt, 71 deg HFOV)
        # matching real desk geometry without arm self-occlusion of the workspace.
        front_pos = np.array([0.555, -0.225, 0.495], dtype=float)
        front_target = np.array([MAT_CENTER_XY[0] - 0.02, MAT_CENTER_XY[1], 0.005], dtype=float)
        xy = _lookat_xyaxes(front_pos, front_target)
        xy_str = " ".join(f"{v:.6f}" for v in xy)

        obj_xml_parts: list[str] = []
        for name, spec in ALL_OBJECTS_CATALOG.items():
            rgba = " ".join(f"{v:.3f}" for v in spec["rgba"])
            fric = " ".join(f"{v:.4f}" for v in spec["friction"])
            shape = spec["shape"]
            sz = spec["size"]
            if shape == "box":
                geoms = (
                    f'<geom name="g_{name}" type="box" size="{sz[0]} {sz[1]} {sz[2]}" '
                    f'mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" '
                    f'rgba="{rgba}"/>'
                )
            elif shape == "rounded_box":
                # Sleek AirPods/earbuds case: flat top/bottom core + flush cylindrical side walls
                hx, hy, hz = sz
                r = min(hx * 0.45, hz)
                geoms = (
                    f'<geom name="g_{name}_core" type="box" size="{max(0.004, hx - r):.5f} {hy:.5f} {hz:.5f}" '
                    f'mass="{spec["mass"]*0.65:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                    f'<geom name="g_{name}_e1" type="cylinder" fromto="{hx-r:.5f} {-hy:.5f} 0 {hx-r:.5f} {hy:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]*0.175:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                    f'<geom name="g_{name}_e2" type="cylinder" fromto="{-(hx-r):.5f} {-hy:.5f} 0 {-(hx-r):.5f} {hy:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]*0.175:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            elif shape == "cylinder":
                geoms = (
                    f'<geom name="g_{name}" type="cylinder" size="{sz[0]} {sz[1]}" '
                    f'mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            elif shape == "capsule_horiz":
                r, hl = sz
                geoms = (
                    f'<geom name="g_{name}" type="capsule" fromto="0 {-hl:.5f} 0 0 {hl:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            else:
                raise ValueError(f"Unknown shape: {shape}")

            obj_xml_parts.append(
                f'<body name="obj_{name}" pos="0.24 0.0 -0.50">'
                f'<freejoint name="free_{name}"/>{geoms}</body>'
            )

        scene_xml = f"""
        <mujoco model="so101_sim_scene">
          <option integrator="implicitfast" timestep="0.005" cone="elliptic" iterations="10" ls_iterations="20" impratio="10"/>
          <statistic center="0.22 0 0.08" extent="0.65"/>
          <visual>
            <headlight diffuse="0.32 0.32 0.32" ambient="0.24 0.24 0.24" specular="0.05 0.05 0.05"/>
            <quality shadowsize="512" offsamples="0"/>
            <global offwidth="{max(640, self.width)}" offheight="{max(480, self.height)}"/>
            <map znear="0.01" zfar="5.0"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.82 0.84 0.88" rgb2="0.48 0.50 0.55" width="256" height="512"/>
            <texture name="mat_tex" type="2d" file="{self._mat_tex_path.as_posix()}"/>
            <material name="mat_mtl" texture="mat_tex" texrepeat="1 1" specular="0.03" shininess="0.05"/>
            <material name="table_mtl" rgba="0.86 0.83 0.78 1" specular="0.06" shininess="0.1"/>
            <material name="tray_mtl" rgba="0.22 0.58 0.34 0.9" specular="0.1" shininess="0.2"/>
          </asset>
          <worldbody>
            <light name="sun" pos="0.1 0.1 2.2" dir="0 0 -1" diffuse="0.62 0.62 0.60" directional="true"/>
            <light name="fill" pos="0.4 -0.5 0.9" dir="-0.3 0.4 -1" diffuse="0.30 0.30 0.30" castshadow="false"/>
            <body name="table_body" pos="{MAT_CENTER_XY[0]:.4f} {MAT_CENTER_XY[1]:.4f} 0">
              <geom name="table_top" type="box" size="0.45 0.45 0.020" pos="0 0 -0.020"
                    material="table_mtl" condim="6" friction="0.75 0.01 0.001"/>
              <!-- A4 mat (297 x 210 mm): image +u -> -y (right), image +v -> -x (near arm) -->
              <geom name="aruco_mat" type="box" size="0.1485 0.105 0.0002" pos="0 0 0.0002"
                    quat="0.7071068 0 0 -0.7071068" material="mat_mtl" contype="0" conaffinity="0"/>
            </body>
            <!-- Flat visual goal pad (place destination) -->
            <body name="place_pad" pos="0.24 0.115 0.0004">
              <geom name="place_pad_geom" type="cylinder" size="0.036 0.0004" material="tray_mtl"
                    contype="0" conaffinity="0"/>
            </body>
            <site name="so101_mount" pos="0 0 0"/>
            <camera name="front" pos="{front_pos[0]:.4f} {front_pos[1]:.4f} {front_pos[2]:.4f}"
                    xyaxes="{xy_str}" fovy="56.5"/>
            {"".join(obj_xml_parts)}
          </worldbody>
        </mujoco>
        """
        scene_spec = mujoco.MjSpec.from_string(scene_xml)
        arm_spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
        mount = scene_spec.site("so101_mount")
        scene_spec.attach(arm_spec, prefix="arm_", site=mount)
        return scene_spec.compile()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._mask_renderer is not None:
            self._mask_renderer.close()
            self._mask_renderer = None
        calib_r = getattr(self, "_calib_renderer", None)
        if calib_r is not None:
            calib_r.close()
            self._calib_renderer = None

    def __enter__(self) -> "SO101SimEnv":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _ensure_renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        return self._renderer

    def _ensure_mask_renderer(self) -> mujoco.Renderer:
        if self._mask_renderer is None:
            mh, mw = max(96, self.height // 2), max(128, self.width // 2)
            self._mask_renderer = mujoco.Renderer(self.model, height=mh, width=mw)
            self._mask_renderer.enable_segmentation_rendering()
        return self._mask_renderer

    # --- Low-level state helpers ---

    def _true_q_rad(self) -> np.ndarray:
        return np.array([float(self.data.qpos[self._jnt_qpos[j]]) for j in ALL_JOINTS], dtype=float)

    def get_true_joint_deg(self) -> dict[str, float]:
        q = self._true_q_rad()
        out = {j: float(np.rad2deg(q[i])) for i, j in enumerate(ARM_JOINTS)}
        out["gripper"] = gripper_rad_to_pct(q[5])
        return out

    def get_perceived_joint_deg(self) -> dict[str, float]:
        """Joint readings as seen by controller (includes optional motor calibration zero offset)."""
        true_deg = self.get_true_joint_deg()
        out = {j: true_deg[j] + self._joint_offset_deg[j] for j in ARM_JOINTS}
        out["gripper"] = float(np.clip(true_deg["gripper"], 0.0, 100.0))
        return out

    def get_true_tcp_xyz(self) -> np.ndarray:
        """Exact fixed jaw tip (`gripper_frame_joint`) in world frame from MuJoCo state."""
        p = self.data.xpos[self._arm_body_id]
        R = self.data.xmat[self._arm_body_id].reshape(3, 3)
        return p + R @ np.array([-0.0079, -0.000218121, -0.0981274], dtype=float)

    def get_object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        bid = self._obj_body_ids[name]
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def get_object_yaw_deg(self, name: str) -> float:
        """Object local +Y long axis yaw in world XY plane (deg)."""
        _, R = self.get_object_pose(name)
        return float(np.degrees(np.arctan2(R[1, 1], R[0, 1])))

    def table_surface_z(self, xy: np.ndarray | list[float]) -> float:
        """Exact geometric tabletop Z at (x, y), accounting for optional table tilt."""
        R = self.data.xmat[self._table_body_id].reshape(3, 3)
        n = R[:, 2]
        p0 = self.data.xpos[self._table_body_id]
        dx = float(xy[0]) - float(p0[0])
        dy = float(xy[1]) - float(p0[1])
        return float(p0[2] - (n[0] * dx + n[1] * dy) / max(1e-6, float(n[2])))

    def project_world_to_front_px(self, xyz: np.ndarray) -> tuple[float, float]:
        """Exact pinhole projection of 3D world point onto the clean front camera image (u, v)."""
        cam_p = self.data.cam_xpos[self._front_cam_id]
        cam_R = self.data.cam_xmat[self._front_cam_id].reshape(3, 3)
        rel = cam_R.T @ (np.asarray(xyz, dtype=float) - cam_p)
        fovy = float(np.deg2rad(self.model.cam_fovy[self._front_cam_id]))
        fy = 0.5 * self.height / np.tan(0.5 * fovy)
        fx = fy
        depth = max(1e-6, -float(rel[2]))
        u = 0.5 * self.width + fx * float(rel[0]) / depth
        v = 0.5 * self.height - fy * float(rel[1]) / depth
        return float(u), float(v)

    def project_world_to_distorted_front_px(self, xyz: np.ndarray) -> tuple[float, float]:
        """Project 3D point into the front camera image WITH barrel distortion applied."""
        u, v = self.project_world_to_front_px(xyz)
        k1 = self.cfg.lens_k1
        if abs(k1) < 1e-6:
            return u, v
        f = 0.85 * max(self.height, self.width)
        cx, cy = self.width * 0.5, self.height * 0.5
        xn, yn = (u - cx) / f, (v - cy) / f
        # Forward distortion matches inverse warp in _apply_barrel_distortion:
        # source_r = r_d / (1 + k1 * r_d^2) -> solve for r_d via 4 Newton steps
        r_u = float(np.hypot(xn, yn))
        r_d = r_u
        for _ in range(5):
            denom = max(0.45, 1.0 + k1 * r_d * r_d)
            err = r_d / denom - r_u
            deriv = (denom - 2.0 * k1 * r_d * r_d) / (denom * denom)
            r_d = max(0.0, r_d - err / max(1e-6, deriv))
        scale = (r_d / r_u) if r_u > 1e-8 else 1.0
        return float(cx + xn * scale * f), float(cy + yn * scale * f)

    def get_front_camera_calibration(self, *, xy_error_m: float = 0.0, seed: int | None = None) -> dict[str, Any]:
        """Generate a `table_calibration` dict matching `arm.py` using the live MuJoCo ArUco mat.

        When `xy_error_m == 0.0` and `lens_k1 == 0.0`, calibration is exact; when perturbations
        are active, ArUco corners come straight from the distorted/jittered front image and
        optional `xy_error_m` injects real-world hand-guided touchpoint scale/bias error.
        """
        img = self.render_camera("front")
        all_c = _detect_aruco_all_corners(img)
        if len(all_c) < 4:
            raise RuntimeError(f"Expected 4 ArUco markers in sim front view, detected {len(all_c)}.")

        inner_idx = {0: 2, 1: 3, 2: 0, 3: 1}
        hw, hh = MAT_RECT_W_MM / 2000.0, MAT_RECT_H_MM / 2000.0
        # World positions of the 4 inner corners (ID 0=TL far-left, 1=TR far-right, 2=BR near-right, 3=BL near-left)
        true_xy = {
            0: MAT_CENTER_XY + np.array([+hh, +hw]),
            1: MAT_CENTER_XY + np.array([+hh, -hw]),
            2: MAT_CENTER_XY + np.array([-hh, -hw]),
            3: MAT_CENTER_XY + np.array([-hh, +hw]),
        }
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        # Inject systematic + per-corner error if requested (mimics user's real 184/171 mm mat)
        sys_bias = rng.uniform(-xy_error_m, xy_error_m, size=2) if xy_error_m > 0 else np.zeros(2)

        px_pts, xy_pts, pts_records = [], [], []
        aruco_px: dict[str, list[float]] = {}
        for mid in (0, 1, 2, 3):
            u, v = all_c[mid][inner_idx[mid]]
            corner_noise = rng.uniform(-0.5 * xy_error_m, 0.5 * xy_error_m, size=2) if xy_error_m > 0 else np.zeros(2)
            xy_meas = true_xy[mid] + sys_bias + corner_noise
            z_meas = self.table_surface_z(xy_meas)
            px_pts.append([u, v])
            xy_pts.append([xy_meas[0], xy_meas[1]])
            aruco_px[str(mid)] = [float(u), float(v)]
            pts_records.append(
                {"id": mid, "px": [float(u), float(v)], "xyz": [float(xy_meas[0]), float(xy_meas[1]), z_meas]}
            )

        H, _ = cv2.findHomography(np.asarray(px_pts, dtype=np.float64), np.asarray(xy_pts, dtype=np.float64), 0)
        p_arr = np.asarray([p["xyz"] for p in pts_records], dtype=float)
        a_mat = np.column_stack([np.ones(len(p_arr)), p_arr[:, 0], p_arr[:, 1]])
        abc = np.linalg.lstsq(a_mat, p_arr[:, 2], rcond=None)[0]
        return {
            "H": H,
            "image_size": [self.width, self.height],
            "table_z": float(np.mean(p_arr[:, 2])),
            "plane_abc": [float(abc[0]), float(abc[1]), float(abc[2])],
            "points": pts_records,
            "aruco_px": aruco_px,
            "aruco_all_corners_px": {str(k): v.tolist() for k, v in all_c.items()},
        }

    # --- Episode lifecycle & perturbations ---

    def _apply_perturbations(self) -> None:
        c = self.cfg
        # 1. Servo softness & gripper torque limit
        self.model.actuator_gainprm[:] = self._base_gainprm
        self.model.actuator_biasprm[:] = self._base_biasprm
        self.model.actuator_forcerange[:] = self._base_forcerange
        if abs(c.servo_kp_scale - 1.0) > 1e-6:
            for j in ALL_JOINTS:
                aid = self._act_id[j]
                self.model.actuator_gainprm[aid, 0] = self._base_gainprm[aid, 0] * c.servo_kp_scale
                self.model.actuator_biasprm[aid, 1] = self._base_biasprm[aid, 1] * c.servo_kp_scale
        gid_act = self._act_id["gripper"]
        self.model.actuator_forcerange[gid_act] = [-c.gripper_max_torque, c.gripper_max_torque]

        # 2. Friction scaling (gripper pads + objects)
        self.model.geom_friction[:] = self._base_geom_friction
        if abs(c.friction_scale - 1.0) > 1e-6:
            for gid in self._gripper_geom_ids:
                self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * c.friction_scale
            for gids in self._obj_geom_ids.values():
                for gid in gids:
                    self.model.geom_friction[gid, 0] = self._base_geom_friction[gid, 0] * c.friction_scale

        # 3. Joint calibration zero offset (perceived vs physical)
        if c.joint_zero_offset_deg > 0.0:
            self._joint_offset_deg = {
                j: float(self.rng.uniform(-c.joint_zero_offset_deg, c.joint_zero_offset_deg))
                for j in ARM_JOINTS
            }
            self._joint_offset_deg["gripper"] = 0.0
        else:
            self._joint_offset_deg = {j: 0.0 for j in ALL_JOINTS}

        # 4. Table tilt
        if c.table_tilt_deg > 0.0:
            rx = float(np.deg2rad(self.rng.uniform(-c.table_tilt_deg, c.table_tilt_deg)))
            ry = float(np.deg2rad(self.rng.uniform(-c.table_tilt_deg, c.table_tilt_deg)))
            self._table_tilt_quat = _euler_xyz_to_quat(rx, ry, 0.0)
        else:
            self._table_tilt_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self.model.body_quat[self._table_body_id] = self._table_tilt_quat

        # 5. Front camera pose jitter (broader height/XY range during visual_dr to span real front cam)
        self.model.cam_pos[self._front_cam_id] = self._base_front_pos
        self.model.cam_quat[self._front_cam_id] = self._base_front_quat
        if c.camera_jitter:
            if c.visual_dr:
                dp = np.array(
                    [
                        float(self.rng.uniform(-0.04, 0.04)),
                        float(self.rng.uniform(-0.04, 0.04)),
                        float(self.rng.uniform(-0.08, 0.04)),
                    ],
                    dtype=float,
                )
                tgt_noise = self.rng.uniform(-0.025, 0.025, size=3)
            else:
                dp = self.rng.uniform(-0.015, 0.015, size=3)
                tgt_noise = self.rng.uniform(-0.02, 0.02, size=3)
            pos = self._base_front_pos + dp
            tgt = np.array([MAT_CENTER_XY[0] - 0.02, MAT_CENTER_XY[1], 0.005]) + tgt_noise
            self.model.cam_pos[self._front_cam_id] = pos
            self.model.cam_quat[self._front_cam_id] = _xyaxes_to_quat(_lookat_xyaxes(pos, tgt))

        # 6. Mat visibility (move below table when hidden to avoid Z-fighting) & visual DR
        self.model.geom_rgba[:] = self._base_geom_rgba
        self.model.mat_rgba[:] = self._base_mat_rgba
        self.model.geom_pos[self._mat_geom_id, 2] = 0.0005 if c.show_aruco_mat else -0.05
        self.model.geom_rgba[self._mat_geom_id, 3] = 1.0 if c.show_aruco_mat else 0.0
        self.model.light_dir[:] = self._base_light_dir
        self.model.light_diffuse[:] = self._base_light_diffuse
        if c.visual_dr:
            # 6a. Realistic desk colors (light wood/cream, warm wood, neutral gray/dark, muted slate; no pink/magenta)
            palette_roll = float(self.rng.random())
            if palette_roll < 0.40:
                base = float(self.rng.uniform(0.68, 0.92))
                table_rgb = np.array(
                    [base, base - float(self.rng.uniform(0.01, 0.07)), base - float(self.rng.uniform(0.06, 0.16))]
                )
            elif palette_roll < 0.65:
                r_c = float(self.rng.uniform(0.48, 0.76))
                table_rgb = np.array(
                    [r_c, r_c * float(self.rng.uniform(0.75, 0.92)), r_c * float(self.rng.uniform(0.55, 0.78))]
                )
            elif palette_roll < 0.85:
                g_c = float(self.rng.uniform(0.24, 0.90))
                table_rgb = g_c + self.rng.uniform(-0.03, 0.03, size=3)
            else:
                g_c = float(self.rng.uniform(0.35, 0.68))
                table_rgb = np.array(
                    [g_c - float(self.rng.uniform(0.02, 0.10)), g_c, g_c + float(self.rng.uniform(-0.04, 0.08))]
                )
            table_rgb = np.clip(table_rgb, 0.12, 0.96)
            self.model.geom_rgba[self._table_geom_id, :3] = table_rgb
            self.model.mat_rgba[self._table_mat_id, :3] = table_rgb

            # 6b. SO-101 PLA arm color DR (45% yellow, 40% white/off-white matching real arm, 15% charcoal/slate)
            arm_roll = float(self.rng.random())
            if arm_roll < 0.45:
                arm_rgb = np.array(
                    [
                        float(self.rng.uniform(0.90, 1.00)),
                        float(self.rng.uniform(0.72, 0.88)),
                        float(self.rng.uniform(0.08, 0.22)),
                    ]
                )
            elif arm_roll < 0.85:
                w_c = float(self.rng.uniform(0.80, 0.96))
                arm_rgb = np.clip(w_c + self.rng.uniform(-0.03, 0.03, size=3), 0.75, 0.98)
            else:
                d_c = float(self.rng.uniform(0.25, 0.55))
                arm_rgb = np.clip(d_c + self.rng.uniform(-0.05, 0.05, size=3), 0.18, 0.65)
            for mid in self._arm_pla_mat_ids:
                self.model.mat_rgba[mid, :3] = arm_rgb

            # 6c. Object color DR (forces ACT's ResNet-18 to rely purely on visual prompt + geometry, not catalog RGB)
            if float(self.rng.random()) < 0.85:
                for gids in self._obj_geom_ids.values():
                    while True:
                        rgb = self.rng.uniform(0.10, 0.96, size=3)
                        if not (rgb[0] > 0.72 and rgb[2] > 0.72 and rgb[1] < 0.35):
                            break
                    for gid in gids:
                        self.model.geom_rgba[gid, :3] = rgb

            # 6d. Lighting intensity & direction DR
            self.model.light_diffuse[0] = self._base_light_diffuse[0] * self.rng.uniform(0.65, 1.30)
            if len(self.model.light_diffuse) > 1:
                self.model.light_diffuse[1] = self._base_light_diffuse[1] * self.rng.uniform(0.65, 1.30)
            self.model.light_dir[0] = np.array([self.rng.uniform(-0.35, 0.35), self.rng.uniform(-0.35, 0.35), -1.0])
            self.model.light_castshadow[:] = 0
        else:
            self.model.light_castshadow[:] = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        target_object: str | None = None,
        active_objects: list[str] | None = None,
        object_poses: dict[str, tuple[float, float, float]] | None = None,
        home_deg: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Reset arm to Home, apply perturbations, spawn non-overlapping tabletop objects."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)
        self._apply_perturbations()

        # Set robot to home pose
        home = dict(home_deg or DEFAULT_HOME_DEG)
        q_ctrl = np.zeros(6, dtype=float)
        for i, j in enumerate(ARM_JOINTS):
            rad = float(np.deg2rad(home[j] - self._joint_offset_deg[j]))
            self.data.qpos[self._jnt_qpos[j]] = rad
            q_ctrl[i] = rad
        g_rad = gripper_pct_to_rad(home["gripper"])
        self.data.qpos[self._jnt_qpos["gripper"]] = g_rad
        q_ctrl[5] = g_rad
        self.data.ctrl[:] = q_ctrl
        self._delay_queue = deque([q_ctrl.copy() for _ in range(max(1, self.cfg.control_delay_steps + 1))])

        # Decide active objects & target
        catalog_names = list(OBJECT_CATALOG.keys())
        if active_objects is None:
            if target_object is None:
                target_object = str(self.rng.choice(catalog_names))
            others = [n for n in catalog_names if n != target_object]
            n_distractors = int(self.rng.integers(1, 3))
            distractors = list(self.rng.choice(others, size=n_distractors, replace=False))
            active_objects = [target_object] + distractors
        else:
            target_object = target_object or active_objects[0]

        self._active_objects = list(active_objects)
        self._target_object = target_object

        # Park all objects (seen + unseen) safely far outside all camera views
        mujoco.mj_forward(self.model, self.data)
        for idx, name in enumerate(ALL_OBJECTS_CATALOG.keys()):
            qa = self._obj_qpos[name]
            self.data.qpos[qa : qa + 3] = [-2.0, 2.0 + 0.25 * idx, -2.0]
            self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[self._obj_qvel[name] : self._obj_qvel[name] + 6] = 0.0

        # Place active objects on the workspace with minimum pairwise spacing
        placed_xy: list[np.ndarray] = []
        for name in self._active_objects:
            spec = ALL_OBJECTS_CATALOG[name]
            if object_poses and name in object_poses:
                x, y, yaw_deg = object_poses[name]
            else:
                x, y, yaw_deg = self._sample_object_pose(placed_xy)
            placed_xy.append(np.array([x, y], dtype=float))
            z = self.table_surface_z([x, y]) + spec["height_m"] * 0.5 + 0.002
            qa = self._obj_qpos[name]
            self.data.qpos[qa : qa + 3] = [x, y, z]
            self.data.qpos[qa + 3 : qa + 7] = _euler_xyz_to_quat(0.0, 0.0, float(np.deg2rad(yaw_deg)))

        # Place destination pad away from objects
        self._place_xy = np.array([0.23, 0.115], dtype=float)
        pad_id = int(self.model.body("place_pad").id)
        self.model.body_pos[pad_id] = [self._place_xy[0], self._place_xy[1], self.table_surface_z(self._place_xy) + 0.0004]

        # Let objects settle physically on table (0.35 s)
        for _ in range(int(round(0.35 / self._sim_dt))):
            mujoco.mj_step(self.model, self.data)
        self._sim_time = 0.0
        self._frame_seq += 1
        return self.get_obs(render=False)

    def _sample_object_pose(self, existing: list[np.ndarray]) -> tuple[float, float, float]:
        for _ in range(80):
            x = float(self.rng.uniform(0.190, 0.285))
            y = float(self.rng.uniform(-0.085, 0.075))
            if all(float(np.hypot(x - p[0], y - p[1])) >= 0.068 for p in existing):
                return x, y, float(self.rng.uniform(-90.0, 90.0))
        return 0.24, 0.0, 0.0

    # --- Control primitives (30 Hz unified interface) ---

    def step_joints(self, target_deg: dict[str, float], *, steps: int = 1) -> None:
        """Send perceived joint targets (ARM_JOINTS in deg, gripper in 0..100%) and advance physics."""
        cmd_rad = np.zeros(6, dtype=float)
        for i, j in enumerate(ARM_JOINTS):
            cmd_rad[i] = float(np.deg2rad(float(target_deg[j]) - self._joint_offset_deg[j]))
        cmd_rad[5] = gripper_pct_to_rad(float(target_deg["gripper"]))

        for _ in range(max(1, int(steps))):
            self._delay_queue.append(cmd_rad.copy())
            applied = self._delay_queue.popleft()
            self.data.ctrl[:] = applied
            for _ in range(self._substeps):
                mujoco.mj_step(self.model, self.data)
                self._sim_time += self._sim_dt
        self._frame_seq += 1

    def step_delta_eef(
        self,
        dx_m: float,
        dy_m: float,
        dz_m: float,
        droll_deg: float,
        gripper_pct: float,
        *,
        jaw_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> dict[str, Any]:
        """Delta end-effector control step (core action space for Stage 2/3 closed-loop policies)."""
        pose = self.get_perceived_joint_deg()
        q = np.array([pose[j] for j in ARM_JOINTS], dtype=float)
        cur_xyz = self.kin.grasp_center(q, jaw_offset_m)
        target_xyz = cur_xyz + np.array([dx_m, dy_m, dz_m], dtype=float)
        target_xyz[2] = max(target_xyz[2], self.table_surface_z(target_xyz[:2]) + 0.004)
        roll = float(np.clip(q[4] + droll_deg, -95.0, 95.0))
        limits = [(-105.0, 105.0), (-95.0, 95.0), (-92.0, 92.0), (-92.0, 92.0), (-95.0, 95.0)]
        q_next, pe, _ = self.kin.ik(
            target_xyz, q, roll, limits, point_down=True, iters=40, warm_only=True, jaw_offset_m=jaw_offset_m
        )
        cmd = {j: float(q_next[i]) for i, j in enumerate(ARM_JOINTS)}
        cmd["gripper"] = float(np.clip(gripper_pct, 0.0, 100.0))
        self.step_joints(cmd, steps=1)
        return {"ik_err_mm": round(pe * 1000.0, 2), "tcp_xyz": self.get_true_tcp_xyz().tolist()}

    # --- Rendering & Ground-Truth Masks ---

    def render_camera(self, camera: str = "front") -> np.ndarray:
        """Render BGR uint8 image from 'front' or 'wrist' (`arm_wrist_cam`), with optional distortion & DR."""
        cam_name = "arm_wrist_cam" if camera == "wrist" else "front"
        r = self._ensure_renderer()
        r.update_scene(self.data, camera=cam_name)
        rgb = r.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if abs(self.cfg.lens_k1) > 1e-6:
            bgr = _apply_barrel_distortion(bgr, self.cfg.lens_k1, nearest=False)
        if self.cfg.visual_dr:
            noise = self.rng.normal(0.0, 3.0, size=bgr.shape)
            bgr = np.clip(bgr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return bgr

    def render_target_mask(self, camera: str = "front", target_name: str | None = None) -> np.ndarray:
        """Render pixel-exact binary uint8 mask (0/255) for `target_name` (zero-cost Stage 2 GT mask)."""
        target = target_name or self._target_object
        cam_name = "arm_wrist_cam" if camera == "wrist" else "front"
        r = self._ensure_mask_renderer()
        r.update_scene(self.data, camera=cam_name)
        seg = r.render()
        geom_ids = self._obj_geom_ids[target]
        is_geom = seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        mask_lo = (is_geom & np.isin(seg[:, :, 0], geom_ids)).astype(np.uint8) * 255
        mask = cv2.resize(mask_lo, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
        if abs(self.cfg.lens_k1) > 1e-6:
            mask = _apply_barrel_distortion(mask, self.cfg.lens_k1, nearest=True)
        return mask

    def get_obs(self, *, render: bool = True, with_masks: bool = False) -> dict[str, Any]:
        obs: dict[str, Any] = {
            "joint_deg": self.get_perceived_joint_deg(),
            "true_joint_deg": self.get_true_joint_deg(),
            "true_tcp_xyz": self.get_true_tcp_xyz(),
            "target_object": self._target_object,
            "active_objects": list(self._active_objects),
            "sim_time_s": round(self._sim_time, 3),
        }
        if render:
            obs["front_bgr"] = self.render_camera("front")
            obs["wrist_bgr"] = self.render_camera("wrist")
            if with_masks:
                obs["front_mask"] = self.render_target_mask("front")
                obs["wrist_mask"] = self.render_target_mask("wrist")
        return obs

    # --- Ground-truth physics diagnostics ---

    def target_lift_height_m(self, target_name: str | None = None) -> float:
        name = target_name or self._target_object
        pos, _ = self.get_object_pose(name)
        spec = ALL_OBJECTS_CATALOG[name]
        return float(pos[2] - self.table_surface_z(pos[:2]) - spec["height_m"] * 0.5)

    def check_grasp_success(self, target_name: str | None = None, *, min_lift_m: float = 0.035) -> dict[str, Any]:
        """Ground-truth physical grasp verdict: target lifted >= min_lift_m and held between jaws."""
        name = target_name or self._target_object
        pos, _ = self.get_object_pose(name)
        lift_m = self.target_lift_height_m(name)
        tcp = self.get_true_tcp_xyz()
        dist_to_tcp_m = float(np.linalg.norm(pos - tcp))
        # Check physical contacts between gripper geoms and target object geoms
        target_gids = set(self._obj_geom_ids[name])
        jaw_gids = set(self._gripper_geom_ids)
        jaw_contacts = 0
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in target_gids and g2 in jaw_gids) or (g2 in target_gids and g1 in jaw_gids):
                jaw_contacts += 1
        success = bool(lift_m >= min_lift_m and dist_to_tcp_m < 0.085 and jaw_contacts > 0)
        return {
            "success": success,
            "lift_cm": round(lift_m * 100.0, 2),
            "dist_to_tcp_cm": round(dist_to_tcp_m * 100.0, 2),
            "jaw_contacts": jaw_contacts,
            "obj_xyz_cm": [round(float(v) * 100.0, 2) for v in pos],
        }

    def gripper_actuator_load(self) -> float:
        """Simulated servo load magnitude proportional to gripper actuator force."""
        aid = self._act_id["gripper"]
        force = abs(float(self.data.actuator_force[aid]))
        return float(min(1000.0, force / max(0.1, self.cfg.gripper_max_torque) * 1000.0))


def _detect_aruco_all_corners(img_bgr: np.ndarray) -> dict[int, np.ndarray]:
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
        if mid in (0, 1, 2, 3):
            out[mid] = np.asarray(c[0], dtype=np.float64).reshape(4, 2)
    return out


# --- Stage 1 Adapter: run the EXACT unmodified `arm.SO101Arm` on MuJoCo ---

class _SimBus:
    def __init__(self, env: SO101SimEnv) -> None:
        self._env = env

    def read(self, reg: str, motor: str, normalize: bool = False) -> float:
        if reg == "Present_Load" and motor == "gripper":
            return self._env.gripper_actuator_load()
        return 0.0

    def disable_torque(self) -> None:
        pass

    def enable_torque(self) -> None:
        pass


class _SimLeRobotFollower:
    """Minimal duck-typed LeRobot SO101Follower backed by `SO101SimEnv`."""

    def __init__(self, env: SO101SimEnv) -> None:
        self._env = env
        self.bus = _SimBus(env)
        # Match MJCF joint ranges in LeRobot 0..4095 encoder span conventions
        spans_deg = {
            "shoulder_pan": 220.0,
            "shoulder_lift": 200.0,
            "elbow_flex": 193.6,
            "wrist_flex": 190.0,
            "wrist_roll": 320.0,
            "gripper": GRIPPER_SPAN_DEG,
        }
        self.calibration = {
            j: SimpleNamespace(range_min=0, range_max=int(round(span * 4095.0 / 360.0)))
            for j, span in spans_deg.items()
        }

    def get_observation(self) -> dict[str, float]:
        pose = self._env.get_perceived_joint_deg()
        return {f"{j}.pos": float(pose[j]) for j in ALL_JOINTS}

    def send_action(self, action: dict[str, float]) -> None:
        target = {j: float(action[f"{j}.pos"]) for j in ALL_JOINTS}
        self._env.step_joints(target, steps=1)


class SimCameraRig:
    """Minimal duck-typed `cameras.DualCameraRig` backed by `SO101SimEnv`."""

    def __init__(self, env: SO101SimEnv) -> None:
        self._env = env

    def read(self, camera: str = "front", **_kwargs: Any) -> SimpleNamespace:
        img = self._env.render_camera(camera)
        return SimpleNamespace(image=img, age_s=0.0, seq=self._env._frame_seq)


def attach_real_4a_arm_to_sim(
    env: SO101SimEnv,
    *,
    calib_xy_error_m: float = 0.0,
    calib_seed: int | None = None,
):
    """Instantiate the REAL `arm.SO101Arm` controller wired directly into MuJoCo physics.

    Replaces wall-clock sleeps with simulated MuJoCo stepping so full pick episodes run in
    ~0.5 s while executing 100% of `arm.py`'s exact kinematics, guards, and closing logic.
    """
    import arm as arm_mod

    sim_arm = arm_mod.SO101Arm.__new__(arm_mod.SO101Arm)
    sim_arm.cfg = {
        "wrist_roll_limits_deg": [-95.0, 95.0],
        "home": dict(DEFAULT_HOME_DEG),
        "gripper_empty_pct": 0.5,
        "grasp_empty_margin_pct": arm_mod.GRASP_EMPTY_MARGIN_PCT,
        "hold_squeeze_pct": arm_mod.HOLD_SQUEEZE_PCT,
        "virtual_parallel_close": True,
    }
    sim_arm.port = "sim://mujoco"
    sim_arm.robot_id = "so101_sim"
    sim_arm.disable_torque_on_disconnect = False
    sim_arm.kin = env.kin
    sim_arm._lock = arm_mod.threading.Lock()
    sim_arm._connection = None
    sim_arm._robot = _SimLeRobotFollower(env)
    sim_arm._gripper_goal = env.get_perceived_joint_deg()["gripper"]
    sim_arm._held = False
    sim_arm._home = dict(DEFAULT_HOME_DEG)
    sim_arm._table = env.get_front_camera_calibration(xy_error_m=calib_xy_error_m, seed=calib_seed)
    sim_arm._H_now = None
    sim_arm._pinhole = None
    sim_arm._active_jaw_offset = (0.0, 0.0, 0.0)
    sim_arm._active_pre_open_pct = None
    sim_arm._active_object_height_cm = 2.0
    sim_arm._close_step_dt = 0.075
    sim_arm._limp_mode = False
    sim_arm._build_limits()
    sim_arm._init_pinhole_from_table()

    # Patch wall-clock time.sleep in arm_mod to step MuJoCo physics instead of sleeping CPU!
    def _sim_sleep(dt: float) -> None:
        steps = max(1, int(round(float(dt) * env.control_hz)))
        cur = env.data.ctrl.copy()
        for _ in range(steps):
            env.data.ctrl[:] = cur
            for _ in range(env._substeps):
                mujoco.mj_step(env.model, env.data)
                env._sim_time += env._sim_dt

    arm_mod.time.sleep = _sim_sleep  # type: ignore[assignment]
    return sim_arm


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-101 MuJoCo digital twin smoke check")
    parser.add_argument("--smoke", action="store_true", help="Render sample front/wrist/mask frames & verify ArUco")
    parser.add_argument("--distort", type=float, default=0.0, help="Test radial barrel distortion k1 (e.g. -0.26)")
    args = parser.parse_args()

    out_dir = HERE / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    pert = PerturbationConfig(lens_k1=args.distort)
    with SO101SimEnv(perturbation=pert, seed=7) as env:
        env.reset(
            seed=7,
            target_object="earbuds_case",
            active_objects=["earbuds_case", "red_cube", "blue_cylinder"],
            object_poses={
                "earbuds_case": (0.240, 0.000, 15.0),
                "red_cube": (0.215, -0.070, 0.0),
                "blue_cylinder": (0.265, 0.065, 0.0),
            },
        )
        obs = env.get_obs(render=True, with_masks=True)
        cv2.imwrite(str(out_dir / "sim_front_sample.jpg"), obs["front_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(out_dir / "sim_wrist_sample.jpg"), obs["wrist_bgr"], [cv2.IMWRITE_JPEG_QUALITY, 92])

        # Overlay target mask onto front image to visually verify pixel-exact GT mask alignment
        vis = obs["front_bgr"].copy()
        green = np.zeros_like(vis)
        green[:, :, 1] = 255
        m = obs["front_mask"] > 0
        vis[m] = cv2.addWeighted(vis[m], 0.55, green[m], 0.45, 0)
        cv2.imwrite(str(out_dir / "sim_mask_sample.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

        calib = env.get_front_camera_calibration()
        from kinematics import TablePinholeModel

        all_c = {int(k): np.asarray(v, dtype=np.float64) for k, v in calib["aruco_all_corners_px"].items()}
        pin = TablePinholeModel.from_aruco_corners(all_c, (env.width, env.height))
        print("Sim smoke OK!")
        print("  Active objects:", obs["active_objects"], "| Target:", obs["target_object"])
        print("  Front mask pixels:", int(m.sum()), "| Wrist mask pixels:", int((obs["wrist_mask"] > 0).sum()))
        print("  ArUco pinhole recovery:", pin.summary())
        print(f"  Saved sample renders -> {out_dir}/sim_*_sample.jpg")


if __name__ == "__main__":
    main()
