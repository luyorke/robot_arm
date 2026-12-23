"""Phase 2 Sim-to-Real Domain-Aligned ACT v4 Environment, Data Factory, Stress Suite & Colab Bundler.

Closes the four measured Sim-to-Real gaps identified on the physical SO-ARM101 without modifying
any root-level Stage 1-3 / 4A files:
  1. Multi-scale cylinder & everyday bottle geometry (`28-48 mm` diameter x `24-64 mm` height,
     bracketing the user's real `40x55 mm` purple bottle while preserving standard `32x44 mm` & `30x48 mm`).
  2. Measured `P=24` 4-axis STS3215 gravity compliance + static-friction deadband + first-order lag
     (`fit_tracking.py`, `1.304 mm` leave-one-out FK RMSE) without double-counting `servo_kp_scale`,
     paired with gravity + deadband feedforward in the privileged expert (`yellow_eraser` & wide bottles).
  3. Tabletop elevation perturbation (`table_z in [-4, +11] mm`, matching `table_calibration.local.json`
     `+2.4..+10.4 mm`) alongside tabletop tilt.
  4. Real-rig white PLA arm, bare wood desk, ambient/flat top-cap contrast, and camera exposure/gamma DR
     (covering `--wrist-exposure -8` and `-7`).

CLI examples (WSL2 or Colab GPU):
    # 1) Benchmark compensated ACT v4 expert across 64 full-DR episodes
    MUJOCO_GL=egl python -m rua_arm.act_v4 --test-expert 64 --preview-filmstrip

    # 2) Evaluate any ACT checkpoint (v3 baseline vs v4) on the 100-episode Gate-B Real-Rig Stress Suite
    MUJOCO_GL=egl python -m rua_arm.act_v4 --eval-stress logs/act_so101_vprompt_v3/pretrained_model --mask-source gt

    # 3) Collect verified 640-episode ACT v4 LeRobot 0.7 dataset (stages in /tmp for fast I/O)
    MUJOCO_GL=egl python -m rua_arm.act_v4 --collect 640 --workers 6 --out datasets/so101_vprompt_act_v4

    # 4) Pack cleanroom code+mesh bundle for 1-click Colab Pro L4/A100 training & dual-100 evaluation
    python -m rua_arm.act_v4 --pack-bundle datasets/act_v4_code_bundle.tar.gz
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import time
from typing import Any
from unittest.mock import patch

import cv2
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import collect_sim_data as csd
import eval_sim_policy as evaluation
from rua_arm.fit_tracking import servo_step
from rua_arm.preflight import _assert_bundle_member_safe, _deterministic_tarinfo, _should_skip_tree_file
from sim_env import (
    ALL_JOINTS,
    ALL_OBJECTS_CATALOG,
    ARM_JOINTS,
    DEFAULT_HOME_DEG,
    MAT_CENTER_XY,
    OBJECT_CATALOG,
    PerturbationConfig,
    SO101SimEnv,
    UNSEEN_OBJECT_CATALOG,
    _lookat_xyaxes,
    _xyaxes_to_quat,
    apply_visual_prompt,
    make_wrist_zoom,
)

LOGS = ROOT / "logs" / "real_telemetry"
SLOT = "blue_cylinder"
POSITIONS = ((0.24, -0.06), (0.24, 0.0), (0.24, 0.06))
FIRST_SEED = 72500

# Strictly disjoint seed partitions:
# - Gate A Frozen Stage-3 S4 Suite: 2000..2099
# - Sorting Suites: 3000..4099
# - Gate B Real-Rig Wide-Bottle & P24 Domain Stress Suite (100 eps): 5000..5099
# - ACT v3 Training: 40000..41000
# - ACT v4 Training: 60000+
STRESS_BASE_SEED = 5000
TRAIN_V4_BASE_SEED = 60000

# Measured 2026-12-21 P=24 4-axis tracking parameters [compliance_deg_per_Nm, deadband_deg, tau_s]
# (leave-one-trajectory-out 3D FK replay RMSE = 1.304 mm across 433 samples).
DEFAULT_P24_TRACKING = np.array(
    [
        [0.000000, 0.490741, 0.043333],  # shoulder_pan
        [3.472222, 0.907407, 0.057500],  # shoulder_lift
        [3.287037, 1.101852, 0.061667],  # elbow_flex
        [3.981481, 0.500000, 0.058333],  # wrist_flex
    ],
    dtype=np.float64,
)

# 32-episode balanced cycle (x20 = 640 episodes):
# Multi-scale cylinders/bottles = 7/32 (140/640 = 21.9%), elongated +/-90 deg objects = 21/32 (420/640), cubes = 4/32 (80/640)
TRAIN_V4_TARGET_CYCLE = [
    "earbuds_case", "green_block", "yellow_eraser", "blue_cylinder",
    "orange_capsule", "red_cube", "blue_cylinder", "earbuds_case",
    "green_block", "yellow_eraser", "blue_cylinder", "orange_capsule",
    "red_cube", "earbuds_case", "green_block", "blue_cylinder",
    "yellow_eraser", "orange_capsule", "red_cube", "blue_cylinder",
    "earbuds_case", "green_block", "yellow_eraser", "blue_cylinder",
    "orange_capsule", "red_cube", "earbuds_case", "green_block",
    "yellow_eraser", "blue_cylinder", "earbuds_case", "green_block",
]

ACT_V4_BUNDLE_ROOT = "robot_arm_colab_v4"
ACT_V4_BUNDLE_FILES = (
    "rua_arm/__init__.py",
    "rua_arm/fit_tracking.py",
    "rua_arm/preflight.py",
    "rua_arm/act_v4.py",
    "sim_env.py",
    "kinematics.py",
    "collect_sim_data.py",
    "eval_sim_policy.py",
    "visual_prompt_bridge.py",
    "assets/so101_new_calib.urdf",
)


def load_p24_tracking(json_path: Path | None = None) -> np.ndarray:
    """Load fitted P=24 4-axis tracking matrix, falling back to embedded verified constants."""
    cand = json_path or (LOGS / "air_tracking.json")
    if cand.is_file():
        fit = json.loads(cand.read_text(encoding="utf-8"))["fit_all"]
        arr = np.array([fit[j] for j in ARM_JOINTS[:4]], dtype=np.float64)
        if arr.shape == (4, 3) and np.isfinite(arr).all() and np.all(arr[:, 2] > 0.0):
            return arr
    return DEFAULT_P24_TRACKING.copy()


def _build_exposure_lut(profile: tuple[float, float, float] | None) -> np.ndarray | None:
    if profile is None:
        return None
    gamma, gain, lift = float(profile[0]), float(profile[1]), float(profile[2])
    if abs(gamma - 1.0) < 1e-4 and abs(gain - 1.0) < 1e-4 and abs(lift) < 1e-4:
        return None
    xs = np.arange(256, dtype=np.float32) / 255.0
    ys = np.clip((xs ** max(0.25, gamma)) * gain + lift, 0.0, 1.0)
    return np.round(ys * 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Backwards-Compatible Single-Cylinder Probe (`CylinderProbe`)
# ---------------------------------------------------------------------------


class CylinderProbe(SO101SimEnv):
    """Apply fitted free-space servo response to arm targets before MuJoCo contacts."""

    def __init__(self, *args: Any, tracking: np.ndarray | None = None, **kwargs: Any) -> None:
        self.tracking = tracking
        super().__init__(*args, **kwargs)

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        if kwargs.get("target_object") == SLOT:
            x, y = POSITIONS[(int(kwargs["seed"]) - FIRST_SEED) % len(POSITIONS)]
            kwargs.update(active_objects=[SLOT], object_poses={SLOT: (x, y, 0.0)})
        obs = super().reset(**kwargs)
        self._delay_queue.clear()
        self._axes = ARM_JOINTS[:4]
        self._qids = [self._jnt_qpos[j] for j in self._axes]
        self._dofs = [self._jnt_dof[j] for j in self._axes]
        self._state = np.degrees(self.data.qpos[self._qids])
        self._scratch = mujoco.MjData(self.model)
        return obs

    def step_joints(self, target_deg: dict[str, float], *, steps: int = 1) -> None:
        if self.tracking is None:
            return super().step_joints(target_deg, steps=steps)
        offsets = np.array([self._joint_offset_deg[j] for j in self._axes])
        goal = np.array([target_deg[j] for j in self._axes]) - offsets
        dt = self._sim_dt * self._substeps
        for _ in range(steps):
            self._scratch.qpos[:] = self.data.qpos
            self._scratch.qpos[self._qids] = np.radians(goal)
            mujoco.mj_forward(self.model, self._scratch)
            gravity = -self._scratch.qfrc_bias[self._dofs]
            self._state = servo_step(self._state, goal, gravity, dt, *self.tracking.T)
            adjusted = dict(target_deg)
            adjusted.update(zip(self._axes, offsets + self._state))
            super().step_joints(adjusted)


@contextmanager
def cylinder(wide: bool):
    spec = dict(OBJECT_CATALOG[SLOT], rgba=(0.68, 0.39, 0.75, 1.0))
    if wide:
        spec.update(size=(0.020, 0.0275), height_m=0.055, width_m=0.040)
    with patch.dict(OBJECT_CATALOG, {SLOT: spec}), patch.dict(ALL_OBJECTS_CATALOG, {SLOT: spec}):
        yield spec


# ---------------------------------------------------------------------------
# Phase 2 Domain-Aligned Environment (`ActV4SimEnv`)
# ---------------------------------------------------------------------------


class ActV4SimEnv(SO101SimEnv):
    """Non-invasive SO-101 MuJoCo twin with multi-scale bottles, P=24 tracking, table_z & exposure DR."""

    def __init__(
        self,
        *args: Any,
        base_tracking: np.ndarray | None = None,
        **kwargs: Any,
    ) -> None:
        self._orig_blue_spec = dict(OBJECT_CATALOG["blue_cylinder"])
        self._base_tracking = (
            np.asarray(base_tracking, dtype=np.float64).copy()
            if base_tracking is not None
            else load_p24_tracking()
        )
        self.sag_scale: float = 0.0
        self.tracking: np.ndarray = self._base_tracking.copy()
        self.table_z_m: float = 0.0
        self.cylinder_diam_m: float = float(self._orig_blue_spec["width_m"])
        self.cylinder_height_m: float = float(self._orig_blue_spec["height_m"])
        self.cylinder_rgba: tuple[float, float, float, float] | None = None
        self.real_rig_visual: bool = False
        self.flat_cap_lighting: bool = False
        self._front_lut: np.ndarray | None = None
        self._wrist_lut: np.ndarray | None = None
        self._base_headlight_diffuse: np.ndarray | None = None
        self._base_headlight_ambient: np.ndarray | None = None
        super().__init__(*args, **kwargs)
        self._base_headlight_diffuse = self.model.vis.headlight.diffuse.copy()
        self._base_headlight_ambient = self.model.vis.headlight.ambient.copy()

    def configure_episode(
        self,
        *,
        cylinder_diam_m: float | None = None,
        cylinder_height_m: float | None = None,
        cylinder_rgba: tuple[float, float, float, float] | None = None,
        sag_scale: float = 1.0,
        tracking_jitter: np.ndarray | None = None,
        table_z_m: float = 0.0,
        front_exposure_profile: tuple[float, float, float] | None = None,
        wrist_exposure_profile: tuple[float, float, float] | None = None,
        real_rig_visual: bool = False,
        flat_cap_lighting: bool = False,
    ) -> None:
        self.cylinder_diam_m = float(cylinder_diam_m or self._orig_blue_spec["width_m"])
        self.cylinder_height_m = float(cylinder_height_m or self._orig_blue_spec["height_m"])
        self.cylinder_rgba = cylinder_rgba
        self.sag_scale = max(0.0, float(sag_scale))
        scale_vec = np.array([[self.sag_scale, self.sag_scale, 1.0]], dtype=np.float64)
        jit = np.ones_like(self._base_tracking) if tracking_jitter is None else np.asarray(tracking_jitter, dtype=np.float64)
        self.tracking = self._base_tracking * scale_vec * jit
        self.table_z_m = float(table_z_m)
        self._front_lut = _build_exposure_lut(front_exposure_profile)
        self._wrist_lut = _build_exposure_lut(wrist_exposure_profile)
        self.real_rig_visual = bool(real_rig_visual)
        self.flat_cap_lighting = bool(flat_cap_lighting)
        if self.sag_scale > 0.35:
            # Fitted P=24 tracking was identified against kp_scale=1.0, delay=0; never double-count sag.
            self.cfg.servo_kp_scale = 1.0
            self.cfg.control_delay_steps = 0

    def sample_train_domain(
        self,
        *,
        seed: int,
        target: str,
        override: dict[str, Any] | None = None,
    ) -> PerturbationConfig:
        """Sample full Sim-to-Real ACT v4 physical + visual DR for one training episode."""
        rng = np.random.default_rng(seed + 104729)
        ov = override or {}

        # 25% low-sag [0..0.25] (preserves stiff MuJoCo Gate-A S4), 75% real P=24 [0.70..1.30]
        sag_scale = float(
            ov["sag_scale"]
            if "sag_scale" in ov
            else (rng.uniform(0.0, 0.25) if float(rng.random()) < 0.25 else rng.uniform(0.70, 1.30))
        )
        use_fitted_p24 = sag_scale > 0.35
        cfg = PerturbationConfig(
            lens_k1=float(rng.uniform(-0.28, 0.0)) if float(rng.random()) < 0.75 else 0.0,
            joint_zero_offset_deg=float(rng.uniform(0.0, 2.5)),
            servo_kp_scale=1.0 if use_fitted_p24 else float(rng.uniform(0.20, 1.0)),
            gripper_max_torque=float(rng.uniform(1.05, 2.40)),
            control_delay_steps=0 if use_fitted_p24 else int(rng.choice([0, 0, 1])),
            friction_scale=float(rng.uniform(0.50, 1.05)),
            camera_jitter=True,
            table_tilt_deg=float(rng.uniform(0.0, 1.8)),
            visual_dr=True,
            show_aruco_mat=bool(rng.random() < 0.35),
        )
        self.cfg = cfg

        # Multi-scale cylinder / bottle sampling (decouples diameter & height in monocular wrist views)
        r_band = float(rng.random())
        if r_band < 0.25:
            c_diam, c_h = float(rng.uniform(0.028, 0.034)), float(rng.uniform(0.036, 0.050))
        elif r_band < 0.75:
            c_diam, c_h = float(rng.uniform(0.037, 0.044)), float(rng.uniform(0.048, 0.060))
        else:
            c_diam, c_h = float(rng.uniform(0.035, 0.048)), float(rng.uniform(0.024, 0.064))
        c_diam = float(ov.get("cylinder_diam_m", c_diam))
        c_h = float(ov.get("cylinder_height_m", c_h))

        table_z_m = float(ov.get("table_z_m", rng.uniform(-0.004, 0.011)))
        t_jitter = rng.uniform(0.88, 1.12, size=(4, 3))
        real_rig_vis = bool(ov.get("real_rig_visual", float(rng.random()) < 0.65))
        flat_cap = bool(ov.get("flat_cap_lighting", float(rng.random()) < 0.60))

        # Camera exposure / gamma DR spanning clean S4 (1.0, 1.0, 0.0) and real --wrist-exposure -8 (1.28, 0.78, 0.025)
        if float(rng.random()) < 0.75:
            w_prof: tuple[float, float, float] | None = (
                float(rng.uniform(0.86, 1.40)),
                float(rng.uniform(0.68, 1.12)),
                float(rng.uniform(-0.02, 0.04)),
            )
            f_prof: tuple[float, float, float] | None = (
                float(rng.uniform(0.88, 1.25)),
                float(rng.uniform(0.78, 1.12)),
                float(rng.uniform(-0.02, 0.03)),
            )
        else:
            w_prof = None
            f_prof = None

        self.configure_episode(
            cylinder_diam_m=c_diam,
            cylinder_height_m=c_h,
            sag_scale=sag_scale,
            tracking_jitter=t_jitter,
            table_z_m=table_z_m,
            front_exposure_profile=ov.get("front_exposure_profile", f_prof),
            wrist_exposure_profile=ov.get("wrist_exposure_profile", w_prof),
            real_rig_visual=real_rig_vis,
            flat_cap_lighting=flat_cap,
        )
        return self.cfg

    def _apply_cylinder_geometry(self) -> None:
        r = 0.5 * float(self.cylinder_diam_m)
        hh = 0.5 * float(self.cylinder_height_m)
        (gid,) = self._obj_geom_ids["blue_cylinder"]
        self.model.geom_size[gid, :2] = [r, hh]
        self.model.geom_rbound[gid] = float(np.hypot(r, hh))
        updated = dict(
            self._orig_blue_spec,
            size=(r, hh),
            width_m=float(self.cylinder_diam_m),
            height_m=float(self.cylinder_height_m),
        )
        if self.cylinder_rgba is not None:
            updated["rgba"] = tuple(float(v) for v in self.cylinder_rgba)
        OBJECT_CATALOG["blue_cylinder"] = updated
        ALL_OBJECTS_CATALOG["blue_cylinder"] = updated
        mujoco.mj_setConst(self.model, self.data)

    def _restore_catalog(self) -> None:
        orig = dict(self._orig_blue_spec)
        OBJECT_CATALOG["blue_cylinder"] = orig
        ALL_OBJECTS_CATALOG["blue_cylinder"] = orig
        if hasattr(self, "model") and hasattr(self, "_obj_geom_ids"):
            (gid,) = self._obj_geom_ids["blue_cylinder"]
            r, hh = orig["size"]
            self.model.geom_size[gid, :2] = [r, hh]
            self.model.geom_rbound[gid] = float(np.hypot(r, hh))

    def close(self) -> None:
        try:
            self._restore_catalog()
        finally:
            super().close()

    def reset(self, **kwargs: Any) -> dict[str, Any]:
        if self.sag_scale > 0.35:
            self.cfg.servo_kp_scale = 1.0
            self.cfg.control_delay_steps = 0
        self._apply_cylinder_geometry()
        self.model.body_pos[self._table_body_id, 2] = float(self.table_z_m)
        if self._base_headlight_diffuse is not None and self._base_headlight_ambient is not None:
            self.model.vis.headlight.diffuse[:] = self._base_headlight_diffuse
            self.model.vis.headlight.ambient[:] = self._base_headlight_ambient

        obs = super().reset(**kwargs)

        if self.real_rig_visual:
            # White PLA arm + warm light wood desk + real ~44-46 cm front camera height
            if self.cfg.visual_dr:
                wood_rgb = np.clip(
                    np.array([0.82, 0.74, 0.62], dtype=float) + self.rng.uniform(-0.06, 0.06, size=3),
                    0.55,
                    0.94,
                )
                white_arm = np.clip(
                    np.array([0.90, 0.90, 0.89], dtype=float) + self.rng.uniform(-0.05, 0.04, size=3),
                    0.78,
                    0.97,
                )
                pos = np.array([0.529, -0.244, 0.442], dtype=float) + self.rng.uniform(-0.025, 0.025, size=3)
            else:
                wood_rgb = np.array([0.82, 0.74, 0.62], dtype=float)
                white_arm = np.array([0.90, 0.90, 0.89], dtype=float)
                pos = np.array([0.529, -0.244, 0.442], dtype=float) + self.rng.uniform(-0.012, 0.012, size=3)
            self.model.geom_rgba[self._table_geom_id, :3] = wood_rgb
            self.model.mat_rgba[self._table_mat_id, :3] = wood_rgb
            for mid in self._arm_pla_mat_ids:
                self.model.mat_rgba[mid, :3] = white_arm
            self.model.geom_pos[self._mat_geom_id, 2] = -0.05
            self.model.geom_rgba[self._mat_geom_id, 3] = 0.0
            tgt = np.array([MAT_CENTER_XY[0] - 0.02, MAT_CENTER_XY[1], 0.005 + self.table_z_m], dtype=float) + self.rng.uniform(-0.018, 0.018, size=3)
            self.model.cam_pos[self._front_cam_id] = pos
            self.model.cam_quat[self._front_cam_id] = _xyaxes_to_quat(_lookat_xyaxes(pos, tgt))

        if self.cylinder_rgba is not None:
            for gid in self._obj_geom_ids["blue_cylinder"]:
                self.model.geom_rgba[gid] = np.array(self.cylinder_rgba, dtype=float)

        if self.flat_cap_lighting and self._base_headlight_diffuse is not None and self._base_headlight_ambient is not None:
            # Indoor ceiling ambient lighting: weakens top-cap vs sidewall contrast just like real office desk
            self.model.light_diffuse[0] = self._base_light_diffuse[0] * float(self.rng.uniform(0.22, 0.45))
            if len(self.model.light_diffuse) > 1:
                self.model.light_diffuse[1] = self._base_light_diffuse[1] * float(self.rng.uniform(0.35, 0.65))
            self.model.vis.headlight.ambient[:] = np.clip(self._base_headlight_ambient * float(self.rng.uniform(1.45, 1.95)), 0.0, 0.65)
            self.model.vis.headlight.diffuse[:] = np.clip(self._base_headlight_diffuse * float(self.rng.uniform(1.10, 1.45)), 0.0, 0.60)

        mujoco.mj_forward(self.model, self.data)
        self._axes = ARM_JOINTS[:4]
        self._qids = [self._jnt_qpos[j] for j in self._axes]
        self._dofs = [self._jnt_dof[j] for j in self._axes]
        self._state = np.degrees(self.data.qpos[self._qids])
        self._scratch = mujoco.MjData(self.model)
        if self.sag_scale > 0.05:
            self._delay_queue.clear()
            home_cmd = self.get_perceived_joint_deg()
            self.step_joints(home_cmd, steps=6)
            self._sim_time = 0.0
        return self.get_obs(render=False)

    def gravity_torque_at(self, q_true_deg: np.ndarray) -> np.ndarray:
        self._scratch.qpos[:] = self.data.qpos
        self._scratch.qpos[self._qids] = np.radians(np.asarray(q_true_deg, dtype=np.float64)[:4])
        mujoco.mj_forward(self.model, self._scratch)
        return -self._scratch.qfrc_bias[self._dofs]

    def step_joints(self, target_deg: dict[str, float], *, steps: int = 1) -> None:
        if self.sag_scale <= 0.05:
            return super().step_joints(target_deg, steps=steps)
        offsets = np.array([self._joint_offset_deg[j] for j in self._axes])
        goal = np.array([float(target_deg[j]) for j in self._axes]) - offsets
        dt = self._sim_dt * self._substeps
        for _ in range(max(1, int(steps))):
            gravity = self.gravity_torque_at(goal)
            self._state = servo_step(self._state, goal, gravity, dt, *self.tracking.T)
            adjusted = dict(target_deg)
            adjusted.update(zip(self._axes, offsets + self._state))
            super().step_joints(adjusted, steps=1)

    def render_camera(self, camera: str = "front") -> np.ndarray:
        bgr = super().render_camera(camera)
        lut = self._wrist_lut if camera == "wrist" else self._front_lut
        if lut is not None:
            bgr = cv2.LUT(bgr, lut)
        return bgr


# ---------------------------------------------------------------------------
# Gravity + Deadband Compensated Privileged Expert & Dataset Factory
# ---------------------------------------------------------------------------


def v4_sag_compensated_cmd(
    env: SO101SimEnv,
    q_true_des: np.ndarray,
    grip_pct: float,
) -> dict[str, float]:
    """Feedforward gravity compliance + smooth static-friction deadband compensation for P=24 servos."""
    if not isinstance(env, ActV4SimEnv) or env.sag_scale <= 0.05:
        return csd._sag_compensated_perceived_cmd(env, q_true_des, grip_pct)
    true_now = env.get_true_joint_deg()
    grav = env.gravity_torque_at(q_true_des)
    comp = env.tracking[:, 0]
    dead = env.tracking[:, 1]
    cmd: dict[str, float] = {}
    for i, j in enumerate(ARM_JOINTS):
        des = float(q_true_des[i])
        err = float(np.clip(des - true_now[j], -6.0, 6.0))
        ff_grav = (-float(comp[i]) * float(grav[i])) if i < 4 else 0.0
        db_push = (float(dead[i]) * float(np.tanh(err / 0.55))) if i < 4 else 0.0
        q_true_cmd = des + ff_grav + db_push + 0.55 * err
        cmd[j] = float(np.clip(q_true_cmd + env._joint_offset_deg[j], -170.0, 170.0))
    cmd["gripper"] = float(np.clip(grip_pct, 0.0, 100.0))
    return cmd


def run_act_v4_expert_episode(
    env: ActV4SimEnv,
    *,
    seed: int,
    target: str,
    render: bool = True,
    img_size: int = 224,
    augment_mask: bool = True,
    inject_recovery_prob: float = 0.75,
    override_domain: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one verified 20 Hz ACT v4 expert episode under multi-scale bottle + P=24 + table_z DR."""
    configured_cfg = env.sample_train_domain(seed=seed, target=target, override=override_domain)
    orig_sag_fn = csd._sag_compensated_perceived_cmd

    def _keep_configured(_rng: np.random.Generator) -> PerturbationConfig:
        return configured_cfg

    def _sag_bridge(e: SO101SimEnv, q_des: np.ndarray, g_pct: float) -> dict[str, float]:
        if isinstance(e, ActV4SimEnv) and e.sag_scale > 0.05:
            return v4_sag_compensated_cmd(e, q_des, g_pct)
        return orig_sag_fn(e, q_des, g_pct)

    with (
        patch.object(csd, "sample_dr_perturbation", _keep_configured),
        patch.object(csd, "_sag_compensated_perceived_cmd", _sag_bridge),
    ):
        res = csd.run_privileged_expert_episode(
            env,
            seed=seed,
            target=target,
            render=render,
            img_size=img_size,
            augment_mask=augment_mask,
            inject_recovery_prob=inject_recovery_prob,
        )
    res["domain"] = {
        "sag_scale": round(float(env.sag_scale), 3),
        "table_z_mm": round(float(env.table_z_m * 1000.0), 2),
        "cylinder_diam_mm": round(float(env.cylinder_diam_m * 1000.0), 1),
        "cylinder_height_mm": round(float(env.cylinder_height_m * 1000.0), 1),
        "real_rig_visual": bool(env.real_rig_visual),
        "flat_cap_lighting": bool(env.flat_cap_lighting),
    }
    return res


_V4_WORKER_ENV: ActV4SimEnv | None = None
_V4_WORKER_CFG: tuple[bool, int] | None = None


def _get_v4_worker_env(render: bool, img_size: int) -> ActV4SimEnv:
    global _V4_WORKER_ENV, _V4_WORKER_CFG
    key = (render, img_size)
    if _V4_WORKER_ENV is None or _V4_WORKER_CFG != key:
        if _V4_WORKER_ENV is not None:
            _V4_WORKER_ENV.close()
        w, h = (320, 240) if render else (160, 120)
        _V4_WORKER_ENV = ActV4SimEnv(perturbation=PerturbationConfig(), width=w, height=h, control_hz=20, seed=0)
        _V4_WORKER_CFG = key
    return _V4_WORKER_ENV


def _v4_worker_batch(args: tuple[list[tuple[int, str]], bool, int]) -> list[dict[str, Any]]:
    jobs, render, img_size = args
    env = _get_v4_worker_env(render, img_size)
    out: list[dict[str, Any]] = []
    for ep_seed, target in jobs:
        res = run_act_v4_expert_episode(
            env,
            seed=ep_seed,
            target=target,
            render=render,
            img_size=img_size,
            augment_mask=True,
        )
        res["seed"] = ep_seed
        out.append(res)
    return out


def render_v4_filmstrip(out_path: Path, seed: int = 60200, img_size: int = 224) -> None:
    """Render 3-camera x 5-phase visual audit strip of a 40x55 mm purple bottle under P=24 + dark wrist."""
    with ActV4SimEnv(width=320, height=240, control_hz=20, seed=seed) as env:
        res = run_act_v4_expert_episode(
            env,
            seed=seed,
            target="blue_cylinder",
            render=True,
            img_size=img_size,
            augment_mask=True,
            inject_recovery_prob=1.0,
            override_domain={
                "cylinder_diam_m": 0.040,
                "cylinder_height_m": 0.055,
                "sag_scale": 1.0,
                "table_z_m": 0.0065,
                "real_rig_visual": True,
                "flat_cap_lighting": True,
                "wrist_exposure_profile": (1.26, 0.80, 0.025),
            },
        )
        if not res["success"]:
            raise RuntimeError(f"ACT v4 filmstrip episode failed: {res['reason']}")

    fr = res["frames"]
    n = len(fr)
    idxs = [0, int(n * 0.24), int(n * 0.48), int(n * 0.72), n - 1]
    labels = ["1. Start (Home)", "2. Hover (40x55)", "3. Wrist Aligned", "4. P24 Close", "5. Lifted & Held"]
    rows = []
    for cam_key, cam_title in [("camera1", "cam1: Front"), ("camera2", "cam2: Wrist"), ("camera3", "cam3: WristZoom")]:
        tiles = []
        for idx, lbl in zip(idxs, labels):
            bgr = cv2.cvtColor(fr[idx][cam_key], cv2.COLOR_RGB2BGR)
            tile = cv2.resize(bgr, (224, 224))
            cv2.rectangle(tile, (0, 0), (224, 22), (18, 18, 18), -1)
            text = f"{lbl}" if cam_key == "camera1" else f"{cam_title} (f={idx})"
            cv2.putText(tile, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 240, 240), 1, cv2.LINE_AA)
            tiles.append(tile)
        rows.append(np.hstack(tiles))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved ACT v4 40x55mm Real-Domain filmstrip ({n} frames, lift={res['lift_cm']}cm) -> {out_path}", flush=True)


def collect_act_v4_dataset(
    *,
    target_episodes: int,
    out_dir: Path,
    repo_id: str = "local/so101_vprompt_act_v4",
    base_seed: int = TRAIN_V4_BASE_SEED,
    workers: int = 6,
    img_size: int = 224,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Collect `target_episodes` verified ACT v4 episodes into LeRobot 0.7 dataset (stages in /tmp if on /mnt)."""
    import av
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    av.logging.set_level(av.logging.ERROR)
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f"Output dataset directory already exists: {out_dir}. Pass --overwrite to replace.")

    # Stage writes on native Linux ext4 /tmp when target is on slow WSL2 /mnt/* 9P filesystem
    stage_tmp_root: Path | None = None
    if str(out_dir).startswith("/mnt/"):
        stage_tmp_root = Path(tempfile.mkdtemp(prefix="act_v4_ds_"))
        write_dir = stage_tmp_root / out_dir.name
    else:
        write_dir = out_dir

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": csd.JOINT_FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": csd.JOINT_FEATURE_NAMES},
        "observation.images.camera1": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
        "observation.images.camera2": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
        "observation.images.camera3": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
    }

    t0 = time.perf_counter()
    try:
        ds = LeRobotDataset.create(
            repo_id=repo_id,
            fps=20,
            features=features,
            root=write_dir,
            robot_type="so101_follower",
            use_videos=True,
            streaming_encoding=True,
            encoder_queue_maxsize=0,
            batch_encoding_size=1,
            encoder_threads=4,
            video_files_size_in_mb=2,
            rgb_encoder=RGBEncoderConfig(vcodec="h264", g=4, crf=26),
        )

        saved = 0
        attempted = 0
        per_obj_ok: Counter[str] = Counter()
        per_obj_try: Counter[str] = Counter()
        fail_reasons: Counter[str] = Counter()
        total_frames = 0
        recovery_count = 0
        next_seed = base_seed
        max_in_flight = max(workers * 2, 6)
        targets = deque(TRAIN_V4_TARGET_CYCLE[i % len(TRAIN_V4_TARGET_CYCLE)] for i in range(target_episodes))
        episode_records: list[dict[str, Any]] = []

        def _consume_result(res: dict[str, Any]) -> None:
            nonlocal attempted, saved, total_frames, recovery_count
            attempted += 1
            per_obj_try[res["target"]] += 1
            if not res["success"]:
                fail_reasons[res["reason"]] += 1
                targets.appendleft(res["target"])
                if attempted >= max(20, target_episodes * 3):
                    raise RuntimeError("ACT v4 expert failed too many attempts; inspect failures.")
                return
            for fr in res["frames"]:
                ds.add_frame(
                    {
                        "observation.state": fr["state"],
                        "action": fr["action"],
                        "observation.images.camera1": fr["camera1"],
                        "observation.images.camera2": fr["camera2"],
                        "observation.images.camera3": fr["camera3"],
                        "task": res["task"],
                    }
                )
            ds.save_episode()
            episode_records.append({"episode_index": saved, **{k: v for k, v in res.items() if k != "frames"}})
            saved += 1
            total_frames += int(res["n_frames"])
            per_obj_ok[res["target"]] += 1
            if res["recovery"]:
                recovery_count += 1
            if saved == 1 or saved % 5 == 0 or saved == target_episodes:
                elapsed = time.perf_counter() - t0
                rate = saved / max(1e-6, elapsed)
                eta = (target_episodes - saved) / max(1e-6, rate)
                print(
                    f"  [{saved:4d}/{target_episodes}] frames={total_frames:6d} | "
                    f"expert_ok={100.0*saved/max(1,attempted):5.1f}% | {rate:.2f} ep/s | ETA {eta:.0f}s",
                    flush=True,
                )

        if int(workers) <= 1:
            with ActV4SimEnv(perturbation=PerturbationConfig(), width=320, height=240, control_hz=20, seed=0) as local_env:
                while saved < target_episodes and targets:
                    s_now = next_seed
                    next_seed += 1
                    tgt = targets.popleft()
                    res = run_act_v4_expert_episode(
                        local_env, seed=s_now, target=tgt, render=True, img_size=img_size, augment_mask=True
                    )
                    res["seed"] = s_now
                    _consume_result(res)
        else:
            def _submit_one(pool_obj: Any, obj: str) -> Any:
                nonlocal next_seed
                s_now = next_seed
                next_seed += 1
                return pool_obj.submit(_v4_worker_batch, ([(s_now, obj)], True, img_size))

            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                pending = deque(_submit_one(pool, targets.popleft()) for _ in range(min(max_in_flight, len(targets))))
                while saved < target_episodes and pending:
                    fut = pending.popleft()
                    _consume_result(fut.result()[0])
                    while targets and len(pending) < max_in_flight:
                        pending.append(_submit_one(pool, targets.popleft()))
                for fut in pending:
                    fut.cancel()

        ds.finalize()
        decoded_frames: dict[str, int] = {}
        for key in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
            count = 0
            for video_path in sorted((write_dir / "videos" / key).rglob("*.mp4")):
                with av.open(str(video_path)) as video:
                    count += sum(1 for _ in video.decode(video=0))
            if count != total_frames:
                raise RuntimeError(f"Video/action mismatch for {key}: {count} decoded frames vs {total_frames} actions")
            decoded_frames[key] = count

        wall_s = round(time.perf_counter() - t0, 1)
        size_mb = round(sum(p.stat().st_size for p in write_dir.rglob("*") if p.is_file()) / (1024 * 1024), 1)
        summary = {
            "data_version": "v4_act_sim2real",
            "task": "Pick up the highlighted object.",
            "img_size": img_size,
            "base_seed": base_seed,
            "target_cycle": TRAIN_V4_TARGET_CYCLE,
            "domain_alignment": {
                "cylinder_diam_mm": [28.0, 48.0],
                "cylinder_height_mm": [24.0, 64.0],
                "p24_sag_scale": [0.0, 1.30],
                "table_z_mm": [-4.0, 11.0],
                "wrist_exposure_dr": True,
                "flat_cap_lighting_dr": True,
            },
            "min_lift_m": 0.045,
            "hold_steps": 8,
            "repo_id": repo_id,
            "out_dir": str(out_dir),
            "saved_episodes": saved,
            "attempted_episodes": attempted,
            "expert_success_rate_pct": round(100.0 * saved / max(1, attempted), 1),
            "total_frames": total_frames,
            "decoded_video_frames": decoded_frames,
            "mean_frames_per_ep": round(total_frames / max(1, saved), 1),
            "recovery_episodes": recovery_count,
            "per_object_saved": dict(per_obj_ok),
            "per_object_attempted": dict(per_obj_try),
            "discarded_reasons": dict(fail_reasons),
            "disk_size_mb": size_mb,
            "wall_s": wall_s,
        }
        (write_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        (write_dir / "episode_provenance.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_records),
            encoding="utf-8",
        )
        if stage_tmp_root is not None:
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(write_dir), str(out_dir))
    finally:
        if stage_tmp_root is not None and stage_tmp_root.exists():
            shutil.rmtree(stage_tmp_root, ignore_errors=True)

    print(f"\nACT v4 dataset finalized -> {out_dir} ({summary['disk_size_mb']} MB, {summary['wall_s']}s)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Gate-B Frozen 100-Episode Real-Rig Wide-Bottle & P24 Domain Stress Suite
# ---------------------------------------------------------------------------


def build_stress_suite_specs(base_seed: int = STRESS_BASE_SEED) -> list[dict[str, Any]]:
    """Build deterministic 100-episode Real-Rig Sim-to-Real stress suite (`seeds 5000..5099`).

    Composition:
      - 0..49   (50 eps): Exact real purple bottle (`40x55 mm`, purple matte) across stratified
                          right / center / left & near / mid / far workspace with 1-2 distractors.
      - 50..79  (30 eps): Varied wide/tall everyday bottles (`36-46 mm` diam x `46-62 mm` height).
      - 80..99  (20 eps): Standard multi-shape objects (`earbuds_case`, `red_cube`, `green_block`,
                          `yellow_eraser`, `orange_capsule`, `purple_block`) on the exact same
                          real P=24 + elevated table_z + dark wrist rig to prevent flat/box regression.
    """
    multi_shapes = [
        "earbuds_case", "red_cube", "green_block", "yellow_eraser", "orange_capsule", "purple_block",
        "earbuds_case", "red_cube", "green_block", "yellow_eraser", "orange_capsule", "purple_block",
        "earbuds_case", "green_block", "yellow_eraser", "orange_capsule", "red_cube", "purple_block",
        "earbuds_case", "yellow_eraser",
    ]
    y_bands = [(-0.082, -0.032), (-0.030, 0.025), (0.027, 0.074)]  # right, center, left
    x_bands = [(0.195, 0.225), (0.225, 0.255), (0.255, 0.278)]     # near, mid, far
    other_pool = ["earbuds_case", "red_cube", "green_block", "yellow_eraser", "orange_capsule"]

    specs: list[dict[str, Any]] = []
    for idx in range(100):
        ep_seed = int(base_seed + idx)
        rng = np.random.default_rng(ep_seed + 31337)
        yb = y_bands[idx % 3]
        xb = x_bands[(idx // 3) % 3]
        tx = float(rng.uniform(xb[0], xb[1]))
        ty = float(rng.uniform(yb[0], yb[1]))
        tyaw = float(rng.uniform(-90.0, 90.0))
        table_z_m = float(rng.uniform(0.0025, 0.0100))
        t_jit = rng.uniform(0.93, 1.07, size=(4, 3)).tolist()

        if idx < 50:
            bucket = "wide_40x55"
            target = "blue_cylinder"
            c_diam, c_h = 0.040, 0.055
            c_rgba: tuple[float, float, float, float] | None = (0.66, 0.36, 0.74, 1.0)
            pool = other_pool
        elif idx < 80:
            bucket = "wide_varied"
            target = "blue_cylinder"
            c_diam = round(float(rng.uniform(0.036, 0.046)), 4)
            c_h = round(float(rng.uniform(0.046, 0.062)), 4)
            rgb = rng.uniform(0.18, 0.85, size=3)
            if rgb[0] > 0.68 and rgb[2] > 0.68 and rgb[1] < 0.38:
                rgb[1] = 0.55
            c_rgba = (float(rgb[0]), float(rgb[1]), float(rgb[2]), 1.0)
            pool = other_pool
        else:
            bucket = "multi_shape"
            target = multi_shapes[idx - 80]
            c_diam, c_h = 0.040, 0.055
            c_rgba = (0.66, 0.36, 0.74, 1.0)
            pool = [n for n in other_pool + ["blue_cylinder"] if n != target]

        n_dist = int(rng.integers(1, 3))
        distractors = [str(x) for x in rng.choice(pool, size=n_dist, replace=False)]
        poses: dict[str, tuple[float, float, float]] = {target: (round(tx, 4), round(ty, 4), round(tyaw, 2))}
        placed = [np.array([tx, ty], dtype=float)]
        for d_name in distractors:
            for _ in range(80):
                dx = float(rng.uniform(0.192, 0.282))
                dy = float(rng.uniform(-0.085, 0.075))
                if all(float(np.hypot(dx - p[0], dy - p[1])) >= 0.074 for p in placed):
                    placed.append(np.array([dx, dy], dtype=float))
                    poses[d_name] = (round(dx, 4), round(dy, 4), round(float(rng.uniform(-90.0, 90.0)), 2))
                    break

        active = [target] + [d for d in distractors if d in poses]
        specs.append(
            {
                "ep": idx,
                "seed": ep_seed,
                "bucket": bucket,
                "zone": ("right", "center", "left")[idx % 3],
                "target": target,
                "active_objects": active,
                "object_poses": poses,
                "cylinder_diam_m": c_diam,
                "cylinder_height_m": c_h,
                "cylinder_rgba": c_rgba,
                "table_z_m": round(table_z_m, 5),
                "tracking_jitter": t_jit,
            }
        )
    return specs


def evaluate_act_v4_stress_suite(
    *,
    policy_path: str,
    device: str = "cpu",
    replan_steps: int = 32,
    max_steps: int = 180,
    mask_source: str = "gt",
    point_jitter_px: float = 4.0,
    calib_xy_error_mm: float = 3.0,
    episode_limit: int = 100,
    inference_seed: int = 9000,
    save_video: Path | None = None,
    video_episodes: int = 6,
) -> dict[str, Any]:
    """Evaluate a LeRobot ACT policy on the 100-episode Gate-B Real-Rig Wide-Bottle Stress Suite."""
    if mask_source not in ("gt", "edgesam"):
        raise ValueError(f"Unsupported mask_source: {mask_source!r}")
    specs = build_stress_suite_specs()[: max(1, min(100, int(episode_limit)))]
    policy, preprocessor, postprocessor = evaluation.load_policy(
        policy_path,
        device=device,
        replan_steps=replan_steps,
    )
    img_size = evaluation._infer_img_size(policy, fallback=224)
    pert = PerturbationConfig(
        lens_k1=-0.26,
        joint_zero_offset_deg=2.0,
        servo_kp_scale=1.0,
        gripper_max_torque=1.25,
        control_delay_steps=0,
        friction_scale=0.55,
        camera_jitter=True,
        table_tilt_deg=1.5,
        visual_dr=False,
        show_aruco_mat=False,
    )

    bridge = None
    if mask_source == "edgesam":
        from visual_prompt_bridge import (
            CrossViewVisualPromptBridge,
            EdgeSAMSegmenter,
            InitialPrompt,
            build_sim_empty_table_calibration,
        )

        bridge = CrossViewVisualPromptBridge(EdgeSAMSegmenter())

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(save_video),
            cv2.VideoWriter_fourcc(*"mp4v"),
            20.0,
            (img_size * 3, img_size + 28),
        )

    rows: list[dict[str, Any]] = []
    replan_count = 0
    replan_infer_s = 0.0
    t0 = time.perf_counter()

    with ActV4SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=STRESS_BASE_SEED) as env:
        for sp in specs:
            ep_idx = int(sp["ep"])
            ep_seed = int(sp["seed"])
            target = str(sp["target"])
            env.configure_episode(
                cylinder_diam_m=sp["cylinder_diam_m"],
                cylinder_height_m=sp["cylinder_height_m"],
                cylinder_rgba=sp["cylinder_rgba"],
                sag_scale=1.0,
                tracking_jitter=np.asarray(sp["tracking_jitter"], dtype=np.float64),
                table_z_m=sp["table_z_m"],
                front_exposure_profile=(1.06, 0.96, 0.0),
                wrist_exposure_profile=(1.26, 0.80, 0.025),
                real_rig_visual=True,
                flat_cap_lighting=True,
            )
            env.reset(
                seed=ep_seed,
                target_object=target,
                active_objects=sp["active_objects"],
                object_poses=sp["object_poses"],
                home_deg=DEFAULT_HOME_DEG,
            )
            policy.reset()
            torch.manual_seed(int(inference_seed + ep_idx))

            last_front_mask = None
            last_wrist_mask = None
            if bridge is not None:
                calib = build_sim_empty_table_calibration(
                    env,
                    xy_error_m=float(calib_xy_error_mm) / 1000.0,
                    seed=ep_seed + 5000,
                )
                front0_bgr = env.render_camera("front")
                gt0 = env.render_target_mask("front", target) > 127
                ys0, xs0 = np.where(gt0)
                rng_pt = np.random.default_rng(ep_seed + 9999)
                jpx = float(point_jitter_px)
                cx0 = float(np.clip(xs0.mean() + rng_pt.uniform(-jpx, jpx), 2.0, env.width - 3.0))
                cy0 = float(np.clip(ys0.mean() + rng_pt.uniform(-jpx, jpx), 2.0, env.height - 3.0))
                # Mirror Phase 1 RealRobotBackend clean padded Home-frame SoM box_xyxy
                box0 = (
                    float(max(0.0, xs0.min() - 4.0)),
                    float(max(0.0, ys0.min() - 4.0)),
                    float(min(env.width - 1.0, xs0.max() + 4.0)),
                    float(min(env.height - 1.0, ys0.max() + 4.0)),
                )
                init_prompt = InitialPrompt(point_xy=(cx0, cy0), box_xyxy=box0, source=f"som_box_pt_{jpx:.1f}px")
                last_front_mask = bridge.reset_episode(front0_bgr, init_prompt, calib)

            sustained_ok = 0
            success = False
            max_lift_cm = 0.0
            final_step = max_steps
            record_this = writer is not None and ep_idx < video_episodes

            for step in range(max_steps):
                cached_act = evaluation._pop_cached_action(policy)
                if cached_act is not None:
                    cam1_rgb = cam2_rgb = cam3_rgb = None
                    if record_this:
                        if bridge is not None:
                            cam1_rgb, cam2_rgb, cam3_rgb = evaluation._compose_policy_cameras(
                                env.render_camera("front"),
                                env.render_camera("wrist"),
                                last_front_mask,
                                last_wrist_mask,
                                img_size,
                            )
                        else:
                            cam1_rgb, cam2_rgb, cam3_rgb = evaluation._render_policy_cameras(env, target, img_size)
                    with torch.inference_mode():
                        act_out = postprocessor(cached_act)
                else:
                    state_dict = env.get_perceived_joint_deg()
                    if bridge is not None:
                        front_bgr = env.render_camera("front")
                        wrist_bgr = env.render_camera("wrist")
                        last_front_mask, last_wrist_mask = bridge.update(
                            front_bgr,
                            wrist_bgr,
                            state_dict,
                            is_initial_step=(step == 0),
                        )
                        if step == 0 and getattr(bridge, "wrist_recalibrated", False) and bridge.p_world_init is not None:
                            bridge.p_world = np.asarray(bridge.p_world_init, dtype=float).copy()
                            bridge.wrist_recalibrated = False
                        cam1_rgb, cam2_rgb, cam3_rgb = evaluation._compose_policy_cameras(
                            front_bgr, wrist_bgr, last_front_mask, last_wrist_mask, img_size
                        )
                    else:
                        cam1_rgb, cam2_rgb, cam3_rgb = evaluation._render_policy_cameras(env, target, img_size)
                    state_vec = np.array([state_dict[j] for j in ALL_JOINTS], dtype=np.float32)
                    raw_obs = {
                        "observation.state": torch.from_numpy(state_vec),
                        "observation.images.camera1": evaluation._to_chw_float(cam1_rgb),
                        "observation.images.camera2": evaluation._to_chw_float(cam2_rgb),
                        "observation.images.camera3": evaluation._to_chw_float(cam3_rgb),
                        "task": "Pick up the highlighted object.",
                    }
                    t_inf = time.perf_counter()
                    with torch.inference_mode():
                        act_out = postprocessor(policy.select_action(preprocessor(raw_obs)))
                    replan_infer_s += time.perf_counter() - t_inf
                    replan_count += 1

                act_arr = (
                    act_out["action"].detach().cpu().numpy().reshape(-1)
                    if isinstance(act_out, dict)
                    else act_out.detach().cpu().numpy().reshape(-1)
                )
                cmd = {j: float(act_arr[i]) for i, j in enumerate(ALL_JOINTS)}
                env.step_joints(cmd, steps=1)

                gt = env.check_grasp_success(target, min_lift_m=0.040)
                max_lift_cm = max(max_lift_cm, float(gt["lift_cm"]))
                sustained_ok = (sustained_ok + 1) if gt["success"] else 0

                if record_this and writer is not None and cam1_rgb is not None:
                    strip = np.hstack([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in (cam1_rgb, cam2_rgb, cam3_rgb)])
                    bar = np.full((28, strip.shape[1], 3), 20, dtype=np.uint8)
                    st = "HELD" if sustained_ok >= 6 else f"lift={gt['lift_cm']:.1f}cm"
                    cv2.putText(
                        bar,
                        f"Stress Ep {ep_idx+1}/{len(specs)} [{sp['bucket']}:{sp['zone']}] step={step:3d} {st}",
                        (8, 19),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (120, 255, 120) if sustained_ok >= 6 else (235, 235, 235),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.write(np.vstack([bar, strip]))

                if sustained_ok >= 6:
                    success = True
                    final_step = step + 1
                    break

            rows.append(
                {
                    "ep": ep_idx,
                    "seed": ep_seed,
                    "bucket": sp["bucket"],
                    "zone": sp["zone"],
                    "target": target,
                    "cylinder_mm": [round(sp["cylinder_diam_m"] * 1000.0, 1), round(sp["cylinder_height_m"] * 1000.0, 1)],
                    "table_z_mm": round(sp["table_z_m"] * 1000.0, 2),
                    "success": success,
                    "steps": final_step,
                    "max_lift_cm": round(max_lift_cm, 2),
                }
            )
            if (len(rows) % 10 == 0) or (len(rows) == len(specs)):
                ok_n = sum(1 for r in rows if r["success"])
                print(
                    f"  [stress {len(rows):3d}/{len(specs)}] overall={ok_n}/{len(rows)} ({100.0*ok_n/len(rows):5.1f}%) "
                    f"| last={sp['bucket']}:{sp['zone']}({'OK' if success else 'FAIL'}, lift={max_lift_cm:.1f}cm) "
                    f"| {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if writer is not None:
        writer.release()

    def _rate(sub: list[dict[str, Any]]) -> dict[str, Any]:
        ok = sum(1 for r in sub if r["success"])
        return {"ok": ok, "total": len(sub), "rate_pct": round(100.0 * ok / max(1, len(sub)), 1) if sub else None}

    by_bucket: dict[str, dict[str, Any]] = {}
    for b in ("wide_40x55", "wide_varied", "multi_shape"):
        by_bucket[b] = _rate([r for r in rows if r["bucket"] == b])
    by_zone: dict[str, dict[str, Any]] = {}
    for z in ("right", "center", "left"):
        by_zone[z] = _rate([r for r in rows if r["zone"] == z])

    tot_ok = sum(1 for r in rows if r["success"])
    return {
        "protocol": "v4_gate_b_real_rig_wide_bottle_stress_100",
        "policy_path": policy_path,
        "mask_source": mask_source,
        "replan_steps": replan_steps,
        "max_steps": max_steps,
        "base_seed": STRESS_BASE_SEED,
        "episodes": len(rows),
        "overall_success": tot_ok,
        "overall_rate_pct": round(100.0 * tot_ok / len(rows), 1),
        "by_bucket": by_bucket,
        "by_zone": by_zone,
        "mean_replan_ms": round(1000.0 * replan_infer_s / max(1, replan_count), 2),
        "wall_s": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Cleanroom Colab Bundle Packer for ACT v4
# ---------------------------------------------------------------------------


def pack_act_v4_colab_bundle(
    output_path: Path,
    *,
    dataset_dir: Path | None = None,
) -> dict[str, Any]:
    """Pack a deterministic, secret-free `.tar.gz` bundle for Colab Pro ACT v4 training & dual-100 eval."""
    dest = Path(output_path).expanduser().resolve()
    entries: dict[str, Path] = {}

    for rel in ACT_V4_BUNDLE_FILES:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required ACT v4 bundle file missing: {src}")
        _assert_bundle_member_safe(rel, src, include_act=False)
        entries[rel] = src

    mjcf_root = ROOT / "assets/so101_mjcf"
    for src in sorted(p for p in mjcf_root.rglob("*") if p.is_file() and not _should_skip_tree_file(p)):
        rel = src.relative_to(ROOT).as_posix()
        _assert_bundle_member_safe(rel, src, include_act=False)
        entries[rel] = src

    if dataset_dir is not None:
        ds_root = Path(dataset_dir).resolve()
        if not (ds_root / "stage2_summary.json").is_file():
            raise FileNotFoundError(f"Dataset summary not found in {ds_root}")
        for src in sorted(p for p in ds_root.rglob("*") if p.is_file() and not _should_skip_tree_file(p)):
            rel_ds = f"datasets/so101_vprompt_act_v4/{src.relative_to(ds_root).as_posix()}"
            if src.name in (".env", "config.json"):
                raise RuntimeError(f"Forbidden file inside dataset: {src}")
            entries[rel_ds] = src

    ordered = [(f"{ACT_V4_BUNDLE_ROOT}/{rel}", entries[rel]) for rel in sorted(entries)]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as raw_fp:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fp, mtime=0) as gz_fp:
                with tarfile.open(fileobj=gz_fp, mode="w", format=tarfile.PAX_FORMAT) as tar:
                    for arcname, src in ordered:
                        tar.add(src, arcname=arcname, recursive=False, filter=_deterministic_tarinfo)
        hasher = hashlib.sha256()
        with tmp_path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                hasher.update(chunk)
        size_bytes = tmp_path.stat().st_size
        digest = hasher.hexdigest()
        os.replace(tmp_path, dest)
        sha_path = dest.with_name(dest.name + ".sha256")
        sha_path.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "output_path": str(dest),
        "sha256_path": str(sha_path),
        "includes_dataset": dataset_dir is not None,
        "file_count": len(ordered),
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "sha256": digest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 Sim-to-Real ACT v4 Data Factory, Stress Suite & Colab Bundler")
    parser.add_argument("--test-expert", type=int, default=0, help="Benchmark ACT v4 expert physics pass rate")
    parser.add_argument("--preview-filmstrip", action="store_true", help="Render 40x55mm Real-Domain expert filmstrip")
    parser.add_argument("--collect", type=int, default=0, help="Collect N verified ACT v4 episodes into LeRobotDataset")
    parser.add_argument("--workers", type=int, default=6, help="Parallel MuJoCo worker processes")
    parser.add_argument("--seed", type=int, default=TRAIN_V4_BASE_SEED, help="Base training seed (>=60000)")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--out", type=str, default="datasets/so101_vprompt_act_v4", help="Output dataset directory")
    parser.add_argument("--repo-id", type=str, default="local/so101_vprompt_act_v4")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--eval-stress", type=str, default=None, help="Evaluate checkpoint path on 100-ep Gate-B Stress Suite")
    parser.add_argument("--stress-episodes", type=int, default=100, help="Number of Gate-B stress episodes (max 100)")
    parser.add_argument("--mask-source", choices=["gt", "edgesam"], default="gt")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--replan-steps", type=int, default=32)
    parser.add_argument("--save-video", type=str, default=None)
    parser.add_argument("--out-json", type=str, default=None)
    parser.add_argument("--pack-bundle", type=Path, default=None, help="Pack cleanroom ACT v4 .tar.gz bundle for Colab")
    parser.add_argument("--bundle-dataset", type=Path, default=None, help="Optional pre-collected dataset dir to embed in bundle")
    args = parser.parse_args()

    if args.test_expert > 0:
        t0 = time.perf_counter()
        jobs = [(args.seed + i, TRAIN_V4_TARGET_CYCLE[i % len(TRAIN_V4_TARGET_CYCLE)]) for i in range(args.test_expert)]
        chunks = [c for c in (jobs[w :: args.workers] for w in range(args.workers)) if c]
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(_v4_worker_batch, [(c, False, args.img_size) for c in chunks]))
        rows = [r for p in parts for r in p]
        ok = sum(1 for r in rows if r["success"])
        by_obj: dict[str, list[bool]] = defaultdict(list)
        reasons: Counter[str] = Counter()
        for r in rows:
            by_obj[r["target"]].append(bool(r["success"]))
            if not r["success"]:
                reasons[r["reason"]] += 1
        print(
            f"ACT v4 Compensated Expert under FULL Sim2Real DR: {ok}/{len(rows)} ({100.0*ok/len(rows):.1f}%) "
            f"| {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        print("  per-obj:", "  ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in by_obj.items()), flush=True)
        if reasons:
            print("  fails  :", dict(reasons), flush=True)

    if args.collect > 0:
        summary = collect_act_v4_dataset(
            target_episodes=args.collect,
            out_dir=ROOT / args.out,
            repo_id=args.repo_id,
            base_seed=args.seed,
            workers=args.workers,
            img_size=args.img_size,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # Render filmstrip AFTER spawn collection so parent process never initializes EGL before workers spawn.
    if args.preview_filmstrip:
        render_v4_filmstrip(ROOT / "frames" / "act_v4_expert_filmstrip.jpg", img_size=args.img_size)

    if args.eval_stress:
        rep = evaluate_act_v4_stress_suite(
            policy_path=args.eval_stress,
            device=args.device,
            replan_steps=args.replan_steps,
            mask_source=args.mask_source,
            episode_limit=args.stress_episodes,
            save_video=Path(args.save_video) if args.save_video else None,
        )
        out_p = Path(args.out_json or f"logs/gate_b_stress_{args.mask_source}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"\n=== Gate-B Real-Rig Wide-Bottle Stress Result ({args.mask_source}, replan={args.replan_steps}) ===\n"
            f"  Overall : {rep['overall_success']}/{rep['episodes']} ({rep['overall_rate_pct']}%)\n"
            f"  Buckets : {rep['by_bucket']}\n"
            f"  Zones   : {rep['by_zone']}\n"
            f"  Saved   -> {out_p}",
            flush=True,
        )

    if args.pack_bundle is not None:
        info = pack_act_v4_colab_bundle(args.pack_bundle, dataset_dir=args.bundle_dataset)
        print(json.dumps(info, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
