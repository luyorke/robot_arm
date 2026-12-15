"""Stage 2 Zero-Teleop Data Factory for Visual-Prompted ACT / Policy on SO-ARM101.

Runs a privileged MuJoCo grasping expert (Hover-First, Wrist-Align-Second with active
1.0-2.8 cm XY hover-offset + full +/-90 deg wrist visual-servoing recovery + full S4
physical/visual domain randomization + Mask DR) and writes strictly physics-verified
episodes directly into native LeRobot 0.7 `LeRobotDataset` format (`camera1`=front,
`camera2`=wrist, `camera3`=wrist_zoom).

Usage (WSL2):
    # 1. Verify privileged expert success rate under full S4+DR (~10s) & render filmstrip
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python collect_sim_data.py --test-expert 120 --preview-filmstrip

    # 2. Collect full verified LeRobot dataset locally (free on WSL2 Mesa/EGL)
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python collect_sim_data.py --episodes 600 --workers 6 --out datasets/so101_vprompt_act_v3
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import time
from typing import Any

import cv2
import numpy as np

from kinematics import ARM_JOINTS
from sim_env import (
    ALL_JOINTS,
    DEFAULT_HOME_DEG,
    GRIPPER_SPAN_DEG,
    OBJECT_CATALOG,
    PerturbationConfig,
    SO101SimEnv,
    apply_visual_prompt,
    make_wrist_zoom,
)

HERE = Path(__file__).resolve().parent
OBJECT_NAMES = list(OBJECT_CATALOG.keys())
# 30-episode balanced cycle (x20 = 600 eps):
# elongated (need full +/-90 deg wrist align): earbuds=120, green=120, yellow=100, orange=100 (440 total)
# symmetric (roll=0): red_cube=80, blue_cylinder=80 (160 total)
TRAIN_TARGET_CYCLE = [
    "earbuds_case", "green_block", "yellow_eraser", "orange_capsule", "red_cube", "blue_cylinder",
    "earbuds_case", "green_block", "yellow_eraser", "orange_capsule", "red_cube", "blue_cylinder",
    "earbuds_case", "green_block", "yellow_eraser", "orange_capsule", "red_cube", "blue_cylinder",
    "earbuds_case", "green_block", "yellow_eraser", "orange_capsule", "red_cube", "blue_cylinder",
    "earbuds_case", "green_block", "yellow_eraser", "orange_capsule",
    "earbuds_case", "green_block",
]
JOINT_FEATURE_NAMES = [f"{j}.pos" for j in ALL_JOINTS]
IK_LIMITS = [(-105.0, 105.0), (-95.0, 95.0), (-92.0, 92.0), (-92.0, 92.0), (-95.0, 95.0)]
MAX_TILT_DEG = 30.0
HOVER_H_M = 0.072
PHASE1_PRE_OPEN_PCT = 55.0


def sample_dr_perturbation(rng: np.random.Generator) -> PerturbationConfig:
    """Sample full Sim-to-Real physical + visual domain randomization (supersedes Stage 1 S4)."""
    return PerturbationConfig(
        lens_k1=float(rng.uniform(-0.28, 0.0)) if float(rng.random()) < 0.70 else 0.0,
        joint_zero_offset_deg=float(rng.uniform(0.0, 2.5)),
        servo_kp_scale=float(rng.uniform(0.22, 1.0)),
        gripper_max_torque=float(rng.uniform(1.05, 2.60)),
        control_delay_steps=int(rng.choice([0, 0, 1])),
        friction_scale=float(rng.uniform(0.52, 1.05)),
        camera_jitter=True,
        table_tilt_deg=float(rng.uniform(0.0, 1.8)),
        visual_dr=True,
        show_aruco_mat=bool(rng.random() < 0.50),
    )


def _best_roll_and_hover_ik(
    env: SO101SimEnv,
    obj_xy: np.ndarray,
    obj_R: np.ndarray,
    grasp_h_m: float,
    pre_open_pct: float,
    q_seed: np.ndarray,
    *,
    fixed_roll: bool = False,
) -> tuple[float, np.ndarray, tuple[float, float, float]] | None:
    """Solve collision-safe wrist_roll + hover IK aligned across the object's narrow grasp axis."""
    z0 = env.table_surface_z(obj_xy)
    mid_x = float(env.kin.jaw_kinematics(pre_open_pct, span_deg=GRIPPER_SPAN_DEG)["mid_x_m"])
    jaw_off = (mid_x, 0.0, 0.0)
    hover_xyz = np.array([float(obj_xy[0]), float(obj_xy[1]), z0 + HOVER_H_M], dtype=float)
    grasp_xyz = np.array([float(obj_xy[0]), float(obj_xy[1]), z0 + grasp_h_m], dtype=float)

    # Object local +X is narrow axis (jaws close along local +X -> perpendicular to local +Y long axis)
    want_xy = obj_R[:2, 0].copy()
    n = float(np.linalg.norm(want_xy))
    want_xy = want_xy / n if n > 1e-6 else np.array([1.0, 0.0], dtype=float)
    # Give the undirected narrow axis one sign relative to the robot-to-object
    # ray. Half-turn-equivalent poses then select the same jaw side. The seam
    # at a perpendicular axis is necessary with finite wrist travel.
    radial = obj_xy / max(float(np.linalg.norm(obj_xy)), 1e-6)
    tangent = np.array([-radial[1], radial[0]])
    side = float(want_xy @ radial)
    if side < -1e-8 or (abs(side) <= 1e-8 and float(want_xy @ tangent) < 0):
        want_xy = -want_xy

    best: tuple[float, float, float, np.ndarray] | None = None
    for r in ([0.0] if fixed_roll else np.arange(-90.0, 90.1, 5.0)):
        qh, pe_h, tilt_h = env.kin.ik(
            hover_xyz, q_seed, float(r), IK_LIMITS, point_down=True, iters=45, jaw_offset_m=jaw_off
        )
        if pe_h > 0.005 or tilt_h > MAX_TILT_DEG:
            continue
        qg, pe_g, tilt_g = env.kin.ik(
            grasp_xyz, qh, float(r), IK_LIMITS, point_down=True, iters=35, warm_only=True, jaw_offset_m=jaw_off
        )
        if pe_g > 0.005 or tilt_g > MAX_TILT_DEG:
            continue
        # Also verify closed-jaw midpoint at grasp depth is reachable
        _, pe_c, tilt_c = env.kin.ik(
            grasp_xyz, qg, float(r), IK_LIMITS, point_down=True, iters=25, warm_only=True, jaw_offset_m=(0.0, 0.0, 0.0)
        )
        if pe_c > 0.006 or tilt_c > MAX_TILT_DEG:
            continue

        alignment = float(env.kin.jaw_axis_xy(qh) @ want_xy)
        if not fixed_roll and alignment <= 0:
            continue
        align_err = 0.0 if fixed_roll else 1.0 - alignment
        limit_pen = 0.03 * abs(float(r)) / 90.0
        cost = align_err + limit_pen
        rank = (round(cost, 9), abs(float(r)), float(r))
        if best is None or rank < best[:3]:
            best = (*rank, qh.copy())

    if best is None:
        return None
    return best[2], best[3], jaw_off


def _sag_compensated_perceived_cmd(
    env: SO101SimEnv,
    q_true_des: np.ndarray,
    grip_pct: float,
) -> dict[str, float]:
    """Convert desired true physical joint angles into perceived command with soft-servo sag compensation."""
    true_now = env.get_true_joint_deg()
    kp_scale = env.cfg.servo_kp_scale
    ff_gain = float(np.clip((0.75 - kp_scale) * 0.85, 0.0, 0.55))
    cmd: dict[str, float] = {}
    for i, j in enumerate(ARM_JOINTS):
        err = float(np.clip(float(q_true_des[i]) - true_now[j], -6.0, 6.0))
        q_true_cmd = float(q_true_des[i]) + ff_gain * err
        cmd[j] = float(np.clip(q_true_cmd + env._joint_offset_deg[j], -170.0, 170.0))
    cmd["gripper"] = float(np.clip(grip_pct, 0.0, 100.0))
    return cmd


def _capture_step(
    env: SO101SimEnv,
    target: str,
    cmd_perceived: dict[str, float],
    *,
    render: bool,
    img_size: int,
    rng: np.random.Generator,
    augment_mask: bool,
) -> dict[str, Any]:
    """Record pre-action state/images (with visual prompt), execute 1 physics step at 20 Hz."""
    state_dict = env.get_perceived_joint_deg()
    state_vec = np.array([state_dict[j] for j in ALL_JOINTS], dtype=np.float32)
    action_vec = np.array([cmd_perceived[j] for j in ALL_JOINTS], dtype=np.float32)

    rec: dict[str, Any] = {"state": state_vec, "action": action_vec}
    if render:
        front_bgr = env.render_camera("front")
        wrist_bgr = env.render_camera("wrist")
        front_mask = env.render_target_mask("front", target)
        wrist_mask = env.render_target_mask("wrist", target)

        # Occasional 1-frame single-camera mask flicker during training DR (never both cameras)
        drop_front = augment_mask and float(rng.random()) < 0.04
        drop_wrist = augment_mask and (not drop_front) and float(rng.random()) < 0.04

        front_p = apply_visual_prompt(front_bgr, None if drop_front else front_mask, rng=rng, augment=augment_mask)
        wrist_p = apply_visual_prompt(wrist_bgr, None if drop_wrist else wrist_mask, rng=rng, augment=augment_mask)
        wrist_z = make_wrist_zoom(wrist_p, out_size=img_size)

        cam1 = cv2.cvtColor(cv2.resize(front_p, (img_size, img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        cam2 = cv2.cvtColor(cv2.resize(wrist_p, (img_size, img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        cam3 = cv2.cvtColor(wrist_z, cv2.COLOR_BGR2RGB)
        rec["camera1"] = cam1
        rec["camera2"] = cam2
        rec["camera3"] = cam3

    env.step_joints(cmd_perceived, steps=1)
    return rec


def run_privileged_expert_episode(
    env: SO101SimEnv,
    *,
    seed: int,
    target: str,
    render: bool = True,
    img_size: int = 224,
    augment_mask: bool = True,
    inject_recovery_prob: float = 0.75,
) -> dict[str, Any]:
    """Execute one smooth 20 Hz Hover-First, Wrist-Align-Second privileged-expert pick episode."""
    rng = np.random.default_rng(seed)
    env.cfg = sample_dr_perturbation(rng)

    # Randomize starting Home pose slightly so policy never overfits to 1 Home config.
    # Keeping Phase 1 at wrist_roll = home_rand["wrist_roll"] (~0 +/-12 deg) makes Phase 1
    # purely position-driven (zero unobservable yaw guessing from Home) and forces Phase 2
    # to demonstrate full +/-90 deg wrist-camera orientation alignment at Hover.
    home_rand = dict(DEFAULT_HOME_DEG)
    for j in ARM_JOINTS:
        span = 12.0 if j == "wrist_roll" else 5.0
        home_rand[j] = float(DEFAULT_HOME_DEG[j] + rng.uniform(-span, span))
    home_rand["gripper"] = float(rng.uniform(4.0, 20.0))

    env.reset(seed=seed, target_object=target, home_deg=home_rand)
    spec = OBJECT_CATALOG[target]
    pos0, R0 = env.get_object_pose(target)

    # Optimal pre-grasp aperture & deep-pocket arc-safe grasp height
    fixed_roll = target in ("red_cube", "blue_cylinder")
    # A square at fixed roll can present its diagonal to the jaws.
    width_m = spec["width_m"] * (np.sqrt(2) if target == "red_cube" else 1.0)
    margin_m = 0.036 if target in ("earbuds_case", "green_block") else 0.034
    pre_open = float(env.kin.pre_grasp_open_pct(width_m, margin_m=margin_m, span_deg=GRIPPER_SPAN_DEG))
    min_arc_z = float(env.kin.min_arc_safe_grasp_z(pre_open, span_deg=GRIPPER_SPAN_DEG, table_clearance_m=0.0025))
    h_m = float(spec["height_m"])
    grasp_h_m = min_arc_z if h_m <= 0.032 else max(min_arc_z, min(0.024, h_m * 0.42))

    q_true0 = np.array([env.get_true_joint_deg()[j] for j in ARM_JOINTS], dtype=float)
    sol = _best_roll_and_hover_ik(env, pos0[:2], R0, grasp_h_m, pre_open, q_true0, fixed_roll=fixed_roll)
    if sol is None:
        return {"success": False, "reason": "ik_no_solution", "target": target, "n_frames": 0, "frames": []}
    roll_opt, q_hover_true, jaw_off_open = sol

    # Phase-1 neutral hover (object-size & orientation agnostic: universal aperture + neutral wrist_roll)
    pre_open_p1 = PHASE1_PRE_OPEN_PCT
    mid_x_p1 = float(env.kin.jaw_kinematics(pre_open_p1, span_deg=GRIPPER_SPAN_DEG)["mid_x_m"])
    jaw_off_p1 = (mid_x_p1, 0.0, 0.0)
    roll_p1 = float(np.clip(q_true0[4], -20.0, 20.0))
    hover_nom_xyz = np.array([float(pos0[0]), float(pos0[1]), env.table_surface_z(pos0[:2]) + HOVER_H_M], dtype=float)
    q_hover_neutral, pe_n, tilt_n = env.kin.ik(
        hover_nom_xyz, q_true0, roll_p1, IK_LIMITS, point_down=True, iters=45, jaw_offset_m=jaw_off_p1
    )
    if pe_n > 0.006 or tilt_n > MAX_TILT_DEG:
        # Rare fallback near workspace edge: hover directly at optimal roll
        q_hover_neutral = q_hover_true.copy()
        roll_p1 = roll_opt
        jaw_off_p1 = jaw_off_open
        pre_open_p1 = pre_open

    # Active XY misalignment recovery injection (75% of episodes, 1.0-2.8 cm so target stays in wrist view)
    use_recovery = float(rng.random()) < inject_recovery_prob
    q_p1_target = q_hover_neutral.copy()
    if use_recovery:
        for _ in range(12):
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            rad = float(rng.uniform(0.010, 0.028))
            off_xy = pos0[:2] + np.array([rad * np.cos(ang), rad * np.sin(ang)], dtype=float)
            off_xyz = np.array([off_xy[0], off_xy[1], env.table_surface_z(off_xy) + HOVER_H_M + rng.uniform(-0.004, 0.008)])
            q_cand, pe, tilt = env.kin.ik(
                off_xyz, q_hover_neutral, roll_p1, IK_LIMITS, point_down=True, iters=35, warm_only=True, jaw_offset_m=jaw_off_p1
            )
            if pe <= 0.005 and tilt <= MAX_TILT_DEG:
                q_p1_target = q_cand
                break
        else:
            use_recovery = False

    frames: list[dict[str, Any]] = []
    g_start = float(env.get_true_joint_deg()["gripper"])

    # --- Phase 0: Brief initial settle (2 steps = 0.1 s) ---
    for _ in range(2):
        cmd = _sag_compensated_perceived_cmd(env, q_true0, g_start)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # --- Phase 1: Coarse approach Home -> Neutral-Roll Hover (24-30 steps) ---
    n_p1 = int(rng.integers(24, 31))
    for k in range(1, n_p1 + 1):
        alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / n_p1)))
        q_des = q_true0 + alpha * (q_p1_target - q_true0)
        g_des = g_start + alpha * (pre_open_p1 - g_start)
        cmd = _sag_compensated_perceived_cmd(env, q_des, g_des)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # --- Phase 2: Wrist Visual-Servoing Centering + Full +/-90 deg Wrist Alignment ---
    q_cur_true = np.array([env.get_true_joint_deg()[j] for j in ARM_JOINTS], dtype=float)
    g_p2_start = float(env.get_true_joint_deg()["gripper"])
    mid_p2_start = float(env.kin.jaw_kinematics(g_p2_start, span_deg=GRIPPER_SPAN_DEG)["mid_x_m"])
    cur_center = env.kin.grasp_center(q_cur_true, (mid_p2_start, 0.0, 0.0))
    roll_start = float(q_cur_true[4])
    roll_delta = abs(roll_opt - roll_start)
    if use_recovery or roll_delta > 6.0:
        base_steps = int(round(12.0 + roll_delta / 5.5))
        n_p2 = int(np.clip(base_steps + int(rng.integers(-1, 3)), 14, 30))
        move_steps = n_p2 - 2  # final 2 frames settle aligned hover pose before descending
    else:
        n_p2 = 6
        move_steps = 4
    seed_q = q_cur_true.copy()
    for k in range(1, n_p2 + 1):
        frac = min(1.0, k / max(1, move_steps))
        alpha = 0.5 * (1.0 - float(np.cos(np.pi * frac)))
        obj_live, _ = env.get_object_pose(target)
        goal_hover = np.array([obj_live[0], obj_live[1], env.table_surface_z(obj_live[:2]) + HOVER_H_M], dtype=float)
        p_k = cur_center + alpha * (goal_hover - cur_center)
        r_k = roll_start + alpha * (roll_opt - roll_start)
        g_k = g_p2_start + alpha * (pre_open - g_p2_start)
        mid_k = float(env.kin.jaw_kinematics(g_k, span_deg=GRIPPER_SPAN_DEG)["mid_x_m"])
        q_des, pe, _ = env.kin.ik(
            p_k, seed_q, r_k, IK_LIMITS, point_down=True, iters=30, warm_only=True, jaw_offset_m=(mid_k, 0.0, 0.0)
        )
        if pe <= 0.008:
            seed_q = q_des
        cmd = _sag_compensated_perceived_cmd(env, seed_q, g_k)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # --- Phase 3: Straight Vertical Descent tracking live object XY (16-20 steps) ---
    n_p3 = int(rng.integers(16, 21))
    q_desc0 = np.array([env.get_true_joint_deg()[j] for j in ARM_JOINTS], dtype=float)
    start_z = float(env.kin.grasp_center(q_desc0, jaw_off_open)[2])
    seed_q = q_desc0.copy()
    for k in range(1, n_p3 + 1):
        alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / n_p3)))
        obj_live, _ = env.get_object_pose(target)
        z_goal = env.table_surface_z(obj_live[:2]) + grasp_h_m
        p_k = np.array([obj_live[0], obj_live[1], start_z + alpha * (z_goal - start_z)], dtype=float)
        q_des, pe, _ = env.kin.ik(p_k, seed_q, roll_opt, IK_LIMITS, point_down=True, iters=30, warm_only=True, jaw_offset_m=jaw_off_open)
        if pe <= 0.008:
            seed_q = q_des
        cmd = _sag_compensated_perceived_cmd(env, seed_q, pre_open)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # --- Phase 4: Virtual Parallel-Jaw Coordinated Close & Firm Clamp (18-22 steps) ---
    n_close = 14
    obj_at_close, _ = env.get_object_pose(target)
    close_center = np.array([obj_at_close[0], obj_at_close[1], env.table_surface_z(obj_at_close[:2]) + grasp_h_m], dtype=float)
    prev_g = float(env.get_true_joint_deg()["gripper"])
    stall_streak = 0
    clamp_goal = 0.0
    for k in range(1, n_close + 1):
        g_cmd = pre_open * (1.0 - k / n_close)
        if stall_streak == 0:
            # Track symmetric jaw midpoint as moving jaw closes toward fixed jaw
            mid_k = float(env.kin.jaw_kinematics(prev_g, span_deg=GRIPPER_SPAN_DEG)["mid_x_m"])
            q_des, pe, _ = env.kin.ik(
                close_center, seed_q, roll_opt, IK_LIMITS, point_down=True, iters=25, warm_only=True, jaw_offset_m=(mid_k, 0.0, 0.0)
            )
            if pe <= 0.008:
                seed_q = q_des
        cmd = _sag_compensated_perceived_cmd(env, seed_q, g_cmd)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

        actual_g = float(env.get_true_joint_deg()["gripper"])
        if k >= 2 and (actual_g - g_cmd) >= 5.0 and abs(actual_g - prev_g) < 1.2:
            stall_streak += 1
        else:
            stall_streak = 0
        prev_g = actual_g
        if stall_streak >= 2:
            clamp_goal = max(0.0, actual_g - 14.0)
            break
    else:
        clamp_goal = 0.0

    # Firm squeeze settle (6 steps = 0.3 s, XY frozen)
    for k in range(1, 7):
        g_hold = prev_g + (k / 6.0) * (clamp_goal - prev_g)
        cmd = _sag_compensated_perceived_cmd(env, seed_q, g_hold)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # --- Phase 5: Strictly Vertical Lift (+7.5 cm) + Hold (0.4 s) ---
    q_lift0 = np.array([env.get_true_joint_deg()[j] for j in ARM_JOINTS], dtype=float)
    tcp0 = env.kin.tcp(q_lift0)
    lift_z = max(float(tcp0[2]) + 0.068, env.table_surface_z(tcp0[:2]) + 0.078)
    n_lift = 18
    seed_q = q_lift0.copy()
    for k in range(1, n_lift + 1):
        alpha = 0.5 * (1.0 - float(np.cos(np.pi * k / n_lift)))
        p_k = np.array([tcp0[0], tcp0[1], tcp0[2] + alpha * (lift_z - tcp0[2])], dtype=float)
        q_des, pe, _ = env.kin.ik(p_k, seed_q, roll_opt, IK_LIMITS, point_down=True, iters=25, warm_only=True)
        if pe <= 0.008:
            seed_q = q_des
        cmd = _sag_compensated_perceived_cmd(env, seed_q, clamp_goal)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))

    # Steady hold (8 steps = 0.4 s) to guarantee object does not slip out
    hold_ok_steps = 0
    for _ in range(8):
        cmd = _sag_compensated_perceived_cmd(env, seed_q, clamp_goal)
        frames.append(_capture_step(env, target, cmd, render=render, img_size=img_size, rng=rng, augment_mask=augment_mask))
        gt = env.check_grasp_success(target, min_lift_m=0.045)
        hold_ok_steps += int(gt["success"])

    success = hold_ok_steps == 8
    task_str = "Pick up the highlighted object."

    return {
        "success": success,
        "reason": "ok" if success else f"hold_{hold_ok_steps}/8_lift_{gt['lift_cm']}cm_con_{gt['jaw_contacts']}",
        "target": target,
        "task": task_str,
        "recovery": use_recovery,
        "n_frames": len(frames),
        "lift_cm": gt["lift_cm"],
        "hold_ok_steps": hold_ok_steps,
        "roll_deg": roll_opt,
        "pre_open_pct": pre_open,
        "initial_yaw_deg": float(np.degrees(np.arctan2(R0[1, 0], R0[0, 0]))),
        "frames": frames if success else [],
    }


_WORKER_ENV: SO101SimEnv | None = None
_WORKER_CFG: tuple[bool, int] | None = None


def _get_worker_env(render: bool, img_size: int) -> SO101SimEnv:
    global _WORKER_ENV, _WORKER_CFG
    cfg_key = (render, img_size)
    if _WORKER_ENV is None or _WORKER_CFG != cfg_key:
        if _WORKER_ENV is not None:
            _WORKER_ENV.close()
        w, h = (320, 240) if render else (160, 120)
        _WORKER_ENV = SO101SimEnv(perturbation=PerturbationConfig(), width=w, height=h, control_hz=20, seed=0)
        _WORKER_CFG = cfg_key
    return _WORKER_ENV


def _expert_worker_batch(args: tuple[list[tuple[int, str]], bool, int]) -> list[dict[str, Any]]:
    jobs, render, img_size = args
    env = _get_worker_env(render, img_size)
    results: list[dict[str, Any]] = []
    for ep_seed, target in jobs:
        res = run_privileged_expert_episode(
            env, seed=ep_seed, target=target, render=render, img_size=img_size, augment_mask=True
        )
        res["seed"] = ep_seed
        results.append(res)
    return results


def render_filmstrip(out_path: Path, seed: int = 2026, img_size: int = 224) -> None:
    """Render a 5-stage visual audit filmstrip showing all 3 cameras + magenta visual prompts."""
    with SO101SimEnv(perturbation=PerturbationConfig(), width=320, height=240, control_hz=20, seed=seed) as env:
        for attempt in range(20):
            res = run_privileged_expert_episode(
                env, seed=seed + attempt, target="green_block", render=True, img_size=img_size, augment_mask=True, inject_recovery_prob=1.0
            )
            if res["success"] and abs(res["roll_deg"]) >= 50.0:
                break
        if not res["success"]:
            raise RuntimeError(f"Filmstrip episode failed: {res['reason']}")

    fr = res["frames"]
    n = len(fr)
    idxs = [0, int(n * 0.24), int(n * 0.48), int(n * 0.72), n - 1]
    labels = ["1. Start (Home)", "2. Neutral Hover", "3. Wrist Aligned", "4. Symm Close", "5. Lifted & Held"]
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
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved 3-camera x 5-phase expert filmstrip ({n} frames, roll={res['roll_deg']}deg, lift={res['lift_cm']}cm) -> {out_path}", flush=True)


def collect_lerobot_dataset(
    *,
    target_episodes: int,
    out_dir: Path,
    repo_id: str,
    base_seed: int,
    workers: int,
    img_size: int = 224,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Generate `target_episodes` strictly verified episodes directly into a LeRobot 0.7 dataset."""
    import av
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    av.logging.set_level(av.logging.ERROR)

    if out_dir.exists():
        if overwrite:
            shutil.rmtree(out_dir)
        else:
            raise FileExistsError(f"Output dataset directory already exists: {out_dir}. Pass --overwrite to replace.")

    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": JOINT_FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": JOINT_FEATURE_NAMES},
        "observation.images.camera1": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
        "observation.images.camera2": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
        "observation.images.camera3": {"dtype": "video", "shape": (img_size, img_size, 3), "names": ["height", "width", "channels"]},
    }

    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=20,
        features=features,
        root=out_dir,
        robot_type="so101_follower",
        use_videos=True,
        streaming_encoding=True,
        # Offline episodes are already buffered and drained by save_episode;
        # the default 30-frame queue silently drops frames during burst writes.
        encoder_queue_maxsize=0,
        batch_encoding_size=1,
        encoder_threads=4,
        rgb_encoder=RGBEncoderConfig(vcodec="h264", g=4, crf=26),
    )

    t0 = time.perf_counter()
    saved = 0
    attempted = 0
    per_obj_ok: Counter[str] = Counter()
    per_obj_try: Counter[str] = Counter()
    fail_reasons: Counter[str] = Counter()
    total_frames = 0
    recovery_count = 0
    next_seed = base_seed
    max_in_flight = max(workers * 2, 6)
    targets = deque(TRAIN_TARGET_CYCLE[i % len(TRAIN_TARGET_CYCLE)] for i in range(target_episodes))
    episode_records = []

    def _submit_one(pool_obj, obj: str) -> Any:
        nonlocal next_seed
        seed_now = next_seed
        next_seed += 1
        return pool_obj.submit(_expert_worker_batch, ([(seed_now, obj)], True, img_size))

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        pending = deque(_submit_one(pool, targets.popleft()) for _ in range(min(max_in_flight, len(targets))))
        while saved < target_episodes and pending:
            # Consume in submission order so worker timing cannot change dataset membership.
            fut = pending.popleft()
            res = fut.result()[0]
            attempted += 1
            per_obj_try[res["target"]] += 1
            if not res["success"]:
                fail_reasons[res["reason"]] += 1
                targets.appendleft(res["target"])
                if attempted >= max(20, target_episodes * 3):
                    raise RuntimeError("Expert failed too many attempts; inspect failures before collecting more.")
            else:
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
                total_frames += res["n_frames"]
                per_obj_ok[res["target"]] += 1
                if res["recovery"]:
                    recovery_count += 1
                if saved % 25 == 0 or saved == target_episodes:
                    elapsed = time.perf_counter() - t0
                    rate = saved / max(1e-6, elapsed)
                    eta = (target_episodes - saved) / max(1e-6, rate)
                    print(
                        f"  [{saved:4d}/{target_episodes}] frames={total_frames:6d} | "
                        f"expert_ok={100.0*saved/max(1,attempted):5.1f}% | {rate:.2f} ep/s | ETA {eta:.0f}s",
                        flush=True,
                    )
            # Keep pipeline full until enough episodes are in flight
            while targets and len(pending) < max_in_flight:
                pending.append(_submit_one(pool, targets.popleft()))
        for fut in pending:
            fut.cancel()

    ds.finalize()
    decoded_frames = {}
    for key in ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3"):
        count = 0
        for video_path in sorted((out_dir / "videos" / key).rglob("*.mp4")):
            with av.open(str(video_path)) as video:
                count += sum(1 for _ in video.decode(video=0))
        if count != total_frames:
            raise RuntimeError(f"Video/action mismatch for {key}: {count} decoded frames vs {total_frames} actions")
        decoded_frames[key] = count
    wall_s = round(time.perf_counter() - t0, 1)
    size_mb = round(sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024 * 1024), 1)
    summary = {
        "data_version": "v3_act",
        "task": "Pick up the highlighted object.",
        "img_size": img_size,
        "base_seed": base_seed,
        "target_cycle": TRAIN_TARGET_CYCLE,
        "roll_strategy": "hover_first_wrist_align_5deg_directed_radial_half_plane",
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
    (out_dir / "stage2_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "episode_provenance.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in episode_records), encoding="utf-8"
    )
    print(f"\nDataset finalized -> {out_dir} ({size_mb} MB, {wall_s}s)", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Zero-Teleop Privileged Expert & LeRobot Dataset Factory")
    parser.add_argument("--test-expert", type=int, default=0, help="Benchmark privileged expert physics rate (no render)")
    parser.add_argument("--preview-filmstrip", action="store_true", help="Render 3-camera x 5-phase visual audit strip")
    parser.add_argument("--episodes", type=int, default=0, help="Number of verified episodes to record into LeRobotDataset")
    parser.add_argument("--workers", type=int, default=6, help="Parallel MuJoCo worker processes")
    parser.add_argument("--seed", type=int, default=40000, help="Base seed (disjoint from frozen evaluation seeds 2000..2099)")
    parser.add_argument("--img-size", type=int, default=224, help="Square camera image size (224 for ACT ResNet-18)")
    parser.add_argument("--out", type=str, default="datasets/so101_vprompt_act_v3", help="Output LeRobot dataset root")
    parser.add_argument("--repo-id", type=str, default="local/so101_vprompt_act_v3", help="LeRobot repo_id metadata")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output dataset directory")
    args = parser.parse_args()

    if args.test_expert > 0:
        t0 = time.perf_counter()
        jobs = [(args.seed + i, OBJECT_NAMES[i % len(OBJECT_NAMES)]) for i in range(args.test_expert)]
        chunks = [jobs[w :: args.workers] for w in range(args.workers)]
        chunks = [c for c in chunks if c]
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(_expert_worker_batch, [(c, False, args.img_size) for c in chunks]))
        rows = [r for p in parts for r in p]
        ok = sum(1 for r in rows if r["success"])
        by_obj: dict[str, list[bool]] = defaultdict(list)
        reasons = Counter()
        for r in rows:
            by_obj[r["target"]].append(r["success"])
            if not r["success"]:
                reasons[r["reason"]] += 1
        print(
            f"Privileged Expert under FULL S4+DR: {ok}/{len(rows)} ({100.0*ok/len(rows):.1f}%) "
            f"| mean_frames={np.mean([r['n_frames'] for r in rows if r['success']]):.1f} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        print("  per-obj:", "  ".join(f"{k}:{sum(v)}/{len(v)}" for k, v in by_obj.items()), flush=True)
        if reasons:
            print("  fails  :", dict(reasons), flush=True)

    if args.preview_filmstrip:
        render_filmstrip(HERE / "frames" / "stage2_expert_filmstrip.jpg", img_size=args.img_size)

    if args.episodes > 0:
        summary = collect_lerobot_dataset(
            target_episodes=args.episodes,
            out_dir=HERE / args.out,
            repo_id=args.repo_id,
            base_seed=args.seed,
            workers=args.workers,
            img_size=args.img_size,
            overwrite=args.overwrite,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
