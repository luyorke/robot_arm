"""Stage 4 Real-Robot Visual-Prompted ACT + EdgeSAM Cross-View Closed-Loop Runner.

Runs the exact Stage 3b verified pipeline on the physical SO-ARM101 follower arm using
local CPU only (~1.0 s per 32-step phase replan, 0 extra VLM calls after frame 0):

  1. Frame 0 grounding:
     - `--mode point --px U V` : zero-API-cost manual pixel on the 640x480 front image
     - `--mode gemini --task "..."` : 1 call to Gemini Robotics-ER 2 (`agent.ground_scene`)
  2. Cross-View Visual Prompting (`visual_prompt_bridge.py`):
     EdgeSAM-3x ONNX -> calibrated tabletop 3D lifting (`table_calibration.local.json`) ->
     SO-101 FK wrist projection -> shading-invariant whole-object wrist mask.
  3. Safety-Guarded ACT Execution (`arm.SO101Arm`):
     - Mandatory `--dry-run` mode previews masks, FK projection, and 32-step clearances
       with ZERO torque enabled.
     - Live mode enforces calibrated joint limits, cable-safe wrist_roll (+/-95 deg),
       per-step velocity slew clamp, multi-link tabletop floor clearance guard (including
       rotary moving-jaw swept arc), camera freshness guard, and safe hold on Ctrl+C.

CLI usage (WSL2, with Windows camera bridge running on http://127.0.0.1:8765):
    # 1) Zero-torque visual & safety dry-run using a pixel on frames/front_test.jpg
    python run_real_act.py --mode point --px 350 330 --dry-run

    # 2) Half-speed live closed-loop pick (10 Hz = 0.5x speed for first real test)
    python run_real_act.py --mode point --px 350 330 --speed-scale 0.5

    # 3) Natural-language Gemini closed-loop pick
    python run_real_act.py --mode gemini --task "Pick up the red cube." --speed-scale 0.75
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import torch

from arm import (
    ALL_JOINTS,
    DEFAULT_PORT,
    DEFAULT_ROBOT_ID,
    SO101Arm,
    load_config,
    load_table_calibration,
    read_only_diagnose,
)
from cameras import DualCameraRig
from eval_sim_policy import _compose_policy_cameras, _infer_img_size, _pop_cached_action, _to_chw_float, load_policy
from kinematics import ARM_JOINTS
from sim_env import DEFAULT_HOME_DEG
from visual_prompt_bridge import (
    CrossViewVisualPromptBridge,
    EdgeSAMSegmenter,
    InitialPrompt,
    ground_with_gemini,
)

HERE = Path(__file__).resolve().parent
DEFAULT_POLICY_DIR = HERE / "logs" / "act_so101_vprompt_v3" / "pretrained_model"
BRIDGE_IMG_W = 320
BRIDGE_IMG_H = 240
POLICY_HZ = 20.0
TASK_STR = "Pick up the highlighted object."


def _align_wrist_320(wrist_320: np.ndarray, shift_xy: tuple[float, float]) -> np.ndarray:
    """Shift real wrist image (on 320x240) to match MuJoCo CAD wrist_cam optical axis."""
    dx, dy = float(shift_xy[0]), float(shift_xy[1])
    if abs(dx) < 1e-3 and abs(dy) < 1e-3:
        return wrist_320
    M = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(wrist_320, M, (wrist_320.shape[1], wrist_320.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def _scale_table_calib(table: dict[str, Any], target_w: int = BRIDGE_IMG_W, target_h: int = BRIDGE_IMG_H) -> dict[str, Any]:
    """Return a copy of `table_calibration` scaled to `(target_w, target_h)` for bridge 3D lifting."""
    orig_w, orig_h = [int(v) for v in table.get("image_size", [640, 480])]
    sx = float(target_w) / max(1.0, float(orig_w))
    sy = float(target_h) / max(1.0, float(orig_h))
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    H_orig = np.asarray(table["H"], dtype=np.float64)
    out = dict(table)
    out["H"] = (H_orig @ S_inv).tolist()
    out["image_size"] = [int(target_w), int(target_h)]
    if table.get("aruco_all_corners_px"):
        out["aruco_all_corners_px"] = {
            str(k): (np.asarray(v, dtype=np.float64) * np.array([sx, sy], dtype=np.float64)).tolist()
            for k, v in table["aruco_all_corners_px"].items()
        }
    return out


def _configure_act_gripper(
    arm: SO101Arm,
    *,
    p_coeff: int = 28,
    max_torque: int = 680,
    prot_curr: int = 380,
    overload_torque: int = 55,
) -> None:
    """Safely firm up ONLY the gripper servo (leaving all 5 arm joints torque-locked)."""
    bus = getattr(getattr(arm, "_robot", None), "bus", None)
    if bus is None:
        return
    bus.disable_torque("gripper")
    try:
        bus.write("P_Coefficient", "gripper", int(p_coeff))
        bus.write("Max_Torque_Limit", "gripper", int(max_torque))
        bus.write("Protection_Current", "gripper", int(prot_curr))
        bus.write("Overload_Torque", "gripper", int(overload_torque))
        present = bus.read("Present_Position", "gripper", normalize=False)
        bus.write("Goal_Position", "gripper", present, normalize=False)
    finally:
        bus.enable_torque("gripper")


def safe_filter_action(
    arm: SO101Arm,
    cur_pose: dict[str, float],
    raw_cmd: dict[str, float],
    *,
    prev_cmd: dict[str, float] | None = None,
    max_step_deg: float = 4.5,
    max_lead_deg: float = 22.0,
    max_grip_step_pct: float = 12.0,
    max_grip_lead_pct: float = 45.0,
    min_floor_clearance_m: float = 0.0,
    hard_abort_clearance_m: float = -0.015,
) -> tuple[dict[str, float], dict[str, float]]:
    """Clamp joint limits + command slew rate + max tracking lead, and enforce tabletop floor guard.

    Slew rate is clamped relative to `prev_cmd` (not the gravity-lagging encoder `cur_pose`) so
    soft `P=16` STS3215 servos keep proportional torque headroom to lift `elbow_flex`/`wrist_flex`
    against gravity and squeeze the gripper firmly, while `max_lead_deg` prevents stall windup.
    """
    ref = prev_cmd if prev_cmd is not None else cur_pose
    safe: dict[str, float] = {}
    for j in ARM_JOINTS:
        clamped = arm._clamp(j, float(raw_cmd[j]))
        step_lim = float(ref[j]) + float(np.clip(clamped - float(ref[j]), -max_step_deg, max_step_deg))
        lead_lim = float(cur_pose[j]) + float(np.clip(step_lim - float(cur_pose[j]), -max_lead_deg, max_lead_deg))
        safe[j] = arm._clamp(j, lead_lim)

    g_clamped = arm._clamp("gripper", float(raw_cmd["gripper"]))
    g_step = float(ref["gripper"]) + float(
        np.clip(g_clamped - float(ref["gripper"]), -max_grip_step_pct, max_grip_step_pct)
    )
    g_lead = float(cur_pose["gripper"]) + float(
        np.clip(g_step - float(cur_pose["gripper"]), -max_grip_lead_pct, max_grip_lead_pct)
    )
    safe["gripper"] = arm._clamp("gripper", g_lead)

    q_next = np.array([safe[j] for j in ARM_JOINTS], dtype=float)
    q_cur = np.array([float(cur_pose[j]) for j in ARM_JOINTS], dtype=float)
    q_ref = np.array([float(ref[j]) for j in ARM_JOINTS], dtype=float)
    g_lo = min(float(cur_pose["gripper"]), safe["gripper"])
    g_hi = max(float(cur_pose["gripper"]), safe["gripper"])

    clearances = arm._floor_clearances(q_next, g_lo, g_hi)
    worst_label, worst_val = min(clearances.items(), key=lambda kv: kv[1])
    if worst_val >= min_floor_clearance_m - 1e-5:
        return safe, clearances

    cur_clear = arm._floor_clearances(q_cur, g_lo, g_hi)
    cur_worst = min(cur_clear.values())
    # Always allow upward recovery if the next command increases floor clearance
    if worst_val > cur_worst + 1e-4 and cur_worst >= hard_abort_clearance_m:
        return safe, clearances

    # Hard abort if deeply below safety floor
    if worst_val < hard_abort_clearance_m and cur_worst < hard_abort_clearance_m:
        raise RuntimeError(
            f"Safety floor guard halted motion: {worst_label} clearance={worst_val*1000:.1f} mm "
            f"(< {hard_abort_clearance_m*1000:.1f} mm)."
        )

    # Soft floor clamp: binary-search elevation/wrist joints while keeping lateral shoulder_pan free
    ref_clear = arm._floor_clearances(q_ref, g_lo, g_hi)
    if min(ref_clear.values()) >= min_floor_clearance_m - 1e-5:
        q_anchor, anchor_clear = q_ref.copy(), ref_clear
    elif cur_worst >= min_floor_clearance_m - 1e-5:
        q_anchor, anchor_clear = q_cur.copy(), cur_clear
    else:
        # Already lightly grazing (-15..0 mm): hold elevation joints but allow lateral shoulder_pan if safe
        q_hold = q_cur.copy()
        q_hold[0] = q_next[0]
        hold_clear = arm._floor_clearances(q_hold, g_lo, g_hi)
        if min(hold_clear.values()) >= cur_worst - 1e-4:
            for i, j in enumerate(ARM_JOINTS):
                safe[j] = arm._clamp(j, float(q_hold[i]))
            return safe, hold_clear
        for i, j in enumerate(ARM_JOINTS):
            safe[j] = float(q_cur[i])
        return safe, cur_clear

    # Preserve lateral shoulder_pan tracking at anchor if it stays clear
    q_pan_anchor = q_anchor.copy()
    q_pan_anchor[0] = q_next[0]
    pan_clear = arm._floor_clearances(q_pan_anchor, g_lo, g_hi)
    if min(pan_clear.values()) >= min_floor_clearance_m - 1e-5:
        q_anchor, anchor_clear = q_pan_anchor, pan_clear

    lo, hi = 0.0, 1.0
    best_q, best_clear = q_anchor, anchor_clear
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        q_mid = q_anchor + mid * (q_next - q_anchor)
        c_mid = arm._floor_clearances(q_mid, g_lo, g_hi)
        if min(c_mid.values()) >= min_floor_clearance_m - 1e-5:
            best_q, best_clear = q_mid, c_mid
            lo = mid
        else:
            hi = mid
    for i, j in enumerate(ARM_JOINTS):
        safe[j] = arm._clamp(j, float(best_q[i]))
    return safe, best_clear


def _build_initial_prompt(
    mode: str,
    front_640: np.ndarray,
    *,
    px: tuple[float, float] | None,
    task: str | None,
    height_cm: float | None,
) -> InitialPrompt:
    h0, w0 = front_640.shape[:2]
    sx = BRIDGE_IMG_W / float(w0)
    sy = BRIDGE_IMG_H / float(h0)
    if mode == "gemini":
        if not task:
            raise ValueError("--task is required when --mode gemini.")
        p640 = ground_with_gemini(front_640, task)
        box_s = (
            (p640.box_xyxy[0] * sx, p640.box_xyxy[1] * sy, p640.box_xyxy[2] * sx, p640.box_xyxy[3] * sy)
            if p640.box_xyxy is not None
            else None
        )
        return InitialPrompt(
            point_xy=(p640.point_xy[0] * sx, p640.point_xy[1] * sy),
            box_xyxy=box_s,
            height_m=p640.height_m,
            label=p640.label,
            source="gemini",
            latency_ms=p640.latency_ms,
        )
    if px is None:
        raise ValueError("--px U V (in 640x480 front image) is required when --mode point.")
    return InitialPrompt(
        point_xy=(float(px[0]) * sx, float(px[1]) * sy),
        height_m=(float(height_cm) / 100.0) if height_cm is not None else None,
        label="manual_point",
        source="manual_point",
    )


def _draw_audit_strip(
    front_320: np.ndarray,
    wrist_320: np.ndarray,
    front_mask: np.ndarray | None,
    wrist_mask: np.ndarray | None,
    bridge: CrossViewVisualPromptBridge,
    pose: dict[str, float],
    img_size: int,
    banner: str,
) -> np.ndarray:
    c1, c2, c3 = _compose_policy_cameras(front_320, wrist_320, front_mask, wrist_mask, img_size)
    b1 = cv2.cvtColor(c1, cv2.COLOR_RGB2BGR)
    b2 = cv2.cvtColor(c2, cv2.COLOR_RGB2BGR)
    b3 = cv2.cvtColor(c3, cv2.COLOR_RGB2BGR)
    if bridge.geom is not None and bridge.p_world is not None:
        proj = bridge.geom.project_world_to_wrist_px(bridge.p_world, pose, (BRIDGE_IMG_H, BRIDGE_IMG_W))
        if proj is not None:
            ux = int(round(proj[0] * img_size / BRIDGE_IMG_W))
            vy = int(round(proj[1] * img_size / BRIDGE_IMG_H))
            if 0 <= ux < img_size and 0 <= vy < img_size:
                cv2.drawMarker(b2, (ux, vy), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    strip = np.hstack([b1, b2, b3])
    bar = np.full((28, strip.shape[1], 3), 20, dtype=np.uint8)
    cv2.putText(bar, banner, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 255, 120), 1, cv2.LINE_AA)
    return np.vstack([bar, strip])


def _safe_move_to_home(arm: SO101Arm) -> None:
    """Safely retreat upward if starting near table, then move smoothly to trained ACT Home."""
    cur_p = arm._read_pose()
    q_c = np.array([cur_p[j] for j in ARM_JOINTS], dtype=float)
    if min(arm._floor_clearances(q_c, cur_p["gripper"], cur_p["gripper"]).values()) < 0.015:
        retreat = dict(cur_p)
        retreat["shoulder_lift"] = arm._clamp("shoulder_lift", cur_p["shoulder_lift"] - 22.0)
        wps = [
            {j: cur_p[j] + (k / 20.0) * (retreat[j] - cur_p[j]) for j in ALL_JOINTS}
            for k in range(1, 21)
        ]
        arm._send_path(wps, 0.04, recover_floor=True)
        time.sleep(0.15)
    print(f"Moving smoothly to ACT trained Home pose: {DEFAULT_HOME_DEG}", flush=True)
    arm._joint_move(dict(DEFAULT_HOME_DEG), settle=False)
    time.sleep(0.35)


def _safe_place_and_home(arm: SO101Arm) -> None:
    """Gently set a held object back down on the table, open jaws, lift clear, and return to Home."""
    cur = arm._read_pose()
    q_cur = np.array([cur[j] for j in ARM_JOINTS], dtype=float)
    tcp = arm.kin.tcp(q_cur)
    tz = arm.table_z(tcp[:2])
    if tcp[2] > tz + 0.028:
        # 2.2 cm leaves safe floor clearance for rotary moving-jaw arc when opening to 58%
        target_down = np.array([tcp[0], tcp[1], tz + 0.022], dtype=float)
        lims = [arm._limits[j] for j in ARM_JOINTS]
        q_down, err, _ = arm.kin.ik(target_down, q_cur, cur["wrist_roll"], lims, point_down=True)
        if err < 0.015:
            goal_down = {j: float(q_down[i]) for i, j in enumerate(ARM_JOINTS)}
            goal_down["gripper"] = float(cur["gripper"])
            arm._joint_move(goal_down, duration_s=1.1, settle=False)
            time.sleep(0.12)
    p_low = arm._read_pose()
    open_wps = [
        {**p_low, "gripper": p_low["gripper"] + (k / 15.0) * (58.0 - p_low["gripper"])}
        for k in range(1, 16)
    ]
    arm._send_path(open_wps, 0.035, recover_floor=True)
    time.sleep(0.15)
    p_open = arm._read_pose()
    retreat = dict(p_open)
    retreat["shoulder_lift"] = arm._clamp("shoulder_lift", p_open["shoulder_lift"] - 24.0)
    ret_wps = [
        {j: p_open[j] + (k / 20.0) * (retreat[j] - p_open[j]) for j in ALL_JOINTS}
        for k in range(1, 21)
    ]
    arm._send_path(ret_wps, 0.04, recover_floor=True)
    time.sleep(0.12)
    arm._joint_move(dict(DEFAULT_HOME_DEG), duration_s=1.3, settle=False)
    time.sleep(0.15)


def run_real_act(
    *,
    policy_path: Path,
    mode: str,
    px: tuple[float, float] | None,
    task: str | None,
    height_cm: float | None,
    bridge_url: str,
    port: str,
    robot_id: str,
    replan_steps: int,
    max_steps: int,
    speed_scale: float,
    max_step_deg: float,
    dry_run: bool,
    go_home_first: bool,
    save_video: Path | None,
    wrist_shift: tuple[float, float] = (0.0, 0.0),
    arm_p_coeff: int = 24,
    auto_release: bool = False,
) -> dict[str, Any]:
    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Complete `python calibrate.py --table` first.")

    policy, preprocessor, postprocessor = load_policy(
        str(policy_path), device="cpu", replan_steps=replan_steps
    )
    img_size = _infer_img_size(policy, fallback=224)
    bridge = CrossViewVisualPromptBridge(EdgeSAMSegmenter())

    if dry_run:
        # 100% read-only: NEVER enables torque, NEVER commands servos.
        diag = read_only_diagnose(port=port, robot_id=robot_id)
        pose = diag.get("pose_deg") or dict(DEFAULT_HOME_DEG)
        with DualCameraRig(bridge_url=bridge_url) as rig:
            front_640 = rig.read("front", max_age_s=1.0).image
            wrist_640 = rig.read("wrist", max_age_s=1.0).image
        calib_320 = _scale_table_calib(table)
        init_prompt = _build_initial_prompt(mode, front_640, px=px, task=task, height_cm=height_cm)
        front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
        wrist_320 = _align_wrist_320(
            cv2.resize(wrist_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA), wrist_shift
        )
        bridge.reset_episode(front_320, init_prompt, calib_320)
        mf, mw = bridge.update(front_320, wrist_320, pose, is_initial_step=True)
        c1, c2, c3 = _compose_policy_cameras(front_320, wrist_320, mf, mw, img_size)
        state_vec = np.array([float(pose[j]) for j in ALL_JOINTS], dtype=np.float32)
        raw_obs = {
            "observation.state": torch.from_numpy(state_vec),
            "observation.images.camera1": _to_chw_float(c1),
            "observation.images.camera2": _to_chw_float(c2),
            "observation.images.camera3": _to_chw_float(c3),
            "task": TASK_STR,
        }
        policy.reset()
        t_inf0 = time.perf_counter()
        with torch.inference_mode():
            act0 = postprocessor(policy.select_action(preprocessor(raw_obs)))
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
        arr0 = act0["action"].detach().cpu().numpy().reshape(-1) if isinstance(act0, dict) else act0.detach().cpu().numpy().reshape(-1)
        cmd0 = {j: round(float(arr0[i]), 2) for i, j in enumerate(ALL_JOINTS)}
        out_img = HERE / "frames" / "real_act_dryrun.jpg"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        pw_cm = np.round(bridge.p_world * 100.0, 1).tolist() if bridge.p_world is not None else None
        banner = f"DRY-RUN [{mode}] P_world={pw_cm}cm | ACT={inf_ms:.0f}ms | front_px={int((mf>127).sum())} wrist_px={int((mw>127).sum())}"
        vis = _draw_audit_strip(front_320, wrist_320, mf, mw, bridge, pose, img_size, banner)
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {
            "dry_run": True,
            "mode": mode,
            "pose_deg": pose,
            "p_world_cm": pw_cm,
            "front_mask_px": int((mf > 127).sum()),
            "wrist_mask_px": int((mw > 127).sum()),
            "first_pred_cmd": cmd0,
            "act_infer_ms": round(inf_ms, 1),
            "bridge_stats": bridge.stats(),
            "audit_image": str(out_img),
        }

    step_dt = 1.0 / max(2.0, POLICY_HZ * float(speed_scale))
    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(save_video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (img_size * 3, img_size + 28))

    sustained_held = 0
    lifted_ok = False
    floor_clamps = 0
    steps_run = 0
    t_start = time.perf_counter()
    try:
        with SO101Arm(
            port=port,
            robot_id=robot_id,
            disable_torque_on_disconnect=False,
            position_p_coefficient=arm_p_coeff,
        ) as arm, DualCameraRig(
            bridge_url=bridge_url
        ) as rig:
            _configure_act_gripper(arm)
            if go_home_first:
                _safe_move_to_home(arm)

            front_640 = rig.read("front", max_age_s=1.0).image
            shift_info = arm.refresh_camera_shift(front_640)
            print("Camera shift check:", shift_info, flush=True)
            table_live = dict(table)
            if arm._H_now is not None:
                table_live["H"] = arm._H_now
            calib_320 = _scale_table_calib(table_live)

            init_prompt = _build_initial_prompt(mode, front_640, px=px, task=task, height_cm=height_cm)
            front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
            bridge.reset_episode(front_320, init_prompt, calib_320)
            print(
                f"Target locked: P_world={np.round(bridge.p_world*100, 1).tolist()} cm "
                f"(src={init_prompt.source}, front_px={bridge.front_area_px})",
                flush=True,
            )

            policy.reset()
            last_mf = bridge.front_mask.astype(np.uint8) * 255 if bridge.front_mask is not None else None
            last_mw = None
            prev_cmd = arm._read_pose()

            for step in range(max_steps):
                t_step = time.perf_counter()
                pose = arm._read_pose()
                cached_act = _pop_cached_action(policy)

                if cached_act is None:
                    # Brief settle pause on replans so soft P=16 arm & wrist camera are blur-free
                    if step > 0:
                        time.sleep(0.18)
                        pose = arm._read_pose()
                    front_640 = rig.read("front", max_age_s=1.0).image
                    wrist_640 = rig.read("wrist", max_age_s=1.0).image
                    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
                    wrist_320 = _align_wrist_320(
                        cv2.resize(wrist_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA), wrist_shift
                    )
                    last_mf, last_mw = bridge.update(front_320, wrist_320, pose, is_initial_step=(step == 0))
                    c1, c2, c3 = _compose_policy_cameras(front_320, wrist_320, last_mf, last_mw, img_size)
                    state_vec = np.array([float(pose[j]) for j in ALL_JOINTS], dtype=np.float32)
                    raw_obs = {
                        "observation.state": torch.from_numpy(state_vec),
                        "observation.images.camera1": _to_chw_float(c1),
                        "observation.images.camera2": _to_chw_float(c2),
                        "observation.images.camera3": _to_chw_float(c3),
                        "task": TASK_STR,
                    }
                    with torch.inference_mode():
                        act_out = postprocessor(policy.select_action(preprocessor(raw_obs)))
                    tcp_r = arm.kin.tcp(np.array([pose[j] for j in ARM_JOINTS], dtype=float)) * 100.0
                    print(
                        f"  [replan step={step:3d}] tcp=({tcp_r[0]:.1f},{tcp_r[1]:.1f},{tcp_r[2]:.1f})cm "
                        f"g={pose['gripper']:.1f}% front_px={int((last_mf>127).sum())} "
                        f"wrist_px={int((last_mw>127).sum())} recal={bridge.wrist_recalibrated}",
                        flush=True,
                    )
                else:
                    with torch.inference_mode():
                        act_out = postprocessor(cached_act)

                arr = act_out["action"].detach().cpu().numpy().reshape(-1) if isinstance(act_out, dict) else act_out.detach().cpu().numpy().reshape(-1)
                raw_cmd = {j: float(arr[i]) for i, j in enumerate(ALL_JOINTS)}
                # Firm-pinch assist: once ACT commands closing onto an obstructed object, pull to 0%
                # so soft STS3215 proportional control maintains reliable normal force during lift.
                if raw_cmd["gripper"] < 14.0 and pose["gripper"] > raw_cmd["gripper"] + 4.5:
                    raw_cmd["gripper"] = 0.0
                safe_cmd, clearances = safe_filter_action(
                    arm, pose, raw_cmd, prev_cmd=prev_cmd, max_step_deg=max_step_deg
                )
                prev_cmd = dict(safe_cmd)
                if any(abs(safe_cmd[j] - raw_cmd[j]) > 0.5 for j in ARM_JOINTS) and min(clearances.values()) < 0.004:
                    floor_clamps += 1

                arm._send(safe_cmd)
                steps_run = step + 1

                # Real-robot lift & grasp classification check
                q_now = np.array([pose[j] for j in ARM_JOINTS], dtype=float)
                tcp = arm.kin.tcp(q_now)
                lift_cm = (float(tcp[2]) - arm.table_z(tcp[:2])) * 100.0
                g_info = arm.classify_grasp(pose["gripper"], arm._read_gripper_load(), goal_pct=safe_cmd["gripper"])
                if lift_cm >= 4.0 and g_info["held"] and step >= 60:
                    sustained_held += 1
                else:
                    sustained_held = 0

                if writer is not None and (cached_act is None or step % 2 == 0):
                    f_vis = cv2.resize(rig.read("front", max_age_s=1.0).image, (BRIDGE_IMG_W, BRIDGE_IMG_H))
                    w_vis = _align_wrist_320(
                        cv2.resize(rig.read("wrist", max_age_s=1.0).image, (BRIDGE_IMG_W, BRIDGE_IMG_H)), wrist_shift
                    )
                    banner = f"LIVE step={step:3d} tcp_z={lift_cm:.1f}cm held={g_info['held']} ({sustained_held}/6)"
                    writer.write(_draw_audit_strip(f_vis, w_vis, last_mf, last_mw, bridge, pose, img_size, banner))

                if sustained_held >= 6:
                    lifted_ok = True
                    print(f"Grasp verified HELD at step {steps_run} (tcp_z={lift_cm:.1f} cm, aperture={g_info['aperture_pct']}%).", flush=True)
                    break

                elapsed = time.perf_counter() - t_step
                if elapsed < step_dt:
                    time.sleep(step_dt - elapsed)

            if lifted_ok and auto_release:
                time.sleep(1.0)
                print("Auto-releasing gently back to table and returning to ACT Home...", flush=True)
                _safe_place_and_home(arm)
            elif not lifted_ok:
                # Relax empty-closed gripper slightly off 0% hard stop so servo stays cool
                relax = arm._read_pose()
                if relax["gripper"] < 8.0:
                    relax["gripper"] = 12.0
                    arm._send(relax)
    except KeyboardInterrupt:
        print("\nInterrupted by user — holding current pose safely with torque ON.", flush=True)
    finally:
        if writer is not None:
            writer.release()

    return {
        "dry_run": False,
        "mode": mode,
        "lifted_ok": lifted_ok,
        "steps_run": steps_run,
        "floor_clamps": floor_clamps,
        "wall_s": round(time.perf_counter() - t_start, 1),
        "bridge_stats": bridge.stats(),
    }


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Stage 4 Real SO-ARM101 Visual-Prompted ACT + EdgeSAM Runner")
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--mode", choices=["point", "gemini"], default="point")
    parser.add_argument("--px", nargs=2, type=float, metavar=("U", "V"), default=None, help="Target pixel on 640x480 front image (--mode point)")
    parser.add_argument("--task", type=str, default=None, help="Natural language instruction (--mode gemini)")
    parser.add_argument("--height-cm", type=float, default=None, help="Optional object height estimate in cm (--mode point)")
    parser.add_argument("--bridge", type=str, default=cfg.get("bridge_url", "http://127.0.0.1:8765"))
    parser.add_argument("--port", type=str, default=cfg.get("port", DEFAULT_PORT))
    parser.add_argument("--id", type=str, default=cfg.get("robot_id", DEFAULT_ROBOT_ID))
    parser.add_argument("--replan-steps", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--speed-scale", type=float, default=0.75, help="Execution speed fraction of 20 Hz (0.75 = verified 15 Hz; 0.5 = slow check)")
    parser.add_argument("--max-step-deg", type=float, default=4.5, help="Per-step arm joint velocity safety clamp (deg/step)")
    parser.add_argument("--dry-run", action="store_true", help="Zero-torque read-only visual mask + ACT prediction check")
    parser.add_argument("--no-home", action="store_true", help="Skip moving smoothly to trained DEFAULT_HOME_DEG first")
    parser.add_argument("--home", action="store_true", help="Move arm smoothly to trained ACT Home pose and exit")
    parser.add_argument("--release", action="store_true", help="Gently set down a held object, open jaws, and return to ACT Home")
    parser.add_argument("--save-video", type=Path, default=HERE / "frames" / "real_act_run.mp4")
    default_shift = cfg.get("wrist_align_shift_320", [0.0, 0.0])
    parser.add_argument(
        "--wrist-shift",
        nargs=2,
        type=float,
        metavar=("DX", "DY"),
        default=[float(default_shift[0]), float(default_shift[1])],
        help="Optical alignment shift (dx, dy) on 320x240 wrist view to match MuJoCo CAD camera",
    )
    parser.add_argument("--arm-p", type=int, default=24, help="STS3215 P_Coefficient for 5 arm joints (16=soft, 24=crisp)")
    parser.add_argument("--auto-release", action="store_true", help="Hold 1 s after verified lift, then gently set down and return Home")
    args = parser.parse_args()

    if args.home or args.release:
        with SO101Arm(
            port=args.port,
            robot_id=args.id,
            disable_torque_on_disconnect=False,
            position_p_coefficient=int(args.arm_p),
        ) as arm:
            if args.release:
                _safe_place_and_home(arm)
            else:
                _safe_move_to_home(arm)
            print("Pose:", {k: round(v, 1) for k, v in arm._read_pose().items()})
        return

    res = run_real_act(
        policy_path=args.policy,
        mode=args.mode,
        px=tuple(args.px) if args.px else None,
        task=args.task,
        height_cm=args.height_cm,
        bridge_url=args.bridge,
        port=args.port,
        robot_id=args.id,
        replan_steps=args.replan_steps,
        max_steps=args.max_steps,
        speed_scale=args.speed_scale,
        max_step_deg=args.max_step_deg,
        dry_run=args.dry_run,
        go_home_first=not args.no_home,
        save_video=None if args.dry_run else args.save_video,
        wrist_shift=(float(args.wrist_shift[0]), float(args.wrist_shift[1])),
        arm_p_coeff=int(args.arm_p),
        auto_release=bool(args.auto_release),
    )
    print(res)


if __name__ == "__main__":
    main()
