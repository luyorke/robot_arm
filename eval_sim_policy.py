"""Stage 3 Closed-Loop Visual-Prompted Policy Evaluator in MuJoCo (100-Episode Frozen Suite).

Supports any LeRobot 0.7 visuomotor policy (ACT, SmolVLA, etc.) on the EXACT Stage-1 S4
Real-World Cocktail perturbations (80 seen-object + 20 completely unseen zero-shot object
episodes, seeds 2000..2099) with receding-horizon closed-loop visual replanning.

Skips redundant camera/mask rendering on non-replan queued steps (outside recorded video
episodes), giving ~10x faster evaluation with bit-for-bit identical trajectories.

Usage (Colab GPU or local WSL2 CPU):
    MUJOCO_GL=egl python eval_sim_policy.py \
      --policy outputs/act_so101_vprompt_v3/checkpoints/last/pretrained_model \
      --episodes 100 --replan-steps 8 --save-video frames/act_eval_demo.mp4
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import time
from typing import Any

import cv2
import mujoco
import numpy as np
import torch

from sim_env import (
    ALL_JOINTS,
    ALL_OBJECTS_CATALOG,
    DEFAULT_HOME_DEG,
    OBJECT_CATALOG,
    UNSEEN_OBJECT_CATALOG,
    PerturbationConfig,
    SO101SimEnv,
    apply_visual_prompt,
    make_wrist_zoom,
)

HERE = Path(__file__).resolve().parent
SEEN_OBJECTS = list(OBJECT_CATALOG.keys())
UNSEEN_OBJECTS = list(UNSEEN_OBJECT_CATALOG.keys())


def build_s4_perturbation(*, clean: bool = False) -> PerturbationConfig:
    if clean:
        return PerturbationConfig()
    return PerturbationConfig(
        lens_k1=-0.26,
        joint_zero_offset_deg=2.0,
        servo_kp_scale=0.20,
        gripper_max_torque=1.05,
        control_delay_steps=1,
        friction_scale=0.55,
        camera_jitter=True,
        table_tilt_deg=1.5,
        visual_dr=False,
        show_aruco_mat=True,
    )


def _to_chw_float(rgb_hwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb_hwc)).permute(2, 0, 1).to(torch.float32) / 255.0


def _infer_policy_type(policy_path: str) -> str:
    cfg_file = Path(policy_path) / "config.json"
    if cfg_file.exists():
        data = json.loads(cfg_file.read_text(encoding="utf-8"))
        if "type" in data:
            return str(data["type"])
    from lerobot.configs.policies import PreTrainedConfig

    return str(PreTrainedConfig.from_pretrained(policy_path).type)


def _infer_img_size(policy: Any, fallback: int = 224) -> int:
    cfg = getattr(policy, "config", None)
    img_feats = getattr(cfg, "image_features", None) or {}
    for feat in img_feats.values():
        shape = getattr(feat, "shape", None)
        if shape and len(shape) == 3:
            # LeRobot visual features are (C, H, W)
            return int(shape[1])
    return int(fallback)


def load_policy(
    policy_path: str,
    *,
    device: str,
    replan_steps: int,
    temporal_ensemble_coeff: float | None = None,
):
    """Load any LeRobot 0.7 checkpoint (ACT, SmolVLA, etc.) with matching pre/post processors."""
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    policy_type = _infer_policy_type(policy_path)
    policy_cls = get_policy_class(policy_type)
    cfg_cls = policy_cls.config_class
    config = cfg_cls.from_pretrained(policy_path)
    config.device = device

    if policy_type == "smolvla" and device == "cpu":
        # Complete checkpoints include the VLM: avoid downloading its weights again.
        config.load_vlm_weights = False

    if policy_type == "act":
        if temporal_ensemble_coeff is not None:
            config.temporal_ensemble_coeff = float(temporal_ensemble_coeff)
            config.n_action_steps = 1
        else:
            config.temporal_ensemble_coeff = None
            config.n_action_steps = min(int(replan_steps), int(config.chunk_size))
    else:
        config.n_action_steps = int(replan_steps)

    policy = policy_cls.from_pretrained(policy_path, config=config, strict=True)
    policy.to(device)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        pretrained_path=policy_path,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    return policy, preprocessor, postprocessor


def _pop_cached_action(policy: Any) -> torch.Tensor | None:
    """Return next queued action without re-rendering when policy has buffered open-loop steps."""
    cfg = getattr(policy, "config", None)
    if getattr(cfg, "temporal_ensemble_coeff", None) is not None:
        return None
    # ACTPolicy stores buffered chunk steps in `_action_queue`
    q_act = getattr(policy, "_action_queue", None)
    if q_act is not None and len(q_act) > 0:
        return q_act.popleft()
    # SmolVLAPolicy (n_obs_steps == 1) stores buffered steps in `_queues["action"]`
    if getattr(cfg, "n_obs_steps", 1) == 1:
        qs = getattr(policy, "_queues", None)
        if isinstance(qs, dict) and "action" in qs and len(qs["action"]) > 0:
            return qs["action"].popleft()
    return None


def _diagnostic_state(env: SO101SimEnv, target: str) -> dict[str, Any]:
    pos, rotation = env.get_object_pose(target)
    contacts = []
    for i in range(env.data.ncon):
        contact = env.data.contact[i]
        if contact.geom1 not in env._obj_geom_ids[target] and contact.geom2 not in env._obj_geom_ids[target]:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(env.model, env.data, i, force)
        contacts.append(
            {
                "geoms": [env.model.geom(int(g)).name for g in (contact.geom1, contact.geom2)],
                "geom_ids": [int(contact.geom1), int(contact.geom2)],
                "bodies": [
                    env.model.body(int(env.model.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)
                ],
                "position_m": contact.pos.tolist(),
                "contact_frame_force_torque": force.tolist(),
            }
        )
    return {
        "perceived_joint": env.get_perceived_joint_deg(),
        "true_joint": env.get_true_joint_deg(),
        "applied_ctrl_rad": env.data.ctrl.tolist(),
        "fixed_jaw_tip_xyz_m": env.get_true_tcp_xyz().tolist(),
        "object_xyz_m": pos.tolist(),
        "object_rotation": rotation.tolist(),
        "target_contacts": contacts,
    }


def _compose_policy_cameras(
    front_bgr: np.ndarray,
    wrist_bgr: np.ndarray,
    front_mask: np.ndarray | None,
    wrist_mask: np.ndarray | None,
    img_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    front_p = apply_visual_prompt(front_bgr, front_mask, augment=False)
    wrist_p = apply_visual_prompt(wrist_bgr, wrist_mask, augment=False)
    wrist_z = make_wrist_zoom(wrist_p, out_size=img_size)

    cam1_rgb = cv2.cvtColor(cv2.resize(front_p, (img_size, img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    cam2_rgb = cv2.cvtColor(cv2.resize(wrist_p, (img_size, img_size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    cam3_rgb = cv2.cvtColor(wrist_z, cv2.COLOR_BGR2RGB)
    return cam1_rgb, cam2_rgb, cam3_rgb


def _render_policy_cameras(env: SO101SimEnv, target: str, img_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    front_bgr = env.render_camera("front")
    wrist_bgr = env.render_camera("wrist")
    front_mask = env.render_target_mask("front", target)
    wrist_mask = env.render_target_mask("wrist", target)
    return _compose_policy_cameras(front_bgr, wrist_bgr, front_mask, wrist_mask, img_size)


def _apply_real_rig_visual_twin(env: SO101SimEnv) -> None:
    """Apply real-rig appearance (white PLA arm, light wood desk, z=0.43m front cam, no ArUco mat)."""
    from sim_env import MAT_CENTER_XY, _lookat_xyaxes, _xyaxes_to_quat

    wood_rgb = np.array([0.82, 0.74, 0.62], dtype=float)
    env.model.geom_rgba[env._table_geom_id, :3] = wood_rgb
    env.model.mat_rgba[env._table_mat_id, :3] = wood_rgb
    white_arm = np.array([0.90, 0.90, 0.89], dtype=float)
    for mid in env._arm_pla_mat_ids:
        env.model.mat_rgba[mid, :3] = white_arm
    env.model.geom_pos[env._mat_geom_id, 2] = -0.05
    env.model.geom_rgba[env._mat_geom_id, 3] = 0.0
    pos = np.array([0.529, -0.244, 0.429], dtype=float) + env.rng.uniform(-0.015, 0.015, size=3)
    tgt = np.array([MAT_CENTER_XY[0] - 0.02, MAT_CENTER_XY[1], 0.005], dtype=float) + env.rng.uniform(-0.02, 0.02, size=3)
    env.model.cam_pos[env._front_cam_id] = pos
    env.model.cam_quat[env._front_cam_id] = _xyaxes_to_quat(_lookat_xyaxes(pos, tgt))
    mujoco.mj_forward(env.model, env.data)


def run_eval(
    *,
    policy_path: str,
    episodes: int,
    unseen_episodes: int,
    base_seed: int,
    max_steps: int,
    replan_steps: int,
    device: str,
    clean: bool,
    img_size: int | None,
    save_video: Path | None,
    video_episodes: int,
    temporal_ensemble_coeff: float | None = None,
    episode_indices: list[int] | None = None,
    inference_seed: int | None = None,
    trace_path: Path | None = None,
    mask_source: str = "gt",
    system2_mode: str = "noisy_point",
    point_jitter_px: float = 4.0,
    calib_xy_error_mm: float = 0.0,
    real_rig_twin: bool = False,
) -> dict[str, Any]:
    selected = list(range(episodes)) if episode_indices is None else episode_indices
    if not selected or len(set(selected)) != len(selected) or any(i < 0 or i >= episodes for i in selected):
        raise ValueError("Episode indices must be unique, nonempty and within the original suite")
    if mask_source not in ("gt", "edgesam"):
        raise ValueError(f"Unsupported mask_source: {mask_source!r} (expected 'gt' or 'edgesam')")
    if system2_mode not in ("noisy_point", "gemini"):
        raise ValueError(f"Unsupported system2_mode: {system2_mode!r} (expected 'noisy_point' or 'gemini')")
    if trace_path is not None:
        trace_path.parent.mkdir(parents=True, exist_ok=True)

    policy, preprocessor, postprocessor = load_policy(
        policy_path,
        device=device,
        replan_steps=replan_steps,
        temporal_ensemble_coeff=temporal_ensemble_coeff,
    )
    resolved_img_size = int(img_size) if img_size is not None else _infer_img_size(policy, fallback=224)
    policy_cfg = getattr(policy, "config", None)
    policy_type = str(getattr(policy_cfg, "type", "unknown"))
    chunk_size = getattr(policy_cfg, "chunk_size", None)
    eff_replan_steps = 1 if temporal_ensemble_coeff is not None else int(getattr(policy_cfg, "n_action_steps", replan_steps))
    pert = build_s4_perturbation(clean=clean)

    bridge = None
    gemini_client = None
    if mask_source == "edgesam":
        from visual_prompt_bridge import (
            CrossViewVisualPromptBridge,
            EdgeSAMSegmenter,
            InitialPrompt,
            build_sim_empty_table_calibration,
            ground_with_gemini,
        )

        bridge = CrossViewVisualPromptBridge(EdgeSAMSegmenter())
        if system2_mode == "gemini":
            from agent import create_client

            gemini_client = create_client()

    writer = None
    if save_video is not None:
        save_video.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_video), fourcc, 20.0, (resolved_img_size * 3, resolved_img_size + 28))

    seen_n = max(0, episodes - unseen_episodes)
    rows: list[dict[str, Any]] = []
    replan_count = 0
    replan_infer_s = 0.0
    system2_latencies_ms: list[float] = []
    t0 = time.perf_counter()

    with SO101SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=base_seed) as env, (
        trace_path.open("w", encoding="utf-8") if trace_path else nullcontext()
    ) as trace:
        if trace:
            trace.write(
                json.dumps(
                    {
                        "type": "metadata",
                        "policy_path": policy_path,
                        "policy_type": policy_type,
                        "device": device,
                        "torch_version": torch.__version__,
                        "img_size": resolved_img_size,
                        "chunk_size": chunk_size,
                        "replan_steps": eff_replan_steps,
                        "temporal_ensemble_coeff": temporal_ensemble_coeff,
                        "selected_episodes": selected,
                        "suite_episodes": episodes,
                        "base_seed": base_seed,
                        "inference_seed_base": inference_seed,
                        "joint_units": "arm degrees; gripper percent",
                        "regime": ("RealRigTwin_" if real_rig_twin else "") + ("S0_clean" if clean else "S4_full_real"),
                        "mask_source": "edgesam_crossview" if mask_source == "edgesam" else "simulator_ground_truth",
                        "system2_mode": system2_mode if mask_source == "edgesam" else None,
                    }
                )
                + "\n"
            )
        for ep_idx in selected:
            ep_seed = base_seed + ep_idx
            is_unseen = ep_idx >= seen_n
            if is_unseen:
                target = UNSEEN_OBJECTS[(ep_idx - seen_n) % len(UNSEEN_OBJECTS)]
                # Spawn unseen target + 1-2 seen distractors
                rng = np.random.default_rng(ep_seed)
                distractors = list(rng.choice(SEEN_OBJECTS, size=int(rng.integers(1, 3)), replace=False))
                active = [target] + distractors
            else:
                target = SEEN_OBJECTS[ep_idx % len(SEEN_OBJECTS)]
                active = None
            task_str = "Pick up the highlighted object."

            env.reset(seed=ep_seed, target_object=target, active_objects=active, home_deg=DEFAULT_HOME_DEG)
            if real_rig_twin:
                _apply_real_rig_visual_twin(env)
            policy.reset()

            last_front_mask = None
            last_wrist_mask = None
            ep_s2_meta: dict[str, Any] | None = None
            if bridge is not None:
                calib = build_sim_empty_table_calibration(
                    env,
                    xy_error_m=float(calib_xy_error_mm) / 1000.0,
                    seed=ep_seed + 5000,
                )
                front0_bgr = env.render_camera("front")
                if system2_mode == "gemini":
                    nl_inst = f"Pick up the {ALL_OBJECTS_CATALOG[target]['en']}."
                    init_prompt = ground_with_gemini(front0_bgr, nl_inst, client=gemini_client)
                    system2_latencies_ms.append(float(init_prompt.latency_ms))
                    ep_s2_meta = {
                        "instruction": nl_inst,
                        "label": init_prompt.label,
                        "point_xy": [round(float(v), 1) for v in init_prompt.point_xy],
                        "box_xyxy": [round(float(v), 1) for v in init_prompt.box_xyxy] if init_prompt.box_xyxy else None,
                        "height_m": init_prompt.height_m,
                        "latency_ms": round(float(init_prompt.latency_ms), 1),
                    }
                else:
                    # Simulate System-2 returning ONE noisy 2D click on frame 0 (0 GT masks anywhere)
                    gt0 = env.render_target_mask("front", target) > 127
                    ys0, xs0 = np.where(gt0)
                    rng_pt = np.random.default_rng(ep_seed + 9999)
                    jpx = float(point_jitter_px)
                    cx0 = float(np.clip(xs0.mean() + rng_pt.uniform(-jpx, jpx), 2.0, env.width - 3.0))
                    cy0 = float(np.clip(ys0.mean() + rng_pt.uniform(-jpx, jpx), 2.0, env.height - 3.0))
                    init_prompt = InitialPrompt(point_xy=(cx0, cy0), source=f"noisy_point_{jpx:.1f}px")
                last_front_mask = bridge.reset_episode(front0_bgr, init_prompt, calib)

            episode_inference_seed = None if inference_seed is None else inference_seed + ep_idx
            if episode_inference_seed is not None:
                torch.manual_seed(episode_inference_seed)
            if trace:
                trace.write(
                    json.dumps(
                        {
                            "type": "episode",
                            "ep": ep_idx,
                            "seed": ep_seed,
                            "target": target,
                            "inference_seed": episode_inference_seed,
                        }
                    )
                    + "\n"
                )

            sustained_ok = 0
            success = False
            max_lift_cm = 0.0
            final_step = max_steps
            record_this = writer is not None and (ep_idx < video_episodes or (is_unseen and ep_idx < seen_n + 2))

            for step in range(max_steps):
                before = _diagnostic_state(env, target) if trace else None
                cached_act = _pop_cached_action(policy)

                if cached_act is not None:
                    cam1_rgb = cam2_rgb = cam3_rgb = None
                    if record_this:
                        if bridge is not None:
                            cam1_rgb, cam2_rgb, cam3_rgb = _compose_policy_cameras(
                                env.render_camera("front"),
                                env.render_camera("wrist"),
                                last_front_mask,
                                last_wrist_mask,
                                resolved_img_size,
                            )
                        else:
                            cam1_rgb, cam2_rgb, cam3_rgb = _render_policy_cameras(env, target, resolved_img_size)
                    inference_started = time.perf_counter()
                    with torch.inference_mode():
                        act_out = postprocessor(cached_act)
                    inference_s = time.perf_counter() - inference_started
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
                        cam1_rgb, cam2_rgb, cam3_rgb = _compose_policy_cameras(
                            front_bgr, wrist_bgr, last_front_mask, last_wrist_mask, resolved_img_size
                        )
                    else:
                        cam1_rgb, cam2_rgb, cam3_rgb = _render_policy_cameras(env, target, resolved_img_size)
                    state_vec = np.array([state_dict[j] for j in ALL_JOINTS], dtype=np.float32)
                    raw_obs = {
                        "observation.state": torch.from_numpy(state_vec),
                        "observation.images.camera1": _to_chw_float(cam1_rgb),
                        "observation.images.camera2": _to_chw_float(cam2_rgb),
                        "observation.images.camera3": _to_chw_float(cam3_rgb),
                        "task": task_str,
                    }
                    inference_started = time.perf_counter()
                    with torch.inference_mode():
                        batch = preprocessor(raw_obs)
                        act_t = policy.select_action(batch)
                        act_out = postprocessor(act_t)
                    inference_s = time.perf_counter() - inference_started
                    replan_count += 1
                    replan_infer_s += inference_s

                if isinstance(act_out, dict):
                    act_arr = act_out["action"].detach().cpu().numpy().reshape(-1)
                else:
                    act_arr = act_out.detach().cpu().numpy().reshape(-1)

                cmd = {j: float(act_arr[i]) for i, j in enumerate(ALL_JOINTS)}
                env.step_joints(cmd, steps=1)

                gt = env.check_grasp_success(target, min_lift_m=0.040)
                max_lift_cm = max(max_lift_cm, float(gt["lift_cm"]))
                if gt["success"]:
                    sustained_ok += 1
                else:
                    sustained_ok = 0

                if trace:
                    trace.write(
                        json.dumps(
                            {
                                "type": "step",
                                "ep": ep_idx,
                                "step": step + 1,
                                "chunk_offset": step % max(1, eff_replan_steps),
                                "replanned": cached_act is None,
                                "before": before,
                                "command": cmd,
                                "after": _diagnostic_state(env, target),
                                "grasp": gt,
                                "sustained_ok": sustained_ok,
                                "inference_s": inference_s,
                            }
                        )
                        + "\n"
                    )
                    trace.flush()
                    if (step + 1) % max(1, eff_replan_steps) == 0:
                        print(
                            f"  ep={ep_idx} step={step+1} lift={gt['lift_cm']:.2f}cm "
                            f"contacts={gt['jaw_contacts']} hold={sustained_ok}",
                            flush=True,
                        )

                if record_this and writer is not None and cam1_rgb is not None:
                    strip = np.hstack(
                        [
                            cv2.cvtColor(cam1_rgb, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(cam2_rgb, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(cam3_rgb, cv2.COLOR_RGB2BGR),
                        ]
                    )
                    bar = np.full((28, strip.shape[1], 3), 20, dtype=np.uint8)
                    tag = "UNSEEN" if is_unseen else "SEEN"
                    st = "HELD" if sustained_ok >= 6 else f"lift={gt['lift_cm']:.1f}cm"
                    cv2.putText(
                        bar,
                        f"Ep {ep_idx+1}/{episodes} [{tag}: {target}] step={step:3d} {st} | {policy_type}",
                        (8, 19),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (120, 255, 120) if sustained_ok >= 6 else (235, 235, 235),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.write(np.vstack([bar, strip]))

                if sustained_ok >= 6:
                    success = True
                    final_step = step + 1
                    break

            row_rec: dict[str, Any] = {
                "ep": ep_idx,
                "seed": ep_seed,
                "target": target,
                "unseen": is_unseen,
                "task": task_str,
                "success": success,
                "success_within_160": success and final_step <= 160,
                "steps": final_step,
                "max_lift_cm": round(max_lift_cm, 2),
            }
            if ep_s2_meta is not None:
                row_rec["system2"] = ep_s2_meta
            rows.append(row_rec)
            if episode_indices is not None or (ep_idx + 1) % 10 == 0 or (ep_idx + 1) == episodes:
                ok_so_far = sum(1 for r in rows if r["success"])
                print(
                    f"  [ep={ep_idx:3d}; {len(rows)}/{len(selected)} evaluated] "
                    f"overall={ok_so_far}/{len(rows)} ({100.0*ok_so_far/len(rows):5.1f}%) "
                    f"| last={target}({'OK' if success else 'FAIL'}, lift={max_lift_cm:.1f}cm, steps={final_step}) "
                    f"| {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if writer is not None:
        writer.release()

    seen_rows = [r for r in rows if not r["unseen"]]
    unseen_rows = [r for r in rows if r["unseen"]]
    per_obj: dict[str, dict[str, Any]] = {}
    by_obj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_obj[r["target"]].append(r)
    for name, sub in by_obj.items():
        ok = sum(1 for r in sub if r["success"])
        per_obj[name] = {"ok": ok, "total": len(sub), "rate_pct": round(100.0 * ok / len(sub), 1)}

    total_ok = sum(1 for r in rows if r["success"])
    evaluated_count = len(rows)
    seen_ok = sum(1 for r in seen_rows if r["success"])
    unseen_ok = sum(1 for r in unseen_rows if r["success"])
    return {
        "policy_path": policy_path,
        "policy_type": policy_type,
        "img_size": resolved_img_size,
        "chunk_size": chunk_size,
        "regime": ("RealRigTwin_" if real_rig_twin else "") + ("S0_clean" if clean else "S4_full_real"),
        "replan_steps": eff_replan_steps,
        "temporal_ensemble_coeff": temporal_ensemble_coeff,
        "protocol": "v3_visual_prompt_frozen_100",
        "base_seed": base_seed,
        "max_steps": max_steps,
        "min_lift_m": 0.040,
        "sustained_steps": 6,
        "mask_source": "edgesam_crossview" if mask_source == "edgesam" else "simulator_ground_truth",
        "system2_mode": system2_mode if mask_source == "edgesam" else None,
        "point_jitter_px": float(point_jitter_px) if (mask_source == "edgesam" and system2_mode == "noisy_point") else None,
        "calib_xy_error_mm": float(calib_xy_error_mm) if mask_source == "edgesam" else None,
        "bridge_stats": bridge.stats() if bridge is not None else None,
        "system2_mean_ms": round(float(np.mean(system2_latencies_ms)), 1) if system2_latencies_ms else None,
        "suite_episodes": episodes,
        "episode_indices": selected,
        "inference_seed_base": inference_seed,
        "device": device,
        "evaluation_scope": "diagnostic_subset" if episode_indices is not None else "full_suite",
        "replan_calls": replan_count,
        "mean_replan_ms": round(1000.0 * replan_infer_s / max(1, replan_count), 2),
        "within_160_steps": {
            "overall_success": sum(r["success_within_160"] for r in rows),
            "overall_rate_pct": round(100.0 * sum(r["success_within_160"] for r in rows) / evaluated_count, 1),
            "seen_success": sum(r["success_within_160"] for r in seen_rows),
            "unseen_success": sum(r["success_within_160"] for r in unseen_rows),
        }
        if max_steps >= 160
        else None,
        "episodes": evaluated_count,
        "overall_success": total_ok,
        "overall_rate_pct": round(100.0 * total_ok / evaluated_count, 1),
        "seen_success": seen_ok,
        "seen_total": len(seen_rows),
        "seen_rate_pct": round(100.0 * seen_ok / max(1, len(seen_rows)), 1) if seen_rows else None,
        "unseen_success": unseen_ok,
        "unseen_total": len(unseen_rows),
        "unseen_rate_pct": round(100.0 * unseen_ok / max(1, len(unseen_rows)), 1) if unseen_rows else None,
        "per_object": per_obj,
        "wall_s": round(time.perf_counter() - t0, 1),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 Visual-Prompted Policy Frozen MuJoCo Evaluator")
    parser.add_argument("--policy", type=str, required=True, help="Path or HF repo to LeRobot pretrained_model dir")
    parser.add_argument("--episodes", type=int, default=100, help="Total frozen test episodes (default 100)")
    parser.add_argument("--unseen", type=int, default=20, help="How many episodes use held-out unseen objects")
    parser.add_argument("--seed", type=int, default=2000, help="Frozen Stage-3 base seed")
    parser.add_argument("--max-steps", type=int, default=200, help="Max 20 Hz steps per episode (10.0s)")
    parser.add_argument("--replan-steps", type=int, default=32, help="Action chunk steps before visual replan (32 = 1.6s full phase)")
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=None,
        help="Optional ACT temporal ensembling decay coeff (e.g. 0.01); implies 20 Hz inference every step",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clean", action="store_true", help="Evaluate on clean S0 instead of cruel S4")
    parser.add_argument("--mask-source", choices=["gt", "edgesam"], default="gt", help="Target mask source: 'gt' (Stage 3a) or 'edgesam' (Stage 3b zero-GT cross-view)")
    parser.add_argument("--system2", choices=["noisy_point", "gemini"], default="noisy_point", help="System-2 initial front grounding mode when --mask-source=edgesam")
    parser.add_argument("--point-jitter-px", type=float, default=4.0, help="Uniform +/-px jitter on initial frame-0 click when --system2=noisy_point")
    parser.add_argument("--calib-xy-error-mm", type=float, default=0.0, help="Optional empty-table calibration XY error (mm) for sim-to-real stress testing")
    parser.add_argument("--real-rig-twin", action="store_true", help="Apply real-rig appearance (white PLA arm, wood desk, z=0.43m front cam, no mat)")
    parser.add_argument("--img-size", type=int, default=None, help="Override image size (auto-inferred from policy if omitted)")
    parser.add_argument("--save-video", type=str, default=None, help="Optional MP4 path to record sample rollouts")
    parser.add_argument("--video-episodes", type=int, default=6)
    parser.add_argument("--episode-indices", type=int, nargs="+", help="Zero-based indices within the original suite")
    parser.add_argument("--inference-seed", type=int, help="Torch seed base; each episode uses base + original index")
    parser.add_argument("--trace-jsonl", type=Path, help="Optional per-step diagnostic trace")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    res = run_eval(
        policy_path=args.policy,
        episodes=args.episodes,
        unseen_episodes=min(args.unseen, args.episodes),
        base_seed=args.seed,
        max_steps=args.max_steps,
        replan_steps=args.replan_steps,
        device=args.device,
        clean=args.clean,
        img_size=args.img_size,
        save_video=Path(args.save_video) if args.save_video else None,
        video_episodes=args.video_episodes,
        temporal_ensemble_coeff=args.temporal_ensemble_coeff,
        episode_indices=args.episode_indices,
        inference_seed=args.inference_seed,
        trace_path=args.trace_jsonl,
        mask_source=args.mask_source,
        system2_mode=args.system2,
        point_jitter_px=args.point_jitter_px,
        calib_xy_error_mm=args.calib_xy_error_mm,
        real_rig_twin=args.real_rig_twin,
    )
    out_path = Path(
        args.out_json
        or (
            "logs/stage3_policy_diagnostic.json"
            if args.episode_indices is not None
            else f"logs/stage3_{res['policy_type']}_eval_v3.json"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== Stage 3 {res['policy_type'].upper()} Result ({res['regime']}, replan={res['replan_steps']}, "
        f"mean_replan={res['mean_replan_ms']}ms, wall={res['wall_s']}s) ===\n"
        f"  Overall: {res['overall_success']}/{res['episodes']} ({res['overall_rate_pct']}%)\n"
        f"  Seen   : {res['seen_success']}/{res['seen_total']} ({res['seen_rate_pct']}%)\n"
        f"  Unseen : {res['unseen_success']}/{res['unseen_total']} ({res['unseen_rate_pct']}%)\n"
        f"  Per-obj: {res['per_object']}\n"
        f"  Saved  -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
