"""Stage 1 Quantitative 4A Autopsy Benchmark in MuJoCo.

Runs the UNMODIFIED `arm.SO101Arm` 4A grasping controller across 50 frozen randomized
tabletop scenes under 5 controlled ablation regimes (S0 Ideal -> S4 Full Real-World Cocktail)
to produce exact failure attribution before building Stage 2/3 closed-loop policies.

Usage (WSL2):
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python eval_4a_sim.py --episodes 50 --workers 6
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python eval_4a_sim.py --live-vlm 5
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from sim_env import (
    OBJECT_CATALOG,
    PerturbationConfig,
    SO101SimEnv,
    attach_real_4a_arm_to_sim,
)

HERE = Path(__file__).resolve().parent
OBJECT_NAMES = list(OBJECT_CATALOG.keys())


@dataclass
class SuiteSpec:
    code: str
    name: str
    perturbation: PerturbationConfig
    calib_xy_error_m: float = 0.0
    vlm_px_noise: float = 0.0
    vlm_height_err_cm: float = 0.0
    vlm_width_err_cm: float = 0.0
    vlm_angle_err_deg: float = 0.0


def build_suites() -> list[SuiteSpec]:
    return [
        SuiteSpec(
            code="S0_ideal",
            name="Oracle Ideal (0 perturbations)",
            perturbation=PerturbationConfig(),
        ),
        SuiteSpec(
            code="S1_vlm_parallax",
            name="+Monocular VLM Height/Pixel Noise",
            perturbation=PerturbationConfig(),
            vlm_px_noise=5.0,
            vlm_height_err_cm=1.2,
            vlm_width_err_cm=0.8,
            vlm_angle_err_deg=12.0,
        ),
        SuiteSpec(
            code="S2_calib_distort",
            name="+Lens Distortion & Desk Calib Drift",
            perturbation=PerturbationConfig(
                lens_k1=-0.26,
                joint_zero_offset_deg=2.0,
                camera_jitter=True,
                table_tilt_deg=1.5,
            ),
            calib_xy_error_m=0.014,
        ),
        SuiteSpec(
            code="S3_slip_soft",
            name="+Slippery Friction & Soft P=16 Servo",
            perturbation=PerturbationConfig(
                servo_kp_scale=0.20,
                gripper_max_torque=1.05,
                control_delay_steps=1,
                friction_scale=0.55,
            ),
        ),
        SuiteSpec(
            code="S4_full_real",
            name="Full Real-World Cocktail (S1+S2+S3)",
            perturbation=PerturbationConfig(
                lens_k1=-0.26,
                joint_zero_offset_deg=2.0,
                servo_kp_scale=0.20,
                gripper_max_torque=1.05,
                control_delay_steps=1,
                friction_scale=0.55,
                camera_jitter=True,
                table_tilt_deg=1.5,
            ),
            calib_xy_error_m=0.014,
            vlm_px_noise=5.0,
            vlm_height_err_cm=1.2,
            vlm_width_err_cm=0.8,
            vlm_angle_err_deg=12.0,
        ),
    ]


def _run_suite_chunk(args: tuple[SuiteSpec, list[int], int]) -> list[dict[str, Any]]:
    suite, ep_indices, base_seed = args
    rows: list[dict[str, Any]] = []
    with SO101SimEnv(perturbation=suite.perturbation, seed=base_seed) as env:
        for ep_idx in ep_indices:
            ep_seed = base_seed + ep_idx
            target = OBJECT_NAMES[ep_idx % len(OBJECT_NAMES)]
            obs_rng = np.random.default_rng(ep_seed + 99991)

            # 1. Spawn randomized episode scene (locks table tilt, camera jitter, joint zero bias & object poses)
            env.reset(seed=ep_seed, target_object=target)
            saved_qpos = env.data.qpos.copy()
            saved_qvel = env.data.qvel.copy()

            # 2. Calibrate on EMPTY tabletop (hide objects temporarily, mirroring real `calibrate.py --table`)
            import mujoco

            for name in OBJECT_NAMES:
                qa = env._obj_qpos[name]
                env.data.qpos[qa + 2] = -0.50
            mujoco.mj_forward(env.model, env.data)
            try:
                arm = attach_real_4a_arm_to_sim(
                    env,
                    calib_xy_error_m=suite.calib_xy_error_m,
                    calib_seed=ep_seed + 55555,
                )
            except Exception as exc:
                rows.append(
                    {
                        "ep": ep_idx,
                        "seed": ep_seed,
                        "target": target,
                        "success": False,
                        "category": "aruco_calib_failed",
                        "detail": str(exc),
                        "xy_err_mm": None,
                        "obj_shift_mm": 0.0,
                        "arm_held": False,
                    }
                )
                continue

            # 3. Restore exact settled object poses on the calibrated tabletop
            env.data.qpos[:] = saved_qpos
            env.data.qvel[:] = saved_qvel
            mujoco.mj_forward(env.model, env.data)

            pos0, R0 = env.get_object_pose(target)
            spec = OBJECT_CATALOG[target]

            # Project visible top-surface center (~75% height) onto front image (with barrel distortion if enabled)
            top_pt = pos0.copy()
            top_pt[2] = env.table_surface_z(pos0[:2]) + spec["height_m"] * 0.75
            u, v = env.project_world_to_distorted_front_px(top_pt)
            p_a = env.project_world_to_distorted_front_px(pos0 - 0.02 * R0[:, 1])
            p_b = env.project_world_to_distorted_front_px(pos0 + 0.02 * R0[:, 1])
            ang_img = float(np.degrees(np.arctan2(p_b[1] - p_a[1], p_b[0] - p_a[0])))

            # Inject monocular VLM estimation noise if enabled
            u_in = float(np.clip(u + obs_rng.normal(0.0, suite.vlm_px_noise), 5, env.width - 6))
            v_in = float(np.clip(v + obs_rng.normal(0.0, suite.vlm_px_noise), 5, env.height - 6))
            h_cm = max(0.4, spec["height_m"] * 100.0 + float(obs_rng.normal(0.0, suite.vlm_height_err_cm)))
            w_cm = max(1.2, spec["width_m"] * 100.0 + float(obs_rng.normal(0.0, suite.vlm_width_err_cm)))
            ang_in = ang_img + float(obs_rng.normal(0.0, suite.vlm_angle_err_deg))

            # Measure perceived XY error before moving
            parallax_h_m = max(0.0, h_cm * 0.75) / 100.0
            try:
                planned_xy = arm.pixel_to_xy(u_in, v_in, height_m=parallax_h_m)
                xy_err_mm = float(np.linalg.norm(planned_xy - pos0[:2]) * 1000.0)
            except Exception:
                xy_err_mm = None

            try:
                res = arm.pick_px(
                    u_in,
                    v_in,
                    angle_deg=ang_in,
                    object_height_cm=h_cm,
                    object_width_cm=w_cm,
                )
            except Exception as exc:
                pos1, _ = env.get_object_pose(target)
                shift_mm = float(np.linalg.norm(pos1[:2] - pos0[:2]) * 1000.0)
                msg = str(exc)
                if "floor guard" in msg or "clearance" in msg:
                    cat = "abort_floor_guard"
                elif "unreachable" in msg:
                    cat = "abort_ik_unreachable"
                elif "did not settle" in msg or "did not reach" in msg or "pre-open" in msg:
                    cat = "abort_servo_tracking"
                else:
                    cat = "abort_other"
                rows.append(
                    {
                        "ep": ep_idx,
                        "seed": ep_seed,
                        "target": target,
                        "success": False,
                        "category": cat,
                        "detail": msg[:120],
                        "xy_err_mm": round(xy_err_mm, 1) if xy_err_mm is not None else None,
                        "obj_shift_mm": round(shift_mm, 1),
                        "arm_held": False,
                    }
                )
                continue

            gt = env.check_grasp_success(target)
            pos1, _ = env.get_object_pose(target)
            shift_mm = float(np.linalg.norm(pos1[:2] - pos0[:2]) * 1000.0)
            arm_held = bool(res.get("held", False))
            reason = str(res.get("grasp_reason", ""))

            if gt["success"]:
                cat = "success"
            elif arm_held and not gt["success"]:
                cat = "false_positive_held"
            elif reason == "dropped_on_lift":
                cat = "dropped_on_lift"
            elif shift_mm >= 12.0:
                cat = "knocked_or_pushed_away"
            elif res.get("contact_detected"):
                cat = "slipped_or_popped_on_close"
            else:
                cat = "missed_xy_closed_on_air"

            rows.append(
                {
                    "ep": ep_idx,
                    "seed": ep_seed,
                    "target": target,
                    "success": bool(gt["success"]),
                    "category": cat,
                    "detail": reason,
                    "xy_err_mm": round(xy_err_mm, 1) if xy_err_mm is not None else None,
                    "obj_shift_mm": round(shift_mm, 1),
                    "lift_cm": gt["lift_cm"],
                    "arm_held": arm_held,
                }
            )
    return rows


def run_suite(suite: SuiteSpec, episodes: int, base_seed: int, workers: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    if workers <= 1:
        rows = _run_suite_chunk((suite, list(range(episodes)), base_seed))
    else:
        chunks = [list(range(w, episodes, workers)) for w in range(workers)]
        chunks = [c for c in chunks if c]
        with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
            parts = list(pool.map(_run_suite_chunk, [(suite, c, base_seed) for c in chunks]))
        rows = sorted([r for part in parts for r in part], key=lambda r: r["ep"])
    dt = time.perf_counter() - t0

    n_ok = sum(1 for r in rows if r["success"])
    cats = Counter(r["category"] for r in rows)
    xy_errs = [r["xy_err_mm"] for r in rows if r["xy_err_mm"] is not None]
    per_obj: dict[str, dict[str, Any]] = {}
    by_obj: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_obj[r["target"]].append(r)
    for name in OBJECT_NAMES:
        sub = by_obj.get(name, [])
        if sub:
            ok = sum(1 for r in sub if r["success"])
            per_obj[name] = {"ok": ok, "total": len(sub), "rate_pct": round(100.0 * ok / len(sub), 1)}

    return {
        "code": suite.code,
        "name": suite.name,
        "episodes": episodes,
        "success": n_ok,
        "success_rate_pct": round(100.0 * n_ok / max(1, episodes), 1),
        "mean_xy_err_mm": round(float(np.mean(xy_errs)), 1) if xy_errs else None,
        "p90_xy_err_mm": round(float(np.percentile(xy_errs, 90)), 1) if xy_errs else None,
        "categories": dict(cats),
        "per_object": per_obj,
        "wall_s": round(dt, 1),
        "rows": rows,
    }


def run_live_vlm_spotcheck(n_scenes: int, base_seed: int) -> dict[str, Any]:
    """Measure REAL Gemini Robotics-ER 2 monocular pixel/height/width estimation errors on sim scenes."""
    from agent import create_client, ground_scene

    client = create_client()
    records = []
    with SO101SimEnv(perturbation=PerturbationConfig(lens_k1=-0.20), seed=base_seed) as env:
        for i in range(n_scenes):
            target = OBJECT_NAMES[i % len(OBJECT_NAMES)]
            spec = OBJECT_CATALOG[target]
            env.reset(seed=base_seed + 500 + i, target_object=target)
            front = env.render_camera("front")
            pos, _ = env.get_object_pose(target)
            top_pt = pos.copy()
            top_pt[2] = env.table_surface_z(pos[:2]) + spec["height_m"] * 0.75
            gt_u, gt_v = env.project_world_to_distorted_front_px(top_pt)

            instr = f"Pick up the {spec['en']} ({spec['zh']})."
            res = ground_scene(front, instr, client=client)
            pick_t = next((t for t in res.targets if t.role == "pick"), res.targets[0] if res.targets else None)
            if pick_t is None:
                records.append({"target": target, "found": False, "latency_ms": round(res.latency_ms, 0)})
                continue
            pu, pv = pick_t.point_px(env.width, env.height)
            px_err = float(np.hypot(pu - gt_u, pv - gt_v))
            h_err = (float(pick_t.height_cm) - spec["height_m"] * 100.0) if pick_t.height_cm is not None else None
            w_err = (float(pick_t.width_cm) - spec["width_m"] * 100.0) if pick_t.width_cm is not None else None
            records.append(
                {
                    "target": target,
                    "found": True,
                    "px_err": round(px_err, 1),
                    "gt_h_cm": round(spec["height_m"] * 100.0, 2),
                    "pred_h_cm": pick_t.height_cm,
                    "h_err_cm": round(h_err, 2) if h_err is not None else None,
                    "gt_w_cm": round(spec["width_m"] * 100.0, 2),
                    "pred_w_cm": pick_t.width_cm,
                    "w_err_cm": round(w_err, 2) if w_err is not None else None,
                    "latency_ms": round(res.latency_ms, 0),
                }
            )
    return {"n_scenes": n_scenes, "records": records}


def render_contact_sheet(out_path: Path) -> None:
    """Save a 2x2 visual overview: clean front, barrel-distorted front, wrist hover, GT target mask."""
    with SO101SimEnv(perturbation=PerturbationConfig(lens_k1=0.0), seed=42) as env:
        env.reset(
            seed=42,
            target_object="earbuds_case",
            active_objects=["earbuds_case", "red_cube", "blue_cylinder", "orange_capsule"],
        )
        front_clean = env.render_camera("front")
        mask = env.render_target_mask("front", "earbuds_case")
        mask_vis = front_clean.copy()
        green = np.zeros_like(mask_vis)
        green[:, :, 1] = 255
        m = mask > 0
        mask_vis[m] = cv2.addWeighted(mask_vis[m], 0.5, green[m], 0.5, 0)

        # Hover directly over earbuds_case to inspect close-up wrist view
        arm = attach_real_4a_arm_to_sim(env)
        pos, _ = env.get_object_pose("earbuds_case")
        u, v = env.project_world_to_front_px(pos + np.array([0, 0, 0.015]))
        try:
            arm.hover_px(u, v, object_height_cm=2.3, object_width_cm=4.4)
        except Exception:
            pass
        wrist_hover = env.render_camera("wrist")
        w_mask = env.render_target_mask("wrist", "earbuds_case")
        wm = w_mask > 0
        wrist_hover[wm] = cv2.addWeighted(wrist_hover[wm], 0.65, green[wm], 0.35, 0)

    with SO101SimEnv(perturbation=PerturbationConfig(lens_k1=-0.26, visual_dr=True), seed=42) as env_d:
        env_d.reset(
            seed=42,
            target_object="earbuds_case",
            active_objects=["earbuds_case", "red_cube", "blue_cylinder", "orange_capsule"],
        )
        front_dist = env_d.render_camera("front")

    def _tag(im: np.ndarray, title: str) -> np.ndarray:
        out = cv2.resize(im, (480, 360))
        cv2.rectangle(out, (0, 0), (480, 28), (20, 20, 20), -1)
        cv2.putText(out, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        return out

    grid = np.vstack(
        [
            np.hstack([_tag(front_clean, "1. Clean Front (49.6cm, 39deg)"), _tag(front_dist, "2. Perturbed Front (k1=-0.26 + DR)")]),
            np.hstack([_tag(mask_vis, "3. Zero-Cost GT Target Mask (Front)"), _tag(wrist_hover, "4. Wrist Hover + GT Target Mask")]),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 92])


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 MuJoCo 4A Autopsy Benchmark")
    parser.add_argument("--episodes", type=int, default=50, help="Episodes per ablation suite")
    parser.add_argument("--seed", type=int, default=1000, help="Frozen base seed")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes")
    parser.add_argument("--live-vlm", type=int, default=0, help="Optional real Gemini API spot-check scenes")
    parser.add_argument("--sheet", action="store_true", help="Also render 2x2 diagnostic contact sheet")
    args = parser.parse_args()

    suites = build_suites()
    results = []
    print(f"Running Stage 1 4A Autopsy: {len(suites)} suites x {args.episodes} frozen episodes (workers={args.workers})\n")
    for s in suites:
        res = run_suite(s, args.episodes, args.seed, args.workers)
        results.append(res)
        print(
            f"[{res['code']:16s}] {res['success']:2d}/{res['episodes']} ({res['success_rate_pct']:5.1f}%) | "
            f"XY err mean={res['mean_xy_err_mm']}mm p90={res['p90_xy_err_mm']}mm | {res['wall_s']}s",
            flush=True,
        )
        print("   breakdown:", res["categories"], flush=True)
        obj_str = "  ".join(f"{k}:{v['ok']}/{v['total']}" for k, v in res["per_object"].items())
        print("   per-obj  :", obj_str, flush=True)

    payload: dict[str, Any] = {"episodes": args.episodes, "base_seed": args.seed, "suites": results}
    log_dir = HERE / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_json = log_dir / "stage1_4a_autopsy.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full autopsy JSON -> {out_json}", flush=True)

    if args.sheet:
        sheet_path = HERE / "frames" / "stage1_sim_scenes.jpg"
        render_contact_sheet(sheet_path)
        print(f"Saved 2x2 contact sheet -> {sheet_path}", flush=True)

    if args.live_vlm > 0:
        print(f"\nRunning real Gemini Robotics-ER 2 spot-check on {args.live_vlm} sim scenes...", flush=True)
        vlm_res = run_live_vlm_spotcheck(args.live_vlm, args.seed)
        payload["live_vlm_spotcheck"] = vlm_res
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        for r in vlm_res["records"]:
            print("  VLM:", r, flush=True)


if __name__ == "__main__":
    main()
