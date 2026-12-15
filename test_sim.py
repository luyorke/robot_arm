"""Regression & invariant checks for v3 Visual-Prompted ACT sim, expert, and fast evaluator (WSL2)."""

from collections import deque
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import collect_sim_data as collect
import eval_sim_policy as evaluate
from sim_env import OBJECT_CATALOG, PerturbationConfig, SO101SimEnv, make_wrist_zoom


class SimEnvTests(unittest.TestCase):
    def test_frozen_s4_eval_restores_clean_colors_after_visual_dr(self):
        with SO101SimEnv(perturbation=PerturbationConfig(visual_dr=True, camera_jitter=True), width=160, height=120) as env:
            env.reset(seed=999, target_object="earbuds_case")
            # Switch to frozen S4 (visual_dr=False) and ensure baseline arm/object colors & poses are clean
            env.cfg = evaluate.build_s4_perturbation(clean=False)
            env.reset(seed=2000, target_object="earbuds_case")
            pos_a, rot_a = env.get_object_pose("earbuds_case")
            arm_rgba_a = env.model.mat_rgba[env._arm_pla_mat_ids].copy()
            obj_rgba_a = env.model.geom_rgba[env._obj_geom_ids["earbuds_case"]].copy()

        with SO101SimEnv(perturbation=evaluate.build_s4_perturbation(clean=False), width=160, height=120) as clean_env:
            clean_env.reset(seed=2000, target_object="earbuds_case")
            pos_b, rot_b = clean_env.get_object_pose("earbuds_case")
            arm_rgba_b = clean_env.model.mat_rgba[clean_env._arm_pla_mat_ids].copy()
            obj_rgba_b = clean_env.model.geom_rgba[clean_env._obj_geom_ids["earbuds_case"]].copy()

        np.testing.assert_allclose(pos_a, pos_b, atol=1e-9)
        np.testing.assert_allclose(rot_a, rot_b, atol=1e-9)
        np.testing.assert_allclose(arm_rgba_a, arm_rgba_b, atol=1e-9)
        np.testing.assert_allclose(obj_rgba_a, obj_rgba_b, atol=1e-9)

    def test_wrist_zoom_covers_hover_target_without_right_edge_clip(self):
        with SO101SimEnv(perturbation=PerturbationConfig(), width=320, height=240, control_hz=20) as env:
            env.reset(seed=5001, target_object="green_block")
            pos0, R0 = env.get_object_pose("green_block")
            pre = float(env.kin.pre_grasp_open_pct(OBJECT_CATALOG["green_block"]["width_m"], margin_m=0.036, span_deg=110.0))
            gh = float(env.kin.min_arc_safe_grasp_z(pre, span_deg=110.0))
            q0 = np.array([env.get_true_joint_deg()[j] for j in evaluate.ALL_JOINTS[:5]])
            sol = collect._best_roll_and_hover_ik(env, pos0[:2], R0, gh, pre, q0)
            self.assertIsNotNone(sol)
            _, qh, _ = sol
            cmd = {j: float(qh[i]) for i, j in enumerate(evaluate.ALL_JOINTS[:5])}
            cmd["gripper"] = pre
            env.step_joints(cmd, steps=18)
            full_mask = env.render_target_mask("wrist", "green_block")
            zoom_mask = make_wrist_zoom(full_mask, out_size=224)
            self.assertGreater(int((full_mask > 0).sum()), 300)
            # Object pixels should not be clipped off the left/right edges of zoom crop at hover
            self.assertEqual(int((zoom_mask[:, 0] > 0).sum()), 0)
            self.assertEqual(int((zoom_mask[:, -1] > 0).sum()), 0)


class ExpertTests(unittest.TestCase):
    def test_long_object_uses_same_directed_branch_for_half_turn_equivalents(self):
        with SO101SimEnv() as env:
            pre = env.kin.pre_grasp_open_pct(0.044, margin_m=0.036, span_deg=110)
            height = env.kin.min_arc_safe_grasp_z(pre, span_deg=110)
            solutions = []
            for yaw in (89.9, 90.0, 90.1, 269.9, 270.0, 270.1):
                angle = np.radians(yaw)
                rotation = np.array(
                    [
                        [np.cos(angle), -np.sin(angle), 0],
                        [np.sin(angle), np.cos(angle), 0],
                        [0, 0, 1],
                    ]
                )
                sol = collect._best_roll_and_hover_ik(
                    env,
                    np.array([0.24, 0]),
                    rotation,
                    height,
                    pre,
                    np.array([0.0, -65.0, 58.0, 48.0, 0.0]),
                )
                self.assertIsNotNone(sol)
                direction = -1 if yaw in (90.1, 270.1) else 1
                self.assertGreater(direction * env.kin.jaw_axis_xy(sol[1])[1], 0)
                self.assertLessEqual(abs(sol[0]), 90)
                solutions.append(sol[0])
            self.assertEqual(solutions[:3], solutions[3:])

    def test_hover_first_keeps_phase1_roll_neutral_and_aligns_in_phase2(self):
        with SO101SimEnv(width=160, height=120, control_hz=20) as env:
            found = None
            for s in range(41000, 41030):
                res = collect.run_privileged_expert_episode(
                    env, seed=s, target="green_block", render=False, inject_recovery_prob=0.0
                )
                if res["success"] and abs(res["roll_deg"]) >= 55.0:
                    found = res
                    break
            self.assertIsNotNone(found, "Expected a green_block seed requiring >=55 deg wrist roll")
            assert found is not None
            rolls = [float(fr["action"][4]) for fr in found["frames"]]
            # During first 22 steps (Phase 0 + Phase 1), wrist_roll stays near initial roll (<18 deg change)
            self.assertLess(abs(rolls[20] - rolls[0]), 18.0)
            # By step 60 (after Phase 2), wrist_roll has rotated by >=45 deg to align with the block
            self.assertGreater(abs(rolls[60] - rolls[0]), 45.0)

    def test_expert_rejects_a_break_in_final_hold(self):
        with SO101SimEnv() as env:
            args = dict(seed=10002, target="blue_cylinder", render=False, inject_recovery_prob=0)
            baseline = collect.run_privileged_expert_episode(env, **args)
            self.assertTrue(baseline["success"])
            step_count = 0
            real_step = env.step_joints
            real_check = env.check_grasp_success

            def step(*a, **kw):
                nonlocal step_count
                step_count += 1
                return real_step(*a, **kw)

            def check(*a, **kw):
                result = real_check(*a, **kw)
                if step_count == baseline["n_frames"] - 7:
                    result["success"] = False
                return result

            with patch.object(env, "step_joints", step), patch.object(env, "check_grasp_success", check):
                result = collect.run_privileged_expert_episode(env, **args)
        self.assertFalse(result["success"], "A final-frame success must not hide a broken hold")
        self.assertEqual(result["frames"], [])

    def test_cylinder_ignores_unobservable_yaw(self):
        with SO101SimEnv() as env:
            result = collect.run_privileged_expert_episode(
                env, seed=10002, target="blue_cylinder", render=False, inject_recovery_prob=0
            )
            roll_offset = env._joint_offset_deg["wrist_roll"]
        self.assertTrue(result["success"], result["reason"])
        self.assertLess(abs(float(result["frames"][-1]["action"][4]) - roll_offset), 1.0)
        self.assertEqual(result["task"], "Pick up the highlighted object.")


class EvalTests(unittest.TestCase):
    def test_selected_episodes_preserve_scene_identity_and_trace_does_not_change_actions(self):
        commands = []

        class Policy:
            def reset(self):
                pass

            def select_action(self, obs):
                action = obs["observation.state"] + torch.rand(6) * 0.1
                commands.append(action.tolist())
                return action

        args = dict(
            policy_path="unused",
            episodes=100,
            unseen_episodes=20,
            base_seed=2000,
            max_steps=2,
            replan_steps=8,
            device="cpu",
            clean=False,
            img_size=32,
            save_video=None,
            video_episodes=0,
            episode_indices=[3, 4, 80],
            inference_seed=123,
        )
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            evaluate, "load_policy", return_value=(Policy(), lambda x: x, lambda x: x)
        ):
            trace = Path(tmp) / "trace.jsonl"
            plain = evaluate.run_eval(**args)
            plain_commands = commands.copy()
            commands.clear()
            recorded = evaluate.run_eval(**args, trace_path=trace)
            events = [json.loads(line) for line in trace.read_text().splitlines()]
        self.assertEqual(plain["rows"], recorded["rows"])
        self.assertEqual(plain_commands, commands)
        self.assertEqual(recorded["episodes"], 3)
        self.assertEqual(
            [(r["ep"], r["seed"], r["target"], r["unseen"]) for r in recorded["rows"]],
            [(3, 2003, "yellow_eraser", False), (4, 2004, "green_block", False), (80, 2080, "purple_block", True)],
        )
        steps = [e for e in events if e["type"] == "step"]
        self.assertEqual(len(steps), 6)
        self.assertEqual([e["inference_seed"] for e in events if e["type"] == "episode"], [126, 127, 203])
        for a, b in zip(steps[::2], steps[1::2]):
            self.assertEqual(a["after"]["perceived_joint"], b["before"]["perceived_joint"])
            self.assertEqual(a["after"]["object_xyz_m"], b["before"]["object_xyz_m"])
            self.assertEqual(a["step"], 1)
            self.assertEqual(b["step"], 2)
            self.assertEqual(set(a["command"]), set(evaluate.ALL_JOINTS))
            self.assertIn("jaw_contacts", a["grasp"])

    def test_fast_queue_skip_matches_full_render_and_avoids_redundant_renders(self):
        class QueuedPolicy:
            def __init__(self, n_action_steps: int = 5):
                self.config = type("Cfg", (), {"type": "act", "chunk_size": 10, "n_action_steps": n_action_steps, "temporal_ensemble_coeff": None})()
                self._action_queue: deque[torch.Tensor] = deque()

            def reset(self):
                self._action_queue.clear()

            def select_action(self, obs):
                if len(self._action_queue) == 0:
                    base = obs["observation.state"].clone()
                    for k in range(self.config.n_action_steps):
                        self._action_queue.append(base + 0.25 * (k + 1))
                return self._action_queue.popleft()

        render_calls = 0
        orig_render = evaluate._render_policy_cameras

        def counting_render(env, target, img_size):
            nonlocal render_calls
            render_calls += 1
            return orig_render(env, target, img_size)

        with patch.object(
            evaluate, "load_policy", return_value=(QueuedPolicy(5), lambda x: x, lambda x: x)
        ), patch.object(evaluate, "_render_policy_cameras", side_effect=counting_render):
            res_fast = evaluate.run_eval(
                policy_path="unused",
                episodes=10,
                unseen_episodes=2,
                base_seed=2000,
                max_steps=12,
                replan_steps=5,
                device="cpu",
                clean=False,
                img_size=32,
                save_video=None,
                video_episodes=0,
                episode_indices=[0],
            )
        # 12 steps with replan=5 => only steps 0, 5, 10 render (3 renders instead of 12!)
        self.assertEqual(render_calls, 3)
        self.assertEqual(res_fast["replan_calls"], 3)

        # Force full rendering (disable queue pop) and confirm identical rollout
        with patch.object(
            evaluate, "load_policy", return_value=(QueuedPolicy(5), lambda x: x, lambda x: x)
        ), patch.object(evaluate, "_pop_cached_action", return_value=None):
            res_full = evaluate.run_eval(
                policy_path="unused",
                episodes=10,
                unseen_episodes=2,
                base_seed=2000,
                max_steps=12,
                replan_steps=5,
                device="cpu",
                clean=False,
                img_size=32,
                save_video=None,
                video_episodes=0,
                episode_indices=[0],
            )
        self.assertEqual(res_fast["rows"], res_full["rows"])

    def test_timeout_extension_keeps_original_budget_score(self):
        class Env:
            def __init__(self, **kwargs):
                self.ep = -1

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def reset(self, **kwargs):
                self.ep += 1
                self.step = 0

            def render_camera(self, *args):
                return np.zeros((32, 32, 3), dtype=np.uint8)

            def render_target_mask(self, *args):
                return np.zeros((32, 32), dtype=np.uint8)

            def get_perceived_joint_deg(self):
                return dict.fromkeys(evaluate.ALL_JOINTS, 0.0)

            def step_joints(self, *args, **kwargs):
                self.step += 1

            def check_grasp_success(self, *args, **kwargs):
                ok = self.step >= 155 + self.ep if self.ep < 2 else self.step % 2 == 0
                return {"success": ok, "lift_cm": 5.0 if ok else 0.0}

        class Policy:
            def reset(self):
                pass

            def select_action(self, batch):
                return torch.zeros(6)

        prompts = []

        def preprocess(obs):
            prompts.append(obs["task"])
            return obs

        with patch.object(evaluate, "SO101SimEnv", Env), patch.object(
            evaluate, "load_policy", return_value=(Policy(), preprocess, lambda x: x)
        ):
            result = evaluate.run_eval(
                policy_path="unused",
                episodes=3,
                unseen_episodes=1,
                base_seed=2000,
                max_steps=200,
                replan_steps=8,
                device="cpu",
                clean=False,
                img_size=32,
                save_video=None,
                video_episodes=0,
            )
        self.assertEqual(set(prompts), {"Pick up the highlighted object."})
        self.assertEqual(result["overall_success"], 2)
        self.assertEqual(result["within_160_steps"]["overall_success"], 1)
        self.assertEqual([r["steps"] for r in result["rows"]], [160, 161, 200])
        self.assertEqual([r["seed"] for r in result["rows"]], [2000, 2001, 2002])
        self.assertEqual([r["target"] for r in result["rows"]], ["earbuds_case", "red_cube", "purple_block"])

    def test_act_checkpoint_save_load_and_eval_roundtrip(self):
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        cfg = ACTConfig(
            chunk_size=16,
            n_action_steps=4,
            vision_backbone="resnet18",
            pretrained_backbone_weights=None,
            dim_model=64,
            n_heads=4,
            dim_feedforward=128,
            n_encoder_layers=1,
            n_decoder_layers=1,
            n_vae_encoder_layers=1,
            device="cpu",
            input_features={
                "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(6,)),
                "observation.images.camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
                "observation.images.camera2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
                "observation.images.camera3": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            },
            output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
        )
        policy = ACTPolicy(cfg)
        stats = {
            "observation.state": {"mean": torch.zeros(6), "std": torch.ones(6)},
            "action": {"mean": torch.zeros(6), "std": torch.ones(6)},
            "observation.images.camera1": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
            "observation.images.camera2": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
            "observation.images.camera3": {"mean": torch.zeros(3, 1, 1), "std": torch.ones(3, 1, 1)},
        }
        pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "pretrained_model"
            policy.save_pretrained(ckpt)
            pre.save_pretrained(ckpt)
            post.save_pretrained(ckpt)
            res = evaluate.run_eval(
                policy_path=str(ckpt),
                episodes=10,
                unseen_episodes=2,
                base_seed=2000,
                max_steps=9,
                replan_steps=4,
                device="cpu",
                clean=False,
                img_size=None,  # verify auto-inference from ACT config -> 224
                save_video=None,
                video_episodes=0,
                episode_indices=[0],
            )
        self.assertEqual(res["policy_type"], "act")
        self.assertEqual(res["img_size"], 224)
        self.assertEqual(res["replan_calls"], 3)  # steps 0, 4, 8
        self.assertEqual(res["episodes"], 1)


class NotebookTests(unittest.TestCase):
    def test_v3_notebook_launches_act_and_isolates_from_old_checkpoints(self):
        nb_path = Path(__file__).with_name("train_colab.ipynb")
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in nb["cells"] if "resume_cfg = None" in "".join(c["source"]))
        if "--policy.type=act" not in source:
            self.skipTest("train_colab.ipynb not yet updated to v3 ACT")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            v3_output = root / "drive/outputs/act_so101_vprompt_v3"
            v3_output.mkdir(parents=True)
            local_v3 = root / "local_v3"
            local_v3.mkdir(parents=True)  # pre-existing dir must be removed before fresh lerobot-train!
            source = source.replace("/content/outputs/act_so101_vprompt_v3_logs", str(root / "local_v3_logs"))
            source = source.replace("/content/outputs/act_so101_vprompt_v3", str(local_v3))
            scope = dict(
                os=os,
                DRIVE_OUT=v3_output,
                RESUME_FROM_DRIVE=True,
                BATCH_SIZE=32,
                LR=5e-5,
                LR_BACKBONE=2e-5,
                STEPS=50000,
                SAVE_FREQ=10000,
                CHUNK_SIZE=32,
                REPLAN_STEPS=8,
            )
            exists_at_launch = []

            def fake_popen(*args, **kwargs):
                exists_at_launch.append(local_v3.exists())
                proc = unittest.mock.MagicMock()
                proc.stdout = ["step:200 loss:1.23 l1_loss:0.12 kld_loss:0.11\n"]
                proc.wait.return_value = 0
                return proc

            with patch("subprocess.Popen", side_effect=fake_popen) as launch:
                exec(compile(source, "train_colab.ipynb:training", "exec"), scope)
            self.assertEqual(exists_at_launch, [False], "output_dir must not exist when resume is False")
            self.assertTrue((v3_output / "train.log").exists())
            self.assertTrue((v3_output / "loss_history.jsonl").exists())
            command = launch.call_args.args[0]
            self.assertIn("--policy.type=act", command)
            self.assertIn("--policy.chunk_size=32", command)
            self.assertIn("--dataset.repo_id=local/so101_vprompt_act_v3", command)
            self.assertNotIn("--resume=true", command)


class CrossViewBridgeTests(unittest.TestCase):
    def test_wrist_cam_fk_transform_matches_mjcf_submillimeter(self):
        from visual_prompt_bridge import CrossViewGeometry, build_sim_empty_table_calibration

        with SO101SimEnv(perturbation=PerturbationConfig(), width=320, height=240, control_hz=20, seed=0) as env:
            calib = build_sim_empty_table_calibration(env)
            geom = CrossViewGeometry(calib, kin=env.kin)
            for test_q in ([20, -40, 50, 70, 45], [-35, -10, 20, 80, -75]):
                cmd = {j: float(test_q[i]) for i, j in enumerate(evaluate.ALL_JOINTS[:5])}
                cmd["gripper"] = 45.0
                env.step_joints(cmd, steps=20)
                T_pred = geom.wrist_cam_pose(env.get_true_joint_deg())
                p_true = env.data.cam_xpos[env._wrist_cam_id]
                R_true = env.data.cam_xmat[env._wrist_cam_id].reshape(3, 3)
                self.assertLess(float(np.linalg.norm(T_pred[:3, 3] - p_true)) * 1000.0, 0.05)
                self.assertLess(float(np.max(np.abs(T_pred[:3, :3] - R_true))), 1e-4)

    def test_crossview_3d_lift_and_backproject_roundtrip_without_mat(self):
        from visual_prompt_bridge import CrossViewGeometry, build_sim_empty_table_calibration

        pert = PerturbationConfig(show_aruco_mat=False)
        with SO101SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=10) as env:
            env.reset(seed=10, target_object="red_cube")
            calib = build_sim_empty_table_calibration(env)
            # Mat remains hidden after calibration
            self.assertEqual(float(env.model.geom_rgba[env._mat_geom_id, 3]), 0.0)
            geom = CrossViewGeometry(calib, kin=env.kin)
            p_true, _ = env.get_object_pose("red_cube")
            u, v = env.project_world_to_front_px(p_true)
            p_lifted = geom.lift_front_px_to_world(u, v, (240, 320), z_above_table_m=0.015)
            self.assertLess(float(np.linalg.norm(p_lifted[:2] - p_true[:2])) * 1000.0, 3.0)
            # Project into wrist & back-project onto same z plane
            q_deg = env.get_true_joint_deg()
            proj = geom.project_world_to_wrist_px(p_lifted, q_deg, (240, 320))
            self.assertIsNotNone(proj)
            assert proj is not None
            p_back = geom.backproject_wrist_px_to_plane(proj[0], proj[1], q_deg, (240, 320), z_plane_m=float(p_lifted[2]))
            self.assertIsNotNone(p_back)
            assert p_back is not None
            self.assertLess(float(np.linalg.norm(p_back - p_lifted)) * 1000.0, 0.1)

    def test_shading_invariant_signature_accepts_dark_side_and_rejects_distractor(self):
        from visual_prompt_bridge import compute_compatibility_map, extract_target_signature

        img = np.full((80, 80, 3), 240, dtype=np.uint8)  # white mat background
        img[10:30, 10:30] = (35, 40, 220)   # bright red top face (BGR)
        img[30:50, 10:30] = (18, 22, 115)   # dark shaded red side face (BGR)
        img[10:30, 50:70] = (220, 95, 30)   # blue distractor (BGR)
        mask_top = np.zeros((80, 80), dtype=bool)
        mask_top[10:30, 10:30] = True

        sig = extract_target_signature(img, mask_top)
        self.assertTrue(sig.is_chromatic)
        compat, _ = compute_compatibility_map(img, sig)
        self.assertGreater(float(compat[15:25, 15:25].mean()), 0.85)  # bright top
        self.assertGreater(float(compat[35:45, 15:25].mean()), 0.70)  # shaded side
        self.assertLess(float(compat[15:25, 55:65].mean()), 0.10)     # blue distractor
        self.assertLess(float(compat[60:75, 60:75].mean()), 0.10)     # white mat

    def test_edgesam_gemini_eval_never_calls_render_target_mask(self):
        import visual_prompt_bridge as vpb

        class FakeSegmenter:
            def __init__(self):
                self.encode_calls = 0
                self.decode_calls = 0

            def encode(self, bgr):
                self.encode_calls += 1
                h, w = bgr.shape[:2]
                return np.zeros((1, 1), dtype=np.float32), (h, w, h, w, 1.0)

            def decode(self, emb, meta, pts, lbls):
                self.decode_calls += 1
                h, w = meta[0], meta[1]
                m = np.zeros((h, w), dtype=bool)
                px, py = int(np.clip(pts[-1][0], 6, w - 7)), int(np.clip(pts[-1][1], 6, h - 7))
                m[py - 5 : py + 6, px - 5 : px + 6] = True
                return [(0.95, m)]

        class DummyPolicy:
            def __init__(self):
                self.config = type("Cfg", (), {"type": "act", "chunk_size": 4, "n_action_steps": 4, "temporal_ensemble_coeff": None})()
                self._action_queue = deque()

            def reset(self):
                self._action_queue.clear()

            def select_action(self, obs):
                if not self._action_queue:
                    base = obs["observation.state"].clone()
                    for _ in range(4):
                        self._action_queue.append(base.clone())
                return self._action_queue.popleft()

        with patch.object(vpb, "EdgeSAMSegmenter", FakeSegmenter), patch.object(
            vpb, "ground_with_gemini", return_value=vpb.InitialPrompt(point_xy=(160.0, 120.0), source="gemini")
        ), patch("agent.create_client", return_value=object()), patch.object(
            evaluate, "load_policy", return_value=(DummyPolicy(), lambda x: x, lambda x: x)
        ), patch.object(
            SO101SimEnv, "render_target_mask", side_effect=AssertionError("GT mask must never be called!")
        ):
            res = evaluate.run_eval(
                policy_path="unused",
                episodes=10,
                unseen_episodes=2,
                base_seed=2000,
                max_steps=9,
                replan_steps=4,
                device="cpu",
                clean=False,
                img_size=32,
                save_video=None,
                video_episodes=0,
                episode_indices=[0],
                mask_source="edgesam",
                system2_mode="gemini",
            )
        self.assertEqual(res["mask_source"], "edgesam_crossview")
        self.assertEqual(res["system2_mode"], "gemini")
        self.assertEqual(res["bridge_stats"]["bridge_replan_calls"], 3)
        self.assertGreaterEqual(res["bridge_stats"]["front_cache_hits"], 1)

    def test_real_act_calib_scaling_and_safety_floor_guard(self):
        import run_real_act as rra
        from arm import SO101Arm
        from sim_env import DEFAULT_HOME_DEG

        # 1) Scaling 640x480 table calibration to 320x240 must preserve exact XY mapping
        H640 = np.array([[0.0005, 0.0, 0.10], [0.0, -0.0005, 0.15], [0.0, 0.0, 1.0]])
        tbl = {
            "H": H640.tolist(),
            "image_size": [640, 480],
            "table_z": 0.0,
            "plane_abc": [0.0, 0.0, 0.0],
            "aruco_all_corners_px": {"0": [[200.0, 100.0], [240.0, 100.0], [240.0, 140.0], [200.0, 140.0]]},
        }
        tbl320 = rra._scale_table_calib(tbl, 320, 240)
        p640 = H640 @ np.array([320.0, 240.0, 1.0])
        p320 = np.asarray(tbl320["H"]) @ np.array([160.0, 120.0, 1.0])
        np.testing.assert_allclose(p640[:2] / p640[2], p320[:2] / p320[2], atol=1e-9)

        # 2) safe_filter_action clamps velocity slew and blocks commands that breach tabletop floor
        arm = SO101Arm.__new__(SO101Arm)
        arm.kin = SO101SimEnv(perturbation=PerturbationConfig(), width=160, height=120).kin
        arm.cfg = {"gripper_span_deg": 115.0}
        arm._robot = None
        arm._limits = {
            "shoulder_pan": (-100.0, 100.0),
            "shoulder_lift": (-95.0, 95.0),
            "elbow_flex": (-90.0, 90.0),
            "wrist_flex": (-90.0, 90.0),
            "wrist_roll": (-95.0, 95.0),
            "gripper": (0.0, 100.0),
        }
        arm._table = {"plane_abc": [0.0, 0.0, 0.0], "table_z": 0.0}
        cur = dict(DEFAULT_HOME_DEG)
        big_jump = {j: cur[j] + 40.0 for j in evaluate.ALL_JOINTS}
        safe, _ = rra.safe_filter_action(arm, cur, big_jump, max_step_deg=4.0, max_grip_step_pct=10.0)
        for j in evaluate.ALL_JOINTS[:5]:
            self.assertLessEqual(abs(safe[j] - cur[j]), 4.0 + 1e-6)
        self.assertLessEqual(abs(safe["gripper"] - cur["gripper"]), 10.0 + 1e-6)

        # prev_cmd slew avoids gravity-lag starvation while capping max lead from cur_pose
        lag_prev = {**cur, "elbow_flex": cur["elbow_flex"] - 10.0}
        target_elb = {**cur, "elbow_flex": cur["elbow_flex"] - 30.0}
        safe2, _ = rra.safe_filter_action(
            arm, cur, target_elb, prev_cmd=lag_prev, max_step_deg=4.0, max_lead_deg=20.0
        )
        self.assertAlmostEqual(safe2["elbow_flex"], lag_prev["elbow_flex"] - 4.0, places=4)

        # Force high table_z way above TCP -> floor guard must refuse dangerous collision
        arm._table = {"plane_abc": [0.50, 0.0, 0.0], "table_z": 0.50}
        with self.assertRaises(RuntimeError):
            rra.safe_filter_action(arm, cur, cur)


if __name__ == "__main__":
    unittest.main()
