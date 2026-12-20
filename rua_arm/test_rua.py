"""Comprehensive unit & integration test suite for rua_arm Stage 1 & Stage 2.

Run in WSL2:
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python -m unittest rua_arm/test_rua.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from typing import Any

import numpy as np
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MUJOCO_GL", "egl")

from eval_sim_policy import SEEN_OBJECTS, UNSEEN_OBJECTS, build_s4_perturbation
from rua_arm.agent_loop import (
    GeminiGenAIClient,
    ModelApiError,
    ModelToolCall,
    ModelTurnInput,
    ModelTurnResponse,
    OpenAICompatibleModelClient,
    RuaAgentRunner,
    TransientModelError,
    _SomState,
    _sorting_prompt_box,
    _classify_genai_error,
    _parse_fallback_tool_calls,
    annotate_front_camera_b64,
    annotate_wrist_camera_b64,
    build_openai_tool_declarations,
    build_pick_s4_episode_spec,
    evaluate_pick_suite,
    evaluate_sorting_suite,
    make_act_v3_skill_runner,
    run_stage1_sim_smoke,
)
from rua_arm.perception import (
    DETECTOR_VERSION,
    detect_scene_marks,
    estimate_mark_grasp_yaw_deg,
    estimate_placed_object_offset_mm,
    render_som_overlay,
)
from rua_arm.preflight import BUNDLE_EXPLICIT_FILES
from rua_arm.protocol import (
    ActPickSkillStep,
    ArmMode,
    ControlCommandRequest,
    EpisodeBudgetConfig,
    EpisodeBudgetTracker,
    GripperStep,
    JobRunPhase,
    KnownCommandOutcome,
    MovePixelStep,
    MovePoseStep,
    MoveRelativeStep,
    PosePreviewRequest,
    RehomeStep,
    RejectionReason,
    RequestUsageRecord,
    SceneMarkModel,
    SubmitJobRequest,
    ToolMode,
    ToolProfile,
    assert_no_privileged_leak,
    find_privileged_leaks,
    sanitize_observation,
)
from rua_arm.runtime import (
    RuaHttpClient,
    RuaHttpServer,
    RuaRuntime,
    SimRobotBackend,
    safe_rehome_backend,
)
from rua_arm.sorting_env import (
    DEFAULT_SORTING_SUITE_PATH,
    SORTING_ZONES,
    SO101SortingEnv,
    load_and_verify_sorting_suite,
)
from sim_env import DEFAULT_HOME_DEG, MAT_CENTER_XY, SO101SimEnv, _euler_xyz_to_quat


class TestProtocolAndBudget(unittest.TestCase):
    def test_schemas_validation_and_fingerprint(self) -> None:
        req1 = SubmitJobRequest(
            request_id="req-a",
            purpose="hover and grasp",
            expected_revision=2,
            steps=[
                MovePoseStep(x_mm=210.0, y_mm=0.0, z_mm=70.0, jaw_yaw_deg=15.0, gripper_opening=0.6),
                GripperStep(gripper_opening=0.05),
            ],
        )
        req2 = SubmitJobRequest(
            request_id="req-b",
            purpose="hover and grasp",
            expected_revision=2,
            steps=[
                MovePoseStep(x_mm=210.0, y_mm=0.0, z_mm=70.0, jaw_yaw_deg=15.0, gripper_opening=0.6),
                GripperStep(gripper_opening=0.05),
            ],
        )
        req3 = SubmitJobRequest(
            request_id="req-a",
            purpose="hover and grasp",
            expected_revision=2,
            steps=[
                MovePoseStep(x_mm=215.0, y_mm=0.0, z_mm=70.0, jaw_yaw_deg=15.0, gripper_opening=0.6),
                GripperStep(gripper_opening=0.05),
            ],
        )
        self.assertEqual(req1.canonical_fingerprint(), req2.canonical_fingerprint())
        self.assertNotEqual(req1.canonical_fingerprint(), req3.canonical_fingerprint())

        # Reject NaN, extra keys, and out-of-range cable yaw
        with self.assertRaises(ValidationError):
            MovePoseStep(x_mm=float("nan"), y_mm=0.0, z_mm=70.0)
        with self.assertRaises(ValidationError):
            MovePoseStep(x_mm=200.0, y_mm=0.0, z_mm=70.0, jaw_yaw_deg=120.0)
        with self.assertRaises(ValidationError):
            MovePixelStep(y_norm=500.0, x_norm=500.0, z_above_table_mm=50.0, extra_field=1)  # type: ignore[call-arg]

    def test_budget_tracker_caps_and_cost(self) -> None:
        cfg = EpisodeBudgetConfig(
            max_requests=3,
            max_output_tokens_per_request=2048,
            max_total_input_tokens=5000,
            max_total_output_tokens=1000,
            max_wall_clock_s=10.0,
            max_transient_retries=1,
        )
        bt = EpisodeBudgetTracker(cfg, started_monotonic_s=100.0)
        self.assertEqual(bt.check_before_request(now_monotonic_s=101.0), (True, None))
        bt.record_request(ok=False, error_code="429")
        self.assertEqual(bt.check_before_request(now_monotonic_s=102.0, is_retry=True), (True, None))
        bt.record_request(
            ok=True,
            input_tokens=2000,
            cached_input_tokens=500,
            output_tokens=300,
            thought_tokens=100,
            is_retry=True,
        )
        # Second retry must be rejected
        self.assertEqual(bt.check_before_request(now_monotonic_s=103.0, is_retry=True), (False, "max_retries_exhausted"))
        # Normal 3rd request allowed until wall clock or token cap
        self.assertEqual(bt.check_before_request(now_monotonic_s=103.0, is_retry=False), (True, None))
        self.assertEqual(bt.check_before_request(now_monotonic_s=110.5, is_retry=False), (False, "wall_clock_timeout"))

        # Record 3rd request pushing output+thought over 1000
        bt.record_request(ok=True, input_tokens=1000, output_tokens=500, thought_tokens=200)
        self.assertEqual(bt.check_before_request(now_monotonic_s=104.0), (False, "max_requests_exhausted"))

        # Exact USD cost: non_cached_in=2500, cached_in=500, billed_out=1100
        cost = bt.estimate_cost_usd(
            input_price_per_1m=1.0,
            output_price_per_1m=4.0,
            cached_input_price_per_1m=0.2,
        )
        expected = round((2500 * 1.0 + 500 * 0.2 + 1100 * 4.0) / 1_000_000.0, 6)
        self.assertAlmostEqual(cost, expected, places=6)

    def test_observation_whitelist_strips_injected_privileged_truth(self) -> None:
        raw_with_truth = {
            "joint_deg": {
                "shoulder_pan": 1.0,
                "shoulder_lift": -65.0,
                "elbow_flex": 58.0,
                "wrist_flex": 48.0,
                "wrist_roll": 0.0,
                "gripper": 12.0,
            },
            "sim_time_s": 1.25,
            "true_joint_deg": {"shoulder_pan": 999.0},
            "true_tcp_xyz": [0.123456, -0.654321, 0.987654],
            "target_object": "SENTINEL_TARGET_OBJ_99",
            "active_objects": ["SENTINEL_TARGET_OBJ_99", "SENTINEL_DISTRACTOR_88"],
            "front_mask": "SENTINEL_GT_MASK_FRONT",
            "wrist_mask": "SENTINEL_GT_MASK_WRIST",
        }
        # Raw dict MUST trip leak detector
        leaks = find_privileged_leaks(
            raw_with_truth,
            forbidden_values=("SENTINEL_TARGET_OBJ_99", "SENTINEL_GT_MASK_FRONT", "0.987654"),
        )
        self.assertGreaterEqual(len(leaks), 6)
        with self.assertRaises(AssertionError):
            assert_no_privileged_leak(raw_with_truth, forbidden_values=("SENTINEL_TARGET_OBJ_99",))

        # Sanitized whitelisted observation MUST have zero leaks
        obs = sanitize_observation(
            raw_obs=raw_with_truth,
            obs_seq=1,
            revision=1,
            mode=ArmMode.HOLDING,
            perceived_tcp_mm=[200.0, 0.0, 120.0],
            tilt_from_down_deg=1.0,
            table_calibrated=True,
            active_run_id=None,
            cameras={},
            workspace_bounds_mm={"x_mm": [120.0, 340.0]},
        )
        assert_no_privileged_leak(
            obs.to_concise_model_dict(),
            forbidden_values=("SENTINEL_TARGET_OBJ_99", "SENTINEL_DISTRACTOR_88", "SENTINEL_GT_MASK_FRONT", "0.987654"),
        )


class TestRuntimeAndHttpControlModel(unittest.TestCase):
    def test_http_control_fencing_idempotency_disconnect_and_sqlite_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="rua_ledger_test_") as tmpdir:
            db_path = Path(tmpdir) / "ledger.sqlite3"
            with SO101SimEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=100) as env:
                env.reset(
                    seed=100,
                    target_object="red_cube",
                    active_objects=["red_cube"],
                    object_poses={"red_cube": (0.210, 0.000, 0.0)},
                    home_deg=DEFAULT_HOME_DEG,
                )
                backend = SimRobotBackend(env)
                runtime = RuaRuntime(backend, tool_profile=ToolProfile.GEOMETRIC_ONLY, db_path=db_path)

                with RuaHttpServer(runtime, host="127.0.0.1", port=0) as srv:
                    client = RuaHttpClient(srv.base_url)

                    # 1. Starts DISABLED; job submission rejected with 409 NOT_ENABLED
                    self.assertEqual(client.health()["mode"], ArmMode.DISABLED.value)
                    req_early = SubmitJobRequest(
                        request_id="req-disabled",
                        purpose="should fail disabled",
                        steps=[GripperStep(gripper_opening=0.5)],
                    )
                    rec_early, code_early = client.submit_job(req_early)
                    self.assertEqual(code_early, 409)
                    self.assertEqual(rec_early.rejection_reason, RejectionReason.NOT_ENABLED)

                    # 2. Enable + Observe
                    st_en = client.control("enable")
                    self.assertEqual(st_en.mode, ArmMode.HOLDING)
                    obs0 = client.observe("current")
                    self.assertEqual(set(obs0.cameras.keys()), {"front", "wrist"})
                    assert_no_privileged_leak(obs0.to_concise_model_dict(), forbidden_values=("red_cube",))

                    # 3. Preview poses (pure math: 0 physics steps)
                    steps_before = backend.episode_steps_executed
                    previews = client.preview_poses(
                        PosePreviewRequest.model_validate(
                            {
                                "poses": [
                                    {"x_mm": 210.0, "y_mm": 0.0, "z_mm": 70.0, "approach": "down"},
                                    {"x_mm": 370.0, "y_mm": 250.0, "z_mm": 20.0, "approach": "down"},
                                    {"x_mm": 210.0, "y_mm": 0.0, "z_mm": 1.0, "approach": "down"},
                                ]
                            }
                        )
                    )
                    self.assertEqual(backend.episode_steps_executed, steps_before)
                    self.assertTrue(previews[0].reachable)
                    self.assertFalse(previews[1].reachable)
                    self.assertEqual(previews[1].rejection_reason, RejectionReason.UNREACHABLE)
                    self.assertFalse(previews[2].reachable)
                    self.assertEqual(previews[2].rejection_reason, RejectionReason.FLOOR_VIOLATION)

                    # 4. Tool profile blocks ACT skill in GEOMETRIC_ONLY
                    rec_pol, code_pol = client.submit_job(
                        SubmitJobRequest(
                            request_id="req-policy-block",
                            purpose="try act",
                            expected_revision=obs0.revision,
                            steps=[ActPickSkillStep(y_norm=500, x_norm=500)],
                        )
                    )
                    self.assertEqual(code_pol, 422)
                    self.assertEqual(rec_pol.rejection_reason, RejectionReason.POLICY_DISABLED)

                    # 5. Stale revision fencing
                    rec_stale, code_stale = client.submit_job(
                        SubmitJobRequest(
                            request_id="req-stale",
                            purpose="stale rev",
                            expected_revision=obs0.revision + 99,
                            steps=[GripperStep(gripper_opening=0.5)],
                        )
                    )
                    self.assertEqual(code_stale, 409)
                    self.assertEqual(rec_stale.rejection_reason, RejectionReason.STALE_REVISION)

                    # 6. Move onto red_cube and close gripper -> stopped_short, idempotency, client disconnect/reconnect
                    pick_req = SubmitJobRequest(
                        request_id="req-grasp-cube",
                        purpose="hover, descend, close on cube",
                        expected_revision=obs0.revision,
                        steps=[
                            MovePoseStep(x_mm=210.0, y_mm=0.0, z_mm=70.0, gripper_opening=0.65),
                            MovePoseStep(x_mm=210.0, y_mm=0.0, z_mm=16.0, gripper_opening=0.65),
                            GripperStep(gripper_opening=0.0),
                        ],
                    )
                    admitted, code_admit = client.submit_job(pick_req)
                    self.assertEqual(code_admit, 202)

                    # Idempotent retry returns 200 with exact same run_id
                    replay, code_replay = client.submit_job(pick_req)
                    self.assertEqual(code_replay, 200)
                    self.assertEqual(replay.run_id, admitted.run_id)

                    # Mutated payload with same request_id returns 409 IDEMPOTENCY_CONFLICT
                    mutated_req = pick_req.model_copy(update={"purpose": "mutated purpose"})
                    conflict, code_conflict = client.submit_job(mutated_req)
                    self.assertEqual(code_conflict, 409)
                    self.assertEqual(conflict.rejection_reason, RejectionReason.IDEMPOTENCY_CONFLICT)

                    # Simulate client disconnect by discarding client and reconnecting fresh client
                    del client
                    reconnected = RuaHttpClient(srv.base_url)
                    done_rec = reconnected.wait_job(admitted.run_id, timeout_s=30.0)
                    self.assertIsNotNone(done_rec)
                    assert done_rec is not None
                    self.assertEqual(done_rec.phase, JobRunPhase.COMPLETED)
                    self.assertEqual(len(done_rec.step_receipts), 3)
                    self.assertTrue(done_rec.step_receipts[2].stopped_short)
                    self.assertEqual(done_rec.step_receipts[2].outcome, KnownCommandOutcome.STOPPED_SHORT)
                    self.assertEqual(set(done_rec.captured_cameras.keys()), {"front", "wrist"})

                    # 7. Mid-job cancellation + stop vs disable semantics
                    obs_after = reconnected.observe("last_job_run")
                    self.assertEqual(obs_after.source, "last_job_run")
                    slow_req = SubmitJobRequest(
                        request_id="req-cancel-me",
                        purpose="slow move to cancel",
                        expected_revision=obs_after.revision,
                        steps=[
                            RehomeStep(open_gripper=True, speed_scale=0.2),
                            MovePoseStep(x_mm=210.0, y_mm=-90.0, z_mm=75.0, speed_scale=0.2),
                        ],
                    )
                    slow_admit, slow_code = reconnected.submit_job(slow_req)
                    self.assertEqual(slow_code, 202)
                    canceled = reconnected.cancel_job(slow_admit.run_id, reason="unit_test_cancel")
                    self.assertIsNotNone(canceled)
                    assert canceled is not None
                    self.assertEqual(canceled.phase, JobRunPhase.CANCELED)

                    st_stop = reconnected.control("stop")
                    self.assertEqual(st_stop.mode, ArmMode.HOLDING)
                    self.assertTrue(backend.is_powered)

                    st_dis = reconnected.control("disable")
                    self.assertEqual(st_dis.mode, ArmMode.DISABLED)
                    self.assertFalse(backend.is_powered)

                # 8. Verify durable SQLite ledger survives runtime restart
                runtime.close()
                with SO101SimEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=100) as env2:
                    backend2 = SimRobotBackend(env2)
                    runtime2 = RuaRuntime(backend2, db_path=db_path)
                    reloaded = runtime2.get_job(admitted.run_id)
                    self.assertIsNotNone(reloaded)
                    assert reloaded is not None
                    self.assertEqual(reloaded.request_id, "req-grasp-cube")
                    self.assertEqual(reloaded.phase, JobRunPhase.COMPLETED)
                    runtime2.close()


class TestPickParityAndSortingPhysics(unittest.TestCase):
    def test_pick_s4_bit_for_bit_parity_with_eval_sim_policy(self) -> None:
        pert = build_s4_perturbation(clean=False)
        for ep_idx in (0, 3, 80, 81):
            # Reference sequence from eval_sim_policy.py lines 328-343
            ep_seed = 2000 + ep_idx
            if ep_idx >= 80:
                ref_target = UNSEEN_OBJECTS[(ep_idx - 80) % len(UNSEEN_OBJECTS)]
                rng = np.random.default_rng(ep_seed)
                ref_active: list[str] | None = [ref_target] + list(
                    rng.choice(SEEN_OBJECTS, size=int(rng.integers(1, 3)), replace=False)
                )
            else:
                ref_target = SEEN_OBJECTS[ep_idx % len(SEEN_OBJECTS)]
                ref_active = None

            spec = build_pick_s4_episode_spec(ep_idx)
            self.assertEqual(spec["seed"], ep_seed)
            self.assertEqual(spec["target_object"], ref_target)
            self.assertEqual(spec["active_objects"], ref_active)
            # Ensure natural-language task never leaks internal catalog key
            self.assertNotIn(ref_target, spec["task_instruction"])

            with SO101SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=2000) as env_ref, (
                SO101SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=2000)
            ) as env_rua:
                env_ref.reset(seed=ep_seed, target_object=ref_target, active_objects=ref_active, home_deg=DEFAULT_HOME_DEG)
                env_rua.reset(
                    seed=spec["seed"],
                    target_object=spec["target_object"],
                    active_objects=spec["active_objects"],
                    home_deg=DEFAULT_HOME_DEG,
                )
                self.assertEqual(env_ref._active_objects, env_rua._active_objects)
                np.testing.assert_allclose(env_ref.data.qpos, env_rua.data.qpos, atol=1e-12)

    def test_sorting_suite_integrity_and_physics_scorer(self) -> None:
        suite = load_and_verify_sorting_suite(DEFAULT_SORTING_SUITE_PATH)
        self.assertEqual(len(suite["dev"]), 100)
        self.assertEqual(len(suite["eval"]), 100)
        self.assertEqual([s["seed"] for s in suite["dev"]], list(range(3000, 3100)))
        self.assertEqual([s["seed"] for s in suite["eval"]], list(range(4000, 4100)))
        for split in ("dev", "eval"):
            for sc in suite[split]:
                for obj in sc["objects"]:
                    self.assertNotIn(obj["name"], sc["task"])

        # Tampering check
        with tempfile.TemporaryDirectory(prefix="rua_sort_tamper_") as tmpdir:
            bad_path = Path(tmpdir) / "bad_suite.json"
            tampered = json.loads(DEFAULT_SORTING_SUITE_PATH.read_text(encoding="utf-8"))
            tampered["dev"][0]["objects"][0]["x"] += 0.001
            bad_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_and_verify_sorting_suite(bad_path)

        # Physics scorer checks under S4 tilt
        scene = suite["dev"][0]
        with SO101SortingEnv(perturbation=build_s4_perturbation(clean=False), width=320, height=240, control_hz=20, seed=3000) as env:
            env.reset_sorting(scene, home_deg=DEFAULT_HOME_DEG)
            # Initial spawn must NOT pass
            r0 = env.evaluate_sorting_step()
            self.assertFalse(r0["scene_success"])
            self.assertEqual(r0["per_object_correct_now"], 0)

            # Helper: place an object cleanly inside its assigned zone (in tilted table frame)
            def _place_in_zone(obj_name: str, zone_id: str, dx: float = 0.0, dy: float = 0.0, dz_extra: float = 0.0005) -> None:
                import mujoco
                from sim_env import ALL_OBJECTS_CATALOG

                cx, cy = SORTING_ZONES[zone_id]["center_xy"]
                spec = ALL_OBJECTS_CATALOG[obj_name]
                # Map canonical table-local (cx+dx, cy+dy, z) -> world
                lx = (cx + dx) - float(MAT_CENTER_XY[0])
                ly = (cy + dy) - float(MAT_CENTER_XY[1])
                lz = spec["height_m"] * 0.5 + dz_extra
                p_table = env.data.xpos[env._table_body_id]
                r_table = env.data.xmat[env._table_body_id].reshape(3, 3)
                p_world = p_table + r_table @ np.array([lx, ly, lz], dtype=float)
                qa = env._obj_qpos[obj_name]
                env.data.qpos[qa : qa + 3] = p_world
                env.data.qpos[qa + 3 : qa + 7] = _euler_xyz_to_quat(0.0, 0.0, 0.0)
                env.data.qvel[env._obj_qvel[obj_name] : env._obj_qvel[obj_name] + 6] = 0.0
                mujoco.mj_forward(env.model, env.data)

            # 1. Partial overhang: center inside zone, but shifted by +0.025m -> corner overhangs 0.032m edge
            for obj in scene["objects"]:
                _place_in_zone(obj["name"], obj["target_zone"], dx=0.025)
            r_overhang = env.evaluate_sorting_step()
            self.assertFalse(r_overhang["all_ok_now"])

            # 2. Properly centered: must fail steps 1..9 and pass at step 10 (0.5 s @ 20 Hz)
            for obj in scene["objects"]:
                _place_in_zone(obj["name"], obj["target_zone"], dx=0.0, dy=0.0)
            env.reset_stability_counter()
            for step_i in range(1, 10):
                res = env.evaluate_sorting_step()
                self.assertTrue(res["all_ok_now"])
                self.assertFalse(res["scene_success"], f"Should not succeed at step {step_i} (<0.5s)")
            res10 = env.evaluate_sorting_step()
            self.assertTrue(res10["scene_success"])
            self.assertAlmostEqual(res10["stable_duration_s"], 0.5, places=6)

            # 3. Velocity spike resets stability timer immediately
            qa_vel = env._obj_qvel[scene["objects"][0]["name"]]
            env.data.qvel[qa_vel] = 0.05  # > 0.01 m/s
            res_fast = env.evaluate_sorting_step()
            self.assertFalse(res_fast["scene_success"])
            self.assertEqual(res_fast["stable_duration_s"], 0.0)


class _ScriptedModelClient:
    """Deterministic offline model double recording every received turn payload."""

    def __init__(self, turns: list[ModelTurnResponse | Exception]) -> None:
        self._turns = list(turns)
        self.received_inputs: list[ModelTurnInput] = []
        self._idx = 0

    def reset_conversation(self) -> None:
        self._idx = 0

    def generate_turn(self, turn_input: ModelTurnInput) -> ModelTurnResponse:
        self.received_inputs.append(turn_input)
        item = self._turns[min(self._idx, len(self._turns) - 1)]
        self._idx += 1
        if isinstance(item, Exception):
            raise item
        return item


class TestAgentLoopAndEvaluators(unittest.TestCase):
    def test_finish_claim_cannot_override_physical_failure(self) -> None:
        fake_model = _ScriptedModelClient(
            [
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="finish",
                            args={"outcome": "succeeded", "reason": "Falsely claiming success without moving."},
                        )
                    ],
                    input_tokens=500,
                    output_tokens=60,
                    latency_ms=12.0,
                )
            ]
        )
        rep = evaluate_pick_suite(
            model_client=fake_model,
            episode_indices=[0],
            tool_profile=ToolProfile.GEOMETRIC_ONLY,
            clean=True,
        )
        ep = rep["episodes"][0]
        self.assertEqual(ep["model_claimed_outcome"], "succeeded")
        self.assertFalse(ep["success"])
        self.assertEqual(ep["failure_reason"], "physical_failure")
        self.assertTrue(rep["summary"]["suite_complete"])
        self.assertTrue(rep["summary"]["zero_shot_claim_valid"])
        self.assertEqual(len(fake_model.received_inputs), 1)

    def test_rate_limit_retries_once_and_marks_remaining_not_run(self) -> None:
        always_429 = _ScriptedModelClient([TransientModelError("429_rate_limited", "Quota exceeded")])
        rep = evaluate_pick_suite(
            model_client=always_429,
            episode_indices=[0, 1, 2],
            tool_profile=ToolProfile.GEOMETRIC_ONLY,
            budget_config=EpisodeBudgetConfig(max_requests=12, max_transient_retries=1),
            clean=True,
            stop_on_rate_limit=True,
        )
        summary = rep["summary"]
        self.assertFalse(summary["suite_complete"])
        self.assertEqual(summary["total_episodes"], 3)
        self.assertEqual(summary["evaluated_episodes"], 1)
        self.assertEqual(summary["not_run_episodes"], 2)
        self.assertEqual(summary["success_rate"], 0.0)
        # Episode 0 must have tried exactly 2 times (initial + 1 retry)
        self.assertEqual(rep["episodes"][0]["budget"]["total_requests"], 2)
        self.assertEqual(rep["episodes"][0]["budget"]["transient_retries"], 1)
        self.assertEqual(rep["episodes"][0]["failure_reason"], "rate_limited")
        self.assertEqual(rep["episodes"][1]["status"], "not_run")
        self.assertEqual(rep["episodes"][2]["status"], "not_run")

    def test_sorting_evaluator_over_http_with_recovery_and_output_json(self) -> None:
        scripted = _ScriptedModelClient(
            [
                # Turn 1: preview + attempt an unreachable pose (triggers rejection)
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="preview_pose",
                            args={"poses": [{"x_mm": 210.0, "y_mm": 0.0, "z_mm": 75.0, "approach": "down"}]},
                        ),
                        ModelToolCall(
                            name="run_job",
                            args={
                                "purpose": "deliberately unreachable move to test recovery",
                                "steps": [{"action": "move_pose", "x_mm": 370.0, "y_mm": 250.0, "z_mm": 20.0}],
                            },
                        ),
                    ],
                    input_tokens=600,
                    output_tokens=100,
                ),
                # Turn 2: recover with valid hover move
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="run_job",
                            args={
                                "purpose": "valid hover recovery",
                                "steps": [{"action": "move_pose", "x_mm": 210.0, "y_mm": 0.0, "z_mm": 75.0}],
                            },
                        )
                    ],
                    input_tokens=700,
                    output_tokens=90,
                ),
                # Turn 3: finish
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="finish",
                            args={"outcome": "failed", "reason": "Scripted smoke complete."},
                        )
                    ],
                    input_tokens=500,
                    output_tokens=40,
                ),
            ]
        )
        with tempfile.TemporaryDirectory(prefix="rua_sort_eval_") as tmpdir:
            rep = evaluate_sorting_suite(
                model_client=scripted,
                split="dev",
                scene_indices=[0],
                clean=True,
                use_http=True,
                output_dir=Path(tmpdir),
            )
            ep = rep["episodes"][0]
            self.assertEqual(ep["turns"], 3)
            self.assertEqual(ep["tool_rejections"], 1)
            self.assertEqual(ep["recovery_attempts"], 1)
            self.assertEqual(ep["jobs_completed"], 1)
            self.assertFalse(ep["success"])
            self.assertTrue(rep["summary"]["suite_complete"])
            saved_files = list(Path(tmpdir).glob("*.json"))
            self.assertEqual(len(saved_files), 1)

    def test_stage1_sim_smoke(self) -> None:
        rep = run_stage1_sim_smoke()
        self.assertEqual(rep["result"], "PASS")
        self.assertEqual(rep["model_calls"], 0)
        self.assertEqual(rep["submit_http_status"], 202)
        self.assertEqual(rep["idempotent_replay_status"], 200)
        self.assertTrue(rep["idempotent_same_run_id"])
        self.assertEqual(rep["cameras_captured"], ["front", "wrist"])

    def test_pick_evaluator_executes_physics_steps_without_lift_keyerror(self) -> None:
        """Regression test for C1: _on_step must read lift_cm cleanly across real physics moves."""
        scripted = _ScriptedModelClient(
            [
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="run_job",
                            args={
                                "purpose": "hover over workspace",
                                "steps": [
                                    {"action": "move_pose", "x_mm": 210.0, "y_mm": 0.0, "z_mm": 75.0, "gripper_opening": 0.5}
                                ],
                            },
                        )
                    ],
                    input_tokens=400,
                    output_tokens=60,
                ),
                ModelTurnResponse(
                    tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "done"})],
                    input_tokens=300,
                    output_tokens=30,
                ),
            ]
        )
        rep = evaluate_pick_suite(
            model_client=scripted,
            episode_indices=[1],
            tool_profile=ToolProfile.GEOMETRIC_ONLY,
            clean=False,
        )
        ep = rep["episodes"][0]
        self.assertEqual(ep["jobs_completed"], 1)
        self.assertGreater(ep["physics_steps"], 5)
        self.assertIsNone(ep["error"])
        self.assertIn("trace", ep)
        self.assertEqual(len(ep["trace"]), 2)

    def test_error_classification_obs_seq_fencing_and_torque_disable(self) -> None:
        """Regression tests for M11 (error classification), M12 (obs_seq), M6/M7 (SQLite & torque off)."""
        # M11: 400 error mentioning 'generate' must NOT become rate_limited
        class _Fake400(Exception):
            code = 400

        err400 = _classify_genai_error(_Fake400("Invalid generate_content argument: 500 chars too long"))
        self.assertIsInstance(err400, ModelApiError)

        class _Fake429(Exception):
            code = 429

        err429 = _classify_genai_error(_Fake429("Quota exceeded"))
        self.assertIsInstance(err429, TransientModelError)
        self.assertEqual(err429.code, "429_rate_limited")

        with tempfile.TemporaryDirectory(prefix="rua_m6m7m12_") as tmpdir:
            db_path = Path(tmpdir) / "durable.sqlite3"
            with SO101SimEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=101) as env:
                backend = SimRobotBackend(env)
                runtime = RuaRuntime(backend, db_path=db_path)

                # M7: disable drops MuJoCo actuator gains and rejects step_joints_safe
                runtime.control(ControlCommandRequest(command="enable"))
                self.assertTrue(np.all(env.model.actuator_gainprm[:, 0] > 0))
                runtime.control(ControlCommandRequest(command="disable"))
                self.assertTrue(np.all(env.model.actuator_gainprm[:, 0] == 0))
                with self.assertRaises(RuntimeError):
                    backend.step_joints_safe(DEFAULT_HOME_DEG, steps=1)

                # M12: obs_seq fencing rejects stale obs_seq
                runtime.control(ControlCommandRequest(command="enable"))
                obs1 = runtime.observe("current")
                obs2 = runtime.observe("current")
                self.assertGreater(obs2.obs_seq, obs1.obs_seq)
                stale_rec, stale_code = runtime.submit_job(
                    SubmitJobRequest(
                        request_id="req-stale-obs",
                        purpose="stale obs_seq check",
                        expected_revision=obs2.revision,
                        obs_seq=obs1.obs_seq,
                        steps=[GripperStep(gripper_opening=0.3)],
                    )
                )
                self.assertEqual(stale_code, 409)
                self.assertEqual(stale_rec.rejection_reason, RejectionReason.STALE_REVISION)

                # M6: reset_episode preserves durable SQLite ledger path
                ok_rec, ok_code = runtime.submit_job(
                    SubmitJobRequest(
                        request_id="req-before-reset",
                        purpose="persist across reset",
                        expected_revision=obs2.revision,
                        obs_seq=obs2.obs_seq,
                        steps=[GripperStep(gripper_opening=0.3)],
                    )
                )
                self.assertEqual(ok_code, 202)
                done = runtime.wait_job(ok_rec.run_id, timeout_s=15.0)
                self.assertIsNotNone(done)
                runtime.reset_episode()
                self.assertEqual(runtime._db_path, db_path)
                self.assertIsNotNone(runtime.get_job(ok_rec.run_id))
                runtime.close()

    def test_transport_error_preserves_full_denominator_and_wire_payload_anti_leak(self) -> None:
        """Regression tests for C4 (transport_error does not abort suite) and M15 (wire-level GenAI payload)."""
        class _BrokenClient:
            def control(self, req: Any) -> Any:
                raise RuntimeError("HTTP 500 on POST /commands: simulated server hiccup")

            def observe(self, source: str = "current") -> Any:
                raise RuntimeError("HTTP 500")

        runner = RuaAgentRunner(model_client=_ScriptedModelClient([]))
        res = runner.run_episode(task_instruction="Pick up the red cube.", robot_client=_BrokenClient())  # type: ignore[arg-type]
        self.assertEqual(res.termination_reason, "transport_error")
        self.assertIn("500", res.error or "")

        # Wire-level inspection of actual GeminiGenAIClient generate_content call
        captured_wire: dict[str, Any] = {}

        class _FakeModels:
            def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
                captured_wire["model"] = model
                captured_wire["contents"] = [c.model_dump(mode="json") if hasattr(c, "model_dump") else str(c) for c in contents]
                captured_wire["system_instruction"] = getattr(config, "system_instruction", "")
                from types import SimpleNamespace
                fc = SimpleNamespace(name="finish", args={"outcome": "failed", "reason": "wire check"})
                part = SimpleNamespace(function_call=fc, text=None)
                cand = SimpleNamespace(content=SimpleNamespace(role="model", parts=[part]))
                usage = SimpleNamespace(prompt_token_count=120, candidates_token_count=20, thoughts_token_count=0, cached_content_token_count=0)
                return SimpleNamespace(candidates=[cand], usage_metadata=usage)

        gc = GeminiGenAIClient.__new__(GeminiGenAIClient)
        gc.model = "gemini-robotics-er-2-preview"
        gc.api_version = "v1beta"
        gc.thinking_budget = 256
        gc.temperature = 0.1
        gc.max_image_turns = 2
        gc.min_request_interval_s = 0.0
        gc._last_request_monotonic = None
        gc._contents = []
        gc._image_turn_indices = []
        gc._client = type("_C", (), {"models": _FakeModels()})()

        rep = evaluate_pick_suite(model_client=gc, episode_indices=[1], clean=True)
        self.assertEqual(len(rep["episodes"]), 1)
        self.assertIn("contents", captured_wire)
        # Strip base64 image bytes before scanning wire text/JSON for any GT leak
        wire_text_only = json.dumps(
            {"system": captured_wire["system_instruction"], "contents": captured_wire["contents"]},
            ensure_ascii=False,
        )
        assert_no_privileged_leak(wire_text_only, forbidden_values=("red_cube", "true_tcp_xyz", "lift_cm"))

    def test_hybrid_act_skill_factory_and_metric_isolation(self) -> None:
        """Regression test for C2: make_act_v3_skill_runner imports/unpacks cleanly and runs 16 steps."""
        ckpt = ROOT / "logs/act_so101_vprompt_v3/pretrained_model"
        if not ckpt.is_dir():
            self.skipTest("ACT v3 checkpoint not present locally")
        skill_runner = make_act_v3_skill_runner(ckpt, replan_steps=32)
        scripted = _ScriptedModelClient(
            [
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="run_job",
                            args={
                                "purpose": "invoke opt-in ACT skill smoke",
                                "steps": [{"action": "act_pick_skill", "y_norm": 500.0, "x_norm": 500.0, "max_steps": 16}],
                            },
                        )
                    ],
                    input_tokens=300,
                    output_tokens=50,
                ),
                ModelTurnResponse(
                    tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "done"})],
                    input_tokens=200,
                    output_tokens=20,
                ),
            ]
        )
        rep = evaluate_pick_suite(
            model_client=scripted,
            episode_indices=[1],
            tool_profile=ToolProfile.HYBRID_ACT_SKILL,
            act_skill_runner=skill_runner,
            clean=True,
        )
        self.assertFalse(rep["summary"]["zero_shot_claim_valid"])
        self.assertEqual(rep["summary"]["act_skill_invocations"], 1)
        self.assertEqual(rep["episodes"][0]["jobs_completed"], 1)
        self.assertGreaterEqual(rep["episodes"][0]["physics_steps"], 16)

    def test_stage3_vertical_lift_cross_job_sort_and_no_recovery_ablation(self) -> None:
        """Verify MoveRelativeStep 6-tick lift hold, cross-job grip persistence, overlays, and no-recovery halt."""
        import base64
        import cv2

        # 1. End-to-end S4 geometric pick + cross-job centered sort -> scene_success=True
        scene = {
            "seed": 3000,
            "objects": [
                {"name": "red_cube", "color": "red", "target_zone": "red_zone", "x": 0.240, "y": 0.0, "yaw_deg": 0.0}
            ],
        }
        sustained = 0
        max_sustained = 0
        grasp_history: list[bool] = []
        with SO101SortingEnv(perturbation=build_s4_perturbation(clean=False), width=320, height=240, control_hz=20, seed=3000) as env:
            env.reset_sorting(scene, home_deg=DEFAULT_HOME_DEG)

            def _on_step(_n: int) -> None:
                nonlocal sustained, max_sustained
                gt = env.check_grasp_success("red_cube", min_lift_m=0.040)
                ok = bool(gt["success"])
                grasp_history.append(ok)
                if ok:
                    sustained += 1
                    max_sustained = max(max_sustained, sustained)
                else:
                    sustained = 0

            backend = SimRobotBackend(env, step_observer=_on_step)
            rt = RuaRuntime(backend)
            rt.control(ControlCommandRequest(command="enable"))
            obs0 = rt.observe("current")

            # Verify camera overlays upscale cleanly without touching raw snapshots
            f_ann = annotate_front_camera_b64(obs0.cameras["front"].jpeg_base64)
            w_ann = annotate_wrist_camera_b64(obs0.cameras["wrist"].jpeg_base64)
            f_img = cv2.imdecode(np.frombuffer(base64.b64decode(f_ann), dtype=np.uint8), cv2.IMREAD_COLOR)
            w_img = cv2.imdecode(np.frombuffer(base64.b64decode(w_ann), dtype=np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(f_img.shape, (480, 640, 3))
            self.assertEqual(w_img.shape, (360, 480, 3))

            # Job 1: pick + straight MoveRelativeStep vertical lift
            r1, c1 = rt.submit_job(
                SubmitJobRequest(
                    request_id="t3-pick",
                    purpose="pick and vertical lift",
                    expected_revision=obs0.revision,
                    obs_seq=obs0.obs_seq,
                    steps=[
                        MovePoseStep(x_mm=240.0, y_mm=0.0, z_mm=65.0, gripper_opening=0.55),
                        MovePoseStep(x_mm=240.0, y_mm=0.0, z_mm=16.0, gripper_opening=0.55),
                        GripperStep(gripper_opening=0.0),
                        MoveRelativeStep(dz_mm=65.0),
                    ],
                )
            )
            self.assertEqual(c1, 202)
            d1 = rt.wait_job(r1.run_id, timeout_s=20.0)
            self.assertIsNotNone(d1)
            assert d1 is not None
            self.assertEqual(d1.phase, JobRunPhase.COMPLETED)
            self.assertTrue(d1.step_receipts[2].stopped_short)
            self.assertGreaterEqual(max_sustained, 6)
            # Verify the post-lift 6-tick hold loop actually executed & held grasp through the final 6 ticks of Job 1
            self.assertGreaterEqual(d1.step_receipts[3].steps_executed, 12)
            self.assertTrue(
                all(grasp_history[-6:]),
                f"Expected final 6 post-lift hold ticks to sustain grasp, got {grasp_history[-10:]}",
            )

            # Job 2: separate job carries cube with gripper_opening=None and places dead inside red_zone
            obs1 = rt.observe("last_job_run")
            r2, c2 = rt.submit_job(
                SubmitJobRequest(
                    request_id="t3-place",
                    purpose="place in red_zone",
                    expected_revision=obs1.revision,
                    obs_seq=obs1.obs_seq,
                    steps=[
                        MovePoseStep(x_mm=175.0, y_mm=105.0, z_mm=75.0),
                        MovePoseStep(x_mm=175.0, y_mm=105.0, z_mm=24.0),
                        GripperStep(gripper_opening=0.55),
                        MoveRelativeStep(dz_mm=55.0),
                    ],
                )
            )
            self.assertEqual(c2, 202)
            d2 = rt.wait_job(r2.run_id, timeout_s=20.0)
            self.assertIsNotNone(d2)
            assert d2 is not None
            self.assertEqual(d2.phase, JobRunPhase.COMPLETED)

            ev = None
            for _ in range(12):
                backend.step_joints_safe(backend.read_state()["joint_deg"], steps=1)
                ev = env.evaluate_sorting_step()
            assert ev is not None
            self.assertTrue(ev["scene_success"], f"Expected S4 sort success, got {ev}")
            rt.close()

        # 2. allow_recovery=False halts immediately on first 422 rejection
        no_rec_model = _ScriptedModelClient(
            [
                ModelTurnResponse(
                    tool_calls=[
                        ModelToolCall(
                            name="run_job",
                            args={
                                "purpose": "unreachable move",
                                "steps": [{"action": "move_pose", "x_mm": 370.0, "y_mm": 250.0, "z_mm": 20.0}],
                            },
                        )
                    ],
                    input_tokens=300,
                    output_tokens=40,
                )
            ]
        )
        rep = evaluate_pick_suite(
            model_client=no_rec_model,
            episode_indices=[1],
            allow_recovery=False,
            clean=True,
        )
        self.assertFalse(rep["summary"]["allow_recovery"])
        self.assertEqual(rep["episodes"][0]["termination_reason"], "no_recovery_halt")
        self.assertEqual(rep["episodes"][0]["turns"], 1)

    def test_stage3_review_invariants_bounds_stop_rehome_and_continuous_offset(self) -> None:
        """Regression test covering all Stage 3 CodeBuddy review invariants."""
        # 1. MoveRelativeStep rejects all-zero no-op and forbids gripper_opening
        with self.assertRaises(ValidationError):
            MoveRelativeStep()
        with self.assertRaises(ValidationError):
            MoveRelativeStep.model_validate({"action": "move_relative", "dz_mm": 20.0, "gripper_opening": 0.55})

        # 2. Runtime workspace bounds, continuous carrying offset, stop-clears-grip, and lift-first safe rehome
        with SO101SimEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=105) as env:
            env.reset(
                seed=105,
                target_object="red_cube",
                active_objects=["red_cube"],
                object_poses={"red_cube": (0.230, 0.0, 0.0)},
                home_deg=DEFAULT_HOME_DEG,
            )
            backend = SimRobotBackend(env)
            rt = RuaRuntime(backend)
            rt.control(ControlCommandRequest(command="enable"))
            obs0 = rt.observe("current")

            # Continuous carrying-mode offset has zero step jump across 0.18
            off_lo = rt._jaw_offset_for_opening(0.175, continuous=True)[0]
            off_hi = rt._jaw_offset_for_opening(0.185, continuous=True)[0]
            self.assertLess(abs(off_hi - off_lo), 0.0015)

            # Base self-collision blocked on both MovePoseStep and MoveRelativeStep
            rec_pose, code_pose = rt.submit_job(
                SubmitJobRequest(
                    request_id="rev-base-pose",
                    purpose="too close to base",
                    expected_revision=obs0.revision,
                    obs_seq=obs0.obs_seq,
                    steps=[MovePoseStep(x_mm=80.0, y_mm=0.0, z_mm=80.0)],
                )
            )
            self.assertEqual(code_pose, 422)
            self.assertEqual(rec_pose.rejection_reason, RejectionReason.INVALID_TARGET)

            rec_rel, code_rel = rt.submit_job(
                SubmitJobRequest(
                    request_id="rev-base-rel",
                    purpose="move_relative into base",
                    expected_revision=obs0.revision,
                    obs_seq=obs0.obs_seq,
                    steps=[MoveRelativeStep(dx_mm=-150.0)],
                )
            )
            self.assertEqual(code_rel, 422)
            self.assertEqual(rec_rel.rejection_reason, RejectionReason.INVALID_TARGET)

            # Move low above tabletop, verify control("stop") clears last_commanded_gripper_pct
            r_low, c_low = rt.submit_job(
                SubmitJobRequest(
                    request_id="rev-low-pose",
                    purpose="descend low near table",
                    expected_revision=obs0.revision,
                    obs_seq=obs0.obs_seq,
                    steps=[
                        MovePoseStep(x_mm=230.0, y_mm=0.0, z_mm=22.0, gripper_opening=0.55),
                        GripperStep(gripper_opening=0.0),
                    ],
                )
            )
            self.assertEqual(c_low, 202)
            d_low = rt.wait_job(r_low.run_id, timeout_s=20.0)
            assert d_low is not None
            self.assertEqual(d_low.phase, JobRunPhase.COMPLETED)
            self.assertIsNotNone(backend.last_commanded_gripper_pct)

            rt.control(ControlCommandRequest(command="stop", reason="clear_stale_grip"))
            self.assertIsNone(backend.last_commanded_gripper_pct)

            # safe_rehome_backend lifts first from low tabletop pose and rejects insufficient budget
            steps_tiny, fenced_tiny, err_tiny = safe_rehome_backend(
                backend, DEFAULT_HOME_DEG, is_fenced=lambda: False, max_steps=2, open_gripper=True
            )
            self.assertFalse(fenced_tiny)
            self.assertIsNotNone(err_tiny)
            self.assertLessEqual(steps_tiny, 2)

            z_trace: list[float] = []
            orig_step = backend.step_joints_safe

            def _tracked_step(cmd_deg: dict[str, float], steps: int = 1) -> int:
                n_exec = orig_step(cmd_deg, steps=steps)
                st_cur = backend.read_state()["joint_deg"]
                q5 = np.array([st_cur[j] for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")], dtype=float)
                tcp_m = backend.kin.tcp(q5)
                z_trace.append(float(tcp_m[2]) - backend.table_z(float(tcp_m[0]), float(tcp_m[1])))
                return n_exec

            backend.step_joints_safe = _tracked_step  # type: ignore[method-assign]
            steps_ok, fenced_ok, err_ok = safe_rehome_backend(
                backend, DEFAULT_HOME_DEG, is_fenced=lambda: False, max_steps=160, open_gripper=True
            )
            self.assertFalse(fenced_ok)
            self.assertIsNone(err_ok)
            self.assertGreater(steps_ok, 5)
            # First phase lifts clearly above SAFE_REHOME_LOW_Z_M without dipping into table
            self.assertGreater(max(z_trace[: min(15, len(z_trace))]), 0.050)
            self.assertGreater(min(z_trace), 0.010)
            rt.close()

        # 3. allow_recovery=False also halts immediately on malformed preview_pose and unknown tool name
        for bad_call in (
            ModelToolCall(name="preview_pose", args={"poses": [{"x_mm": 99999.0}]}),
            ModelToolCall(name="nonexistent_tool", args={}),
        ):
            bad_model = _ScriptedModelClient(
                [ModelTurnResponse(tool_calls=[bad_call], input_tokens=200, output_tokens=25)]
            )
            rep_bad = evaluate_pick_suite(
                model_client=bad_model,
                episode_indices=[1],
                allow_recovery=False,
                clean=True,
            )
            self.assertEqual(rep_bad["episodes"][0]["termination_reason"], "no_recovery_halt")
            self.assertEqual(rep_bad["episodes"][0]["turns"], 1)

    def test_multi_key_daily_quota_failover_without_duplicating_contents(self) -> None:
        """Verify GeminiGenAIClient fails over cleanly on PerDay 429, keeps PerMinute on same key, and stops when all exhausted."""
        from types import SimpleNamespace

        client = GeminiGenAIClient(api_keys=["fake-key-1", "fake-key-2"], min_request_interval_s=0.0)
        self.assertEqual(client.key_pool_size, 2)
        self.assertEqual(client.active_key_index, 0)

        calls: list[int] = []

        class _FakeModels:
            def __init__(self, idx: int, mode: str) -> None:
                self.idx = idx
                self.mode = mode

            def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
                calls.append(self.idx)
                if self.mode == "daily_429":
                    err = RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier limit: 20")
                    setattr(err, "code", 429)
                    raise err
                if self.mode == "rpm_429":
                    err = RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerMinutePerProjectPerModel-FreeTier")
                    setattr(err, "code", 429)
                    raise err
                part = SimpleNamespace(function_call=SimpleNamespace(name="finish", args={"outcome": "succeeded", "reason": "ok"}), text=None)
                cand = SimpleNamespace(content=SimpleNamespace(role="model", parts=[part]))
                usage = SimpleNamespace(prompt_token_count=100, candidates_token_count=12, thoughts_token_count=0, cached_content_token_count=0)
                return SimpleNamespace(candidates=[cand], usage_metadata=usage)

        # 1. PerMinute 429 does NOT burn Key #1
        client._key_clients[0] = SimpleNamespace(models=_FakeModels(0, "rpm_429"))
        client._client = client._key_clients[0]
        turn_in = ModelTurnInput(
            turn_index=1,
            system_instruction="sys",
            task_instruction="task",
            tool_profile=ToolProfile.GEOMETRIC_ONLY,
            messages=[{"role": "user", "text": "hi"}],
            images_jpeg_b64={},
            max_output_tokens=256,
        )
        with self.assertRaises(TransientModelError):
            client.generate_turn(turn_in)
        self.assertEqual(client.active_key_index, 0)
        self.assertEqual(len(client._contents), 0)

        # 2. PerDay 429 on Key #1 seamlessly advances to Key #2 without duplicating user_content
        client._key_clients[0] = SimpleNamespace(models=_FakeModels(0, "daily_429"))
        client._key_clients[1] = SimpleNamespace(models=_FakeModels(1, "ok"))
        client._client = client._key_clients[0]
        resp = client.generate_turn(turn_in)
        self.assertEqual(client.active_key_index, 1)
        self.assertEqual(calls, [0, 0, 1])
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertEqual(len(client._contents), 2)  # 1 user + 1 model

        # 3. Exhausting Key #2 with 402 prepayment depletion also fails over cleanly (and stops when none left)
        class _Fake402Models:
            def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
                err = RuntimeError("402 RESOURCE_EXHAUSTED Your prepayment credits are depleted.")
                setattr(err, "code", 402)
                raise err

        client3 = GeminiGenAIClient(api_keys=["fake-k1", "fake-k2"], min_request_interval_s=0.0)
        client3._key_clients[0] = SimpleNamespace(models=_Fake402Models())
        client3._key_clients[1] = SimpleNamespace(models=_FakeModels(1, "ok"))
        client3._client = client3._key_clients[0]
        resp3 = client3.generate_turn(turn_in)
        self.assertEqual(client3.active_key_index, 1)
        self.assertEqual(len(resp3.tool_calls), 1)

        client._key_clients[1] = SimpleNamespace(models=_FakeModels(1, "daily_429"))
        client._client = client._key_clients[1]
        with self.assertRaises(TransientModelError):
            client.generate_turn(turn_in)
        self.assertEqual(len(client._contents), 2)

    def test_openai_client_loopback_multiturn_pruning_fallback_and_wire_anti_leak(self) -> None:
        """Verify OpenAICompatibleModelClient over real loopback HTTP: schema, tool_call_id, <tool_call> fallback, pruning, anti-leak."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        # 1. Verify lowercase JSON Schema types for OpenAI tools
        oai_tools = build_openai_tool_declarations(ToolProfile.GEOMETRIC_ONLY)
        self.assertGreaterEqual(len(oai_tools), 5)
        schema_dump = json.dumps(oai_tools)
        for bad_upper in ('"OBJECT"', '"ARRAY"', '"STRING"', '"NUMBER"', '"INTEGER"', '"BOOLEAN"'):
            self.assertNotIn(bad_upper, schema_dump)

        recorded_payloads: list[dict[str, Any]] = []
        turn_counter = {"n": 0}

        class _MockOpenAIHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                recorded_payloads.append(body)
                turn_counter["n"] += 1
                n = turn_counter["n"]

                if n == 1:
                    # Native OpenAI tool_calls response
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_native_1",
                                            "type": "function",
                                            "function": {
                                                "name": "run_job",
                                                "arguments": json.dumps(
                                                    {
                                                        "purpose": "hover",
                                                        "steps": [
                                                            {"action": "move_pose", "x_mm": 210.0, "y_mm": 0.0, "z_mm": 75.0, "gripper_opening": 0.55}
                                                        ],
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 40},
                    }
                elif n == 2:
                    # Simulate transient 503 once -> client must roll back & let RuaAgentRunner retry cleanly
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":"overloaded"}')
                    return
                elif n == 3:
                    # Raw Hermes/Qwen <tool_call> text fallback
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": '<tool_call>{"name": "run_job", "arguments": {"purpose": "close", "steps": [{"action": "gripper", "gripper_opening": 0.2}]}}</tool_call>',
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 650, "completion_tokens": 35},
                    }
                else:
                    resp = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_finish_3",
                                            "type": "function",
                                            "function": {
                                                "name": "finish",
                                                "arguments": json.dumps({"outcome": "failed", "reason": "done"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 700,
                            "completion_tokens": 20,
                            "completion_tokens_details": {"reasoning_tokens": 11},
                            "prompt_tokens_details": {"cached_tokens": 120},
                        },
                    }

                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            oai_client = OpenAICompatibleModelClient(
                model="Qwen/Qwen3-VL-8B-Instruct",
                base_url=base_url,
                max_image_turns=1,
            )
            rep = evaluate_pick_suite(
                model_client=oai_client,
                episode_indices=[1],
                clean=True,
                use_http=True,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(rep["summary"]["model"], "Qwen/Qwen3-VL-8B-Instruct")
        self.assertEqual(rep["episodes"][0]["jobs_completed"], 2)
        self.assertEqual(rep["episodes"][0]["budget"]["transient_retries"], 1)
        self.assertEqual(rep["episodes"][0]["budget"]["total_thought_tokens"], 11)
        self.assertEqual(rep["episodes"][0]["budget"]["total_cached_input_tokens"], 120)
        # Verify wire payloads: 0 leaks, strict pre-send pruning <= 2*max_image_turns, and exact 503 rollback!
        self.assertEqual(len(recorded_payloads), 4)  # turn1 + 503 + turn2 retry + turn3
        self.assertEqual(
            len(recorded_payloads[2]["messages"]),
            len(recorded_payloads[1]["messages"]),
            "503 retry must roll back self._messages without duplicating tool/user turns!",
        )
        for p_idx, payload in enumerate(recorded_payloads):
            stripped = json.loads(json.dumps(payload))
            img_count = 0
            for m in stripped["messages"]:
                if isinstance(m.get("content"), list):
                    for part in m["content"]:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            img_count += 1
                            part["image_url"]["url"] = "<jpeg>"
            assert_no_privileged_leak(stripped, forbidden_values=("red_cube",))
            # Pre-send pruning strictly guarantees <= 2 * max_image_turns inline images on EVERY turn!
            self.assertLessEqual(
                img_count,
                2 * oai_client.max_image_turns,
                f"Payload {p_idx} sent {img_count} images > {2 * oai_client.max_image_turns}",
            )
        # Verify Turn 1 images were replaced with pruned marker by Turn 3
        self.assertIn("[earlier camera snapshots pruned]", json.dumps(recorded_payloads[-1]["messages"]))
        tool_msgs = [m for m in recorded_payloads[-1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_native_1")
        self.assertTrue(tool_msgs[1]["tool_call_id"].startswith("call_fb_"))

    def test_resume_checkpoint_skips_completed_and_rejects_mismatch(self) -> None:
        """Verify crash-safe --resume-file skips evaluated episodes, preserves run_id, and rejects mismatched profiles."""
        with tempfile.TemporaryDirectory(prefix="rua_resume_test_") as tmpdir:
            pick_ckpt = Path(tmpdir) / "pick_ckpt.json"

            # Phase 1: evaluate episode [0] only
            m1 = _ScriptedModelClient(
                [
                    ModelTurnResponse(
                        tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "p1"})],
                        input_tokens=150,
                        output_tokens=20,
                    )
                ]
            )
            rep1 = evaluate_pick_suite(
                model_client=m1,
                episode_indices=[0],
                clean=True,
                resume_file=pick_ckpt,
            )
            self.assertTrue(pick_ckpt.is_file())
            self.assertEqual(rep1["summary"]["evaluated_episodes"], 1)
            run_id_1 = rep1["summary"]["run_id"]

            # Phase 2: resume over [0, 1] -> episode 0 must NOT invoke model again!
            m2 = _ScriptedModelClient(
                [
                    ModelTurnResponse(
                        tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "p2"})],
                        input_tokens=160,
                        output_tokens=22,
                    )
                ]
            )
            rep2 = evaluate_pick_suite(
                model_client=m2,
                episode_indices=[0, 1],
                clean=True,
                resume_file=pick_ckpt,
            )
            self.assertEqual(rep2["summary"]["run_id"], run_id_1)
            self.assertTrue(rep2["summary"]["suite_complete"])
            self.assertEqual(rep2["summary"]["evaluated_episodes"], 2)
            self.assertEqual(len(m2.received_inputs), 1)  # Only ep=1 was run!

            # Phase 3: mismatched tool_profile / regime / model / corrupt checkpoint all raise ValueError
            with self.assertRaises(ValueError):
                evaluate_pick_suite(
                    model_client=m2,
                    episode_indices=[0, 1],
                    tool_profile=ToolProfile.HYBRID_ACT_SKILL,
                    clean=True,
                    resume_file=pick_ckpt,
                )
            with self.assertRaises(ValueError):
                evaluate_pick_suite(
                    model_client=m2,
                    episode_indices=[0, 1],
                    clean=False,
                    resume_file=pick_ckpt,
                )
            bad_ckpt = Path(tmpdir) / "corrupt.json"
            bad_ckpt.write_text("{truncated json", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_pick_suite(model_client=m2, episode_indices=[0], clean=True, resume_file=bad_ckpt)

            # Circuit breaker: 3 consecutive max_retries_exhausted halt remaining episodes cleanly (not physical_failure!)
            always_503 = _ScriptedModelClient([TransientModelError("503", "server down")])
            cb_rep = evaluate_pick_suite(
                model_client=always_503,
                episode_indices=[0, 1, 2, 3, 4],
                clean=True,
                stop_on_rate_limit=True,
            )
            self.assertFalse(cb_rep["summary"]["suite_complete"])
            self.assertEqual(cb_rep["summary"]["evaluated_episodes"], 3)
            self.assertEqual(cb_rep["summary"]["not_run_episodes"], 2)
            self.assertEqual(cb_rep["episodes"][0]["failure_reason"], "max_retries_exhausted")
            self.assertEqual(cb_rep["episodes"][3]["status"], "not_run")

            # Phase 4: sorting resume + split mismatch guard
            sort_ckpt = Path(tmpdir) / "sort_ckpt.json"
            ms1 = _ScriptedModelClient(
                [
                    ModelTurnResponse(
                        tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "s1"})],
                        input_tokens=150,
                        output_tokens=20,
                    )
                ]
            )
            evaluate_sorting_suite(
                model_client=ms1,
                split="dev",
                scene_indices=[0],
                clean=True,
                resume_file=sort_ckpt,
            )
            ms2 = _ScriptedModelClient(
                [
                    ModelTurnResponse(
                        tool_calls=[ModelToolCall(name="finish", args={"outcome": "failed", "reason": "s2"})],
                        input_tokens=150,
                        output_tokens=20,
                    )
                ]
            )
            srep2 = evaluate_sorting_suite(
                model_client=ms2,
                split="dev",
                scene_indices=[0, 1],
                clean=True,
                resume_file=sort_ckpt,
            )
            self.assertTrue(srep2["summary"]["suite_complete"])
            self.assertEqual(len(ms2.received_inputs), 1)
            with self.assertRaises(ValueError):
                evaluate_sorting_suite(
                    model_client=ms2,
                    split="eval",
                    scene_indices=[0, 1],
                    clean=True,
                    resume_file=sort_ckpt,
                )


class TestSortingFeedback(unittest.TestCase):
    def setUp(self):
        self.zone = SceneMarkModel(id="Z1", kind="zone", approx_color="green", table_xy_mm=(175., 0.),
                                   bbox_norm=(200., 300., 400., 500.), x_norm=400., y_norm=300., area_px=500)
        self.obj = self.zone.model_copy(update=dict(id="1", kind="object", table_xy_mm=(178., 2.)))
        self.obs = SimpleNamespace(obs_seq=1, som_obs_seq=1, cameras={}, workspace_bounds_mm={},
                                   scene_marks=[self.zone, self.obj],
                                   arm_state=SimpleNamespace(measured_joint_deg=dict(DEFAULT_HOME_DEG)))
        self.bg = np.full((240, 320, 3), 210, np.uint8)
        self.H = np.array([[.0005, 0, .075], [0, .0005, -.100], [0, 0, 1.]])

    def test_parallax_containment_and_scaled_calibration(self):
        before = self.bg.copy()
        before[68:133, 68:133] = (80, 220, 80)
        post = before.copy()
        post[70:130, 148:200] = (20, 20, 230)  # larger unrelated red change
        post[90:95, 90:95] = (20, 210, 20)
        pin = SimpleNamespace(centre_mm=(-125., 0., 500.), project=lambda xyz: (-400., 200.))
        def estimate():
            return estimate_placed_object_offset_mm(before, post, self.zone, self.H, pin, calib_size=(640, 480))
        self.assertIsNone(estimate())
        # A roof shifted away from the camera. The dark side reaches the base at u=80.
        post[90:111, 80:90] = (10, 110, 10)
        post[90:111, 90:132] = (20, 210, 20)
        est = estimate()
        self.assertTrue(est["margin_reliable"])
        np.testing.assert_allclose(est["obj_xy_mm"], [175., 0.], atol=1.2)
        self.assertLess(est["signed_overhang_mm"], -9.)
        self.assertFalse(est["overhang"])
        self.assertAlmostEqual(abs(est["grasp_world_axis_deg"]), 90.)
        post[:] = self.bg
        post[90:111, 105:140] = (20, 210, 20)
        fallback = estimate_placed_object_offset_mm(self.bg, post, self.zone, self.H, calib_size=(640, 480))
        self.assertFalse(fallback["margin_reliable"])
        self.assertTrue(fallback["overhang"])
        self.assertAlmostEqual(fallback["signed_overhang_mm"], 7.)

    def test_sorting_prompt_box_requires_visible_zone(self):
        backend = SimpleNamespace(empty_table_bgr=self.bg,
                                  get_calibration_projection=lambda: (self.H, object(), (640, 480)))
        with patch("rua_arm.perception.detect_scene_marks", return_value=[self.obj]) as detect:
            self.assertEqual(_sorting_prompt_box(backend, self.bg, 128, 72), (False, None))
            detect.return_value = [self.zone, self.obj]
            self.assertEqual(_sorting_prompt_box(backend, self.bg, 128, 72), (True, (93, 45, 163, 99)))
            self.assertEqual(_sorting_prompt_box(backend, self.bg, 0, 0), (True, None))

    def test_act_empty_exit_requires_zones_and_six_consecutive_ticks(self):
        import torch

        def rollout(has_zones, openings):
            tick = 0
            def advance(cmd, steps):
                nonlocal tick
                tick += steps

            def read():
                return {"joint_deg": dict(DEFAULT_HOME_DEG, gripper=openings[tick])}

            backend = SimpleNamespace(
                read_state=read, step_joints_safe=advance, calibration={}, table_z=lambda x, y: 0.,
                kin=SimpleNamespace(tcp=lambda q: [0., 0., .03 if tick == 1 else .06]),
                capture_snapshot=lambda cams: (read(), {"front": self.bg}, None),
            )
            policy = SimpleNamespace(reset=lambda: None)
            with (patch("eval_sim_policy.load_policy", return_value=(policy, None, lambda a: a)),
                  patch("eval_sim_policy._pop_cached_action", return_value=torch.zeros(6)),
                  patch("visual_prompt_bridge.EdgeSAMSegmenter"),
                  patch("visual_prompt_bridge.CrossViewVisualPromptBridge"),
                  patch("rua_arm.agent_loop._sorting_prompt_box", return_value=(has_zones, None))):
                skill = make_act_v3_skill_runner()
                step = ActPickSkillStep(y_norm=300., x_norm=400., max_steps=24)
                return skill(backend, step, lambda: False)

        self.assertEqual(rollout(False, [0.] * 25).steps_executed, 24)
        self.assertEqual(rollout(True, [0.] * 25).steps_executed, 7)
        transient = [0.] * 7 + [6.] + [0.] * 17
        self.assertEqual(rollout(True, transient).steps_executed, 13)
        held = rollout(True, [0.] * 7 + [25.] * 18)
        self.assertEqual(held.steps_executed, 18)
        self.assertIn('"held_verified": true', held.detail)

    def test_low_twist_place_and_short_axis_repick(self):
        checks = []
        def ik(xyz, q, roll, limits, **kwargs):
            return np.array([xyz[2], 0., 0., 0., roll]), 0., 0.
        def jaw(q):
            a = np.deg2rad(q[4] + 32.)
            return np.array([np.cos(a), np.sin(a)])
        def clear(q, start, end):
            checks.append((round(q[4]), round(q[0]*1000), end))
            return {"jaw": .01}
        backend = SimpleNamespace(kin=SimpleNamespace(ik=ik, jaw_axis_xy=jaw), floor_clearances_m=clear,
                                  table_z=lambda x, y: 0., table_xy_m_to_pixel_norm=lambda *a, **kw: (300., 400.))
        rt = SimpleNamespace(backend=backend, _jaw_offset_for_opening=lambda op, continuous: (op*.01, 0., 0.))
        som = _SomState(rt)
        self.obs.arm_state.measured_joint_deg.update(wrist_roll=51., gripper=26.)
        moves = som.place_steps(self.zone, self.obs)
        self.assertEqual([m.jaw_yaw_deg for m in moves[:2]], [58., 58.])
        self.assertIn((58, 75, 26.), checks)
        self.assertIn((58, 18, 55.), checks)
        backend.floor_clearances_m = lambda q, start, end: {"jaw": -.01 if q[4] > 0 and end == 55 else .01}
        self.assertEqual(som.place_steps(self.zone, self.obs)[0].jaw_yaw_deg, -32.)
        backend.floor_clearances_m = clear
        def limited_ik(xyz, q, roll, limits, **kwargs):
            q_next, _, _ = ik(xyz, q, roll, limits, **kwargs)
            return q_next, .007 if roll > 0 and xyz[2] > .07 else 0., 0.
        backend.kin.ik = limited_ik
        self.assertEqual(som.place_steps(self.zone, self.obs)[0].jaw_yaw_deg, -32.)
        retry = dict(xy_mm=(175., 0.), grasp_world_axis_deg=15.)
        steps = som.pick_steps(None, retry, self.obs, ToolProfile.HYBRID_ACT_SKILL)
        self.assertEqual([s.gripper_opening for s in steps[:2]], [.38, .38])
        self.assertEqual([s.jaw_yaw_deg for s in steps[:2]], [-17., -17.])
        self.assertIn((-17, 62, 38.), checks)
        self.assertIn((-17, 17, 38.), checks)
        self.assertEqual(steps[-1].dz_mm, 48.)

    def test_verified_zone_displacement_and_glare(self):
        self.obs.scene_marks.append(self.obj.model_copy(update=dict(id="2", approx_color="white")))
        som = _SomState(None, placed=["Z1"])
        def choices():
            return som.prepare(self.obs, "Sort", False, 2)[1]
        self.assertEqual(choices(), ["finish", "stop"])
        som.zone_ok["Z1"] = False
        self.assertEqual(choices(), ["pick 1", "stop"])
        som.zone_ok["Z1"] = True
        som.zone_verified_xy["Z1"] = (178., 2.)
        self.assertEqual(choices(), ["finish", "stop"])
        self.obj.table_xy_mm = (210., 2.)
        self.assertIn("pick 1", choices())

    def test_transport_drop_and_uncertain_home(self):
        rt = SimpleNamespace(last_commanded_gripper_pct=0.)
        som = _SomState(rt, grip="uncertain", last_pick_color="green")
        arm = self.obs.arm_state
        arm.gripper_opening, arm.perceived_tcp_mm = .12, (175., 0., 70.)
        som.resolve_grip(arm)
        self.assertEqual(som.grip, "empty")
        arm.measured_joint_deg["shoulder_pan"] = 20.
        som.resolve_grip(arm)
        self.assertEqual(som.grip, "held")
        rt.last_commanded_gripper_pct = 55.
        som.resolve_grip(arm)
        self.assertEqual(som.grip, "empty")
        receipts = [SimpleNamespace(action="move_pixel", achieved_gripper_opening=x) for x in (.04, .3)]
        with patch.object(som, "recenter") as recenter:
            self.assertIsNone(som.record_place(self.zone, receipts, self.bg, self.obs))
            recenter.assert_not_called()
        self.assertFalse(som.zone_ok["Z1"])
        self.assertNotIn("Z1", som.placed)

    def test_polar_bias_transfer_between_zones(self):
        som = _SomState(None, bias_obs=1)
        som.polar_bias[:] = (2., .04)
        self.assertTrue(np.allclose(som._place_bias((138.8353, 0.)), [2., 4.]))
        self.assertTrue(np.allclose(som._place_bias((38.8353, 150.)), [-6., 2.]))
        self.assertTrue(np.allclose(som._place_bias((38.8353, -400.)), [12., -2.]))

    def test_retry_budget_and_reverification(self):
        rt = SimpleNamespace(max_episode_steps=1200, episode_steps_executed=861,
                             get_calibration_projection=lambda: (self.H, None, (640, 480)),
                             get_last_raw_front_bgr=lambda: (1, self.bg))
        som = _SomState(rt, placed=["Z1"], zones={"Z1": self.zone})
        som.zones["Z2"] = self.zone.model_copy(update=dict(id="Z2", approx_color="blue"))
        self.obs.scene_marks.append(self.obj.model_copy(update=dict(id="2", approx_color="blue")))
        est = dict(detected=True, dx_mm=10., dy_mm=0., err_mm=10., signed_overhang_mm=1.,
                   obj_xy_mm=(185., 0.), obj_yx_norm=(300., 400.))
        with patch("rua_arm.perception.estimate_placed_object_offset_mm", return_value=est):
            self.assertIsNone(som.recenter(self.bg, self.obs, self.zone))
            self.assertFalse(som.zone_ok["Z1"])
            self.assertFalse(som.retried)
            self.obs.scene_marks.pop()
            rt.episode_steps_executed = 1050
            self.assertIsNotNone(som.recenter(self.bg, self.obs, self.zone))
            est["signed_overhang_mm"] = -1.
            self.assertIsNone(som.recenter(self.bg, self.obs, self.zone))
            self.assertTrue(som.zone_ok["Z1"])
            est["err_mm"] = 46.
            self.assertIsNone(som.recenter(self.bg, self.obs, self.zone))
            self.assertNotIn("Z1", som.placed)
            self.assertFalse(som.zone_ok["Z1"])

    def test_step4_review_fixes_m1_to_m6_and_guards(self):
        from kinematics import ARM_JOINTS, SO101Kinematics
        from rua_arm.agent_loop import SORTING_CONTROLLER_VERSION, _load_resume_checkpoint
        from rua_arm.runtime import ARM_LIMITS

        # M1: Cross-zone Polar recenter uses target-zone projected bias (not previous zone's Cartesian bias)
        z_red = self.zone.model_copy(update=dict(id="Z1", approx_color="red", table_xy_mm=(175., 105.)))
        z_green = self.zone.model_copy(update=dict(id="Z2", approx_color="green", table_xy_mm=(175., 0.)))
        rt_m1 = SimpleNamespace(
            max_episode_steps=1200,
            episode_steps_executed=200,
            get_calibration_projection=lambda: (self.H, None, (640, 480)),
            get_last_raw_front_bgr=lambda: (1, self.bg),
        )
        som_m1 = _SomState(rt_m1, zones={"Z1": z_red, "Z2": z_green})
        est_red = dict(detected=True, dx_mm=10., dy_mm=0., err_mm=10., signed_overhang_mm=-3.,
                       margin_reliable=True, obj_xy_mm=(185., 105.), obj_yx_norm=(300., 400.))
        est_green = dict(detected=True, dx_mm=10., dy_mm=0., err_mm=10., signed_overhang_mm=2.,
                         margin_reliable=True, obj_xy_mm=(185., 0.), obj_yx_norm=(300., 400.))
        with patch("rua_arm.perception.estimate_placed_object_offset_mm", side_effect=[est_red, est_green]):
            self.assertIsNone(som_m1.recenter(self.bg, self.obs, z_red))
            proj_before = som_m1._place_bias(z_green.table_xy_mm).copy()
            self.assertLess(proj_before[1], -1.5)  # rotated into green zone frame
            retry_g = som_m1.recenter(self.bg, self.obs, z_green)
        self.assertIsNotNone(retry_g)
        assert retry_g is not None
        expected_repick = np.array([185., 0.]) - np.clip(proj_before + 0.35 * np.array([10., 0.]), -8., 8.)
        expected_replace = np.array([175., 0.]) - np.clip(proj_before + 0.25 * np.array([10., 0.]), -8., 8.)
        np.testing.assert_allclose(retry_g["repick_xy"], expected_repick, atol=1e-6)
        np.testing.assert_allclose(retry_g["retry_place_xy"], expected_replace, atol=1e-6)
        # Zero-radius polar guard never divides by zero
        np.testing.assert_allclose(_SomState._polar_basis((38.8353, 0.)), np.eye(2))

        # M2: Real SO-101 IK _aligned_roll at near-base (150, 0) checks post-contact MoveRelative lift & avoids 422 roll
        kin = SO101Kinematics()
        with SO101SortingEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=3000) as env:
            backend = SimRobotBackend(env)
            rt_real = RuaRuntime(backend, tool_profile=ToolProfile.GEOMETRIC_ONLY)
            try:
                som_m2 = _SomState(rt_real)
                obs_m2 = SimpleNamespace(
                    obs_seq=1,
                    som_obs_seq=1,
                    workspace_bounds_mm=backend.workspace_bounds_mm(),
                    arm_state=SimpleNamespace(measured_joint_deg=dict(DEFAULT_HOME_DEG)),
                )
                roll = som_m2._aligned_roll((150.0, 0.0), obs_m2, repick=True, axis=0.0)
                # Verify chosen roll passes hover, contact, AND post-contact dz=48mm lift IK (no 422)
                off = rt_real._jaw_offset_for_opening(0.38, continuous=True)
                q0 = np.array([DEFAULT_HOME_DEG[j] for j in ARM_JOINTS], dtype=float)
                tz = backend.table_z(0.150, 0.0)
                qh, eh, th = kin.ik([0.150, 0.0, tz + 0.062], q0, roll, ARM_LIMITS, iters=30, jaw_offset_m=off)
                qc, ec, tc = kin.ik([0.150, 0.0, tz + 0.017], qh, roll, ARM_LIMITS, iters=30, jaw_offset_m=off)
                lift_xyz = kin.tcp(qc) + np.array([0.0, 0.0, 0.048], dtype=float)
                _, el, tl = kin.ik(lift_xyz, qc, float(np.clip(qc[4], -95.0, 95.0)), ARM_LIMITS, iters=30, point_down=True, jaw_offset_m=(0.0, 0.0, 0.0))
                self.assertLessEqual(max(eh, ec, el), 0.006)
                self.assertLessEqual(max(th, tc, tl), 30.0)
            finally:
                rt_real.close()

        # M3 + Minors: Occluded zone falls back to cached clean bounds; non-finite H and pinhole exceptions handled safely
        before_occ = self.bg.copy()
        before_occ[95:115, 95:115] = (80, 220, 80)  # tiny occluded 20x20 mm patch (< 1.35 * 32 mm)
        post_occ = before_occ.copy()
        post_occ[90:111, 80:90] = (10, 110, 10)
        post_occ[90:111, 90:132] = (20, 210, 20)
        pin_ok = SimpleNamespace(centre_mm=(-125., 0., 500.), project=lambda xyz: (-400., 200.))
        est_occ = estimate_placed_object_offset_mm(before_occ, post_occ, self.zone, self.H, pin_ok, calib_size=(640, 480))
        self.assertIsNotNone(est_occ)
        self.assertFalse(est_occ["margin_reliable"])  # occluded zone must NOT claim margin_reliable=True
        est_cached = estimate_placed_object_offset_mm(
            before_occ, post_occ, self.zone, self.H, pin_ok, calib_size=(640, 480),
            zone_bounds_mm=((143., -32.), (207., 32.)),
        )
        self.assertIsNotNone(est_cached)
        self.assertTrue(est_cached["margin_reliable"])
        H_nan = self.H.copy()
        H_nan[0, 0] = float("nan")
        self.assertIsNone(estimate_placed_object_offset_mm(before_occ, post_occ, self.zone, H_nan, pin_ok, calib_size=(640, 480)))
        pin_bad = SimpleNamespace(centre_mm=(-125., 0., 500.), project=lambda xyz: (_ for _ in ()).throw(RuntimeError("bad")))
        est_pin_bad = estimate_placed_object_offset_mm(before_occ, post_occ, self.zone, self.H, pin_bad, calib_size=(640, 480))
        self.assertIsNotNone(est_pin_bad)
        self.assertFalse(est_pin_bad["margin_reliable"])

        # M4: Missing zone color (red object present while only green zone seen & placed) must NOT prematurely finish;
        # verified object shifted by 13 mm (> 10 mm) becomes pickable again; white glare still excluded.
        red_obj = self.obj.model_copy(update=dict(id="3", approx_color="red", table_xy_mm=(240., 40.)))
        white_glare = self.obj.model_copy(update=dict(id="4", approx_color="white", table_xy_mm=(220., 130.)))
        som_m4 = _SomState(None, zones={"Z1": self.zone}, placed=["Z1"], zone_ok={"Z1": True}, zone_verified_xy={"Z1": (178., 2.)})
        obs_m4 = SimpleNamespace(
            obs_seq=2, som_obs_seq=2, cameras={}, workspace_bounds_mm={},
            scene_marks=[self.zone, self.obj, red_obj, white_glare],
            arm_state=SimpleNamespace(measured_joint_deg=dict(DEFAULT_HOME_DEG)),
        )
        _, ch_m4, _, _ = som_m4.prepare(obs_m4, "Sort all colored blocks.", False, 2)
        self.assertIn("pick 3", ch_m4)
        self.assertNotIn("pick 4", ch_m4)
        self.assertNotIn("finish", ch_m4)
        obs_m4_bumped = SimpleNamespace(
            obs_seq=3, som_obs_seq=3, cameras={}, workspace_bounds_mm={},
            scene_marks=[self.zone, self.obj.model_copy(update=dict(table_xy_mm=(191., 2.)))],
            arm_state=SimpleNamespace(measured_joint_deg=dict(DEFAULT_HOME_DEG)),
        )
        _, ch_bumped, _, _ = som_m4.prepare(obs_m4_bumped, "Sort all colored blocks.", False, 3)
        self.assertIn("pick 1", ch_bumped)

        # M5: Legacy hlv3 sorting checkpoint missing sorting_controller_version is rejected; pick_s4 remains accepted
        with tempfile.TemporaryDirectory() as td:
            legacy_sort = Path(td) / "legacy_sort.json"
            legacy_sort.write_text(json.dumps({
                "summary": {
                    "run_id": "old-sort", "task_type": "color_sorting", "tool_profile": "hybrid_act_skill",
                    "tool_mode": "high_level", "detector_version": DETECTOR_VERSION, "prompt_version": "high_som_v3",
                    "enable_place_retry": True, "regime": "S4_full_real", "split": "eval",
                },
                "episodes": [],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                _load_resume_checkpoint(
                    legacy_sort,
                    expected_task_type="color_sorting",
                    expected_tool_profile=ToolProfile.HYBRID_ACT_SKILL,
                    expected_tool_mode=ToolMode.HIGH_LEVEL,
                    expected_regime="S4_full_real",
                    expected_split="eval",
                )
            new_sort = Path(td) / "new_sort.json"
            new_sort.write_text(json.dumps({
                "summary": {
                    "run_id": "new-sort", "task_type": "color_sorting", "tool_profile": "hybrid_act_skill",
                    "tool_mode": "high_level", "detector_version": DETECTOR_VERSION, "prompt_version": "high_som_v3",
                    "sorting_controller_version": SORTING_CONTROLLER_VERSION,
                    "enable_place_retry": True, "regime": "S4_full_real", "split": "eval",
                },
                "episodes": [],
            }), encoding="utf-8")
            rid, _ = _load_resume_checkpoint(
                new_sort,
                expected_task_type="color_sorting",
                expected_tool_profile=ToolProfile.HYBRID_ACT_SKILL,
                expected_tool_mode=ToolMode.HIGH_LEVEL,
                expected_regime="S4_full_real",
                expected_split="eval",
            )
            self.assertEqual(rid, "new-sort")

        # M6: Mid-transport drop via move_pose and zero-landing visual check both clear placed & set zone_ok=False
        som_m6 = _SomState(rt_m1, zones={"Z1": self.zone}, placed=["Z1"], last_pick_color="green", last_pick_opening=0.22)
        pose_receipts = [
            SimpleNamespace(action="move_pose", achieved_gripper_opening=0.18),
            SimpleNamespace(action="move_pose", achieved_gripper_opening=0.055),
            SimpleNamespace(action="gripper", achieved_gripper_opening=0.55),
        ]
        self.assertIsNone(som_m6.record_place(self.zone, pose_receipts, self.bg, self.obs))
        self.assertFalse(som_m6.zone_ok["Z1"])
        self.assertNotIn("Z1", som_m6.placed)
        som_m6_vis = _SomState(rt_m1, zones={"Z1": self.zone}, placed=["Z1"], last_pick_color="green", last_pick_opening=0.22)
        ok_receipts = [SimpleNamespace(action="move_pixel", achieved_gripper_opening=0.11)]
        with patch("rua_arm.perception.estimate_placed_object_offset_mm", return_value=None):
            self.assertIsNone(som_m6_vis.record_place(self.zone, ok_receipts, self.bg, self.obs))
        self.assertFalse(som_m6_vis.zone_ok["Z1"])
        self.assertNotIn("Z1", som_m6_vis.placed)

        # Minor: overlapping object boxes fall back to point-only prompt
        obj_a = self.obj.model_copy(update=dict(id="1", bbox_norm=(200., 300., 400., 500.)))
        obj_b = self.obj.model_copy(update=dict(id="2", bbox_norm=(220., 320., 420., 520.)))
        backend_box = SimpleNamespace(empty_table_bgr=self.bg, get_calibration_projection=lambda: (self.H, object(), (640, 480)))
        with patch("rua_arm.perception.detect_scene_marks", return_value=[self.zone, obj_a, obj_b]):
            self.assertEqual(_sorting_prompt_box(backend_box, self.bg, 128, 72), (True, None))


class TestRuaV2SoMAndHighLevel(unittest.TestCase):
    def test_perception_contract_overlay_and_compact_obs(self) -> None:
        self.assertTrue(DETECTOR_VERSION)
        self.assertIn("rua_arm/perception.py", BUNDLE_EXPLICIT_FILES)
        img = np.full((240, 320, 3), 180, dtype=np.uint8)
        eye = np.eye(3, dtype=np.float64)
        self.assertEqual(detect_scene_marks(img, None, eye), [])
        self.assertEqual(detect_scene_marks(img, img, None), [])
        self.assertEqual(detect_scene_marks(img, np.zeros((100, 100, 3), dtype=np.uint8), eye), [])

        mark = SceneMarkModel(
            id="1",
            kind="object",
            y_norm=500.0,
            x_norm=400.0,
            bbox_norm=(450.0, 350.0, 550.0, 450.0),
            approx_color="red",
            area_px=120,
            area_mm2=600.0,
            table_xy_mm=(220.0, -15.0),
        )
        with self.assertRaises(ValidationError):
            SceneMarkModel(
                id="bad",
                kind="object",
                y_norm=float("nan"),
                x_norm=100.0,
                bbox_norm=(10.0, 10.0, 20.0, 20.0),
                area_px=10,
            )
        with self.assertRaises(ValidationError):
            SceneMarkModel(
                id="bad2",
                kind="zone",
                y_norm=100.0,
                x_norm=100.0,
                bbox_norm=(50.0, 10.0, 20.0, 20.0),
                area_px=10,
            )

        snap = img.copy()
        ov_same = render_som_overlay(img, [mark])
        self.assertTrue(np.array_equal(img, snap))
        self.assertEqual(ov_same.shape, (240, 320, 3))
        self.assertFalse(np.array_equal(ov_same, img))
        ov_up = render_som_overlay(img, [mark], output_size=(448, 336))
        self.assertEqual(ov_up.shape, (336, 448, 3))

        # Budget floor lowered for high_level max_tokens=16
        cfg = EpisodeBudgetConfig(max_output_tokens_per_request=16, max_total_output_tokens=64)
        self.assertEqual(cfg.max_output_tokens_per_request, 16)

    def test_runtime_raw_som_marks_and_projection_roundtrip(self) -> None:
        with SO101SimEnv(width=320, height=240, control_hz=20, seed=1000) as env:
            env.reset(seed=1000, target_object="red_cube", active_objects=["red_cube", "blue_cylinder"])
            backend = SimRobotBackend(env, max_episode_steps=100)
            self.assertIsNotNone(backend.empty_table_bgr)
            for h_m in (0.0, 0.016):
                for x_m, y_m in ((0.22, 0.0), (0.20, -0.05), (0.25, 0.04)):
                    yn, xn = backend.table_xy_m_to_pixel_norm(x_m, y_m, object_height_m=h_m)
                    rx, ry = backend.pixel_to_table_xy_m(yn, xn, object_height_m=h_m)
                    self.assertLess(float(np.hypot(rx - x_m, ry - y_m)) * 1000.0, 0.5)

            rt = RuaRuntime(backend)
            obs = rt.observe("current")
            self.assertEqual(obs.som_obs_seq, obs.obs_seq)
            self.assertGreaterEqual(len(obs.scene_marks), 2)
            assert_no_privileged_leak(obs.to_concise_model_dict(compact=True))
            assert_no_privileged_leak(obs.to_concise_model_dict(compact=False))
            self.assertNotIn("empty_table_bgr", json.dumps(obs.model_dump(mode="json")))
            seq, raw_bgr = rt.get_last_raw_front_bgr()
            self.assertEqual(seq, obs.obs_seq)
            self.assertIsNotNone(raw_bgr)
            self.assertEqual(raw_bgr.shape, (240, 320, 3))
            rt.close()

    def test_openai_qwen_content_empty_fallback_and_generate_choice(self) -> None:
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        # Fallback parser hardening: single_call + reject non-dict args
        raw_text = (
            '<tool_call>{"name": "observe", "arguments": [1, 2]}</tool_call>'
            '<tool_call>{"name": "observe", "arguments": {"source": "current"}}</tool_call>'
            '<tool_call>{"name": "finish", "arguments": {"outcome": "done"}}</tool_call>'
        )
        parsed = _parse_fallback_tool_calls(raw_text, single_call=True)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0][0], "observe")

        received: list[dict[str, Any]] = []
        replies: list[tuple[int, dict[str, Any]]] = [
            (
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "observe", "arguments": "{}"}}
                    ]}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                },
            ),
            (
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "done", "tool_calls": []}}],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 5},
                },
            ),
            (
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": '  "pick 1"  '}}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 2},
                },
            ),
            (
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "observe"}}],
                    "usage": {"prompt_tokens": 121, "completion_tokens": 1},
                },
            ),
            (400, {"error": {"message": "structured_outputs not supported"}}),
        ]

        class _H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                received.append(json.loads(self.rfile.read(length).decode("utf-8")))
                code, body = replies.pop(0)
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: Any) -> None:
                return

        srv = HTTPServer(("127.0.0.1", 0), _H)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            client = OpenAICompatibleModelClient(
                model="Qwen/Qwen3-VL-4B-Instruct",
                base_url=f"http://127.0.0.1:{srv.server_address[1]}/v1",
            )
            client.generate_turn(
                ModelTurnInput(
                    turn_index=1,
                    system_instruction="sys",
                    task_instruction="pick",
                    tool_profile=ToolProfile.GEOMETRIC_ONLY,
                    messages=[{"role": "user", "text": "hi"}],
                    images_jpeg_b64={},
                    max_output_tokens=64,
                    tool_declarations=build_openai_tool_declarations(ToolProfile.GEOMETRIC_ONLY),
                )
            )
            client.generate_turn(
                ModelTurnInput(
                    turn_index=2,
                    system_instruction="sys",
                    task_instruction="pick",
                    tool_profile=ToolProfile.GEOMETRIC_ONLY,
                    messages=[{"role": "tool_responses", "responses": [{"name": "observe", "response": {"ok": True}}]}],
                    images_jpeg_b64={},
                    max_output_tokens=64,
                    tool_declarations=build_openai_tool_declarations(ToolProfile.GEOMETRIC_ONLY),
                )
            )
            assistant_msgs = [m for m in received[1]["messages"] if m.get("role") == "assistant"]
            self.assertEqual(len(assistant_msgs), 1)
            self.assertEqual(assistant_msgs[0]["content"], "")

            ch1, u1 = client.generate_choice(
                system_instruction="pick one",
                prompt_text="Marks: 1:red",
                images_jpeg_b64={"front": "AAAA"},
                choices=["pick 1", "observe"],
            )
            self.assertEqual(ch1, "pick 1")
            self.assertEqual(u1.input_tokens, 120)
            self.assertEqual(received[2]["structured_outputs"], {"choice": ["pick 1", "observe"]})
            self.assertEqual(len(received[2]["messages"]), 2)

            ch2, _ = client.generate_choice(
                system_instruction="pick one",
                prompt_text="Marks: 1:red",
                images_jpeg_b64={"front": "AAAA"},
                choices=["pick 1", "observe"],
            )
            self.assertEqual(ch2, "observe")
            self.assertEqual(len(received[3]["messages"]), 2)  # stateless!

            with self.assertRaises(ModelApiError):
                client.generate_choice(
                    system_instruction="pick one",
                    prompt_text="Marks: 1:red",
                    images_jpeg_b64={},
                    choices=["pick 1", "observe"],
                )
        finally:
            srv.shutdown()
            srv.server_close()

    def test_high_level_metric_and_checkpoint_isolation(self) -> None:
        class _StopChoiceClient:
            model = "fake-choice"

            def generate_choice(self, **kwargs: Any) -> tuple[str, RequestUsageRecord]:
                return "stop", RequestUsageRecord(request_index=1, ok=True, input_tokens=100, output_tokens=1)

        with tempfile.TemporaryDirectory(prefix="rua_v2_ckpt_") as tmpdir:
            ckpt = Path(tmpdir) / "hl_pick.json"
            rep = evaluate_pick_suite(
                model_client=_StopChoiceClient(),  # type: ignore[arg-type]
                episode_indices=[0],
                base_seed=1000,
                tool_mode=ToolMode.HIGH_LEVEL,
                tool_profile=ToolProfile.GEOMETRIC_ONLY,
                clean=True,
                resume_file=ckpt,
            )
            self.assertTrue(rep["summary"]["som_high_level"])
            self.assertFalse(rep["summary"]["zero_shot_claim_valid"])
            self.assertEqual(rep["summary"]["tool_mode"], "high_level")
            self.assertEqual(rep["summary"]["base_seed"], 1000)

            with self.assertRaises(ValueError):
                evaluate_pick_suite(
                    model_client=_StopChoiceClient(),  # type: ignore[arg-type]
                    episode_indices=[0],
                    base_seed=1000,
                    tool_mode=ToolMode.LOW_LEVEL,
                    tool_profile=ToolProfile.GEOMETRIC_ONLY,
                    clean=True,
                    resume_file=ckpt,
                )
            with self.assertRaises(ValueError):
                evaluate_pick_suite(
                    model_client=_StopChoiceClient(),  # type: ignore[arg-type]
                    episode_indices=[0],
                    base_seed=2000,
                    tool_mode=ToolMode.HIGH_LEVEL,
                    tool_profile=ToolProfile.GEOMETRIC_ONLY,
                    clean=True,
                    resume_file=ckpt,
                )

    def test_som_state_lift_drop_bias_place_and_act_fallback(self) -> None:
        from rua_arm.protocol import JobRunRecord, StepReceipt

        som = _SomState(runtime=None)
        # 1. Gripper stopped_short=True, but subsequent move_relative dropped object -> opening=0.0 -> NOT held
        rec_drop = JobRunRecord(
            run_id="r-drop",
            request_id="req-drop",
            request_fingerprint="fp",
            purpose="pick retry",
            phase=JobRunPhase.COMPLETED,
            start_revision=1,
            end_revision=2,
            started_at_s=0.0,
            finished_at_s=1.0,
            step_receipts=[
                StepReceipt(
                    step_index=0,
                    action="gripper",
                    outcome=KnownCommandOutcome.STOPPED_SHORT,
                    steps_executed=14,
                    achieved_tcp_mm=[180.0, 100.0, 18.0],
                    achieved_gripper_opening=0.25,
                    stopped_short=True,
                ),
                StepReceipt(
                    step_index=1,
                    action="move_relative",
                    outcome=KnownCommandOutcome.COMPLETED,
                    steps_executed=9,
                    achieved_tcp_mm=[180.0, 100.0, 83.0],
                    achieved_gripper_opening=0.0,
                    stopped_short=False,
                ),
            ],
        )
        self.assertFalse(som.update("pick", rec_drop))
        self.assertEqual(som.grip, "empty")

        # 2. Repeat pick near a previously failed ACT site falls back to geometric MovePixelStep; retry_info uses geometric pick
        mark = SceneMarkModel(
            id="1",
            kind="object",
            y_norm=450.0,
            x_norm=520.0,
            bbox_norm=(420.0, 490.0, 480.0, 550.0),
            approx_color="red",
            area_px=180,
            area_mm2=1600.0,
            table_xy_mm=(240.0, 40.0),
        )

        class _FakeBackend:
            def table_xy_m_to_pixel_norm(self, x_m: float, y_m: float, object_height_m: float = 0.0) -> tuple[float, float]:
                return (round(x_m * 1000.0, 2), round(y_m * 1000.0 + 500.0, 2))

        class _FakeObs:
            obs_seq = 1
            cameras: dict[str, Any] = {}
            workspace_bounds_mm = {"x_mm": [120.0, 340.0], "y_mm": [-200.0, 200.0]}

        som.runtime = _FakeBackend()
        first_steps = som.pick_steps(mark, None, _FakeObs(), ToolProfile.HYBRID_ACT_SKILL)
        self.assertIsInstance(first_steps[0], ActPickSkillStep)
        self.assertTrue(som.last_pick_used_act)

        som.failed_act_xy.append((242.0, 38.0))
        fallback_steps = som.pick_steps(mark, None, _FakeObs(), ToolProfile.HYBRID_ACT_SKILL)
        self.assertIsInstance(fallback_steps[0], MovePixelStep)
        self.assertFalse(som.last_pick_used_act)

        retry_steps = som.pick_steps(None, {"yx_norm": (450.0, 520.0), "xy_mm": (180.0, 105.0)}, _FakeObs(), ToolProfile.HYBRID_ACT_SKILL)
        self.assertIsInstance(retry_steps[0], MovePixelStep)

        # 3. place_steps uses table-tilt-aware MovePixelStep(object_height_mm=0) with bias subtracted
        som.bias = np.array([10.0, -5.0])
        zone = SceneMarkModel(
            id="Z3",
            kind="zone",
            y_norm=380.0,
            x_norm=560.0,
            bbox_norm=(350.0, 530.0, 410.0, 590.0),
            approx_color="red",
            area_px=300,
            area_mm2=3900.0,
            table_xy_mm=(175.0, 105.0),
        )
        pl_steps = som.place_steps(zone, _FakeObs())
        self.assertIsInstance(pl_steps[0], MovePixelStep)
        self.assertEqual(pl_steps[0].object_height_mm, 0.0)
        self.assertAlmostEqual(pl_steps[0].y_norm, 165.0, places=2)  # 175 - 10
        self.assertAlmostEqual(pl_steps[0].x_norm, 610.0, places=2)  # (105 - (-5)) + 500

        # 4. Noise specks < 40 px are ignored by estimate_placed_object_offset_mm
        bg = np.full((240, 320, 3), 210, dtype=np.uint8)
        noisy = bg.copy()
        noisy[100:105, 100:105] = (20, 20, 220)  # 25 px < 40 px
        H = np.array([[0.001, 0.0, 0.075], [0.0, 0.001, 0.005], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.assertIsNone(estimate_placed_object_offset_mm(bg, noisy, zone, H))

        # 5. Radial IK-safe yaw: R < 186 mm (incl. Z2 near (180, -9)) rotates sideways (+/-90), while Z1/Z3 (R ~ 204 mm) stays at 0 deg
        self.assertEqual(som._choose_geom_yaw(None, (168.0, 0.0), _FakeObs(), 0), 90.0)
        self.assertEqual(som._choose_geom_yaw(None, (180.0, -9.0), _FakeObs(), 0), 90.0)
        self.assertEqual(som._choose_geom_yaw(None, (175.0, -105.0), _FakeObs(), 0), 0.0)
        self.assertEqual(som._choose_geom_yaw(None, (175.0, -105.0), _FakeObs(), 1), -90.0)

        # 6. Pure-RGB PCA grasp yaw detects elongated rectangle short-axis angle cleanly
        bar_img = np.full((240, 320, 3), 210, dtype=np.uint8)
        bar_img[110:124, 140:180] = (30, 210, 30)  # green horizontal bar (long along +X -> short axis along +Y -> ~90 deg)
        bar_mark = SceneMarkModel(
            id="1",
            kind="object",
            y_norm=117.0 * 1000.0 / 240.0,
            x_norm=160.0 * 1000.0 / 320.0,
            bbox_norm=(110.0 * 1000.0 / 240.0, 140.0 * 1000.0 / 320.0, 124.0 * 1000.0 / 240.0, 180.0 * 1000.0 / 320.0),
            approx_color="green",
            area_px=560,
            area_mm2=560.0,
            table_xy_mm=(235.0, 0.0),
        )
        H_bar = np.array([[0.001, 0.0, 0.075], [0.0, 0.001, -0.117], [0.0, 0.0, 1.0]], dtype=np.float64)
        est_yaw = estimate_mark_grasp_yaw_deg(bar_img, bar_mark, H_bar)
        self.assertIsNotNone(est_yaw)
        self.assertGreater(abs(float(est_yaw)), 75.0)

    def test_sorting_env_som_marks_and_zone_centers(self) -> None:
        """Regression test for CodeBuddy R4 M3: SO101SortingEnv SoM marks & 3 zone centers within 5 mm."""
        suite = load_and_verify_sorting_suite(DEFAULT_SORTING_SUITE_PATH)
        scene = suite["dev"][0]
        with SO101SortingEnv(
            perturbation=build_s4_perturbation(clean=False),
            width=320,
            height=240,
            control_hz=20,
            seed=3000,
        ) as env:
            env.reset_sorting(scene, home_deg=DEFAULT_HOME_DEG)
            backend = SimRobotBackend(env, max_episode_steps=200)
            rt = RuaRuntime(backend)
            try:
                rt.control(ControlCommandRequest(command="enable"))
                obs = rt.observe("current")
                self.assertEqual(obs.som_obs_seq, obs.obs_seq)
                obj_marks = [m for m in obs.scene_marks if m.kind == "object"]
                zone_marks = [m for m in obs.scene_marks if m.kind == "zone"]
                self.assertGreaterEqual(len(obj_marks), int(scene["num_objects"]))
                self.assertEqual(len(zone_marks), 3)
                self.assertEqual({z.approx_color for z in zone_marks}, {"red", "green", "blue"})
                for z in zone_marks:
                    self.assertIsNotNone(z.table_xy_mm)
                    assert z.table_xy_mm is not None
                    cx, cy = SORTING_ZONES[f"{z.approx_color}_zone"]["center_xy"]
                    err_mm = float(np.hypot(z.table_xy_mm[0] - cx * 1000.0, z.table_xy_mm[1] - cy * 1000.0))
                    self.assertLess(err_mm, 5.0, f"Zone {z.id} ({z.approx_color}) center error {err_mm:.2f} mm >= 5 mm")
                assert_no_privileged_leak(
                    obs.to_concise_model_dict(compact=True),
                    forbidden_values=tuple(str(o["name"]) for o in scene["objects"]),
                )
            finally:
                rt.close()

    def test_codebuddy_r4_invariants_m1_m2_m4_and_minors(self) -> None:
        """Regression tests for CodeBuddy R4 M1, M2, M4, m1, m3, m4."""
        def _make_obs(marks: list[SceneMarkModel], *, obs_seq: int = 1) -> Any:
            return SimpleNamespace(
                obs_seq=obs_seq,
                som_obs_seq=obs_seq,
                scene_marks=marks,
                cameras={},
                workspace_bounds_mm={"x_mm": [120.0, 340.0], "y_mm": [-200.0, 200.0]},
                arm_state=SimpleNamespace(measured_joint_deg=dict(DEFAULT_HOME_DEG)),
            )

        def _mk_zone(zid: str, color: str, xy: tuple[float, float]) -> SceneMarkModel:
            return SceneMarkModel(
                id=zid,
                kind="zone",
                y_norm=380.0,
                x_norm=500.0,
                bbox_norm=(350.0, 470.0, 410.0, 530.0),
                approx_color=color,  # type: ignore[arg-type]
                area_px=300,
                area_mm2=3600.0,
                table_xy_mm=xy,
            )

        def _mk_obj(oid: str, color: str, xy: tuple[float, float]) -> SceneMarkModel:
            return SceneMarkModel(
                id=oid,
                kind="object",
                y_norm=450.0,
                x_norm=520.0,
                bbox_norm=(420.0, 490.0, 480.0, 550.0),
                approx_color=color,  # type: ignore[arg-type]
                area_px=180,
                area_mm2=900.0,
                table_xy_mm=xy,
            )

        # M4: default job_wait_timeout_s raised to 120.0s for slow CPU ACT picks
        self.assertEqual(RuaAgentRunner(model_client=_ScriptedModelClient([])).job_wait_timeout_s, 120.0)

        # M1: uncertain grip only allows observe/stop (no rehome or jaw-opening actions)
        som = _SomState(runtime=None, grip="uncertain")
        _, choices_unc, _, _ = som.prepare(
            _make_obs([_mk_obj("1", "red", (230.0, 0.0)), _mk_zone("Z1", "red", (175.0, 105.0))]),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=2,
        )
        self.assertEqual(choices_unc, ["observe", "stop"])

        # m3: color/proximity-stable zone caching avoids duplicating colors when a zone appears late
        som_z = _SomState(runtime=None)
        som_z.prepare(
            _make_obs([_mk_zone("Z1", "green", (175.0, 0.0)), _mk_zone("Z2", "red", (175.0, 105.0))]),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=1,
        )
        som_z.prepare(
            _make_obs([
                _mk_zone("Z1", "blue", (175.0, -105.0)),
                _mk_zone("Z2", "green", (175.0, 0.0)),
                _mk_zone("Z3", "red", (175.0, 105.0)),
            ], obs_seq=2),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=2,
        )
        self.assertEqual(len(som_z.zones), 3)
        self.assertEqual({z.approx_color for z in som_z.zones.values()}, {"green", "red", "blue"})
        self.assertEqual(som_z.zones["Z1"].approx_color, "green")
        self.assertEqual(som_z.zones["Z2"].approx_color, "red")
        self.assertEqual(som_z.zones["Z3"].approx_color, "blue")
        self.assertEqual(som_z.zones["Z3"].id, "Z3")

        # m4 + high_som_v3: cleanly centered same-color object on a placed zone is excluded from pick choices;
        # off-center or wrong-color remains pickable; untouched spawn objects are prioritized before near-zone objects;
        # no observe/premature finish while unsorted objects remain; finish appears when all objects are sorted;
        # held state exposes zero-GT held_color without observe trap.
        som_z.placed.append("Z2")  # Z2 is red at (175, 105)
        _, choices_m4, _, prompt_m4 = som_z.prepare(
            _make_obs([
                _mk_obj("1", "red", (180.0, 102.0)),    # <= 16 mm & matching color -> filtered out
                _mk_obj("2", "red", (195.0, 105.0)),    # 20 mm off-center (near Z2 < 35 mm) -> pickable, lower priority
                _mk_obj("3", "blue", (176.0, 106.0)),   # wrong color on red zone -> pickable, lower priority
                _mk_obj("4", "green", (245.0, 10.0)),   # untouched spawn object -> highest pick priority
            ], obs_seq=3),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=3,
        )
        self.assertNotIn("pick 1", choices_m4)
        self.assertEqual(choices_m4[0], "pick 4")
        self.assertIn("pick 2", choices_m4)
        self.assertIn("pick 3", choices_m4)
        self.assertNotIn("observe", choices_m4)
        self.assertNotIn("finish", choices_m4)
        self.assertIn("Unsorted objects:", prompt_m4)

        _, choices_done, _, prompt_done = som_z.prepare(
            _make_obs([_mk_obj("1", "red", (180.0, 102.0))], obs_seq=4),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=4,
        )
        self.assertEqual(choices_done, ["finish", "stop"])
        self.assertIn("All objects are sorted", prompt_done)

        som_z.grip = "held"
        som_z.held_color = "blue"
        _, choices_held, _, prompt_held = som_z.prepare(
            _make_obs([], obs_seq=5),
            "Sort objects into matching color zones.",
            annotate=False,
            turn=5,
        )
        self.assertNotIn("observe", choices_held)
        self.assertIn("place Z3", choices_held)
        self.assertIn("held_color=blue", prompt_held)
        self.assertIn("matching blue_zone", prompt_held)

        # M2: direct recenter() sign/magnitude, one-shot retry_place_xy (0.25 gain), one-shot latch,
        # subsequent-placement 0.35 gain + >20 mm rim-grasp outlier guard, and >30 mm first-placement outlier guard.
        H = np.array([[0.001, 0.0, 0.075], [0.0, 0.001, 0.005], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Pixel (u=100, v=100) maps to (x=0.175 m, y=0.105 m) = (175, 105) mm
        bg = np.full((240, 320, 3), 210, dtype=np.uint8)
        after_mod = bg.copy()
        # Center object at u=110 (x=185 mm, dx=+10 mm), v=92 (y=97 mm, dy=-8 mm); 46x16 footprint reaching the right edge
        after_mod[84:100, 87:133] = (20, 20, 220)

        class _FakeRecenterRuntime:
            def __init__(self, frame_bgr: np.ndarray) -> None:
                self.frame_bgr = frame_bgr
                self.episode_steps_executed = 100
                self.max_episode_steps = 1200

            def get_calibration_projection(self) -> tuple[np.ndarray, Any, tuple[int, int]]:
                return H, None, (320, 240)

            def get_last_raw_front_bgr(self) -> tuple[int, np.ndarray]:
                return 5, self.frame_bgr

        fake_rt = _FakeRecenterRuntime(after_mod)
        som_rc = _SomState(runtime=fake_rt)
        z_red = _mk_zone("Z3", "red", (175.0, 105.0))
        obs_rc = _make_obs([], obs_seq=5)
        retry1 = som_rc.recenter(bg, obs_rc, z_red)
        self.assertIsNotNone(retry1)
        assert retry1 is not None
        self.assertIn("Z3", som_rc.retried)
        self.assertEqual(som_rc.bias_obs, 1)
        self.assertAlmostEqual(float(som_rc.bias[0]), 0.55 * 10.0, delta=0.8)
        self.assertAlmostEqual(float(som_rc.bias[1]), 0.55 * (-8.0), delta=0.8)
        np.testing.assert_allclose(som_rc._place_bias(z_red.table_xy_mm), som_rc.bias)
        self.assertIsNotNone(retry1.get("retry_place_xy"))
        rx, ry = retry1["retry_place_xy"]
        self.assertAlmostEqual(rx, 175.0 - 0.25 * 10.0, delta=0.8)
        self.assertAlmostEqual(ry, 105.0 - 0.25 * (-8.0), delta=0.8)
        np.testing.assert_allclose(retry1["repick_xy"], [175 + .65*9.5, 105 - .65*8.5])
        self.assertFalse(som_rc.zone_ok["Z3"])
        # One-shot latch blocks second retry for the same zone
        self.assertIsNone(som_rc.recenter(bg, obs_rc, z_red))

        # Subsequent placement >20 mm rim-grasp outlier (dx=+25 mm) does NOT overwrite calibrated bias
        after_rim = bg.copy()
        after_rim[92:108, 117:133] = (20, 20, 220)  # u=125 -> dx=+25 mm
        fake_rt.frame_bgr = after_rim
        som_rc.retried.clear()
        saved_bias = som_rc.bias.copy()
        retry_rim = som_rc.recenter(bg, obs_rc, z_red)
        self.assertIsNotNone(retry_rim)
        self.assertTrue(np.allclose(som_rc.bias, saved_bias))

        # First-placement outlier bounce (dx=+38 mm, err > 30 mm) still retries pick/place but does NOT corrupt bias
        after_far = bg.copy()
        after_far[92:108, 130:146] = (20, 20, 220)  # u=138 -> dx=+38 mm, v=100 -> dy=0 mm
        fake_rt.frame_bgr = after_far
        som_rc.retried.clear()
        som_rc.bias[:] = 0.0
        som_rc.bias_obs = 0
        retry_far = som_rc.recenter(bg, obs_rc, z_red)
        self.assertIsNotNone(retry_far)
        self.assertTrue(np.allclose(som_rc.bias, [0.0, 0.0]))

        # m1: leak guard violation terminates single episode cleanly instead of crashing whole suite
        with SO101SimEnv(perturbation=build_s4_perturbation(clean=True), width=320, height=240, control_hz=20, seed=107) as env:
            env.reset(seed=107, target_object="red_cube", active_objects=["red_cube"], home_deg=DEFAULT_HOME_DEG)
            backend = SimRobotBackend(env)
            rt = RuaRuntime(backend)
            try:
                runner = RuaAgentRunner(model_client=_ScriptedModelClient([]), strict_whitelist_check=True)
                res_leak = runner.run_episode(
                    task_instruction="Pick up the red_cube right now.",
                    robot_client=rt,
                    forbidden_leak_sentinels=("red_cube",),
                )
                self.assertEqual(res_leak.termination_reason, "leak_guard_violation")
                self.assertIn("red_cube", res_leak.error or "")
            finally:
                rt.close()

    def test_high_level_end_to_end_scripted_generate_choice_sort(self) -> None:
        """End-to-end RUA v2 high_level + generate_choice + HTTP server pick -> place -> finish sorting test."""
        scene = {
            "seed": 3000,
            "objects": [
                {"name": "red_cube", "color": "red", "target_zone": "red_zone", "x": 0.240, "y": 0.0, "yaw_deg": 0.0}
            ],
        }

        class _ScriptedChoiceClient:
            model = "scripted-choice"

            def __init__(self) -> None:
                self.calls = 0

            def generate_choice(
                self,
                *,
                system_instruction: str,
                prompt_text: str,
                images_jpeg_b64: dict[str, str],
                choices: list[str],
                max_tokens: int = 16,
                temperature: float = 0.0,
            ) -> tuple[str, RequestUsageRecord]:
                self.calls += 1
                usage = RequestUsageRecord(request_index=self.calls, ok=True, input_tokens=240, output_tokens=3)
                place_opts = [c for c in choices if c.startswith("place ")]
                if place_opts:
                    # Pick the red zone ID parsed directly from the whitelisted Marks line (zero GT)
                    for tok in prompt_text.split():
                        if tok.endswith(":red_zone"):
                            zid = tok.split(":")[0]
                            if f"place {zid}" in place_opts:
                                return f"place {zid}", usage
                    return place_opts[0], usage
                pick_opts = [c for c in choices if c.startswith("pick ")]
                if pick_opts and "placed=-" in prompt_text:
                    return pick_opts[0], usage
                if "finish" in choices:
                    return "finish", usage
                return choices[0], usage

        with SO101SortingEnv(
            perturbation=build_s4_perturbation(clean=True),
            width=320,
            height=240,
            control_hz=20,
            seed=3000,
        ) as env:
            env.reset_sorting(scene, home_deg=DEFAULT_HOME_DEG)
            backend = SimRobotBackend(env, max_episode_steps=400)
            rt = RuaRuntime(backend, tool_profile=ToolProfile.GEOMETRIC_ONLY)
            with RuaHttpServer(rt, host="127.0.0.1", port=0) as srv:
                http_client = RuaHttpClient(srv.base_url, timeout_s=90.0)
                choice_client = _ScriptedChoiceClient()
                runner = RuaAgentRunner(
                    model_client=choice_client,  # type: ignore[arg-type]
                    tool_profile=ToolProfile.GEOMETRIC_ONLY,
                    tool_mode=ToolMode.HIGH_LEVEL,
                    raw_runtime=rt,
                    job_wait_timeout_s=60.0,
                )
                res = runner.run_episode(
                    task_instruction="Sort all colored objects into their matching color zones.",
                    robot_client=http_client,
                    forbidden_leak_sentinels=("red_cube",),
                )
                # Hold 12 ticks (0.6 s @ 20 Hz) to prove 0.5 s sorting stability
                ev = None
                hold_pose = backend.read_state()["joint_deg"]
                for _ in range(12):
                    backend.step_joints_safe(hold_pose, steps=1)
                    ev = env.evaluate_sorting_step()
            rt.close()

        self.assertEqual(res.termination_reason, "model_finish")
        self.assertEqual(res.tool_rejections, 0)
        self.assertGreaterEqual(res.jobs_completed, 2)
        self.assertEqual(choice_client.calls, 3)  # pick -> place -> finish
        assert ev is not None
        self.assertTrue(ev["scene_success"], f"Expected high_level HTTP sort success, got {ev}")


class TestStage4RealBackend(unittest.TestCase):
    """Offline mock hardware tests for Stage 4 RealRobotBackend, real-desk SoM, and safety invariants."""

    @staticmethod
    def _make_synthetic_table_calib() -> dict[str, Any]:
        # Simple linear top-down 640x480 homography: u in [0..640] -> y in [+0.24..-0.24], v in [0..480] -> x in [0.40..0.04]
        H_640 = np.array(
            [
                [0.0, -0.00075, 0.40],
                [-0.00075, 0.0, 0.24],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return {
            "H": H_640,
            "image_size": [640, 480],
            "plane_abc": [0.0, 0.0, 0.0],
            "table_z": 0.0,
        }

    @staticmethod
    def _make_wood_desk_pair(calib_640: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        import cv2
        from run_real_act import _scale_table_calib

        calib_320 = _scale_table_calib(calib_640, 320, 240)
        H_320 = np.asarray(calib_320["H"], dtype=np.float64)
        # Warm light wood desk (BGR) with gentle grain + parked white PLA arm in upper strip
        rng = np.random.default_rng(42)
        bg = np.full((240, 320, 3), (145, 178, 208), dtype=np.int16)
        grain = rng.integers(-3, 4, size=(240, 320, 1))
        bg = np.clip(bg + grain, 0, 255).astype(np.uint8)
        # White PLA arm resting at Home in foreground/bottom-center
        cv2.rectangle(bg, (135, 175), (185, 239), (242, 244, 246), -1)

        # Live frame with +6 global auto-exposure drift (tests exposure invariance)
        fg = np.clip(bg.astype(np.int16) + 6, 0, 255).astype(np.uint8)
        # 1) Purple bottle at u=90, v=110 -> x=235 mm, y=+105 mm
        cv2.circle(fg, (90, 110), 13, (185, 45, 145), -1)
        # 2) White earbuds case at u=160, v=115 -> x=227.5 mm, y=0 mm
        cv2.rectangle(fg, (147, 102), (173, 128), (248, 248, 248), -1)
        # 3) Dark black cube at u=230, v=110 -> x=235 mm, y=-105 mm
        cv2.rectangle(fg, (219, 99), (241, 121), (22, 24, 26), -1)
        # Soft cast shadow (-14 luma, zero chroma) -> MUST be rejected
        fg[140:162, 110:136] = np.clip(fg[140:162, 110:136].astype(np.int16) - 14, 0, 255).astype(np.uint8)
        # Out-of-workspace bright red block (v=10 -> x=385 mm > 345 mm) -> MUST be rejected
        cv2.rectangle(fg, (150, 4), (174, 22), (25, 25, 220), -1)
        return bg, fg, H_320

    def test_detect_real_scene_marks_wood_desk_and_white_arm(self) -> None:
        from rua_arm.real_backend import detect_real_scene_marks

        calib = self._make_synthetic_table_calib()
        bg, fg, H_320 = self._make_wood_desk_pair(calib)
        marks = detect_real_scene_marks(fg, bg, H_320, None, calib_size=(320, 240))
        self.assertEqual([m.id for m in marks], ["1", "2", "3"])
        self.assertEqual([m.approx_color for m in marks], ["purple", "white", "black"])
        for m in marks:
            self.assertEqual(m.kind, "object")
            self.assertIsNotNone(m.table_xy_mm)
            assert m.table_xy_mm is not None
            self.assertTrue(130.0 <= m.table_xy_mm[0] <= 345.0)
            self.assertTrue(-185.0 <= m.table_xy_mm[1] <= 185.0)

    def test_real_backend_safety_sync_wrist_shift_and_floor_guard(self) -> None:
        import cv2
        from kinematics import SO101Kinematics
        from rua_arm.real_backend import RealRobotBackend
        from sim_env import ALL_JOINTS

        events: list[str] = []

        class _MockBus:
            def __init__(self) -> None:
                self._present = {j: 2048 for j in ALL_JOINTS}
                self._goal = dict(self._present)

            def sync_read(self, reg: str, normalize: bool = False) -> dict[str, int]:
                return dict(self._present if reg == "Present_Position" else self._goal)

            def sync_write(self, reg: str, vals: dict[str, int], normalize: bool = False) -> None:
                events.append(f"write:{reg}")
                if reg == "Goal_Position":
                    self._goal = dict(vals)

            def enable_torque(self) -> None:
                events.append("enable_torque")

            def disable_torque(self) -> None:
                events.append("disable_torque")

        class _MockArm:
            def __init__(self) -> None:
                self.kin = SO101Kinematics()
                self.cfg = {"gripper_empty_pct": 1.1, "grasp_empty_margin_pct": 3.5}
                self._limits = {
                    "shoulder_pan": (-100.0, 100.0),
                    "shoulder_lift": (-95.0, 95.0),
                    "elbow_flex": (-92.0, 92.0),
                    "wrist_flex": (-92.0, 92.0),
                    "wrist_roll": (-95.0, 95.0),
                    "gripper": (0.0, 100.0),
                }
                self._robot = SimpleNamespace(bus=_MockBus())
                self.pose = dict(DEFAULT_HOME_DEG)
                self.sent: list[dict[str, float]] = []

            def _clamp(self, joint: str, val: float) -> float:
                lo, hi = self._limits[joint]
                return float(min(max(float(val), lo), hi))

            def _read_pose(self) -> dict[str, float]:
                return dict(self.pose)

            def _send(self, cmd: dict[str, float]) -> None:
                self.sent.append(dict(cmd))
                self.pose = dict(cmd)

            def _read_gripper_load(self) -> float:
                return 120.0

            def classify_grasp(self, aperture_pct: float, load: float | None = None, *, goal_pct: float = 0.0) -> dict[str, Any]:
                thresh = max(1.1, float(goal_pct)) + 3.5
                return {"held": float(aperture_pct) > thresh, "aperture_pct": round(float(aperture_pct), 1)}

            def table_z(self, xy: Any) -> float:
                return 0.0

            def _floor_clearances(self, q_arm: np.ndarray, start_pct: float, end_pct: float) -> dict[str, float]:
                f = self.kin.frames(q_arm)
                c = {
                    "fixed jaw": float(f["gripper_frame_joint"][2, 3] - 0.002),
                    "wrist_flex": float(f["wrist_flex"][2, 3] - 0.015),
                    "elbow_flex": float(f["elbow_flex"][2, 3] - 0.020),
                }
                local_n = f["wrist_roll"][:3, :3].T @ np.array([0.0, 0.0, 1.0])
                c["moving jaw"] = c["fixed jaw"] + float(self.kin.jaw_arc_min(local_n, start_pct, end_pct, 115.0))
                return c

        wrist_640 = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.circle(wrist_640, (200, 200), 12, (0, 255, 0), -1)  # at 320x240 -> (100, 100)
        front_640 = np.full((480, 640, 3), 120, dtype=np.uint8)

        class _MockRig:
            def read(self, name: str, max_age_s: float = 1.0) -> Any:
                return SimpleNamespace(image=front_640 if name == "front" else wrist_640)

        arm = _MockArm()
        calib = self._make_synthetic_table_calib()
        sleeps: list[float] = []
        backend = RealRobotBackend(
            arm,
            _MockRig(),
            table_calib=calib,
            wrist_shift=(14.0, 12.0),
            speed_scale=0.5,
            max_step_deg=4.5,
            powered=False,
            clock_fn=lambda: 100.0,
            sleep_fn=sleeps.append,
        )

        # Disabled backend refuses motion
        with self.assertRaises(RuntimeError):
            backend.step_joints_safe(dict(DEFAULT_HOME_DEG), steps=1)

        # Enabling power MUST sync Goal_Position BEFORE enable_torque
        backend.set_powered(True)
        self.assertEqual(events, ["write:Goal_Position", "enable_torque"])

        # Wrist alignment shift (+14, +12) shifts marker center from (100, 100) -> (114, 112)
        _, frames, _ = backend.capture_snapshot(("front", "wrist"))
        self.assertEqual(frames["front"].shape, (240, 320, 3))
        self.assertEqual(frames["wrist"].shape, (240, 320, 3))
        ys, xs = np.nonzero(frames["wrist"][:, :, 1] > 200)
        self.assertAlmostEqual(float(xs.mean()), 114.0, delta=1.5)
        self.assertAlmostEqual(float(ys.mean()), 112.0, delta=1.5)

        # Slew-limit check: +40 deg jump in one tick is clamped to +4.5 deg
        jump = dict(DEFAULT_HOME_DEG)
        jump["shoulder_pan"] = 40.0
        backend.step_joints_safe(jump, steps=1)
        self.assertAlmostEqual(arm.sent[-1]["shoulder_pan"], 4.5, places=3)
        self.assertEqual(len(sleeps), 1)
        self.assertAlmostEqual(sleeps[0], 0.10, places=3)  # 0.5x of 20 Hz = 10 Hz

        # Firm-pinch assist pulls gripper to 0% when obstructed above commanded opening
        arm.pose["gripper"] = 25.0
        filtered = backend.filter_skill_action({**arm.pose, "gripper": 10.0})
        self.assertLess(filtered["gripper"], arm.pose["gripper"])

        # Real-robot grasp check verifies 4.2 cm lift (matching real purple bottle runs)
        held_ok, target_ticks = backend.is_grasp_held(
            has_descended=True, z_above_m=0.042, grip_meas=28.0, grip_cmd=0.0, step_i=70
        )
        self.assertTrue(held_ok)
        self.assertEqual(target_ticks, 6)

        # Disabling power drops torque
        backend.set_powered(False)
        self.assertEqual(events[-1], "disable_torque")

    def test_real_backend_high_level_agent_loop_and_skill_hooks(self) -> None:
        import cv2
        import torch
        from kinematics import ARM_JOINTS, SO101Kinematics
        from rua_arm.real_backend import FixedMarkChoiceClient, RealRobotBackend

        calib = self._make_synthetic_table_calib()
        bg_320, fg_320, _ = self._make_wood_desk_pair(calib)
        fg_640 = cv2.resize(fg_320, (640, 480), interpolation=cv2.INTER_NEAREST)
        wrist_640 = np.full((480, 640, 3), 80, dtype=np.uint8)

        class _MockArm:
            def __init__(self) -> None:
                self.kin = SO101Kinematics()
                self._limits = {j: (-100.0, 100.0) for j in ARM_JOINTS}
                self._limits["gripper"] = (0.0, 100.0)
                self._robot = None
                self.pose = dict(DEFAULT_HOME_DEG)

            def _clamp(self, joint: str, val: float) -> float:
                lo, hi = self._limits[joint]
                return float(min(max(float(val), lo), hi))

            def _read_pose(self) -> dict[str, float]:
                return dict(self.pose)

            def _send(self, cmd: dict[str, float]) -> None:
                self.pose = dict(cmd)

            def _read_gripper_load(self) -> float:
                return 100.0

            def classify_grasp(self, aperture_pct: float, load: float | None = None, *, goal_pct: float = 0.0) -> dict[str, Any]:
                return {"held": float(aperture_pct) > max(1.0, float(goal_pct)) + 3.5}

            def table_z(self, xy: Any) -> float:
                return 0.0

            def _floor_clearances(self, q_arm: np.ndarray, start_pct: float, end_pct: float) -> dict[str, float]:
                return {"fixed jaw": 0.05, "wrist_flex": 0.08, "elbow_flex": 0.10, "moving jaw": 0.05}

        class _MockRig:
            def read(self, name: str, max_age_s: float = 1.0) -> Any:
                return SimpleNamespace(image=fg_640 if name == "front" else wrist_640)

        arm = _MockArm()
        replan_pauses: list[float] = []
        backend = RealRobotBackend(
            arm,
            _MockRig(),
            table_calib=calib,
            empty_table_bgr=bg_320,
            speed_scale=1.0,
            replan_settle_s=0.18,
            powered=True,
            clock_fn=lambda: 0.0,
            sleep_fn=replan_pauses.append,
        )

        # Verify real-hardware hooks inside make_act_v3_skill_runner stop after 6 held ticks at 4.2 cm
        tick = 0

        def _fake_tcp(q: np.ndarray) -> np.ndarray:
            return np.array([0.22, 0.0, 0.025 if tick <= 3 else 0.042], dtype=float)

        arm.kin.tcp = _fake_tcp  # type: ignore[method-assign]
        orig_step = backend.step_joints_safe

        def _counting_step(cmd: dict[str, float], steps: int = 1) -> int:
            nonlocal tick
            tick += steps
            arm.pose = {**cmd, "gripper": 28.0 if tick >= 60 else 12.0}
            return orig_step(arm.pose, steps=steps)

        backend.step_joints_safe = _counting_step  # type: ignore[method-assign]
        policy = SimpleNamespace(reset=lambda: None)
        with (
            patch("eval_sim_policy.load_policy", return_value=(policy, None, lambda a: a)),
            patch("eval_sim_policy._pop_cached_action", return_value=torch.zeros(6)),
            patch("visual_prompt_bridge.EdgeSAMSegmenter"),
            patch("visual_prompt_bridge.CrossViewVisualPromptBridge"),
        ):
            skill = make_act_v3_skill_runner()
            rt = RuaRuntime(backend, tool_profile=ToolProfile.HYBRID_ACT_SKILL, act_skill_runner=skill)
            try:
                runner = RuaAgentRunner(
                    model_client=FixedMarkChoiceClient(target_mark_id="1"),  # type: ignore[arg-type]
                    tool_profile=ToolProfile.HYBRID_ACT_SKILL,
                    tool_mode=ToolMode.HIGH_LEVEL,
                    raw_runtime=rt,
                    allow_recovery=False,
                )
                res = runner.run_episode(
                    task_instruction="Pick up the purple bottle.",
                    robot_client=rt,
                )
            finally:
                rt.close()

        self.assertEqual(res.termination_reason, "model_finish")
        self.assertEqual(res.turns, 2)  # Turn 1: pick 1 -> Turn 2: finish
        self.assertEqual(res.jobs_completed, 1)
        self.assertEqual(res.act_skill_invocations, 1)
        self.assertEqual(res.tool_rejections, 0)
        # 55 pre-check steps + 6 held ticks = 61 policy steps (stops early before 180!)
        self.assertEqual(tick, 61)


if __name__ == "__main__":
    unittest.main()
