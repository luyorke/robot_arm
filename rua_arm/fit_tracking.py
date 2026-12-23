"""Offline identification for the three unloaded P=24 Home/hover/return traces.

Run from the repository with python -m rua_arm.fit_tracking logs/real_telemetry/*_air_*.jsonl
The estimated servo response is for simulation only. Never sends hardware commands.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from kinematics import ARM_JOINTS
from sim_env import SO101SimEnv, gripper_pct_to_rad


@dataclass
class Trace:
    region: str
    cmd: np.ndarray
    measured: np.ndarray
    dt: np.ndarray
    gravity: np.ndarray
    hover: np.ndarray


def load_trace(path: Path, env: SO101SimEnv) -> Trace:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) < 3:
        raise ValueError(f"{path}: empty or truncated run")
    region = rows[0]["region"]
    for i, row in enumerate(rows, 1):
        if (row["step"] != i or row["region"] != region or row["mode"] != "unloaded_air"
                or row["arm_p"] != 24 or row["safe_cmd_deg"]["gripper"] != 12
                or row["z_lifted"] or row["grip_sync_held"]):
            raise ValueError(f"{path}: unexpected motion or missing sample at step {i}")

    def joints(key: str) -> np.ndarray:
        return np.array([[r[key][j] for j in ARM_JOINTS] for r in rows], dtype=float)

    # Hardware samples pose before writing the current command. Last command has no response.
    cmd, measured = joints("safe_cmd_deg"), joints("pose_deg")
    dt = np.diff([r["t_s"] for r in rows])
    if (not all(np.isfinite(x).all() for x in (cmd, measured, dt)) or np.any(dt <= 0)
            or np.any(cmd[:, 4] != 0) or not np.allclose(cmd[0], cmd[-1])
            or np.max(abs(measured[-1] - cmd[-1])) > 2.5):
        raise ValueError(f"{path}: invalid timing, roll motion or incomplete return")
    # These trajectories dwell at maximum shoulder lift. Exclude the first half of the dwell.
    dwell = np.flatnonzero(cmd[:, 1] == cmd[:, 1].max())
    if len(dwell) < 20 or np.any(np.diff(dwell) != 1) or not np.allclose(cmd[dwell], cmd[dwell[0]]):
        raise ValueError(f"{path}: missing distinct stationary hover")

    # Evaluate gravity at commanded angles only, with zero velocity and no payload.
    qpos = [env._jnt_qpos[j] for j in ARM_JOINTS]
    dof = [env._jnt_dof[j] for j in ARM_JOINTS]
    scratch = mujoco.MjData(env.model)
    scratch.qpos[env._jnt_qpos["gripper"]] = gripper_pct_to_rad(12.)
    gravity = np.empty_like(cmd[:-1])
    for i, target in enumerate(cmd[:-1]):
        scratch.qpos[qpos] = np.radians(target)
        mujoco.mj_forward(env.model, scratch)
        gravity[i] = -scratch.qfrc_bias[dof]
    return Trace(region, cmd[:-1], measured, dt, gravity, dwell[-11:-1])


def servo_step(previous, target, gravity, dt, compliance, deadband, tau):
    """First-order response outside a static friction band. Angles in degrees, time in s."""
    error = target + compliance * gravity - previous
    travel = error - np.clip(error, -deadband, deadband)
    return previous - np.expm1(-dt / tau) * travel


def fit(traces: list[Trace]) -> np.ndarray:
    # Coarse to fine bounded search. Each candidate rolls forward with no measured-state resets.
    # Pan has no gravitational moment. Wrist roll and gripper were stationary, so remain unfitted.
    params = []
    for j in range(4):
        lo, hi = np.array([0., 0., .005]), np.array([0. if j == 0 else 10., 2., .185])
        center, radius = (lo + hi) / 2, (hi - lo) / 2
        for _ in range(4):
            axes = [np.linspace(a, b, 9) if a < b else [a]
                    for a, b in zip(np.maximum(lo, center - radius), np.minimum(hi, center + radius))]
            candidates = np.array(np.meshgrid(*axes)).reshape(3, -1)
            cost = np.zeros(candidates.shape[1])
            for tr in traces:
                state = tr.measured[0, j]
                for u, g, dt, y in zip(tr.cmd[:, j], tr.gravity[:, j], tr.dt, tr.measured[1:, j]):
                    state = servo_step(state, u, g, dt, *candidates)
                    cost += np.hypot(.3, state - y)  # robust to outliers, transition at 0.3 deg
            center = candidates[:, cost.argmin()]
            radius /= 3
        params.append(center)
    return np.array(params)


def replay(env: SO101SimEnv, tr: Trace, params: np.ndarray | None, *, queued: bool = False) -> np.ndarray:
    """Replay logged intervals in the same unloaded scene, scoring FK against encoder FK."""
    env.reset(seed=0, active_objects=[], target_object="red_cube")
    qpos = [env._jnt_qpos[j] for j in ARM_JOINTS]
    dof = [env._jnt_dof[j] for j in ARM_JOINTS]
    state = tr.measured[0].copy()
    env.data.qpos[qpos] = np.radians(state)
    env.data.qvel[dof] = 0.
    if not queued:
        # The baseline appends then pops a queue of length 1 even at control_delay_steps=0.
        env._delay_queue.clear()
    errors = []
    for i, (target, g, dt) in enumerate(zip(tr.cmd, tr.gravity, tr.dt)):
        if params is None:
            state = target
        else:
            state[:4] = servo_step(state[:4], target[:4], g[:4], dt, *params.T)
        env._substeps = max(1, round(dt / env._sim_dt))
        env.step_joints(dict(zip(ARM_JOINTS, state), gripper=12.))
        predicted = env.kin.tcp(np.degrees(env.data.qpos[qpos]))
        errors.append((predicted - env.kin.tcp(tr.measured[i + 1])) * 1000)
    return np.array(errors)


def metrics(errors: np.ndarray) -> dict[str, float]:
    distances = np.linalg.norm(errors, axis=1)
    return {"rmse_mm": round(float(np.sqrt(np.mean(distances**2))), 3),
            "p95_mm": round(float(np.percentile(distances, 95)), 3)}


def evaluate(paths: list[Path]) -> dict:
    with SO101SimEnv(control_hz=15) as env:
        traces = [load_trace(path, env) for path in paths]
        if len(traces) != 3 or {t.region for t in traces} != {"left", "center", "right"}:
            raise ValueError("Expected one right, center and left unloaded run each")
        results = {}
        errors = {"baseline": [], "no_queue": [], "fitted": []}
        for tr in traces:
            params = fit([t for t in traces if t is not tr])
            for key in errors:
                errors[key].append(replay(env, tr, params if key == "fitted" else None,
                                          queued=key == "baseline"))
            delta = [env.kin.tcp(tr.measured[i + 1]) - env.kin.tcp(tr.cmd[i]) for i in tr.hover]
            results[tr.region] = {
                "samples": len(tr.dt), "hz": round(float(1 / tr.dt.mean()), 2),
                "hover_measured_minus_goal_mm": (np.mean(delta, axis=0) * 1000).round(2).tolist(),
                **{k: metrics(v[-1]) for k, v in errors.items()},
            }
        return {
            "scope": "unloaded P24 air motion only, fixed gripper and wrist roll",
            "sources": [p.name for p in paths],
            "leave_one_trajectory_out": results,
            "pooled": {k: metrics(np.concatenate(v)) for k, v in errors.items()},
            "columns": ["compliance_deg_per_Nm", "deadband_deg", "tau_s"],
            "fit_all": dict(zip(ARM_JOINTS[:4], fit(traces).round(6).tolist())),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs=3)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.traces), indent=2, allow_nan=False))
