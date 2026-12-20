"""Typed-job protocol contracts, observation whitelist, and budget tracking for rua_arm.

Pure Python + Pydantic v2 schemas (zero simulator or cloud-SDK imports) adopting
Hebbian RUA's control-model invariants:
- Typed jobs (MovePose, MovePixel, Gripper, Rehome, opt-in ActPickSkill)
- Server-owned JobRun lifecycle (preparing -> dispatch_intent -> running -> terminal)
- request_id idempotency with canonical payload fingerprinting
- Monotonic revision + expected_revision fencing
- Distinct stop (hold torque) vs disable (torque off) semantics
- Strict observation whitelist & recursive anti-leakage verification
- Per-episode request / token / retry / wall-clock budget enforcement
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from enum import Enum
from typing import Annotated, Any, Literal, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ArmMode(str, Enum):
    DISABLED = "disabled"
    HOLDING = "holding"
    MOVING = "moving"
    FAULTED = "faulted"


class JobRunPhase(str, Enum):
    PREPARING = "preparing"
    DISPATCH_INTENT = "dispatch_intent"
    RUNNING = "running"
    STOPPING = "stopping"
    CANCELING = "canceling"
    COMPLETED = "completed"
    CANCELED = "canceled"
    STOPPED = "stopped"

    @property
    def is_terminal(self) -> bool:
        return self in (JobRunPhase.COMPLETED, JobRunPhase.CANCELED, JobRunPhase.STOPPED)


class RejectionReason(str, Enum):
    ARM_BUSY = "arm_busy"
    NOT_ENABLED = "not_enabled"
    STALE_REVISION = "stale_revision"
    UNREACHABLE = "unreachable"
    FLOOR_VIOLATION = "floor_violation"
    INVALID_TARGET = "invalid_target"
    IDEMPOTENCY_CONFLICT = "idempotency_conflict"
    POLICY_DISABLED = "policy_disabled"
    MALFORMED = "malformed"


class KnownCommandOutcome(str, Enum):
    COMPLETED = "completed"
    STOPPED = "stopped"
    STOPPED_SHORT = "stopped_short"
    CANCELED = "canceled"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


class ToolProfile(str, Enum):
    GEOMETRIC_ONLY = "geometric_only"
    HYBRID_ACT_SKILL = "hybrid_act_skill"


class ToolMode(str, Enum):
    LOW_LEVEL = "low_level"
    HIGH_LEVEL = "high_level"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require_finite(value: float, name: str) -> float:
    f = float(value)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return f


# ---------------------------------------------------------------------------
# Typed Job Steps (model-facing units: mm, deg, normalized 0..1 gripper, 0..1000 px)
# ---------------------------------------------------------------------------


class MovePoseStep(BaseModel):
    """Move TCP (or open-jaw capture center) to a 3D base-frame Cartesian pose in mm."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["move_pose"] = "move_pose"
    x_mm: float = Field(ge=60.0, le=380.0, description="Forward X in SO-101 base frame (mm)")
    y_mm: float = Field(ge=-260.0, le=260.0, description="Left +Y in SO-101 base frame (mm)")
    z_mm: float = Field(ge=0.0, le=320.0, description="Up +Z in SO-101 base frame (mm)")
    jaw_yaw_deg: float = Field(default=0.0, ge=-95.0, le=95.0, description="Cable-safe wrist_roll deg")
    approach: Literal["down", "any"] = "down"
    gripper_opening: float | None = Field(default=None, ge=0.0, le=1.0)
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)
    waypoints_mm: list[tuple[float, float, float]] = Field(default_factory=list, max_length=8)

    @field_validator("x_mm", "y_mm", "z_mm", "jaw_yaw_deg", "speed_scale")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)

    @field_validator("gripper_opening")
    @classmethod
    def _check_optional_finite(cls, v: float | None) -> float | None:
        return None if v is None else _require_finite(v, "gripper_opening")

    @field_validator("waypoints_mm")
    @classmethod
    def _check_waypoints(cls, pts: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        out: list[tuple[float, float, float]] = []
        for idx, pt in enumerate(pts):
            out.append(
                (
                    _require_finite(pt[0], f"waypoints_mm[{idx}][0]"),
                    _require_finite(pt[1], f"waypoints_mm[{idx}][1]"),
                    _require_finite(pt[2], f"waypoints_mm[{idx}][2]"),
                )
            )
        return out


class MovePixelStep(BaseModel):
    """Project a normalized front-camera [y_norm, x_norm] (0..1000) pixel to calibrated table 3D."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["move_pixel"] = "move_pixel"
    y_norm: float = Field(ge=0.0, le=1000.0, description="Vertical pixel coordinate normalized 0..1000")
    x_norm: float = Field(ge=0.0, le=1000.0, description="Horizontal pixel coordinate normalized 0..1000")
    z_above_table_mm: float = Field(ge=4.0, le=260.0, description="Target height above calibrated table (mm)")
    object_height_mm: float = Field(default=25.0, ge=0.0, le=120.0, description="Height for parallax ray intersection (mm)")
    jaw_yaw_deg: float = Field(default=0.0, ge=-95.0, le=95.0)
    gripper_opening: float | None = Field(default=None, ge=0.0, le=1.0)
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)

    @field_validator("y_norm", "x_norm", "z_above_table_mm", "object_height_mm", "jaw_yaw_deg", "speed_scale")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)

    @field_validator("gripper_opening")
    @classmethod
    def _check_optional_finite(cls, v: float | None) -> float | None:
        return None if v is None else _require_finite(v, "gripper_opening")


class MoveRelativeStep(BaseModel):
    """Relative Cartesian/yaw delta from current TCP pose (keeps grip locked; zero mid_x jump on vertical lifts)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["move_relative"] = "move_relative"
    dx_mm: float = Field(default=0.0, ge=-150.0, le=150.0, description="Delta +X forward in base frame (mm)")
    dy_mm: float = Field(default=0.0, ge=-150.0, le=150.0, description="Delta +Y left in base frame (mm)")
    dz_mm: float = Field(default=0.0, ge=-150.0, le=150.0, description="Delta +Z up in base frame (mm)")
    dyaw_deg: float = Field(default=0.0, ge=-95.0, le=95.0, description="Delta wrist_roll (deg, clamped to [-95, 95])")
    approach: Literal["down", "any"] = "down"
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)

    @field_validator("dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "speed_scale")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)

    @model_validator(mode="after")
    def _check_nonzero_delta(self) -> "MoveRelativeStep":
        if (
            abs(self.dx_mm) < 1e-6
            and abs(self.dy_mm) < 1e-6
            and abs(self.dz_mm) < 1e-6
            and abs(self.dyaw_deg) < 1e-6
        ):
            raise ValueError(
                "move_relative requires at least one non-zero delta (dx_mm, dy_mm, dz_mm, or dyaw_deg)."
            )
        return self


class GripperStep(BaseModel):
    """Actuate only the gripper to normalized opening [0.0=closed, 1.0=open]."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["gripper"] = "gripper"
    gripper_opening: float = Field(ge=0.0, le=1.0)
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)

    @field_validator("gripper_opening", "speed_scale")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)


class RehomeStep(BaseModel):
    """Return to calibrated Home pose (optionally keeping gripper closed when carrying)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["rehome"] = "rehome"
    open_gripper: bool = True
    speed_scale: float = Field(default=1.0, ge=0.1, le=1.0)

    @field_validator("speed_scale")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)


class ActPickSkillStep(BaseModel):
    """Optional ACT v3 closed-loop pick skill (strictly disabled in geometric_only profile)."""

    model_config = ConfigDict(extra="forbid")

    action: Literal["act_pick_skill"] = "act_pick_skill"
    y_norm: float = Field(ge=0.0, le=1000.0)
    x_norm: float = Field(ge=0.0, le=1000.0)
    max_steps: int = Field(default=160, ge=16, le=200)

    @field_validator("y_norm", "x_norm")
    @classmethod
    def _check_finite(cls, v: float, info: Any) -> float:
        return _require_finite(v, info.field_name)


JobStep = Annotated[
    Union[MovePoseStep, MovePixelStep, MoveRelativeStep, GripperStep, RehomeStep, ActPickSkillStep],
    Field(discriminator="action"),
]


# ---------------------------------------------------------------------------
# Requests, Previews, Receipts, and Durable JobRun Records
# ---------------------------------------------------------------------------


class SubmitJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(min_length=1, max_length=128)
    purpose: str = Field(min_length=1, max_length=512)
    steps: list[JobStep] = Field(min_length=1, max_length=16)
    expected_revision: int | None = Field(default=None, ge=0)
    obs_seq: int | None = Field(default=None, ge=0)
    capture_cameras: list[Literal["front", "wrist"]] = Field(default_factory=lambda: ["front", "wrist"])

    @field_validator("request_id", "purpose")
    @classmethod
    def _non_blank(cls, v: str, info: Any) -> str:
        s = v.strip()
        if not s:
            raise ValueError(f"{info.field_name} must not be blank")
        return s

    def canonical_fingerprint(self) -> str:
        payload = {
            "purpose": self.purpose,
            "expected_revision": self.expected_revision,
            "obs_seq": self.obs_seq,
            "steps": [step.model_dump(mode="json") for step in self.steps],
            "capture_cameras": list(self.capture_cameras),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class ControlCommandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: Literal["enable", "disable", "stop", "clear_fault"]
    reason: str = Field(default="", max_length=256)


class PoseQuery(BaseModel):
    """Query IK reachability and floor clearance without actuating motors."""

    model_config = ConfigDict(extra="forbid")

    # Either Cartesian (x_mm, y_mm, z_mm) OR front-camera pixel (y_norm, x_norm, z_above_table_mm)
    x_mm: float | None = Field(default=None, ge=60.0, le=380.0)
    y_mm: float | None = Field(default=None, ge=-260.0, le=260.0)
    z_mm: float | None = Field(default=None, ge=0.0, le=320.0)
    y_norm: float | None = Field(default=None, ge=0.0, le=1000.0)
    x_norm: float | None = Field(default=None, ge=0.0, le=1000.0)
    z_above_table_mm: float | None = Field(default=None, ge=0.0, le=260.0)
    object_height_mm: float = Field(default=25.0, ge=0.0, le=120.0)
    jaw_yaw_deg: float = Field(default=0.0, ge=-95.0, le=95.0)
    approach: Literal["down", "any"] = "down"
    gripper_opening: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _exactly_one_mode(self) -> "PoseQuery":
        has_xyz = all(v is not None for v in (self.x_mm, self.y_mm, self.z_mm))
        any_xyz = any(v is not None for v in (self.x_mm, self.y_mm, self.z_mm))
        has_px = all(v is not None for v in (self.y_norm, self.x_norm, self.z_above_table_mm))
        any_px = any(v is not None for v in (self.y_norm, self.x_norm, self.z_above_table_mm))
        if has_xyz == has_px or (any_xyz and not has_xyz) or (any_px and not has_px):
            raise ValueError(
                "PoseQuery requires either complete (x_mm, y_mm, z_mm) OR complete (y_norm, x_norm, z_above_table_mm)"
            )
        return self


class PosePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    poses: list[PoseQuery] = Field(min_length=1, max_length=16)


class PosePreviewResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reachable: bool
    pos_err_mm: float | None = None
    tilt_from_down_deg: float | None = None
    min_floor_clearance_mm: float | None = None
    resolved_xyz_mm: list[float] | None = None
    rejection_reason: RejectionReason | None = None
    advice: str = ""


class StepReceipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int
    action: str
    outcome: KnownCommandOutcome
    steps_executed: int
    achieved_tcp_mm: list[float]
    achieved_gripper_opening: float
    stopped_short: bool = False
    detail: str = ""


class JobRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    request_id: str
    request_fingerprint: str
    purpose: str
    phase: JobRunPhase
    expected_revision: int | None = None
    obs_seq: int | None = None
    start_revision: int
    end_revision: int | None = None
    rejection_reason: RejectionReason | None = None
    step_receipts: list[StepReceipt] = Field(default_factory=list)
    error: str | None = None
    started_at_s: float
    finished_at_s: float | None = None
    captured_cameras: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict Whitelisted Observation Contract & Anti-Leakage Verification
# ---------------------------------------------------------------------------


FORBIDDEN_PRIVILEGED_KEYS: frozenset[str] = frozenset(
    {
        "true_joint_deg",
        "true_tcp_xyz",
        "target_object",
        "active_objects",
        "front_mask",
        "wrist_mask",
        "object_poses",
        "gt_success",
        "zone_assignments",
        "ground_truth",
        "privileged",
        "lift_cm",
        "jaw_contacts",
        "dist_to_tcp_cm",
        "obj_xyz_cm",
    }
)

ALLOWED_ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


class CameraFrameMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Literal["front", "wrist"]
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    captured_at_s: float
    jpeg_base64: str = Field(min_length=1)


class WhitelistedArmState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: ArmMode
    revision: int = Field(ge=0)
    sim_time_s: float
    measured_joint_deg: dict[str, float]
    gripper_opening: float = Field(ge=0.0, le=1.0)
    perceived_tcp_mm: list[float] = Field(min_length=3, max_length=3)
    tilt_from_down_deg: float
    table_calibrated: bool
    active_run_id: str | None = None


class SceneMarkModel(BaseModel):
    """Non-privileged Set-of-Mark candidate derived strictly from raw RGB + empty-table calibration."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=16)
    kind: Literal["object", "zone"]
    y_norm: float = Field(ge=0.0, le=1000.0)
    x_norm: float = Field(ge=0.0, le=1000.0)
    bbox_norm: tuple[float, float, float, float]
    approx_color: str = Field(default="unknown", max_length=32)
    area_px: int = Field(ge=1)
    area_mm2: float = Field(default=0.0, ge=0.0)
    table_xy_mm: tuple[float, float] | None = None

    @field_validator("y_norm", "x_norm", "area_mm2")
    @classmethod
    def _check_finite_scalar(cls, v: float) -> float:
        return _require_finite(v, "scene_mark_scalar")

    @field_validator("bbox_norm")
    @classmethod
    def _check_bbox(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        ymin, xmin, ymax, xmax = (_require_finite(x, "bbox_norm") for x in v)
        if not (0.0 <= ymin <= ymax <= 1000.0 and 0.0 <= xmin <= xmax <= 1000.0):
            raise ValueError(f"bbox_norm must be ordered inside [0, 1000], got {v!r}")
        return (ymin, xmin, ymax, xmax)

    @field_validator("table_xy_mm")
    @classmethod
    def _check_table_xy(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is None:
            return None
        return (_require_finite(v[0], "table_x_mm"), _require_finite(v[1], "table_y_mm"))


class WhitelistedObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    obs_seq: int = Field(ge=0)
    revision: int = Field(ge=0)
    source: Literal["current", "last_job_run"] = "current"
    arm_state: WhitelistedArmState
    cameras: dict[Literal["front", "wrist"], CameraFrameMeta] = Field(default_factory=dict)
    workspace_bounds_mm: dict[str, list[float]] = Field(default_factory=dict)
    last_job_summary: dict[str, Any] | None = None
    scene_marks: list[SceneMarkModel] = Field(default_factory=list)
    som_obs_seq: int | None = None

    def to_concise_model_dict(self, *, compact: bool = False) -> dict[str, Any]:
        """Serialize compact mm/deg model-facing view (images sent separately as binary/image parts)."""
        marks_out = [
            {
                "id": m.id,
                "kind": m.kind,
                "color": m.approx_color,
                "yx": [round(m.y_norm, 1), round(m.x_norm, 1)],
                "area_px": m.area_px,
            }
            for m in self.scene_marks
        ]
        if compact:
            return {
                "obs_seq": self.obs_seq,
                "rev": self.revision,
                "mode": self.arm_state.mode.value,
                "grip": round(float(self.arm_state.gripper_opening), 2),
                "tcp_mm": [round(float(v), 1) for v in self.arm_state.perceived_tcp_mm],
                "marks": marks_out,
                "som_obs_seq": self.som_obs_seq,
            }
        out: dict[str, Any] = {
            "obs_seq": self.obs_seq,
            "revision": self.revision,
            "source": self.source,
            "arm_state": {
                "mode": self.arm_state.mode.value,
                "sim_time_s": round(self.arm_state.sim_time_s, 3),
                "measured_joint_deg": {
                    k: round(float(v), 2) for k, v in self.arm_state.measured_joint_deg.items()
                },
                "gripper_opening": round(float(self.arm_state.gripper_opening), 3),
                "perceived_tcp_mm": [round(float(v), 1) for v in self.arm_state.perceived_tcp_mm],
                "tilt_from_down_deg": round(float(self.arm_state.tilt_from_down_deg), 1),
                "table_calibrated": bool(self.arm_state.table_calibrated),
                "active_run_id": self.arm_state.active_run_id,
            },
            "cameras": {
                cam: {
                    "width": meta.width,
                    "height": meta.height,
                    "captured_at_s": round(meta.captured_at_s, 3),
                }
                for cam, meta in self.cameras.items()
            },
            "workspace_bounds_mm": self.workspace_bounds_mm,
            "last_job_summary": self.last_job_summary,
        }
        if marks_out:
            out["scene_marks"] = marks_out
            out["som_obs_seq"] = self.som_obs_seq
        return out


def sanitize_observation(
    *,
    raw_obs: dict[str, Any],
    obs_seq: int,
    revision: int,
    mode: ArmMode,
    perceived_tcp_mm: Sequence[float],
    tilt_from_down_deg: float,
    table_calibrated: bool,
    active_run_id: str | None,
    cameras: dict[Literal["front", "wrist"], CameraFrameMeta],
    workspace_bounds_mm: dict[str, list[float]],
    source: Literal["current", "last_job_run"] = "current",
    last_job_summary: dict[str, Any] | None = None,
    scene_marks: Sequence[SceneMarkModel | dict[str, Any]] = (),
    som_obs_seq: int | None = None,
) -> WhitelistedObservation:
    """Build a strictly whitelisted observation; all extra/privileged keys in raw_obs are ignored."""
    raw_joints = raw_obs.get("joint_deg")
    if not isinstance(raw_joints, dict):
        raise ValueError("raw_obs missing whitelisted dict 'joint_deg'")

    measured_joints: dict[str, float] = {}
    for joint in ALLOWED_ARM_JOINTS:
        if joint not in raw_joints:
            raise ValueError(f"raw_obs['joint_deg'] missing joint {joint!r}")
        measured_joints[joint] = _require_finite(raw_joints[joint], f"joint_deg[{joint}]")

    gripper_opening = max(0.0, min(1.0, measured_joints["gripper"] / 100.0))
    sim_time_s = _require_finite(raw_obs.get("sim_time_s", 0.0), "sim_time_s")
    tcp_mm = [_require_finite(v, f"perceived_tcp_mm[{i}]") for i, v in enumerate(perceived_tcp_mm)]
    if len(tcp_mm) != 3:
        raise ValueError("perceived_tcp_mm must have length 3")

    safe_summary: dict[str, Any] | None = None
    if last_job_summary is not None:
        safe_summary = {
            k: v
            for k, v in last_job_summary.items()
            if k not in FORBIDDEN_PRIVILEGED_KEYS
        }

    arm_state = WhitelistedArmState(
        mode=mode,
        revision=revision,
        sim_time_s=sim_time_s,
        measured_joint_deg=measured_joints,
        gripper_opening=gripper_opening,
        perceived_tcp_mm=tcp_mm,
        tilt_from_down_deg=_require_finite(tilt_from_down_deg, "tilt_from_down_deg"),
        table_calibrated=bool(table_calibrated),
        active_run_id=active_run_id,
    )
    return WhitelistedObservation(
        obs_seq=obs_seq,
        revision=revision,
        source=source,
        arm_state=arm_state,
        cameras=cameras,
        workspace_bounds_mm={
            k: [_require_finite(v, f"workspace_bounds_mm[{k}]") for v in vals]
            for k, vals in workspace_bounds_mm.items()
        },
        last_job_summary=safe_summary,
        scene_marks=[
            m if isinstance(m, SceneMarkModel) else SceneMarkModel.model_validate(m)
            for m in scene_marks
        ],
        som_obs_seq=som_obs_seq,
    )


def find_privileged_leaks(
    payload: Any,
    *,
    forbidden_keys: frozenset[str] = FORBIDDEN_PRIVILEGED_KEYS,
    forbidden_values: Sequence[str] = (),
    _path: str = "$",
) -> list[str]:
    """Recursively inspect any model-bound payload for forbidden keys or sentinel values."""
    leaks: list[str] = []
    if isinstance(payload, BaseModel):
        payload = payload.model_dump(mode="json")

    if isinstance(payload, dict):
        for k, v in payload.items():
            key_str = str(k)
            child_path = f"{_path}.{key_str}"
            if key_str in forbidden_keys:
                leaks.append(f"forbidden_key:{child_path}")
            for sentinel in forbidden_values:
                if sentinel and sentinel in key_str:
                    leaks.append(f"forbidden_value_in_key:{child_path}({sentinel})")
            leaks.extend(
                find_privileged_leaks(
                    v,
                    forbidden_keys=forbidden_keys,
                    forbidden_values=forbidden_values,
                    _path=child_path,
                )
            )
    elif isinstance(payload, (list, tuple)):
        for idx, item in enumerate(payload):
            leaks.extend(
                find_privileged_leaks(
                    item,
                    forbidden_keys=forbidden_keys,
                    forbidden_values=forbidden_values,
                    _path=f"{_path}[{idx}]",
                )
            )
    elif isinstance(payload, str):
        for key in forbidden_keys:
            if key in payload:
                leaks.append(f"forbidden_key_in_str:{_path}({key})")
        for sentinel in forbidden_values:
            if sentinel and sentinel in payload:
                leaks.append(f"forbidden_value_in_str:{_path}({sentinel})")
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        text = repr(payload)
        for sentinel in forbidden_values:
            if sentinel and sentinel in text:
                leaks.append(f"forbidden_value_in_num:{_path}({sentinel})")
    return leaks


def assert_no_privileged_leak(
    payload: Any,
    *,
    forbidden_keys: frozenset[str] = FORBIDDEN_PRIVILEGED_KEYS,
    forbidden_values: Sequence[str] = (),
) -> None:
    """Raise AssertionError if payload contains any simulator ground-truth keys or sentinels."""
    leaks = find_privileged_leaks(
        payload,
        forbidden_keys=forbidden_keys,
        forbidden_values=forbidden_values,
    )
    if leaks:
        raise AssertionError("Privileged simulator ground truth leaked into model payload: " + "; ".join(leaks))


# ---------------------------------------------------------------------------
# Per-Episode Resource Budget & Usage Accounting
# ---------------------------------------------------------------------------


class EpisodeBudgetConfig(BaseModel):
    """Per-episode budget limits matching rua_arm/README.md."""

    model_config = ConfigDict(extra="forbid")

    max_requests: int = Field(default=12, ge=1)
    max_output_tokens_per_request: int = Field(default=2048, ge=8)
    max_total_input_tokens: int = Field(default=80_000, ge=1000)
    max_total_output_tokens: int = Field(default=24_000, ge=32)
    max_wall_clock_s: float = Field(default=180.0, gt=0.0)
    max_transient_retries: int = Field(default=1, ge=0)


class RequestUsageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_index: int
    ok: bool
    is_retry: bool = False
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thought_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    error_code: str | None = None


class EpisodeBudgetTracker:
    """Enforces per-episode model request, token, retry, and wall-clock caps."""

    def __init__(
        self,
        config: EpisodeBudgetConfig | None = None,
        *,
        started_monotonic_s: float | None = None,
    ) -> None:
        self.config = config or EpisodeBudgetConfig()
        self.started_monotonic_s = time.monotonic() if started_monotonic_s is None else float(started_monotonic_s)
        self.records: list[RequestUsageRecord] = []
        self.total_requests: int = 0
        self.transient_retries: int = 0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self.total_thought_tokens: int = 0
        self.total_cached_input_tokens: int = 0

    def elapsed_s(self, now_monotonic_s: float | None = None) -> float:
        now = time.monotonic() if now_monotonic_s is None else float(now_monotonic_s)
        return max(0.0, now - self.started_monotonic_s)

    def check_before_request(
        self,
        *,
        now_monotonic_s: float | None = None,
        is_retry: bool = False,
    ) -> tuple[bool, str | None]:
        if self.elapsed_s(now_monotonic_s) >= self.config.max_wall_clock_s:
            return False, "wall_clock_timeout"
        if self.total_requests >= self.config.max_requests:
            return False, "max_requests_exhausted"
        if is_retry and self.transient_retries >= self.config.max_transient_retries:
            return False, "max_retries_exhausted"
        if self.total_input_tokens >= self.config.max_total_input_tokens:
            return False, "max_input_tokens_exhausted"
        if (self.total_output_tokens + self.total_thought_tokens) >= self.config.max_total_output_tokens:
            return False, "max_output_tokens_exhausted"
        return True, None

    def record_request(
        self,
        *,
        ok: bool,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thought_tokens: int = 0,
        cached_input_tokens: int = 0,
        latency_ms: float = 0.0,
        is_retry: bool = False,
        error_code: str | None = None,
    ) -> RequestUsageRecord:
        self.total_requests += 1
        if is_retry:
            self.transient_retries += 1
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        th_tok = max(0, int(thought_tokens))
        cache_tok = max(0, min(in_tok, int(cached_input_tokens)))

        self.total_input_tokens += in_tok
        self.total_output_tokens += out_tok
        self.total_thought_tokens += th_tok
        self.total_cached_input_tokens += cache_tok

        rec = RequestUsageRecord(
            request_index=self.total_requests,
            ok=ok,
            is_retry=is_retry,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thought_tokens=th_tok,
            cached_input_tokens=cache_tok,
            latency_ms=max(0.0, float(latency_ms)),
            error_code=error_code,
        )
        self.records.append(rec)
        return rec

    def estimate_cost_usd(
        self,
        *,
        input_price_per_1m: float,
        output_price_per_1m: float,
        cached_input_price_per_1m: float = 0.0,
    ) -> float:
        """Exact per-turn usage formula from rua_arm/README.md (cached tokens tracked separately)."""
        total = 0.0
        for rec in self.records:
            non_cached_in = max(0, rec.input_tokens - rec.cached_input_tokens)
            billed_out = rec.output_tokens + rec.thought_tokens
            total += (
                non_cached_in * input_price_per_1m
                + rec.cached_input_tokens * cached_input_price_per_1m
                + billed_out * output_price_per_1m
            ) / 1_000_000.0
        return round(total, 6)

    def summary(self, *, now_monotonic_s: float | None = None) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "transient_retries": self.transient_retries,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_thought_tokens": self.total_thought_tokens,
            "total_cached_input_tokens": self.total_cached_input_tokens,
            "elapsed_s": round(self.elapsed_s(now_monotonic_s), 3),
            "limits": self.config.model_dump(mode="json"),
        }
