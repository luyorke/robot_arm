"""Cloud Gemini RUA agent loop and independent Pick-S4 / Color-Sorting evaluators.

Architecture guarantees:
- Strict privilege isolation: `RuaAgentRunner` only interacts with a non-privileged
  `RuaRuntime` / `RuaHttpClient` and runs `assert_no_privileged_leak` before every model call.
- Budget & retry discipline: enforces `EpisodeBudgetConfig` (12 reqs, 2048 out/req,
  80k in / 24k out cumulative, 180s wall clock, <=1 transient retry counted in budget,
  never replaying already-admitted motion jobs).
- Independent scoring: model `finish` only terminates the agent loop; physical success
  is computed exclusively by the evaluator holding the raw MuJoCo env.
- Full-denominator accounting: API errors, timeouts, budget exhaustion, rejections,
  and physical failures stay in the suite denominator; unexecuted episodes are marked
  `not_run` with `suite_complete=False`.
- Metric isolation: `tool_profile="geometric_only"` (default) rejects `act_pick_skill`;
  optional `tool_profile="hybrid_act_skill"` is logged separately and never mixed.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Literal, Protocol, Sequence
import urllib.error
import urllib.parse
import urllib.request
import uuid

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_sim_policy import SEEN_OBJECTS, UNSEEN_OBJECTS, build_s4_perturbation
from kinematics import ARM_JOINTS
from rua_arm.protocol import (
    ActPickSkillStep,
    GripperStep, MovePixelStep, MovePoseStep, MoveRelativeStep, RehomeStep,
    RequestUsageRecord, SceneMarkModel, ToolMode,
    ControlCommandRequest,
    EpisodeBudgetConfig,
    EpisodeBudgetTracker,
    JobRunPhase,
    JobRunRecord,
    KnownCommandOutcome,
    PosePreviewRequest,
    RejectionReason,
    StepReceipt,
    SubmitJobRequest,
    ToolProfile,
    WhitelistedArmState,
    WhitelistedObservation,
    assert_no_privileged_leak,
)
from rua_arm.runtime import (
    ARM_LIMITS,
    RuaHttpClient,
    RuaHttpServer,
    RuaRuntime,
    SimRobotBackend,
    StepBudgetExceeded,
    safe_rehome_backend, _clamp_joints,
)
from rua_arm.sorting_env import (
    DEFAULT_SORTING_SUITE_PATH,
    SO101SortingEnv,
    load_and_verify_sorting_suite,
)
from sim_env import ALL_OBJECTS_CATALOG, DEFAULT_HOME_DEG, SO101SimEnv

DEFAULT_GEMINI_MODEL = "gemini-robotics-er-2-preview"
DEFAULT_OPENAI_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_OPENAI_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_VERSION = "v1beta"
DEFAULT_THINKING_BUDGET = 256
PROMPT_VERSION_LOW = "low_v1"
PROMPT_VERSION_HIGH = "high_som_v3"
SORTING_CONTROLLER_VERSION = "sort_ctrl_v2"


def _versions(mode: ToolMode) -> dict[str, Any]:
    high = mode == ToolMode.HIGH_LEVEL
    detector = None
    if high:
        from rua_arm.perception import DETECTOR_VERSION
        detector = DETECTOR_VERSION
    return dict(tool_mode=ToolMode(mode).value, detector_version=detector,
                prompt_version=PROMPT_VERSION_HIGH if high else PROMPT_VERSION_LOW)



# ---------------------------------------------------------------------------
# Client & Model Abstractions
# ---------------------------------------------------------------------------


class RuaClientProtocol(Protocol):
    def control(self, req: ControlCommandRequest) -> WhitelistedArmState: ...
    def observe(self, source: Literal["current", "last_job_run"] = "current") -> WhitelistedObservation: ...
    def preview_poses(self, req: PosePreviewRequest) -> list[Any]: ...
    def submit_job(self, req: SubmitJobRequest) -> tuple[JobRunRecord, int]: ...
    def wait_job(self, run_id: str, timeout_s: float = 30.0) -> JobRunRecord | None: ...
    def cancel_job(self, run_id: str, reason: str = "client_cancel") -> JobRunRecord | None: ...


class TransientModelError(RuntimeError):
    """Retryable model API error (e.g. HTTP 429 rate-limit, 5xx, or transient network timeout)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class ModelApiError(RuntimeError):
    """Non-retryable model API error."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class ModelToolCall:
    name: str
    args: dict[str, Any]


@dataclass
class ModelTurnResponse:
    tool_calls: list[ModelToolCall] = field(default_factory=list)
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    cached_input_tokens: int = 0
    latency_ms: float = 0.0
    raw_content: Any = None


@dataclass
class ModelTurnInput:
    """Whitelisted turn payload sent to a model client."""

    turn_index: int
    system_instruction: str
    task_instruction: str
    tool_profile: ToolProfile
    messages: list[dict[str, Any]]
    images_jpeg_b64: dict[str, str]
    max_output_tokens: int
    tool_declarations: list[dict[str, Any]] | None = None


class ModelTurnClient(Protocol):
    def generate_turn(self, turn_input: ModelTurnInput) -> ModelTurnResponse: ...


# ---------------------------------------------------------------------------
# Non-Privileged 2D Camera Visual Overlays (Model-Facing Only)
# ---------------------------------------------------------------------------


def _decode_jpeg_b64(jpeg_b64: str) -> np.ndarray | None:
    try:
        raw = base64.b64decode(jpeg_b64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _encode_jpeg_b64(bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode annotated camera frame as JPEG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def annotate_front_camera_b64(jpeg_b64: str) -> str:
    """Apply non-privileged 2D 0..1000 [y_norm, x_norm] grid overlay to front camera JPEG."""
    bgr = _decode_jpeg_b64(jpeg_b64)
    if bgr is None:
        return jpeg_b64

    w, h = 640, 480
    if bgr.shape[1] != w or bgr.shape[0] != h:
        img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        img = bgr.copy()

    overlay = img.copy()
    line_color = (230, 230, 210)
    for norm in range(100, 1000, 100):
        px = int(round(norm * w / 1000.0))
        py = int(round(norm * h / 1000.0))
        cv2.line(overlay, (px, 0), (px, h - 1), line_color, 1, cv2.LINE_AA)
        cv2.line(overlay, (0, py), (w - 1, py), line_color, 1, cv2.LINE_AA)

    blended = cv2.addWeighted(overlay, 0.35, img, 0.65, 0.0)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.38
    for norm in range(100, 1000, 100):
        x_label = f"x={norm}"
        (tw, th), _ = cv2.getTextSize(x_label, font, scale, 1)
        px = int(round(norm * w / 1000.0))
        tx = max(2, min(w - tw - 2, px - tw // 2))
        ty = th + 4
        cv2.putText(blended, x_label, (tx, ty), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(blended, x_label, (tx, ty), font, scale, (245, 255, 255), 1, cv2.LINE_AA)

        y_label = f"y={norm}"
        (_, yh), _ = cv2.getTextSize(y_label, font, scale, 1)
        py = int(round(norm * h / 1000.0))
        ly = max(yh + 4, min(h - 4, py + yh // 2))
        cv2.putText(blended, y_label, (4, ly), font, scale, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(blended, y_label, (4, ly), font, scale, (245, 255, 255), 1, cv2.LINE_AA)

    return _encode_jpeg_b64(blended, quality=85)


def annotate_wrist_camera_b64(jpeg_b64: str) -> str:
    """Upscale wrist camera JPEG to 480x360 with neutral offset warning (no misleading center crosshair)."""
    bgr = _decode_jpeg_b64(jpeg_b64)
    if bgr is None:
        return jpeg_b64

    w, h = 480, 360
    if bgr.shape[1] != w or bgr.shape[0] != h:
        img = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_CUBIC)
    else:
        img = bgr.copy()

    font = cv2.FONT_HERSHEY_SIMPLEX
    hint = "wrist view (offset from jaw center)"
    cv2.putText(img, hint, (8, 16), font, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, hint, (8, 16), font, 0.38, (245, 255, 255), 1, cv2.LINE_AA)

    return _encode_jpeg_b64(img, quality=85)


def _prepare_model_images(images: dict[str, str], *, annotate: bool) -> dict[str, str]:
    if not annotate:
        return dict(images)
    out: dict[str, str] = {}
    for cam, b64 in images.items():
        if cam == "front":
            out[cam] = annotate_front_camera_b64(b64)
        elif cam == "wrist":
            out[cam] = annotate_wrist_camera_b64(b64)
        else:
            out[cam] = b64
    return out


# ---------------------------------------------------------------------------
# Prompt & Tool Declarations
# ---------------------------------------------------------------------------


def build_rua_system_prompt(tool_profile: ToolProfile) -> str:
    if tool_profile == ToolProfile.HYBRID_ACT_SKILL:
        mode_block = (
            "- `act_pick_skill(y_norm, x_norm)` IS enabled inside `run_job`: use it (1 turn per pick!) to reliably grasp "
            "each block/cylinder, verify `held_verified` in the receipt, then place it with geometric "
            "`move_pixel` + `gripper(0.55)` + `move_relative(dz_mm=55)`, and call `rehome(open_gripper=True)` "
            "when all objects are placed so the arm does not touch any object.\n"
        )
    else:
        mode_block = (
            "- Only geometric typed actions (`move_pose`, `move_pixel`, `move_relative`, `gripper`, `rehome`) are enabled.\n"
        )
    return (
        "You are a Robot-Use Agent (RUA) controlling a 5-DOF + gripper SO-ARM101 desktop manipulator.\n"
        "Coordinate frame & visual overlays:\n"
        "- Robot base frame (mm): +X forward away from base, +Y left, +Z up above tabletop (table ~= 0 mm).\n"
        "- The front camera image includes a 0..1000 `[y_norm, x_norm]` coordinate grid "
        "(`x=100..900` left-to-right across top, `y=100..900` top-to-bottom down left edge) — read target pixel coordinates directly from this grid.\n"
        "- The wrist camera is mounted offset behind the jaws: an object properly straddled between the open jaws does NOT sit at the center of the wrist image. "
        "Use the wrist view to verify jaw contact/grasp, NOT to shift blindly toward the wrist image center.\n"
        "- Gripper opening is normalized 0.0 (closed) to 1.0 (fully open); `jaw_yaw_deg` is in [-95, 95].\n"
        "- Capture-center convention: when `gripper_opening >= 0.18` (open jaws), `move_pose`/`move_pixel` aims the open-jaw capture center "
        "directly at the target XY; when closed (< 0.18), it positions the fixed jaw tip. Safe top-down reach: X in [140, 265] mm, Y in [-140, 140] mm, Z >= 12 mm.\n"
        "Operating rules & workflows:\n"
        "- The arm ALREADY starts at Home — do NOT waste turn 1 calling `rehome` or a standalone `task_progress` without an action.\n"
        "- Optimal pre-grasp opening for 3-5 cm blocks/cylinders is `0.55` (~80 mm gap, giving +/-25 mm tolerance; avoid `1.0`).\n"
        "- Recommended 1-batch geometric grasp workflow (usually 1 `run_job` + 1 `finish` = 2 turns):\n"
        "  1) Turn 1: Read target `[y_norm, x_norm]` from the calibrated front `0..1000` grid (accurate to ~5-10 mm) and submit in ONE batch: "
        "`move_pixel(y_norm, x_norm, z_above_table_mm=65, object_height_mm=25, gripper_opening=0.55)` -> "
        "`move_relative(dz_mm=-47)` -> `gripper(0.0)` -> `move_relative(dz_mm=65)` "
        "(straight vertical descent & lift; automatically holds 6 ticks for stability verification).\n"
        "  2) Turn 2: Visually confirm the lifted object and `stopped_short=true` on the gripper close. Only if the grasp missed "
        "(`stopped_short=false` and `achieved_gripper_opening <= 0.04`), re-read the front grid and retry with adjusted `[y_norm, x_norm]`.\n"
        "- For Color Sorting: transport a held object WITHOUT specifying `gripper_opening` (omit `gripper_opening` so grip stays locked) "
        "to its matching colored zone using `object_height_mm=0` (zones are flat on the tabletop — NEVER pass 25 for zones, which adds ~15 mm parallax error!): "
        "`move_pixel(zone_y, zone_x, z_above_table_mm=70, object_height_mm=0)` -> "
        "`move_pixel(zone_y, zone_x, z_above_table_mm=20, object_height_mm=0)` -> `gripper(0.55)` -> `move_relative(dz_mm=55)`. "
        "CRITICAL FOOTPRINT RULE: EVERY corner/edge of each object must lie 100% INSIDE its matching colored square (even a 2 mm overhang fails!). "
        "Because calibration drift can shift open-loop drops by ~8-12 mm, visually inspect the front camera after placing (and after `rehome(open_gripper=True)`): "
        "if ANY edge/corner of an object touches or overhangs the zone border, DO NOT call `finish` — re-pick that object and place it with a pixel-space "
        "correction (`target_pixel = zone_center + (zone_center - actual_placed_object_pixel)`, `object_height_mm=0`) so it sits dead-center inside the square, "
        "then call `rehome(open_gripper=True)` and verify again before `finish`.\n"
        f"{mode_block}"
        "- Keep `run_job` batches concise (1-4 steps, max 16; at most one `run_job` per turn). "
        "Check `stopped_short=true` on gripper close as evidence of object contact, recover cleanly from rejections or missed grasps, "
        "and NEVER blindly open the gripper if a job times out without finishing (call `observe_robot` or `stop` first).\n"
        "- Call `finish(outcome, reason)` only after visually confirming the physical result; physical success is graded independently."
    )


def build_gemini_tool_declarations(tool_profile: ToolProfile) -> list[dict[str, Any]]:
    """Build JSON-schema-like function declarations for Google GenAI manual function calling."""
    allowed_actions = ["move_pose", "move_pixel", "move_relative", "gripper", "rehome"]
    if tool_profile == ToolProfile.HYBRID_ACT_SKILL:
        allowed_actions.append("act_pick_skill")

    step_hints = (
        "move_pose(x_mm,y_mm,z_mm,[jaw_yaw_deg,approach,gripper_opening,speed_scale]); "
        "move_pixel(y_norm,x_norm,z_above_table_mm,[object_height_mm,jaw_yaw_deg,gripper_opening,speed_scale]); "
        "move_relative([dx_mm,dy_mm,dz_mm,dyaw_deg,approach,speed_scale]) (keeps grip locked; requires >=1 non-zero delta); "
        "gripper(gripper_opening,[speed_scale]); rehome([open_gripper,speed_scale])"
    )
    if tool_profile == ToolProfile.HYBRID_ACT_SKILL:
        step_hints += "; act_pick_skill(y_norm,x_norm,[max_steps])"

    return [
        {
            "name": "observe_robot",
            "description": "Capture current robot state and front+wrist RGB snapshots.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "source": {
                        "type": "STRING",
                        "enum": ["current", "last_job_run"],
                        "description": "Observation source ('current' captures fresh frames).",
                    }
                },
            },
        },
        {
            "name": "preview_pose",
            "description": "Check IK reachability and tabletop clearance for candidate poses without moving.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "poses": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "x_mm": {"type": "NUMBER", "description": "Base-frame X in mm (Cartesian mode)."},
                                "y_mm": {"type": "NUMBER", "description": "Base-frame Y in mm (Cartesian mode)."},
                                "z_mm": {"type": "NUMBER", "description": "Base-frame Z in mm (Cartesian mode)."},
                                "y_norm": {"type": "NUMBER", "description": "Front-camera Y in 0..1000 (pixel mode)."},
                                "x_norm": {"type": "NUMBER", "description": "Front-camera X in 0..1000 (pixel mode)."},
                                "z_above_table_mm": {"type": "NUMBER", "description": "Height above table in mm (pixel mode)."},
                                "object_height_mm": {"type": "NUMBER", "description": "Object height for parallax (mm, default 25)."},
                                "jaw_yaw_deg": {"type": "NUMBER", "description": "Cable-safe wrist_roll in [-95, 95] deg."},
                                "approach": {"type": "STRING", "enum": ["down", "any"]},
                                "gripper_opening": {"type": "NUMBER", "description": "Normalized gripper opening 0.0..1.0."},
                            },
                        },
                    }
                },
                "required": ["poses"],
            },
        },
        {
            "name": "run_job",
            "description": (
                "Submit a short typed robot job (1..16 steps; 1..4 recommended). Allowed step actions: "
                + ", ".join(allowed_actions)
                + ". Include ONLY the fields relevant to the chosen action: "
                + step_hints
                + ". At most one run_job per turn."
            ),
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "purpose": {"type": "STRING", "description": "Short reason for this motion batch."},
                    "steps": {
                        "type": "ARRAY",
                        "items": {
                            "type": "OBJECT",
                            "properties": {
                                "action": {"type": "STRING", "enum": allowed_actions},
                                "x_mm": {"type": "NUMBER", "description": "move_pose only: base-frame X (mm)."},
                                "y_mm": {"type": "NUMBER", "description": "move_pose only: base-frame Y (mm)."},
                                "z_mm": {"type": "NUMBER", "description": "move_pose only: base-frame Z (mm)."},
                                "y_norm": {"type": "NUMBER", "description": "move_pixel/act_pick_skill only: vertical px 0..1000."},
                                "x_norm": {"type": "NUMBER", "description": "move_pixel/act_pick_skill only: horizontal px 0..1000."},
                                "z_above_table_mm": {"type": "NUMBER", "description": "move_pixel only: target Z above table (mm)."},
                                "object_height_mm": {"type": "NUMBER", "description": "move_pixel only: parallax height (mm): use 25 for tabletop objects, 0 for flat colored zones."},
                                "dx_mm": {"type": "NUMBER", "description": "move_relative only: delta +X forward in base frame (mm, [-150, 150])."},
                                "dy_mm": {"type": "NUMBER", "description": "move_relative only: delta +Y left in base frame (mm, [-150, 150])."},
                                "dz_mm": {"type": "NUMBER", "description": "move_relative only: delta +Z up in base frame (mm, [-150, 150])."},
                                "dyaw_deg": {"type": "NUMBER", "description": "move_relative only: delta wrist_roll (deg, [-95, 95])."},
                                "jaw_yaw_deg": {"type": "NUMBER", "description": "move_pose/move_pixel: wrist_roll in [-95, 95] deg."},
                                "approach": {"type": "STRING", "enum": ["down", "any"], "description": "move_pose/move_relative only."},
                                "gripper_opening": {"type": "NUMBER", "description": "move_pose/move_pixel/gripper only: 0.0 (closed)..1.0 (open); omit to keep grip locked."},
                                "open_gripper": {"type": "BOOLEAN", "description": "rehome only: whether to open gripper (default true)."},
                                "speed_scale": {"type": "NUMBER", "description": "Optional speed multiplier in [0.1, 1.0]."},
                                "max_steps": {"type": "INTEGER", "description": "act_pick_skill only: step budget 16..200."},
                            },
                            "required": ["action"],
                        },
                    },
                },
                "required": ["purpose", "steps"],
            },
        },
        {
            "name": "stop",
            "description": "Immediately brake and hold the arm with torque enabled.",
            "parameters": {
                "type": "OBJECT",
                "properties": {"reason": {"type": "STRING"}},
            },
        },
        {
            "name": "task_progress",
            "description": "Record concise current plan and notes without moving the arm.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "plan": {"type": "STRING"},
                    "notes": {"type": "STRING"},
                },
                "required": ["plan"],
            },
        },
        {
            "name": "finish",
            "description": "End the agent loop once the task is complete or cannot be completed.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "outcome": {"type": "STRING", "enum": ["succeeded", "failed", "unknown"]},
                    "reason": {"type": "STRING"},
                },
                "required": ["outcome", "reason"],
            },
        },
    ]


# ---------------------------------------------------------------------------
# Live Gemini GenAI Client (`google-genai`)
# ---------------------------------------------------------------------------


def _classify_genai_error(exc: Exception) -> Exception:
    msg = str(exc)
    low = msg.lower()
    status_code = getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code == 429:
            return TransientModelError("429_rate_limited", msg)
        if 500 <= status_code < 600:
            return TransientModelError(f"{status_code}_server_error", msg)
        if status_code in (401, 403):
            return ModelApiError(f"{status_code}_auth_error", msg)
        return ModelApiError(f"{status_code}_api_error", msg)

    if any(tok in low for tok in ("resource_exhausted", "rate limit", "too many requests", "quota exceeded")) or " 429" in msg or msg.startswith("429"):
        return TransientModelError("429_rate_limited", msg)
    if any(tok in low for tok in ("http 500", "http 502", "http 503", "http 504", "status: 500", "status: 503", "service unavailable", "deadline exceeded", "timed out", "temporarily unavailable", "connection reset", "connection aborted")):
        return TransientModelError("transient_network_or_5xx", msg)
    return ModelApiError(type(exc).__name__, msg)


def _parse_api_keys(
    api_key: str | None = None,
    api_keys: Sequence[str] | None = None,
) -> list[str]:
    raw: list[str] = []
    if api_keys is not None:
        raw.extend(str(k).strip() for k in api_keys)
    elif api_key:
        raw.append(str(api_key).strip())
    else:
        multi = os.environ.get("GEMINI_API_KEYS", "")
        if multi.strip():
            for chunk in multi.replace(";", ",").replace("\n", ",").split(","):
                if chunk.strip():
                    raw.append(chunk.strip())
        single = os.environ.get("GEMINI_API_KEY", "").strip()
        if single:
            raw.append(single)
    deduped: list[str] = []
    for k in raw:
        if k and k not in deduped:
            deduped.append(k)
    return deduped


def _is_daily_quota_exhausted(exc: Exception, classified: Exception) -> bool:
    """Return True when a 429/402 error reflects daily or credit exhaustion (not a 1-min RPM spike)."""
    msg = str(exc).lower()
    code_str = str(getattr(classified, "code", ""))
    if code_str == "402" or "402" in msg or "prepayment" in msg or "credits are depleted" in msg:
        return True
    if not isinstance(classified, TransientModelError):
        return False
    if "429" not in code_str and "429" not in msg and "resource_exhausted" not in msg:
        return False
    if "perminute" in msg or "per_minute" in msg or "requests per minute" in msg:
        return False
    return any(
        tok in msg
        for tok in (
            "perday",
            "per_day",
            "requests per day",
            "free_tier_requests",
            "quota exceeded",
            "billing",
            "retrydelay",
        )
    )


class GeminiGenAIClient:
    """Google GenAI `generate_content` adapter with image-turn pruning, thought signatures, and ordered key failover."""

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        api_keys: Sequence[str] | None = None,
        api_version: str = DEFAULT_API_VERSION,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        temperature: float = 0.1,
        max_image_turns: int = 2,
        min_request_interval_s: float = 0.0,
    ) -> None:
        from dotenv import load_dotenv
        from google import genai

        load_dotenv(ROOT / ".env", override=False)
        keys = _parse_api_keys(api_key=api_key, api_keys=api_keys)
        if not keys:
            raise RuntimeError("Neither GEMINI_API_KEYS nor GEMINI_API_KEY is set in environment or .env.")
        self._genai = genai
        self._api_keys: list[str] = keys
        self._active_key_idx: int = 0
        self._exhausted_key_indices: set[int] = set()
        self._key_clients: dict[int, Any] = {}
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.api_version = api_version
        self.thinking_budget = int(thinking_budget)
        self.temperature = float(temperature)
        self.max_image_turns = max(1, int(max_image_turns))
        self.min_request_interval_s = max(0.0, float(min_request_interval_s))
        self._last_request_monotonic: float | None = None
        self._client = self._get_client(0)
        self._contents: list[Any] = []
        self._image_turn_indices: list[int] = []

    def _get_client(self, idx: int) -> Any:
        if idx not in self._key_clients:
            self._key_clients[idx] = self._genai.Client(
                api_key=self._api_keys[idx],
                http_options={"api_version": self.api_version},
            )
        return self._key_clients[idx]

    def _advance_to_next_key(self) -> bool:
        self._exhausted_key_indices.add(self._active_key_idx)
        for idx in range(len(self._api_keys)):
            if idx not in self._exhausted_key_indices:
                old_idx = self._active_key_idx
                self._active_key_idx = idx
                self._client = self._get_client(idx)
                self._last_request_monotonic = None
                print(
                    f"[GeminiGenAIClient] Key #{old_idx + 1} daily quota exhausted; "
                    f"switching to key #{idx + 1}/{len(self._api_keys)}.",
                    file=sys.stderr,
                )
                return True
        return False

    @property
    def active_key_index(self) -> int:
        return self._active_key_idx

    @property
    def key_pool_size(self) -> int:
        return len(self._api_keys)

    def reset_conversation(self) -> None:
        self._contents = []
        self._image_turn_indices = []

    def _prune_old_images(self) -> None:
        from google.genai import types

        while len(self._image_turn_indices) > self.max_image_turns:
            idx = self._image_turn_indices.pop(0)
            if 0 <= idx < len(self._contents):
                content = self._contents[idx]
                kept_parts = [
                    p
                    for p in (content.parts or [])
                    if getattr(p, "inline_data", None) is None
                    and not str(getattr(p, "text", "") or "").startswith("Camera snapshot (")
                ]
                if not kept_parts:
                    kept_parts = [types.Part.from_text(text="[earlier camera snapshots pruned]")]
                self._contents[idx] = types.Content(role=content.role, parts=kept_parts)

    def generate_turn(self, turn_input: ModelTurnInput) -> ModelTurnResponse:
        from google.genai import types

        latest_msg = turn_input.messages[-1] if turn_input.messages else {}
        parts: list[Any] = []
        if latest_msg.get("role") == "tool_responses":
            for item in latest_msg.get("responses", []):
                parts.append(
                    types.Part.from_function_response(
                        name=str(item["name"]),
                        response=dict(item["response"]),
                    )
                )
        else:
            parts.append(types.Part.from_text(text=str(latest_msg.get("text", ""))))

        has_images = False
        for cam_name, b64 in turn_input.images_jpeg_b64.items():
            parts.append(types.Part.from_text(text=f"Camera snapshot ({cam_name}):"))
            parts.append(types.Part.from_bytes(data=base64.b64decode(b64), mime_type="image/jpeg"))
            has_images = True
        if not has_images and latest_msg.get("role") == "tool_responses":
            parts.append(
                types.Part.from_text(
                    text="[no new camera snapshot this turn; earlier camera snapshots remain valid or call observe_robot]"
                )
            )

        for old in self._contents[:-4]:
            for part in old.parts or []:
                if part.function_response and part.function_response.response:
                    part.function_response.response = _compact_response(part.function_response.response)
        user_content = types.Content(role="user", parts=parts)
        self._contents.append(user_content)
        if has_images:
            self._image_turn_indices.append(len(self._contents) - 1)

        decls = turn_input.tool_declarations or build_gemini_tool_declarations(turn_input.tool_profile)
        tools = [types.Tool(function_declarations=decls)]
        cfg = types.GenerateContentConfig(
            system_instruction=turn_input.system_instruction,
            tools=tools,
            temperature=self.temperature,
            max_output_tokens=int(turn_input.max_output_tokens),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            thinking_config=types.ThinkingConfig(thinking_budget=self.thinking_budget),
        )

        while True:
            if self.min_request_interval_s > 0.0 and self._last_request_monotonic is not None:
                wait_s = self.min_request_interval_s - (time.monotonic() - self._last_request_monotonic)
                if wait_s > 0.0:
                    time.sleep(wait_s)

            t0 = time.perf_counter()
            self._last_request_monotonic = time.monotonic()
            try:
                resp = self._client.models.generate_content(
                    model=self.model,
                    contents=self._contents,
                    config=cfg,
                )
                break
            except Exception as exc:
                classified = _classify_genai_error(exc)
                if _is_daily_quota_exhausted(exc, classified) and self._advance_to_next_key():
                    continue
                # Remove the unsent/failed turn so a clean single retry does not duplicate or lose images.
                self._contents.pop()
                if has_images and self._image_turn_indices and self._image_turn_indices[-1] == len(self._contents):
                    self._image_turn_indices.pop()
                raise classified from exc

        # Prune older images only AFTER a successful API call so retries never lose context.
        if has_images:
            self._prune_old_images()

        latency_ms = (time.perf_counter() - t0) * 1000.0
        tool_calls: list[ModelToolCall] = []
        texts: list[str] = []
        raw_content = None

        if resp.candidates:
            cand_content = resp.candidates[0].content
            raw_content = cand_content
            if cand_content is not None:
                self._contents.append(cand_content)
                for part in cand_content.parts or []:
                    fc = getattr(part, "function_call", None)
                    if fc is not None and getattr(fc, "name", None):
                        tool_calls.append(
                            ModelToolCall(
                                name=str(fc.name),
                                args=dict(fc.args or {}),
                            )
                        )
                    txt = getattr(part, "text", None)
                    if txt:
                        texts.append(str(txt))

        usage = getattr(resp, "usage_metadata", None)
        return ModelTurnResponse(
            tool_calls=tool_calls,
            text="\n".join(texts).strip(),
            input_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            output_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            thought_tokens=int(getattr(usage, "thoughts_token_count", 0) or 0),
            cached_input_tokens=int(getattr(usage, "cached_content_token_count", 0) or 0),
            latency_ms=round(latency_ms, 2),
            raw_content=raw_content,
        )


def _lowercase_json_schema_types(node: Any) -> Any:
    """Recursively convert Gemini uppercase JSON schema types (`OBJECT`, `STRING`) to standard JSON Schema."""
    if isinstance(node, list):
        return [_lowercase_json_schema_types(x) for x in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "type" and isinstance(v, str):
                out[k] = v.lower()
            else:
                out[k] = _lowercase_json_schema_types(v)
        return out
    return node


def build_openai_tool_declarations(tool_profile: ToolProfile) -> list[dict[str, Any]]:
    """Convert canonical RUA tool declarations into standard OpenAI `/v1/chat/completions` `tools` format."""
    return [
        {
            "type": "function",
            "function": {
                "name": decl["name"],
                "description": decl["description"],
                "parameters": _lowercase_json_schema_types(decl["parameters"]),
            },
        }
        for decl in build_gemini_tool_declarations(tool_profile)
    ]


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def _parse_fallback_tool_calls(text: str, *, single_call: bool = False) -> list[tuple[str, dict[str, Any]]]:
    """Parse Hermes/Qwen `<tool_call>{...}</tool_call>` blocks when server lacks a tool-call parser."""
    parsed: list[tuple[str, dict[str, Any]]] = []
    if not text or "<tool_call>" not in text:
        return parsed
    for match in _TOOL_CALL_TAG_RE.finditer(text):
        raw_json = match.group(1).strip()
        try:
            obj = json.loads(raw_json)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        name = str(obj.get("name") or "").strip()
        if not name:
            continue
        args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                continue
        if not isinstance(args, dict):
            continue
        parsed.append((name, args))
        if single_call:
            break
    return parsed


def _low_observation(obs: WhitelistedObservation) -> dict[str, Any]:
    payload = obs.to_concise_model_dict()
    payload.pop("scene_marks", None)
    payload.pop("som_obs_seq", None)
    return payload


def _compact_response(response: dict) -> dict:
    return {k: response[k] for k in ("phase", "status", "rejection_reason", "revision", "error") if k in response}


class OpenAICompatibleModelClient:
    """Stdlib OpenAI-compatible Vision + Tool-Calling client (vLLM, SGLang, Ollama, Qwen3-VL, Fast-RUA).

    Zero third-party dependencies beyond stdlib `urllib.request`. Automatically bypasses environment
    proxies for loopback endpoints (`127.0.0.1` / `localhost`) and prunes base64 images from older
    turns (`max_image_turns`) to keep 16-24 GB single-GPU KV cache bounded.
    """

    def __init__(
        self,
        *,
        model: str = DEFAULT_OPENAI_MODEL,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str = "EMPTY",
        temperature: float = 0.1,
        max_image_turns: int = 2,
        timeout_s: float = 120.0,
        min_request_interval_s: float = 0.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.model = str(model).strip() or DEFAULT_OPENAI_MODEL
        clean_base = str(base_url).strip().rstrip("/") or DEFAULT_OPENAI_BASE_URL
        self.base_url = clean_base
        self._endpoint = clean_base if clean_base.endswith("/chat/completions") else f"{clean_base}/chat/completions"
        self._api_key = str(api_key or "EMPTY")
        self.temperature = float(temperature)
        self.max_image_turns = max(1, int(max_image_turns))
        self.timeout_s = max(5.0, float(timeout_s))
        self.min_request_interval_s = max(0.0, float(min_request_interval_s))
        self.extra_body: dict[str, Any] = dict(extra_body or {})
        self._last_request_monotonic: float | None = None

        parsed_url = urllib.parse.urlparse(self._endpoint)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.hostname:
            raise ValueError(f"Invalid OpenAI base_url (must be http(s)://host...): {base_url!r}")
        host = parsed_url.hostname.lower()
        if host in ("127.0.0.1", "localhost", "::1", "0.0.0.0"):
            self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        else:
            self._opener = urllib.request.build_opener()

        self._messages: list[dict[str, Any]] = []
        self._image_msg_indices: list[int] = []
        self._pending_tool_call_ids: list[tuple[str, str]] = []

    def reset_conversation(self) -> None:
        self._messages = []
        self._image_msg_indices = []
        self._pending_tool_call_ids = []

    def _prune_old_images(self) -> None:
        while len(self._image_msg_indices) > self.max_image_turns:
            idx = self._image_msg_indices.pop(0)
            if 0 <= idx < len(self._messages):
                content = self._messages[idx].get("content")
                if isinstance(content, list):
                    kept = [
                        part
                        for part in content
                        if isinstance(part, dict)
                        and part.get("type") != "image_url"
                        and not str(part.get("text", "")).startswith("Camera snapshot (")
                        and part.get("text") != "Updated camera snapshots after tool execution:"
                    ]
                    if not kept:
                        kept = [{"type": "text", "text": "[earlier camera snapshots pruned]"}]
                    self._messages[idx] = {"role": self._messages[idx]["role"], "content": kept}

    def _post(self, payload: dict[str, Any]) -> tuple[dict, dict, str, float]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "User-Agent": "rua-arm-client/1.0"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        if self.min_request_interval_s > 0.0 and self._last_request_monotonic is not None:
            wait_s = self.min_request_interval_s - (time.monotonic() - self._last_request_monotonic)
            if wait_s > 0.0:
                time.sleep(wait_s)

        req = urllib.request.Request(self._endpoint, data=body_bytes, headers=headers, method="POST")
        t0 = time.perf_counter()
        self._last_request_monotonic = time.monotonic()
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                resp_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                err_body = str(exc)
            code_int = int(getattr(exc, "code", 0) or 0)
            if code_int == 400 and "structured_outputs" in err_body:
                raise ModelApiError("400", f"Server rejected structured_outputs choice: {err_body}") from exc
            if code_int in (408, 429, 500, 502, 503, 504):
                raise TransientModelError(str(code_int), f"HTTP {code_int}: {err_body}") from exc
            raise ModelApiError(str(code_int or "http_error"), f"HTTP {code_int}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransientModelError(type(exc).__name__, f"Connection error: {exc}") from exc

        try:
            data = json.loads(resp_bytes.decode("utf-8"))
        except Exception as exc:
            raise ModelApiError("invalid_json", f"Invalid JSON response from OpenAI endpoint: {exc}") from exc

        if not isinstance(data, dict):
            raise ModelApiError("invalid_response", "OpenAI response root must be a JSON object.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelApiError("invalid_response", "OpenAI response missing valid choices[0] object.")
        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            raise ModelApiError("invalid_response", "OpenAI response missing valid choices[0].message object.")
        raw_content = msg.get("content")
        if isinstance(raw_content, list):
            text = "\n".join(
                str(p.get("text", "")) for p in raw_content if isinstance(p, dict) and p.get("text")
            ).strip()
        else:
            text = str(raw_content or "").strip()

        return data, msg, text, latency_ms

    def generate_choice(self, *, system_instruction: str, prompt_text: str,
                        images_jpeg_b64: dict[str, str], choices: Sequence[str],
                        max_tokens: int = 16, temperature: float = 0.0) -> tuple[str, RequestUsageRecord]:
        parts = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + images_jpeg_b64[k]}}
                 for k in sorted(images_jpeg_b64, key=lambda k: k != "front")]
        parts.append({"type": "text", "text": prompt_text})
        data, _, text, ms = self._post({
            **{k: v for k, v in self.extra_body.items() if k not in ("tools", "tool_choice")}, "model": self.model,
            "messages": [{"role": "system", "content": system_instruction}, {"role": "user", "content": parts}],
            "structured_outputs": {"choice": list(choices)},
            "max_tokens": int(max_tokens), "temperature": float(temperature),
        })
        answer = text.strip(" \t\r\n'\" `")
        selected = next((c for c in choices if c.casefold() == answer.casefold()), None)
        if selected is None:
            raise ModelApiError("invalid_choice", f"Unexpected action: {text[:160]!r}")
        usage = data.get("usage") or {}
        return selected, RequestUsageRecord(
            request_index=1, ok=True, latency_ms=round(ms, 2),
            input_tokens=usage.get("prompt_tokens") or 0, output_tokens=usage.get("completion_tokens") or 0,
            thought_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0,
            cached_input_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        )

    def generate_turn(self, turn_input: ModelTurnInput) -> ModelTurnResponse:
        saved_messages = list(self._messages)
        saved_img_indices = list(self._image_msg_indices)
        has_images = False

        if not self._messages:
            self._messages.append({"role": "system", "content": turn_input.system_instruction})

        latest_msg = turn_input.messages[-1] if turn_input.messages else {}
        if latest_msg.get("role") == "tool_responses":
            remaining_ids = list(self._pending_tool_call_ids)
            for idx, item in enumerate(latest_msg.get("responses", [])):
                tname = str(item["name"])
                call_id: str | None = None
                if idx < len(self._pending_tool_call_ids) and self._pending_tool_call_ids[idx][1] == tname:
                    call_id = self._pending_tool_call_ids[idx][0]
                else:
                    for pos, (cid, cname) in enumerate(remaining_ids):
                        if cname == tname:
                            call_id = cid
                            remaining_ids.pop(pos)
                            break
                if call_id is None:
                    call_id = f"call_{turn_input.turn_index}_{idx}"
                self._messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": tname,
                        "content": json.dumps(dict(item["response"]), ensure_ascii=False),
                    }
                )
            if turn_input.images_jpeg_b64:
                img_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": "Updated camera snapshots after tool execution:"}
                ]
                for cam_name, b64 in turn_input.images_jpeg_b64.items():
                    img_parts.append({"type": "text", "text": f"Camera snapshot ({cam_name}):"})
                    img_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                    )
                    has_images = True
                self._messages.append({"role": "user", "content": img_parts})
                self._image_msg_indices.append(len(self._messages) - 1)
        else:
            user_parts: list[dict[str, Any]] = [
                {"type": "text", "text": str(latest_msg.get("text", ""))}
            ]
            for cam_name, b64 in turn_input.images_jpeg_b64.items():
                user_parts.append({"type": "text", "text": f"Camera snapshot ({cam_name}):"})
                user_parts.append(
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}
                )
                has_images = True
            self._messages.append({"role": "user", "content": user_parts})
            if has_images:
                self._image_msg_indices.append(len(self._messages) - 1)

        # Prune older image turns BEFORE sending so wire payload strictly stays <= max_image_turns * 2 images
        # (matching vLLM `--limit-mm-per-prompt`); saved_messages guarantees clean rollback on HTTP/network failure.
        if has_images:
            self._prune_old_images()

        reserved_keys = {"model", "messages", "tools", "tool_choice", "max_tokens"}
        bad_extra = reserved_keys.intersection(self.extra_body.keys())
        if bad_extra:
            self._messages = saved_messages
            self._image_msg_indices = saved_img_indices
            raise ValueError(f"extra_body cannot override reserved keys: {sorted(bad_extra)}")

        payload: dict[str, Any] = dict(self.extra_body)
        payload.update(
            {
                "model": self.model,
                "messages": self._messages,
                "tools": build_openai_tool_declarations(turn_input.tool_profile),
                "tool_choice": "auto",
                "temperature": self.temperature,
                "max_tokens": int(turn_input.max_output_tokens),
            }
        )

        depth = 0
        for i in reversed(range(len(self._messages))):
            old = self._messages[i]
            if old["role"] == "assistant":
                depth += 1
            elif depth >= 2 and old["role"] == "tool":
                self._messages[i] = dict(old, content=json.dumps(_compact_response(json.loads(old["content"]))))
        try:
            data, msg, text, latency_ms = self._post(payload)
        except Exception:
            self._messages = saved_messages
            self._image_msg_indices = saved_img_indices
            raise

        tool_calls: list[ModelToolCall] = []
        stored_tool_calls: list[dict[str, Any]] = []
        next_pending_ids: list[tuple[str, str]] = []

        raw_tcs = msg.get("tool_calls") or []
        if isinstance(raw_tcs, list) and raw_tcs:
            for idx, tc in enumerate(raw_tcs):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                cid = str(tc.get("id") or f"call_{turn_input.turn_index}_{idx}")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_dict = raw_args
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                elif isinstance(raw_args, str):
                    args_str = raw_args
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        args_dict = parsed_args if isinstance(parsed_args, dict) else {"_raw_invalid_arguments": raw_args}
                    except Exception:
                        args_dict = {"_raw_invalid_arguments": raw_args}
                elif raw_args is None:
                    args_dict = {}
                    args_str = "{}"
                else:
                    continue
                tool_calls.append(ModelToolCall(name=name, args=args_dict))
                stored_tool_calls.append(
                    {"id": cid, "type": "function", "function": {"name": name, "arguments": args_str}}
                )
                next_pending_ids.append((cid, name))
        else:
            for idx, (name, args_dict) in enumerate(_parse_fallback_tool_calls(text)):
                cid = f"call_fb_{turn_input.turn_index}_{idx}"
                tool_calls.append(ModelToolCall(name=name, args=args_dict))
                stored_tool_calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(args_dict, ensure_ascii=False)},
                    }
                )
                next_pending_ids.append((cid, name))

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": "" if stored_tool_calls else text}
        if stored_tool_calls:
            assistant_msg["tool_calls"] = stored_tool_calls
        self._messages.append(assistant_msg)
        self._pending_tool_call_ids = next_pending_ids

        usage = data.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return ModelTurnResponse(
            tool_calls=tool_calls,
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            thought_tokens=int(comp_details.get("reasoning_tokens") or 0),
            cached_input_tokens=int(prompt_details.get("cached_tokens") or 0),
            latency_ms=round(latency_ms, 2),
            raw_content=msg,
        )


# ---------------------------------------------------------------------------
# Core RUA Agent Loop
# ---------------------------------------------------------------------------


@dataclass
class AgentEpisodeResult:
    termination_reason: str
    model_claimed_outcome: str | None
    model_finish_reason: str | None
    turns: int
    jobs_submitted: int
    jobs_completed: int
    tool_rejections: int
    recovery_attempts: int
    act_skill_invocations: int
    budget: dict[str, Any]
    trace: list[dict[str, Any]]
    error: str | None = None
    tool_mode: str = "low_level"
    prompt_version: str = PROMPT_VERSION_LOW
    detector_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_mode": self.tool_mode,
            "prompt_version": self.prompt_version,
            "detector_version": self.detector_version,
            "termination_reason": self.termination_reason,
            "model_claimed_outcome": self.model_claimed_outcome,
            "model_finish_reason": self.model_finish_reason,
            "turns": self.turns,
            "jobs_submitted": self.jobs_submitted,
            "jobs_completed": self.jobs_completed,
            "tool_rejections": self.tool_rejections,
            "recovery_attempts": self.recovery_attempts,
            "act_skill_invocations": self.act_skill_invocations,
            "budget": self.budget,
            "error": self.error,
            "trace": self.trace,
        }


def build_high_level_tool_declarations() -> list[dict[str, Any]]:
    result = []
    for name, key in (("pick_object", "mark_id"), ("place_object", "zone_id"),
                      ("observe", None), ("rehome", None), ("finish", None), ("stop", None)):
        params = {"type": "OBJECT", "properties": {}}
        if key:
            params.update(properties={key: {"type": "STRING"}}, required=[key])
        result.append(dict(name=name, description=name.replace("_", " "), parameters=params))
    return result


def _pick_steps(
    y,
    x,
    profile,
    *,
    jaw_yaw_deg: float = 0.0,
    z_grasp_mm: float = 18.0,
    z_hover_mm: float = 70.0,
    dz_lift_mm: float = 65.0,
    gripper_opening: float = 0.55,
    object_height_mm: float = 16.0,
    speed_scale: float = 1.0,
):
    if profile == ToolProfile.HYBRID_ACT_SKILL:
        return [ActPickSkillStep(y_norm=y, x_norm=x, max_steps=180)]
    return [MovePixelStep(y_norm=y, x_norm=x, z_above_table_mm=z, object_height_mm=object_height_mm,
                          jaw_yaw_deg=jaw_yaw_deg, gripper_opening=gripper_opening, speed_scale=speed_scale)
            for z in (z_hover_mm, z_grasp_mm)] + [
        GripperStep(gripper_opening=0, speed_scale=speed_scale),
        MoveRelativeStep(dz_mm=dz_lift_mm, speed_scale=speed_scale)]


@dataclass
class _SomState:
    runtime: Any
    grip: str = "empty"
    last: str = "start"
    zones: dict[str, SceneMarkModel] = field(default_factory=dict)
    placed: list[str] = field(default_factory=list)
    zone_ok: dict[str, bool] = field(default_factory=dict)
    zone_verified_xy: dict[str, tuple[float, float]] = field(default_factory=dict)
    zone_bounds: dict[str, tuple[tuple[float, float], tuple[float, float]]] = field(default_factory=dict)
    retried: set[str] = field(default_factory=set)
    bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    polar_bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    bias_obs: int = 0
    home_frame: np.ndarray | None = None
    failed_act_xy: list[tuple[float, float]] = field(default_factory=list)
    failed_geom_xy: list[tuple[float, float]] = field(default_factory=list)
    last_pick_xy: tuple[float, float] | None = None
    last_pick_used_act: bool = False
    last_pick_color: str | None = None
    last_pick_opening: float | None = None
    held_color: str | None = None

    def frame(self, obs):
        get_frame = getattr(self.runtime, "get_last_raw_front_bgr", None)
        if callable(get_frame):
            seq, frame = get_frame()
            if seq == obs.obs_seq and frame is not None:
                return frame.copy()
        front = obs.cameras.get("front")
        return _decode_jpeg_b64(front.jpeg_base64) if front else None

    def _xy_to_pixel(self, xy_mm, obs, object_height_m: float = 0.0):
        backend = getattr(self.runtime, "backend", self.runtime)
        proj_fn = getattr(backend, "table_xy_m_to_pixel_norm", None)
        if not callable(proj_fn):
            return None
        xy = np.asarray(xy_mm, dtype=float).copy()
        for i, (key, default) in enumerate((("x_mm", (120, 340)), ("y_mm", (-200, 200)))):
            lo, hi = obs.workspace_bounds_mm.get(key, default)
            xy[i] = np.clip(xy[i], max(lo, default[0]) + 2, min(hi, default[1]) - 2)
        try:
            return proj_fn(float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, object_height_m=object_height_m)
        except Exception:
            return None

    def _pickable_ids(self, objects):
        """Exclude verified-placed objects first; suppress bare-table white glare without hiding objects whose zone is unseen."""
        colors = {z.approx_color for z in self.zones.values() if z.approx_color != "other"}
        result = []
        for key, obj in objects.items():
            for zid in self.placed:
                zone = self.zones.get(zid)
                if (zone is None or obj.table_xy_mm is None or obj.approx_color == "other"
                        or obj.approx_color != zone.approx_color or self.zone_ok.get(zid) is False):
                    continue
                if zid in self.zone_verified_xy:
                    ref = self.zone_verified_xy[zid]
                    tol = 10.0
                else:
                    ref = zone.table_xy_mm
                    tol = 16.0
                if ref is not None and max(abs(a-b) for a, b in zip(obj.table_xy_mm, ref)) <= tol:
                    break
            else:
                if colors and "white" not in colors and obj.approx_color == "white":
                    continue
                result.append(key)
        return result

    def resolve_grip(self, arm):
        joints = arm.measured_joint_deg
        at_home = all(abs(joints[j] - DEFAULT_HOME_DEG[j]) <= 8 for j in ARM_JOINTS if j in joints)
        backend = getattr(self.runtime, "backend", self.runtime)
        command = getattr(self.runtime, "last_commanded_gripper_pct",
                          getattr(backend, "last_commanded_gripper_pct", None))
        tcp = arm.perceived_tcp_mm
        table_z_fn = getattr(backend, "table_z", None)
        z_above = float(tcp[2]) - (float(table_z_fn(float(tcp[0]) / 1000.0, float(tcp[1]) / 1000.0)) * 1000.0
                                   if callable(table_z_fn) else 0.0)
        held = (not at_home and arm.gripper_opening > .04 and z_above > 40
                and (command is None or command <= 25))
        self.grip = "held" if held else "empty"
        self.held_color = self.last_pick_color if held else None

    def prepare(self, obs, task, annotate, turn):
        marks = obs.scene_marks if obs.som_obs_seq in (None, obs.obs_seq) else []
        objects = {m.id: m for m in marks if m.kind == "object"}
        for m in marks:
            if m.kind != "zone":
                continue
            matched = any(
                (m.approx_color != "other" and z.approx_color == m.approx_color)
                or (
                    z.table_xy_mm is not None
                    and m.table_xy_mm is not None
                    and math.hypot(z.table_xy_mm[0] - m.table_xy_mm[0], z.table_xy_mm[1] - m.table_xy_mm[1]) < 25.0
                )
                for z in self.zones.values()
            )
            if not matched:
                zid = m.id
                if zid in self.zones:
                    idx = 1
                    while f"Z{idx}" in self.zones:
                        idx += 1
                    zid = f"Z{idx}"
                    m = m.model_copy(update={"id": zid})
                self.zones[zid] = m
        joints = obs.arm_state.measured_joint_deg
        at_home = not any(abs(joints[j] - DEFAULT_HOME_DEG[j]) > 5 for j in ARM_JOINTS if j in joints)
        choices = []
        sorting = bool(self.zones) or bool(re.search(r"\b(sort\w*|zones?|bins?)\b", task, re.I))
        pickable_ids = self._pickable_ids(objects)
        if sorting and self.zones:
            def _pick_priority(k: str) -> tuple[int, str]:
                xy = objects[k].table_xy_mm
                if xy is None:
                    return (0, k)
                near_zone = any(
                    z.table_xy_mm is not None
                    and math.hypot(xy[0] - z.table_xy_mm[0], xy[1] - z.table_xy_mm[1]) < 35.0
                    for z in self.zones.values()
                )
                return (1 if near_zone else 0, k)
            pickable_ids.sort(key=_pick_priority)
        if self.grip == "held":
            choices = [f"place {k}" for k in self.zones] if sorting else ["finish"]
        elif self.grip == "uncertain":
            choices = ["observe"]
        else:
            choices = [f"pick {k}" for k in pickable_ids]
            if not at_home:
                choices.append("rehome")
            if not pickable_ids and not self.placed and self.last != "observe":
                choices.append("observe")
            if (sorting and (not pickable_ids or (self.placed and turn >= 10))) or (
                not sorting and not pickable_ids and turn > 1
            ):
                choices.append("finish")
        choices = list(dict.fromkeys(choices + ["stop"]))
        frame = self.frame(obs)
        if frame is not None and self.grip == "empty" and at_home:
            self.home_frame = frame.copy()
        images = {}
        if frame is not None:
            if annotate:
                from rua_arm.perception import render_som_overlay
                image = render_som_overlay(frame, [*objects.values(), *self.zones.values()], output_size=(320, 240))
            else:
                image = cv2.resize(frame, (320, 240))
            images["front"] = _encode_jpeg_b64(image, quality=85)
        zone_labels = " ".join(f"{m.id}:{m.approx_color}_zone" for m in self.zones.values())
        obj_labels = " ".join(f"{m.id}:{m.approx_color}" for m in objects.values())
        unsorted_labels = " ".join(f"{k}:{objects[k].approx_color}" for k in pickable_ids)
        all_labels = " ".join(x for x in (obj_labels, zone_labels) if x)
        held_str = self.held_color or "unknown"
        placed_str = ",".join(self.placed) or "-"
        if self.grip == "uncertain":
            prompt = (
                f"Task: {task}\nState: grip=uncertain placed={placed_str} last={self.last}"
                f"\nMarks: {all_labels}\nGoal: Grip state is uncertain; choose observe to verify."
                f"\nChoose one action: {', '.join(choices)}"
            )
        elif self.grip == "held" and sorting:
            goal = (
                f"Place the held {held_str} object into the matching {held_str}_zone."
                if held_str not in ("unknown", "other")
                else "Place the held object into its matching color zone."
            )
            prompt = (
                f"Task: {task}\nState: grip=held held_color={held_str} placed={placed_str} last={self.last}"
                f"\nZones: {zone_labels}\nGoal: {goal}"
                f"\nChoose one action: {', '.join(choices)}"
            )
        elif self.grip == "held":
            prompt = (
                f"Task: {task}\nState: grip=held held_color={held_str} last={self.last}"
                f"\nMarks: {all_labels}\nGoal: The picked object is lifted and held; choose finish if it matches the task."
                f"\nChoose one action: {', '.join(choices)}"
            )
        elif sorting:
            goal = "All objects are sorted; choose finish." if not pickable_ids else "Pick one unsorted object."
            prompt = (
                f"Task: {task}\nState: grip=empty placed={placed_str} last={self.last}"
                f"\nUnsorted objects: {unsorted_labels or 'none'}\nZones: {zone_labels}\nGoal: {goal}"
                f"\nChoose one action: {', '.join(choices)}"
            )
        else:
            prompt = (
                f"Task: {task}\nState: grip=empty last={self.last}"
                f"\nMarks: {all_labels}\nGoal: Pick the numbered object matching the task."
                f"\nChoose one action: {', '.join(choices)}"
            )
        return objects, choices, images, prompt

    def _choose_geom_yaw(self, mark, xy_mm, obs, prior_geom_fails: int) -> float:
        yaw = None
        if mark is not None:
            projection = getattr(self.runtime, "get_calibration_projection", None)
            if callable(projection):
                frame = self.frame(obs)
                if frame is not None:
                    H, pinhole, size = projection()
                    if H is not None:
                        from rua_arm.perception import estimate_mark_grasp_yaw_deg
                        yaw = estimate_mark_grasp_yaw_deg(frame, mark, H, pinhole, calib_size=size)
        r_mm = math.hypot(float(xy_mm[0]), float(xy_mm[1])) if xy_mm is not None else 999.0
        if yaw is None:
            yaw = 90.0 if r_mm < 186.0 else 0.0
        if prior_geom_fails % 2 == 1:
            yaw = ((yaw + 180.0) % 180.0) - 90.0
        # Near robot base (radial distance R < 186 mm, e.g. Z2), jaw_yaw ~ 0 forces fixed jaw inside IK limit; rotate sideways >= 60 deg.
        if r_mm < 186.0 and abs(yaw) < 60.0:
            yaw = 90.0 if yaw >= 0.0 else -90.0
        return float(np.clip(yaw, -90.0, 90.0))

    def _aligned_roll(self, xy_mm, obs, *, repick=False, axis=None):
        """Solve at contact, then check the same roll through hover, release/close, and post-contact lift."""
        backend = getattr(self.runtime, "backend", None)
        kin = getattr(backend, "kin", None)
        if (xy_mm is None or kin is None or not callable(getattr(kin, "ik", None))
                or not callable(getattr(kin, "jaw_axis_xy", None))
                or not callable(getattr(backend, "table_z", None))
                or not callable(getattr(backend, "floor_clearances_m", None))
                or not callable(getattr(self.runtime, "_jaw_offset_for_opening", None))):
            return 0.0
        joints = getattr(getattr(obs, "arm_state", None), "measured_joint_deg", {})
        if "gripper" not in joints or not all(j in joints for j in ARM_JOINTS):
            return 0.0
        q0 = np.array([joints[j] for j in ARM_JOINTS], dtype=float)
        pct = 38.0 if repick else float(joints["gripper"])
        off = self.runtime._jaw_offset_for_opening(pct / 100, continuous=True)
        x, y = np.asarray(xy_mm, dtype=float) / 1000
        plane = backend.table_z(x, y)
        hover, contact = (.062, .017) if repick else (.075, .018)
        dz_lift = .048 if repick else .055
        tcp_fn = getattr(kin, "tcp", None)
        bounds = getattr(obs, "workspace_bounds_mm", None) or {}
        bx = bounds.get("x_mm", (120., 340.))
        by = bounds.get("y_mm", (-200., 200.))
        bz = bounds.get("z_mm", (4., 260.))

        def solve(q, roll, z):
            return kin.ik([x, y, plane + z], q, roll, ARM_LIMITS, iters=30, jaw_offset_m=off)

        def angle(q):
            vx, vy = kin.jaw_axis_xy(q)
            return math.degrees(math.atan2(vy, vx))

        def feasible(roll):
            q = q0
            for z in (hover, contact):
                q, err, tilt = solve(q, roll, z)
                if err > .006 or tilt > 30:
                    return False
                end_pct = 55.0 if not repick and z == contact else pct
                if min(backend.floor_clearances_m(q, pct if repick else 0., end_pct).values()) < -1e-4:
                    return False
            # Also verify post-contact MoveRelativeStep vertical lift (matches runtime admission).
            if callable(tcp_fn):
                lift_pct = 0.0 if repick else 55.0
                if repick and min(backend.floor_clearances_m(q, pct, 0.0).values()) < -1e-4:
                    return False
                cur_tcp = np.asarray(tcp_fn(q), dtype=float)
                lift_xyz = cur_tcp + np.array([0.0, 0.0, dz_lift], dtype=float)
                lx, ly, lz = lift_xyz * 1000.0
                if not (bx[0] <= lx <= bx[1] and by[0] <= ly <= by[1] and bz[0] <= lz <= bz[1]):
                    return False
                lift_yaw = float(np.clip(q[4], -95.0, 95.0))
                q_lift, l_err, l_tilt = kin.ik(lift_xyz, q, lift_yaw, ARM_LIMITS, iters=30,
                                               point_down=True, jaw_offset_m=(0.0, 0.0, 0.0))
                if l_err > .006 or l_tilt > 30:
                    return False
                cur_clrs = backend.floor_clearances_m(q, lift_pct, lift_pct)
                lift_clrs = backend.floor_clearances_m(q_lift, lift_pct, lift_pct)
                if any(lift_clrs[k] < min(0.0, cur_clrs[k]) - 1e-4 for k in lift_clrs):
                    return False
            return True

        q_ref, _, _ = solve(q0, 0., contact)
        reference = angle(q_ref)
        valid = []
        for step in range(0, 360, 180 if axis is not None else 90):
            target = (axis or 0.) + step
            roll = (target - reference + 180) % 360 - 180
            if abs(roll) > 110:
                continue
            q = q_ref
            for _ in range(5):
                q, _, _ = solve(q, roll, contact)
                delta = (target - angle(q) + 180) % 360 - 180
                if abs(delta) < .01:
                    if abs(roll) <= 95 and feasible(roll):
                        valid.append(round(roll, 4))
                    break
                roll += delta
        if not valid:
            valid = [r for r in (0., 90., -90., 45., -45.) if feasible(r)]
        return min(valid, key=lambda r: abs(r - q0[4]), default=0.)

    def pick_steps(self, mark, retry_info, obs, profile):
        if retry_info is not None:
            xy_raw = retry_info.get("xy_mm")
            self.last_pick_xy = tuple(xy_raw) if xy_raw is not None else None
            self.last_pick_used_act = False
            xy_cmd = retry_info.get("repick_xy", xy_raw)
            pix = self._xy_to_pixel(xy_cmd, obs, object_height_m=0.016) if xy_cmd is not None else None
            y, x = pix if pix is not None else retry_info["yx_norm"]
            yaw = self._aligned_roll(xy_cmd, obs, repick=True, axis=retry_info.get("grasp_world_axis_deg"))
            return _pick_steps(y, x, ToolProfile.GEOMETRIC_ONLY, jaw_yaw_deg=yaw, z_grasp_mm=17.0,
                               z_hover_mm=62.0, dz_lift_mm=48.0, gripper_opening=.38)

        xy = mark.table_xy_mm
        self.last_pick_xy = tuple(xy) if xy is not None else None
        self.last_pick_color = mark.approx_color
        # Avoid repeating an identical deterministic ACT failure at the same location; fall back to geometric pick.
        near_failed_act = (
            xy is not None
            and any(math.hypot(xy[0] - fx, xy[1] - fy) < 25.0 for fx, fy in self.failed_act_xy)
        )
        eff_profile = ToolProfile.GEOMETRIC_ONLY if near_failed_act else profile
        self.last_pick_used_act = eff_profile == ToolProfile.HYBRID_ACT_SKILL
        if eff_profile == ToolProfile.GEOMETRIC_ONLY:
            prior_geom = (
                sum(1 for fx, fy in self.failed_geom_xy if math.hypot(xy[0] - fx, xy[1] - fy) < 25.0)
                if xy is not None
                else 0
            )
            xy_cmd = (np.asarray(xy, dtype=float) - self.bias) if xy is not None else None
            yaw = self._choose_geom_yaw(mark, xy_cmd, obs, prior_geom)
            r_cmd = math.hypot(float(xy_cmd[0]), float(xy_cmd[1])) if xy_cmd is not None else 999.0
            dz = 48.0 if r_cmd < 190.0 else 65.0
            zh = 62.0 if r_cmd < 190.0 else 70.0
            zg = 17.0
            obj_h = 16.0
            g_open = 0.55
            sp = 1.0
            geom_cfg_fn = getattr(getattr(self.runtime, "backend", None), "geometric_pick_defaults", None)
            if callable(geom_cfg_fn):
                gcfg = geom_cfg_fn(mark) or {}
                zh = float(gcfg.get("z_hover_mm", zh))
                zg = float(gcfg.get("z_grasp_mm", zg))
                dz = float(gcfg.get("dz_lift_mm", dz))
                obj_h = float(gcfg.get("object_height_mm", obj_h))
                g_open = float(gcfg.get("gripper_opening", g_open))
                sp = float(gcfg.get("speed_scale", sp))
                yaw = float(gcfg.get("jaw_yaw_deg", yaw))
            if xy_cmd is not None and float(np.linalg.norm(self.bias)) > 1e-3:
                pix = self._xy_to_pixel(xy_cmd, obs, object_height_m=obj_h / 1000.0)
                if pix is not None:
                    return _pick_steps(
                        pix[0], pix[1], eff_profile, jaw_yaw_deg=yaw,
                        z_grasp_mm=zg, z_hover_mm=zh, dz_lift_mm=dz,
                        gripper_opening=g_open, object_height_mm=obj_h, speed_scale=sp,
                    )
            return _pick_steps(
                mark.y_norm, mark.x_norm, eff_profile, jaw_yaw_deg=yaw,
                z_grasp_mm=zg, z_hover_mm=zh, dz_lift_mm=dz,
                gripper_opening=g_open, object_height_mm=obj_h, speed_scale=sp,
            )
        return _pick_steps(mark.y_norm, mark.x_norm, eff_profile)

    @staticmethod
    def _polar_basis(xy_mm):
        """Map radial error (mm) and small pan error (rad) into table XY (mm)."""
        if xy_mm is None:
            return np.eye(2)
        xy = np.asarray(xy_mm, dtype=float)
        if xy.shape != (2,) or not np.all(np.isfinite(xy)):
            return np.eye(2)
        x, y = float(xy[0] - 38.8353), float(xy[1])  # SO-101 shoulder pivot
        radius = math.hypot(x, y)
        if not math.isfinite(radius) or radius < 1.0:
            return np.eye(2)
        return np.array([[x, -y], [y, x]]) @ np.diag([1. / radius, 1.])

    def _place_bias(self, xy_mm):
        if not self.bias_obs:
            return self.bias
        return np.clip(self._polar_basis(xy_mm) @ self.polar_bias, -12., 12.)

    def place_steps(self, zone, obs, *, target_xy_mm=None):
        if zone.table_xy_mm is None and target_xy_mm is None:
            moves = [MovePixelStep(y_norm=zone.y_norm, x_norm=zone.x_norm, object_height_mm=0,
                                   z_above_table_mm=z) for z in (75.0, 18.0)]
        else:
            xy = (
                np.asarray(target_xy_mm, dtype=float)
                if target_xy_mm is not None
                else np.asarray(zone.table_xy_mm, dtype=float) - self._place_bias(zone.table_xy_mm)
            )
            yaw = self._aligned_roll(xy, obs)
            pix = self._xy_to_pixel(xy, obs, object_height_m=0.0)
            if pix is not None:
                moves = [MovePixelStep(y_norm=pix[0], x_norm=pix[1], object_height_mm=0, jaw_yaw_deg=yaw,
                                       z_above_table_mm=z) for z in (75.0, 18.0)]
            else:
                for i, (key, default) in enumerate((("x_mm", (60, 380)), ("y_mm", (-260, 260)))):
                    lo, hi = obs.workspace_bounds_mm.get(key, default)
                    xy[i] = np.clip(xy[i], max(lo, default[0]) + 2, min(hi, default[1]) - 2)
                moves = [MovePoseStep(x_mm=xy[0], y_mm=xy[1], z_mm=z, jaw_yaw_deg=yaw) for z in (75.0, 18.0)]
        return moves + [GripperStep(gripper_opening=0.55, speed_scale=0.5), MoveRelativeStep(dz_mm=55),
                        RehomeStep(open_gripper=True)]

    def update(self, verb, rec):
        receipts = rec.step_receipts
        if not rec.phase.is_terminal or any(r.outcome == KnownCommandOutcome.TIMED_OUT for r in receipts):
            self.grip = "uncertain"
            return False
        if rec.phase != JobRunPhase.COMPLETED or any(
            r.outcome not in (KnownCommandOutcome.COMPLETED, KnownCommandOutcome.STOPPED_SHORT) for r in receipts
        ):
            self.grip = "empty" if verb == "pick" else "uncertain"
            return False
        if verb == "rehome":
            self.grip = "empty"
            self.held_color = None
            return True
        lifted = any(r.action == "move_relative" and r.outcome == KnownCommandOutcome.COMPLETED for r in receipts)
        if verb == "place":
            opened = any(r.action == "gripper" and r.achieved_gripper_opening >= 0.40 for r in receipts)
            self.grip = "empty" if lifted and opened else "uncertain"
            if self.grip == "empty":
                self.held_color = None
            return self.grip == "empty"
        held = False
        pick_open = None
        lift_open = None
        for r in receipts:
            if r.action == "move_relative" and r.outcome == KnownCommandOutcome.COMPLETED:
                lift_open = float(r.achieved_gripper_opening)
        for r in receipts:
            if r.outcome != KnownCommandOutcome.COMPLETED and r.action != "gripper":
                continue
            if r.action == "act_pick_skill":
                held = (r.detail.get("held_verified") is True if isinstance(r.detail, dict)
                        else bool(re.search(r'"held_verified"\s*:\s*true\b', r.detail)))
                if held:
                    pick_open = float(r.achieved_gripper_opening)
            elif r.action == "gripper":
                still_holding = (lift_open is None) or (lift_open > 0.04)
                held = lifted and still_holding and (r.stopped_short or r.achieved_gripper_opening > 0.04)
                if held:
                    pick_open = lift_open if lift_open is not None else float(r.achieved_gripper_opening)
        self.grip = "held" if held else "empty"
        self.held_color = self.last_pick_color if held else None
        self.last_pick_opening = pick_open if held else None
        return held

    def record_place(self, zone, receipts, before, obs):
        zid = zone.id
        self.zone_verified_xy.pop(zid, None)
        self.zone_ok.pop(zid, None)
        transport_receipts = []
        for r in receipts:
            if r.action == "gripper":
                break
            if r.action in ("move_pixel", "move_pose"):
                transport_receipts.append(r)
        dropped = any(
            r.achieved_gripper_opening <= .04
            or (self.last_pick_opening is not None and self.last_pick_opening >= .14
                and r.achieved_gripper_opening <= .06)
            for r in transport_receipts
        )
        if dropped:
            self.zone_ok[zid] = False
            if zid in self.placed:
                self.placed.remove(zid)
            self.last = f"place {zid}:dropped"
            return None
        if self.last_pick_color not in (None, "other", zone.approx_color):
            return None
        if zid not in self.placed:
            self.placed.append(zid)
        return self.recenter(before, obs, zone)

    def recenter(self, before, obs, zone):
        projection = getattr(self.runtime, "get_calibration_projection", None)
        if not callable(projection) or before is None:
            return None
        H, pinhole, size = projection()
        after = self.frame(obs)
        if H is None or after is None:
            return None
        zid = zone.id
        from rua_arm.perception import estimate_placed_object_offset_mm
        est = estimate_placed_object_offset_mm(
            before, after, zone, H, pinhole, calib_size=size, zone_bounds_mm=self.zone_bounds.get(zid)
        )
        if not est or not est.get("detected"):
            # Nothing of the target color appeared in the zone after release -> dropped in transit.
            self.zone_ok[zid] = False
            if zid in self.placed:
                self.placed.remove(zid)
            self.last = f"place {zid}:dropped"
            return None
        if est.get("zone_bounds_mm") is not None and zid not in self.zone_bounds:
            self.zone_bounds[zid] = est["zone_bounds_mm"]
        delta = np.array([est["dx_mm"], est["dy_mm"]])
        err = est["err_mm"]
        signed = est.get("signed_overhang_mm")
        outside = (signed > -1. if signed is not None
                   else err > 7.5 or max(abs(delta)) > 7. or est["overhang"])
        reliable_ok = est.get("margin_reliable", True) or pinhole is None or err <= 6.0
        self.zone_ok[zid] = (not outside) and reliable_ok and err <= 45.
        self.zone_verified_xy.pop(zid, None)
        if self.zone_ok[zid]:
            self.zone_verified_xy[zid] = est["obj_xy_mm"]
        if err > 45.:
            if zid in self.placed:
                self.placed.remove(zid)
            return None
        # Verify the retry too, without learning its deliberate displacement as bias.
        if zid in self.retried:
            return None
        prev_bias = self._place_bias(zone.table_xy_mm).copy()
        if err <= (30. if self.bias_obs == 0 else 20.):
            gain = .55 if self.bias_obs == 0 else .35
            next_local = np.clip(prev_bias + gain * delta, -12., 12.)
            # Accumulate only the accepted local increment in shoulder-polar coordinates.
            self.polar_bias = self.polar_bias + np.linalg.solve(self._polar_basis(zone.table_xy_mm), next_local - prev_bias)
            self.bias = next_local
            self.bias_obs += 1
        if not outside:
            return None
        backend = getattr(self.runtime, "backend", self.runtime)
        limit = getattr(backend, "max_episode_steps", None)
        if limit is not None:
            marks = obs.scene_marks if obs.som_obs_seq in (None, obs.obs_seq) else []
            objects = {m.id: m for m in marks if m.kind == "object"}
            remaining = len({objects[k].approx_color for k in self._pickable_ids(objects)
                             if objects[k].approx_color != zone.approx_color})
            reserve = 160 + 180 * remaining if remaining else 150
            if limit - backend.episode_steps_executed < reserve:
                return None
        self.retried.add(zid)
        repick = np.asarray(est["obj_xy_mm"]) - np.clip(prev_bias + .35 * delta, -8., 8.)
        replace = None
        if zone.table_xy_mm is not None:
            replace = tuple(zone.table_xy_mm - np.clip(prev_bias + .25 * delta, -8., 8.))
        return dict(yx_norm=est["obj_yx_norm"], xy_mm=est["obj_xy_mm"], repick_xy=tuple(repick),
                    retry_place_xy=replace, grasp_world_axis_deg=est.get("grasp_world_axis_deg"))


class RuaAgentRunner:
    """Budget-enforced, whitelist-verified multi-turn Robot-Use Agent loop."""

    def __init__(
        self,
        *,
        model_client: ModelTurnClient,
        tool_profile: ToolProfile = ToolProfile.GEOMETRIC_ONLY,
        budget_config: EpisodeBudgetConfig | None = None,
        strict_whitelist_check: bool = True,
        job_wait_timeout_s: float = 120.0,
        annotate_images: bool = True,
        allow_recovery: bool = True,
        tool_mode: ToolMode = ToolMode.LOW_LEVEL,
        raw_runtime: Any | None = None,
        enable_place_retry: bool = True,
    ) -> None:
        self.tool_mode = ToolMode(tool_mode)
        self.raw_runtime = raw_runtime
        self.enable_place_retry = enable_place_retry
        self.model_client = model_client
        self.tool_profile = tool_profile
        self.budget_config = budget_config or EpisodeBudgetConfig()
        self.strict_whitelist_check = bool(strict_whitelist_check)
        self.job_wait_timeout_s = float(job_wait_timeout_s)
        self.annotate_images = bool(annotate_images)
        self.allow_recovery = bool(allow_recovery)

    def run_episode(
        self,
        *,
        task_instruction: str,
        robot_client: RuaClientProtocol,
        forbidden_leak_sentinels: tuple[str, ...] = (),
        clock_fn: Callable[[], float] | None = None,
    ) -> AgentEpisodeResult:
        now_fn = clock_fn or time.monotonic
        budget = EpisodeBudgetTracker(self.budget_config, started_monotonic_s=now_fn())
        if hasattr(self.model_client, "reset_conversation"):
            self.model_client.reset_conversation()

        # Enable arm and acquire initial whitelisted observation (guarded against transport failure)
        try:
            robot_client.control(ControlCommandRequest(command="enable", reason="episode_start"))
            obs = robot_client.observe(source="current")
        except Exception as exc:
            return AgentEpisodeResult(
                **_versions(self.tool_mode),
                termination_reason="transport_error",
                model_claimed_outcome=None,
                model_finish_reason=None,
                turns=0,
                jobs_submitted=0,
                jobs_completed=0,
                tool_rejections=0,
                recovery_attempts=0,
                act_skill_invocations=0,
                budget=budget.summary(now_monotonic_s=now_fn()),
                trace=[{"turn": 0, "event": "transport_error", "error": str(exc)}],
                error=str(exc),
            )
        last_revision = obs.revision
        last_obs_seq = obs.obs_seq
        outcome_uncertain = False

        system_instruction = build_rua_system_prompt(self.tool_profile)
        init_payload = {
            "task": task_instruction,
            "observation": _low_observation(obs),
        }
        messages: list[dict[str, Any]] = [
            {"role": "user", "text": json.dumps(init_payload, ensure_ascii=False)}
        ]
        pending_images: dict[str, str] = {
            cam: meta.jpeg_base64 for cam, meta in obs.cameras.items()
        }

        trace: list[dict[str, Any]] = []
        turns = 0
        jobs_submitted = 0
        jobs_completed = 0
        tool_rejections = 0
        recovery_attempts = 0
        act_skill_invocations = 0
        needs_recovery = False
        model_claimed_outcome: str | None = None
        model_finish_reason: str | None = None
        termination_reason = "completed"
        error_msg: str | None = None

        som = _SomState(self.raw_runtime) if self.tool_mode == ToolMode.HIGH_LEVEL else None
        choose = getattr(self.model_client, "generate_choice", None)
        while True:
            ok_budget, budget_reason = budget.check_before_request(now_monotonic_s=now_fn(), is_retry=False)
            if not ok_budget:
                termination_reason = budget_reason or "budget_exhausted"
                break

            turns += 1
            if som:
                objects, choices, model_images, prompt = som.prepare(obs, task_instruction, self.annotate_images, turns)
                system_instruction = (
                    "You control a tabletop robot arm via discrete actions. Numbers (1,2,...) mark objects; "
                    "Z1/Z2/Z3 mark color zones. For pick tasks, pick the target object then finish once held. "
                    "For sorting tasks, pick an unsorted object, place it in the zone matching held_color, "
                    "and finish once no unsorted objects remain."
                )
                messages = [{"role": "user", "text": prompt}]
            else:
                model_images = _prepare_model_images(pending_images, annotate=self.annotate_images)
            turn_input = ModelTurnInput(
                turn_index=turns,
                system_instruction=system_instruction,
                task_instruction=task_instruction,
                tool_profile=self.tool_profile,
                messages=list(messages),
                images_jpeg_b64=model_images,
                max_output_tokens=budget.config.max_output_tokens_per_request,
                tool_declarations=build_high_level_tool_declarations() if som else None,
            )

            if self.strict_whitelist_check:
                try:
                    assert_no_privileged_leak(
                        {
                            "system_instruction": turn_input.system_instruction,
                            "task_instruction": turn_input.task_instruction,
                            "messages": turn_input.messages,
                            "camera_names": list(turn_input.images_jpeg_b64.keys()),
                        },
                        forbidden_values=forbidden_leak_sentinels,
                    )
                except AssertionError as exc:
                    termination_reason = "leak_guard_violation"
                    error_msg = str(exc)
                    trace.append({"turn": turns, "event": "leak_guard_violation", "error": error_msg})
                    break

            # Call model with <=1 transient retry (counted in budget, never replaying admitted jobs)
            resp: ModelTurnResponse | None = None
            is_retry = False
            while True:
                try:
                    if som and callable(choose):
                        action, usage = choose(system_instruction=system_instruction, prompt_text=prompt,
                                               images_jpeg_b64=model_images, choices=choices,
                                               max_tokens=min(16, turn_input.max_output_tokens), temperature=0.0)
                        resp = ModelTurnResponse(tool_calls=[ModelToolCall(action, {})],
                            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                            thought_tokens=usage.thought_tokens, cached_input_tokens=usage.cached_input_tokens,
                            latency_ms=usage.latency_ms)
                    else:
                        if som and hasattr(self.model_client, "reset_conversation"):
                            self.model_client.reset_conversation()
                        resp = self.model_client.generate_turn(turn_input)
                    budget.record_request(
                        ok=True,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        thought_tokens=resp.thought_tokens,
                        cached_input_tokens=resp.cached_input_tokens,
                        latency_ms=resp.latency_ms,
                        is_retry=is_retry,
                    )
                    error_msg = None
                    break
                except TransientModelError as exc:
                    budget.record_request(ok=False, is_retry=is_retry, error_code=exc.code)
                    error_msg = str(exc)
                    can_retry, retry_reason = budget.check_before_request(
                        now_monotonic_s=now_fn(), is_retry=True
                    )
                    if can_retry:
                        is_retry = True
                        continue
                    termination_reason = (
                        "rate_limited" if "429" in exc.code or "rate" in exc.code else (retry_reason or "api_error")
                    )
                    resp = None
                    break
                except Exception as exc:
                    code = exc.code if isinstance(exc, ModelApiError) else type(exc).__name__
                    budget.record_request(ok=False, is_retry=is_retry, error_code=code)
                    error_msg = str(exc)
                    termination_reason = "api_error"
                    resp = None
                    break

            if resp is None:
                trace.append({"turn": turns, "event": "model_error", "reason": termination_reason, "error": error_msg})
                break

            if not resp.tool_calls:
                termination_reason = "no_tool_calls"
                trace.append({"turn": turns, "event": "no_tool_calls", "text": resp.text[:400]})
                break

            tool_responses: list[dict[str, Any]] = []
            next_images: dict[str, str] = {}
            motion_jobs_this_turn = 0
            should_stop = False
            step_budget_hit = False

            queue = list(resp.tool_calls)
            if som:
                first = queue[0]
                action = first.name
                if not callable(choose):
                    if first.name == "pick_object":
                        action = f"pick {first.args.get('mark_id', '')}"
                    elif first.name == "place_object":
                        action = f"place {first.args.get('zone_id', '')}"
                    elif first.name not in ("observe", "rehome", "finish", "stop"):
                        action = ""
                if len(queue) != 1 or action not in choices:
                    tool_rejections += 1
                    needs_recovery = True
                    som.last = "invalid_action"
                    trace.append({"turn": turns, "event": "invalid_action", "action": action})
                    if not self.allow_recovery:
                        termination_reason = "no_recovery_halt"
                        break
                    continue
                queue = [ModelToolCall(action, {})]

            while queue:
                call = queue.pop(0)
                cname = call.name
                cargs = dict(call.args or {})
                if som:
                    verb, _, key = cname.partition(" ")
                    som.last = cname
                    if verb == "observe":
                        cname = "observe_robot"
                    elif verb in ("pick", "place", "rehome"):
                        if verb == "pick":
                            retry_info = cargs.get("retry_info")
                            mark = None if retry_info is not None else objects[key]
                            steps = som.pick_steps(mark, retry_info, obs, self.tool_profile)
                        elif verb == "place":
                            zone = som.zones[key]
                            before = som.home_frame if self.enable_place_retry and self.allow_recovery else None
                            steps = som.place_steps(zone, obs, target_xy_mm=cargs.get("target_xy_mm"))
                        else:
                            steps = [RehomeStep(open_gripper=(som.grip == "empty"))]
                        cargs = {"purpose": cname, "steps": steps}
                        cname = "run_job"

                if cname == "finish":
                    model_claimed_outcome = str(cargs.get("outcome", "unknown"))
                    model_finish_reason = str(cargs.get("reason", ""))
                    termination_reason = "model_finish"
                    tool_responses.append(
                        {"name": cname, "response": {"status": "acknowledged", "outcome": model_claimed_outcome}}
                    )
                    should_stop = True
                    break

                if cname == "task_progress":
                    tool_responses.append(
                        {"name": cname, "response": {"status": "recorded", "plan": str(cargs.get("plan", ""))}}
                    )
                    continue

                if cname == "stop":
                    try:
                        st = robot_client.control(
                            ControlCommandRequest(command="stop", reason=str(cargs.get("reason", "agent_stop")))
                        )
                        if som:
                            termination_reason = "model_stop"
                            should_stop = True
                        last_revision = st.revision
                        outcome_uncertain = False
                        tool_responses.append({"name": cname, "response": st.model_dump(mode="json")})
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break
                    continue

                if cname == "observe_robot":
                    src = cargs.get("source", "current")
                    if src not in ("current", "last_job_run"):
                        src = "current"
                    try:
                        obs_now = robot_client.observe(source=src)
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break
                    if som:
                        obs = obs_now
                        arm = obs.arm_state
                        if som.grip == "uncertain" and arm.active_run_id is None:
                            som.resolve_grip(arm)
                    last_revision = obs_now.revision
                    last_obs_seq = obs_now.obs_seq
                    if obs_now.arm_state.active_run_id is None:
                        outcome_uncertain = False
                    next_images.update({k: v.jpeg_base64 for k, v in obs_now.cameras.items()})
                    tool_responses.append({"name": cname, "response": _low_observation(obs_now)})
                    continue

                if cname == "preview_pose":
                    try:
                        raw_poses = [
                            {k: v for k, v in p.items() if v is not None} if isinstance(p, dict) else p
                            for p in (cargs.get("poses") or [])
                        ]
                        preq = PosePreviewRequest.model_validate({"poses": raw_poses})
                    except Exception as exc:
                        tool_rejections += 1
                        needs_recovery = True
                        tool_responses.append(
                            {
                                "name": cname,
                                "response": {"error": str(exc), "rejection_reason": RejectionReason.MALFORMED.value},
                            }
                        )
                        if not self.allow_recovery:
                            termination_reason = "no_recovery_halt"
                            should_stop = True
                            break
                        continue
                    try:
                        pres = robot_client.preview_poses(preq)
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break
                    tool_responses.append(
                        {"name": cname, "response": {"results": [r.model_dump(mode="json") for r in pres]}}
                    )
                    continue

                if cname == "run_job":
                    if not som and motion_jobs_this_turn >= 1:
                        tool_rejections += 1
                        needs_recovery = True
                        tool_responses.append(
                            {
                                "name": cname,
                                "response": {
                                    "rejected": True,
                                    "rejection_reason": RejectionReason.ARM_BUSY.value,
                                    "error": "At most one run_job per turn; re-observe before sending another job.",
                                },
                            }
                        )
                        if not self.allow_recovery:
                            termination_reason = "no_recovery_halt"
                            should_stop = True
                            break
                        continue
                    motion_jobs_this_turn += 1
                    try:
                        raw_steps = [
                            {k: v for k, v in s.items() if v is not None} if isinstance(s, dict) else s
                            for s in (cargs.get("steps") or [])
                        ]
                        jreq = SubmitJobRequest.model_validate(
                            {
                                "request_id": f"req-{uuid.uuid4().hex[:12]}",
                                "purpose": str(cargs.get("purpose", "agent_motion")).strip() or "agent_motion",
                                "expected_revision": last_revision,
                                "obs_seq": last_obs_seq,
                                "steps": raw_steps,
                                "capture_cameras": ["front", "wrist"],
                            }
                        )
                    except Exception as exc:
                        tool_rejections += 1
                        needs_recovery = True
                        tool_responses.append(
                            {
                                "name": cname,
                                "response": {
                                    "rejected": True,
                                    "rejection_reason": RejectionReason.MALFORMED.value,
                                    "error": str(exc),
                                },
                            }
                        )
                        if not self.allow_recovery:
                            termination_reason = "no_recovery_halt"
                            should_stop = True
                            break
                        continue

                    if outcome_uncertain:
                        opens_jaws = any(
                            (float(getattr(st_item, "gripper_opening", None) or 0) > 0.25)
                            or isinstance(st_item, ActPickSkillStep)
                            or (getattr(st_item, "action", None) == "rehome" and bool(getattr(st_item, "open_gripper", True)))
                            for st_item in jreq.steps
                        )
                        if opens_jaws:
                            tool_rejections += 1
                            needs_recovery = True
                            tool_responses.append(
                                {
                                    "name": cname,
                                    "response": {
                                        "rejected": True,
                                        "rejection_reason": RejectionReason.ARM_BUSY.value,
                                        "error": (
                                            "Prior job outcome is uncertain after wait timeout; "
                                            "do not open gripper while potentially carrying. Call observe_robot or stop first."
                                        ),
                                    },
                                }
                            )
                            if not self.allow_recovery:
                                termination_reason = "no_recovery_halt"
                                should_stop = True
                                break
                            continue

                    if needs_recovery:
                        recovery_attempts += 1
                        needs_recovery = False

                    jobs_submitted += 1
                    try:
                        rec, http_status = robot_client.submit_job(jreq)
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break

                    if http_status in (409, 422) or rec.rejection_reason is not None:
                        tool_rejections += 1
                        needs_recovery = True
                        tool_responses.append(
                            {
                                "name": cname,
                                "response": {
                                    "rejected": True,
                                    "http_status": http_status,
                                    "rejection_reason": rec.rejection_reason.value if rec.rejection_reason else None,
                                    "error": rec.error,
                                    "current_revision": rec.end_revision,
                                },
                            }
                        )
                        if rec.end_revision is not None:
                            last_revision = rec.end_revision
                        if som:
                            som.last += ":rejected"
                            if verb == "pick" and som.last_pick_xy is not None:
                                if som.last_pick_used_act:
                                    som.failed_act_xy.append(som.last_pick_xy)
                                else:
                                    som.failed_geom_xy.append(som.last_pick_xy)
                            if self.allow_recovery:
                                try:
                                    obs = robot_client.observe(source="current")
                                    last_revision, last_obs_seq = obs.revision, obs.obs_seq
                                except Exception as exc:
                                    termination_reason, error_msg, should_stop = "transport_error", str(exc), True
                            else:
                                termination_reason, should_stop = "no_recovery_halt", True
                            break
                        if not self.allow_recovery:
                            termination_reason = "no_recovery_halt"
                            should_stop = True
                            break
                        continue

                    try:
                        final_rec = robot_client.wait_job(rec.run_id, timeout_s=self.job_wait_timeout_s)
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break

                    if final_rec is None:
                        final_rec = rec
                    if final_rec.end_revision is not None:
                        last_revision = final_rec.end_revision

                    if not final_rec.phase.is_terminal:
                        outcome_uncertain = True
                        needs_recovery = True
                    elif final_rec.phase == JobRunPhase.COMPLETED:
                        outcome_uncertain = False
                        jobs_completed += 1
                    else:
                        outcome_uncertain = False
                        needs_recovery = True

                    empty_close = False
                    for sr in final_rec.step_receipts:
                        if sr.action == "act_pick_skill":
                            act_skill_invocations += 1
                        if sr.outcome == KnownCommandOutcome.TIMED_OUT:
                            step_budget_hit = True
                        if sr.action == "gripper" and not sr.stopped_short and sr.achieved_gripper_opening <= 0.04:
                            needs_recovery = True
                            empty_close = True

                    try:
                        obs_after = robot_client.observe(
                            source="last_job_run" if not som and final_rec.phase.is_terminal else "current"
                        )
                    except Exception as exc:
                        termination_reason = "transport_error"
                        error_msg = str(exc)
                        should_stop = True
                        break

                    last_revision = obs_after.revision
                    last_obs_seq = obs_after.obs_seq
                    next_images.update({k: v.jpeg_base64 for k, v in obs_after.cameras.items()})
                    resp_payload: dict[str, Any] = {
                        "run_id": final_rec.run_id,
                        "phase": final_rec.phase.value,
                        "error": final_rec.error,
                        "step_receipts": [r.model_dump(mode="json") for r in final_rec.step_receipts],
                        "observation": _low_observation(obs_after),
                    }
                    resp_payload["observation"].pop("last_job_summary", None)
                    if outcome_uncertain:
                        resp_payload["warning"] = (
                            "Wait timed out before job reached a terminal state; call observe_robot or stop before releasing."
                        )
                    tool_responses.append({"name": cname, "response": resp_payload})
                    if som:
                        obs = obs_after
                        success = som.update(verb, final_rec)
                        som.last += ":ok" if success else ":failed"
                        if not success:
                            if verb == "pick" and som.last_pick_xy is not None:
                                if som.last_pick_used_act:
                                    som.failed_act_xy.append(som.last_pick_xy)
                                else:
                                    som.failed_geom_xy.append(som.last_pick_xy)
                            needs_recovery = True
                            queue.clear()
                            if not self.allow_recovery:
                                termination_reason, should_stop = "no_recovery_halt", True
                                break
                        elif verb == "pick" and som.last_pick_xy is not None:
                            for zid in list(som.placed):
                                z = som.zones.get(zid)
                                if (
                                    z is not None
                                    and z.table_xy_mm is not None
                                    and math.hypot(som.last_pick_xy[0] - z.table_xy_mm[0], som.last_pick_xy[1] - z.table_xy_mm[1]) < 25.0
                                ):
                                    som.placed.remove(zid)
                        elif verb == "place":
                            retry_info = som.record_place(zone, final_rec.step_receipts, before, obs)
                            if retry_info is not None:
                                needs_recovery = True
                                trace.append({"turn": turns, "event": "place_retry", "zone": key,
                                              "bias_mm": som.bias.tolist()})
                                queue.extend([
                                    ModelToolCall("pick retry", {"retry_info": retry_info}),
                                    ModelToolCall(f"place {key}", {"target_xy_mm": retry_info.get("retry_place_xy")}),
                                ])
                    if step_budget_hit:
                        termination_reason = "step_budget_exhausted"
                        should_stop = True
                        break
                    if not self.allow_recovery and (final_rec.phase != JobRunPhase.COMPLETED or empty_close):
                        termination_reason = "no_recovery_halt"
                        should_stop = True
                        break
                    continue

                # Unknown tool name
                tool_rejections += 1
                needs_recovery = True
                tool_responses.append(
                    {"name": cname, "response": {"error": f"Unknown tool: {cname!r}"}}
                )
                if not self.allow_recovery:
                    termination_reason = "no_recovery_halt"
                    should_stop = True
                    break

            trace.append(
                {
                    "turn": turns,
                    "cameras_attached": sorted(model_images.keys()),
                    "tool_calls": [{"name": tc.name, "args": tc.args} for tc in resp.tool_calls],
                    "tool_responses": tool_responses,
                    "usage": {
                        "in": resp.input_tokens,
                        "out": resp.output_tokens,
                        "thought": resp.thought_tokens,
                        "latency_ms": resp.latency_ms,
                    },
                }
            )
            if should_stop:
                break

            messages.append({"role": "tool_responses", "responses": tool_responses})
            if not som and len(messages) > 3:
                old = messages[-3]
                old["responses"] = [dict(item, response=_compact_response(item["response"]))
                                    for item in old["responses"]]
            pending_images = next_images

        return AgentEpisodeResult(
            **_versions(self.tool_mode),
            termination_reason=termination_reason,
            model_claimed_outcome=model_claimed_outcome,
            model_finish_reason=model_finish_reason,
            turns=turns,
            jobs_submitted=jobs_submitted,
            jobs_completed=jobs_completed,
            tool_rejections=tool_rejections,
            recovery_attempts=recovery_attempts,
            act_skill_invocations=act_skill_invocations,
            budget=budget.summary(now_monotonic_s=now_fn()),
            trace=trace,
            error=error_msg,
        )


# ---------------------------------------------------------------------------
# Optional ACT v3 Skill Factory (STRICTLY opt-in for hybrid_act_skill profile)
# ---------------------------------------------------------------------------


def _sorting_prompt_box(backend, front, px, py):
    """Gate sorting-only ACT behavior on visible flat zones in this raw frame."""
    prompt_box_fn = getattr(backend, "prompt_box_for_pixel", None)
    if callable(prompt_box_fn):
        return False, prompt_box_fn(front, px, py)
    if callable(getattr(backend, "detect_scene_marks", None)):
        return False, None
    empty = getattr(backend, "empty_table_bgr", None)
    projection = getattr(backend, "get_calibration_projection", None)
    if empty is None or not callable(projection):
        return False, None
    H, pinhole, size = projection()
    if H is None or pinhole is None or size is None:
        return False, None
    from rua_arm.perception import detect_scene_marks
    marks = detect_scene_marks(front, empty, H, pinhole, calib_size=size)
    if not any(m.kind == "zone" for m in marks):
        return False, None
    h, w = front.shape[:2]
    candidates = []
    for m in marks:
        if m.kind != "object":
            continue
        t, l, b, r = np.array(m.bbox_norm) * [h, w, h, w] / 1000.
        inside = l <= px <= r and t <= py <= b
        distance = math.hypot(m.x_norm * w / 1000 - px, m.y_norm * h / 1000 - py)
        if inside or distance <= 24:
            box = (max(0., l-3), max(0., t-3), min(w-1., r+3), min(h-1., b+3))
            candidates.append((not inside, distance, box))
    # If >=2 object boxes overlap at the clicked point, fall back to point-only prompt.
    if sum(1 for c in candidates if not c[0]) > 1:
        return True, None
    return True, min(candidates)[2] if candidates else None


def make_act_v3_skill_runner(
    policy_path: Path | str = ROOT / "logs/act_so101_vprompt_v3/pretrained_model",
    *,
    replan_steps: int = 32,
    home_deg: dict[str, float] | None = None,
    segmenter: Any | None = None,
) -> Callable[[SimRobotBackend, ActPickSkillStep, Callable[[], bool]], StepReceipt]:
    """Build an isolated zero-GT ACT v3/v4 pick skill runner for `HYBRID_ACT_SKILL` runs."""
    import torch
    from eval_sim_policy import (
        _compose_policy_cameras,
        _infer_img_size,
        _pop_cached_action,
        _to_chw_float,
        load_policy,
    )
    from sim_env import ALL_JOINTS
    from visual_prompt_bridge import CrossViewVisualPromptBridge, InitialPrompt

    policy, preprocessor, postprocessor = load_policy(
        str(policy_path),
        device="cpu",
        replan_steps=replan_steps,
    )
    img_size = _infer_img_size(policy)
    if segmenter is None:
        from visual_prompt_bridge import EdgeSAMSegmenter

        segmenter = EdgeSAMSegmenter()
    bridge = CrossViewVisualPromptBridge(segmenter)
    target_home = dict(home_deg or DEFAULT_HOME_DEG)

    def _run_skill(
        backend: SimRobotBackend,
        step: ActPickSkillStep,
        is_fenced: Callable[[], bool],
    ) -> StepReceipt:
        policy.reset()
        max_total_steps = int(step.max_steps)
        steps_done = 0
        slew_steps = 0
        slew_err: str | None = None

        # Safely lift-and-rehome to in-distribution Home pose (with floor clearance guard) before ACT v3 runs
        st_init = backend.read_state()["joint_deg"]
        arm_err = max(abs(float(st_init[j]) - float(target_home[j])) for j in ARM_JOINTS)
        if arm_err > 15.0 and not is_fenced():
            slew_steps, _slew_fenced, slew_err = safe_rehome_backend(
                backend,
                target_home,
                is_fenced=is_fenced,
                max_steps=max_total_steps,
                open_gripper=True,
            )
            steps_done += slew_steps
            if _slew_fenced and not slew_err:
                slew_err = "rehome interrupted"

        floor_error = None
        clearance = getattr(backend, "floor_clearances_m", None)
        previous_grip = float(backend.read_state()["joint_deg"]["gripper"])
        has_descended = False
        held_steps = 0
        empty_steps = 0
        policy_steps = 0
        remaining_steps = max(0, max_total_steps - steps_done)

        if slew_err is None and remaining_steps > 0 and not is_fenced():
            _, frames0, _ = backend.capture_snapshot(("front", "wrist"))
            front0 = frames0["front"]
            h, w = front0.shape[:2]
            px = float(np.clip(step.x_norm, 0.0, 1000.0) / 1000.0 * w)
            py = float(np.clip(step.y_norm, 0.0, 1000.0) / 1000.0 * h)
            has_zones, box = _sorting_prompt_box(backend, front0, px, py)
            prompt = (InitialPrompt(point_xy=(px, py), box_xyxy=box, label="target") if box is not None
                      else InitialPrompt(point_xy=(px, py), label="target"))
            bridge.reset_episode(front0, prompt, backend.calibration)

            on_replan = getattr(backend, "before_skill_replan", None)
            on_replan_audit = getattr(backend, "on_skill_replan", None)
            filter_action = getattr(backend, "filter_skill_action", None)
            map_state = getattr(backend, "map_policy_state", None)
            verify_held = getattr(backend, "is_grasp_held", None)
            verify_empty = getattr(backend, "is_grasp_empty_missed", None)
            hold_freeze_cmd: dict[str, float] | None = None

            for step_i in range(remaining_steps):
                if is_fenced():
                    break
                # Hold the last clamped target once 3 verified lift ticks confirm a solid grasp (prevents late ACT release).
                if held_steps < 3:
                    hold_freeze_cmd = None
                    cached = _pop_cached_action(policy)
                    if cached is not None:
                        with torch.inference_mode():
                            act_out = postprocessor(cached)
                    else:
                        if step_i > 0 and callable(on_replan):
                            on_replan()
                        if is_fenced():
                            break
                        st, cams, _ = backend.capture_snapshot(("front", "wrist"))
                        jdeg = st["joint_deg"]
                        f_mask, w_mask = bridge.update(
                            cams["front"],
                            cams["wrist"],
                            jdeg,
                            is_initial_step=(step_i == 0),
                        )
                        if callable(on_replan_audit):
                            on_replan_audit(step_i, cams["front"], cams["wrist"], f_mask, w_mask, bridge, jdeg, img_size)
                        if is_fenced():
                            break
                        cam1_rgb, cam2_rgb, cam3_rgb = _compose_policy_cameras(
                            cams["front"], cams["wrist"], f_mask, w_mask, img_size
                        )
                        policy_jdeg = map_state(jdeg) if callable(map_state) else jdeg
                        state_vec = np.array([policy_jdeg[j] for j in ALL_JOINTS], dtype=np.float32)
                        raw_obs = {
                            "observation.state": torch.from_numpy(state_vec),
                            "observation.images.camera1": _to_chw_float(cam1_rgb),
                            "observation.images.camera2": _to_chw_float(cam2_rgb),
                            "observation.images.camera3": _to_chw_float(cam3_rgb),
                            "task": "Pick up the highlighted object.",
                        }
                        with torch.inference_mode():
                            batch = preprocessor(raw_obs)
                            act_t = policy.select_action(batch)
                            act_out = postprocessor(act_t)

                    if isinstance(act_out, dict):
                        act_arr = act_out["action"].detach().cpu().numpy().reshape(-1)
                    else:
                        act_arr = act_out.detach().cpu().numpy().reshape(-1)
                    cmd = {j: float(act_arr[i]) for i, j in enumerate(ALL_JOINTS)}
                    if callable(filter_action):
                        try:
                            cmd = filter_action(cmd)
                        except RuntimeError as exc:
                            floor_error = str(exc)
                            break
                    else:
                        cmd = _clamp_joints(cmd)
                elif hold_freeze_cmd is not None:
                    cmd = dict(hold_freeze_cmd)

                if is_fenced():
                    break
                if not callable(filter_action) and callable(clearance):
                    gaps = clearance(np.array([cmd[j] for j in ARM_JOINTS]), previous_grip, cmd["gripper"])
                    if min(gaps.values(), default=0.0) < -0.005:
                        floor_error = f"floor_guard: {gaps}"
                        break
                previous_grip = cmd["gripper"]
                try:
                    backend.step_joints_safe(cmd, steps=1)
                except StepBudgetExceeded as exc:
                    exc.steps_executed = steps_done  # type: ignore[attr-defined]
                    raise
                except RuntimeError as exc:
                    floor_error = str(exc)
                    break
                steps_done += 1
                policy_steps += 1

                # Non-privileged lift-hold stop check: require descend first and active closing resistance
                st_after = backend.read_state()["joint_deg"]
                q5 = np.array([st_after[j] for j in ARM_JOINTS], dtype=float)
                tcp_m = backend.kin.tcp(q5)
                z_above = float(tcp_m[2]) - backend.table_z(float(tcp_m[0]), float(tcp_m[1]))
                if z_above <= 0.035:
                    has_descended = True
                grip_meas = float(st_after["gripper"])
                grip_cmd = float(cmd["gripper"])
                if callable(verify_held):
                    actual_sent_grip = getattr(backend, "last_commanded_gripper_pct", None)
                    eff_grip_cmd = float(actual_sent_grip) if actual_sent_grip is not None else grip_cmd
                    is_held_now, target_held_ticks = verify_held(
                        has_descended=has_descended,
                        z_above_m=z_above,
                        grip_meas=grip_meas,
                        grip_cmd=eff_grip_cmd,
                        step_i=step_i,
                    )
                else:
                    eff_grip_cmd = grip_cmd
                    is_held_now = (
                        has_descended
                        and z_above >= 0.048
                        and grip_cmd <= 18.0
                        and 10.0 <= grip_meas <= 78.0
                        and (grip_meas - grip_cmd) >= 5.0
                    )
                    target_held_ticks = 12
                if is_held_now:
                    held_steps += 1
                    if held_steps >= 3 and callable(filter_action) and hold_freeze_cmd is None:
                        hold_freeze_cmd = {**{j: float(st_after[j]) for j in ARM_JOINTS}, "gripper": eff_grip_cmd}
                    if held_steps >= target_held_ticks:
                        break
                else:
                    held_steps = 0
                if callable(verify_empty):
                    is_empty_miss = bool(
                        verify_empty(
                            has_descended=has_descended,
                            z_above_m=z_above,
                            grip_meas=grip_meas,
                            grip_cmd=eff_grip_cmd,
                            step_i=step_i,
                            held_steps=held_steps,
                        )
                    )
                else:
                    is_empty_miss = bool(
                        has_zones
                        and has_descended
                        and z_above >= 0.048
                        and held_steps == 0
                        and grip_cmd <= 10.0
                        and grip_meas <= 4.0
                    )
                if is_empty_miss:
                    empty_steps += 1
                    if empty_steps >= 6:
                        break
                else:
                    empty_steps = 0

        st_end = backend.read_state()["joint_deg"]
        q5 = np.array([st_end[j] for j in ARM_JOINTS], dtype=float)
        tcp_m = backend.kin.tcp(q5)
        tcp_mm = [round(float(tcp_m[0] * 1000.0), 2), round(float(tcp_m[1] * 1000.0), 2), round(float(tcp_m[2] * 1000.0), 2)]
        ach_open = round(max(0.0, min(1.0, float(st_end["gripper"]) / 100.0)), 4)
        held_verified = held_steps >= 6 and not floor_error and not is_fenced()
        if is_fenced():
            outcome = KnownCommandOutcome.CANCELED
            detail = (
                f'ACT v3 zero-GT skill canceled after {steps_done} steps '
                f'(slew_home_steps={slew_steps}, policy_steps={policy_steps}, "held_verified": false).'
            )
        elif floor_error:
            outcome = KnownCommandOutcome.FAILED
            detail = floor_error
        elif slew_err is not None:
            outcome = KnownCommandOutcome.FAILED
            detail = (
                f'ACT v3 pre-pick safe rehome failed: {slew_err} '
                f'(slew_home_steps={slew_steps}, policy_steps=0, "held_verified": false).'
            )
        elif policy_steps == 0:
            outcome = KnownCommandOutcome.FAILED
            detail = (
                f'ACT v3 pre-pick safe rehome consumed entire max_steps={max_total_steps} budget '
                f'(slew_home_steps={slew_steps}, policy_steps=0, "held_verified": false).'
            )
        else:
            outcome = KnownCommandOutcome.COMPLETED
            detail = (
                f'ACT v3 zero-GT skill executed {steps_done} steps '
                f'(slew_home_steps={slew_steps}, policy_steps={policy_steps}, held_steps={held_steps}, '
                f'"held_verified": {str(held_verified).lower()}).'
            )
        return StepReceipt(
            step_index=0,
            action="act_pick_skill",
            outcome=outcome,
            steps_executed=steps_done,
            achieved_tcp_mm=tcp_mm,
            achieved_gripper_opening=ach_open,
            stopped_short=held_verified,
            detail=detail,
        )

    return _run_skill


# ---------------------------------------------------------------------------
# Independent Physical Evaluators (Pick S4 & Color Sorting)
# ---------------------------------------------------------------------------


def build_pick_s4_episode_spec(
    ep_idx: int,
    *,
    episodes: int = 100,
    unseen_episodes: int = 20,
    base_seed: int = 2000,
) -> dict[str, Any]:
    """Exact bit-for-bit episode spec matching `eval_sim_policy.py` lines 328-343."""
    seen_n = max(0, episodes - unseen_episodes)
    ep_seed = base_seed + int(ep_idx)
    is_unseen = ep_idx >= seen_n
    if is_unseen:
        target = UNSEEN_OBJECTS[(ep_idx - seen_n) % len(UNSEEN_OBJECTS)]
        rng = np.random.default_rng(ep_seed)
        distractors = list(rng.choice(SEEN_OBJECTS, size=int(rng.integers(1, 3)), replace=False))
        active: list[str] | None = [target] + distractors
    else:
        target = SEEN_OBJECTS[ep_idx % len(SEEN_OBJECTS)]
        active = None
    nl_instruction = f"Pick up the {ALL_OBJECTS_CATALOG[target]['en']} and hold it lifted above the table."
    return {
        "episode_index": int(ep_idx),
        "seed": int(ep_seed),
        "is_unseen": bool(is_unseen),
        "target_object": target,
        "active_objects": active,
        "task_instruction": nl_instruction,
    }


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(np.asarray(values, dtype=float), p)), 3)


def _summarize_suite_rows(
    *,
    task_type: Literal["pick_s4", "color_sorting"],
    run_id: str,
    tool_profile: ToolProfile,
    rows: list[dict[str, Any]],
    total_episodes: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    completed_rows = [r for r in rows if r.get("status") != "not_run"]
    not_run_count = sum(1 for r in rows if r.get("status") == "not_run")
    success_count = sum(1 for r in rows if r.get("success") is True)
    act_invocations = sum(int(r.get("act_skill_invocations", 0)) for r in rows)

    wall_times = [float(r["wall_clock_s"]) for r in completed_rows if r.get("wall_clock_s") is not None]
    steps_list = [float(r["physics_steps"]) for r in completed_rows if r.get("physics_steps") is not None]
    failure_reasons: dict[str, int] = {}
    for r in rows:
        if not r.get("success"):
            reason = str(r.get("failure_reason") or "unknown")
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    total_reqs = sum(int(r.get("budget", {}).get("total_requests", 0)) for r in completed_rows)
    total_in_tok = sum(int(r.get("budget", {}).get("total_input_tokens", 0)) for r in completed_rows)
    total_out_tok = sum(int(r.get("budget", {}).get("total_output_tokens", 0)) for r in completed_rows)
    total_thought_tok = sum(int(r.get("budget", {}).get("total_thought_tokens", 0)) for r in completed_rows)
    total_recoveries = sum(int(r.get("recovery_attempts", 0)) for r in completed_rows)

    summary: dict[str, Any] = {
        "run_id": run_id,
        "task_type": task_type,
        "tool_profile": tool_profile.value,
        "zero_shot_claim_valid": bool(tool_profile == ToolProfile.GEOMETRIC_ONLY and act_invocations == 0),
        "act_skill_invocations": act_invocations,
        "total_episodes": int(total_episodes),
        "evaluated_episodes": len(completed_rows),
        "not_run_episodes": not_run_count,
        "suite_complete": bool(not_run_count == 0 and len(rows) == total_episodes),
        "success_count": success_count,
        "success_rate": round(success_count / max(1, total_episodes), 4),
        "p50_wall_clock_s": _percentile(wall_times, 50.0),
        "p95_wall_clock_s": _percentile(wall_times, 95.0),
        "p50_physics_steps": _percentile(steps_list, 50.0),
        "p95_physics_steps": _percentile(steps_list, 95.0),
        "total_model_requests": total_reqs,
        "total_input_tokens": total_in_tok,
        "total_output_tokens": total_out_tok,
        "total_thought_tokens": total_thought_tok,
        "total_recovery_attempts": total_recoveries,
        "failure_reasons": failure_reasons,
    }
    if extra:
        summary.update(extra)
        if summary.get("som_high_level"):
            summary["zero_shot_claim_valid"] = False
    return summary


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    serialized = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with tmp_path.open("w", encoding="utf-8") as fp:
        fp.write(serialized)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def _load_resume_checkpoint(
    resume_file: Path | None,
    *,
    expected_task_type: Literal["pick_s4", "color_sorting"],
    expected_tool_profile: ToolProfile,
    expected_tool_mode: ToolMode = ToolMode.LOW_LEVEL,
    expected_base_seed: int = 2000,
    expected_enable_place_retry: bool = True,
    expected_regime: str,
    expected_model: str | None = None,
    expected_allow_recovery: bool | None = None,
    expected_annotate_images: bool | None = None,
    expected_split: str | None = None,
    expected_suite_sha256: str | None = None,
) -> tuple[str | None, dict[Any, dict[str, Any]]]:
    """Load evaluated episodes from an existing checkpoint after strict metadata verification."""
    if resume_file is None or not resume_file.exists():
        return None, {}
    if resume_file.stat().st_size == 0:
        return None, {}
    try:
        data = json.loads(resume_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Resume checkpoint {resume_file} is corrupt or unreadable ({exc}); "
            "inspect/rename or delete it before resuming."
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(f"Resume checkpoint {resume_file} must contain a JSON object.")
    summary = data.get("summary")
    if not isinstance(summary, dict):
        raise ValueError(f"Resume checkpoint {resume_file} is missing a valid 'summary' object.")
    if summary.get("task_type") != expected_task_type:
        raise ValueError(
            f"Resume checkpoint task_type mismatch: got {summary.get('task_type')!r}, expected {expected_task_type!r}."
        )
    expected = _versions(expected_tool_mode)
    if expected_task_type == "pick_s4":
        expected["base_seed"] = expected_base_seed
    else:
        expected["enable_place_retry"] = expected_enable_place_retry
        if expected_tool_mode == ToolMode.HIGH_LEVEL:
            expected["sorting_controller_version"] = SORTING_CONTROLLER_VERSION
    for key, value in expected.items():
        if key not in summary or summary[key] != value:
            raise ValueError(f"Resume checkpoint {key} mismatch: got {summary.get(key)!r}, expected {value!r}.")
    if summary.get("tool_profile") != expected_tool_profile.value:
        raise ValueError(
            f"Resume checkpoint tool_profile mismatch: got {summary.get('tool_profile')!r}, expected {expected_tool_profile.value!r}."
        )
    if summary.get("regime") != expected_regime:
        raise ValueError(
            f"Resume checkpoint regime mismatch: got {summary.get('regime')!r}, expected {expected_regime!r}."
        )
    if expected_model is not None and summary.get("model") is not None and summary.get("model") != expected_model:
        raise ValueError(
            f"Resume checkpoint model mismatch: got {summary.get('model')!r}, expected {expected_model!r}."
        )
    if (
        expected_allow_recovery is not None
        and "allow_recovery" in summary
        and bool(summary.get("allow_recovery")) != bool(expected_allow_recovery)
    ):
        raise ValueError(
            f"Resume checkpoint allow_recovery mismatch: got {summary.get('allow_recovery')!r}, expected {expected_allow_recovery!r}."
        )
    if (
        expected_annotate_images is not None
        and "annotate_images" in summary
        and bool(summary.get("annotate_images")) != bool(expected_annotate_images)
    ):
        raise ValueError(
            f"Resume checkpoint annotate_images mismatch: got {summary.get('annotate_images')!r}, expected {expected_annotate_images!r}."
        )
    if expected_split is not None and summary.get("split") != expected_split:
        raise ValueError(
            f"Resume checkpoint split mismatch: got {summary.get('split')!r}, expected {expected_split!r}."
        )
    if expected_suite_sha256 is not None and summary.get("suite_sha256") != expected_suite_sha256:
        raise ValueError("Resume checkpoint suite_sha256 mismatch; refusing to mix different suites.")

    completed: dict[Any, dict[str, Any]] = {}
    key_field = "episode_index" if expected_task_type == "pick_s4" else "scene_id"
    for row in data.get("episodes") or []:
        if isinstance(row, dict) and row.get("status") == "evaluated" and key_field in row:
            completed[row[key_field]] = row
    prior_run_id = str(summary.get("run_id") or "").strip() or None
    return prior_run_id, completed


def evaluate_pick_suite(
    *,
    model_client: ModelTurnClient,
    episode_indices: list[int] | None = None,
    tool_profile: ToolProfile = ToolProfile.GEOMETRIC_ONLY,
    budget_config: EpisodeBudgetConfig | None = None,
    clean: bool = False,
    max_steps: int = 200,
    use_http: bool = False,
    job_wait_timeout_s: float = 120.0,
    act_skill_runner: Callable[..., StepReceipt] | None = None,
    stop_on_rate_limit: bool = True,
    base_seed: int = 2000,
    tool_mode: ToolMode = ToolMode.LOW_LEVEL,
    raw_runtime: Any | None = None,
    enable_place_retry: bool = True,
    allow_recovery: bool = True,
    annotate_images: bool = True,
    output_dir: Path | None = None,
    resume_file: Path | None = None,
) -> dict[str, Any]:
    """Independent Pick S4 evaluator with bit-for-bit parity to `eval_sim_policy.py` and optional crash-safe resume."""
    selected = list(range(100)) if episode_indices is None else [int(i) for i in episode_indices]
    regime = "S0_clean" if clean else "S4_full_real"
    model_name = getattr(model_client, "model", None)
    prior_run_id, cached_rows = _load_resume_checkpoint(
        resume_file,
        expected_task_type="pick_s4", expected_base_seed=base_seed,
        expected_tool_profile=tool_profile,
        expected_tool_mode=tool_mode,
        expected_enable_place_retry=enable_place_retry,
        expected_regime=regime,
        expected_model=model_name,
        expected_allow_recovery=allow_recovery,
        expected_annotate_images=annotate_images,
    )
    run_id = prior_run_id or f"pick-{uuid.uuid4().hex[:10]}"
    pert = build_s4_perturbation(clean=clean)
    runner = RuaAgentRunner(
        model_client=model_client,
        tool_profile=tool_profile,
        budget_config=budget_config,
        job_wait_timeout_s=job_wait_timeout_s,
        annotate_images=annotate_images,
        allow_recovery=allow_recovery,
        tool_mode=tool_mode, raw_runtime=raw_runtime, enable_place_retry=enable_place_retry,
    )

    rows_by_idx: dict[int, dict[str, Any]] = {
        ep_idx: cached_rows[ep_idx] for ep_idx in selected if ep_idx in cached_rows
    }

    def _make_not_run_row(ep_idx: int) -> dict[str, Any]:
        spec = build_pick_s4_episode_spec(ep_idx, base_seed=base_seed)
        return {
            "episode_index": ep_idx,
            "seed": spec["seed"],
            "target_object": spec["target_object"],
            "is_unseen": spec["is_unseen"],
            "status": "not_run",
            "success": False,
            "within_160_steps": False,
            "failure_reason": "not_run",
            "act_skill_invocations": 0,
        }

    def _assemble_report() -> dict[str, Any]:
        ordered_rows = [rows_by_idx.get(ep_idx) or _make_not_run_row(ep_idx) for ep_idx in selected]
        seen_rows = [r for r in ordered_rows if not r["is_unseen"]]
        unseen_rows = [r for r in ordered_rows if r["is_unseen"]]
        within_160_count = sum(1 for r in ordered_rows if r.get("within_160_steps") is True)
        summary = _summarize_suite_rows(
            task_type="pick_s4",
            run_id=run_id,
            tool_profile=tool_profile,
            rows=ordered_rows,
            total_episodes=len(selected),
            extra={
                **_versions(tool_mode),
                "som_high_level": tool_mode == ToolMode.HIGH_LEVEL,
                "sorting_controller_version": SORTING_CONTROLLER_VERSION if tool_mode == ToolMode.HIGH_LEVEL else None,
                "enable_place_retry": enable_place_retry,
                "model": model_name,
                "regime": regime,
                "allow_recovery": bool(allow_recovery),
                "annotate_images": bool(annotate_images),
                "base_seed": base_seed,
                "within_160_steps_count": within_160_count,
                "within_160_steps_rate": round(within_160_count / max(1, len(selected)), 4),
                "seen_success": f"{sum(1 for r in seen_rows if r['success'])}/{len(seen_rows)}",
                "unseen_success": f"{sum(1 for r in unseen_rows if r['success'])}/{len(unseen_rows)}",
            },
        )
        return {"summary": summary, "episodes": ordered_rows}

    quota_halted = False
    consecutive_infra_errors = 0
    with SO101SimEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=base_seed) as env:
        backend = SimRobotBackend(env, max_episode_steps=max_steps)
        runtime = RuaRuntime(backend, tool_profile=tool_profile, act_skill_runner=act_skill_runner)
        if raw_runtime is None:
            runner.raw_runtime = runtime
        server: RuaHttpServer | None = None
        client: RuaClientProtocol = runtime
        if use_http:
            server = RuaHttpServer(runtime, host="127.0.0.1", port=0)
            server.start()
            client = RuaHttpClient(server.base_url, timeout_s=max(60.0, float(job_wait_timeout_s) + 30.0))

        try:
            for pos, ep_idx in enumerate(selected, 1):
                if ep_idx in rows_by_idx:
                    continue
                spec = build_pick_s4_episode_spec(ep_idx, base_seed=base_seed)
                if quota_halted:
                    rows_by_idx[ep_idx] = _make_not_run_row(ep_idx)
                    continue

                # Stop any running job cleanly BEFORE resetting the MuJoCo scene
                runtime.reset_episode()

                # Reset MuJoCo scene bit-for-bit on the actor thread
                def _reset_scene() -> None:
                    env.reset(
                        seed=spec["seed"],
                        target_object=spec["target_object"],
                        active_objects=spec["active_objects"],
                        home_deg=DEFAULT_HOME_DEG,
                    )

                backend.run_on_actor(_reset_scene)

                # Independent evaluator-only physical grasp state (never exposed to agent/runtime!)
                eval_state = {
                    "sustained_ok": 0,
                    "succeeded": False,
                    "success_step": None,
                    "max_lift_m": 0.0,
                }
                target_name = spec["target_object"]

                def _on_step(step_num: int) -> None:
                    gt = env.check_grasp_success(target_name, min_lift_m=0.040)
                    eval_state["max_lift_m"] = max(eval_state["max_lift_m"], float(gt["lift_cm"]) / 100.0)
                    if gt["success"]:
                        eval_state["sustained_ok"] += 1
                        if eval_state["sustained_ok"] >= 6 and not eval_state["succeeded"]:
                            eval_state["succeeded"] = True
                            eval_state["success_step"] = step_num
                    else:
                        eval_state["sustained_ok"] = 0

                backend.reset_episode_state(max_episode_steps=max_steps, step_observer=_on_step)

                t0 = time.perf_counter()
                ep_res = runner.run_episode(
                    task_instruction=spec["task_instruction"],
                    robot_client=client,
                    forbidden_leak_sentinels=(target_name,),
                )
                wall_s = round(time.perf_counter() - t0, 3)

                phys_success = bool(eval_state["succeeded"])
                within_160 = bool(
                    phys_success
                    and eval_state["success_step"] is not None
                    and int(eval_state["success_step"]) <= 160
                )
                if phys_success:
                    failure_reason = None
                elif ep_res.termination_reason in (
                    "rate_limited",
                    "api_error",
                    "max_retries_exhausted",
                    "transport_error",
                    "wall_clock_timeout",
                    "max_requests_exhausted",
                    "max_input_tokens_exhausted",
                    "max_output_tokens_exhausted",
                    "step_budget_exhausted",
                    "no_recovery_halt",
                    "leak_guard_violation",
                ):
                    failure_reason = ep_res.termination_reason
                else:
                    failure_reason = "physical_failure"

                act_calls = max(int(ep_res.act_skill_invocations), int(runtime.act_skill_invocations))
                row = {
                    "episode_index": ep_idx,
                    "seed": spec["seed"],
                    "target_object": target_name,
                    "is_unseen": spec["is_unseen"],
                    "status": "evaluated",
                    "success": phys_success,
                    "within_160_steps": within_160,
                    "success_step": eval_state["success_step"],
                    "max_lift_cm": round(eval_state["max_lift_m"] * 100.0, 2),
                    "physics_steps": backend.episode_steps_executed,
                    "wall_clock_s": wall_s,
                    "failure_reason": failure_reason,
                    "termination_reason": ep_res.termination_reason,
                    "model_claimed_outcome": ep_res.model_claimed_outcome,
                    "turns": ep_res.turns,
                    "jobs_submitted": ep_res.jobs_submitted,
                    "jobs_completed": ep_res.jobs_completed,
                    "tool_rejections": ep_res.tool_rejections,
                    "recovery_attempts": ep_res.recovery_attempts,
                    "act_skill_invocations": act_calls,
                    "budget": ep_res.budget,
                    "error": ep_res.error,
                    "trace": ep_res.trace,
                }
                rows_by_idx[ep_idx] = row
                eval_done = sum(1 for r in rows_by_idx.values() if r.get("status") == "evaluated")
                ok_done = sum(1 for r in rows_by_idx.values() if r.get("success") is True)
                print(
                    f"[Pick ep={ep_idx:3d} | {pos}/{len(selected)}] "
                    f"{'PASS' if phys_success else f'FAIL({failure_reason})'} "
                    f"obj={target_name} lift={row['max_lift_cm']:.1f}cm steps={row['physics_steps']} "
                    f"turns={row['turns']} {wall_s:.1f}s | cum={ok_done}/{eval_done} ({100.0*ok_done/max(1,eval_done):.1f}%)",
                    file=sys.stderr,
                )
                if resume_file is not None:
                    _atomic_write_json(resume_file, _assemble_report())

                if ep_res.termination_reason in ("api_error", "max_retries_exhausted", "transport_error"):
                    consecutive_infra_errors += 1
                else:
                    consecutive_infra_errors = 0

                if stop_on_rate_limit and (
                    ep_res.termination_reason == "rate_limited"
                    or consecutive_infra_errors >= 3
                    or (
                        ep_res.termination_reason == "api_error"
                        and ep_res.error is not None
                        and any(tok in ep_res.error for tok in ("401", "402", "403", "API_KEY_INVALID"))
                    )
                ):
                    quota_halted = True
        finally:
            if server is not None:
                server.stop()
            runtime.close()

    report = _assemble_report()
    if resume_file is not None:
        _atomic_write_json(resume_file, report)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out / f"{run_id}.json", report)
    return report


def evaluate_sorting_suite(
    *,
    model_client: ModelTurnClient,
    split: Literal["dev", "eval"] = "dev",
    scene_indices: list[int] | None = None,
    suite_path: Path = DEFAULT_SORTING_SUITE_PATH,
    tool_profile: ToolProfile = ToolProfile.GEOMETRIC_ONLY,
    budget_config: EpisodeBudgetConfig | None = None,
    clean: bool = False,
    max_steps: int | None = None,
    use_http: bool = False,
    job_wait_timeout_s: float = 120.0,
    act_skill_runner: Callable[..., StepReceipt] | None = None,
    stop_on_rate_limit: bool = True,
    tool_mode: ToolMode = ToolMode.LOW_LEVEL,
    raw_runtime: Any | None = None,
    enable_place_retry: bool = True,
    allow_recovery: bool = True,
    annotate_images: bool = True,
    output_dir: Path | None = None,
    resume_file: Path | None = None,
) -> dict[str, Any]:
    """Independent Color-Sorting evaluator over SHA-256-verified `sorting_suite.json` with crash-safe resume."""
    if max_steps is None:
        max_steps = 1200 if tool_mode == ToolMode.HIGH_LEVEL else 600
    suite = load_and_verify_sorting_suite(suite_path)
    scenes = list(suite[split])
    selected = list(range(len(scenes))) if scene_indices is None else [int(i) for i in scene_indices]
    regime = "S0_clean" if clean else "S4_full_real"
    model_name = getattr(model_client, "model", None)
    prior_run_id, cached_rows = _load_resume_checkpoint(
        resume_file,
        expected_task_type="color_sorting",
        expected_tool_profile=tool_profile,
        expected_tool_mode=tool_mode,
        expected_enable_place_retry=enable_place_retry,
        expected_regime=regime,
        expected_model=model_name,
        expected_allow_recovery=allow_recovery,
        expected_annotate_images=annotate_images,
        expected_split=split,
        expected_suite_sha256=suite["sha256"],
    )
    run_id = prior_run_id or f"sort-{split}-{uuid.uuid4().hex[:8]}"
    pert = build_s4_perturbation(clean=clean)
    runner = RuaAgentRunner(
        model_client=model_client,
        tool_profile=tool_profile,
        budget_config=budget_config,
        job_wait_timeout_s=job_wait_timeout_s,
        annotate_images=annotate_images,
        allow_recovery=allow_recovery,
        tool_mode=tool_mode, raw_runtime=raw_runtime, enable_place_retry=enable_place_retry,
    )

    rows_by_id: dict[str, dict[str, Any]] = {
        scenes[idx]["scene_id"]: cached_rows[scenes[idx]["scene_id"]]
        for idx in selected
        if scenes[idx]["scene_id"] in cached_rows
    }

    def _make_not_run_row(scene: dict[str, Any]) -> dict[str, Any]:
        return {
            "scene_id": scene["scene_id"],
            "seed": scene["seed"],
            "num_objects": scene["num_objects"],
            "status": "not_run",
            "success": False,
            "per_object_accuracy": 0.0,
            "failure_reason": "not_run",
            "act_skill_invocations": 0,
        }

    def _assemble_report() -> dict[str, Any]:
        ordered_rows = [
            rows_by_id.get(scenes[idx]["scene_id"]) or _make_not_run_row(scenes[idx])
            for idx in selected
        ]
        per_obj_accs = [float(r["per_object_accuracy"]) for r in ordered_rows]
        summary = _summarize_suite_rows(
            task_type="color_sorting",
            run_id=run_id,
            tool_profile=tool_profile,
            rows=ordered_rows,
            total_episodes=len(selected),
            extra={
                **_versions(tool_mode),
                "som_high_level": tool_mode == ToolMode.HIGH_LEVEL,
                "sorting_controller_version": SORTING_CONTROLLER_VERSION if tool_mode == ToolMode.HIGH_LEVEL else None,
                "enable_place_retry": enable_place_retry,
                "model": model_name,
                "split": split,
                "suite_sha256": suite["sha256"],
                "regime": regime,
                "allow_recovery": bool(allow_recovery),
                "annotate_images": bool(annotate_images),
                "mean_per_object_accuracy": round(float(np.mean(per_obj_accs)) if per_obj_accs else 0.0, 4),
            },
        )
        return {"summary": summary, "episodes": ordered_rows}

    quota_halted = False
    consecutive_infra_errors = 0
    with SO101SortingEnv(perturbation=pert, width=320, height=240, control_hz=20, seed=3000) as env:
        backend = SimRobotBackend(env, max_episode_steps=max_steps)
        runtime = RuaRuntime(backend, tool_profile=tool_profile, act_skill_runner=act_skill_runner)
        if raw_runtime is None:
            runner.raw_runtime = runtime
        server: RuaHttpServer | None = None
        client: RuaClientProtocol = runtime
        if use_http:
            server = RuaHttpServer(runtime, host="127.0.0.1", port=0)
            server.start()
            client = RuaHttpClient(server.base_url, timeout_s=max(60.0, float(job_wait_timeout_s) + 30.0))

        try:
            for pos, idx in enumerate(selected, 1):
                scene = scenes[idx]
                sid = str(scene["scene_id"])
                if sid in rows_by_id:
                    continue
                if quota_halted:
                    rows_by_id[sid] = _make_not_run_row(scene)
                    continue

                # Stop any running job cleanly BEFORE resetting the MuJoCo sorting scene
                runtime.reset_episode()

                def _reset_sort_scene() -> None:
                    env.reset_sorting(scene, home_deg=DEFAULT_HOME_DEG)

                backend.run_on_actor(_reset_sort_scene)

                eval_state: dict[str, Any] = {
                    "last_eval": None,
                    "achieved_success": False,
                    "success_step": None,
                    "success_eval": None,
                }

                def _on_step(step_num: int) -> None:
                    res = env.evaluate_sorting_step()
                    eval_state["last_eval"] = res
                    if res["scene_success"] and not eval_state["achieved_success"]:
                        eval_state["achieved_success"] = True
                        eval_state["success_step"] = step_num
                        eval_state["success_eval"] = res

                backend.reset_episode_state(max_episode_steps=max_steps, step_observer=_on_step)

                t0 = time.perf_counter()
                sentinels = tuple(str(obj["name"]) for obj in scene["objects"])
                ep_res = runner.run_episode(
                    task_instruction=str(scene["task"]),
                    robot_client=client,
                    forbidden_leak_sentinels=sentinels,
                )

                # Hold up to 12 ticks (0.6 s @ 20 Hz) post-finish ONLY if arm is still powered so a just-released scene can prove 0.5s stability
                if not eval_state["achieved_success"] and backend.is_powered and backend.episode_steps_executed < max_steps:
                    hold_pose = backend.read_state()["joint_deg"]
                    remaining = min(12, max_steps - backend.episode_steps_executed)
                    for _ in range(remaining):
                        try:
                            backend.step_joints_safe(hold_pose, steps=1)
                        except (StepBudgetExceeded, RuntimeError):
                            break
                        if eval_state["achieved_success"]:
                            break

                wall_s = round(time.perf_counter() - t0, 3)
                final_eval = eval_state["success_eval"] or eval_state["last_eval"]
                if final_eval is None:
                    final_eval = backend.run_on_actor(lambda: env.evaluate_sorting_step(dt_s=0.0))
                scene_success = bool(eval_state["achieved_success"] or final_eval["scene_success"])
                per_obj_acc = 1.0 if scene_success else float(final_eval["per_object_accuracy_now"])

                if scene_success:
                    failure_reason = None
                elif ep_res.termination_reason in (
                    "rate_limited",
                    "api_error",
                    "max_retries_exhausted",
                    "transport_error",
                    "wall_clock_timeout",
                    "max_requests_exhausted",
                    "max_input_tokens_exhausted",
                    "max_output_tokens_exhausted",
                    "step_budget_exhausted",
                    "no_recovery_halt",
                    "leak_guard_violation",
                ):
                    failure_reason = ep_res.termination_reason
                else:
                    failure_reason = "physical_failure"

                act_calls = max(int(ep_res.act_skill_invocations), int(runtime.act_skill_invocations))
                row = {
                    "scene_id": sid,
                    "seed": scene["seed"],
                    "num_objects": scene["num_objects"],
                    "status": "evaluated",
                    "success": scene_success,
                    "success_step": eval_state["success_step"],
                    "per_object_accuracy": round(per_obj_acc, 4),
                    "stable_duration_s": final_eval["stable_duration_s"],
                    "per_object_details": final_eval["per_object_details"],
                    "physics_steps": backend.episode_steps_executed,
                    "wall_clock_s": wall_s,
                    "failure_reason": failure_reason,
                    "termination_reason": ep_res.termination_reason,
                    "model_claimed_outcome": ep_res.model_claimed_outcome,
                    "turns": ep_res.turns,
                    "jobs_submitted": ep_res.jobs_submitted,
                    "jobs_completed": ep_res.jobs_completed,
                    "tool_rejections": ep_res.tool_rejections,
                    "recovery_attempts": ep_res.recovery_attempts,
                    "act_skill_invocations": act_calls,
                    "budget": ep_res.budget,
                    "error": ep_res.error,
                    "trace": ep_res.trace,
                }
                rows_by_id[sid] = row
                eval_done = sum(1 for r in rows_by_id.values() if r.get("status") == "evaluated")
                ok_done = sum(1 for r in rows_by_id.values() if r.get("success") is True)
                print(
                    f"[Sort {sid} | {pos}/{len(selected)}] "
                    f"{'PASS' if scene_success else f'FAIL({failure_reason})'} "
                    f"acc={row['per_object_accuracy']:.2f} steps={row['physics_steps']} "
                    f"turns={row['turns']} {wall_s:.1f}s | cum={ok_done}/{eval_done} ({100.0*ok_done/max(1,eval_done):.1f}%)",
                    file=sys.stderr,
                )
                if resume_file is not None:
                    _atomic_write_json(resume_file, _assemble_report())

                if ep_res.termination_reason in ("api_error", "max_retries_exhausted", "transport_error"):
                    consecutive_infra_errors += 1
                else:
                    consecutive_infra_errors = 0

                if stop_on_rate_limit and (
                    ep_res.termination_reason == "rate_limited"
                    or consecutive_infra_errors >= 3
                    or (
                        ep_res.termination_reason == "api_error"
                        and ep_res.error is not None
                        and any(tok in ep_res.error for tok in ("401", "402", "403", "API_KEY_INVALID"))
                    )
                ):
                    quota_halted = True
        finally:
            if server is not None:
                server.stop()
            runtime.close()

    report = _assemble_report()
    if resume_file is not None:
        _atomic_write_json(resume_file, report)
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(out / f"{run_id}.json", report)
    return report


# ---------------------------------------------------------------------------
# Stage 1 Deterministic Local Simulation & HTTP Protocol Smoke Test
# ---------------------------------------------------------------------------


def run_stage1_sim_smoke(output_path: Path | None = None) -> dict[str, Any]:
    """Run no-API Stage 1 end-to-end check over loopback HTTP + MuJoCo dual RGB."""
    t0 = time.perf_counter()
    suite = load_and_verify_sorting_suite(DEFAULT_SORTING_SUITE_PATH)
    scene0 = suite["dev"][0]

    with SO101SortingEnv(perturbation=build_s4_perturbation(clean=False), width=320, height=240, control_hz=20, seed=3000) as env:
        env.reset_sorting(scene0, home_deg=DEFAULT_HOME_DEG)
        backend = SimRobotBackend(env)
        runtime = RuaRuntime(backend, tool_profile=ToolProfile.GEOMETRIC_ONLY)
        with RuaHttpServer(runtime, host="127.0.0.1", port=0) as srv:
            client = RuaHttpClient(srv.base_url)

            health = client.health()
            st_en = client.control("enable")
            obs0 = client.observe("current")
            assert_no_privileged_leak(
                obs0.to_concise_model_dict(),
                forbidden_values=tuple(o["name"] for o in scene0["objects"]),
            )

            previews = client.preview_poses(
                PosePreviewRequest.model_validate(
                    {
                        "poses": [
                            {"x_mm": 210.0, "y_mm": 0.0, "z_mm": 70.0, "approach": "down"},
                            {"x_mm": 370.0, "y_mm": 250.0, "z_mm": 20.0, "approach": "down"},
                        ]
                    }
                )
            )

            # Submit short job over HTTP, intentionally construct a fresh client (disconnect/reconnect test)
            jreq = SubmitJobRequest.model_validate(
                {
                    "request_id": f"smoke-{uuid.uuid4().hex[:8]}",
                    "purpose": "Stage 1 HTTP typed-job hover & gripper smoke",
                    "expected_revision": obs0.revision,
                    "steps": [
                        {"action": "move_pose", "x_mm": 210.0, "y_mm": 0.0, "z_mm": 75.0, "gripper_opening": 0.6},
                        {"action": "gripper", "gripper_opening": 0.15},
                    ],
                }
            )
            admitted, code_admit = client.submit_job(jreq)
            replay, code_replay = client.submit_job(jreq)
            reconnected = RuaHttpClient(srv.base_url)
            final = reconnected.wait_job(admitted.run_id, timeout_s=20.0)
            assert final is not None
            obs1 = reconnected.observe("last_job_run")
            st_stop = reconnected.control("stop")
            st_dis = reconnected.control("disable")

        runtime.close()

    report = {
        "kind": "stage1_http_typed_job_smoke",
        "model_calls": 0,
        "sorting_suite_sha256": suite["sha256"],
        "initial_health": health,
        "enabled_mode": st_en.mode.value,
        "cameras_captured": sorted(obs0.cameras.keys()),
        "preview_reachable": [p.reachable for p in previews],
        "submit_http_status": code_admit,
        "idempotent_replay_status": code_replay,
        "idempotent_same_run_id": admitted.run_id == replay.run_id,
        "final_job_phase": final.phase.value,
        "step_receipts": [r.model_dump(mode="json") for r in final.step_receipts],
        "last_job_run_cameras": sorted(obs1.cameras.keys()),
        "stop_mode": st_stop.mode.value,
        "disable_mode": st_dis.mode.value,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "result": "PASS" if final.phase == JobRunPhase.COMPLETED and code_admit == 202 and code_replay == 200 else "FAIL",
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-ARM101 RUA runner and evaluators.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-sim", action="store_true", help="Run zero-API Stage 1 HTTP+MuJoCo smoke test")
    mode.add_argument("--eval-pick", action="store_true", help="Run Gemini Pick S4 evaluator")
    mode.add_argument("--eval-sort", action="store_true", help="Run Gemini Color-Sorting evaluator")

    parser.add_argument("--tool-mode", choices=[m.value for m in ToolMode], default="low_level")
    parser.add_argument("--base-seed", type=int)
    parser.add_argument("--dev-pick", action="store_true")
    parser.add_argument("--no-place-retry", action="store_true")
    parser.add_argument("--episodes", type=str, default=None, help="Comma-separated indices or 'all' (e.g. '0,1,2')")
    parser.add_argument("--split", choices=("dev", "eval"), default="dev", help="Sorting suite split")
    parser.add_argument(
        "--tool-profile",
        choices=(ToolProfile.GEOMETRIC_ONLY.value, ToolProfile.HYBRID_ACT_SKILL.value),
        default=ToolProfile.GEOMETRIC_ONLY.value,
    )
    parser.add_argument("--backend", choices=("gemini", "openai"), default="gemini", help="Model backend ('gemini' or OpenAI-compatible vLLM/SGLang 'openai')")
    parser.add_argument("--model", type=str, default=None, help="Override model ID (e.g. 'Qwen/Qwen3-VL-8B-Instruct' or 'gemini-robotics-er-2-preview')")
    parser.add_argument("--openai-base-url", type=str, default=os.environ.get("RUA_OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL), help="OpenAI-compatible base URL (for --backend openai)")
    parser.add_argument("--openai-api-key", type=str, default=os.environ.get("RUA_OPENAI_API_KEY", "EMPTY"), help="Bearer token for --backend openai (default EMPTY for local vLLM)")
    parser.add_argument("--openai-timeout-s", type=float, default=120.0, help="HTTP timeout (s) for --backend openai")
    parser.add_argument("--max-image-turns", type=int, default=2, help="Max recent image turns retained in model context (default 2)")
    parser.add_argument("--min-request-interval-s", type=float, default=0.0, help="Optional pacing interval (s) between model API calls")
    parser.add_argument("--max-requests", type=int, default=12, help="Per-episode max model requests (default 12)")
    parser.add_argument("--max-wall-clock-s", type=float, default=180.0, help="Per-episode max wall-clock seconds (default 180.0)")
    parser.add_argument("--max-input-tokens", type=int, default=80_000, help="Per-episode max cumulative input tokens (default 80000)")
    parser.add_argument("--no-recovery", action="store_true", help="Disable retry/recovery on rejected/failed/empty-close jobs (ablation)")
    parser.add_argument("--no-annotate", action="store_true", help="Disable 2D visual grid overlays on model camera images")
    parser.add_argument("--clean", action="store_true", help="Use clean S0 sim instead of S4 perturbations")
    parser.add_argument("--use-http", action="store_true", help="Route agent tool calls through loopback RuaHttpServer")
    parser.add_argument("--job-wait-timeout-s", type=float, default=120.0, help="Seconds to wait for each submitted robot job before marking outcome uncertain (default 120.0)")
    parser.add_argument("--resume-file", type=Path, default=None, help="Crash-safe per-episode checkpoint JSON (resumes unfinished episodes automatically)")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (smoke) or directory (eval)")
    args = parser.parse_args()

    if args.smoke_sim:
        rep = run_stage1_sim_smoke(args.output)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep["result"] == "PASS" else 1

    if args.dev_pick and not args.eval_pick:
        parser.error("--dev-pick requires --eval-pick")
    if args.episodes is None:
        args.episodes = ",".join(map(str, range(10))) if args.dev_pick else "0"
    indices = None if args.episodes.strip().lower() == "all" else [int(x.strip()) for x in args.episodes.split(",") if x.strip()]
    profile = ToolProfile(args.tool_profile)
    budget_cfg = EpisodeBudgetConfig(
        max_requests=args.max_requests,
        max_wall_clock_s=args.max_wall_clock_s,
        max_total_input_tokens=args.max_input_tokens,
    )
    if profile == ToolProfile.HYBRID_ACT_SKILL:
        act_cfg = ROOT / "logs/act_so101_vprompt_v3/pretrained_model/config.json"
        if not act_cfg.is_file():
            raise FileNotFoundError(
                f"ACT v3 checkpoint missing at {act_cfg}. Pack the Colab bundle with --include-act "
                "or run with --tool-profile geometric_only."
            )
    act_runner = make_act_v3_skill_runner() if profile == ToolProfile.HYBRID_ACT_SKILL else None
    client: ModelTurnClient
    if args.backend == "openai":
        client = OpenAICompatibleModelClient(
            model=args.model or DEFAULT_OPENAI_MODEL,
            base_url=args.openai_base_url,
            api_key=args.openai_api_key,
            max_image_turns=args.max_image_turns,
            timeout_s=args.openai_timeout_s,
            min_request_interval_s=args.min_request_interval_s,
        )
    else:
        client = GeminiGenAIClient(
            model=args.model,
            max_image_turns=args.max_image_turns,
            min_request_interval_s=args.min_request_interval_s,
        )

    if args.eval_pick:
        rep = evaluate_pick_suite(
            model_client=client,
            episode_indices=indices,
            base_seed=args.base_seed if args.base_seed is not None else (1000 if args.dev_pick else 2000),
            tool_profile=profile,
            tool_mode=ToolMode(args.tool_mode),
            enable_place_retry=not args.no_place_retry,
            budget_config=budget_cfg,
            clean=args.clean,
            use_http=args.use_http,
            job_wait_timeout_s=args.job_wait_timeout_s,
            act_skill_runner=act_runner,
            allow_recovery=not args.no_recovery,
            annotate_images=not args.no_annotate,
            output_dir=args.output,
            resume_file=args.resume_file,
        )
    else:
        rep = evaluate_sorting_suite(
            model_client=client,
            split=args.split,
            scene_indices=indices,
            tool_profile=profile,
            tool_mode=ToolMode(args.tool_mode),
            enable_place_retry=not args.no_place_retry,
            budget_config=budget_cfg,
            clean=args.clean,
            use_http=args.use_http,
            job_wait_timeout_s=args.job_wait_timeout_s,
            act_skill_runner=act_runner,
            allow_recovery=not args.no_recovery,
            annotate_images=not args.no_annotate,
            output_dir=args.output,
            resume_file=args.resume_file,
        )

    print(json.dumps(rep["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
