"""System 2 visual brain & Agentic orchestrator for SO-ARM101 (Scheme 4A).

Design grounded in NVIDIA SRL Astranomy + so101-claude + Gemini Robotics-ER 2:
- Model: `gemini-robotics-er-2-preview` via Google GenAI SDK (`api_version="v1beta"`).
- Native normalized [y, x] in [0, 1000] pointing & [ymin, xmin, ymax, xmax] boxes.
- Context strategy (Astranomy Table A4): keep FULL text action/result history, prune
  images older than the last `max_image_turns` turns (saves tokens without losing memory).
- Moderate thinking budget (Astranomy Fig 15) & concise action reasoning (Table A8).
- Explicit SO-101 geometry injected into System Prompt (Astranomy Fig 10).

CLI usage:
    # Point at objects in a saved image and draw annotated visualization
    python agent.py --image frames/front_test.jpg --task "指一下白色机械臂的夹爪和左下角黑色电源适配器"

    # Grab a live frame from the Windows camera bridge and plan pick-and-place
    python agent.py --bridge http://127.0.0.1:8765 --task "把桌上的蓝色方块放到右边杯子旁边"
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from cameras import DualCameraRig, overlay_pixel_grid, overlay_wrist_target, zoom_crop_with_grid

DEFAULT_MODEL = "gemini-robotics-er-2-preview"
DEFAULT_API_VERSION = "v1beta"
DEFAULT_THINKING_BUDGET = 256


class _TargetSchema(BaseModel):
    label: str = Field(description="Short object or destination name")
    role: str = Field(description="'pick', 'place', or 'target'")
    point: list[int] = Field(description="[y, x] normalized integer coordinates in 0..1000")
    box_2d: list[int] | None = Field(
        default=None,
        description="[ymin, xmin, ymax, xmax] normalized 0..1000, or null for empty placement area",
    )
    angle_deg: float | None = Field(
        default=None,
        description="Object long-axis orientation in image degrees (0=horizontal, 90=vertical)",
    )
    height_cm: float | None = Field(
        default=None,
        description="Estimated physical object height above the table in cm (e.g. 2.3 for earbuds case)",
    )
    width_cm: float | None = Field(
        default=None,
        description="Estimated graspable narrow width of the object in cm (e.g. 4.5 for earbuds case)",
    )
    confidence: float = Field(default=0.95)


class _SceneGroundingSchema(BaseModel):
    ambiguity: bool = Field(default=False)
    note: str = Field(default="")
    targets: list[_TargetSchema] = Field(default_factory=list)


@dataclass
class GroundingTarget:
    label: str
    point_norm: list[float]            # [y, x] in 0..1000
    bbox_norm: list[float] | None      # [ymin, xmin, ymax, xmax] in 0..1000
    role: str = "target"               # "pick" | "place" | "target"
    angle_deg: float | None = None     # long-axis angle in image (0=horizontal, 90=vertical)
    height_cm: float | None = None
    width_cm: float | None = None
    confidence: float = 1.0

    def point_px(self, width: int, height: int) -> tuple[int, int]:
        y_n, x_n = self.point_norm
        px = int(round(np.clip(x_n, 0, 1000) / 1000.0 * width))
        py = int(round(np.clip(y_n, 0, 1000) / 1000.0 * height))
        return px, py

    def bbox_px(self, width: int, height: int) -> tuple[int, int, int, int] | None:
        if not self.bbox_norm or len(self.bbox_norm) != 4:
            return None
        y1, x1, y2, x2 = self.bbox_norm
        return (
            int(round(np.clip(x1, 0, 1000) / 1000.0 * width)),
            int(round(np.clip(y1, 0, 1000) / 1000.0 * height)),
            int(round(np.clip(x2, 0, 1000) / 1000.0 * width)),
            int(round(np.clip(y2, 0, 1000) / 1000.0 * height)),
        )


@dataclass
class GroundingResult:
    targets: list[GroundingTarget]
    ambiguity: bool
    note: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    raw_text: str


def build_so101_system_prompt(calib_info: dict[str, Any] | None = None) -> str:
    """Build explicit SO-101 robot + camera geometry prompt (Astranomy Fig 10)."""
    has_wrist_anchor = bool(calib_info and calib_info.get("jaw_target_px"))
    if has_wrist_anchor:
        jt = calib_info["jaw_target_px"]
        wrist_anchor_line = (
            f"- The green wrist-camera crosshair at {jt} px is a reference from wrist calibration. "
            "Check the actual jaw opening and object height before using it."
        )
        pick_flow_line = (
            "- Preferred closed-loop pick flow: `look('front')` -> "
            "`hover_at(y_norm, x_norm, angle_deg, object_height_cm, object_width_cm)` (auto-returns wrist image!) -> "
            "if misaligned, use `nudge_xy(dx_cm, dy_cm)`, or `align_wrist(obj_y_norm, obj_x_norm)` when the reference is appropriate "
            "-> `grab_here()` (returns post-lift wrist image and `held`) -> "
            "confirm held visually AND `held == True` -> `place(y_norm, x_norm, release_height_cm)` -> `go_home()` -> `look('front')`."
        )
    else:
        wrist_anchor_line = (
            "- Wrist camera looks straight between both jaws (`hover_at`, `nudge_xy`, `grab_here`, and `pick` "
            "automatically attach a fresh wrist image so you can inspect jaw centering before descending and verify the grasp after lifting)."
        )
        pick_flow_line = (
            "- Preferred closed-loop pick flow: `look('front')` -> "
            "`hover_at(y_norm, x_norm, angle_deg, object_height_cm, object_width_cm)` (auto-returns wrist image showing both jaws + object!) -> "
            "if misaligned, call `nudge_xy(dx_cm, dy_cm)` -> `grab_here()` (auto-returns post-lift wrist image + `held`!) -> "
            "confirm held visually AND `held == True` -> `place(y_norm, x_norm, release_height_cm)` -> `go_home()` -> `look('front')`. "
            "(You may also use one-shot `pick(...)` for simple unobstructed items.)"
        )

    return (
        "You are the high-level visual reasoning brain for a real SO-ARM101 5-DOF + 1-gripper robotic arm "
        "performing tabletop pick-and-place.\n"
        "ROBOT & GRASPING STRATEGY CONVENTIONS:\n"
        "- Fixed robot-root frame: +x forward across table, +y left, +z up (metres/cm).\n"
        "- The overhead FRONT camera is tilted obliquely (~35-45 deg off vertical), so elevated objects have "
        "strong parallax! ALWAYS provide realistic `object_height_cm` (e.g. coin=0.3, eraser=1.4, earbuds case=2.3, "
        "cube=3.0, cup=8.0) and narrow graspable `object_width_cm` (e.g. 4.5 for an earbuds case) so the controller "
        "estimates parallax and selects a rotary jaw pre-open width.\n"
        "- The controller executes Virtual Parallel-Jaw Coordinated Closing (both jaws converge symmetrically on the "
        "object center with stall-guarded clamping and deep-pocket height). Leave `grasp_height_cm` omitted unless "
        "specifically overriding it for a tall/elevated part or retry.\n"
        "- Issuing grab/pick is NOT proof of grasp — ALWAYS check `held == True`, `dropped_on_lift == False`, "
        "AND inspect the auto-returned post-lift wrist image. NEVER call `place` if `held` is False!\n"
        f"{wrist_anchor_line}\n"
        "- Coordinate format: ALL 2D coordinates are `[y_norm, x_norm]` in 0..1000 (y=0 top, y=1000 bottom, "
        "x=0 left, x=1000 right). `pick`, `hover_at`, and `place` use full FRONT image coordinates; `align_wrist` uses full WRIST image coordinates. "
        "Use one motion tool per turn and wait for its result.\n"
        f"{pick_flow_line}\n"
        "- Adaptive retry: if `grasp_reason == 'closed_on_air'`, re-check `look('front')`, re-center and retry; "
        "if `grasp_reason == 'dropped_on_lift'`, retry with `squeeze_boost_pct=5.0` and/or rotate `angle_deg` to grip across the flatter narrow axis (up to 2 retries).\n"
        "- Be concise. State only the immediate observation/action; do not write long multi-step essays."
    )


def _encode_bgr_jpeg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode image.")
    return buf.tobytes()


def create_client(
    api_key: str | None = None,
    api_version: str = DEFAULT_API_VERSION,
) -> genai.Client:
    load_dotenv(Path(__file__).resolve().parent / ".env")
    key = api_key or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found. Put it in .env or environment variables.")
    return genai.Client(
        api_key=key,
        http_options=types.HttpOptions(api_version=api_version),
    )


def ground_scene(
    image_bgr: np.ndarray,
    instruction: str,
    *,
    client: genai.Client | None = None,
    model: str | None = None,
    thinking_budget: int = DEFAULT_THINKING_BUDGET,
    calib_info: dict[str, Any] | None = None,
) -> GroundingResult:
    """Locate grasp/place points on a raw clean BGR image using Gemini Robotics-ER 2."""
    client = client or create_client()
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)

    prompt = (
        f"Task instruction: {instruction}\n\n"
        "Identify every relevant object and/or destination region mentioned in the instruction on this tabletop image.\n"
        "Return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "ambiguity": false,\n'
        '  "note": "brief 1-sentence visual summary",\n'
        '  "targets": [\n'
        "    {\n"
        '      "label": "short object/location name",\n'
        '      "role": "pick | place | target",\n'
        '      "point": [y, x],\n'
        '      "box_2d": [ymin, xmin, ymax, xmax],\n'
        '      "angle_deg": 0,\n'
        '      "height_cm": 2.3,\n'
        '      "width_cm": 4.5,\n'
        '      "confidence": 0.95\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- point MUST be [y, x] in 0..1000 lying directly on the best physical grasp spot (or placement center).\n"
        "- box_2d MUST be [ymin, xmin, ymax, xmax] in 0..1000 (or null for an empty placement spot).\n"
        "- angle_deg is the object's long-axis orientation in the image (0=horizontal, 90=vertical, null if round/place).\n"
        "- height_cm and width_cm are best physical estimates in cm for pick targets (null for empty place regions).\n"
        "- If the requested object is missing or genuinely ambiguous among identical items, set ambiguity=true."
    )

    img_part = types.Part.from_bytes(data=_encode_bgr_jpeg(image_bgr), mime_type="image/jpeg")
    cfg = types.GenerateContentConfig(
        system_instruction=build_so101_system_prompt(calib_info),
        response_mime_type="application/json",
        response_schema=_SceneGroundingSchema,
        temperature=0.1,
        thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
    )

    t0 = time.monotonic()
    resp = client.models.generate_content(
        model=model,
        contents=[img_part, prompt],
        config=cfg,
    )
    latency_ms = (time.monotonic() - t0) * 1000.0
    raw = (resp.text or "").strip()
    data = json.loads(raw)
    if isinstance(data, list):
        data = {"ambiguity": False, "note": "", "targets": data}

    targets: list[GroundingTarget] = []
    for item in data.get("targets", []):
        pt = item.get("point")
        if not pt or len(pt) != 2:
            continue
        box = item.get("box_2d")
        targets.append(
            GroundingTarget(
                label=str(item.get("label", "target")),
                point_norm=[float(pt[0]), float(pt[1])],
                bbox_norm=[float(v) for v in box] if box and len(box) == 4 else None,
                role=str(item.get("role", "target")),
                angle_deg=float(item["angle_deg"]) if item.get("angle_deg") is not None else None,
                height_cm=float(item["height_cm"]) if item.get("height_cm") is not None else None,
                width_cm=float(item["width_cm"]) if item.get("width_cm") is not None else None,
                confidence=float(item.get("confidence", 1.0)),
            )
        )

    usage = resp.usage_metadata
    return GroundingResult(
        targets=targets,
        ambiguity=bool(data.get("ambiguity", False)),
        note=str(data.get("note", "")),
        latency_ms=latency_ms,
        input_tokens=getattr(usage, "prompt_token_count", None),
        output_tokens=getattr(usage, "candidates_token_count", None),
        raw_text=raw,
    )


def draw_grounding(image_bgr: np.ndarray, result: GroundingResult) -> np.ndarray:
    """Render points and boxes on a copy of image_bgr (operator visualization only)."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    colors = {
        "pick": (0, 220, 0),      # green
        "place": (255, 140, 0),   # blue-orange
        "target": (0, 200, 255),  # yellow
    }
    for i, t in enumerate(result.targets, 1):
        color = colors.get(t.role, (0, 200, 255))
        px, py = t.point_px(w, h)
        box = t.bbox_px(w, h)
        if box is not None:
            cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), color, 2)
        cv2.circle(vis, (px, py), 7, (0, 0, 0), -1)
        cv2.circle(vis, (px, py), 5, color, -1)
        cv2.drawMarker(vis, (px, py), (255, 255, 255), cv2.MARKER_CROSS, 14, 1)
        tag = f"#{i} {t.role} ({px},{py})"
        ty = max(18, py - 10)
        tx = min(max(4, px - 40), max(4, w - 180))
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
        cv2.putText(vis, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    return vis


@dataclass
class AgentTurnMemory:
    """Full text history + bounded sliding window of recent images (Astranomy Table A4)."""

    max_image_turns: int = 2
    contents: list[types.Content] = field(default_factory=list)

    def append(self, content: types.Content) -> None:
        self.contents.append(content)
        self._prune_old_images()

    def _prune_old_images(self) -> None:
        img_turn_indices = [
            idx
            for idx, c in enumerate(self.contents)
            if c.parts and any(getattr(p, "inline_data", None) is not None for p in c.parts)
        ]
        drop_count = max(0, len(img_turn_indices) - self.max_image_turns)
        for idx in img_turn_indices[:drop_count]:
            old_parts = self.contents[idx].parts or []
            kept = [p for p in old_parts if getattr(p, "inline_data", None) is None]
            kept.append(types.Part.from_text(text="[earlier camera frame omitted to save tokens]"))
            self.contents[idx] = types.Content(role=self.contents[idx].role, parts=kept)


class RobotAgent:
    """Tool-calling Agentic loop for SO-ARM101 Scheme 4A with episode telemetry."""

    def __init__(
        self,
        tools: list[Callable[..., Any]],
        *,
        model: str | None = None,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        max_image_turns: int = 2,
        calib_info: dict[str, Any] | None = None,
        log_dir: Path | None = None,
        client: genai.Client | None = None,
    ) -> None:
        self.client = client or create_client()
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.thinking_budget = thinking_budget
        self.tools = {fn.__name__: fn for fn in tools}
        self.tool_list = tools
        self.calib_info = calib_info
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.memory = AgentTurnMemory(max_image_turns=max_image_turns)

    def reset(self) -> None:
        self.memory.contents.clear()

    def _save_episode_log(self, log_data: dict[str, Any]) -> Path | None:
        if self.log_dir is None:
            return None
        self.log_dir.mkdir(parents=True, exist_ok=True)
        fname = f"episode_{time.strftime('%Y%m%d_%H%M%S')}.json"
        out_path = self.log_dir / fname
        out_path.write_text(json.dumps(log_data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        return out_path

    def run_task(self, instruction: str, max_steps: int = 12) -> str:
        """Execute a natural-language task via multi-turn tool calls with bounded image memory."""
        self.memory.append(
            types.Content(role="user", parts=[types.Part.from_text(text=instruction)])
        )
        cfg = types.GenerateContentConfig(
            system_instruction=build_so101_system_prompt(self.calib_info),
            tools=self.tool_list,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_budget=self.thinking_budget),
        )

        ep_t0 = time.monotonic()
        ep_log: dict[str, Any] = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": self.model,
            "thinking_budget": self.thinking_budget,
            "instruction": instruction,
            "steps": [],
            "final_text": "",
            "total_input_tokens": 0,
            "total_output_tokens": 0,
        }
        final_text = f"Reached max_steps={max_steps} without completion."
        try:
            for step in range(1, max_steps + 1):
                t0 = time.monotonic()
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=self.memory.contents,
                    config=cfg,
                )
                dt_ms = (time.monotonic() - t0) * 1000.0
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                ep_log["total_input_tokens"] += in_tok
                ep_log["total_output_tokens"] += out_tok

                cand = next(iter(resp.candidates or []), None)
                if cand is None or not cand.content or not cand.content.parts:
                    final_text = "Gemini returned no usable response. No tool was executed for this turn."
                    print(f"[step {step}] {final_text}", flush=True)
                    return final_text
                self.memory.append(cand.content)

                calls = resp.function_calls or []
                if not calls:
                    final_text = (resp.text or "").strip()
                    ep_log["steps"].append(
                        {"step": step, "llm_ms": round(dt_ms, 1), "in_tok": in_tok, "out_tok": out_tok, "done": final_text}
                    )
                    print(f"[step {step} | {dt_ms:.0f}ms] DONE: {final_text}", flush=True)
                    return final_text

                step_calls: list[dict[str, Any]] = []
                reply_parts: list[types.Part] = []
                image_parts: list[types.Part] = []
                motion_called = False
                for call in calls:
                    name = call.name
                    args = dict(call.args or {})
                    print(f"[step {step} | {dt_ms:.0f}ms] CALL {name}({args})", flush=True)
                    t_tool = time.monotonic()
                    try:
                        if name not in self.tools:
                            raise KeyError(f"Unknown tool '{name}'")
                        if name not in ("look", "get_state"):
                            if motion_called:
                                raise RuntimeError("Only one motion per turn. Review the preceding result before moving.")
                            motion_called = True
                        result = self.tools[name](**args)
                    except Exception as e:
                        result = {"error": f"{type(e).__name__}: {e}"}
                    tool_ms = (time.monotonic() - t_tool) * 1000.0

                    payload = dict(result) if isinstance(result, dict) else {"result": result}
                    img = payload.pop("_image_bgr", None)
                    if img is not None:
                        try:
                            image_parts.append(types.Part.from_bytes(data=_encode_bgr_jpeg(img), mime_type="image/jpeg"))
                        except (ValueError, RuntimeError, cv2.error) as exc:
                            payload["image_error"] = str(exc)
                            if "wrist_image_attached" in payload:
                                payload["wrist_image_attached"] = False
                    reply_parts.append(types.Part(function_response=types.FunctionResponse(
                        id=call.id, name=name, response=payload
                    )))
                    step_calls.append({"name": name, "args": args, "tool_ms": round(tool_ms, 1), "result": payload})

                ep_log["steps"].append(
                    {"step": step, "llm_ms": round(dt_ms, 1), "in_tok": in_tok, "out_tok": out_tok, "calls": step_calls}
                )
                self.memory.append(types.Content(role="user", parts=reply_parts + image_parts))
            return final_text
        except Exception as exc:
            final_text = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            ep_log["final_text"] = final_text
            ep_log["elapsed_s"] = round(time.monotonic() - ep_t0, 2)
            log_path = self._save_episode_log(ep_log)
            if log_path is not None:
                print(
                    f"[episode log] {log_path} ({ep_log['elapsed_s']}s, "
                    f"in={ep_log['total_input_tokens']} out={ep_log['total_output_tokens']} tok)",
                    flush=True,
                )


def build_live_tools(
    arm: Any,
    rig: DualCameraRig,
    *,
    confirm_moves: bool = False,
    out_dir: Path = Path("frames"),
    calib_info: dict[str, Any] | None = None,
) -> list[Callable[..., Any]]:
    """Create the Scheme 4A toolset binding Gemini System 2 to real SO-101 System 1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = calib_info or getattr(arm, "cfg", None) or {}
    def _confirm(desc: str) -> str | None:
        if not confirm_moves:
            return None
        ans = input(f"  [CONFIRM] {desc} ? Press ENTER to execute (or type 'n' to reject): ").strip()
        return "Operator declined this motion." if ans else None

    def _norm_to_px(y_norm: float, x_norm: float, img: np.ndarray) -> tuple[float, float]:
        if not (0.0 <= x_norm <= 1000.0 and 0.0 <= y_norm <= 1000.0):
            raise ValueError("Coordinates must be finite and within [0, 1000].")
        h, w = img.shape[:2]
        return min(x_norm / 1000.0 * w, w - 1.0), min(y_norm / 1000.0 * h, h - 1.0)

    def _save_mark(img: np.ndarray, u: float, v: float, label: str, fname: str) -> None:
        vis = img.copy()
        px, py = int(round(u)), int(round(v))
        cv2.circle(vis, (px, py), 9, (0, 0, 0), 3)
        cv2.circle(vis, (px, py), 7, (0, 230, 0), 2)
        cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(vis, f"{label} ({px},{py})", (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(vis, f"{label} ({px},{py})", (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 1)
        cv2.imwrite(str(out_dir / fname), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])

    def look(
        camera: str = "front",
        grid: bool = False,
        show_target: bool = False,
        zoom_y_norm: float | None = None,
        zoom_x_norm: float | None = None,
    ) -> dict:
        """Capture latest frame from 'front' (overhead) or 'wrist' camera.

        Args:
            camera: 'front' (full tabletop) or 'wrist' (close-up between jaws).
            grid: Optional pixel grid overlay (default False; Gemini works best on clean frames).
            show_target: For 'wrist' camera, overlay the calibrated green JAW TARGET crosshair.
            zoom_y_norm: Optional [0..1000] normalized Y for 3x close-up crop.
            zoom_x_norm: Optional [0..1000] normalized X for 3x close-up crop.
        """
        pkt = rig.read(camera)
        img = pkt.image
        cv2.imwrite(str(out_dir / f"last_{camera}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        send_img = img
        if zoom_y_norm is not None and zoom_x_norm is not None:
            u = float(np.clip(zoom_x_norm, 0, 1000) / 1000.0 * img.shape[1])
            v = float(np.clip(zoom_y_norm, 0, 1000) / 1000.0 * img.shape[0])
            send_img = zoom_crop_with_grid(img, u, v)
        elif camera == "wrist" and show_target and cfg.get("jaw_target_px"):
            send_img = overlay_wrist_target(img, cfg["jaw_target_px"], cfg.get("wrist_jaw_mask_y_frac"))
            cv2.imwrite(str(out_dir / "last_wrist_target.jpg"), send_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        elif grid:
            send_img = overlay_pixel_grid(img, step=50)
        return {
            "camera": camera,
            "size": [send_img.shape[1], send_img.shape[0]],
            "full_size": [img.shape[1], img.shape[0]],
            "cropped": zoom_y_norm is not None and zoom_x_norm is not None,
            "age_ms": round(pkt.age_s * 1000.0, 1),
            "_image_bgr": send_img,
        }

    def get_state() -> dict:
        """Read current robot joint angles, TCP position (cm), and calibration status."""
        return arm.get_state()

    def _with_wrist_image(result: dict, fname: str, *, show_target: bool = True) -> dict:
        after_motion = time.monotonic()
        try:
            while True:
                pkt = rig.read("wrist", max_age_s=0.25, wait_s=0.5)
                if time.monotonic() - pkt.age_s >= after_motion:
                    break
                if time.monotonic() - after_motion > 0.5:
                    raise RuntimeError("No new wrist frame after motion.")
                time.sleep(0.02)
            img = pkt.image
            cv2.imwrite(str(out_dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if show_target and cfg.get("jaw_target_px"):
                img = overlay_wrist_target(img, cfg["jaw_target_px"], cfg.get("wrist_jaw_mask_y_frac"))
        except (RuntimeError, OSError, ValueError, TypeError, cv2.error) as exc:
            result["wrist_image_attached"] = False
            result["wrist_image_error"] = str(exc)
        else:
            result["wrist_image_attached"] = True
            result["_image_bgr"] = img
        return result

    def hover_at(
        y_norm: float,
        x_norm: float,
        angle_deg: float | None = None,
        object_height_cm: float = 2.0,
        object_width_cm: float | None = None,
    ) -> dict:
        """Stage 1: hover symmetrically over FRONT-image [y_norm, x_norm] and return a live wrist inspection image.

        Args:
            y_norm: Vertical normalized coordinate on FRONT image (0=top, 1000=bottom).
            x_norm: Horizontal normalized coordinate on FRONT image (0=left, 1000=right).
            angle_deg: Object long-axis angle in FRONT image (0=horizontal, 90=vertical; omit if round).
            object_height_cm: Estimated object height above table in cm (cancels oblique camera parallax).
            object_width_cm: Narrow graspable width in cm (sets optimal rotary jaw pre-open & symmetric straddle).
        """
        front_img = rig.read("front").image
        u, v = _norm_to_px(y_norm, x_norm, front_img)
        _save_mark(front_img, u, v, "HOVER", "last_pick_target.jpg")
        view = arm.refresh_camera_shift(front_img)
        xy = arm.pixel_to_xy(u, v, height_m=max(0.0, float(object_height_cm) * 0.75) / 100.0)
        rej = _confirm(
            f"hover_at norm=[{y_norm:.0f},{x_norm:.0f}] h={object_height_cm:.1f}cm w={object_width_cm}cm -> "
            f"table XY=({xy[0]*100:.1f},{xy[1]*100:.1f}) cm, angle={angle_deg}"
        )
        if rej:
            return {"ok": False, "error": rej}
        res = arm.hover_px(
            u,
            v,
            angle_deg=angle_deg,
            object_height_cm=object_height_cm,
            object_width_cm=object_width_cm,
        )
        res["view"] = view
        return _with_wrist_image(res, "last_wrist_hover.jpg")

    def align_wrist(obj_y_norm: float, obj_x_norm: float) -> dict:
        """Stage 2: online 1 cm local-Jacobian IBVS centering WRIST-image [obj_y_norm, obj_x_norm] onto jaw anchor.

        Args:
            obj_y_norm: Object center normalized Y (0..1000) in the latest WRIST camera image.
            obj_x_norm: Object center normalized X (0..1000) in the latest WRIST camera image.
        """
        if not cfg.get("jaw_target_px"):
            return {
                "aligned": False,
                "error": "jaw_target_px not calibrated. Use nudge_xy(dx_cm, dy_cm) or run calibrate.py --wrist-anchor.",
            }
        w_img = rig.read("wrist").image
        u, v = _norm_to_px(obj_y_norm, obj_x_norm, w_img)
        _save_mark(w_img, u, v, "OBJ", "last_wrist_align_start.jpg")
        rej = _confirm(f"align_wrist obj_px=({u:.0f},{v:.0f}) -> jaw_target={cfg['jaw_target_px']}")
        if rej:
            return {"ok": False, "error": rej}
        res = arm.center_on_wrist(u, v, read_wrist_fn=lambda: rig.read("wrist", max_age_s=0.12).image)
        return _with_wrist_image(res, "last_wrist_aligned.jpg")

    def nudge_xy(dx_cm: float, dy_cm: float, dz_cm: float = 0.0) -> dict:
        """Small relative shift in robot base frame (+x forward, +y left, +z up, clamped +/-5 cm); returns fresh wrist view."""
        rej = _confirm(f"nudge_xy(dx={dx_cm:+.1f}, dy={dy_cm:+.1f}, dz={dz_cm:+.1f} cm)")
        if rej:
            return {"ok": False, "error": rej}
        res = arm.nudge_xy(dx_cm, dy_cm, dz_cm)
        return _with_wrist_image(res, "last_wrist_nudge.jpg")

    def grab_here(grasp_height_cm: float | None = None, squeeze_boost_pct: float = 0.0) -> dict:
        """Stage 3: descend straight down, run virtual parallel-jaw coordinated close, lift straight up, and return wrist view.

        Args:
            grasp_height_cm: Optional override height above table (cm). Omit for automatic arc-safe deep-pocket height.
            squeeze_boost_pct: Optional extra clamping squeeze (0..8%) when retrying after a smooth-object lift slip.
        """
        h_label = f"{grasp_height_cm:.1f} cm" if grasp_height_cm is not None else "auto-deep"
        rej = _confirm(f"grab_here(grasp_height={h_label}, squeeze_boost=+{squeeze_boost_pct:.0f}%)")
        if rej:
            return {"ok": False, "error": rej}
        res = arm.grab_here(grasp_height_cm=grasp_height_cm, squeeze_boost_pct=squeeze_boost_pct)
        return _with_wrist_image(res, "last_wrist_after_grab.jpg", show_target=False)

    def pick(
        y_norm: float,
        x_norm: float,
        angle_deg: float | None = None,
        object_height_cm: float = 2.0,
        grasp_height_cm: float | None = None,
        object_width_cm: float | None = None,
        squeeze_boost_pct: float = 0.0,
    ) -> dict:
        """One-shot pick at FRONT-image [y_norm, x_norm] using parallax correction + virtual parallel-jaw closing.

        Args:
            y_norm: Vertical normalized coordinate (0=top, 1000=bottom).
            x_norm: Horizontal normalized coordinate (0=left, 1000=right).
            angle_deg: Object's long-axis orientation in the front image (0=horizontal, 90=vertical; omit if round).
            object_height_cm: Estimated object height above table in cm (cancels oblique camera parallax!).
            grasp_height_cm: Optional height override above table (cm). Omit for automatic arc-safe deep-pocket height.
            object_width_cm: Narrow graspable object width in cm (sets optimal rotary jaw pre-open & symmetric straddle).
            squeeze_boost_pct: Optional extra clamping squeeze (0..8%) when retrying after a lift slip.
        """
        front_img = rig.read("front").image
        u, v = _norm_to_px(y_norm, x_norm, front_img)
        _save_mark(front_img, u, v, "PICK", "last_pick_target.jpg")
        view = arm.refresh_camera_shift(front_img)
        xy = arm.pixel_to_xy(u, v, height_m=max(0.0, float(object_height_cm) * 0.75) / 100.0)
        h_label = f"+{grasp_height_cm:.1f} cm" if grasp_height_cm is not None else "auto-deep"
        rej = _confirm(
            f"pick norm=[{y_norm:.0f},{x_norm:.0f}] h={object_height_cm:.1f}cm w={object_width_cm}cm -> "
            f"table XY=({xy[0]*100:.1f},{xy[1]*100:.1f}) cm, z={h_label}, angle={angle_deg}"
        )
        if rej:
            return {"ok": False, "error": rej}
        res = arm.pick_px(
            u,
            v,
            angle_deg=angle_deg,
            grasp_height_cm=grasp_height_cm,
            object_height_cm=object_height_cm,
            object_width_cm=object_width_cm,
            squeeze_boost_pct=squeeze_boost_pct,
        )
        res["view"] = view
        return _with_wrist_image(res, "last_wrist_after_pick.jpg", show_target=False)

    def place(
        y_norm: float,
        x_norm: float,
        release_height_cm: float = 2.0,
        turn_deg: float = 0.0,
    ) -> dict:
        """Place the currently held object at FRONT-image normalized coordinate [y_norm, x_norm] in 0..1000.

        Args:
            y_norm: Vertical normalized coordinate (0=top, 1000=bottom).
            x_norm: Horizontal normalized coordinate (0=left, 1000=right).
            release_height_cm: Height above table to open jaws (cm).
            turn_deg: Optional relative wrist rotation before releasing (deg).
        """
        front_img = rig.read("front").image
        u, v = _norm_to_px(y_norm, x_norm, front_img)
        _save_mark(front_img, u, v, "PLACE", "last_place_target.jpg")
        view = arm.refresh_camera_shift(front_img)
        xy = arm.pixel_to_xy(u, v)
        rej = _confirm(
            f"place norm=[{y_norm:.0f},{x_norm:.0f}] -> px=({u:.0f},{v:.0f}) -> "
            f"table XY=({xy[0]*100:.1f},{xy[1]*100:.1f}) cm, release=+{release_height_cm:.1f} cm"
        )
        if rej:
            return {"ok": False, "error": rej}
        res = arm.place_px(
            u,
            v,
            release_height_cm=release_height_cm,
            turn_deg=turn_deg,
        )
        res["view"] = view
        return res

    def go_home() -> dict:
        """Lift clear of the table and return smoothly to the saved Home pose."""
        rej = _confirm("go_home()")
        if rej:
            return {"ok": False, "error": rej}
        return arm.go_home()

    def set_gripper(percent_open: float) -> dict:
        """Open or close the gripper (0=closed, 55=open, 100=max)."""
        rej = _confirm(f"set_gripper({percent_open:.0f}%)")
        if rej:
            return {"ok": False, "error": rej}
        return arm.set_gripper(percent_open)

    tools: list[Callable[..., Any]] = [look, get_state, pick, hover_at, nudge_xy, grab_here, place, go_home, set_gripper]
    if cfg.get("jaw_target_px"):
        tools.insert(4, align_wrist)
    return tools


def run_live_session(
    *,
    task: str | None,
    bridge_url: str,
    model: str | None,
    thinking_budget: int,
    confirm_moves: bool,
    max_steps: int,
    log_dir: Path | None = Path("logs"),
) -> None:
    from arm import SO101Arm, load_config, load_table_calibration

    if load_table_calibration() is None:
        raise SystemExit("Run calibrate.py --table before starting live motion.")
    cfg = load_config()
    with DualCameraRig(bridge_url=bridge_url) as rig, SO101Arm() as arm:
        tools = build_live_tools(arm, rig, confirm_moves=confirm_moves, calib_info=cfg)
        agent = RobotAgent(
            tools=tools,
            model=model,
            thinking_budget=thinking_budget,
            max_image_turns=2,
            calib_info=cfg,
            log_dir=log_dir,
        )
        print(
            f"Live SO-ARM101 Scheme 4A ready (model={agent.model}, confirm={confirm_moves}, "
            f"wrist_anchor={'YES' if cfg.get('jaw_target_px') else 'NO'})."
        )
        if task:
            agent.run_task(task, max_steps=max_steps)
            return

        print("Enter natural-language pick-and-place instructions ('home' to go home, 'reset' to clear memory, 'q' to quit).")
        while True:
            try:
                cmd = input("\nTask > ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not cmd:
                continue
            if cmd.lower() in ("q", "quit", "exit"):
                break
            if cmd.lower() == "home":
                print(agent.tools["go_home"]())
                continue
            if cmd.lower() == "reset":
                agent.reset()
                print("Agent memory cleared.")
                continue
            agent.reset()  # fresh episode memory per top-level task
            agent.run_task(cmd, max_steps=max_steps)


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 System 2 Gemini visual brain & live 4A agent")
    parser.add_argument("--live", action="store_true", help="Connect real SO-101 arm + cameras and run live 4A agent")
    parser.add_argument("--confirm", action="store_true", help="With --live, ask operator ENTER before each arm move")
    parser.add_argument("--max-steps", type=int, default=12, help="Max Gemini tool-call steps per task")
    parser.add_argument("--task", type=str, default=None, help="Natural language instruction (optional in --live REPL)")
    parser.add_argument("--image", type=str, default=None, help="Path to a saved image (offline grounding mode)")
    parser.add_argument("--bridge", type=str, default="http://127.0.0.1:8765", help="Camera bridge URL")
    parser.add_argument("--camera", type=str, default="front", choices=["front", "wrist"])
    parser.add_argument("--model", type=str, default=None, help="Override Gemini model name")
    parser.add_argument("--thinking", type=int, default=DEFAULT_THINKING_BUDGET, help="Thinking token budget")
    parser.add_argument("--no-log", action="store_true", help="Disable writing episode JSON telemetry under logs/")
    parser.add_argument("--out", type=str, default="frames/vlm_vis.jpg", help="Annotated output image path")
    args = parser.parse_args()

    if args.live:
        run_live_session(
            task=args.task,
            bridge_url=args.bridge,
            model=args.model,
            thinking_budget=args.thinking,
            confirm_moves=args.confirm,
            max_steps=args.max_steps,
            log_dir=None if args.no_log else Path("logs"),
        )
        return

    if not args.task:
        raise SystemExit("Provide --task for offline grounding, or use --live for real robot control.")

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Could not read image: {args.image}")
    else:
        with DualCameraRig(bridge_url=args.bridge) as rig:
            pkt = rig.read(args.camera)
            img = pkt.image
            raw_path = Path("frames") / f"live_{args.camera}.jpg"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(raw_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"Captured live {args.camera}: {img.shape[1]}x{img.shape[0]} age={pkt.age_s*1000:.0f}ms -> {raw_path}")

    res = ground_scene(img, args.task, model=args.model, thinking_budget=args.thinking)
    h, w = img.shape[:2]
    print(f"Model: {args.model or os.environ.get('GEMINI_MODEL', DEFAULT_MODEL)}")
    print(f"Latency: {res.latency_ms:.0f} ms | Tokens: in={res.input_tokens}, out={res.output_tokens}")
    print(f"Ambiguity: {res.ambiguity} | Note: {res.note}")
    for i, t in enumerate(res.targets, 1):
        px, py = t.point_px(w, h)
        print(
            f"  #{i} [{t.role}] {t.label}: norm={t.point_norm} -> px=({px}, {py}) "
            f"box={t.bbox_norm} angle={t.angle_deg} h={t.height_cm}cm w={t.width_cm}cm conf={t.confidence}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis = draw_grounding(img, res)
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Annotated visualization saved -> {out_path}")


if __name__ == "__main__":
    main()
