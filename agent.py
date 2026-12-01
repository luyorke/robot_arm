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

from cameras import DualCameraRig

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
    wrist_anchor_line = (
        f"- Calibrated wrist-camera jaw anchor: {calib_info['jaw_target_px']} px "
        "(an object centered at image center is NOT between the jaws; align to this anchor)."
        if calib_info and calib_info.get("jaw_target_px")
        else "- Wrist camera is offset from the jaw axis; image center (0.5, 0.5) is NOT guaranteed to be between the jaws."
    )
    return (
        "You are the high-level visual reasoning brain for a real SO-ARM101 5-DOF + 1-gripper robotic arm "
        "performing tabletop pick-and-place.\n"
        "ROBOT & GEOMETRY CONVENTIONS:\n"
        "- Fixed robot-root frame: +x forward across table, +y left, +z up (metres/cm).\n"
        "- Arm has 5 arm joints (top-down grasping preferred; wrist_roll aligns jaws perpendicular to object long axis).\n"
        "- Gripper has 1 moving jaw + 1 fixed jaw; issuing pick/close is NOT proof of grasp — always verify via "
        "gripper aperture feedback and fresh camera images.\n"
        f"{wrist_anchor_line}\n"
        "- Coordinate format: ALWAYS output 2D image coordinates as [y, x] normalized to integers 0..1000 "
        "(y=0 top, y=1000 bottom, x=0 left, x=1000 right), and bounding boxes as [ymin, xmin, ymax, xmax] in 0..1000.\n"
        "- Be concise. Explain only the immediate observation/action; do not write long multi-step essays."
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
        '      "confidence": 0.95\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- point MUST be [y, x] in 0..1000 lying directly on the best physical grasp spot (or placement center).\n"
        "- box_2d MUST be [ymin, xmin, ymax, xmax] in 0..1000 (or null for an empty placement spot).\n"
        "- angle_deg is the object's long-axis orientation in the image (0=horizontal, 90=vertical, null if round/place).\n"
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
    """Tool-calling Agentic loop ready for Phase 3 arm integration."""

    def __init__(
        self,
        tools: list[Callable[..., Any]],
        *,
        model: str | None = None,
        thinking_budget: int = DEFAULT_THINKING_BUDGET,
        max_image_turns: int = 2,
        calib_info: dict[str, Any] | None = None,
    ) -> None:
        self.client = create_client()
        self.model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
        self.thinking_budget = thinking_budget
        self.tools = {fn.__name__: fn for fn in tools}
        self.tool_list = tools
        self.calib_info = calib_info
        self.memory = AgentTurnMemory(max_image_turns=max_image_turns)

    def reset(self) -> None:
        self.memory.contents.clear()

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

        for step in range(1, max_steps + 1):
            t0 = time.monotonic()
            resp = self.client.models.generate_content(
                model=self.model,
                contents=self.memory.contents,
                config=cfg,
            )
            dt_ms = (time.monotonic() - t0) * 1000.0
            cand = resp.candidates[0]
            self.memory.append(cand.content)

            calls = resp.function_calls or []
            if not calls:
                final_text = (resp.text or "").strip()
                print(f"[step {step} | {dt_ms:.0f}ms] DONE: {final_text}", flush=True)
                return final_text

            reply_parts: list[types.Part] = []
            for call in calls:
                name = call.name
                args = dict(call.args or {})
                print(f"[step {step} | {dt_ms:.0f}ms] CALL {name}({args})", flush=True)
                try:
                    result = self.tools[name](**args)
                except Exception as e:
                    result = {"error": f"{type(e).__name__}: {e}"}

                if isinstance(result, dict) and "_image_bgr" in result:
                    img = result.pop("_image_bgr")
                    reply_parts.append(types.Part.from_function_response(name=name, response=result))
                    reply_parts.append(
                        types.Part.from_bytes(data=_encode_bgr_jpeg(img), mime_type="image/jpeg")
                    )
                else:
                    payload = result if isinstance(result, dict) else {"result": result}
                    reply_parts.append(types.Part.from_function_response(name=name, response=payload))

            self.memory.append(types.Content(role="user", parts=reply_parts))

        return f"Reached max_steps={max_steps} without completion."


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 System 2 Gemini visual grounding CLI")
    parser.add_argument("--task", type=str, required=True, help="Natural language instruction")
    parser.add_argument("--image", type=str, default=None, help="Path to a saved image")
    parser.add_argument("--bridge", type=str, default=None, help="Camera bridge URL, e.g. http://127.0.0.1:8765")
    parser.add_argument("--camera", type=str, default="front", choices=["front", "wrist"])
    parser.add_argument("--model", type=str, default=None, help="Override Gemini model name")
    parser.add_argument("--thinking", type=int, default=DEFAULT_THINKING_BUDGET, help="Thinking token budget")
    parser.add_argument("--out", type=str, default="frames/vlm_vis.jpg", help="Annotated output image path")
    args = parser.parse_args()

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Could not read image: {args.image}")
    elif args.bridge:
        with DualCameraRig(bridge_url=args.bridge) as rig:
            pkt = rig.read(args.camera)
            img = pkt.image
            raw_path = Path("frames") / f"live_{args.camera}.jpg"
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(raw_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"Captured live {args.camera}: {img.shape[1]}x{img.shape[0]} age={pkt.age_s*1000:.0f}ms -> {raw_path}")
    else:
        raise SystemExit("Provide either --image or --bridge.")

    res = ground_scene(img, args.task, model=args.model, thinking_budget=args.thinking)
    h, w = img.shape[:2]
    print(f"Model: {args.model or os.environ.get('GEMINI_MODEL', DEFAULT_MODEL)}")
    print(f"Latency: {res.latency_ms:.0f} ms | Tokens: in={res.input_tokens}, out={res.output_tokens}")
    print(f"Ambiguity: {res.ambiguity} | Note: {res.note}")
    for i, t in enumerate(res.targets, 1):
        px, py = t.point_px(w, h)
        print(
            f"  #{i} [{t.role}] {t.label}: norm={t.point_norm} -> px=({px}, {py}) "
            f"box={t.bbox_norm} angle={t.angle_deg} conf={t.confidence}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis = draw_grounding(img, res)
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Annotated visualization saved -> {out_path}")


if __name__ == "__main__":
    main()
