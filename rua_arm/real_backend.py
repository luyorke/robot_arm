"""Stage 4 Real-Robot RUA v2 Backend & Single-Object Pick CLI for SO-ARM101.

Connects the verified local physical hardware stack (`arm.SO101Arm`, `cameras.DualCameraRig`,
`run_real_act.safe_filter_action`) into the Stage 1-3 verified RUA v2 engine (`RuaRuntime`,
`RuaAgentRunner`, `make_act_v3_skill_runner`) with:

- Real-desk shadow-tolerant CIELAB background-subtraction Set-of-Mark (`detect_real_scene_marks`)
  that works on bare wood desks with the white PLA arm and detects chromatic + white/dark objects.
- Local hardcoded hardware safety invariants (never delegated to VLM):
  pre-torque `Goal_Position = Present_Position` sync, calibrated joint limits + cable-safe
  `wrist_roll`, `prev_cmd` slew clamp, tilted multi-link floor clearance guard, fresh camera check,
  wrist optical axis shift (`wrist_align_shift_320`), and safe torque-ON hold on `Ctrl+C`.
- Zero-torque bring-up modes: `--capture-empty`, `--preview-som`, and `--dry-run`.

CLI examples (WSL2, with Windows camera bridge running on http://127.0.0.1:8765):
    # 1) Move arm smoothly to ACT Home pose
    python rua_arm/real_backend.py --home

    # 2) Zero-torque empty-table capture at Home
    python rua_arm/real_backend.py --capture-empty

    # 3) Zero-torque Set-of-Mark box preview on real wood desk
    python rua_arm/real_backend.py --preview-som

    # 4) Zero-torque end-to-end dry-run (real cameras + Colab Qwen3-VL-8B + EdgeSAM + ACT 1-step)
    python rua_arm/real_backend.py --dry-run --backend openai \\
        --openai-base-url https://<tunnel>.trycloudflare.com/v1 \\
        --openai-api-key <token> --task "Pick up the purple bottle."

    # 5) Live half-speed single-object pick with auto-release
    python rua_arm/real_backend.py --backend openai \\
        --openai-base-url https://<tunnel>.trycloudflare.com/v1 \\
        --openai-api-key <token> --task "Pick up the purple bottle." \\
        --speed-scale 0.5 --auto-release
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Sequence

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arm import (
    ALL_JOINTS,
    DEFAULT_PORT,
    DEFAULT_ROBOT_ID,
    SO101Arm,
    _sync_goals_to_present,
    load_config,
    load_table_calibration,
    read_only_diagnose,
)
from cameras import DualCameraRig
from kinematics import ARM_JOINTS, TablePinholeModel
from rua_arm.agent_loop import (
    DEFAULT_OPENAI_MODEL,
    OpenAICompatibleModelClient,
    RuaAgentRunner,
    make_act_v3_skill_runner,
)
from rua_arm.perception import _project, render_som_overlay
from rua_arm.protocol import (
    ALLOWED_ARM_JOINTS,
    ControlCommandRequest,
    EpisodeBudgetConfig,
    RequestUsageRecord,
    SceneMarkModel,
    ToolMode,
    ToolProfile,
)
from rua_arm.runtime import (
    RuaHttpClient,
    RuaHttpServer,
    RuaRuntime,
    StepBudgetExceeded,
    _clamp_joints,
)
from run_real_act import (
    BRIDGE_IMG_H,
    BRIDGE_IMG_W,
    DEFAULT_POLICY_DIR,
    POLICY_HZ,
    _align_wrist_320,
    _configure_act_gripper,
    _draw_audit_strip,
    _safe_move_to_home,
    _safe_place_and_home,
    _scale_table_calib,
    safe_filter_action,
)
from sim_env import DEFAULT_HOME_DEG

__all__ = [
    "DEFAULT_EMPTY_TABLE_PATH",
    "DEFAULT_SOM_PREVIEW_PATH",
    "DEFAULT_DRYRUN_IMAGE_PATH",
    "FixedMarkChoiceClient",
    "RealRobotBackend",
    "detect_real_scene_marks",
]

DEFAULT_EMPTY_TABLE_PATH = ROOT / "frames" / "real_empty_table.png"
DEFAULT_SOM_PREVIEW_PATH = ROOT / "frames" / "real_rua_som_preview.jpg"
DEFAULT_DRYRUN_IMAGE_PATH = ROOT / "frames" / "real_rua_dryrun.jpg"


# ---------------------------------------------------------------------------
# Real-Desk Zero-GT Set-of-Mark Detector (Background Subtraction in CIELAB)
# ---------------------------------------------------------------------------


def _classify_real_color(front_bgr: np.ndarray, mask_bool: np.ndarray) -> str:
    """Estimate coarse human color label for a segmented real-world object."""
    m_u8 = mask_bool.astype(np.uint8)
    eroded = cv2.erode(m_u8, np.ones((3, 3), np.uint8))
    sel = (eroded > 0) if int(eroded.sum()) >= 20 else mask_bool
    if not np.any(sel):
        return "other"
    hsv = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2HSV)
    pix = hsv[sel]
    sat_med = float(np.median(pix[:, 1]))
    val_med = float(np.median(pix[:, 2]))
    if sat_med < 42.0:
        if val_med >= 155.0:
            return "white"
        if val_med <= 65.0:
            return "black"
        return "gray"
    # Use chromatic pixels so specular white highlights do not skew the median hue.
    chroma_pix = pix[pix[:, 1] >= 42]
    if len(chroma_pix) == 0:
        chroma_pix = pix
    # Circular median/mean for OpenCV hue [0..179] (wraps at 180)
    angles = chroma_pix[:, 0].astype(np.float64) * (2.0 * math.pi / 180.0)
    hue = (math.degrees(math.atan2(float(np.sin(angles).mean()), float(np.cos(angles).mean()))) * 0.5) % 180.0
    if hue < 8.0 or hue >= 165.0:
        return "red"
    if hue < 22.0:
        return "orange"
    if hue < 38.0:
        return "yellow"
    if hue < 82.0:
        return "green"
    if hue < 100.0:
        return "teal"
    if hue < 126.0:
        return "blue"
    return "purple"


def _workspace_roi_mask(
    shape_hw: tuple[int, int],
    H_px_to_m: np.ndarray,
    calib_size: tuple[int, int] | None,
    *,
    x_mm_range: tuple[float, float] = (125.0, 350.0),
    y_mm_range: tuple[float, float] = (-195.0, 195.0),
) -> np.ndarray:
    """Boolean mask of pixels whose table-plane projection lies inside the reachable workspace."""
    h, w = shape_hw
    cw, ch = calib_size or (w, h)
    us = (np.arange(w, dtype=np.float64) + 0.5) * (cw / max(1.0, float(w)))
    vs = (np.arange(h, dtype=np.float64) + 0.5) * (ch / max(1.0, float(h)))
    uu, vv = np.meshgrid(us, vs)
    denom = H_px_to_m[2, 0] * uu + H_px_to_m[2, 1] * vv + H_px_to_m[2, 2]
    valid_d = np.abs(denom) > 1e-9
    safe_d = np.where(valid_d, denom, 1.0)
    x_mm = ((H_px_to_m[0, 0] * uu + H_px_to_m[0, 1] * vv + H_px_to_m[0, 2]) / safe_d) * 1000.0
    y_mm = ((H_px_to_m[1, 0] * uu + H_px_to_m[1, 1] * vv + H_px_to_m[1, 2]) / safe_d) * 1000.0
    roi = (
        valid_d
        & (x_mm >= x_mm_range[0])
        & (x_mm <= x_mm_range[1])
        & (y_mm >= y_mm_range[0])
        & (y_mm <= y_mm_range[1])
    )
    # Exclude top 5% margin where arm overhead links / camera edge can intrude
    roi[: max(1, int(round(h * 0.05))), :] = False
    return roi


def detect_real_scene_marks(
    front_bgr: np.ndarray,
    empty_table_bgr: np.ndarray | None,
    H_px_to_m: np.ndarray | None,
    pinhole: Any | None = None,
    *,
    object_height_m: float = 0.018,
    calib_size: tuple[int, int] | None = None,
    chroma_thresh: float = 12.0,
    bright_thresh: float = 18.0,
    dark_thresh: float = 28.0,
    min_area_px: int = 35,
    min_area_mm2: float = 250.0,
    max_area_mm2: float = 12000.0,
    workspace_x_mm: tuple[float, float] = (130.0, 345.0),
    workspace_y_mm: tuple[float, float] = (-185.0, 185.0),
) -> list[SceneMarkModel]:
    """Detect tabletop objects on any real desk (wood / white A4) via exposure-aligned CIELAB diff.

    Requires an empty-table reference frame captured with the arm parked at Home so the white PLA
    arm cancels out automatically while chromatic, white, and dark objects are cleanly segmented.
    """
    if (
        empty_table_bgr is None
        or H_px_to_m is None
        or H_px_to_m.shape != (3, 3)
        or front_bgr.ndim != 3
        or front_bgr.shape[2] != 3
        or not front_bgr.size
    ):
        return []

    h, w = front_bgr.shape[:2]
    bg = (
        cv2.resize(empty_table_bgr, (w, h), interpolation=cv2.INTER_AREA)
        if empty_table_bgr.shape[:2] != (h, w)
        else empty_table_bgr
    )

    roi = _workspace_roi_mask(
        (h, w),
        H_px_to_m,
        calib_size,
        x_mm_range=(workspace_x_mm[0] - 5.0, workspace_x_mm[1] + 5.0),
        y_mm_range=(workspace_y_mm[0] - 10.0, workspace_y_mm[1] + 10.0),
    )
    if not np.any(roi):
        return []

    fg_blur = cv2.GaussianBlur(front_bgr, (5, 5), 0)
    bg_blur = cv2.GaussianBlur(bg, (5, 5), 0)
    fg_lab = cv2.cvtColor(fg_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_lab = cv2.cvtColor(bg_blur, cv2.COLOR_BGR2LAB).astype(np.float32)

    diff = fg_lab - bg_lab
    # Cancel mild webcam auto-exposure / white-balance drift using clamped ROI median.
    dL_off = float(np.clip(np.median(diff[:, :, 0][roi]), -25.0, 25.0))
    da_off = float(np.clip(np.median(diff[:, :, 1][roi]), -12.0, 12.0))
    db_off = float(np.clip(np.median(diff[:, :, 2][roi]), -12.0, 12.0))
    dL = diff[:, :, 0] - dL_off
    da = diff[:, :, 1] - da_off
    db = diff[:, :, 2] - db_off
    chroma_diff = np.hypot(da, db)

    # Chromatic difference rejects cast shadows; asymmetric L threshold catches white & dark objects.
    fg_mask = roi & ((chroma_diff >= float(chroma_thresh)) | (dL >= float(bright_thresh)) | (dL <= -float(dark_thresh)))
    mask_u8 = fg_mask.astype(np.uint8) * 255
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_open)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_close)
    mask_u8[~roi] = 0

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8)
    marks: list[SceneMarkModel] = []
    for idx in range(1, count):
        l, t, bw, bh, area = [int(v) for v in stats[idx]]
        if area < int(min_area_px):
            continue
        comp_mask = labels == idx
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        # Guarantee the prompt point lands inside the segmented object even for concave shapes.
        ix, iy = int(np.clip(round(cx), 0, w - 1)), int(np.clip(round(cy), 0, h - 1))
        if not comp_mask[iy, ix]:
            ys, xs = np.nonzero(comp_mask)
            best = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
            cx, cy = float(xs[best]), float(ys[best])

        xy_mm, scale = _project(cx, cy, front_bgr.shape, H_px_to_m, pinhole, object_height_m, calib_size)
        if not (
            workspace_x_mm[0] <= xy_mm[0] <= workspace_x_mm[1]
            and workspace_y_mm[0] <= xy_mm[1] <= workspace_y_mm[1]
        ):
            continue
        area_mm2 = float(area) * float(scale)
        if not (float(min_area_mm2) <= area_mm2 <= float(max_area_mm2)):
            continue

        color = _classify_real_color(front_bgr, comp_mask)
        marks.append(
            SceneMarkModel(
                id="?",
                kind="object",
                y_norm=float(np.clip(cy * 1000.0 / h, 0.0, 1000.0)),
                x_norm=float(np.clip(cx * 1000.0 / w, 0.0, 1000.0)),
                bbox_norm=(
                    float(np.clip(t * 1000.0 / h, 0.0, 1000.0)),
                    float(np.clip(l * 1000.0 / w, 0.0, 1000.0)),
                    float(np.clip((t + bh) * 1000.0 / h, 0.0, 1000.0)),
                    float(np.clip((l + bw) * 1000.0 / w, 0.0, 1000.0)),
                ),
                area_px=area,
                area_mm2=round(area_mm2, 1),
                approx_color=color,
                table_xy_mm=(round(xy_mm[0], 2), round(xy_mm[1], 2)),
            )
        )

    marks.sort(key=lambda m: (m.x_norm, m.y_norm))
    for i, mark in enumerate(marks, 1):
        mark.id = str(i)
    return marks


# ---------------------------------------------------------------------------
# Offline Fixed-Mark Choice Client (Zero-Network Real Bring-Up Testing)
# ---------------------------------------------------------------------------


class FixedMarkChoiceClient:
    """Zero-network deterministic high-level choice client for Stage 4 bring-up."""

    def __init__(self, target_mark_id: str = "1") -> None:
        self.target_mark_id = str(target_mark_id).strip() or "1"

    def reset_conversation(self) -> None:
        pass

    def generate_choice(
        self,
        *,
        system_instruction: str,
        prompt_text: str,
        images_jpeg_b64: dict[str, str],
        choices: Sequence[str],
        max_tokens: int = 16,
        temperature: float = 0.0,
    ) -> tuple[str, RequestUsageRecord]:
        del system_instruction, prompt_text, images_jpeg_b64, max_tokens, temperature
        if "finish" in choices:
            selected = "finish"
        elif f"pick {self.target_mark_id}" in choices:
            selected = f"pick {self.target_mark_id}"
        else:
            picks = [c for c in choices if c.startswith("pick ")]
            if picks:
                selected = picks[0]
            elif "rehome" in choices:
                selected = "rehome"
            elif "observe" in choices:
                selected = "observe"
            else:
                selected = "stop" if "stop" in choices else str(choices[0])
        return selected, RequestUsageRecord(
            request_index=1,
            ok=True,
            latency_ms=0.1,
            input_tokens=0,
            output_tokens=1,
        )


# ---------------------------------------------------------------------------
# RealRobotBackend (Duck-Typed Adapter for RuaRuntime + ACT v3 Skill Runner)
# ---------------------------------------------------------------------------


class RealRobotBackend:
    """Thread-safe physical SO-ARM101 backend for `RuaRuntime` & `make_act_v3_skill_runner`.

    Every motion command passes through `safe_filter_action` (calibrated joint limits,
    cable-safe `wrist_roll`, `prev_cmd` slew clamp, tracking-lead bound, tilted multi-link
    tabletop floor guard) and real-time `step_dt` pacing.
    """

    def __init__(
        self,
        arm: Any,
        rig: Any,
        *,
        table_calib: dict[str, Any],
        empty_table_bgr: np.ndarray | None = None,
        wrist_shift: tuple[float, float] = (0.0, 0.0),
        speed_scale: float = 0.5,
        max_step_deg: float = 4.5,
        max_frame_age_s: float = 1.0,
        max_episode_steps: int | None = 260,
        replan_settle_s: float = 0.18,
        save_som_preview: Path | None = None,
        step_observer: Callable[[int], None] | None = None,
        powered: bool = True,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if table_calib is None or "H" not in table_calib:
            raise ValueError("RealRobotBackend requires a valid table calibration with homography H.")
        self.arm = arm
        self.rig = rig
        self.kin = arm.kin
        self.wrist_shift = (float(wrist_shift[0]), float(wrist_shift[1]))
        self.speed_scale = max(0.15, min(1.0, float(speed_scale)))
        self.step_dt = 1.0 / max(2.0, POLICY_HZ * self.speed_scale)
        self.max_step_deg = float(max_step_deg)
        self.max_frame_age_s = float(max_frame_age_s)
        self.replan_settle_s = max(0.0, float(replan_settle_s))
        self.save_som_preview = Path(save_som_preview) if save_som_preview is not None else None
        self._step_observer = step_observer
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._t0 = float(clock_fn())

        self._hw_lock = threading.Lock()
        self._powered = bool(powered)
        self._prev_cmd: dict[str, float] | None = None
        self.episode_steps_executed: int = 0
        self.max_episode_steps: int | None = max_episode_steps
        self.last_commanded_gripper_pct: float | None = None
        self.last_raw_front_bgr: np.ndarray | None = None
        self.floor_clamps: int = 0

        # Scale table calibration to the 320x240 ACT/EdgeSAM/VLM working resolution.
        self.calibration: dict[str, Any] = _scale_table_calib(table_calib, BRIDGE_IMG_W, BRIDGE_IMG_H)
        self._H_px_to_m = np.asarray(self.calibration["H"], dtype=np.float64).reshape(3, 3)
        self._calib_w = BRIDGE_IMG_W
        self._calib_h = BRIDGE_IMG_H
        self._pinhole = self._build_pinhole_320(self.calibration)
        self.table_calibrated: bool = True

        if empty_table_bgr is not None:
            empty_arr = np.asarray(empty_table_bgr, dtype=np.uint8)
            if empty_arr.shape[:2] != (BRIDGE_IMG_H, BRIDGE_IMG_W):
                empty_arr = cv2.resize(empty_arr, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
            self.empty_table_bgr: np.ndarray | None = empty_arr.copy()
        else:
            self.empty_table_bgr = None

    @staticmethod
    def _build_pinhole_320(calib_320: dict[str, Any]) -> TablePinholeModel | None:
        corners_raw = calib_320.get("aruco_all_corners_px")
        if corners_raw and len(corners_raw) >= 2:
            try:
                corners = {int(k): np.asarray(v, dtype=np.float64) for k, v in corners_raw.items()}
                return TablePinholeModel.from_aruco_corners(corners, (BRIDGE_IMG_W, BRIDGE_IMG_H))
            except Exception:
                pass
        try:
            H = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
            return TablePinholeModel.from_homography(H, (BRIDGE_IMG_W, BRIDGE_IMG_H))
        except Exception:
            return None

    @property
    def is_powered(self) -> bool:
        return self._powered

    def table_z(self, x_m: float, y_m: float) -> float:
        return float(self.arm.table_z([float(x_m), float(y_m)]))

    def floor_clearances_m(
        self,
        q_arm: np.ndarray,
        start_pct: float,
        end_pct: float,
    ) -> dict[str, float]:
        q5 = np.asarray(q_arm, dtype=float)[:5]
        return {
            str(k): float(v)
            for k, v in self.arm._floor_clearances(q5, float(start_pct), float(end_pct)).items()
        }

    def workspace_bounds_mm(self) -> dict[str, list[float]]:
        return {
            "x_mm": [125.0, 345.0],
            "y_mm": [-190.0, 190.0],
            "z_mm": [4.0, 260.0],
        }

    def get_calibration_projection(self) -> tuple[np.ndarray | None, Any | None, tuple[int, int]]:
        return self._H_px_to_m.copy(), self._pinhole, (self._calib_w, self._calib_h)

    def table_xy_m_to_pixel_norm(
        self,
        x_m: float,
        y_m: float,
        object_height_m: float = 0.0,
    ) -> tuple[float, float]:
        uvw = np.linalg.inv(self._H_px_to_m) @ np.array([float(x_m), float(y_m), 1.0], dtype=np.float64)
        if abs(float(uvw[2])) < 1e-9:
            raise ValueError("Degenerate inverse homography projection.")
        target = uvw[:2] / uvw[2]
        uv = target.copy()
        if self._pinhole is not None and object_height_m > 1e-4:
            for _ in range(3):
                uv += target - self._pinhole.parallax_correct_pixel(float(uv[0]), float(uv[1]), height_m=object_height_m)
        x_n, y_n = np.clip(uv * 1000.0 / np.array([self._calib_w, self._calib_h], dtype=np.float64), 0.0, 1000.0)
        return float(y_n), float(x_n)

    def pixel_to_table_xy_m(
        self,
        y_norm: float,
        x_norm: float,
        object_height_m: float = 0.025,
    ) -> tuple[float, float]:
        y_n = float(y_norm)
        x_n = float(x_norm)
        h_m = float(object_height_m)
        if not (math.isfinite(y_n) and math.isfinite(x_n) and math.isfinite(h_m)):
            raise ValueError("Pixel coordinates and object_height_m must be finite.")
        u_cal = (min(1000.0, max(0.0, x_n)) / 1000.0) * float(self._calib_w)
        v_cal = (min(1000.0, max(0.0, y_n)) / 1000.0) * float(self._calib_h)
        if self._pinhole is not None and h_m > 1e-4:
            u_cal, v_cal = self._pinhole.parallax_correct_pixel(u_cal, v_cal, height_m=h_m)
        vec = self._H_px_to_m @ np.array([u_cal, v_cal, 1.0], dtype=np.float64)
        denom = float(vec[2])
        if abs(denom) < 1e-9:
            raise RuntimeError("Degenerate homography projection (w ~= 0).")
        return float(vec[0] / denom), float(vec[1] / denom)

    def _read_pose_locked(self) -> dict[str, float]:
        raw = self.arm._read_pose()
        return {j: float(raw[j]) for j in ALLOWED_ARM_JOINTS}

    def _capture_frames_locked(self, names: Sequence[str]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in names:
            if name not in ("front", "wrist"):
                raise ValueError(f"Unsupported camera name: {name!r}")
            pkt = self.rig.read(name, max_age_s=self.max_frame_age_s)
            img = pkt.image
            if img.shape[:2] != (BRIDGE_IMG_H, BRIDGE_IMG_W):
                img_320 = cv2.resize(img, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
            else:
                img_320 = img.copy()
            if name == "wrist":
                img_320 = _align_wrist_320(img_320, self.wrist_shift)
            else:
                self.last_raw_front_bgr = img_320.copy()
            out[name] = img_320
        return out

    def read_state(self) -> dict[str, Any]:
        with self._hw_lock:
            joint_deg = self._read_pose_locked()
            return {
                "joint_deg": joint_deg,
                "sim_time_s": float(self._clock() - self._t0),
                "powered": bool(self._powered),
            }

    def capture_cameras(self, names: Sequence[str] = ("front", "wrist")) -> dict[str, np.ndarray]:
        with self._hw_lock:
            return self._capture_frames_locked(tuple(names))

    def capture_snapshot(
        self,
        names: Sequence[str] = ("front", "wrist"),
    ) -> tuple[dict[str, Any], dict[str, np.ndarray], float]:
        with self._hw_lock:
            joint_deg = self._read_pose_locked()
            frames = self._capture_frames_locked(tuple(names))
            now_s = float(self._clock() - self._t0)
            state = {
                "joint_deg": joint_deg,
                "sim_time_s": now_s,
                "powered": bool(self._powered),
            }
            return state, frames, now_s

    def detect_scene_marks(self, front_bgr: np.ndarray) -> list[SceneMarkModel]:
        marks = detect_real_scene_marks(
            front_bgr,
            self.empty_table_bgr,
            self._H_px_to_m,
            self._pinhole,
            calib_size=(self._calib_w, self._calib_h),
        )
        if self.save_som_preview is not None and front_bgr is not None:
            try:
                vis = render_som_overlay(front_bgr, marks, output_size=(640, 480))
                self.save_som_preview.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(self.save_som_preview), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
            except Exception:
                pass
        return marks

    # --- Optional Real-Hardware Hooks for `make_act_v3_skill_runner` ---

    def before_skill_replan(self) -> None:
        """Brief blur-free settle pause before wrist/front replan capture on real servos."""
        if self.replan_settle_s > 0.0:
            self._sleep(self.replan_settle_s)

    def filter_skill_action(self, raw_cmd: dict[str, float]) -> dict[str, float]:
        """Apply firm-pinch assist and soft floor/slew guard preview without mutating `_prev_cmd`."""
        with self._hw_lock:
            pose = self._read_pose_locked()
            prev = self._prev_cmd if self._prev_cmd is not None else pose
            cmd = {j: float(raw_cmd[j]) for j in ALL_JOINTS}
            if cmd["gripper"] < 14.0 and pose["gripper"] > cmd["gripper"] + 4.5:
                cmd["gripper"] = 0.0
            safe_cmd, _ = safe_filter_action(
                self.arm,
                pose,
                cmd,
                prev_cmd=prev,
                max_step_deg=self.max_step_deg,
            )
            return safe_cmd

    def is_grasp_held(
        self,
        *,
        has_descended: bool,
        z_above_m: float,
        grip_meas: float,
        grip_cmd: float,
        step_i: int,
    ) -> tuple[bool, int]:
        """Real-hardware grasp verification using calibrated `arm.classify_grasp` (matches `run_real_act.py`)."""
        with self._hw_lock:
            load = self.arm._read_gripper_load() if hasattr(self.arm, "_read_gripper_load") else None
            g_info = self.arm.classify_grasp(float(grip_meas), load, goal_pct=float(grip_cmd))
        held = bool(has_descended and step_i >= 55 and float(z_above_m) >= 0.040 and g_info.get("held"))
        return held, 6

    def step_joints_safe(self, target_deg: dict[str, float], steps: int = 1) -> int:
        """Execute safety-filtered, slew-limited, floor-guarded real servo ticks with real-time pacing."""
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be non-negative, got {n_steps}")
        if n_steps == 0:
            return 0
        clamped_in = _clamp_joints(target_deg)
        executed = 0

        for _ in range(n_steps):
            t_tick = float(self._clock())
            with self._hw_lock:
                if not self._powered:
                    raise RuntimeError("Cannot step joints while arm is disabled (powered=False).")
                if (
                    self.max_episode_steps is not None
                    and self.episode_steps_executed >= self.max_episode_steps
                ):
                    exc = StepBudgetExceeded(
                        f"Episode step budget exhausted ({self.episode_steps_executed}/{self.max_episode_steps})."
                    )
                    exc.steps_executed = executed  # type: ignore[attr-defined]
                    raise exc

                pose = self._read_pose_locked()
                if self._prev_cmd is None:
                    self._prev_cmd = dict(pose)
                safe_cmd, clearances = safe_filter_action(
                    self.arm,
                    pose,
                    clamped_in,
                    prev_cmd=self._prev_cmd,
                    max_step_deg=self.max_step_deg,
                )
                if (
                    any(abs(safe_cmd[j] - clamped_in[j]) > 0.5 for j in ARM_JOINTS)
                    and min(clearances.values()) < 0.004
                ):
                    self.floor_clamps += 1

                self.arm._send(safe_cmd)
                self._prev_cmd = dict(safe_cmd)
                self.last_commanded_gripper_pct = float(safe_cmd["gripper"])
                self.episode_steps_executed += 1
                executed += 1
                if self._step_observer is not None:
                    self._step_observer(self.episode_steps_executed)

            elapsed = float(self._clock()) - t_tick
            if elapsed < self.step_dt:
                self._sleep(self.step_dt - elapsed)
        return executed

    def sync_goal_to_present(self) -> dict[str, float]:
        """Anti-whip sync: align Goal_Position to Present_Position on hardware bus and local slew state."""
        with self._hw_lock:
            bus = getattr(getattr(self.arm, "_robot", None), "bus", None)
            if bus is not None:
                _sync_goals_to_present(bus)
            pose = self._read_pose_locked()
            self._prev_cmd = dict(pose)
            self.last_commanded_gripper_pct = float(pose["gripper"])
            return pose

    def set_powered(self, powered: bool) -> None:
        """Enable or disable servo torque safely (always syncing Goal=Present before enabling)."""
        flag = bool(powered)
        with self._hw_lock:
            bus = getattr(getattr(self.arm, "_robot", None), "bus", None)
            if flag:
                if not self._powered:
                    if bus is not None:
                        _sync_goals_to_present(bus)
                        bus.enable_torque()
                    pose = self._read_pose_locked()
                    self._prev_cmd = dict(pose)
                    self.last_commanded_gripper_pct = float(pose["gripper"])
                self._powered = True
            else:
                if bus is not None and self._powered:
                    bus.disable_torque()
                self._powered = False
                self._prev_cmd = None
                self.last_commanded_gripper_pct = None

    def close(self) -> None:
        # Context managers on `SO101Arm` / `DualCameraRig` own hardware disconnect & torque policy.
        pass


# ---------------------------------------------------------------------------
# Bring-Up Helpers & CLI
# ---------------------------------------------------------------------------


def _load_empty_table_image(path: Path) -> np.ndarray:
    if not path.is_file():
        raise SystemExit(
            f"Empty-table reference image not found at {path}.\n"
            f"Clear the desk, park the arm at Home (`python rua_arm/real_backend.py --home`), "
            f"and run `python rua_arm/real_backend.py --capture-empty` first."
        )
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3:
        raise SystemExit(f"Failed to read empty-table image: {path}")
    if img.shape[:2] != (BRIDGE_IMG_H, BRIDGE_IMG_W):
        img = cv2.resize(img, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    return img


def _build_model_client(args: argparse.Namespace) -> Any:
    if args.backend == "offline":
        return FixedMarkChoiceClient(target_mark_id=args.pick_mark)
    base_url = (
        args.openai_base_url
        or os.environ.get("RUA_VLM_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ""
    ).strip()
    if not base_url:
        raise SystemExit(
            "Missing --openai-base-url (or env RUA_VLM_URL). "
            "Run Colab Cell 7 to get your `https://<tunnel>.trycloudflare.com/v1` URL, "
            "or pass `--backend offline` for a zero-network pick test."
        )
    api_key = (
        args.openai_api_key
        or os.environ.get("RUA_VLM_TOKEN")
        or os.environ.get("OPENAI_API_KEY")
        or "EMPTY"
    ).strip()
    model = (args.model or os.environ.get("RUA_MODEL_ID") or DEFAULT_OPENAI_MODEL).strip()
    return OpenAICompatibleModelClient(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0.0,
        timeout_s=float(args.openai_timeout_s),
    )


def _cmd_capture_empty(args: argparse.Namespace) -> dict[str, Any]:
    diag = read_only_diagnose(port=args.port, robot_id=args.id)
    pose = diag.get("pose_deg")
    home_warn = None
    if pose is not None:
        max_err = max(abs(float(pose[j]) - float(DEFAULT_HOME_DEG[j])) for j in ARM_JOINTS)
        if max_err > 10.0:
            home_warn = (
                f"WARNING: Arm is {max_err:.1f} deg away from DEFAULT_HOME_DEG. "
                f"Run `python rua_arm/real_backend.py --home` first so the arm matches Home in live runs!"
            )
            print(home_warn, flush=True)
    with DualCameraRig(bridge_url=args.bridge) as rig:
        front_640 = rig.read("front", max_age_s=1.0).image
    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    out_path = Path(args.empty_table)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), front_320)
    raw640_path = out_path.with_name(out_path.stem + "_640.png")
    cv2.imwrite(str(raw640_path), front_640)
    return {
        "captured_empty_table": str(out_path),
        "captured_640": str(raw640_path),
        "pose_deg": pose,
        "warning": home_warn,
    }


def _cmd_preview_som(args: argparse.Namespace) -> dict[str, Any]:
    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Run `python calibrate.py --table` first.")
    empty_320 = _load_empty_table_image(Path(args.empty_table))
    calib_320 = _scale_table_calib(table, BRIDGE_IMG_W, BRIDGE_IMG_H)
    H_320 = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
    pinhole_320 = RealRobotBackend._build_pinhole_320(calib_320)
    with DualCameraRig(bridge_url=args.bridge) as rig:
        front_640 = rig.read("front", max_age_s=1.0).image
    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    marks = detect_real_scene_marks(
        front_320,
        empty_320,
        H_320,
        pinhole_320,
        calib_size=(BRIDGE_IMG_W, BRIDGE_IMG_H),
    )
    out_path = Path(args.som_preview)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis = render_som_overlay(front_320, marks, output_size=(640, 480))
    cv2.imwrite(str(out_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return {
        "num_marks": len(marks),
        "marks": [m.model_dump(mode="json") for m in marks],
        "preview_image": str(out_path),
    }


def _cmd_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    """100% zero-torque end-to-end check: real cameras + real SoM + VLM choice + EdgeSAM + ACT 1-step."""
    import base64
    import torch
    from eval_sim_policy import _compose_policy_cameras, _infer_img_size, _to_chw_float, load_policy
    from visual_prompt_bridge import CrossViewVisualPromptBridge, EdgeSAMSegmenter, InitialPrompt

    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Run `python calibrate.py --table` first.")
    empty_320 = _load_empty_table_image(Path(args.empty_table))
    calib_320 = _scale_table_calib(table, BRIDGE_IMG_W, BRIDGE_IMG_H)
    H_320 = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
    pinhole_320 = RealRobotBackend._build_pinhole_320(calib_320)

    diag = read_only_diagnose(port=args.port, robot_id=args.id)
    pose = diag.get("pose_deg") or dict(DEFAULT_HOME_DEG)
    with DualCameraRig(bridge_url=args.bridge) as rig:
        front_640 = rig.read("front", max_age_s=1.0).image
        wrist_640 = rig.read("wrist", max_age_s=1.0).image
    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    wrist_shift = (float(args.wrist_shift[0]), float(args.wrist_shift[1]))
    wrist_320 = _align_wrist_320(
        cv2.resize(wrist_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA),
        wrist_shift,
    )

    marks = detect_real_scene_marks(
        front_320, empty_320, H_320, pinhole_320, calib_size=(BRIDGE_IMG_W, BRIDGE_IMG_H)
    )
    som_vis_640 = render_som_overlay(front_320, marks, output_size=(640, 480))
    som_path = Path(args.som_preview)
    som_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(som_path), som_vis_640, [cv2.IMWRITE_JPEG_QUALITY, 92])

    som_vis_320 = render_som_overlay(front_320, marks, output_size=(BRIDGE_IMG_W, BRIDGE_IMG_H))
    ok, buf = cv2.imencode(".jpg", som_vis_320, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Failed to encode SoM preview JPEG.")
    som_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

    choices = [f"pick {m.id}" for m in marks] + ["stop"]
    all_labels = " ".join(f"{m.id}:{m.approx_color}" for m in marks) or "none"
    prompt = (
        f"Task: {args.task}\nState: grip=empty last=start\n"
        f"Marks: {all_labels}\nGoal: Pick the numbered object matching the task.\n"
        f"Choose one action: {', '.join(choices)}"
    )
    system_instruction = (
        "You control a tabletop robot arm via discrete actions. Numbers (1,2,...) mark objects; "
        "Z1/Z2/Z3 mark color zones. For pick tasks, pick the target object then finish once held."
    )
    client = _build_model_client(args)
    selected, usage = client.generate_choice(
        system_instruction=system_instruction,
        prompt_text=prompt,
        images_jpeg_b64={"front": som_b64},
        choices=choices,
        max_tokens=16,
        temperature=0.0,
    )

    result: dict[str, Any] = {
        "dry_run": True,
        "torque_enabled": False,
        "task": args.task,
        "backend": args.backend,
        "num_marks": len(marks),
        "marks": [{"id": m.id, "color": m.approx_color, "table_xy_mm": m.table_xy_mm} for m in marks],
        "vlm_choice": selected,
        "vlm_latency_ms": usage.latency_ms,
        "vlm_input_tokens": usage.input_tokens,
        "som_preview": str(som_path),
    }
    if not selected.startswith("pick "):
        return result

    target_id = selected.split(" ", 1)[1].strip()
    mark = next((m for m in marks if m.id == target_id), None)
    if mark is None:
        return result

    px = mark.x_norm / 1000.0 * BRIDGE_IMG_W
    py = mark.y_norm / 1000.0 * BRIDGE_IMG_H
    policy, preprocessor, postprocessor = load_policy(
        str(args.policy), device="cpu", replan_steps=int(args.replan_steps)
    )
    img_size = _infer_img_size(policy, fallback=224)
    bridge = CrossViewVisualPromptBridge(EdgeSAMSegmenter())
    bridge.reset_episode(front_320, InitialPrompt(point_xy=(px, py), label=mark.approx_color), calib_320)
    mf, mw = bridge.update(front_320, wrist_320, pose, is_initial_step=True)
    c1, c2, c3 = _compose_policy_cameras(front_320, wrist_320, mf, mw, img_size)
    state_vec = np.array([float(pose[j]) for j in ALL_JOINTS], dtype=np.float32)
    raw_obs = {
        "observation.state": torch.from_numpy(state_vec),
        "observation.images.camera1": _to_chw_float(c1),
        "observation.images.camera2": _to_chw_float(c2),
        "observation.images.camera3": _to_chw_float(c3),
        "task": "Pick up the highlighted object.",
    }
    policy.reset()
    t0 = time.perf_counter()
    with torch.inference_mode():
        act0 = postprocessor(policy.select_action(preprocessor(raw_obs)))
    inf_ms = (time.perf_counter() - t0) * 1000.0
    arr0 = act0["action"].detach().cpu().numpy().reshape(-1) if isinstance(act0, dict) else act0.detach().cpu().numpy().reshape(-1)
    cmd0 = {j: round(float(arr0[i]), 2) for i, j in enumerate(ALL_JOINTS)}

    out_img = Path(args.dryrun_image)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    pw_cm = np.round(bridge.p_world * 100.0, 1).tolist() if bridge.p_world is not None else None
    banner = (
        f"RUA DRY-RUN [{selected}] P_world={pw_cm}cm | "
        f"VLM={usage.latency_ms:.0f}ms ACT={inf_ms:.0f}ms | f_px={int((mf > 127).sum())} w_px={int((mw > 127).sum())}"
    )
    vis = _draw_audit_strip(front_320, wrist_320, mf, mw, bridge, pose, img_size, banner)
    cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
    result.update(
        {
            "target_mark": mark.model_dump(mode="json"),
            "p_world_cm": pw_cm,
            "front_mask_px": int((mf > 127).sum()),
            "wrist_mask_px": int((mw > 127).sum()),
            "first_pred_cmd": cmd0,
            "act_infer_ms": round(inf_ms, 1),
            "dryrun_image": str(out_img),
        }
    )
    return result


def _cmd_live_pick(args: argparse.Namespace) -> dict[str, Any]:
    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Run `python calibrate.py --table` first.")
    empty_320 = _load_empty_table_image(Path(args.empty_table))
    model_client = _build_model_client(args)

    print(
        f"[SAFETY] Starting LIVE Stage 4 RUA v2 pick | task={args.task!r} | "
        f"speed_scale={args.speed_scale:.2f} ({POLICY_HZ * args.speed_scale:.1f} Hz) | "
        f"workspace X=13..34 cm, Y=-18..+18 cm | Press Ctrl+C or cut 12V power to stop.",
        flush=True,
    )

    skill_runner = make_act_v3_skill_runner(
        policy_path=args.policy,
        replan_steps=int(args.replan_steps),
        home_deg=dict(DEFAULT_HOME_DEG),
    )
    wrist_shift = (float(args.wrist_shift[0]), float(args.wrist_shift[1]))
    runtime: RuaRuntime | None = None
    http_server: RuaHttpServer | None = None
    episode_res = None
    held_end = False
    interrupted = False

    with SO101Arm(
        port=args.port,
        robot_id=args.id,
        disable_torque_on_disconnect=False,
        position_p_coefficient=int(args.arm_p),
    ) as arm, DualCameraRig(bridge_url=args.bridge) as rig:
        _configure_act_gripper(arm)
        if not args.no_home:
            _safe_move_to_home(arm)

        front_640 = rig.read("front", max_age_s=1.0).image
        shift_info = arm.refresh_camera_shift(front_640)
        print("Camera shift check:", shift_info, flush=True)
        table_live = dict(table)
        if arm._H_now is not None:
            table_live["H"] = arm._H_now

        backend = RealRobotBackend(
            arm,
            rig,
            table_calib=table_live,
            empty_table_bgr=empty_320,
            wrist_shift=wrist_shift,
            speed_scale=float(args.speed_scale),
            max_step_deg=float(args.max_step_deg),
            max_episode_steps=int(args.max_steps),
            save_som_preview=Path(args.som_preview),
            powered=True,
        )
        runtime = RuaRuntime(
            backend,
            tool_profile=ToolProfile.HYBRID_ACT_SKILL,
            act_skill_runner=skill_runner,
        )
        runner = RuaAgentRunner(
            model_client=model_client,
            tool_profile=ToolProfile.HYBRID_ACT_SKILL,
            budget_config=EpisodeBudgetConfig(
                max_requests=int(args.max_requests),
                max_wall_clock_s=float(args.max_wall_clock_s),
                max_total_input_tokens=24000,
                max_output_tokens_per_request=64,
            ),
            job_wait_timeout_s=float(args.job_wait_timeout_s),
            annotate_images=True,
            allow_recovery=bool(args.allow_recovery),
            tool_mode=ToolMode.HIGH_LEVEL,
            raw_runtime=runtime,
            enable_place_retry=False,
        )

        final_grip_cmd: float | None = None
        try:
            if args.use_http:
                http_server = RuaHttpServer(runtime)
                http_server.start()
                robot_client: Any = RuaHttpClient(http_server.base_url)
            else:
                robot_client = runtime

            episode_res = runner.run_episode(
                task_instruction=str(args.task),
                robot_client=robot_client,
            )
            final_grip_cmd = backend.last_commanded_gripper_pct
        except KeyboardInterrupt:
            interrupted = True
            print("\nInterrupted by user — freezing arm safely with torque ON.", flush=True)
            if runtime is not None:
                try:
                    runtime.control(ControlCommandRequest(command="stop", reason="keyboard_interrupt"))
                except Exception:
                    pass
        finally:
            if http_server is not None:
                http_server.stop()
            if runtime is not None:
                runtime.close()

        # Check final physical grasp state and perform optional gentle release back to Home
        pose_end = arm._read_pose()
        q_end = np.array([pose_end[j] for j in ARM_JOINTS], dtype=float)
        tcp_end = arm.kin.tcp(q_end)
        lift_cm = (float(tcp_end[2]) - arm.table_z(tcp_end[:2])) * 100.0
        at_home_end = all(abs(float(pose_end[j]) - float(DEFAULT_HOME_DEG[j])) <= 8.0 for j in ARM_JOINTS)
        eff_goal_pct = float(final_grip_cmd) if final_grip_cmd is not None else float(pose_end["gripper"])
        g_info = arm.classify_grasp(
            pose_end["gripper"],
            arm._read_gripper_load(),
            goal_pct=eff_goal_pct,
        )
        held_end = bool(
            (not at_home_end)
            and (final_grip_cmd is not None and final_grip_cmd <= 20.0)
            and lift_cm >= 3.5
            and g_info.get("held")
        )
        if not interrupted:
            if held_end and args.auto_release:
                print(
                    f"Grasp confirmed HELD (tcp_z={lift_cm:.1f} cm, aperture={g_info['aperture_pct']}%). "
                    "Holding 1.0 s before gentle auto-release...",
                    flush=True,
                )
                time.sleep(1.0)
                _safe_place_and_home(arm)
            elif not held_end and pose_end["gripper"] < 8.0:
                # Relax empty-closed gripper slightly off 0% hard stop so STS3215 stays cool.
                relax = dict(pose_end)
                relax["gripper"] = 12.0
                arm._send(relax)

    return {
        "dry_run": False,
        "interrupted": interrupted,
        "task": args.task,
        "backend": args.backend,
        "held_end": held_end,
        "auto_released": bool((not interrupted) and held_end and args.auto_release),
        "episode_steps_executed": backend.episode_steps_executed,
        "floor_clamps": backend.floor_clamps,
        "som_preview": str(args.som_preview),
        "episode": episode_res.to_dict() if episode_res is not None else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    default_shift = cfg.get("wrist_align_shift_320", [0.0, 0.0])
    parser = argparse.ArgumentParser(description="Stage 4 Real SO-ARM101 RUA v2 Single-Object Pick Runner")

    # Bring-up / safe inspection commands
    parser.add_argument("--home", action="store_true", help="Move arm smoothly to ACT Home pose and exit")
    parser.add_argument("--release", action="store_true", help="Gently set down held object, open jaws, return Home")
    parser.add_argument("--capture-empty", action="store_true", help="Zero-torque capture of empty-table reference at Home")
    parser.add_argument("--preview-som", action="store_true", help="Zero-torque Set-of-Mark object detection preview")
    parser.add_argument("--dry-run", action="store_true", help="Zero-torque end-to-end check (cameras + SoM + VLM + EdgeSAM + ACT 1-step)")

    # Task & VLM backend
    parser.add_argument("--task", type=str, default="Pick up the object.", help="Natural-language pick instruction")
    parser.add_argument("--backend", choices=["openai", "offline"], default="openai", help="VLM backend (Colab OpenAI tunnel or offline fixed mark)")
    parser.add_argument("--pick-mark", type=str, default="1", help="Mark ID to pick when --backend offline")
    parser.add_argument("--openai-base-url", type=str, default=None, help="Colab vLLM tunnel base URL (or env RUA_VLM_URL)")
    parser.add_argument("--openai-api-key", type=str, default=None, help="Colab tunnel Bearer token (or env RUA_VLM_TOKEN)")
    parser.add_argument("--model", type=str, default=None, help=f"Served VLM model ID (default: {DEFAULT_OPENAI_MODEL})")
    parser.add_argument("--openai-timeout-s", type=float, default=120.0)

    # Hardware & ACT parameters
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_DIR)
    parser.add_argument("--bridge", type=str, default=cfg.get("bridge_url", "http://127.0.0.1:8765"))
    parser.add_argument("--port", type=str, default=cfg.get("port", DEFAULT_PORT))
    parser.add_argument("--id", type=str, default=cfg.get("robot_id", DEFAULT_ROBOT_ID))
    parser.add_argument("--arm-p", type=int, default=24, help="STS3215 P_Coefficient for 5 arm joints (24=crisp)")
    parser.add_argument("--replan-steps", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=260, help="Total episode physics step budget")
    parser.add_argument("--max-requests", type=int, default=4, help="Max VLM requests per pick episode")
    parser.add_argument("--max-wall-clock-s", type=float, default=180.0)
    parser.add_argument("--job-wait-timeout-s", type=float, default=120.0)
    parser.add_argument("--speed-scale", type=float, default=0.5, help="Fraction of 20 Hz (0.5 = safe 10 Hz bring-up; 0.75 = 15 Hz)")
    parser.add_argument("--max-step-deg", type=float, default=4.5, help="Per-step arm joint slew safety limit (deg)")
    parser.add_argument("--no-home", action="store_true", help="Skip moving to ACT Home before starting")
    parser.add_argument("--auto-release", action="store_true", help="Hold 1 s after verified lift, then gently set down and return Home")
    parser.add_argument("--allow-recovery", action="store_true", help="Allow retry/fallback turn if first ACT pick fails")
    parser.add_argument("--use-http", action="store_true", help="Route agent loop through loopback RuaHttpServer/Client")
    parser.add_argument("--empty-table", type=Path, default=DEFAULT_EMPTY_TABLE_PATH)
    parser.add_argument("--som-preview", type=Path, default=DEFAULT_SOM_PREVIEW_PATH)
    parser.add_argument("--dryrun-image", type=Path, default=DEFAULT_DRYRUN_IMAGE_PATH)
    parser.add_argument(
        "--wrist-shift",
        nargs=2,
        type=float,
        metavar=("DX", "DY"),
        default=[float(default_shift[0]), float(default_shift[1])],
        help="Optical alignment shift (dx, dy) on 320x240 wrist image",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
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

    if args.capture_empty:
        out = _cmd_capture_empty(args)
    elif args.preview_som:
        out = _cmd_preview_som(args)
    elif args.dry_run:
        out = _cmd_dry_run(args)
    else:
        out = _cmd_live_pick(args)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
