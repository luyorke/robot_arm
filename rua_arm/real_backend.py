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
- Read-only modes preserve existing torque: `--capture-empty`, `--preview-som`, and `--dry-run`.

CLI examples (WSL2, with Windows camera bridge running on http://127.0.0.1:8765):
    # 1) Move arm smoothly to ACT Home pose
    python rua_arm/real_backend.py --home

    # 2) Read-only empty-table capture at Home
    python rua_arm/real_backend.py --capture-empty

    # 3) Read-only Set-of-Mark box preview on real wood desk
    python rua_arm/real_backend.py --preview-som

    # 4) Read-only dry-run (real cameras + Colab Qwen3-VL-8B + EdgeSAM + ACT 1-step)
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
from contextlib import ExitStack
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
    GripperStep,
    JobRunPhase,
    KnownCommandOutcome,
    MovePixelStep,
    MoveRelativeStep,
    RehomeStep,
    RequestUsageRecord,
    SceneMarkModel,
    SubmitJobRequest,
    ToolMode,
    ToolProfile,
)
from rua_arm.runtime import (
    ARM_LIMITS,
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
from sim_env import DEFAULT_HOME_DEG, GRIPPER_SPAN_DEG as SIM_POLICY_GRIPPER_SPAN_DEG

__all__ = [
    "DEFAULT_EMPTY_TABLE_PATH",
    "DEFAULT_SOM_PREVIEW_PATH",
    "DEFAULT_DRYRUN_IMAGE_PATH",
    "DEFAULT_TELEMETRY_DIR",
    "DEFAULT_REAL_WRIST_FOV_ZOOM",
    "FastRealForegroundSegmenter",
    "FixedMarkChoiceClient",
    "RealRobotBackend",
    "crop_align_wrist_320",
    "detect_real_scene_marks",
]

DEFAULT_EMPTY_TABLE_PATH = ROOT / "frames" / "real_empty_table.png"
DEFAULT_SOM_PREVIEW_PATH = ROOT / "frames" / "real_rua_som_preview.jpg"
DEFAULT_DRYRUN_IMAGE_PATH = ROOT / "frames" / "real_rua_dryrun.jpg"
DEFAULT_TELEMETRY_DIR = ROOT / "logs" / "real_telemetry"
# Real icspring wrist cam (~85 deg fovy) vs MuJoCo so101.xml ACT wrist cam (61 deg fovy): tan(42.5)/tan(30.5)=1.556
DEFAULT_REAL_WRIST_FOV_ZOOM = 1.56


def crop_align_wrist_320(
    wrist_bgr: np.ndarray,
    wrist_shift: tuple[float, float] = (0.0, 0.0),
    *,
    fov_zoom: float = 1.0,
) -> np.ndarray:
    """Losslessly align + FOV-match native wrist RGB (e.g. 640x480) into ACT's 320x240 fovy=61 frame."""
    zoom = max(1.0, float(fov_zoom))
    h, w = wrist_bgr.shape[:2]
    if zoom <= 1.001:
        img_320 = (
            cv2.resize(wrist_bgr, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
            if (h, w) != (BRIDGE_IMG_H, BRIDGE_IMG_W)
            else wrist_bgr.copy()
        )
        return _align_wrist_320(img_320, wrist_shift)
    sx = float(wrist_shift[0]) * (w / float(BRIDGE_IMG_W))
    sy = float(wrist_shift[1]) * (h / float(BRIDGE_IMG_H))
    cw, ch = w / zoom, h / zoom
    cx, cy = w * 0.5 - sx, h * 0.5 - sy
    scale_x = float(BRIDGE_IMG_W) / cw
    scale_y = float(BRIDGE_IMG_H) / ch
    M = np.array(
        [
            [scale_x, 0.0, -(cx - cw * 0.5) * scale_x],
            [0.0, scale_y, -(cy - ch * 0.5) * scale_y],
        ],
        dtype=np.float32,
    )
    return cv2.warpAffine(
        wrist_bgr,
        M,
        (BRIDGE_IMG_W, BRIDGE_IMG_H),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_REPLICATE,
    )


class FastRealForegroundSegmenter:
    """Zero-EdgeSAM ~6 ms CPU foreground segmenter duck-typing `EdgeSAMSegmenter` for real ACT v4.

    - Front camera (matched to `empty_table_bgr`): exposure-aligned CIELAB background subtraction
      (with automatic white-paper handling).
    - Wrist camera: shadow-immune CIELAB chroma + true-dark union (`dC >= 10` or `L <= 78 & dL <= -58`)
      that captures complete two-tone objects (bright cap + dark barrel) while rejecting wood shadows
      and white PLA gripper jaws.
    """

    def __init__(self, empty_table_bgr: np.ndarray | None = None) -> None:
        self._empty_bgr = None if empty_table_bgr is None else np.asarray(empty_table_bgr, dtype=np.uint8).copy()
        self.encode_calls = 0
        self.decode_calls = 0

    def _is_front_view(self, bgr: np.ndarray) -> bool:
        if self._empty_bgr is None or not bgr.size:
            return False
        h, w = bgr.shape[:2]
        bg = (
            cv2.resize(self._empty_bgr, (w, h), interpolation=cv2.INTER_AREA)
            if self._empty_bgr.shape[:2] != (h, w)
            else self._empty_bgr
        )
        top_h = max(12, int(round(h * 0.28)))
        mad = float(np.mean(np.abs(bgr[:top_h].astype(np.float32) - bg[:top_h].astype(np.float32))))
        return mad < 24.0

    def encode(self, bgr: np.ndarray) -> tuple[dict[str, Any], tuple[int, int, int, int, float]]:
        h, w = bgr.shape[:2]
        blur = cv2.GaussianBlur(bgr, (5, 5), 0)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
        is_front = self._is_front_view(bgr)
        bg_lab = None
        if is_front and self._empty_bgr is not None:
            bg = (
                cv2.resize(self._empty_bgr, (w, h), interpolation=cv2.INTER_AREA)
                if self._empty_bgr.shape[:2] != (h, w)
                else self._empty_bgr
            )
            bg_lab = cv2.cvtColor(cv2.GaussianBlur(bg, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        self.encode_calls += 1
        return {"lab": lab, "bg_lab": bg_lab, "is_front": is_front}, (h, w, h, w, 1.0)

    def decode(
        self,
        embedding: dict[str, Any],
        meta: tuple[int, int, int, int, float],
        points_xy: list[tuple[float, float]],
        labels: list[float],
    ) -> list[tuple[float, np.ndarray]]:
        h, w = int(meta[0]), int(meta[1])
        lab: np.ndarray = embedding["lab"]
        bg_lab: np.ndarray | None = embedding["bg_lab"]
        is_front: bool = bool(embedding["is_front"])
        self.decode_calls += 1

        # Parse positive prompt point & optional box [label 2=TL, 3=BR]
        pos_pts = [pt for pt, lb in zip(points_xy, labels) if float(lb) == 1.0]
        box_tl = next((pt for pt, lb in zip(points_xy, labels) if float(lb) == 2.0), None)
        box_br = next((pt for pt, lb in zip(points_xy, labels) if float(lb) == 3.0), None)
        if pos_pts:
            px, py = float(pos_pts[0][0]), float(pos_pts[0][1])
        elif box_tl is not None and box_br is not None:
            px, py = 0.5 * (box_tl[0] + box_br[0]), 0.5 * (box_tl[1] + box_br[1])
        elif points_xy:
            px, py = float(points_xy[0][0]), float(points_xy[0][1])
        else:
            return []
        ix, iy = int(np.clip(round(px), 0, w - 1)), int(np.clip(round(py), 0, h - 1))

        if is_front and bg_lab is not None:
            diff = lab - bg_lab
            dL_off = float(np.clip(np.median(diff[:, :, 0]), -25.0, 25.0))
            da_off = float(np.clip(np.median(diff[:, :, 1]), -12.0, 12.0))
            db_off = float(np.clip(np.median(diff[:, :, 2]), -12.0, 12.0))
            dL = diff[:, :, 0] - dL_off
            dC = np.hypot(diff[:, :, 1] - da_off, diff[:, :, 2] - db_off)
            fg = (dC >= 11.0) | (dL >= 16.0) | (dL <= -24.0)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        else:
            top = lab[: max(16, int(round(h * 0.75))), :, :]
            ch_top = np.hypot(top[:, :, 1] - 128.0, top[:, :, 2] - 128.0)
            neutral = (ch_top < 10.0) & (top[:, :, 0] > 110.0) & (top[:, :, 0] < 245.0)
            bg_med = np.median(top[neutral], axis=0) if int(neutral.sum()) >= 200 else np.median(top.reshape(-1, 3), axis=0)
            dL = lab[:, :, 0] - float(bg_med[0])
            dC = np.hypot(lab[:, :, 1] - float(bg_med[1]), lab[:, :, 2] - float(bg_med[2]))
            patch = lab[max(0, iy - 4) : min(h, iy + 5), max(0, ix - 4) : min(w, ix + 5)]
            p_med = np.median(patch.reshape(-1, 3), axis=0)
            is_white_prompt = (float(p_med[0]) - float(bg_med[0]) >= 22.0) and (
                math.hypot(float(p_med[1]) - float(bg_med[1]), float(p_med[2]) - float(bg_med[2])) < 8.0
            )
            is_dark = (lab[:, :, 0] <= 78.0) & (dL <= -58.0)
            fg = (dC >= 10.0) | is_dark | ((dL >= 22.0) if is_white_prompt else False)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        u8 = fg.astype(np.uint8) * 255
        u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, k_close)
        if box_tl is not None and box_br is not None and is_front:
            pad = 10
            bx0 = max(0, int(math.floor(min(box_tl[0], box_br[0]))) - pad)
            by0 = max(0, int(math.floor(min(box_tl[1], box_br[1]))) - pad)
            bx1 = min(w, int(math.ceil(max(box_tl[0], box_br[0]))) + pad)
            by1 = min(h, int(math.ceil(max(box_tl[1], box_br[1]))) + pad)
            box_mask = np.zeros_like(u8)
            box_mask[by0:by1, bx0:bx1] = 255
            clipped = cv2.bitwise_and(u8, box_mask)
            if int((clipped > 0).sum()) >= 25:
                u8 = clipped

        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(u8)
        best_m: np.ndarray | None = None
        cid = int(lbl[iy, ix])
        if cid > 0 and int(stats[cid, cv2.CC_STAT_AREA]) >= 25:
            best_m = lbl == cid
        else:
            max_snap = 36.0 if is_front else 52.0
            best_d = max_snap
            for idx in range(1, n_cc):
                if int(stats[idx, cv2.CC_STAT_AREA]) < 25:
                    continue
                ys, xs = np.nonzero(lbl == idx)
                d_min = float(np.sqrt(np.min((xs - ix) ** 2 + (ys - iy) ** 2)))
                if d_min < best_d:
                    best_d = d_min
                    best_m = lbl == idx

        if best_m is None:
            return []
        return [(0.96, best_m)]


def resolve_default_policy_dir(root_dir: Path = ROOT) -> Path:
    """Prefer Sim-to-Real domain-aligned ACT v4 weights when present, falling back to ACT v3."""
    v4_dir = Path(root_dir) / "logs" / "act_so101_vprompt_v4" / "pretrained_model"
    if (v4_dir / "config.json").is_file():
        return v4_dir
    return Path(root_dir) / "logs" / "act_so101_vprompt_v3" / "pretrained_model"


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
    lab = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2LAB)
    pix = hsv[sel]
    lab_pix = lab[sel].astype(np.float32)
    sat_med = float(np.median(pix[:, 1]))
    val_med = float(np.median(pix[:, 2]))
    lab_chroma = float(math.hypot(float(np.median(lab_pix[:, 1])) - 128.0, float(np.median(lab_pix[:, 2])) - 128.0))
    # CIELAB chroma separates pastel chromatic objects (e.g. lavender/purple LabC~18, S~40)
    # from truly neutral white/gray/black objects (LabC<=4 even when dark HSV S noise is ~24).
    if lab_chroma < 9.0 and sat_med < 42.0:
        if val_med >= 155.0:
            return "white"
        if val_med <= 78.0:
            return "black"
        return "gray"
    # Use chromatic pixels so specular white highlights do not skew the median hue.
    chroma_pix = pix[pix[:, 1] >= 24]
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


def _check_front_orientation(front: np.ndarray, reference: np.ndarray) -> None:
    """Reject a clear 180-degree mismatch. Rotating only RGB would invalidate the homography."""
    a, b = (cv2.resize(im, (80, 60), interpolation=cv2.INTER_AREA) for im in (front, reference))
    direct = float(cv2.absdiff(a, b).mean())
    rotated = float(cv2.absdiff(a, cv2.flip(b, -1)).mean())
    if direct - rotated > 20.0 and direct > 2.0 * rotated:
        raise ValueError(
            "Front view appears rotated 180 degrees relative to the reference. "
            "Check camera indices/rotation against the calibration image, then recapture the empty table."
        )


def _detect_white_paper_zone_mask(
    fg_lab: np.ndarray,
    bg_lab: np.ndarray,
    roi: np.ndarray,
    H_px_to_m: np.ndarray,
    calib_size: tuple[int, int] | None,
    *,
    min_zone_area_mm2: float = 12000.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Detect a large flat white sheet (e.g. A4/A5 paper) inside the workspace ROI."""
    h, w = fg_lab.shape[:2]
    dL_raw = fg_lab[:, :, 0] - bg_lab[:, :, 0]
    chroma_fg = np.hypot(fg_lab[:, :, 1] - 128.0, fg_lab[:, :, 2] - 128.0)
    raw = roi & (fg_lab[:, :, 0] > 192.0) & (chroma_fg < 14.0) & (dL_raw > 8.0)
    k_sz = max(3, int(round(w / 64.0)) | 1)
    paper_u8 = cv2.morphologyEx(
        raw.astype(np.uint8) * 255,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)),
    )
    cnts, _ = cv2.findContours(paper_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, None
    big = max(cnts, key=cv2.contourArea)
    area_px = float(cv2.contourArea(big))
    if area_px < max(120.0, (w * h) * 0.015):
        return None, None
    M = cv2.moments(big)
    if M["m00"] <= 1e-6:
        return None, None
    cx, cy = float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
    _, scale = _project(cx, cy, (h, w, 3), H_px_to_m, None, 0.0, calib_size)
    if area_px * float(scale) < float(min_zone_area_mm2):
        return None, None
    hull = cv2.convexHull(big)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, -1)
    hull_bool = (hull_mask > 0) & roi
    clean_paper = raw & hull_bool
    if int(clean_paper.sum()) < 60:
        return None, None
    return clean_paper, hull_bool


def _core_body_geometry(
    comp_mask: np.ndarray,
    front_shape: tuple[int, ...],
    H_px_to_m: np.ndarray,
    pinhole: Any | None,
    object_height_m: float,
    calib_size: tuple[int, int] | None,
    *,
    raw_mask: np.ndarray | None = None,
) -> tuple[float, float, dict[str, Any]]:
    """Compute solid-core centroid (stripping thin cables via distance transform) and table-plane PCA."""
    h, w = comp_mask.shape[:2]
    src_mask = (comp_mask & raw_mask) if (raw_mask is not None and int((comp_mask & raw_mask).sum()) >= 20) else comp_mask
    orig_u8 = src_mask.astype(np.uint8) * 255
    orig_area = int(src_mask.sum())
    dist = cv2.distanceTransform(orig_u8, cv2.DIST_L2, 5)
    max_d = float(dist.max()) if dist.size else 0.0
    core_mask = src_mask
    if max_d >= 2.2:
        thick = (dist >= 0.50 * max_d).astype(np.uint8) * 255
        n_c, lbl_c, st_c, _ = cv2.connectedComponentsWithStats(thick)
        if n_c > 1:
            best_c = max(range(1, n_c), key=lambda i: int(st_c[i, cv2.CC_STAT_AREA]))
            if int(st_c[best_c, cv2.CC_STAT_AREA]) >= max(12, int(0.14 * orig_area)):
                core_mask = lbl_c == best_c

    ys, xs = np.nonzero(core_mask)
    cx, cy = float(xs.mean()), float(ys.mean())
    ix, iy = int(np.clip(round(cx), 0, w - 1)), int(np.clip(round(cy), 0, h - 1))
    if not core_mask[iy, ix]:
        best_i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
        cx, cy = float(xs[best_i]), float(ys[best_i])

    # Project subsampled core pixels to table plane for metric length/width & minor grasp axis
    stride = max(1, len(xs) // 80)
    pts = []
    for x_i, y_i in zip(xs[::stride], ys[::stride]):
        xy_i, _ = _project(float(x_i), float(y_i), front_shape, H_px_to_m, pinhole, object_height_m, calib_size)
        pts.append(xy_i)
    geom: dict[str, Any] = {"length_mm": 0.0, "width_mm": 0.0, "aspect": 1.0, "minor_axis_xy": None}
    if len(pts) >= 5:
        arr = np.asarray(pts, dtype=np.float64)
        cov = np.cov((arr - arr.mean(axis=0)).T)
        if cov.shape == (2, 2) and np.all(np.isfinite(cov)):
            ev, evec = np.linalg.eigh(cov)
            ev = np.maximum(ev, 1e-6)
            length_mm = float(4.0 * math.sqrt(float(ev[-1])))
            width_mm = float(4.0 * math.sqrt(float(ev[0])))
            minor = evec[:, 0]
            nrm = float(np.linalg.norm(minor))
            geom = {
                "length_mm": round(length_mm, 1),
                "width_mm": round(width_mm, 1),
                "aspect": round(length_mm / max(1.0, width_mm), 2),
                "minor_axis_xy": (float(minor[0] / nrm), float(minor[1] / nrm)) if nrm > 1e-6 else None,
            }
    return cx, cy, geom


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
    exclude_mask: np.ndarray | None = None,
    detect_white_zones: bool = True,
    out_geom: dict[str, Any] | None = None,
) -> list[SceneMarkModel]:
    """Detect tabletop objects and optional white-paper zones via exposure-aligned CIELAB diff.

    Requires an empty-table reference frame captured with the arm parked at Home so the white PLA
    arm cancels out automatically while chromatic, white, dark, and on-paper objects segment cleanly.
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

    _check_front_orientation(front_bgr, bg)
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

    paper_raw: np.ndarray | None = None
    paper_hull: np.ndarray | None = None
    if detect_white_zones:
        paper_raw, paper_hull = _detect_white_paper_zone_mask(
            fg_lab, bg_lab, roi, H_px_to_m, calib_size, min_zone_area_mm2=max(12000.0, float(max_area_mm2))
        )

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _clean_mask(m_bool: np.ndarray, region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raw_u8 = m_bool.astype(np.uint8) * 255
        opened = cv2.morphologyEx(raw_u8, cv2.MORPH_OPEN, k_open)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close)
        opened[~region] = 0
        closed[~region] = 0
        if exclude_mask is not None and exclude_mask.shape == closed.shape:
            ex = exclude_mask.astype(bool)
            opened[ex] = 0
            closed[ex] = 0
        return closed, (opened > 0)

    # Bare-wood / outside-paper foreground mask (identical to legacy path when paper_hull is None)
    outside_roi = (
        roi & (~(cv2.dilate(paper_hull.astype(np.uint8) * 255, k_close) > 0))
        if paper_hull is not None
        else roi
    )
    mask_sources: list[tuple[np.ndarray, np.ndarray, bool]] = []
    if np.any(outside_roi):
        diff = fg_lab - bg_lab
        dL_off = float(np.clip(np.median(diff[:, :, 0][outside_roi]), -25.0, 25.0))
        da_off = float(np.clip(np.median(diff[:, :, 1][outside_roi]), -12.0, 12.0))
        db_off = float(np.clip(np.median(diff[:, :, 2][outside_roi]), -12.0, 12.0))
        dL = diff[:, :, 0] - dL_off
        da = diff[:, :, 1] - da_off
        db = diff[:, :, 2] - db_off
        chroma_diff = np.hypot(da, db)
        fg_out = outside_roi & (
            (chroma_diff >= float(chroma_thresh))
            | (dL >= float(bright_thresh))
            | (dL <= -float(dark_thresh))
        )
        m_cl, m_op = _clean_mask(fg_out, outside_roi)
        mask_sources.append((m_cl, m_op, False))

    if paper_raw is not None and paper_hull is not None:
        paper_med = np.median(fg_lab[paper_raw], axis=0)
        in_dL = fg_lab[:, :, 0] - float(paper_med[0])
        in_chroma = np.hypot(fg_lab[:, :, 1] - float(paper_med[1]), fg_lab[:, :, 2] - float(paper_med[2]))
        paper_er = cv2.erode(paper_hull.astype(np.uint8) * 255, k_open) > 0
        fg_in = paper_er & ((in_chroma >= 10.0) | (in_dL <= -22.0))
        m_cl, m_op = _clean_mask(fg_in, paper_er)
        mask_sources.append((m_cl, m_op, True))

    obj_entries: list[tuple[SceneMarkModel, dict[str, Any]]] = []
    for mask_u8, raw_open_bool, on_paper in mask_sources:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8)
        for idx in range(1, count):
            l, t, bw, bh, area = [int(v) for v in stats[idx]]
            if area < int(min_area_px):
                continue
            comp_mask = labels == idx
            cx, cy, geom = _core_body_geometry(
                comp_mask, front_bgr.shape, H_px_to_m, pinhole, object_height_m, calib_size,
                raw_mask=raw_open_bool,
            )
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
            geom["on_white_zone"] = bool(on_paper)
            mark = SceneMarkModel(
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
            obj_entries.append((mark, geom))

    obj_entries.sort(key=lambda item: (item[0].x_norm, item[0].y_norm))
    marks: list[SceneMarkModel] = []
    if out_geom is not None:
        out_geom.clear()
        if paper_hull is not None:
            out_geom["_paper_hull_mask"] = paper_hull.copy()
    for i, (mark, geom) in enumerate(obj_entries, 1):
        mark.id = str(i)
        marks.append(mark)
        if out_geom is not None:
            out_geom[mark.id] = geom

    if paper_hull is not None:
        ys_p, xs_p = np.nonzero(paper_hull)
        if len(xs_p) >= 60:
            k_in = max(5, int(round(w / 28.0)) | 1)
            paper_in = cv2.erode(paper_hull.astype(np.uint8) * 255, np.ones((k_in, k_in), np.uint8)) > 0
            ys_c, xs_c = np.nonzero(paper_in) if int(paper_in.sum()) >= 20 else (ys_p, xs_p)
            zx, zy = float(xs_c.mean()), float(ys_c.mean())
            zxy_mm, zscale = _project(zx, zy, front_bgr.shape, H_px_to_m, None, 0.0, calib_size)
            marks.append(
                SceneMarkModel(
                    id="Z1",
                    kind="zone",
                    y_norm=float(np.clip(zy * 1000.0 / h, 0.0, 1000.0)),
                    x_norm=float(np.clip(zx * 1000.0 / w, 0.0, 1000.0)),
                    bbox_norm=(
                        float(np.clip(int(ys_p.min()) * 1000.0 / h, 0.0, 1000.0)),
                        float(np.clip(int(xs_p.min()) * 1000.0 / w, 0.0, 1000.0)),
                        float(np.clip(int(ys_p.max() + 1) * 1000.0 / h, 0.0, 1000.0)),
                        float(np.clip(int(xs_p.max() + 1) * 1000.0 / w, 0.0, 1000.0)),
                    ),
                    area_px=int(len(xs_p)),
                    area_mm2=round(float(len(xs_p)) * float(zscale), 1),
                    approx_color="white",
                    table_xy_mm=(round(zxy_mm[0], 2), round(zxy_mm[1], 2)),
                )
            )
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
            if any(c.startswith("pick ") for c in choices):
                if "stop" not in choices:
                    raise ValueError(f"Requested offline mark {self.target_mark_id} is unavailable")
                selected = "stop"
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
        wrist_fov_zoom: float = 1.0,
        speed_scale: float = 0.5,
        max_step_deg: float = 4.5,
        max_frame_age_s: float = 1.0,
        max_episode_steps: int | None = 260,
        replan_settle_s: float = 0.18,
        save_som_preview: Path | None = None,
        telemetry_path: Path | None = None,
        step_observer: Callable[[int], None] | None = None,
        powered: bool = True,
        geom_hover_mm: float = 80.0,
        geom_grasp_mm: float = 20.0,
        geom_obj_height_mm: float = 28.0,
        geom_open: float = 0.45,
        geom_lift_mm: float = 65.0,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if table_calib is None or "H" not in table_calib:
            raise ValueError("RealRobotBackend requires a valid table calibration with homography H.")
        self.arm = arm
        self.rig = rig
        self.kin = arm.kin
        self.wrist_shift = (float(wrist_shift[0]), float(wrist_shift[1]))
        self.wrist_fov_zoom = max(1.0, float(wrist_fov_zoom))
        self.speed_scale = max(0.15, min(1.0, float(speed_scale)))
        self.step_dt = 1.0 / max(2.0, POLICY_HZ * self.speed_scale)
        self.max_step_deg = float(max_step_deg)
        self.max_frame_age_s = float(max_frame_age_s)
        self.replan_settle_s = max(0.0, float(replan_settle_s))
        self.save_som_preview = Path(save_som_preview) if save_som_preview is not None else None
        self.telemetry_path = Path(telemetry_path) if telemetry_path is not None else None
        self.geom_hover_mm = float(geom_hover_mm)
        self.geom_grasp_mm = float(geom_grasp_mm)
        self.geom_obj_height_mm = float(geom_obj_height_mm)
        self.geom_open = float(np.clip(geom_open, 0.20, 0.95))
        self.geom_lift_mm = float(geom_lift_mm)
        self._step_observer = step_observer
        self._clock = clock_fn
        self._sleep = sleep_fn
        self._t0 = float(clock_fn())

        self._hw_lock = threading.Lock()
        self._powered = bool(powered)
        self._preserve_initial_hold = bool(powered)
        self._prev_cmd: dict[str, float] | None = None
        self._last_sent_gripper_pct: float | None = None
        self.episode_steps_executed: int = 0
        self.max_episode_steps: int | None = max_episode_steps
        self.last_commanded_gripper_pct: float | None = None
        self.last_raw_front_bgr: np.ndarray | None = None
        self.floor_clamps: int = 0
        self._som_preview_saved_once: bool = False
        self._telemetry_rows: list[dict[str, Any]] = []
        self._audit_strips: list[np.ndarray] = []
        self._audit_filmstrip_path: Path | None = (
            Path(save_som_preview).with_name("real_rua_audit_filmstrip.jpg")
            if save_som_preview is not None
            else None
        )
        self._geom_strips: list[np.ndarray] = []
        self._keep_geom_strips: bool = False
        self._last_mark_geom: dict[str, Any] = {}
        self._geom_filmstrip_path: Path | None = (
            Path(save_som_preview).with_name("real_rua_geom_filmstrip.jpg")
            if save_som_preview is not None
            else None
        )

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
            if name == "wrist":
                img_320 = crop_align_wrist_320(img, self.wrist_shift, fov_zoom=self.wrist_fov_zoom)
            else:
                img_320 = (
                    cv2.resize(img, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
                    if img.shape[:2] != (BRIDGE_IMG_H, BRIDGE_IMG_W)
                    else img.copy()
                )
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

    def _is_at_home_pose(self, pose: dict[str, float], tol_deg: float = 6.5) -> bool:
        return all(abs(float(pose[j]) - float(DEFAULT_HOME_DEG[j])) <= tol_deg for j in ARM_JOINTS)

    def _moved_arm_exclusion_mask(self, shape_hw: tuple[int, int], pose: dict[str, float]) -> np.ndarray | None:
        """Project moved arm links & gripper into front image so non-Home SoM never spawns phantom arm marks."""
        if self._is_at_home_pose(pose):
            return None
        h, w = shape_hw
        mask = np.zeros((h, w), dtype=np.uint8)
        q5 = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
        frames = self.kin.frames(q5)
        pts_3d = [
            frames["shoulder_lift"][:3, 3],
            frames["elbow_flex"][:3, 3],
            frames["wrist_flex"][:3, 3],
            frames["wrist_roll"][:3, 3],
            frames["gripper_frame_joint"][:3, 3],
            self.kin.grasp_center(q5, (0.028, 0.0, 0.0)),
        ]
        rad_link = max(14, int(round(w * 0.08)))
        rad_shadow = max(10, int(round(w * 0.055)))

        def _proj_px(xyz: np.ndarray, use_height: bool) -> tuple[int, int] | None:
            try:
                z_h = max(0.0, float(xyz[2]) - self.table_z(float(xyz[0]), float(xyz[1]))) if use_height else 0.0
                yn, xn = self.table_xy_m_to_pixel_norm(float(xyz[0]), float(xyz[1]), object_height_m=z_h)
                return int(round(xn / 1000.0 * w)), int(round(yn / 1000.0 * h))
            except Exception:
                return None

        segments = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 5), (4, 5)]
        for ia, ib in segments:
            pa, pb = pts_3d[ia], pts_3d[ib]
            for k in range(7):
                p = pa + (k / 6.0) * (pb - pa)
                uv_air = _proj_px(p, use_height=True)
                if uv_air is not None:
                    cv2.circle(mask, uv_air, rad_link, 255, -1)
                if ia >= 2:
                    uv_sh = _proj_px(p, use_height=False)
                    if uv_sh is not None:
                        cv2.circle(mask, uv_sh, rad_shadow, 255, -1)
        return mask > 0

    def detect_scene_marks(self, front_bgr: np.ndarray) -> list[SceneMarkModel]:
        with self._hw_lock:
            pose = self._read_pose_locked()
        exclude = self._moved_arm_exclusion_mask(front_bgr.shape[:2], pose) if front_bgr is not None else None
        geom_out: dict[str, Any] = {}
        marks = detect_real_scene_marks(
            front_bgr,
            self.empty_table_bgr,
            self._H_px_to_m,
            self._pinhole,
            calib_size=(self._calib_w, self._calib_h),
            exclude_mask=exclude,
            out_geom=geom_out,
        )
        self._last_mark_geom = geom_out
        if self.save_som_preview is not None and front_bgr is not None:
            try:
                vis = render_som_overlay(front_bgr, marks, output_size=(640, 480))
                self.save_som_preview.parent.mkdir(parents=True, exist_ok=True)
                if not self._som_preview_saved_once:
                    target_path = self.save_som_preview
                    self._som_preview_saved_once = True
                else:
                    target_path = self.save_som_preview.with_name(
                        f"{self.save_som_preview.stem}_latest{self.save_som_preview.suffix}"
                    )
                cv2.imwrite(str(target_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
            except Exception:
                pass
        return marks

    def prompt_box_for_pixel(
        self,
        front_bgr: np.ndarray,
        px: float,
        py: float,
    ) -> tuple[float, float, float, float] | None:
        """Return clean padded Home-frame SoM bbox `(x0, y0, x1, y1)` for EdgeSAM when non-overlapping."""
        if front_bgr is None or self.empty_table_bgr is None:
            return None
        with self._hw_lock:
            pose = self._read_pose_locked()
        if not self._is_at_home_pose(pose, tol_deg=10.0):
            return None
        marks = detect_real_scene_marks(
            front_bgr,
            self.empty_table_bgr,
            self._H_px_to_m,
            self._pinhole,
            calib_size=(self._calib_w, self._calib_h),
        )
        return self._prompt_box_from_marks(marks, front_bgr.shape[:2], px, py)

    @staticmethod
    def _prompt_box_from_marks(
        marks: Sequence[SceneMarkModel], shape_hw: tuple[int, int], px: float, py: float,
    ) -> tuple[float, float, float, float] | None:
        h, w = shape_hw
        cands: list[tuple[bool, float, tuple[float, float, float, float]]] = []
        for m in marks:
            if m.kind != "object":
                continue
            t, l, b, r = (
                m.bbox_norm[0] * h / 1000.0,
                m.bbox_norm[1] * w / 1000.0,
                m.bbox_norm[2] * h / 1000.0,
                m.bbox_norm[3] * w / 1000.0,
            )
            inside = (l - 2.0 <= px <= r + 2.0) and (t - 2.0 <= py <= b + 2.0)
            dist = math.hypot(m.x_norm * w / 1000.0 - px, m.y_norm * h / 1000.0 - py)
            if inside or dist <= 20.0:
                box = (
                    float(max(0.0, l - 4.0)),
                    float(max(0.0, t - 4.0)),
                    float(min(w - 1.0, r + 4.0)),
                    float(min(h - 1.0, b + 4.0)),
                )
                cands.append((not inside, dist, box))
        if sum(1 for c in cands if not c[0]) > 1:
            return None
        return min(cands)[2] if cands else None

    # --- Real <-> Sim Gripper Span Normalization (128.97 deg real vs 110.0 deg MuJoCo policy) ---

    def _gripper_empty_pct(self) -> float:
        cfg = getattr(self.arm, "cfg", None) or {}
        return float(cfg.get("gripper_empty_pct", 1.09))

    def _real_gripper_span_deg(self) -> float:
        span_fn = getattr(self.arm, "_gripper_span_deg", None)
        if callable(span_fn):
            try:
                val = float(span_fn())
                if val > 20.0:
                    return val
            except Exception:
                pass
        return float(SIM_POLICY_GRIPPER_SPAN_DEG)

    def gripper_span_deg(self) -> float:
        """Expose calibrated real gripper angular span (e.g. 128.97 deg) for RuaRuntime jaw kinematics."""
        return self._real_gripper_span_deg()

    def _best_minor_axis_yaw(
        self,
        xy_mm: tuple[float, float],
        minor_axis_xy: tuple[float, float],
        *,
        z_hover_mm: float,
        z_grasp_mm: float,
        open_pct: float,
    ) -> float:
        """Select cable-safe wrist_roll in [-85, +85] deg aligning jaws perpendicular to an elongated object."""
        span = self._real_gripper_span_deg()
        mid_x = float(self.kin.jaw_kinematics(open_pct, span_deg=span)["mid_x_m"])
        jaw_off = (mid_x, 0.0, 0.0)
        q_seed = np.array([float(DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS], dtype=float)
        tx, ty = float(xy_mm[0]) / 1000.0, float(xy_mm[1]) / 1000.0
        tz = self.table_z(tx, ty)
        minor = np.asarray(minor_axis_xy, dtype=float)
        best_yaw = 0.0
        best_score = -1.0
        for roll in range(-85, 86, 5):
            q_h, pe_h, tilt_h = self.kin.ik(
                [tx, ty, tz + z_hover_mm / 1000.0], q_seed, float(roll), ARM_LIMITS, point_down=True, jaw_offset_m=jaw_off
            )
            if pe_h > 0.0055 or tilt_h > 25.0:
                continue
            q_g, pe_g, tilt_g = self.kin.ik(
                [tx, ty, tz + z_grasp_mm / 1000.0], q_h, float(roll), ARM_LIMITS, point_down=True, jaw_offset_m=jaw_off
            )
            if pe_g > 0.0055 or tilt_g > 25.0:
                continue
            if min(self.floor_clearances_m(q_g, open_pct, open_pct).values()) < 0.0:
                continue
            align = abs(float(np.dot(self.kin.jaw_axis_xy(q_g), minor)))
            score = align - 0.0005 * abs(roll)
            if score > best_score:
                best_score = score
                best_yaw = float(roll)
        return best_yaw

    def geometric_pick_defaults(self, mark: SceneMarkModel | None = None) -> dict[str, float]:
        """Real-hardware defaults for pure-RUA `ToolProfile.GEOMETRIC_ONLY` high-level picks."""
        zh = float(self.geom_hover_mm)
        zg = float(self.geom_grasp_mm)
        dz = float(self.geom_lift_mm)
        obj_h = float(self.geom_obj_height_mm)
        g_open = float(self.geom_open)
        yaw = 0.0
        if mark is not None:
            geom = self._last_mark_geom.get(mark.id) if isinstance(self._last_mark_geom, dict) else None
            if isinstance(geom, dict):
                aspect = float(geom.get("aspect", 1.0))
                width_mm = float(geom.get("width_mm", 99.0))
                minor = geom.get("minor_axis_xy")
                if (
                    aspect >= 1.75
                    and width_mm <= 45.0
                    and mark.approx_color in ("black", "gray")
                    and minor is not None
                    and mark.table_xy_mm is not None
                ):
                    zg = 9.5
                    obj_h = 10.0
                    g_open = 0.38
                    yaw = self._best_minor_axis_yaw(
                        mark.table_xy_mm, minor, z_hover_mm=zh, z_grasp_mm=zg, open_pct=g_open * 100.0
                    )
            if mark.approx_color == "purple":
                obj_h = max(obj_h, 30.0)
        return {
            "z_hover_mm": zh,
            "z_grasp_mm": zg,
            "dz_lift_mm": dz,
            "object_height_mm": obj_h,
            "gripper_opening": g_open,
            "jaw_yaw_deg": yaw,
            "speed_scale": float(min(1.0, max(0.35, self.speed_scale))),
        }

    def cartesian_trim_target(
        self,
        wp_m: np.ndarray,
        cmd: dict[str, float],
        jaw_yaw_deg: float,
        jaw_off: tuple[float, float, float],
        point_down: bool,
    ) -> dict[str, float] | None:
        """One-shot encoder-feedback trim compensating real P=24 gravity sag (bounded <=12 mm, <=6 deg)."""
        with self._hw_lock:
            pose = self._read_pose_locked()
        q_meas = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
        q_cmd = np.array([float(cmd[j]) for j in ARM_JOINTS], dtype=float)
        meas_pt = np.asarray(self.kin.grasp_center(q_meas, jaw_off), dtype=float)
        wp = np.asarray(wp_m, dtype=float)
        err = wp - meas_pt
        if float(np.linalg.norm(err)) < 0.002:
            return None
        trim_m = np.clip(err, -0.012, 0.012)
        lims = [
            (
                max(float(self.arm._limits[j][0]), float(ARM_LIMITS[i][0])),
                min(float(self.arm._limits[j][1]), float(ARM_LIMITS[i][1])),
            )
            for i, j in enumerate(ARM_JOINTS)
        ]
        q_sol, pe, tilt = self.kin.ik(
            wp + trim_m,
            q_cmd,
            float(jaw_yaw_deg),
            lims,
            point_down=bool(point_down),
            jaw_offset_m=jaw_off,
        )
        if pe > 0.015 or (point_down and tilt > 25.0):
            return None
        delta = np.asarray(q_sol, dtype=float) - q_cmd
        max_d = float(np.max(np.abs(delta)))
        if max_d < 0.15:
            return None
        if max_d > 6.0:
            delta = delta * (6.0 / max_d)
        q_out = q_cmd + delta
        out = {j: float(self.arm._clamp(j, float(q_out[i]))) for i, j in enumerate(ARM_JOINTS)}
        out["gripper"] = float(self.arm._clamp("gripper", float(cmd["gripper"])))
        out = _clamp_joints(out)
        if max(abs(out[j] - float(cmd[j])) for j in ARM_JOINTS) < 0.15:
            return None
        q_trim = np.array([out[j] for j in ARM_JOINTS], dtype=float)
        trim_up = float(self.kin.tcp(q_trim)[2]) > float(self.kin.tcp(q_cmd)[2]) + 0.001
        if not trim_up:
            clrs = self.floor_clearances_m(q_trim, float(cmd["gripper"]), float(out["gripper"]))
            if min(clrs.values()) < 0.0:
                return None
        return out

    def on_cartesian_step_done(self, step_index: int, action_name: str, receipt: Any) -> None:
        """Log pure-RUA geometric step progress and append [front | wrist] visual audit strip."""
        tcp = getattr(receipt, "achieved_tcp_mm", None)
        ach_g = float(getattr(receipt, "achieved_gripper_opening", 0.0)) * 100.0
        ss = bool(getattr(receipt, "stopped_short", False))
        outcome = getattr(getattr(receipt, "outcome", None), "value", str(getattr(receipt, "outcome", "")))
        print(
            f"  [geom step={step_index} {action_name}] outcome={outcome} tcp_mm={tcp} g={ach_g:.1f}% stopped_short={ss}",
            flush=True,
        )
        if self._geom_filmstrip_path is None:
            return
        try:
            with self._hw_lock:
                frames = self._capture_frames_locked(("front", "wrist"))
            f320 = cv2.resize(frames["front"], (320, 240))
            w320 = cv2.resize(frames["wrist"], (320, 240))
            panel = np.hstack([f320, w320])
            bar = np.zeros((26, panel.shape[1], 3), dtype=np.uint8)
            banner = f"PURE-RUA s={step_index} {action_name} | {outcome} tcp={tcp} g={ach_g:.1f}% ss={ss}"
            cv2.putText(bar, banner[:96], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 160), 1, cv2.LINE_AA)
            if step_index == 0 and not self._keep_geom_strips:
                self._geom_strips.clear()
            self._geom_strips.append(np.vstack([bar, panel]))
            self._geom_filmstrip_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(
                str(self._geom_filmstrip_path),
                np.vstack(self._geom_strips),
                [cv2.IMWRITE_JPEG_QUALITY, 90],
            )
        except Exception:
            pass

    def policy_to_real_gripper_pct(self, policy_pct: float) -> float:
        """Convert ACT's 110-deg-trained gripper % into identical physical jaw angle on calibrated real span."""
        p = float(np.clip(policy_pct, 0.0, 100.0))
        if p <= 0.5:
            return 0.0
        empty = self._gripper_empty_pct()
        real_span = self._real_gripper_span_deg()
        phys_deg = (p / 100.0) * float(SIM_POLICY_GRIPPER_SPAN_DEG)
        return float(np.clip(empty + (phys_deg / real_span) * 100.0, 0.0, 100.0))

    def real_to_policy_gripper_pct(self, real_pct: float) -> float:
        """Convert real encoder gripper % into ACT's 110-deg-trained physical opening %."""
        return self._policy_opening(real_pct, self._gripper_empty_pct(), self._real_gripper_span_deg())

    @staticmethod
    def _policy_opening(real_pct: float, empty_pct: float, span_deg: float) -> float:
        return float(np.clip((real_pct - empty_pct) * span_deg / SIM_POLICY_GRIPPER_SPAN_DEG, 0.0, 100.0))

    def map_policy_state(self, pose: dict[str, float]) -> dict[str, float]:
        out = {j: float(pose[j]) for j in ALL_JOINTS}
        out["gripper"] = self.real_to_policy_gripper_pct(float(pose["gripper"]))
        return out

    # --- Optional Real-Hardware Hooks for `make_act_v3_skill_runner` ---

    def before_skill_replan(self) -> None:
        """Brief blur-free settle pause before wrist/front replan capture on real servos."""
        if self.replan_settle_s > 0.0:
            self._sleep(self.replan_settle_s)

    @staticmethod
    def _defer_home_recalibration(bridge: Any) -> None:
        # Do not lock an oblique Home observation into all subsequent wrist projections.
        if getattr(bridge, "wrist_recalibrated", False) and getattr(bridge, "p_world_init", None) is not None:
            bridge.p_world = np.asarray(bridge.p_world_init, dtype=float).copy()
            bridge.wrist_recalibrated = False

    def on_skill_replan(
        self,
        step_i: int,
        front_320: np.ndarray,
        wrist_320: np.ndarray,
        front_mask: np.ndarray | None,
        wrist_mask: np.ndarray | None,
        bridge: Any,
        pose: dict[str, float],
        img_size: int,
    ) -> None:
        """Log real-robot replan telemetry, guard step-0 wrist recalibration, and save audit filmstrip."""
        if step_i == 0:
            self._audit_strips.clear()
            self._defer_home_recalibration(bridge)
        q5 = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
        tcp = self.kin.tcp(q5)
        z_cm = (float(tcp[2]) - self.table_z(float(tcp[0]), float(tcp[1]))) * 100.0
        f_px = int((front_mask > 127).sum()) if front_mask is not None else 0
        w_px = int((wrist_mask > 127).sum()) if wrist_mask is not None else 0
        recal = bool(getattr(bridge, "wrist_recalibrated", False))
        print(
            f"  [act replan step={step_i:3d}] tcp=({tcp[0]*100:.1f},{tcp[1]*100:.1f},{tcp[2]*100:.1f})cm "
            f"z_above={z_cm:.1f}cm g={float(pose['gripper']):.1f}% f_px={f_px} w_px={w_px} recal={recal}",
            flush=True,
        )
        if self._audit_filmstrip_path is not None:
            try:
                banner = (
                    f"RUA LIVE step={step_i:3d} tcp=({tcp[0]*100:.1f},{tcp[1]*100:.1f})cm "
                    f"z={z_cm:.1f}cm g={float(pose['gripper']):.1f}% f={f_px} w={w_px} recal={recal}"
                )
                strip = _draw_audit_strip(front_320, wrist_320, front_mask, wrist_mask, bridge, pose, img_size, banner)
                self._audit_strips.append(strip)
                self._audit_filmstrip_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(
                    str(self._audit_filmstrip_path),
                    np.vstack(self._audit_strips),
                    [cv2.IMWRITE_JPEG_QUALITY, 90],
                )
            except Exception:
                pass

    def filter_skill_action(self, raw_cmd: dict[str, float]) -> dict[str, float]:
        """Map policy gripper span to real span, clamp calibrated limits, and apply firm-pinch assist."""
        with self._hw_lock:
            pose = self._read_pose_locked()
            cmd = {j: float(self.arm._clamp(j, float(raw_cmd[j]))) for j in ARM_JOINTS}
            g_real = self.policy_to_real_gripper_pct(float(raw_cmd["gripper"]))
            cmd["gripper"] = float(self.arm._clamp("gripper", g_real))
            if float(raw_cmd["gripper"]) < 14.0 and pose["gripper"] > cmd["gripper"] + 4.5:
                cmd["gripper"] = 0.0
            return cmd

    def is_grasp_held(
        self,
        *,
        has_descended: bool,
        z_above_m: float,
        grip_meas: float,
        grip_cmd: float,
        step_i: int,
    ) -> tuple[bool, int]:
        """Real-hardware grasp verification using actual sent gripper command and calibrated `classify_grasp`."""
        with self._hw_lock:
            load = self.arm._read_gripper_load() if hasattr(self.arm, "_read_gripper_load") else None
            g_info = self.arm.classify_grasp(float(grip_meas), load, goal_pct=float(grip_cmd))
        held = bool(has_descended and step_i >= 55 and float(z_above_m) >= 0.040 and g_info.get("held"))
        return held, 6

    def is_grasp_empty_missed(
        self,
        *,
        has_descended: bool,
        z_above_m: float,
        grip_meas: float,
        grip_cmd: float,
        step_i: int,
        held_steps: int,
    ) -> bool:
        """Early-exit detector when real arm has descended, pinched empty air, and lifted back up."""
        empty_thresh = self._gripper_empty_pct() + 3.0
        return bool(
            has_descended
            and step_i >= 64
            and held_steps == 0
            and float(z_above_m) >= 0.042
            and float(grip_cmd) <= 10.0
            and float(grip_meas) <= empty_thresh
        )

    def _slew_and_lead_limit(
        self,
        pose: dict[str, float],
        target_cmd: dict[str, float],
        prev_cmd: dict[str, float],
        *,
        max_lead_deg: float = 22.0,
        max_grip_step_pct: float = 12.0,
        max_grip_lead_pct: float = 45.0,
    ) -> dict[str, float]:
        """Single-step joint slew & tracking-lead limiter (runs BEFORE Z-lift IK so slew never breaks IK)."""
        out: dict[str, float] = {}
        for j in ARM_JOINTS:
            clamped = float(self.arm._clamp(j, float(target_cmd[j])))
            step_lim = float(prev_cmd[j]) + float(
                np.clip(clamped - float(prev_cmd[j]), -self.max_step_deg, self.max_step_deg)
            )
            lead_lim = float(pose[j]) + float(np.clip(step_lim - float(pose[j]), -max_lead_deg, max_lead_deg))
            out[j] = float(self.arm._clamp(j, lead_lim))
        g_clamped = float(self.arm._clamp("gripper", float(target_cmd["gripper"])))
        g_step = float(prev_cmd["gripper"]) + float(
            np.clip(g_clamped - float(prev_cmd["gripper"]), -max_grip_step_pct, max_grip_step_pct)
        )
        g_lead = float(pose["gripper"]) + float(np.clip(g_step - float(pose["gripper"]), -max_grip_lead_pct, max_grip_lead_pct))
        out["gripper"] = float(self.arm._clamp("gripper", g_lead))
        return out

    def _lift_z_for_floor_clearance(
        self,
        pose: dict[str, float],
        slew_cmd: dict[str, float],
        *,
        prev_cmd: dict[str, float] | None = None,
        min_clear_m: float = 0.0,
        hard_abort_m: float = -0.015,
        max_lead_deg: float = 22.0,
    ) -> tuple[dict[str, float], bool, bool]:
        """Lift TCP Z of an ALREADY slew-limited single-step target within slew/lead joint bounds.

        Solving IK inside `[ref +/- max_step_deg] cap [pose +/- max_lead_deg]` guarantees downstream
        `safe_filter_action` never clips the coupled 3-joint Z-lift solution back into the floor.
        If `pose` is sagged so low that closing through the moving-jaw bottom dead center cannot clear
        the floor in 1 tick, holds gripper opening for that recovery tick so `+X` slide is never frozen.
        """
        kin = getattr(self.arm, "kin", None)
        if kin is None or not callable(getattr(kin, "ik", None)) or not callable(getattr(kin, "tcp", None)):
            return slew_cmd, False, False

        ref = prev_cmd if prev_cmd is not None else pose
        q_cur = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
        q_slew = np.array([float(slew_cmd[j]) for j in ARM_JOINTS], dtype=float)
        g_cur = float(pose["gripper"])
        g_tgt = float(slew_cmd["gripper"])
        g_lo, g_hi = min(g_cur, g_tgt), max(g_cur, g_tgt)

        cl_slew = self.arm._floor_clearances(q_slew, g_lo, g_hi)
        worst_slew = min(cl_slew.values()) if cl_slew else 0.0
        if worst_slew >= min_clear_m - 1e-5:
            return slew_cmd, False, False

        cl_cur = self.arm._floor_clearances(q_cur, g_lo, g_hi)
        worst_cur = min(cl_cur.values()) if cl_cur else 0.0
        if worst_slew < hard_abort_m and worst_cur < hard_abort_m:
            return slew_cmd, False, False

        # Build exact per-joint box accepted untouched by `safe_filter_action`
        box_lims: list[tuple[float, float]] = []
        for j in ARM_JOINTS:
            a_lo, a_hi = self.arm._limits[j]
            s_lo = max(float(a_lo), float(ref[j]) - self.max_step_deg, float(pose[j]) - max_lead_deg)
            s_hi = min(float(a_hi), float(ref[j]) + self.max_step_deg, float(pose[j]) + max_lead_deg)
            if s_lo > s_hi:
                s_lo = s_hi = float(self.arm._clamp(j, float(pose[j])))
            box_lims.append((s_lo, s_hi))

        def _solve_lifted(grip_lo: float, grip_hi: float, base_worst: float) -> tuple[np.ndarray | None, float]:
            tcp = np.asarray(kin.tcp(q_slew), dtype=float).copy()
            roll = float(q_slew[4])
            seed = q_slew.copy()
            z_start = float(tcp[2])
            best_q: np.ndarray | None = None
            best_w = base_worst
            for _ in range(7):
                step_up = max(0.002, min(0.006, (min_clear_m - best_w) + 0.0008))
                tcp[2] += step_up
                if float(tcp[2]) - z_start > 0.025:
                    break
                q_try, pe, tilt = kin.ik(tcp, seed, roll, box_lims, point_down=True, iters=35, warm_only=True)
                if pe > 0.008 or tilt > 28.0:
                    continue
                w_try = min(self.arm._floor_clearances(q_try, grip_lo, grip_hi).values())
                seed = q_try
                if w_try > best_w + 1e-4:
                    best_w = w_try
                    best_q = q_try.copy()
                if best_w >= min_clear_m - 1e-5:
                    break
            return best_q, best_w

        best_q, best_w = _solve_lifted(g_lo, g_hi, min(worst_slew, worst_cur))
        grip_held = False
        is_closing = g_tgt < g_cur - 0.5
        # If 1 slew tick cannot reach 0 mm while ALSO swinging the moving jaw through its -5 mm dip,
        # pause gripper closing for this recovery tick so Z lifts cleanly and +X never freezes!
        if (best_q is None or best_w < min_clear_m - 1e-5) and is_closing:
            w_cur_hold = min(self.arm._floor_clearances(q_cur, g_cur, g_cur).values())
            w_slew_hold = min(self.arm._floor_clearances(q_slew, g_cur, g_cur).values())
            q_hold_try, w_hold_try = _solve_lifted(g_cur, g_cur, min(w_slew_hold, w_cur_hold))
            if q_hold_try is not None and (w_hold_try >= min_clear_m - 1e-5 or w_hold_try > w_cur_hold + 2e-4):
                best_q, best_w = q_hold_try, w_hold_try
                grip_held = True

        if best_q is not None and (best_w >= min_clear_m - 1e-5 or best_w > worst_cur + 2e-4):
            lifted = {j: float(self.arm._clamp(j, float(best_q[i]))) for i, j in enumerate(ARM_JOINTS)}
            lifted["gripper"] = g_cur if grip_held else g_tgt
            return lifted, True, grip_held
        return slew_cmd, False, False

    def _enforce_workspace_xy(
        self,
        cmd: dict[str, float],
        fallback_cmd: dict[str, float],
    ) -> dict[str, float]:
        """Prevent real commands from driving TCP further outside calibrated tabletop XY bounds."""
        bounds = self.workspace_bounds_mm()
        x_lo, x_hi = bounds["x_mm"][0] / 1000.0, bounds["x_mm"][1] / 1000.0
        y_lo, y_hi = bounds["y_mm"][0] / 1000.0, bounds["y_mm"][1] / 1000.0
        q_c = np.array([float(cmd[j]) for j in ARM_JOINTS], dtype=float)
        tcp_c = self.kin.tcp(q_c)
        if x_lo <= float(tcp_c[0]) <= x_hi and y_lo <= float(tcp_c[1]) <= y_hi:
            return cmd
        q_f = np.array([float(fallback_cmd[j]) for j in ARM_JOINTS], dtype=float)
        tcp_f = self.kin.tcp(q_f)

        def _violation(t: np.ndarray) -> float:
            vx = max(0.0, x_lo - float(t[0])) + max(0.0, float(t[0]) - x_hi)
            vy = max(0.0, y_lo - float(t[1])) + max(0.0, float(t[1]) - y_hi)
            return vx + vy

        if _violation(tcp_c) <= _violation(tcp_f) + 1e-5:
            return cmd
        held = {j: float(self.arm._clamp(j, float(fallback_cmd[j]))) for j in ARM_JOINTS}
        held["gripper"] = float(cmd["gripper"])
        return held

    def step_joints_safe(self, target_deg: dict[str, float], steps: int = 1) -> int:
        """Execute slew-first Z-lifted, floor-guarded, telemetry-logged real servo ticks."""
        n_steps = int(steps)
        if n_steps < 0:
            raise ValueError(f"steps must be non-negative, got {n_steps}")
        if n_steps == 0:
            return 0
        clamped_in = {j: float(self.arm._clamp(j, float(target_deg[j]))) for j in ALL_JOINTS}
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
                self._preserve_initial_hold = False

                slew_cmd = self._slew_and_lead_limit(pose, clamped_in, self._prev_cmd)
                cmd_adj, z_lifted, grip_held = self._lift_z_for_floor_clearance(
                    pose,
                    slew_cmd,
                    prev_cmd=self._prev_cmd,
                )
                safe_cmd, clearances = safe_filter_action(
                    self.arm,
                    pose,
                    cmd_adj,
                    prev_cmd=self._prev_cmd,
                    max_step_deg=self.max_step_deg,
                )
                # Synchronized close guard: if safe_filter_action STILL froze forward +X motion by >2mm
                # during an active closing stroke, hold gripper opening for this tick.
                q_slew5 = np.array([float(slew_cmd[j]) for j in ARM_JOINTS], dtype=float)
                q_safe5 = np.array([float(safe_cmd[j]) for j in ARM_JOINTS], dtype=float)
                if (
                    not grip_held
                    and float(safe_cmd["gripper"]) < float(pose["gripper"]) - 0.5
                    and float(self.kin.tcp(q_slew5)[0] - self.kin.tcp(q_safe5)[0]) > 0.002
                ):
                    safe_cmd["gripper"] = float(pose["gripper"])
                    grip_held = True

                safe_cmd = self._enforce_workspace_xy(safe_cmd, self._prev_cmd)
                if z_lifted or (
                    any(abs(safe_cmd[j] - slew_cmd[j]) > 0.5 for j in ARM_JOINTS)
                    and min(clearances.values()) < 0.004
                ):
                    self.floor_clamps += 1

                self.arm._send(safe_cmd)
                self._prev_cmd = dict(safe_cmd)
                self._last_sent_gripper_pct = float(safe_cmd["gripper"])
                self.last_commanded_gripper_pct = float(safe_cmd["gripper"])
                self.episode_steps_executed += 1
                executed += 1

                if self.telemetry_path is not None:
                    q_meas5 = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
                    q_tgt5 = np.array([float(clamped_in[j]) for j in ARM_JOINTS], dtype=float)
                    q_out5 = np.array([float(safe_cmd[j]) for j in ARM_JOINTS], dtype=float)
                    tcp_meas = self.kin.tcp(q_meas5)
                    tcp_tgt = self.kin.tcp(q_tgt5)
                    tcp_out = self.kin.tcp(q_out5)
                    tz_m = self.table_z(float(tcp_meas[0]), float(tcp_meas[1]))
                    load_val = self.arm._read_gripper_load() if hasattr(self.arm, "_read_gripper_load") else None
                    self._telemetry_rows.append(
                        {
                            "step": int(self.episode_steps_executed),
                            "t_s": round(float(t_tick - self._t0), 4),
                            "pose_deg": {j: round(float(pose[j]), 3) for j in ALL_JOINTS},
                            "target_in_deg": {j: round(float(clamped_in[j]), 3) for j in ALL_JOINTS},
                            "slew_cmd_deg": {j: round(float(slew_cmd[j]), 3) for j in ALL_JOINTS},
                            "safe_cmd_deg": {j: round(float(safe_cmd[j]), 3) for j in ALL_JOINTS},
                            "z_lifted": bool(z_lifted),
                            "grip_sync_held": bool(grip_held),
                            "tcp_meas_mm": [round(float(v * 1000.0), 2) for v in tcp_meas],
                            "tcp_target_mm": [round(float(v * 1000.0), 2) for v in tcp_tgt],
                            "tcp_safe_mm": [round(float(v * 1000.0), 2) for v in tcp_out],
                            "table_z_mm": round(float(tz_m * 1000.0), 2),
                            "clearances_mm": {str(k): round(float(v * 1000.0), 2) for k, v in clearances.items()},
                            "gripper_load": load_val,
                        }
                    )

                if self._step_observer is not None:
                    self._step_observer(self.episode_steps_executed)

            elapsed = float(self._clock()) - t_tick
            if elapsed < self.step_dt:
                self._sleep(self.step_dt - elapsed)
        return executed

    def flush_telemetry(self) -> Path | None:
        """Write buffered per-step black-box telemetry rows to disk as JSONL."""
        if self.telemetry_path is None or not self._telemetry_rows:
            return None
        self.telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in self._telemetry_rows) + "\n"
        self.telemetry_path.write_text(payload, encoding="utf-8")
        return self.telemetry_path

    def sync_goal_to_present(self) -> dict[str, float]:
        """Anti-whip sync: align Goal_Position to Present_Position on hardware bus and local slew state."""
        with self._hw_lock:
            bus = getattr(getattr(self.arm, "_robot", None), "bus", None)
            if bus is not None:
                _sync_goals_to_present(bus)
            pose = self._read_pose_locked()
            self._prev_cmd = dict(pose)
            self._last_sent_gripper_pct = float(pose["gripper"])
            self.last_commanded_gripper_pct = float(pose["gripper"])
            return pose

    def on_runtime_enable(self) -> None:
        """Runtime `enable` hook: preserve crisp Home anti-gravity hold if already powered at episode start."""
        with self._hw_lock:
            if self._powered and self._preserve_initial_hold and self.episode_steps_executed == 0:
                if self._prev_cmd is None:
                    self._prev_cmd = self._read_pose_locked()
                self._preserve_initial_hold = False
                return
        self.sync_goal_to_present()
        self.set_powered(True)

    def on_runtime_stop(self) -> None:
        """Runtime `stop` hook: freeze 5 arm joints at Present while preserving active gripper squeeze torque."""
        with self._hw_lock:
            if not self._powered:
                self._prev_cmd = None
                self._last_sent_gripper_pct = None
                self.last_commanded_gripper_pct = None
                return
            pose = self._read_pose_locked()
            squeezing = (
                self._last_sent_gripper_pct is not None
                and float(self._last_sent_gripper_pct) < float(pose["gripper"]) - 1.5
            )
            bus = getattr(getattr(self.arm, "_robot", None), "bus", None)
            if bus is not None:
                present = bus.sync_read("Present_Position", normalize=False)
                if squeezing:
                    cur_goal = bus.sync_read("Goal_Position", normalize=False)
                    if "gripper" in cur_goal:
                        present["gripper"] = cur_goal["gripper"]
                bus.sync_write("Goal_Position", present, normalize=False)
            self._prev_cmd = dict(pose)
            if squeezing and self._last_sent_gripper_pct is not None:
                self._prev_cmd["gripper"] = float(self._last_sent_gripper_pct)
            else:
                self._last_sent_gripper_pct = float(pose["gripper"])
            self.last_commanded_gripper_pct = None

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
        # Flush any buffered black-box telemetry; context managers on `SO101Arm` / `DualCameraRig` own hardware disconnect.
        try:
            self.flush_telemetry()
        except Exception:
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


def _check_calibration_orientation(front: np.ndarray, table: dict[str, Any] | None) -> None:
    # Only use the saved raw frame if its markers match this calibration.
    points = (table or {}).get("aruco_px", {})
    path = ROOT / "frames" / "calib_front_raw.jpg"
    if len(points) != 4 or not path.is_file():
        return
    reference = cv2.imread(str(path))
    if reference is None:
        return
    corners = SO101Arm.detect_aruco_corners(reference)
    if all(int(k) in corners and math.dist(corners[int(k)], xy) < 2.0 for k, xy in points.items()):
        _check_front_orientation(front, reference)


def _cmd_capture_empty(args: argparse.Namespace) -> dict[str, Any]:
    diag = read_only_diagnose(port=args.port, robot_id=args.id)
    pose = diag.get("pose_deg")
    if pose is None or max(abs(float(pose[j]) - DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS) > 10.0:
        raise SystemExit("Cannot verify Home pose. Existing empty-table reference was left untouched.")
    with DualCameraRig(bridge_url=args.bridge) as rig:
        front_640 = rig.read("front", max_age_s=1.0).image
    _check_calibration_orientation(front_640, load_table_calibration())
    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    out_path = Path(args.empty_table)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw640_path = out_path.with_name(out_path.stem + "_640.png")
    if not cv2.imwrite(str(raw640_path), front_640) or not cv2.imwrite(str(out_path), front_320):
        raise OSError("Failed to save empty-table reference images")
    return {
        "captured_empty_table": str(out_path),
        "captured_640": str(raw640_path),
        "pose_deg": pose,
        "warning": None,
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
    _check_calibration_orientation(front_640, table)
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
    """Read-only prediction. Never write servo registers or assume torque is off."""
    import base64

    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Run `python calibrate.py --table` first.")
    empty_320 = _load_empty_table_image(Path(args.empty_table))
    calib_320 = _scale_table_calib(table, BRIDGE_IMG_W, BRIDGE_IMG_H)
    H_320 = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
    pinhole_320 = RealRobotBackend._build_pinhole_320(calib_320)

    diag = read_only_diagnose(port=args.port, robot_id=args.id)
    pose = diag.get("pose_deg")
    if pose is None:
        raise SystemExit("Dry-run needs a calibrated encoder pose. Cannot substitute Home.")
    motors = diag["motors"]
    torques = {j: motors[j].get("Torque_Enable") for j in ALL_JOINTS}
    grip = motors["gripper"]
    lo, hi = grip.get("Min_Position_Limit"), grip.get("Max_Position_Limit")
    if not isinstance(lo, int) or not isinstance(hi, int) or not 0 <= lo < hi <= 4095:
        raise SystemExit("Cannot read calibrated gripper limits for dry-run.")
    span = (hi - lo) * 360.0 / 4095.0
    empty_pct = float(load_config().get("gripper_empty_pct", 1.09))
    policy_pose = dict(pose, gripper=RealRobotBackend._policy_opening(pose["gripper"], empty_pct, span))
    with DualCameraRig(bridge_url=args.bridge) as rig:
        front_640 = rig.read("front", max_age_s=1.0).image
        wrist_640 = rig.read("wrist", max_age_s=1.0).image
    _check_calibration_orientation(front_640, table)
    front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
    wrist_shift = (float(args.wrist_shift[0]), float(args.wrist_shift[1]))
    wrist_fov_zoom = float(getattr(args, "wrist_fov_zoom", DEFAULT_REAL_WRIST_FOV_ZOOM))
    wrist_320 = crop_align_wrist_320(wrist_640, wrist_shift, fov_zoom=wrist_fov_zoom)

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

    choices = [f"pick {m.id}" for m in marks if m.kind == "object"] + ["stop"]
    all_labels = " ".join(f"{m.id}:{m.approx_color}" for m in marks) or "none"
    prompt = (
        f"Task: {args.task}\nState: grip=empty last=start\n"
        f"Marks: {all_labels}\nGoal: Pick the numbered object matching the task.\n"
        f"Choose one action: {', '.join(choices)}"
    )
    system_instruction = (
        "You control a tabletop robot arm via discrete actions. Numbers (1,2,...) mark objects; "
        "Z1/Z2/Z3 mark color zones. For pick tasks, pick the target object then finish once held. "
        "For sorting tasks, pick an unsorted object, place it in the zone matching held_color, "
        "and finish once no unsorted objects remain."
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
        "torque_enabled": (True if 1 in torques.values() else False if set(torques.values()) == {0} else None),
        "torque_by_joint": torques,
        "commands_sent": 0,
        "gripper_real_pct": pose["gripper"],
        "gripper_policy_pct": round(policy_pose["gripper"], 3),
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

    profile = ToolProfile(getattr(args, "tool_profile", ToolProfile.HYBRID_ACT_SKILL.value))
    result["tool_profile"] = profile.value
    if profile == ToolProfile.GEOMETRIC_ONLY:
        from kinematics import SO101Kinematics
        kin = SO101Kinematics()
        H_320_arr = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
        u_cal = (mark.x_norm / 1000.0) * BRIDGE_IMG_W
        v_cal = (mark.y_norm / 1000.0) * BRIDGE_IMG_H
        h_m = float(args.geom_obj_height_mm) / 1000.0
        if pinhole_320 is not None and h_m > 1e-4:
            u_cal, v_cal = pinhole_320.parallax_correct_pixel(u_cal, v_cal, height_m=h_m)
        vec = H_320_arr @ np.array([u_cal, v_cal, 1.0], dtype=np.float64)
        tx_m, ty_m = float(vec[0] / vec[2]), float(vec[1] / vec[2])
        abc = table.get("plane_abc")
        tz_m = float(abc[0] + abc[1] * tx_m + abc[2] * ty_m) if abc and len(abc) == 3 else float(table.get("table_z", 0.0))
        open_pct = float(np.clip(args.geom_open, 0.20, 0.95)) * 100.0
        mid_x = float(kin.jaw_kinematics(open_pct, span_deg=span)["mid_x_m"])
        jaw_off = (mid_x, 0.0, 0.0)
        q_seed = np.array([float(pose[j]) for j in ARM_JOINTS], dtype=float)
        lims = list(ARM_LIMITS)
        ik_summary: dict[str, Any] = {}
        for label, z_mm in (("hover", float(args.geom_hover_mm)), ("grasp", float(args.geom_grasp_mm))):
            wp = np.array([tx_m, ty_m, tz_m + z_mm / 1000.0], dtype=float)
            q_sol, pe, tilt = kin.ik(wp, q_seed, 0.0, lims, point_down=True, jaw_offset_m=jaw_off)
            q_seed = q_sol
            ik_summary[label] = {
                "target_xyz_mm": [round(float(v * 1000.0), 1) for v in wp],
                "pos_err_mm": round(float(pe * 1000.0), 2),
                "tilt_deg": round(float(tilt), 1),
                "reachable": bool(pe <= 0.006 and tilt <= 30.0),
            }
        out_img = Path(args.dryrun_image)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        panel = np.hstack([cv2.resize(front_320, (320, 240)), cv2.resize(wrist_320, (320, 240))])
        px_i, py_i = int(round(mark.x_norm / 1000.0 * 320)), int(round(mark.y_norm / 1000.0 * 240))
        cv2.drawMarker(panel, (px_i, py_i), (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
        bar = np.zeros((26, panel.shape[1], 3), dtype=np.uint8)
        banner = (
            f"PURE-RUA DRY-RUN [{selected}] xy=({tx_m*1000:.1f},{ty_m*1000:.1f})mm "
            f"h={args.geom_obj_height_mm:.0f}mm open={args.geom_open:.2f} | 0 EdgeSAM / 0 ACT"
        )
        cv2.putText(bar, banner, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 160), 1, cv2.LINE_AA)
        cv2.imwrite(str(out_img), np.vstack([bar, panel]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        result.update(
            {
                "edgesam_used": False,
                "act_used": False,
                "target_mark": mark.model_dump(mode="json"),
                "target_xy_mm": [round(tx_m * 1000.0, 2), round(ty_m * 1000.0, 2)],
                "table_z_mm": round(tz_m * 1000.0, 2),
                "jaw_mid_x_mm": round(mid_x * 1000.0, 2),
                "ik_check": ik_summary,
                "dryrun_image": str(out_img),
            }
        )
        return result

    import torch
    from eval_sim_policy import _compose_policy_cameras, _infer_img_size, _to_chw_float, load_policy
    from visual_prompt_bridge import CrossViewVisualPromptBridge, InitialPrompt, _mask_centroid

    seg_mode = str(getattr(args, "segmenter", "fast")).lower()
    if seg_mode == "edgesam":
        from visual_prompt_bridge import EdgeSAMSegmenter

        seg: Any = EdgeSAMSegmenter()
    else:
        seg = FastRealForegroundSegmenter(empty_table_bgr=empty_320)

    px = mark.x_norm / 1000.0 * BRIDGE_IMG_W
    py = mark.y_norm / 1000.0 * BRIDGE_IMG_H
    policy, preprocessor, postprocessor = load_policy(
        str(args.policy), device="cpu", replan_steps=int(args.replan_steps)
    )
    img_size = _infer_img_size(policy, fallback=224)
    bridge = CrossViewVisualPromptBridge(seg)
    box = None
    if all(abs(pose[j] - DEFAULT_HOME_DEG[j]) <= 10.0 for j in ARM_JOINTS):
        box = RealRobotBackend._prompt_box_from_marks(marks, front_320.shape[:2], px, py)
    bridge.reset_episode(front_320, InitialPrompt(point_xy=(px, py), box_xyxy=box), calib_320)
    mf, mw = bridge.update(front_320, wrist_320, pose, is_initial_step=True)
    RealRobotBackend._defer_home_recalibration(bridge)
    if bridge.geom is not None and bridge.p_world is not None:
        proj = bridge.geom.project_world_to_wrist_px(bridge.p_world, pose, wrist_320.shape[:2])
        center = _mask_centroid(mw > 127)
        result["wrist_projection_px_320"] = proj[:2] if proj else None
        result["wrist_mask_center_px_320"] = center
        if proj and center:
            result["projection_minus_mask_px_320"] = [round(a - b, 2) for a, b in zip(proj[:2], center)]
    c1, c2, c3 = _compose_policy_cameras(front_320, wrist_320, mf, mw, img_size)
    state_vec = np.array([float(policy_pose[j]) for j in ALL_JOINTS], dtype=np.float32)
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
            "segmenter": seg_mode,
            "edgesam_used": seg_mode == "edgesam",
            "wrist_fov_zoom": round(wrist_fov_zoom, 3),
            "target_mark": mark.model_dump(mode="json"),
            "prompt_box_xyxy_320": box,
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

    profile = ToolProfile(getattr(args, "tool_profile", ToolProfile.HYBRID_ACT_SKILL.value))
    print(
        f"[SAFETY] Starting LIVE Stage 4 RUA v2 pick | profile={profile.value} | task={args.task!r} | "
        f"speed_scale={args.speed_scale:.2f} ({POLICY_HZ * args.speed_scale:.1f} Hz) | "
        f"workspace X=13..34 cm, Y=-18..+18 cm | Press Ctrl+C or cut 12V power to stop.",
        flush=True,
    )

    seg_mode = str(getattr(args, "segmenter", "fast")).lower()
    seg_obj: Any = None
    if profile == ToolProfile.HYBRID_ACT_SKILL and seg_mode != "edgesam":
        seg_obj = FastRealForegroundSegmenter(empty_table_bgr=empty_320)
    skill_runner = (
        make_act_v3_skill_runner(
            policy_path=args.policy,
            replan_steps=int(args.replan_steps),
            home_deg=dict(DEFAULT_HOME_DEG),
            segmenter=seg_obj,
        )
        if profile == ToolProfile.HYBRID_ACT_SKILL
        else None
    )
    wrist_shift = (float(args.wrist_shift[0]), float(args.wrist_shift[1]))
    wrist_fov_zoom = float(getattr(args, "wrist_fov_zoom", DEFAULT_REAL_WRIST_FOV_ZOOM))
    runtime: RuaRuntime | None = None
    http_server: RuaHttpServer | None = None
    episode_res = None
    held_end = False
    interrupted = False

    with DualCameraRig(bridge_url=args.bridge) as rig, ExitStack() as stack:
        # Reject a flipped image before opening the bus, enabling torque or rehoming.
        preflight = rig.read("front", max_age_s=1.0).image
        _check_calibration_orientation(preflight, table)
        _check_front_orientation(preflight, empty_320)
        arm = stack.enter_context(SO101Arm(
            port=args.port,
            robot_id=args.id,
            disable_torque_on_disconnect=False,
            position_p_coefficient=int(args.arm_p),
        ))
        _configure_act_gripper(arm)
        if not args.no_home:
            _safe_move_to_home(arm)

        front_640 = rig.read("front", max_age_s=1.0).image
        shift_info = arm.refresh_camera_shift(front_640)
        print("Camera shift check:", shift_info, flush=True)
        table_live = dict(table)
        if arm._H_now is not None:
            table_live["H"] = arm._H_now

        telem_dir = Path(args.telemetry_dir)
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        telem_file = telem_dir / f"real_steps_{ts_str}.jsonl"
        backend = RealRobotBackend(
            arm,
            rig,
            table_calib=table_live,
            empty_table_bgr=empty_320,
            wrist_shift=wrist_shift,
            wrist_fov_zoom=wrist_fov_zoom,
            speed_scale=float(args.speed_scale),
            max_step_deg=float(args.max_step_deg),
            max_episode_steps=int(args.max_steps),
            save_som_preview=Path(args.som_preview),
            telemetry_path=telem_file,
            powered=True,
            geom_hover_mm=float(args.geom_hover_mm),
            geom_grasp_mm=float(args.geom_grasp_mm),
            geom_obj_height_mm=float(args.geom_obj_height_mm),
            geom_open=float(args.geom_open),
            geom_lift_mm=float(args.geom_lift_mm),
        )
        runtime = RuaRuntime(
            backend,
            tool_profile=profile,
            act_skill_runner=skill_runner,
        )
        runner = RuaAgentRunner(
            model_client=model_client,
            tool_profile=profile,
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
            saved_telem = backend.flush_telemetry()
            if saved_telem is not None:
                try:
                    latest_p = saved_telem.parent / "latest_steps.jsonl"
                    latest_p.write_bytes(saved_telem.read_bytes())
                except Exception:
                    pass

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
        "tool_profile": profile.value,
        "task": args.task,
        "backend": args.backend,
        "held_end": held_end,
        "auto_released": bool((not interrupted) and held_end and args.auto_release),
        "episode_steps_executed": backend.episode_steps_executed,
        "floor_clamps": backend.floor_clamps,
        "som_preview": str(args.som_preview),
        "geom_filmstrip": str(backend._geom_filmstrip_path) if backend._geom_filmstrip_path and backend._geom_filmstrip_path.is_file() else None,
        "telemetry_jsonl": str(backend.telemetry_path) if backend.telemetry_path and backend.telemetry_path.is_file() else None,
        "episode": episode_res.to_dict() if episode_res is not None else None,
    }


def _parse_sort_rules(rules_str: str) -> list[tuple[str, str]]:
    """Parse comma-separated sorting rules like `purple->wood,black->white`."""
    rules: list[tuple[str, str]] = []
    for raw in str(rules_str).split(","):
        item = raw.strip()
        if not item:
            continue
        if "->" not in item:
            raise ValueError(f"Invalid sort rule {item!r}; expected `<color>-><wood|white>`.")
        src, dst = [p.strip().lower() for p in item.split("->", 1)]
        if dst not in ("wood", "white"):
            raise ValueError(f"Unsupported destination zone {dst!r} in rule {item!r}; expected 'wood' or 'white'.")
        rules.append((src, dst))
    if not rules:
        raise ValueError("At least one sort rule is required.")
    return rules


def _place_ik_ok(
    kin: Any,
    table_z_fn: Callable[[float, float], float],
    xy_mm: tuple[float, float],
    *,
    z_hover_mm: float,
    z_place_mm: float,
    jaw_yaw_deg: float,
    span_deg: float,
    carry_open_pct: float = 22.0,
) -> tuple[bool, float]:
    """Verify hover + place + 52%-open release + vertical lift IK & floor clearance inside ARM_LIMITS."""
    q0 = np.array([float(DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS], dtype=float)
    x, y = float(xy_mm[0]) / 1000.0, float(xy_mm[1]) / 1000.0
    tz = float(table_z_fn(x, y))
    mid_x = float(kin.jaw_kinematics(carry_open_pct, span_deg=span_deg)["mid_x_m"])
    jaw_off = (mid_x, 0.0, 0.0)
    q_h, pe_h, tilt_h = kin.ik(
        [x, y, tz + z_hover_mm / 1000.0], q0, jaw_yaw_deg, ARM_LIMITS, point_down=True, iters=45, jaw_offset_m=jaw_off
    )
    if pe_h > 0.0055 or tilt_h > 25.0:
        return False, float(pe_h)
    q_p, pe_p, tilt_p = kin.ik(
        [x, y, tz + z_place_mm / 1000.0], q_h, jaw_yaw_deg, ARM_LIMITS, point_down=True, iters=45, jaw_offset_m=jaw_off
    )
    if pe_p > 0.0055 or tilt_p > 25.0:
        return False, float(pe_p)
    # Check moving-jaw arc clearance during 0% -> 52% opening at place height
    f = kin.frames(q_p)
    fixed_clr = float(f["gripper_frame_joint"][2, 3]) - tz - 0.002
    local_n = f["wrist_roll"][:3, :3].T @ np.array([0.0, 0.0, 1.0], dtype=float)
    arc_clr = fixed_clr + float(kin.jaw_arc_min(local_n, 0.0, 52.0, span_deg))
    if fixed_clr < 0.0 or arc_clr < 0.0:
        return False, 1.0
    # Verify post-release straight vertical lift (+60 mm) stays inside ARM_LIMITS
    tcp_p = kin.tcp(q_p)
    q_l, pe_l, tilt_l = kin.ik(
        tcp_p + np.array([0.0, 0.0, 0.060], dtype=float),
        q_p,
        jaw_yaw_deg,
        ARM_LIMITS,
        point_down=True,
        iters=45,
        jaw_offset_m=(0.0, 0.0, 0.0),
    )
    if pe_l > 0.0055 or tilt_l > 25.0:
        return False, float(pe_l)
    return True, float(max(pe_h, pe_p, pe_l))


def _find_open_wood_spot_mm(
    kin: Any,
    table_z_fn: Callable[[float, float], float],
    H_inv: np.ndarray,
    marks: Sequence[SceneMarkModel],
    paper_hull: np.ndarray | None,
    shape_hw: tuple[int, int],
    *,
    z_hover_mm: float = 80.0,
    z_place_mm: float = 22.0,
    jaw_yaw_deg: float = 0.0,
    span_deg: float = 128.97,
    min_obj_clearance_mm: float = 78.0,
) -> tuple[float, float] | None:
    """Find a reachable bare-wood placement spot clear of objects and the white paper zone."""
    h, w = shape_hw
    paper_dil = (
        cv2.dilate(paper_hull.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))) > 0
        if paper_hull is not None
        else None
    )
    obj_pts = [m.table_xy_mm for m in marks if m.kind == "object" and m.table_xy_mm is not None]
    cands: list[tuple[float, tuple[float, float]]] = []
    for x_mm in range(205, 276, 10):
        for y_mm in range(-130, 131, 10):
            r_mm = math.hypot(float(x_mm), float(y_mm))
            if r_mm > 280.0:
                continue
            if obj_pts:
                min_d = min(math.hypot(x_mm - ox, y_mm - oy) for ox, oy in obj_pts)
                if min_d < min_obj_clearance_mm:
                    continue
            else:
                min_d = 150.0
            if paper_dil is not None:
                uvw = H_inv @ np.array([x_mm / 1000.0, y_mm / 1000.0, 1.0], dtype=np.float64)
                if abs(uvw[2]) < 1e-9:
                    continue
                u, v = int(round(uvw[0] / uvw[2])), int(round(uvw[1] / uvw[2]))
                if not (4 <= u < w - 4 and 4 <= v < h - 4) or paper_dil[v, u]:
                    continue
            score = min(min_d, 140.0) - 0.18 * abs(r_mm - 245.0) - 0.05 * abs(y_mm)
            cands.append((score, (float(x_mm), float(y_mm))))
    cands.sort(key=lambda item: item[0], reverse=True)
    for _, pt in cands[:40]:
        ok, _ = _place_ik_ok(
            kin, table_z_fn, pt,
            z_hover_mm=z_hover_mm, z_place_mm=z_place_mm, jaw_yaw_deg=jaw_yaw_deg, span_deg=span_deg,
        )
        if ok:
            return pt
    return None


def _find_white_zone_spot_mm(
    kin: Any,
    table_z_fn: Callable[[float, float], float],
    H_px_to_m: np.ndarray,
    marks: Sequence[SceneMarkModel],
    paper_hull: np.ndarray | None,
    shape_hw: tuple[int, int],
    *,
    z_hover_mm: float = 80.0,
    z_place_mm: float = 16.0,
    jaw_yaw_deg: float = 0.0,
    span_deg: float = 128.97,
    ignore_colors: Sequence[str] = (),
    min_obj_clearance_mm: float = 65.0,
) -> tuple[tuple[float, float], float] | None:
    """Find a reachable safe interior spot on the white paper sheet (returns `(xy_mm, chosen_yaw)`)."""
    if paper_hull is None or not np.any(paper_hull):
        return None
    h, w = shape_hw
    k_in = max(7, int(round(w / 24.0)) | 1)
    inner = cv2.erode(paper_hull.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_in, k_in))) > 0
    if int(inner.sum()) < 20:
        inner = paper_hull.astype(bool)
    dist_map = cv2.distanceTransform(paper_hull.astype(np.uint8) * 255, cv2.DIST_L2, 5)
    ys, xs = np.nonzero(inner)
    stride = max(1, len(xs) // 160)
    ignored = {c.lower() for c in ignore_colors}
    obj_pts = [
        m.table_xy_mm
        for m in marks
        if m.kind == "object" and m.table_xy_mm is not None and m.approx_color.lower() not in ignored
    ]
    yaw_candidates = [float(jaw_yaw_deg)] if abs(float(jaw_yaw_deg)) < 1e-3 else [float(jaw_yaw_deg), 0.0]
    geom_cands: list[tuple[float, tuple[float, float]]] = []
    for u, v in zip(xs[::stride], ys[::stride]):
        vec = H_px_to_m @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-9:
            continue
        x_mm, y_mm = float(vec[0] / vec[2] * 1000.0), float(vec[1] / vec[2] * 1000.0)
        r_mm = math.hypot(x_mm, y_mm)
        if not (165.0 <= x_mm <= 290.0 and -160.0 <= y_mm <= 160.0 and r_mm <= 295.0):
            continue
        if obj_pts and min(math.hypot(x_mm - ox, y_mm - oy) for ox, oy in obj_pts) < min_obj_clearance_mm:
            continue
        d_in = float(dist_map[int(v), int(u)])
        score = d_in * 6.0 - 0.08 * abs(r_mm - 250.0)
        geom_cands.append((score, (round(x_mm, 1), round(y_mm, 1))))
    geom_cands.sort(key=lambda item: item[0], reverse=True)
    for try_yaw in yaw_candidates:
        for _, pt in geom_cands[:45]:
            ok, _ = _place_ik_ok(
                kin, table_z_fn, pt,
                z_hover_mm=z_hover_mm, z_place_mm=z_place_mm, jaw_yaw_deg=try_yaw, span_deg=span_deg,
                carry_open_pct=15.0,
            )
            if ok:
                return pt, try_yaw
    return None


def _cmd_sort_real(args: argparse.Namespace, *, dry_run: bool) -> dict[str, Any]:
    """Pure-RUA real-hardware two-zone sorting (zero EdgeSAM / zero ACT) via RuaRuntime."""
    from kinematics import SO101Kinematics

    rules = _parse_sort_rules(args.sort_rules)
    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table_calibration.local.json found. Run `python calibrate.py --table` first.")
    empty_320 = _load_empty_table_image(Path(args.empty_table))
    calib_320 = _scale_table_calib(table, BRIDGE_IMG_W, BRIDGE_IMG_H)
    H_320 = np.asarray(calib_320["H"], dtype=np.float64).reshape(3, 3)
    H_inv_320 = np.linalg.inv(H_320)
    pinhole_320 = RealRobotBackend._build_pinhole_320(calib_320)
    abc = table.get("plane_abc")

    def _tz(x_m: float, y_m: float) -> float:
        return float(abc[0] + abc[1] * x_m + abc[2] * y_m) if abc and len(abc) == 3 else float(table.get("table_z", 0.0))

    if dry_run:
        diag = read_only_diagnose(port=args.port, robot_id=args.id)
        motors = diag["motors"]
        grip = motors["gripper"]
        span = (grip["Max_Position_Limit"] - grip["Min_Position_Limit"]) * 360.0 / 4095.0
        with DualCameraRig(bridge_url=args.bridge) as rig:
            front_640 = rig.read("front", max_age_s=1.0).image
        _check_calibration_orientation(front_640, table)
        front_320 = cv2.resize(front_640, (BRIDGE_IMG_W, BRIDGE_IMG_H), interpolation=cv2.INTER_AREA)
        geom_out: dict[str, Any] = {}
        marks = detect_real_scene_marks(
            front_320, empty_320, H_320, pinhole_320, calib_size=(BRIDGE_IMG_W, BRIDGE_IMG_H), out_geom=geom_out
        )
        paper_hull = geom_out.get("_paper_hull_mask")
        kin = SO101Kinematics()

        # Preview plan for each rule in order (assuming earlier objects cleared from white paper)
        plan: list[dict[str, Any]] = []
        moved_colors: list[str] = []
        vis = render_som_overlay(front_320, marks, output_size=(640, 480))
        all_ok = True
        for src_color, dst_zone in rules:
            mark = next((m for m in marks if m.kind == "object" and m.approx_color.lower() == src_color), None)
            if mark is None:
                plan.append({"rule": f"{src_color}->{dst_zone}", "status": "object_not_found"})
                all_ok = False
                continue
            ginfo = geom_out.get(mark.id, {})
            aspect = float(ginfo.get("aspect", 1.0))
            width_mm = float(ginfo.get("width_mm", 99.0))
            minor = ginfo.get("minor_axis_xy")
            zh = float(args.geom_hover_mm)
            zg = float(args.geom_grasp_mm)
            obj_h = max(float(args.geom_obj_height_mm), 30.0) if src_color == "purple" else float(args.geom_obj_height_mm)
            g_open = float(args.geom_open)
            pick_yaw = 0.0
            if aspect >= 1.75 and width_mm <= 45.0 and src_color in ("black", "gray") and minor is not None:
                zg = 9.5
                obj_h = 10.0
                g_open = 0.38
                # Pick best roll in [-85, 85] aligning with minor axis
                u_c, v_c = mark.x_norm / 1000.0 * BRIDGE_IMG_W, mark.y_norm / 1000.0 * BRIDGE_IMG_H
                if pinhole_320 is not None:
                    u_c, v_c = pinhole_320.parallax_correct_pixel(u_c, v_c, height_m=obj_h / 1000.0)
                vp = H_320 @ np.array([u_c, v_c, 1.0])
                tx_m, ty_m = float(vp[0] / vp[2]), float(vp[1] / vp[2])
                mid_x = float(kin.jaw_kinematics(g_open * 100.0, span_deg=span)["mid_x_m"])
                q0 = np.array([float(DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS], dtype=float)
                best_s = -1.0
                for roll in range(-85, 86, 5):
                    qh, peh, th = kin.ik([tx_m, ty_m, _tz(tx_m, ty_m) + zh / 1000.0], q0, float(roll), ARM_LIMITS, point_down=True, jaw_offset_m=(mid_x, 0, 0))
                    qg, peg, tg = kin.ik([tx_m, ty_m, _tz(tx_m, ty_m) + zg / 1000.0], qh, float(roll), ARM_LIMITS, point_down=True, jaw_offset_m=(mid_x, 0, 0))
                    if peh <= 0.0055 and peg <= 0.0055 and th <= 25.0 and tg <= 25.0:
                        sc = abs(float(np.dot(kin.jaw_axis_xy(qg), np.asarray(minor)))) - 0.0005 * abs(roll)
                        if sc > best_s:
                            best_s, pick_yaw = sc, float(roll)
            u_c, v_c = mark.x_norm / 1000.0 * BRIDGE_IMG_W, mark.y_norm / 1000.0 * BRIDGE_IMG_H
            if pinhole_320 is not None and obj_h > 0.1:
                u_c, v_c = pinhole_320.parallax_correct_pixel(u_c, v_c, height_m=obj_h / 1000.0)
            vp = H_320 @ np.array([u_c, v_c, 1.0])
            pick_xy = (round(float(vp[0] / vp[2] * 1000.0), 1), round(float(vp[1] / vp[2] * 1000.0), 1))
            mid_x = float(kin.jaw_kinematics(g_open * 100.0, span_deg=span)["mid_x_m"])
            q0 = np.array([float(DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS], dtype=float)
            qh, peh, th = kin.ik([pick_xy[0] / 1000.0, pick_xy[1] / 1000.0, _tz(pick_xy[0] / 1000.0, pick_xy[1] / 1000.0) + zh / 1000.0], q0, pick_yaw, ARM_LIMITS, point_down=True, jaw_offset_m=(mid_x, 0, 0))
            qg, peg, tg = kin.ik([pick_xy[0] / 1000.0, pick_xy[1] / 1000.0, _tz(pick_xy[0] / 1000.0, pick_xy[1] / 1000.0) + zg / 1000.0], qh, pick_yaw, ARM_LIMITS, point_down=True, jaw_offset_m=(mid_x, 0, 0))
            pick_ok = bool(peh <= 0.006 and peg <= 0.006 and th <= 25.0 and tg <= 25.0)
            z_place = 15.0 if zg < 14.0 else 22.0
            if dst_zone == "wood":
                place_xy = _find_open_wood_spot_mm(
                    kin, _tz, H_inv_320, marks, paper_hull, (BRIDGE_IMG_H, BRIDGE_IMG_W),
                    z_hover_mm=zh, z_place_mm=z_place, jaw_yaw_deg=pick_yaw, span_deg=span,
                )
                place_yaw = pick_yaw
            else:
                res_w = _find_white_zone_spot_mm(
                    kin, _tz, H_320, marks, paper_hull, (BRIDGE_IMG_H, BRIDGE_IMG_W),
                    z_hover_mm=zh, z_place_mm=z_place, jaw_yaw_deg=pick_yaw, span_deg=span,
                    ignore_colors=moved_colors,
                )
                place_xy, place_yaw = res_w if res_w is not None else (None, pick_yaw)
            step_ok = bool(pick_ok and place_xy is not None)
            all_ok = all_ok and step_ok
            moved_colors.append(src_color)
            if place_xy is not None:
                uvw_p = H_inv_320 @ np.array([place_xy[0] / 1000.0, place_xy[1] / 1000.0, 1.0])
                p0 = (int(round(mark.x_norm * 0.64)), int(round(mark.y_norm * 0.48)))
                p1 = (int(round((uvw_p[0] / uvw_p[2]) * 2.0)), int(round((uvw_p[1] / uvw_p[2]) * 2.0)))
                cv2.arrowedLine(vis, p0, p1, (255, 170, 30), 3, tipLength=0.12)
                cv2.drawMarker(vis, p1, (255, 170, 30), cv2.MARKER_TILTED_CROSS, 18, 2)
                cv2.putText(vis, f"{src_color}->{dst_zone}", (max(4, p1[0] - 42), max(18, p1[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 3, cv2.LINE_AA)
                cv2.putText(vis, f"{src_color}->{dst_zone}", (max(4, p1[0] - 42), max(18, p1[1] - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 60), 1, cv2.LINE_AA)
            plan.append({
                "rule": f"{src_color}->{dst_zone}",
                "mark_id": mark.id,
                "on_white_zone": bool(ginfo.get("on_white_zone", False)),
                "size_mm": [ginfo.get("length_mm"), ginfo.get("width_mm")],
                "pick_xy_mm": list(pick_xy),
                "pick_yaw_deg": pick_yaw,
                "z_grasp_mm": zg,
                "open": g_open,
                "obj_height_mm": obj_h,
                "pick_ik_ok": pick_ok,
                "pick_err_mm": [round(peh * 1000.0, 2), round(peg * 1000.0, 2)],
                "place_xy_mm": list(place_xy) if place_xy is not None else None,
                "place_yaw_deg": place_yaw,
                "z_place_mm": z_place,
                "ready": step_ok,
            })

        out_img = Path(args.dryrun_image).with_name("real_rua_sort_dryrun.jpg")
        out_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_img), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {
            "dry_run": True,
            "sort_real": True,
            "tool_profile": ToolProfile.GEOMETRIC_ONLY.value,
            "edgesam_used": False,
            "act_used": False,
            "commands_sent": 0,
            "all_ready": all_ok,
            "marks": [{"id": m.id, "kind": m.kind, "color": m.approx_color, "table_xy_mm": m.table_xy_mm} for m in marks],
            "plan": plan,
            "sort_dryrun_image": str(out_img),
        }

    # --- LIVE Pure-RUA Two-Zone Sorting via RuaRuntime (+ optional RuaHttpServer/Client) ---
    print(
        f"[SAFETY] Starting LIVE Stage 4 Pure-RUA Two-Zone Sorting | rules={args.sort_rules!r} | "
        f"speed_scale={args.speed_scale:.2f} | workspace X=13..34 cm, Y=-18..+18 cm | Ctrl+C or cut 12V to stop.",
        flush=True,
    )
    wrist_shift = (float(args.wrist_shift[0]), float(args.wrist_shift[1]))
    wrist_fov_zoom = float(getattr(args, "wrist_fov_zoom", DEFAULT_REAL_WRIST_FOV_ZOOM))
    transfers: list[dict[str, Any]] = []
    interrupted = False
    http_server: RuaHttpServer | None = None
    runtime: RuaRuntime | None = None
    after_img_path = Path(args.som_preview).with_name("real_rua_sort_after.jpg")

    with DualCameraRig(bridge_url=args.bridge) as rig, ExitStack() as stack:
        preflight = rig.read("front", max_age_s=1.0).image
        _check_calibration_orientation(preflight, table)
        _check_front_orientation(preflight, empty_320)
        arm = stack.enter_context(SO101Arm(
            port=args.port,
            robot_id=args.id,
            disable_torque_on_disconnect=False,
            position_p_coefficient=int(args.arm_p),
        ))
        _configure_act_gripper(arm)
        if not args.no_home:
            _safe_move_to_home(arm)

        front_640 = rig.read("front", max_age_s=1.0).image
        shift_info = arm.refresh_camera_shift(front_640)
        print("Camera shift check:", shift_info, flush=True)
        table_live = dict(table)
        if arm._H_now is not None:
            table_live["H"] = arm._H_now

        telem_file = Path(args.telemetry_dir) / f"real_sort_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        backend = RealRobotBackend(
            arm,
            rig,
            table_calib=table_live,
            empty_table_bgr=empty_320,
            wrist_shift=wrist_shift,
            wrist_fov_zoom=wrist_fov_zoom,
            speed_scale=float(args.speed_scale),
            max_step_deg=float(args.max_step_deg),
            max_episode_steps=max(int(args.max_steps), 700),
            save_som_preview=Path(args.som_preview),
            telemetry_path=telem_file,
            powered=True,
            geom_hover_mm=float(args.geom_hover_mm),
            geom_grasp_mm=float(args.geom_grasp_mm),
            geom_obj_height_mm=float(args.geom_obj_height_mm),
            geom_open=float(args.geom_open),
            geom_lift_mm=float(args.geom_lift_mm),
        )
        backend._keep_geom_strips = True
        backend._geom_strips.clear()
        runtime = RuaRuntime(backend, tool_profile=ToolProfile.GEOMETRIC_ONLY)

        def _run_checked_job(client_obj: Any, req: SubmitJobRequest) -> Any:
            rec, status = client_obj.submit_job(req)
            if status not in (200, 202) or rec.rejection_reason is not None:
                raise RuntimeError(f"Job rejected ({status}, {rec.rejection_reason}): {rec.error}")
            return client_obj.wait_job(rec.run_id, timeout_s=float(args.job_wait_timeout_s))

        try:
            if args.use_http:
                http_server = RuaHttpServer(runtime)
                http_server.start()
                client_obj: Any = RuaHttpClient(http_server.base_url)
            else:
                client_obj = runtime
            client_obj.control(ControlCommandRequest(command="enable"))

            H_live = backend._H_px_to_m
            H_inv_live = np.linalg.inv(H_live)
            span_live = backend.gripper_span_deg()
            sp = float(min(1.0, max(0.35, args.speed_scale)))

            for idx, (src_color, dst_zone) in enumerate(rules, 1):
                obs = client_obj.observe("current")
                marks = list(obs.scene_marks)
                paper_hull = backend._last_mark_geom.get("_paper_hull_mask")
                mark = next((m for m in marks if m.kind == "object" and m.approx_color.lower() == src_color), None)
                if mark is None:
                    transfers.append({"step": idx, "rule": f"{src_color}->{dst_zone}", "status": "object_not_found"})
                    break
                gcfg = backend.geometric_pick_defaults(mark)
                zh, zg, dz = gcfg["z_hover_mm"], gcfg["z_grasp_mm"], gcfg["dz_lift_mm"]
                obj_h, g_open, pick_yaw = gcfg["object_height_mm"], gcfg["gripper_opening"], gcfg["jaw_yaw_deg"]
                z_place = 15.0 if zg < 14.0 else 22.0

                if dst_zone == "wood":
                    place_xy = _find_open_wood_spot_mm(
                        backend.kin, backend.table_z, H_inv_live, marks, paper_hull, (BRIDGE_IMG_H, BRIDGE_IMG_W),
                        z_hover_mm=zh, z_place_mm=z_place, jaw_yaw_deg=pick_yaw, span_deg=span_live,
                    )
                    place_yaw = pick_yaw
                else:
                    res_w = _find_white_zone_spot_mm(
                        backend.kin, backend.table_z, H_live, marks, paper_hull, (BRIDGE_IMG_H, BRIDGE_IMG_W),
                        z_hover_mm=zh, z_place_mm=z_place, jaw_yaw_deg=pick_yaw, span_deg=span_live,
                    )
                    place_xy, place_yaw = res_w if res_w is not None else (None, pick_yaw)
                if place_xy is None:
                    transfers.append({"step": idx, "rule": f"{src_color}->{dst_zone}", "status": "no_place_spot"})
                    break

                # Pick largest straight-up lift delta reachable inside ARM_LIMITS from closed grasp pose
                px_u, px_v = mark.x_norm / 1000.0 * BRIDGE_IMG_W, mark.y_norm / 1000.0 * BRIDGE_IMG_H
                if backend._pinhole is not None and obj_h > 0.1:
                    px_u, px_v = backend._pinhole.parallax_correct_pixel(px_u, px_v, height_m=obj_h / 1000.0)
                vp_g = H_live @ np.array([px_u, px_v, 1.0])
                gx_m, gy_m = float(vp_g[0] / vp_g[2]), float(vp_g[1] / vp_g[2])
                mid_x_g = float(backend.kin.jaw_kinematics(g_open * 100.0, span_deg=span_live)["mid_x_m"])
                q_seed_g = np.array([float(DEFAULT_HOME_DEG[j]) for j in ARM_JOINTS], dtype=float)
                q_grasp, _, _ = backend.kin.ik(
                    [gx_m, gy_m, backend.table_z(gx_m, gy_m) + zg / 1000.0],
                    q_seed_g, pick_yaw, ARM_LIMITS, point_down=True, jaw_offset_m=(mid_x_g, 0.0, 0.0),
                )
                tcp_g = backend.kin.tcp(q_grasp)
                eff_dz = dz
                for cand_dz in (float(dz), 58.0, 52.0, 46.0):
                    _, pe_l, t_l = backend.kin.ik(
                        tcp_g + np.array([0.0, 0.0, cand_dz / 1000.0], dtype=float),
                        q_grasp, pick_yaw, ARM_LIMITS, point_down=True, iters=50, jaw_offset_m=(0.0, 0.0, 0.0),
                    )
                    if pe_l <= 0.0055 and t_l <= 25.0:
                        eff_dz = cand_dz
                        break

                print(
                    f"[SORT {idx}/{len(rules)}] Pick {src_color} (mark {mark.id}, yaw={pick_yaw:+.0f}deg, "
                    f"zg={zg:.1f}mm, open={g_open:.2f}, lift={eff_dz:.0f}mm) -> Place on {dst_zone} at {place_xy} mm (yaw={place_yaw:+.0f}deg)",
                    flush=True,
                )
                pick_req = SubmitJobRequest(
                    request_id=f"sort-pick-{idx}-{obs.obs_seq}",
                    purpose=f"Pick {src_color} object for rule {src_color}->{dst_zone}",
                    expected_revision=obs.revision,
                    obs_seq=obs.obs_seq,
                    steps=[
                        MovePixelStep(y_norm=mark.y_norm, x_norm=mark.x_norm, object_height_mm=obj_h, z_above_table_mm=zh, jaw_yaw_deg=pick_yaw, gripper_opening=g_open, speed_scale=sp),
                        MovePixelStep(y_norm=mark.y_norm, x_norm=mark.x_norm, object_height_mm=obj_h, z_above_table_mm=zg, jaw_yaw_deg=pick_yaw, gripper_opening=g_open, speed_scale=sp),
                        GripperStep(gripper_opening=0.0, speed_scale=sp),
                        MoveRelativeStep(dz_mm=eff_dz, speed_scale=sp),
                    ],
                )
                pick_rec = _run_checked_job(client_obj, pick_req)

                pose_now = arm._read_pose()
                q_now = np.array([pose_now[j] for j in ARM_JOINTS], dtype=float)
                tcp_now = arm.kin.tcp(q_now)
                lift_cm = (float(tcp_now[2]) - arm.table_z(tcp_now[:2])) * 100.0
                g_info = arm.classify_grasp(pose_now["gripper"], arm._read_gripper_load(), goal_pct=0.0)
                held = bool(pick_rec.phase == JobRunPhase.COMPLETED and lift_cm >= 3.5 and g_info.get("held"))
                if not held:
                    print(f"[SORT {idx}/{len(rules)}] Pick MISS (lift={lift_cm:.1f}cm, g={g_info}); returning Home.", flush=True)
                    obs_miss = client_obj.observe("current")
                    _run_checked_job(client_obj, SubmitJobRequest(
                        request_id=f"sort-miss-home-{idx}-{obs_miss.obs_seq}",
                        purpose=f"Return Home after missed {src_color} pick",
                        expected_revision=obs_miss.revision,
                        steps=[RehomeStep(open_gripper=True, speed_scale=sp)],
                    ))
                    transfers.append({
                        "step": idx, "rule": f"{src_color}->{dst_zone}", "status": "pick_missed",
                        "grasp_info": g_info, "lift_cm": round(lift_cm, 2),
                    })
                    break

                py_p, px_p = backend.table_xy_m_to_pixel_norm(place_xy[0] / 1000.0, place_xy[1] / 1000.0, object_height_m=0.0)
                obs_carry = client_obj.observe("current")
                place_req = SubmitJobRequest(
                    request_id=f"sort-place-{idx}-{obs_carry.obs_seq}",
                    purpose=f"Place {src_color} object onto {dst_zone} zone",
                    expected_revision=obs_carry.revision,
                    obs_seq=obs_carry.obs_seq,
                    steps=[
                        MovePixelStep(y_norm=py_p, x_norm=px_p, object_height_mm=0.0, z_above_table_mm=zh, jaw_yaw_deg=place_yaw, gripper_opening=None, speed_scale=sp),
                        MovePixelStep(y_norm=py_p, x_norm=px_p, object_height_mm=0.0, z_above_table_mm=z_place, jaw_yaw_deg=place_yaw, gripper_opening=None, speed_scale=sp),
                        GripperStep(gripper_opening=0.52, speed_scale=min(0.5, sp)),
                        MoveRelativeStep(dz_mm=60.0, speed_scale=sp),
                        RehomeStep(open_gripper=True, speed_scale=sp),
                    ],
                )
                place_rec = _run_checked_job(client_obj, place_req)
                ok_place = place_rec.phase == JobRunPhase.COMPLETED
                transfers.append({
                    "step": idx,
                    "rule": f"{src_color}->{dst_zone}",
                    "status": "completed" if ok_place else f"place_{place_rec.phase.value}",
                    "pick_mark_id": mark.id,
                    "pick_yaw_deg": pick_yaw,
                    "grasp_info": g_info,
                    "lift_cm": round(lift_cm, 2),
                    "place_xy_mm": list(place_xy),
                    "place_yaw_deg": place_yaw,
                })
                if not ok_place:
                    break

            # Final verification snapshot at Home
            obs_final = client_obj.observe("current")
            final_marks = [
                {
                    "id": m.id,
                    "kind": m.kind,
                    "color": m.approx_color,
                    "table_xy_mm": m.table_xy_mm,
                    "on_white_zone": bool(backend._last_mark_geom.get(m.id, {}).get("on_white_zone", False)),
                }
                for m in obs_final.scene_marks
            ]
            _, raw_after = runtime.get_last_raw_front_bgr()
            if raw_after is not None:
                after_vis = render_som_overlay(raw_after, obs_final.scene_marks, output_size=(640, 480))
                after_img_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(after_img_path), after_vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        except KeyboardInterrupt:
            interrupted = True
            final_marks = []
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
            saved_telem = backend.flush_telemetry()
            if saved_telem is not None:
                try:
                    (saved_telem.parent / "latest_steps.jsonl").write_bytes(saved_telem.read_bytes())
                except Exception:
                    pass

    return {
        "dry_run": False,
        "sort_real": True,
        "interrupted": interrupted,
        "tool_profile": ToolProfile.GEOMETRIC_ONLY.value,
        "edgesam_used": False,
        "act_used": False,
        "rules": args.sort_rules,
        "transfers": transfers,
        "all_completed": bool(len(transfers) == len(rules) and all(t["status"] == "completed" for t in transfers)),
        "final_marks": final_marks,
        "episode_steps_executed": backend.episode_steps_executed,
        "floor_clamps": backend.floor_clamps,
        "geom_filmstrip": str(backend._geom_filmstrip_path) if backend._geom_filmstrip_path and backend._geom_filmstrip_path.is_file() else None,
        "after_image": str(after_img_path) if after_img_path.is_file() else None,
        "telemetry_jsonl": str(backend.telemetry_path) if backend.telemetry_path and backend.telemetry_path.is_file() else None,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = load_config()
    default_shift = cfg.get("wrist_align_shift_320", [0.0, 0.0])
    parser = argparse.ArgumentParser(description="Stage 4 Real SO-ARM101 RUA v2 Single-Object Pick Runner")

    # Bring-up / safe inspection commands
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--home", action="store_true", help="Move arm smoothly to ACT Home pose and exit")
    mode.add_argument("--release", action="store_true", help="Gently set down held object, open jaws, return Home")
    mode.add_argument("--capture-empty", action="store_true", help="Read-only capture of empty-table reference at Home")
    mode.add_argument("--preview-som", action="store_true", help="Read-only Set-of-Mark object detection preview")
    mode.add_argument("--dry-run", action="store_true", help="Read-only check (cameras + SoM + VLM + EdgeSAM + ACT 1-step)")

    # Task & VLM backend
    parser.add_argument("--task", type=str, default="Pick up the object.", help="Natural-language pick instruction")
    parser.add_argument("--backend", choices=["openai", "offline"], default="openai", help="VLM backend (Colab OpenAI tunnel or offline fixed mark)")
    parser.add_argument("--pick-mark", type=str, default="1", help="Mark ID to pick when --backend offline")
    parser.add_argument("--openai-base-url", type=str, default=None, help="Colab vLLM tunnel base URL (or env RUA_VLM_URL)")
    parser.add_argument("--openai-api-key", type=str, default=None, help="Colab tunnel Bearer token (or env RUA_VLM_TOKEN)")
    parser.add_argument("--model", type=str, default=None, help=f"Served VLM model ID (default: {DEFAULT_OPENAI_MODEL})")
    parser.add_argument("--openai-timeout-s", type=float, default=120.0)

    # Hardware & ACT parameters
    parser.add_argument(
        "--tool-profile",
        choices=(ToolProfile.GEOMETRIC_ONLY.value, ToolProfile.HYBRID_ACT_SKILL.value),
        default=ToolProfile.HYBRID_ACT_SKILL.value,
        help="Execution profile: pure-RUA geometric_only (0 EdgeSAM / 0 ACT) or hybrid_act_skill",
    )
    parser.add_argument("--geom-hover-mm", type=float, default=80.0, help="Pure-RUA hover clearance above table (mm)")
    parser.add_argument("--geom-grasp-mm", type=float, default=20.0, help="Pure-RUA grasp TCP clearance above table (mm)")
    parser.add_argument("--geom-obj-height-mm", type=float, default=28.0, help="Pure-RUA front-cam parallax height (mm)")
    parser.add_argument("--geom-open", type=float, default=0.45, help="Pure-RUA pre-grasp gripper opening [0.2..0.95]")
    parser.add_argument("--geom-lift-mm", type=float, default=65.0, help="Pure-RUA vertical lift delta (mm)")
    parser.add_argument("--sort-real", action="store_true", help="Run Pure-RUA two-zone sorting (supports --dry-run)")
    parser.add_argument("--sort-rules", type=str, default="purple->wood,black->white", help="Comma-separated `<color>-><wood|white>` rules")
    parser.add_argument("--policy", type=Path, default=resolve_default_policy_dir())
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
    parser.add_argument("--telemetry-dir", type=Path, default=DEFAULT_TELEMETRY_DIR)
    parser.add_argument(
        "--wrist-shift",
        nargs=2,
        type=float,
        metavar=("DX", "DY"),
        default=[float(default_shift[0]), float(default_shift[1])],
        help="Optical alignment shift (dx, dy) on 320x240 wrist image",
    )
    parser.add_argument(
        "--wrist-fov-zoom",
        type=float,
        default=DEFAULT_REAL_WRIST_FOV_ZOOM,
        help="Lossless center crop zoom matching real 85-deg wrist cam to MuJoCo 61-deg ACT FOV (default: 1.56)",
    )
    parser.add_argument(
        "--segmenter",
        choices=("fast", "edgesam"),
        default="fast",
        help="Visual-prompt segmenter for ACT mode: fast ~6 ms zero-EdgeSAM CIELAB (default) or edgesam ONNX",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if getattr(args, "task", None) is not None:
        args.task = str(args.task).strip()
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
    elif args.sort_real:
        out = _cmd_sort_real(args, dry_run=bool(args.dry_run))
    elif args.dry_run:
        out = _cmd_dry_run(args)
    else:
        out = _cmd_live_pick(args)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
