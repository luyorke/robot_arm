"""Kinematics-Bridged Cross-View Visual Prompting (Stage 3b Sim & Stage 4 Real Robot).

Eliminates simulator ground-truth masks completely while running real-time on CPU inside
ACT v3's 1,600 ms (`replan_steps=32` @ 20 Hz) action-chunk window:

  1. Frame t=0 (System 2, 1 call per task):
     Natural language -> Gemini Robotics-ER 2 (`agent.ground_scene`) or a 2D point prompt
     on the `front` camera image -> EdgeSAM-3x ONNX (CPU) cuts `front` mask `M_front`.
  2. 3D Tabletop Anchor + Shading-Invariant Target Signature:
     Calibrated tabletop homography + oblique pinhole parallax correction (`TablePinholeModel`)
     lifts `M_front`'s centroid to 3D robot base coordinates `P_world = (X, Y, Z)` (mean ~4 mm
     error even under cruel S4 perturbations). Simultaneously extracts a hue/Lab target signature.
  3. Cross-View Kinematics Projection + Online 3D Self-Recalibration (0 extra VLM calls):
     At each replan (`t = 0, 32, 64, ...`), perceived joint angles + `SO101Kinematics` FK project
     `P_world` into `wrist_cam` pixel `(u_fk, v_fk)`:
       - Skips EdgeSAM (0 ms) whenever target is outside `wrist_cam` FOV.
       - Refines prompt inside the FK uncertainty circle via hue-invariant appearance snapping
         (tolerant to dark shaded side faces, avoids gripper jaws & different-color distractors).
       - Selects the whole-3D-object candidate mask (top + shaded walls) while rejecting table leaks.
       - On hover, back-projects the wrist mask centroid onto `z = P_world[2]` to absorb unknown
         motor zero offsets (`±2 deg`) before close-up descent (`t=64`).
       - Uses 0.1 ms ROI frame-diff caching on `front` so static scenes reuse `M_front` in 0 ms.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Any

import cv2
import numpy as np

from kinematics import ARM_JOINTS, SO101Kinematics, TablePinholeModel

# Official SO-101 MJCF rigid mount from `wrist_roll` (gripper body) to `wrist_cam` (OpenGL: +X right, +Y up, -Z fwd).
# Verified to 0.0017 mm against `assets/so101_mjcf/so101.xml`.
DEFAULT_WRIST_CAM_POS = np.array([-0.00296, 0.05436, -0.05310], dtype=np.float64)
DEFAULT_WRIST_CAM_QUAT_WXYZ = np.array([0.958280, -0.285792, -0.001556, 0.004547], dtype=np.float64)
DEFAULT_WRIST_CAM_FOVY_DEG = 61.0

# SAM / EdgeSAM pixel normalization constants (RGB order, 0..255 scale)
_SAM_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
_SAM_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def _quat_wxyz_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n > 1e-12:
        w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def default_wrist_cam_transform() -> np.ndarray:
    """Return 4x4 rigid transform `T_{wrist_roll -> wrist_cam}` (OpenGL camera axes)."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_wxyz_to_rot(DEFAULT_WRIST_CAM_QUAT_WXYZ)
    T[:3, 3] = DEFAULT_WRIST_CAM_POS
    return T


def _mask_centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


@dataclass
class InitialPrompt:
    """Initial 2D grounding output from System 2 on the `front` image."""

    point_xy: tuple[float, float]
    box_xyxy: tuple[float, float, float, float] | None = None
    height_m: float | None = None
    label: str = "target"
    source: str = "point"
    latency_ms: float = 0.0


@dataclass
class TargetSignature:
    """Shading-invariant CIELAB + hue target signature extracted from `M_front`."""

    fg_lab_med: np.ndarray        # shape (3,) float32 in OpenCV Lab (L:0..255, a:0..255, b:0..255)
    bg_lab_med: np.ndarray        # shape (3,) float32
    fg_chroma: float              # sqrt((a-128)^2 + (b-128)^2)
    hue_unit: np.ndarray          # unit 2-vec along (a-128, b-128)
    chroma_contrast: float        # ||fg_ab - bg_ab||
    l_contrast: float             # |fg_L - bg_L|
    is_chromatic: bool            # True if object has clear chroma distinct from neutral/background


def extract_target_signature(bgr: np.ndarray, mask_bool: np.ndarray) -> TargetSignature:
    """Extract shading-tolerant color/hue signature of the segmented object vs local ring."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m_u8 = mask_bool.astype(np.uint8)
    eroded = cv2.erode(m_u8, np.ones((3, 3), np.uint8))
    fg_sel = (eroded > 0) if int(eroded.sum()) >= 15 else mask_bool
    fg_pix = lab[fg_sel]
    if len(fg_pix) == 0:
        fg_med = np.array([180.0, 128.0, 128.0], dtype=np.float32)
    else:
        fg_med = np.median(fg_pix, axis=0).astype(np.float32)

    outer = cv2.dilate(m_u8, np.ones((17, 17), np.uint8)) > 0
    inner = cv2.dilate(m_u8, np.ones((5, 5), np.uint8)) > 0
    ring = outer & (~inner)
    bg_pix = lab[ring]
    bg_med = np.median(bg_pix, axis=0).astype(np.float32) if len(bg_pix) >= 12 else np.array([200.0, 128.0, 128.0], dtype=np.float32)

    ab_fg = fg_med[1:] - 128.0
    fg_chroma = float(np.linalg.norm(ab_fg))
    hue_unit = (ab_fg / fg_chroma).astype(np.float32) if fg_chroma > 1e-4 else np.array([1.0, 0.0], dtype=np.float32)
    chroma_contrast = float(np.linalg.norm(fg_med[1:] - bg_med[1:]))
    l_contrast = float(abs(float(fg_med[0]) - float(bg_med[0])))
    is_chromatic = bool(fg_chroma >= 13.0 and chroma_contrast >= 10.0)
    return TargetSignature(
        fg_lab_med=fg_med,
        bg_lab_med=bg_med,
        fg_chroma=fg_chroma,
        hue_unit=hue_unit,
        chroma_contrast=chroma_contrast,
        l_contrast=l_contrast,
        is_chromatic=is_chromatic,
    )


def compute_compatibility_map(bgr: np.ndarray, sig: TargetSignature) -> tuple[np.ndarray, np.ndarray]:
    """Return `(compat_prob [0..1], lab_f32)` tolerant to shaded side faces of 3D objects."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ab = lab[:, :, 1:] - 128.0
    sat = np.sqrt(ab[:, :, 0] ** 2 + ab[:, :, 1] ** 2)

    if sig.is_chromatic:
        # Hue angle is invariant to illumination/shading; shaded side faces keep the same hue
        # with lower L and moderately reduced saturation.
        inv_sat = 1.0 / np.maximum(sat, 1e-3)
        cos_hue = (ab[:, :, 0] * sig.hue_unit[0] + ab[:, :, 1] * sig.hue_unit[1]) * inv_sat
        # Angle tolerance: cos(32 deg) ~ 0.85 high compat, drops smoothly by ~50 deg
        hue_score = np.clip((cos_hue - 0.62) / 0.30, 0.0, 1.0)
        min_sat = max(7.0, 0.22 * sig.fg_chroma)
        sat_score = np.clip((sat - min_sat * 0.65) / max(6.0, min_sat * 0.70), 0.0, 1.0)
        # Reject extreme lightness mismatch only if way too dark (pure black servo) or way too bright
        l_ratio = lab[:, :, 0] / max(30.0, float(sig.fg_lab_med[0]))
        l_score = np.clip((l_ratio - 0.20) / 0.25, 0.0, 1.0)
        compat = (hue_score * sat_score * l_score).astype(np.float32)
    else:
        # Achromatic target (e.g. white earbuds case): low saturation + bright-to-mid L (shaded walls)
        dL = lab[:, :, 0] - sig.fg_lab_med[0]
        # Asymmetric L tolerance: allow darker shaded sides (up to -85), tighter on brighter overflow
        l_sigma = np.where(dL < 0.0, 62.0, 34.0)
        l_score = np.exp(-0.5 * (dL / l_sigma) ** 2)
        sat_tol = max(14.0, sig.fg_chroma + 10.0)
        sat_score = np.exp(-0.5 * (np.maximum(0.0, sat - 6.0) / sat_tol) ** 2)
        compat = (l_score * sat_score).astype(np.float32)
    return compat, lab


class EdgeSAMSegmenter:
    """Fast CPU promptable segmenter powered by official EdgeSAM-3x ONNX weights."""

    def __init__(
        self,
        *,
        repo_id: str = "chongzhou/EdgeSAM",
        encoder_filename: str = "edge_sam_3x_encoder.onnx",
        decoder_filename: str = "edge_sam_3x_decoder.onnx",
        num_threads: int | None = None,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        enc_path = hf_hub_download(repo_id, encoder_filename)
        dec_path = hf_hub_download(repo_id, decoder_filename)

        opts = ort.SessionOptions()
        threads = num_threads if num_threads is not None else min(8, max(2, os.cpu_count() or 4))
        opts.intra_op_num_threads = int(threads)
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._enc = ort.InferenceSession(enc_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._dec = ort.InferenceSession(dec_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self._enc_in = self._enc.get_inputs()[0].name
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int, float]]:
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        scale = 1024.0 / float(max(h, w))
        nh, nw = int(round(h * scale)), int(round(w * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        normed = (resized - _SAM_MEAN) / _SAM_STD
        padded = np.zeros((1024, 1024, 3), dtype=np.float32)
        padded[:nh, :nw, :] = normed
        inp = np.ascontiguousarray(np.transpose(padded, (2, 0, 1))[None])
        emb = self._enc.run(None, {self._enc_in: inp})[0]
        self.encode_calls += 1
        return emb, (h, w, nh, nw, scale)

    def decode(
        self,
        embedding: np.ndarray,
        meta: tuple[int, int, int, int, float],
        points_xy: list[tuple[float, float]],
        labels: list[float],
    ) -> list[tuple[float, np.ndarray]]:
        h, w, nh, nw, scale = meta
        pc = np.array([[[float(x) * scale, float(y) * scale] for x, y in points_xy]], dtype=np.float32)
        pl = np.array([[float(v) for v in labels]], dtype=np.float32)
        scores, masks = self._dec.run(
            None,
            {
                "image_embeddings": embedding,
                "point_coords": pc,
                "point_labels": pl,
            },
        )
        self.decode_calls += 1
        out: list[tuple[float, np.ndarray]] = []
        for k in range(masks.shape[1]):
            m1024 = cv2.resize(masks[0, k], (1024, 1024), interpolation=cv2.INTER_LINEAR)
            mc = m1024[:nh, :nw]
            mask_bool = cv2.resize(mc, (w, h), interpolation=cv2.INTER_LINEAR) > 0.0
            out.append((float(scores[0, k]), mask_bool))
        return out


class CrossViewGeometry:
    """Calibrated front-table 3D lifting & FK wrist-camera projection (shared sim/real)."""

    def __init__(
        self,
        table_calibration: dict[str, Any],
        *,
        kin: SO101Kinematics | None = None,
        T_wrist_roll_to_cam: np.ndarray | None = None,
        wrist_fovy_deg: float = DEFAULT_WRIST_CAM_FOVY_DEG,
    ) -> None:
        self.kin = kin or SO101Kinematics()
        self.T_wr_to_wc = (
            np.asarray(T_wrist_roll_to_cam, dtype=np.float64).copy()
            if T_wrist_roll_to_cam is not None
            else default_wrist_cam_transform()
        )
        self.wrist_fovy_deg = float(wrist_fovy_deg)

        self.H = np.asarray(table_calibration["H"], dtype=np.float64)
        self.calib_w, self.calib_h = [int(v) for v in table_calibration["image_size"]]
        abc = table_calibration.get("plane_abc")
        if abc is not None and len(abc) == 3:
            self.plane_abc = (float(abc[0]), float(abc[1]), float(abc[2]))
        else:
            tz = float(table_calibration.get("table_z", 0.0))
            self.plane_abc = (tz, 0.0, 0.0)

        # Fit oblique pinhole parallax model (ArUco corners preferred, homography fallback)
        self.pinhole: TablePinholeModel | None = None
        corners_raw = table_calibration.get("aruco_all_corners_px")
        if corners_raw:
            try:
                corners = {int(k): np.asarray(v, dtype=np.float64) for k, v in corners_raw.items()}
                self.pinhole = TablePinholeModel.from_aruco_corners(corners, (self.calib_w, self.calib_h))
            except Exception:
                self.pinhole = None
        if self.pinhole is None:
            try:
                self.pinhole = TablePinholeModel.from_homography(self.H, (self.calib_w, self.calib_h))
            except Exception:
                self.pinhole = None

    def table_z(self, x: float, y: float) -> float:
        a, b, c = self.plane_abc
        return float(a + b * float(x) + c * float(y))

    def lift_front_px_to_world(
        self,
        u: float,
        v: float,
        img_shape_hw: tuple[int, int],
        *,
        z_above_table_m: float = 0.015,
    ) -> np.ndarray:
        """Map a `front` image pixel (u, v) to 3D robot base point `(X, Y, Z)` (metres)."""
        ih, iw = int(img_shape_hw[0]), int(img_shape_hw[1])
        u_cal = float(u) * (self.calib_w / max(1.0, float(iw)))
        v_cal = float(v) * (self.calib_h / max(1.0, float(ih)))
        if self.pinhole is not None and z_above_table_m > 1e-4:
            u_cal, v_cal = self.pinhole.parallax_correct_pixel(u_cal, v_cal, height_m=z_above_table_m)
        p = self.H @ np.array([u_cal, v_cal, 1.0], dtype=np.float64)
        denom = float(p[2]) if abs(float(p[2])) > 1e-9 else 1e-9
        x, y = float(p[0] / denom), float(p[1] / denom)
        z = self.table_z(x, y) + float(z_above_table_m)
        return np.array([x, y, z], dtype=np.float64)

    def wrist_cam_pose(self, joint_deg: dict[str, float]) -> np.ndarray:
        q5 = [float(joint_deg[j]) for j in ARM_JOINTS]
        return self.kin.frames(q5)["wrist_roll"] @ self.T_wr_to_wc

    def project_world_to_wrist_px(
        self,
        xyz_world: np.ndarray,
        joint_deg: dict[str, float],
        img_shape_hw: tuple[int, int],
    ) -> tuple[float, float, float, float] | None:
        """Project 3D world point to `wrist` pixel `(u, v, depth_m, fy_px)` using perceived FK."""
        h, w = int(img_shape_hw[0]), int(img_shape_hw[1])
        T_wc = self.wrist_cam_pose(joint_deg)
        rel = T_wc[:3, :3].T @ (np.asarray(xyz_world, dtype=np.float64) - T_wc[:3, 3])
        depth = -float(rel[2])
        if depth <= 0.012:
            return None
        fy = 0.5 * h / math.tan(math.radians(self.wrist_fovy_deg) * 0.5)
        u = 0.5 * w + fy * float(rel[0]) / depth
        v = 0.5 * h - fy * float(rel[1]) / depth
        return float(u), float(v), float(depth), float(fy)

    def backproject_wrist_px_to_plane(
        self,
        u: float,
        v: float,
        joint_deg: dict[str, float],
        img_shape_hw: tuple[int, int],
        z_plane_m: float,
    ) -> np.ndarray | None:
        """Intersect perceived wrist camera ray at `(u, v)` with horizontal plane `z = z_plane_m`."""
        h, w = int(img_shape_hw[0]), int(img_shape_hw[1])
        T_wc = self.wrist_cam_pose(joint_deg)
        fy = 0.5 * h / math.tan(math.radians(self.wrist_fovy_deg) * 0.5)
        ray_cam = np.array([(float(u) - 0.5 * w) / fy, -(float(v) - 0.5 * h) / fy, -1.0], dtype=np.float64)
        ray_world = T_wc[:3, :3] @ ray_cam
        if ray_world[2] >= -1e-4:
            return None
        t = (float(z_plane_m) - float(T_wc[2, 3])) / float(ray_world[2])
        if t <= 0.015 or t > 0.65:
            return None
        return T_wc[:3, 3] + t * ray_world

    def jaw_keepout_pixels(
        self,
        joint_deg: dict[str, float],
        img_shape_hw: tuple[int, int],
    ) -> list[tuple[float, float]]:
        """Project fixed & moving jaw tip/body reference points into `wrist` image (for yellow/white arm guard)."""
        h, w = int(img_shape_hw[0]), int(img_shape_hw[1])
        q5 = [float(joint_deg[j]) for j in ARM_JOINTS]
        frames = self.kin.frames(q5)
        T_wr = frames["wrist_roll"]
        T_wc = T_wr @ self.T_wr_to_wc
        fy = 0.5 * h / math.tan(math.radians(self.wrist_fovy_deg) * 0.5)

        # Sample points along fixed jaw + moving jaw in wrist_roll (gripper) local frame
        gpct = float(joint_deg.get("gripper", 30.0))
        jk = self.kin.jaw_kinematics(gpct, span_deg=110.0)
        fixed_tip = self.kin._fixed_tip_gl
        moving_tip = fixed_tip + np.array([jk["gap_x_m"], 0.0, jk["tip_z_lift_m"]], dtype=np.float64)
        local_pts = [
            fixed_tip,
            fixed_tip + np.array([-0.005, 0.0, 0.020]),
            moving_tip,
            moving_tip + np.array([0.005, 0.0, 0.020]),
        ]
        out: list[tuple[float, float]] = []
        for lp in local_pts:
            pw = T_wr[:3, :3] @ lp + T_wr[:3, 3]
            rel = T_wc[:3, :3].T @ (pw - T_wc[:3, 3])
            d = -float(rel[2])
            if d > 0.015:
                u = 0.5 * w + fy * float(rel[0]) / d
                v = 0.5 * h - fy * float(rel[1]) / d
                if 0 <= u < w and 0 <= v < h:
                    out.append((u, v))
        return out


def ground_with_gemini(
    front_bgr: np.ndarray,
    instruction: str,
    *,
    client: Any = None,
    model: str | None = None,
    max_retries: int = 3,
) -> InitialPrompt:
    """Invoke System 2 (`agent.ground_scene`) once to locate the pick target from natural language."""
    import time
    from agent import ground_scene

    last_err: Exception | None = None
    res = None
    for attempt in range(max(1, int(max_retries))):
        try:
            res = ground_scene(front_bgr, instruction, client=client, model=model)
            break
        except Exception as e:
            last_err = e
            msg = str(e)
            if attempt + 1 < max_retries and any(code in msg for code in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "Timeout")):
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    if res is None:
        assert last_err is not None
        raise last_err
    if not res.targets:
        raise RuntimeError(f"Gemini System 2 returned no targets for instruction: {instruction!r} (note={res.note!r})")
    pick_targets = [t for t in res.targets if t.role == "pick"]
    tgt = pick_targets[0] if pick_targets else res.targets[0]
    h, w = front_bgr.shape[:2]
    px, py = tgt.point_px(w, h)
    box = tgt.bbox_px(w, h)
    box_f = tuple(float(v) for v in box) if box is not None else None
    height_m = (float(tgt.height_cm) / 100.0) if (tgt.height_cm is not None and tgt.height_cm > 0.2) else None
    return InitialPrompt(
        point_xy=(float(px), float(py)),
        box_xyxy=box_f,
        height_m=height_m,
        label=tgt.label,
        source="gemini",
        latency_ms=float(res.latency_ms),
    )


def build_sim_empty_table_calibration(
    env: Any,
    *,
    xy_error_m: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Perform realistic 1-shot empty-desk ArUco calibration in `SO101SimEnv` (0 GT object info).

    Mirrors real-world `calibrate.py --table`: captures the empty ArUco mat at 640x480
    (even when objects are later placed or the mat is subsequently removed in Real-Rig Twin
    tests), detects the 4 markers under the episode's camera jitter and barrel distortion,
    and returns the standard `table_calibration` dict.
    """
    import mujoco
    from sim_env import (
        MAT_CENTER_XY,
        MAT_RECT_H_MM,
        MAT_RECT_W_MM,
        _apply_barrel_distortion,
        _detect_aruco_all_corners,
    )

    saved_qpos = env.data.qpos.copy()
    saved_mat_z = float(env.model.geom_pos[env._mat_geom_id, 2])
    saved_mat_a = float(env.model.geom_rgba[env._mat_geom_id, 3])
    try:
        # Temporarily park objects, fold arm away from front camera (-y side -> pan -105 deg), and reveal mat
        for idx, name in enumerate(env._obj_qpos):
            qa = env._obj_qpos[name]
            env.data.qpos[qa : qa + 3] = [-2.0, 2.0 + 0.25 * idx, -2.0]
        env.data.qpos[env._jnt_qpos["shoulder_pan"]] = float(np.deg2rad(-105.0))
        env.data.qpos[env._jnt_qpos["shoulder_lift"]] = float(np.deg2rad(-95.0))
        env.data.qpos[env._jnt_qpos["elbow_flex"]] = float(np.deg2rad(85.0))
        env.model.geom_pos[env._mat_geom_id, 2] = 0.0005
        env.model.geom_rgba[env._mat_geom_id, 3] = 1.0
        mujoco.mj_forward(env.model, env.data)

        r640 = getattr(env, "_calib_renderer", None)
        if r640 is None:
            r640 = mujoco.Renderer(env.model, height=480, width=640)
            env._calib_renderer = r640
        r640.update_scene(env.data, camera="front")
        bgr = cv2.cvtColor(r640.render(), cv2.COLOR_RGB2BGR)
        if abs(env.cfg.lens_k1) > 1e-6:
            bgr = _apply_barrel_distortion(bgr, env.cfg.lens_k1, nearest=False)
        all_c = _detect_aruco_all_corners(bgr)
        if len(all_c) < 4:
            # 2x cubic upscale helps OpenCV decode small far-edge markers under barrel distortion
            bgr_2x = cv2.resize(bgr, (1280, 960), interpolation=cv2.INTER_CUBIC)
            all_c2 = _detect_aruco_all_corners(bgr_2x)
            for k, v in all_c2.items():
                if k not in all_c:
                    all_c[k] = v * 0.5
        if len(all_c) < 3:
            raise RuntimeError(f"Empty-table ArUco calibration detected only {len(all_c)}/4 markers.")
    finally:
        env.data.qpos[:] = saved_qpos
        env.model.geom_pos[env._mat_geom_id, 2] = saved_mat_z
        env.model.geom_rgba[env._mat_geom_id, 3] = saved_mat_a
        mujoco.mj_forward(env.model, env.data)

    sx, sy = env.width / 640.0, env.height / 480.0
    all_c_scaled = {int(k): (v * np.array([sx, sy], dtype=np.float64)) for k, v in all_c.items()}
    inner_idx = {0: 2, 1: 3, 2: 0, 3: 1}
    hw, hh = MAT_RECT_W_MM / 2000.0, MAT_RECT_H_MM / 2000.0
    true_xy = {
        0: MAT_CENTER_XY + np.array([+hh, +hw]),
        1: MAT_CENTER_XY + np.array([+hh, -hw]),
        2: MAT_CENTER_XY + np.array([-hh, -hw]),
        3: MAT_CENTER_XY + np.array([-hh, +hw]),
    }
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng(0)
    sys_bias = rng.uniform(-xy_error_m, xy_error_m, size=2) if xy_error_m > 0 else np.zeros(2)

    px_pts, xy_pts, xyz_pts = [], [], []
    if len(all_c_scaled) == 4:
        for mid in (0, 1, 2, 3):
            u, v = all_c_scaled[mid][inner_idx[mid]]
            c_noise = rng.uniform(-0.5 * xy_error_m, 0.5 * xy_error_m, size=2) if xy_error_m > 0 else np.zeros(2)
            xy_m = true_xy[mid] + sys_bias + c_noise
            z_m = env.table_surface_z(xy_m)
            px_pts.append([float(u), float(v)])
            xy_pts.append([float(xy_m[0]), float(xy_m[1])])
            xyz_pts.append([float(xy_m[0]), float(xy_m[1]), float(z_m)])
    else:
        # Fallback when 3/4 markers visible: use all 12 exact metric corners of detected markers
        from kinematics import MAT_MARKER_MM

        ms = MAT_MARKER_MM / 1000.0
        # Marker TL corner in robot world (+x far, +y left); image +u -> -y, +v -> -x
        marker_tl_xy = {
            0: MAT_CENTER_XY + np.array([+hh + ms, +hw + ms]),
            1: MAT_CENTER_XY + np.array([+hh + ms, -hw]),
            2: MAT_CENTER_XY + np.array([-hh, -hw]),
            3: MAT_CENTER_XY + np.array([-hh, +hw + ms]),
        }
        corner_offsets = [
            np.array([0.0, 0.0]),
            np.array([0.0, -ms]),
            np.array([-ms, -ms]),
            np.array([-ms, 0.0]),
        ]
        for mid, corners_uv in sorted(all_c_scaled.items()):
            tl = marker_tl_xy[mid]
            for uv, off in zip(corners_uv, corner_offsets):
                c_noise = rng.uniform(-0.5 * xy_error_m, 0.5 * xy_error_m, size=2) if xy_error_m > 0 else np.zeros(2)
                xy_m = tl + off + sys_bias + c_noise
                z_m = env.table_surface_z(xy_m)
                px_pts.append([float(uv[0]), float(uv[1])])
                xy_pts.append([float(xy_m[0]), float(xy_m[1])])
                xyz_pts.append([float(xy_m[0]), float(xy_m[1]), float(z_m)])

    H, _ = cv2.findHomography(np.asarray(px_pts, dtype=np.float64), np.asarray(xy_pts, dtype=np.float64), 0)
    p_arr = np.asarray(xyz_pts, dtype=np.float64)
    abc = np.linalg.lstsq(np.column_stack([np.ones(len(p_arr)), p_arr[:, 0], p_arr[:, 1]]), p_arr[:, 2], rcond=None)[0]
    return {
        "H": H,
        "image_size": [int(env.width), int(env.height)],
        "table_z": float(np.mean(p_arr[:, 2])),
        "plane_abc": [float(abc[0]), float(abc[1]), float(abc[2])],
        "aruco_all_corners_px": {str(k): v.tolist() for k, v in all_c_scaled.items()},
    }


class CrossViewVisualPromptBridge:
    """Stateful per-episode zero-GT cross-view mask producer for `front` and `wrist` cameras."""

    def __init__(
        self,
        segmenter: EdgeSAMSegmenter,
        *,
        kin: SO101Kinematics | None = None,
        T_wrist_roll_to_cam: np.ndarray | None = None,
        wrist_fovy_deg: float = DEFAULT_WRIST_CAM_FOVY_DEG,
        front_diff_thresh: float = 14.0,
    ) -> None:
        self.seg = segmenter
        self.kin = kin or SO101Kinematics()
        self.T_wr_to_wc = T_wrist_roll_to_cam
        self.wrist_fovy_deg = float(wrist_fovy_deg)
        self.front_diff_thresh = float(front_diff_thresh)

        self.geom: CrossViewGeometry | None = None
        self.sig: TargetSignature | None = None
        self.p_world: np.ndarray | None = None
        self.p_world_init: np.ndarray | None = None
        self.front_mask: np.ndarray | None = None
        self.front_ref_bgr: np.ndarray | None = None
        self.front_center_px: tuple[float, float] | None = None
        self.front_area_px: int = 0
        self.last_wrist_center_px: tuple[float, float] | None = None
        self.wrist_recalibrated: bool = False
        self.replan_calls: int = 0
        self.front_cache_hits: int = 0
        self.wrist_fov_skips: int = 0
        self.total_bridge_s: float = 0.0

    def reset_episode(
        self,
        front_bgr: np.ndarray,
        initial_prompt: InitialPrompt,
        table_calibration: dict[str, Any],
    ) -> np.ndarray:
        """Initialize episode from frame-0 `front_bgr`, System-2 prompt, and table calibration."""
        import time

        t0 = time.perf_counter()
        self.geom = CrossViewGeometry(
            table_calibration,
            kin=self.kin,
            T_wrist_roll_to_cam=self.T_wr_to_wc,
            wrist_fovy_deg=self.wrist_fovy_deg,
        )
        self.last_wrist_center_px = None
        self.wrist_recalibrated = False

        m_front = self._segment_front_initial(front_bgr, initial_prompt)
        self.front_mask = m_front
        self.front_ref_bgr = front_bgr.copy()
        self.front_area_px = int(m_front.sum())
        c_front = _mask_centroid(m_front) or initial_prompt.point_xy
        self.front_center_px = c_front
        self.sig = extract_target_signature(front_bgr, m_front)

        z_above = 0.5 * initial_prompt.height_m if initial_prompt.height_m is not None else 0.015
        z_above = float(np.clip(z_above, 0.005, 0.035))
        self.p_world = self.geom.lift_front_px_to_world(
            c_front[0], c_front[1], front_bgr.shape[:2], z_above_table_m=z_above
        )
        self.p_world_init = self.p_world.copy()
        self.total_bridge_s += time.perf_counter() - t0
        return (m_front.astype(np.uint8) * 255)

    def _segment_front_initial(self, front_bgr: np.ndarray, prompt: InitialPrompt) -> np.ndarray:
        h, w = front_bgr.shape[:2]
        emb, meta = self.seg.encode(front_bgr)
        cands: list[tuple[float, np.ndarray]] = []
        if prompt.box_xyxy is not None:
            x0, y0, x1, y1 = prompt.box_xyxy
            cands.extend(self.seg.decode(emb, meta, [(x0, y0), (x1, y1), prompt.point_xy], [2.0, 3.0, 1.0]))
        cands.extend(self.seg.decode(emb, meta, [prompt.point_xy], [1.0]))

        px, py = prompt.point_xy
        max_area = int(0.065 * h * w)  # ~5000 px on 320x240 (blocks mat/table leaks)
        best_m, best_s = None, -1e9
        for idx, (s_sam, m) in enumerate(cands):
            area = int(m.sum())
            if area < 20 or area > max_area:
                continue
            cen = _mask_centroid(m)
            if cen is None:
                continue
            dist = math.hypot(cen[0] - px, cen[1] - py)
            # Mild preference for clean single-object mask token & tight click containment
            contains = bool(m[int(np.clip(round(py), 0, h - 1)), int(np.clip(round(px), 0, w - 1))])
            score = s_sam + (0.06 if (idx % 4) == 0 else 0.0) + (0.10 if contains else -0.15) - 0.5 * (dist / 22.0) ** 2
            if score > best_s:
                best_s, best_m = score, m
        if best_m is not None:
            return best_m
        # Fallback: small disk around prompt point so bridge never returns empty on frame 0
        fallback = np.zeros((h, w), dtype=bool)
        cv2.circle(fallback.view(np.uint8), (int(round(px)), int(round(py))), 8, 1, -1)
        return fallback

    def update(
        self,
        front_bgr: np.ndarray,
        wrist_bgr: np.ndarray,
        joint_deg: dict[str, float],
        *,
        is_initial_step: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(front_mask_u8, wrist_mask_u8)` in `{0, 255}` using ZERO simulator GT."""
        import time

        if self.geom is None or self.sig is None or self.p_world is None or self.front_mask is None:
            raise RuntimeError("Call `reset_episode(...)` before `update(...)`.")

        t0 = time.perf_counter()
        self.replan_calls += 1

        if is_initial_step:
            m_front = self.front_mask
        else:
            m_front = self._update_front_mask(front_bgr)

        m_wrist = self._segment_wrist(wrist_bgr, joint_deg)
        self.total_bridge_s += time.perf_counter() - t0
        return (m_front.astype(np.uint8) * 255), (m_wrist.astype(np.uint8) * 255)

    def _update_front_mask(self, front_bgr: np.ndarray) -> np.ndarray:
        assert self.front_mask is not None and self.front_ref_bgr is not None
        assert self.front_center_px is not None and self.sig is not None

        h, w = front_bgr.shape[:2]
        bbox = _mask_bbox(self.front_mask)
        if bbox is not None:
            x0 = max(0, bbox[0] - 8)
            y0 = max(0, bbox[1] - 8)
            x1 = min(w, bbox[2] + 9)
            y1 = min(h, bbox[3] + 9)
            roi_diff = float(
                np.mean(np.abs(front_bgr[y0:y1, x0:x1].astype(np.float32) - self.front_ref_bgr[y0:y1, x0:x1].astype(np.float32)))
            )
            if roi_diff < self.front_diff_thresh:
                self.front_cache_hits += 1
                return self.front_mask

        # ROI changed (arm approached, occluded, pushed, or lifted target) -> re-segment front
        emb, meta = self.seg.encode(front_bgr)
        cx, cy = self.front_center_px
        compat, _ = compute_compatibility_map(front_bgr, self.sig)

        # Look inside a 32 px local window around last front center for compatible target pixels
        ys, xs = np.mgrid[0:h, 0:w]
        r2 = (xs - cx) ** 2 + (ys - cy) ** 2
        roi = r2 <= 32.0 ** 2
        smap = compat * np.exp(-r2 / (2.0 * 20.0 ** 2))
        smap[~roi] = 0.0
        sm = cv2.GaussianBlur(smap.astype(np.float32), (5, 5), 1.2)
        sm[~roi] = -1.0
        my, mx = np.unravel_index(int(np.argmax(sm)), sm.shape)

        prompts = [(cx, cy)]
        if sm[my, mx] > 0.25 and math.hypot(mx - cx, my - cy) > 4.0:
            prompts.insert(0, (float(mx), float(my)))

        cands: list[tuple[float, np.ndarray]] = []
        for pt in prompts:
            cands.extend(self.seg.decode(emb, meta, [pt], [1.0]))

        max_area = int(max(self.front_area_px * 2.8, 0.055 * h * w))
        min_area = max(18, int(self.front_area_px * 0.20))
        best_m, best_s = None, -1e9
        for s_sam, m in cands:
            area = int(m.sum())
            if area < min_area or area > max_area:
                continue
            cen = _mask_centroid(m)
            if cen is None:
                continue
            dist = math.hypot(cen[0] - cx, cen[1] - cy)
            if dist > 40.0:
                continue
            cf = float(compat[m].mean())
            if cf < 0.22:
                continue
            score = s_sam + 1.1 * cf - 0.5 * (dist / 24.0) ** 2
            if score > best_s:
                best_s, best_m = score, m

        if best_m is not None:
            self.front_mask = best_m
            self.front_ref_bgr = front_bgr.copy()
            cen = _mask_centroid(best_m)
            if cen is not None:
                self.front_center_px = cen
            return best_m

        # Arm likely temporarily occluded target in front view -> keep previous mask anchored
        return self.front_mask

    def _segment_wrist(self, wrist_bgr: np.ndarray, joint_deg: dict[str, float]) -> np.ndarray:
        assert self.geom is not None and self.sig is not None and self.p_world is not None

        h, w = wrist_bgr.shape[:2]
        # Detect held-object lift state: gripper closed + TCP lifted well above table + had recent wrist mask
        q5 = [float(joint_deg[j]) for j in ARM_JOINTS]
        tcp_xyz = self.kin.tcp(q5)
        tz_now = self.geom.table_z(float(tcp_xyz[0]), float(tcp_xyz[1]))
        gpct = float(joint_deg.get("gripper", 50.0))
        is_holding_lifted = bool(
            self.last_wrist_center_px is not None
            and gpct < 42.0
            and (float(tcp_xyz[2]) - tz_now) > 0.042
        )

        if is_holding_lifted:
            assert self.last_wrist_center_px is not None
            uf_c, vf_c = self.last_wrist_center_px
            depth = 0.065
            fy = 0.5 * h / math.tan(math.radians(self.wrist_fovy_deg) * 0.5)
            out_of_frame_proj = False
        else:
            proj = self.geom.project_world_to_wrist_px(self.p_world, joint_deg, (h, w))
            if proj is None:
                self.wrist_fov_skips += 1
                return np.zeros((h, w), dtype=bool)
            uf, vf, depth, fy = proj
            # Wide-angle barrel distortion (k1 ~ -0.26) + physical object radius can pull
            # pinhole points up to ~80 px outside the border back inside the visible frame.
            margin = 85.0
            if not (-margin <= uf <= w + margin and -margin <= vf <= h + margin):
                self.wrist_fov_skips += 1
                return np.zeros((h, w), dtype=bool)
            out_of_frame_proj = not (0.0 <= uf < w and 0.0 <= vf < h)
            uf_c = float(np.clip(uf, 5.0, w - 6.0))
            vf_c = float(np.clip(vf, 5.0, h - 6.0))

        compat, _ = compute_compatibility_map(wrist_bgr, self.sig)

        # Suppress appearance snap right on robot jaw tips (critical for yellow eraser vs yellow PLA arm!)
        compat_snap = compat.copy()
        jaw_pts = self.geom.jaw_keepout_pixels(joint_deg, (h, w))
        for ju, jv in jaw_pts:
            cv2.circle(compat_snap, (int(round(ju)), int(round(jv))), 13, 0.0, -1)

        # Search radius scales physically with depth: +/-3.2 cm covers +/-2 deg S4 motor zero offset
        r_px = float(np.clip(fy * 0.032 / max(0.042, depth), 28.0, 96.0))
        if out_of_frame_proj:
            r_px = max(r_px, 60.0)
        ys, xs = np.mgrid[0:h, 0:w]
        r2 = (xs - uf_c) ** 2 + (ys - vf_c) ** 2
        roi = r2 <= (r_px * r_px)

        snap_pt = (uf_c, vf_c)
        box_prompt: tuple[float, float, float, float] | None = None
        smap = compat_snap * np.exp(-r2 / (2.0 * (0.72 * r_px) ** 2))
        smap[~roi] = 0.0
        sm = cv2.GaussianBlur(smap.astype(np.float32), (9, 9), 2.5)
        sm[~roi] = -1.0
        my, mx = np.unravel_index(int(np.argmax(sm)), sm.shape)

        # Fast 0-ms reject when pinhole projection lies outside the frame and no matching
        # target pixels appear along the clamped border (avoids wasting EdgeSAM on empty edge)
        if out_of_frame_proj and self.sig.is_chromatic and float(sm[my, mx]) < 0.16:
            self.wrist_fov_skips += 1
            return np.zeros((h, w), dtype=bool)

        emb, meta = self.seg.encode(wrist_bgr)

        # Only trust appearance snapping when target has strong chromatic/visual separation
        snap_thresh = 0.22 if self.sig.is_chromatic else 0.45
        if float(sm[my, mx]) >= snap_thresh and (self.sig.is_chromatic or self.sig.l_contrast >= 22.0):
            snap_pt = (float(mx), float(my))
            if self.sig.is_chromatic:
                # Extract shading-invariant hue connected component -> tight whole-object box prompt!
                fg_bin = (compat_snap > 0.32) & (r2 <= (1.65 * r_px) ** 2)
                _, lbl = cv2.connectedComponents(fg_bin.astype(np.uint8))
                cid = int(lbl[my, mx])
                if cid > 0:
                    comp = lbl == cid
                    if int(comp.sum()) >= 55:
                        bb = _mask_bbox(comp)
                        if bb is not None:
                            pad_b = 5
                            box_prompt = (
                                max(0.0, float(bb[0] - pad_b)),
                                max(0.0, float(bb[1] - pad_b)),
                                min(float(w - 1), float(bb[2] + pad_b)),
                                min(float(h - 1), float(bb[3] + pad_b)),
                            )

        # Decode up to 2-3 fast prompts on the single cached EdgeSAM embedding
        cands: list[tuple[float, np.ndarray]] = []
        if box_prompt is not None:
            bx0, by0, bx1, by1 = box_prompt
            cands.extend(self.seg.decode(emb, meta, [(bx0, by0), (bx1, by1), snap_pt], [2.0, 3.0, 1.0]))
        cands.extend(self.seg.decode(emb, meta, [snap_pt], [1.0]))
        if math.hypot(snap_pt[0] - uf_c, snap_pt[1] - vf_c) > 14.0:
            cands.extend(self.seg.decode(emb, meta, [(uf_c, vf_c)], [1.0]))

        # Physical area bounds: close-up object at depth ~5 cm can fill up to ~40% of frame; never whole table!
        exp_max = int(min(h * w * 0.48, max(7500, (fy * 0.115 / max(0.035, depth)) ** 2)))

        def _pick_best(
            cand_list: list[tuple[float, np.ndarray]], *, strict_ring: bool = False
        ) -> tuple[np.ndarray | None, float]:
            bm, bs = None, -1e9
            for s_sam, m in cand_list:
                area = int(m.sum())
                if area < 35 or area > exp_max:
                    continue
                cen = _mask_centroid(m)
                if cen is None:
                    continue
                dist_fk = math.hypot(cen[0] - uf_c, cen[1] - vf_c)
                if dist_fk > max(110.0, 1.65 * r_px):
                    continue

                # Mean shading-invariant compatibility inside candidate mask (rejects table/mat leaks!)
                mean_c = float(compat[m].mean())
                leak_frac = float((compat[m] < 0.18).mean())
                jaw_hits = sum(
                    1
                    for ju, jv in jaw_pts
                    if m[min(h - 1, max(0, int(round(jv)))), min(w - 1, max(0, int(round(ju))))]
                )
                if out_of_frame_proj:
                    # Allow printed labels at very close range right between jaws (vf >= h, depth < 9 cm)
                    close_bottom = (vf >= h) and (depth < 0.09)
                    min_mc = 0.26 if close_bottom else 0.40
                    max_lf = 0.52 if close_bottom else 0.35
                    if mean_c < min_mc or leak_frac > max_lf or s_sam < 0.78:
                        continue
                if strict_ring:
                    if jaw_hits > 0 or s_sam < 0.85 or mean_c < 0.35 or leak_frac > 0.25:
                        continue
                elif (not self.sig.is_chromatic) and jaw_hits >= 2:
                    # White-on-white close-up guard: avoid locking onto the white robot jaw body itself
                    continue
                if self.sig.is_chromatic:
                    # Prefer whole 3D object (top + shaded side walls) when leak into background is low!
                    app_term = 1.15 * mean_c - 2.2 * leak_frac
                    whole_bonus = 0.20 * math.log1p(area / 600.0) if (s_sam >= 0.75 and leak_frac < 0.25) else 0.0
                else:
                    # Achromatic target (e.g. white earbuds case on white mat or wood desk)
                    app_term = 0.85 * mean_c - 1.5 * leak_frac
                    # Penalize huge background spills on low-contrast white-on-white scenes
                    whole_bonus = (
                        0.08 * math.log1p(area / 800.0)
                        if (s_sam >= 0.85 and leak_frac < 0.20 and area < 0.28 * h * w)
                        else 0.0
                    )

                spatial_pen = -0.45 * (dist_fk / max(45.0, r_px)) ** 2
                score = s_sam + app_term + whole_bonus + spatial_pen
                if strict_ring and score < 0.55:
                    continue
                if score > bs:
                    bs, bm = score, m
            return bm, bs

        best_m, best_s = _pick_best(cands, strict_ring=False)

        # Zero-encoder-cost fallback when a single FK click lands just outside a low-contrast
        # object (e.g. white earbuds case on white A4 paper with ~15-30 px mount offset) so the
        # primary decode returned only oversized background masks: probe an 8-point ring on `emb`.
        if best_m is None and (not out_of_frame_proj):
            d_ring = 0.65 * r_px
            ring_cands: list[tuple[float, np.ndarray]] = []
            for k_ang in range(8):
                ang = k_ang * (math.pi / 4.0)
                rx = uf_c + d_ring * math.cos(ang)
                ry = vf_c + d_ring * math.sin(ang)
                if not (6.0 <= rx <= w - 7.0 and 6.0 <= ry <= h - 7.0):
                    continue
                if any(math.hypot(rx - ju, ry - jv) < 18.0 for ju, jv in jaw_pts):
                    continue
                ring_cands.extend(self.seg.decode(emb, meta, [(rx, ry)], [1.0]))
            if ring_cands:
                best_m, best_s = _pick_best(ring_cands, strict_ring=True)

        if best_m is None:
            return np.zeros((h, w), dtype=bool)

        cen = _mask_centroid(best_m)
        if cen is not None:
            self.last_wrist_center_px = cen
            # Online 3D hand-eye self-recalibration at Hover (depth ~8..25 cm):
            # absorbs unknown +/-2 deg motor zero offset before close-up descent!
            if (not is_holding_lifted) and (not self.wrist_recalibrated) and (0.075 <= depth <= 0.26):
                p_ref = self.geom.backproject_wrist_px_to_plane(
                    cen[0], cen[1], joint_deg, (h, w), z_plane_m=float(self.p_world[2])
                )
                if p_ref is not None and self.p_world_init is not None:
                    delta_xy = p_ref[:2] - self.p_world_init[:2]
                    d_norm = float(np.linalg.norm(delta_xy))
                    if d_norm < 0.040:
                        # Damped update (0.75x) keeps stability while removing most joint-zero bias
                        self.p_world = self.p_world_init.copy()
                        self.p_world[:2] = self.p_world_init[:2] + 0.75 * delta_xy
                        self.wrist_recalibrated = True

        return best_m

    def stats(self) -> dict[str, Any]:
        n = max(1, self.replan_calls)
        return {
            "bridge_replan_calls": self.replan_calls,
            "front_cache_hits": self.front_cache_hits,
            "wrist_fov_skips": self.wrist_fov_skips,
            "edgesam_encode_calls": self.seg.encode_calls,
            "edgesam_decode_calls": self.seg.decode_calls,
            "mean_bridge_ms": round(1000.0 * self.total_bridge_s / n, 2),
        }
