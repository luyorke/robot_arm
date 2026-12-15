"""SO-ARM101 forward and inverse kinematics from official URDF (numpy only).

Uses `assets/so101_new_calib.urdf` (TheRobotStudio SO-ARM100, Apache-2.0).
Joint angles are LeRobot degrees (`use_degrees=True`, zero at the middle of each
joint's calibrated range). Base frame: +x forward, +y left, +z up (metres).

CLI self-test:
    python kinematics.py --self-test
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CHAIN = ARM_JOINTS + ["gripper_frame_joint"]
DOWN = np.array([0.0, 0.0, -1.0], dtype=float)
DEFAULT_URDF = Path(__file__).resolve().parent / "assets" / "so101_new_calib.urdf"

# Exact physical geometry of printed A4 ArUco calibration mat (millimetres)
MAT_RECT_W_MM = 190.0
MAT_RECT_H_MM = 110.0
MAT_MARKER_MM = 38.0


def _rpy(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _axis_angle(axis: np.ndarray, theta_rad: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=float)
    return np.eye(3) + np.sin(theta_rad) * k + (1.0 - np.cos(theta_rad)) * (k @ k)


class SO101Kinematics:
    """Lightweight FK/IK solver for SO-ARM101 (5 arm axes, top-down grasp support)."""

    def __init__(self, urdf_path: str | Path = DEFAULT_URDF) -> None:
        urdf_path = Path(urdf_path)
        if not urdf_path.exists():
            raise FileNotFoundError(f"SO-101 URDF not found at {urdf_path}")
        root = ET.parse(urdf_path).getroot()
        self.joints: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
        for j in root.findall("joint"):  # direct children only (skips <ros2_control>)
            origin = j.find("origin")
            if origin is None:
                continue
            fixed = np.eye(4, dtype=float)
            fixed[:3, :3] = _rpy(*[float(v) for v in origin.get("rpy", "0 0 0").split()])
            fixed[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            axis_el = j.find("axis")
            axis = (
                np.array([float(v) for v in axis_el.get("xyz", "0 0 0").split()], dtype=float)
                if axis_el is not None
                else None
            )
            if axis is not None and np.linalg.norm(axis) == 0:
                axis = None
            self.joints[j.get("name", "")] = (fixed, axis)

        missing = [name for name in CHAIN if name not in self.joints]
        if missing:
            raise ValueError(f"URDF missing required joints: {missing}")

        # Precompute exact URDF rotary moving-jaw geometry in gripper_link frame
        # (fixed jaw tip = gripper_frame_joint, moving jaw pivots around `gripper` joint).
        self._fixed_tip_gl = self.joints["gripper_frame_joint"][0][:3, 3].copy()
        if "gripper" in self.joints and self.joints["gripper"][1] is not None:
            pivot, jaw_axis = self.joints["gripper"]
            assert jaw_axis is not None
            axis = pivot[:3, :3] @ (jaw_axis / np.linalg.norm(jaw_axis))
            tip_from_pivot = self._fixed_tip_gl - pivot[:3, 3]
            self._jaw_cos = tip_from_pivot - axis * np.dot(axis, tip_from_pivot)
            self._jaw_sin = np.cross(axis, self._jaw_cos)
        else:
            raise ValueError("URDF missing rotary gripper joint.")

    def jaw_angle(self, pct: float, span_deg: float) -> float:
        return float(np.clip(pct, 0.0, 100.0)) * span_deg / 100.0

    def jaw_arc_min(
        self, direction: np.ndarray, start_pct: float, end_pct: float, span_deg: float
    ) -> float:
        """Minimum projected moving-tip displacement from the fixed tip over an aperture interval."""
        lo, hi = sorted(math.radians(self.jaw_angle(p, span_deg)) for p in (start_pct, end_pct))
        cos_coeff = float(direction @ self._jaw_cos)
        sin_coeff = float(direction @ self._jaw_sin)
        minimum = (math.atan2(sin_coeff, cos_coeff) + math.pi) % math.tau
        if lo <= minimum <= hi:
            return -math.hypot(cos_coeff, sin_coeff) - cos_coeff
        return min(cos_coeff * (math.cos(a) - 1.0) + sin_coeff * math.sin(a) for a in (lo, hi))

    def jaw_kinematics(self, pct: float, span_deg: float = 115.0) -> dict[str, float]:
        """Nominal rotary jaw geometry in gripper_link, assuming tip contact at zero aperture.

        Returns dict with:
            - angle_deg: opening rotation angle from closed contact (deg)
            - gap_x_m: horizontal opening between fixed and moving jaw tips along +x_gl (m)
            - tip_z_lift_m: moving jaw tip height relative to fixed jaw tip (+z_gl = up, - = below fixed tip)
            - mid_x_m: horizontal midpoint shift (0.5 * gap_x_m) along +x_gl (m)
        """
        ang_deg = self.jaw_angle(pct, span_deg)
        angle = math.radians(ang_deg)
        tip_delta = self._jaw_cos * (math.cos(angle) - 1.0) + self._jaw_sin * math.sin(angle)
        gap_x_m = float(tip_delta[0])
        tip_z_lift_m = float(tip_delta[2])
        return {
            "angle_deg": ang_deg,
            "gap_x_m": gap_x_m,
            "tip_z_lift_m": tip_z_lift_m,
            "mid_x_m": 0.5 * gap_x_m,
        }

    def pre_grasp_open_pct(
        self,
        object_width_m: float | None = None,
        *,
        margin_m: float = 0.030,
        span_deg: float = 115.0,
    ) -> float:
        """Choose a pre-grasp gap with clearance while limiting moving-tip lift."""
        w = float(object_width_m) if (object_width_m is not None and object_width_m > 0.0) else 0.032
        want_gap_m = float(np.clip(w + margin_m, 0.048, 0.084))
        best_pct = 45.0
        best_err = 9.0
        max_pct = min(100.0, 72.0 * 100.0 / span_deg)
        for p in np.linspace(0.0, max_pct, 150):
            g = self.jaw_kinematics(float(p), span_deg=span_deg)["gap_x_m"]
            err = abs(g - want_gap_m)
            if err < best_err:
                best_err, best_pct = err, float(p)
        if self.jaw_kinematics(best_pct, span_deg=span_deg)["gap_x_m"] < w + 0.010:
            raise ValueError("Object leaves less than 10 mm total pre-grasp clearance. Select a narrower grasp axis.")
        return round(best_pct, 1)

    def min_arc_safe_grasp_z(
        self,
        pre_open_pct: float,
        *,
        span_deg: float = 115.0,
        table_clearance_m: float = 0.0025,
    ) -> float:
        """Minimum fixed-jaw height above table (m) so the rotary moving jaw never scrapes the table.

        Because SO-101's moving jaw pivots past vertical around ~20% opening, its tip dips ~5 mm
        below the fixed jaw tip mid-stroke. Keeping fixed_tip_z >= table_clearance_m - min_z_lift
        lets the moving jaw skim ~2.5 mm above the tabletop without snagging.
        """
        return table_clearance_m - self.jaw_arc_min(np.array([0.0, 0.0, 1.0]), 0.0, pre_open_pct, span_deg)

    def frames(self, q_deg: np.ndarray | list[float]) -> dict[str, np.ndarray]:
        """Compute 4x4 base-frame transforms after each joint in CHAIN."""
        out: dict[str, np.ndarray] = {}
        t = np.eye(4, dtype=float)
        idx = 0
        for name in CHAIN:
            fixed, axis = self.joints[name]
            t = t @ fixed
            if axis is not None:
                rot = np.eye(4, dtype=float)
                rot[:3, :3] = _axis_angle(axis, np.deg2rad(float(q_deg[idx])))
                t = t @ rot
                idx += 1
            out[name] = t
        return out

    def tcp(self, q_deg: np.ndarray | list[float]) -> np.ndarray:
        """Tool center point at closed jaw tips (`gripper_frame_joint`) in base frame (metres)."""
        return self.frames(q_deg)["gripper_frame_joint"][:3, 3].copy()

    def grasp_center(
        self,
        q_deg: np.ndarray | list[float],
        jaw_offset_m: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> np.ndarray:
        """Open-jaw capture center in base frame (metres).

        In SO-ARM101's URDF, `gripper_frame_joint` sits on the fixed jaw tip while the single
        `moving_jaw` swings along `+x` of `gripper_link` (`frames(q)["wrist_roll"]`). Passing
        `jaw_offset_m=(+dx, 0, 0)` places the open gap center (instead of the fixed jaw tip)
        on the target object for any shoulder_pan / wrist_roll orientation.
        """
        f = self.frames(q_deg)
        tcp = f["gripper_frame_joint"][:3, 3]
        off = np.asarray(jaw_offset_m, dtype=float)
        if float(np.dot(off, off)) == 0.0:
            return tcp.copy()
        return tcp + f["wrist_roll"][:3, :3] @ off

    def link_heights(self, q_deg: np.ndarray | list[float]) -> dict[str, float]:
        """Z heights (metres) of key links for multi-link tabletop collision checks."""
        f = self.frames(q_deg)
        return {
            "tcp": float(f["gripper_frame_joint"][2, 3]),
            "wrist_roll": float(f["wrist_roll"][2, 3]),
            "wrist_flex": float(f["wrist_flex"][2, 3]),
            "elbow_flex": float(f["elbow_flex"][2, 3]),
        }

    def approach_dir(self, q_deg: np.ndarray | list[float]) -> np.ndarray:
        """Unit vector pointing from wrist_roll axis toward gripper TCP."""
        f = self.frames(q_deg)
        v = f["gripper_frame_joint"][:3, 3] - f["wrist_roll"][:3, 3]
        return v / np.linalg.norm(v)

    def tilt_from_down_deg(self, q_deg: np.ndarray | list[float]) -> float:
        """Angle (degrees) between gripper approach axis and straight down [0, 0, -1]."""
        return float(np.degrees(np.arccos(np.clip(float(self.approach_dir(q_deg) @ DOWN), -1.0, 1.0))))

    def jaw_axis_xy(self, q_deg: np.ndarray | list[float]) -> np.ndarray:
        """Direction along which jaws close projected onto the table XY plane (unit 2-vector)."""
        x_axis = self.frames(q_deg)["wrist_roll"][:3, 0]
        v = x_axis[:2]
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else np.array([1.0, 0.0], dtype=float)

    def ik(
        self,
        target_xyz: np.ndarray | list[float],
        q_seed: np.ndarray | list[float],
        roll_deg: float,
        limits: list[tuple[float, float]],
        *,
        point_down: bool = True,
        iters: int = 200,
        warm_only: bool = False,
        jaw_offset_m: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    ) -> tuple[np.ndarray, float, float]:
        """Damped least-squares IK for [pan, lift, elbow, wrist_flex] with wrist_roll fixed.

        Returns: (q_5deg, pos_err_m, tilt_err_deg)
        """
        target = np.asarray(target_xyz, dtype=float)
        jaw_off = np.asarray(jaw_offset_m, dtype=float)
        lo4 = np.array([lim[0] for lim in limits[:4]], dtype=float)
        hi4 = np.array([lim[1] for lim in limits[:4]], dtype=float)

        seeds = [np.array(q_seed[:4], dtype=float)]
        if not warm_only:
            pan0 = -float(np.degrees(np.arctan2(target[1], target[0])))  # +pan turns toward -y
            for lift, elbow, flex in [
                (0.0, 0.0, 90.0),
                (20.0, -20.0, 80.0),
                (-20.0, 30.0, 70.0),
                (40.0, -50.0, 90.0),
                (10.0, 20.0, 60.0),
            ]:
                seeds.append(np.array([pan0, lift, elbow, flex], dtype=float))

        w_ori = 0.05 if point_down else 0.0
        best: tuple[np.ndarray, float, float, float] | None = None

        for seed in seeds:
            q = np.clip(seed, lo4, hi4)
            for _ in range(iters):
                r, jac = self._ik_linearization(np.append(q, roll_deg), target, w_ori, jaw_off)
                if float(np.linalg.norm(r)) < 2e-4:
                    break
                lam = 0.01
                step_rad = jac.T @ np.linalg.solve(jac @ jac.T + (lam**2) * np.eye(len(r)), -r)
                step_deg = np.clip(np.degrees(step_rad), -10.0, 10.0)
                q = np.clip(q + step_deg, lo4, hi4)

            full = np.append(q, roll_deg)
            pos_err = float(np.linalg.norm(self.grasp_center(full, jaw_off) - target))
            ang_err = self.tilt_from_down_deg(full) if point_down else 0.0
            score = pos_err + (0.002 * ang_err if point_down else 0.0)
            if best is None or score < best[3]:
                best = (full, pos_err, ang_err, score)
            if pos_err < 0.002 and ang_err < 3.0:
                break

        assert best is not None
        return best[0], best[1], best[2]

    def _ik_linearization(
        self,
        q: np.ndarray,
        target: np.ndarray,
        w_ori: float,
        jaw_off: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Task residual and derivative per radian of each of the four free joints."""
        frames = self.frames(q)
        wrist = frames["wrist_roll"]
        tip = frames["gripper_frame_joint"][:3, 3]
        center = tip + wrist[:3, :3] @ jaw_off
        joints = ARM_JOINTS[:4]
        origins = np.array([frames[j][:3, 3] for j in joints])
        axes = np.array([frames[j][:3, :3] @ self.joints[j][1] for j in joints])
        axes /= np.linalg.norm(axes, axis=1)[:, None]
        # A revolute joint moves a point by axis × (point - origin).
        pos_jac = np.cross(axes, center - origins).T
        if not w_ori:
            return center - target, pos_jac
        approach = tip - wrist[:3, 3]
        approach /= np.linalg.norm(approach)
        residual = np.concatenate([center - target, w_ori * (approach - DOWN)])
        jac = np.vstack([pos_jac, w_ori * np.cross(axes, approach).T])
        return residual, jac


@dataclass(frozen=True)
class TablePinholeModel:
    """Pinhole camera pose above the table plane (+Z up, mm) for overhead parallax correction.

    Corrects the radial shift of elevated objects viewed by an oblique overhead camera:
    trace pixel ray `(u, v)` to plane `Z = height_mm`, drop straight down to `Z = 0`, and
    reproject back to table pixel `(u_table, v_table)` before applying the table homography.
    Decoupling parallax correction in the metric A4 ArUco frame keeps it immune to robot FK
    scale distortion.
    """

    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    hfov_deg: float
    reproj_err_px: float
    source: str = "aruco"

    @property
    def centre_mm(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def tilt_from_vertical_deg(self) -> float:
        opt_world = self.R.T @ np.array([0.0, 0.0, 1.0], dtype=float)
        return float(math.degrees(math.acos(float(np.clip(-opt_world[2], -1.0, 1.0)))))

    def project(self, xyz_mm: np.ndarray | list[float]) -> tuple[float, float]:
        cam = self.R @ np.asarray(xyz_mm, dtype=np.float64) + self.t
        if cam[2] <= 1e-6:
            raise ValueError("Point is behind the camera.")
        uvw = self.K @ cam
        return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])

    def ray_to_plane(self, u: float, v: float, z_mm: float) -> np.ndarray:
        direction = self.R.T @ np.linalg.solve(self.K, np.array([float(u), float(v), 1.0], dtype=np.float64))
        centre = self.centre_mm
        if direction[2] >= -1e-9:
            raise ValueError("Viewing ray does not intersect horizontal plane.")
        scale = (float(z_mm) - float(centre[2])) / float(direction[2])
        return centre + scale * direction

    def parallax_correct_pixel(self, u: float, v: float, height_m: float) -> tuple[float, float]:
        """Map an image pixel on an elevated surface (`height_m` above table) to its `z=0` footprint pixel."""
        height_mm = float(height_m) * 1000.0
        if height_mm <= 0.1:
            return float(u), float(v)
        centre = self.centre_mm
        if centre[2] <= 20.0 or height_mm >= centre[2] * 0.75:
            return float(u), float(v)
        try:
            hit_h = self.ray_to_plane(u, v, height_mm)
            return self.project([hit_h[0], hit_h[1], 0.0])
        except ValueError:
            return float(u), float(v)

    def summary(self) -> dict[str, object]:
        c = self.centre_mm
        return {
            "source": self.source,
            "hfov_deg": round(float(self.hfov_deg), 1),
            "reproj_err_px": round(float(self.reproj_err_px), 3),
            "camera_height_cm": round(float(c[2]) / 10.0, 1),
            "camera_tilt_deg": round(self.tilt_from_vertical_deg, 1),
        }

    @classmethod
    def from_aruco_corners(
        cls,
        corners_by_id: dict[int, np.ndarray],
        image_size: tuple[int, int],
        *,
        rect_w_mm: float = MAT_RECT_W_MM,
        rect_h_mm: float = MAT_RECT_H_MM,
        marker_mm: float = MAT_MARKER_MM,
        hfov_deg: float | None = None,
    ) -> "TablePinholeModel":
        """Fit camera pose from all detected corners of ArUco IDs 0..3 on the A4 mat (+Z up)."""
        import cv2

        width, height = int(image_size[0]), int(image_size[1])
        xl, xr = -rect_w_mm / 2.0, rect_w_mm / 2.0
        yt, yb = rect_h_mm / 2.0, -rect_h_mm / 2.0
        # Marker top-left (TL) in right-handed paper frame: +x right (P0->P1), +y up (P3->P0), +z up
        marker_tl = {
            0: (xl - marker_mm, yt + marker_mm),
            1: (xr, yt + marker_mm),
            2: (xr, yb),
            3: (xl - marker_mm, yb),
        }
        obj_pts: list[list[float]] = []
        img_pts: list[list[float]] = []
        for mid, (mx, my) in marker_tl.items():
            if mid not in corners_by_id:
                continue
            pts2d = np.asarray(corners_by_id[mid], dtype=np.float64).reshape(4, 2)
            sq3d = [
                [mx, my, 0.0],
                [mx + marker_mm, my, 0.0],
                [mx + marker_mm, my - marker_mm, 0.0],
                [mx, my - marker_mm, 0.0],
            ]
            obj_pts.extend(sq3d)
            img_pts.extend(pts2d.tolist())

        if len(obj_pts) < 8:
            raise ValueError(f"Need at least 2 ArUco markers (8 corners), got {len(obj_pts)} corners.")

        obj_arr = np.asarray(obj_pts, dtype=np.float64)
        img_arr = np.asarray(img_pts, dtype=np.float64).reshape(-1, 1, 2)
        hfov_candidates = [float(hfov_deg)] if hfov_deg is not None else [float(a) for a in range(55, 106, 2)]

        best: TablePinholeModel | None = None
        for fov in hfov_candidates:
            focal = (width / 2.0) / math.tan(math.radians(fov) / 2.0)
            K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                obj_arr, img_arr, K, None, flags=cv2.SOLVEPNP_IPPE
            )
            if not ok:
                continue
            for rv, tv, err in zip(rvecs, tvecs, np.asarray(errs).ravel()):
                R, _ = cv2.Rodrigues(rv)
                t_vec = np.asarray(tv, dtype=np.float64).ravel()
                cand = cls(K=K, R=R, t=t_vec, hfov_deg=fov, reproj_err_px=float(err), source="aruco")
                if cand.centre_mm[2] > 20.0 and (best is None or cand.reproj_err_px < best.reproj_err_px):
                    best = cand
        if best is None:
            raise ValueError("IPPE failed to recover a camera pose above the A4 mat.")
        return best

    @classmethod
    def from_homography(
        cls,
        H_px_to_m: np.ndarray,
        image_size: tuple[int, int],
        *,
        hfov_deg: float = 70.0,
    ) -> "TablePinholeModel":
        """Fallback camera pose recovered from pixel->robot(m) homography + nominal HFOV."""
        import cv2

        width, height = int(image_size[0]), int(image_size[1])
        focal = (width / 2.0) / math.tan(math.radians(float(hfov_deg)) / 2.0)
        K = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        us = np.linspace(0.15 * width, 0.85 * width, 6)
        vs = np.linspace(0.15 * height, 0.85 * height, 5)
        pixels = np.array([[u, v] for v in vs for u in us], dtype=np.float64)
        hom = np.hstack([pixels, np.ones((len(pixels), 1))])
        tab = (np.asarray(H_px_to_m, dtype=np.float64) @ hom.T).T
        tab_xy_mm = (tab[:, :2] / tab[:, 2:3]) * 1000.0
        obj = np.hstack([tab_xy_mm, np.zeros((len(tab_xy_mm), 1))])
        ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            obj, pixels.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE
        )
        if not ok:
            raise ValueError("IPPE failed on homography grid.")
        best: TablePinholeModel | None = None
        for rv, tv, err in zip(rvecs, tvecs, np.asarray(errs).ravel()):
            R, _ = cv2.Rodrigues(rv)
            t_vec = np.asarray(tv, dtype=np.float64).ravel()
            cand = cls(K=K, R=R, t=t_vec, hfov_deg=float(hfov_deg), reproj_err_px=float(err), source="homography")
            if cand.centre_mm[2] > 20.0 and (best is None or cand.reproj_err_px < best.reproj_err_px):
                best = cand
        if best is None:
            raise ValueError("No camera pose from homography lies above the table.")
        return best


def run_self_test() -> None:
    kin = SO101Kinematics()
    limits = [(-110.0, 110.0), (-100.0, 100.0), (-90.0, 90.0), (-95.0, 95.0), (-95.0, 95.0)]
    q_zero = np.zeros(5)
    print(f"URDF loaded: {DEFAULT_URDF.name}")
    print(f"Zero-pose TCP (cm): {np.round(kin.tcp(q_zero) * 100, 2).tolist()}")
    print(f"Zero-pose link heights (cm): { {k: round(v*100, 2) for k, v in kin.link_heights(q_zero).items()} }")

    test_targets_m = [
        [0.18, 0.00, 0.05],
        [0.24, 0.08, 0.04],
        [0.24, -0.08, 0.04],
        [0.26, 0.00, 0.05],
        [0.20, 0.12, 0.02],
    ]
    max_pos_mm = 0.0
    for xyz in test_targets_m:
        q, pos_err, ang_err = kin.ik(xyz, q_zero, roll_deg=0.0, limits=limits, point_down=True)
        fk_xyz = kin.tcp(q)
        err_mm = float(np.linalg.norm(fk_xyz - np.array(xyz)) * 1000.0)
        max_pos_mm = max(max_pos_mm, err_mm)
        print(
            f"  target={[round(v*100,1) for v in xyz]} cm -> "
            f"pos_err={err_mm:.2f} mm, tilt={ang_err:.1f} deg, q={np.round(q, 1).tolist()}"
        )
        assert err_mm < 2.0, f"IK position error too large: {err_mm:.2f} mm"
        assert ang_err < 10.0, f"IK tilt error too large: {ang_err:.1f} deg"

    # Verify asymmetric open-jaw offset IK across wrist_roll rotations
    jaw_off = (0.020, 0.0, 0.0)
    for roll in (-60.0, 0.0, 60.0):
        tgt = np.array([0.24, -0.02, 0.02], dtype=float)
        q_off, pe_off, ae_off = kin.ik(tgt, q_zero, roll_deg=roll, limits=limits, point_down=True, jaw_offset_m=jaw_off)
        gc = kin.grasp_center(q_off, jaw_off)
        tcp_p = kin.tcp(q_off)
        err_gc_mm = float(np.linalg.norm(gc - tgt) * 1000.0)
        sep_mm = float(np.linalg.norm(gc - tcp_p) * 1000.0)
        assert err_gc_mm < 1.0, f"Jaw-offset IK error too large: {err_gc_mm:.2f} mm"
        assert abs(sep_mm - 20.0) < 0.1, f"Unexpected jaw offset norm: {sep_mm:.2f} mm"
    print("  Jaw-offset IK check PASSED (+20 mm open-jaw capture center across rolls -60/0/+60 deg)")

    # Verify TablePinholeModel parallax round-trip on synthetic oblique camera
    W, H_img = 640, 480
    f_syn = (W / 2.0) / math.tan(math.radians(70.0) / 2.0)
    K_syn = np.array([[f_syn, 0.0, W / 2.0], [0.0, f_syn, H_img / 2.0], [0.0, 0.0, 1.0]])
    cam_pos = np.array([150.0, 250.0, 500.0])  # oblique ~30 deg off vertical
    z_axis = -cam_pos / np.linalg.norm(cam_pos)
    x_axis = np.cross(np.array([0.0, 1.0, 0.0]), z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R_syn = np.vstack([x_axis, y_axis, z_axis])
    t_syn = -R_syn @ cam_pos
    gt_model = TablePinholeModel(K=K_syn, R=R_syn, t=t_syn, hfov_deg=70.0, reproj_err_px=0.0, source="synthetic")
    obj_top = np.array([-20.0, -30.0, 25.0])  # 25 mm tall object
    obj_base = np.array([-20.0, -30.0, 0.0])
    u_top, v_top = gt_model.project(obj_top)
    u_base_gt, v_base_gt = gt_model.project(obj_base)
    u_corr, v_corr = gt_model.parallax_correct_pixel(u_top, v_top, height_m=0.025)
    px_err = float(math.hypot(u_corr - u_base_gt, v_corr - v_base_gt))
    assert px_err < 1e-4, f"Parallax round-trip error: {px_err}"
    print(f"  Pinhole parallax check PASSED (shift={math.hypot(u_top-u_base_gt, v_top-v_base_gt):.1f}px, round-trip err={px_err:.6f}px)")

    # Verify rotary jaw analytical kinematics & arc-safe pre-grasp calculation
    jk0 = kin.jaw_kinematics(0.0)
    jk20 = kin.jaw_kinematics(20.0)
    jk50 = kin.jaw_kinematics(50.0)
    assert abs(jk0["gap_x_m"]) < 1e-6
    assert jk20["tip_z_lift_m"] < -0.003, f"Expected moving jaw dip at 20%, got {jk20}"
    assert 0.070 < jk50["gap_x_m"] < 0.085, f"Unexpected 50% gap: {jk50}"
    open_air = kin.pre_grasp_open_pct(0.045)
    min_z = kin.min_arc_safe_grasp_z(open_air)
    assert 42.0 <= open_air <= 56.0, f"Unexpected AirPods pre_open_pct: {open_air}"
    assert 0.006 <= min_z <= 0.009, f"Unexpected arc-safe grasp z: {min_z}"
    print(f"  Rotary jaw check PASSED (45mm obj -> pre_open={open_air}%, gap={kin.jaw_kinematics(open_air)['gap_x_m']*1000:.1f}mm, min_arc_z={min_z*1000:.1f}mm)")
    span = 129.4
    direction = np.array([-0.11, 0.0, 1.0])
    samples = [kin.jaw_kinematics(p, span) for p in np.linspace(0.0, 55.0, 501)]
    sampled_min = min(direction[0] * j["gap_x_m"] + j["tip_z_lift_m"] for j in samples)
    arc_min = kin.jaw_arc_min(direction, 55.0, 0.0, span)
    assert 0.0 <= sampled_min - arc_min < 1e-6
    assert kin.jaw_kinematics(100.0, span)["angle_deg"] == span
    print("  Swept jaw clearance check PASSED (tilted plane, 129.4 deg calibrated span)")
    print(f"SELF-TEST PASSED (max pos error = {max_pos_mm:.2f} mm)")


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 pure-numpy FK/IK")
    parser.add_argument("--self-test", action="store_true", help="Run offline FK/IK round-trip test")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
