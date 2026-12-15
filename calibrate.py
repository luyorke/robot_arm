"""Interactive tabletop & wrist-anchor calibration for SO-ARM101 (Scheme 4A).

Recommended method: Printed A4 ArUco Calibration Mat (`assets/calibration_mat_A4.pdf`)
- 4 crisp black-and-white ArUco markers (DICT_4X4_50, IDs 0..3) sit just outside the
  4 corners of a 190 x 110 mm clean white workspace rectangle, with a center target V.
- OpenCV detects P0..P3 automatically with sub-pixel accuracy (zero color tuning, zero tape).
- Hand-guided 4-point touch records FK (X, Y, Z) at P0, P1, P2, P3 directly (no ruler needed,
  absorbs 3D-printed offsets + tilted table plane z = a + bX + cY, and cross-checks scale
  against 190 x 110 mm).
- `--verify` automatically finds the center target V (projective diagonal intersection of
  P0-P2 & P1-P3) and hovers 1.5 cm above it to measure real accuracy.

CLI usage:
    python calibrate.py --make-pdf                # Generate assets/calibration_mat_A4.pdf
    python calibrate.py --detect-markers          # Preview detected ArUco P0..P3 + center V
    python calibrate.py --table                   # Run 4-point hand-guided tabletop calibration
    python calibrate.py --verify                  # Hover closed tip 1.5 cm over V (or --verify-grasp)
    python calibrate.py --calibrate-gripper       # Measure empty closed aperture -> config.json
    python calibrate.py --wrist-anchor            # Phase 4: save wrist-camera jaw target pixel
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from arm import (
    DEFAULT_PORT,
    DEFAULT_ROBOT_ID,
    DEFAULT_WRIST_JAW_MASK_Y_FRAC,
    GRASP_EMPTY_MARGIN_PCT,
    GRIPPER_SETTLE_S,
    HOVER_M,
    OPEN_PCT,
    SO101Arm,
    _read_only_diagnose,
    _sync_goals_to_present,
    load_config,
    load_table_calibration,
    raw_bus_session,
    serial_access,
    save_config,
    save_table_calibration,
)
from cameras import DualCameraRig, overlay_pixel_grid, overlay_wrist_target
from kinematics import ARM_JOINTS, SO101Kinematics, TablePinholeModel

HERE = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = HERE / "assets" / "calibration_mat_A4.pdf"

# Exact physical geometry of landscape A4 calibration mat (millimetres)
A4_W_MM = 297.0
A4_H_MM = 210.0
RECT_W_MM = 190.0   # P0 <-> P1 width (robot Y direction)
RECT_H_MM = 110.0   # P0 <-> P3 depth (robot X direction)
MARKER_MM = 38.0    # ArUco 4x4 outer black square side length


def generate_a4_aruco_pdf(out_pdf: Path = DEFAULT_PDF_PATH, dpi: int = 300) -> Path:
    """Generate exact-scale 300 DPI landscape A4 PDF with 4 ArUco corner markers + center target V."""
    mm_to_px = dpi / 25.4
    W = int(round(A4_W_MM * mm_to_px))
    H = int(round(A4_H_MM * mm_to_px))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    def pt_mm(x_mm: float, y_mm: float) -> tuple[int, int]:
        return int(round(x_mm * mm_to_px)), int(round(y_mm * mm_to_px))

    cx, cy = A4_W_MM / 2.0, A4_H_MM / 2.0
    x_l, x_r = cx - RECT_W_MM / 2.0, cx + RECT_W_MM / 2.0  # 53.5, 243.5 mm
    y_t, y_b = cy - RECT_H_MM / 2.0, cy + RECT_H_MM / 2.0  # 50.0, 160.0 mm

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    m_px = int(round(MARKER_MM * mm_to_px))

    # Place 4 markers strictly outside the workspace rectangle so their inner corners ARE P0..P3
    placements = [
        (0, x_l - MARKER_MM, y_t - MARKER_MM, (x_l, y_t), (+1, +1), "P0 (ID 0)"),
        (1, x_r,             y_t - MARKER_MM, (x_r, y_t), (-1, +1), "P1 (ID 1)"),
        (2, x_r,             y_b,             (x_r, y_b), (-1, -1), "P2 (ID 2)"),
        (3, x_l - MARKER_MM, y_b,             (x_l, y_b), (+1, -1), "P3 (ID 3)"),
    ]

    for mid, mx0_mm, my0_mm, (vx_mm, vy_mm), (sx, sy), label in placements:
        marker_gray = cv2.aruco.generateImageMarker(aruco_dict, mid, m_px)
        x0, y0 = pt_mm(mx0_mm, my0_mm)
        canvas[y0 : y0 + m_px, x0 : x0 + m_px] = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)

        # Draw small pointer arrow + label strictly INSIDE workspace with a 4 mm quiet gap from marker
        a_tip = pt_mm(vx_mm + sx * 4.0, vy_mm + sy * 4.0)
        a_tail = pt_mm(vx_mm + sx * 12.0, vy_mm + sy * 12.0)
        cv2.arrowedLine(canvas, a_tail, a_tip, (90, 90, 90), 4, tipLength=0.35, line_type=cv2.LINE_AA)
        tx = vx_mm + (13.0 if sx > 0 else -42.0)
        ty = vy_mm + (16.0 if sy > 0 else -11.0)
        cv2.putText(
            canvas,
            label,
            pt_mm(tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.45,
            (40, 40, 40),
            4,
            cv2.LINE_AA,
        )

    # Light-gray dashed workspace border with 6 mm quiet gap near each corner (never touches markers!)
    gap = 6.0
    dash_segments = [
        ((x_l + gap, y_t), (x_r - gap, y_t)),
        ((x_l + gap, y_b), (x_r - gap, y_b)),
        ((x_l, y_t + gap), (x_l, y_b - gap)),
        ((x_r, y_t + gap), (x_r, y_b - gap)),
    ]
    for (p1x, p1y), (p2x, p2y) in dash_segments:
        length = float(np.hypot(p2x - p1x, p2y - p1y))
        n_dash = max(1, int(length / 8.0))
        for k in range(0, n_dash, 2):
            t0 = k / n_dash
            t1 = min(1.0, (k + 1) / n_dash)
            q0 = pt_mm(p1x + t0 * (p2x - p1x), p1y + t0 * (p2y - p1y))
            q1 = pt_mm(p1x + t1 * (p2x - p1x), p1y + t1 * (p2y - p1y))
            cv2.line(canvas, q0, q1, (180, 180, 180), 3, cv2.LINE_AA)

    # Subtle center verification crosshair 'V' (exact projective intersection of P0-P2 & P1-P3)
    c_px = pt_mm(cx, cy)
    arm_len = int(round(6.0 * mm_to_px))
    cv2.line(canvas, (c_px[0] - arm_len, c_px[1]), (c_px[0] + arm_len, c_px[1]), (110, 110, 110), 4, cv2.LINE_AA)
    cv2.line(canvas, (c_px[0], c_px[1] - arm_len), (c_px[0], c_px[1] + arm_len), (110, 110, 110), 4, cv2.LINE_AA)
    cv2.circle(canvas, c_px, int(round(1.5 * mm_to_px)), (90, 90, 90), -1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "V (Center Test)",
        pt_mm(cx + 4.5, cy - 3.5),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (110, 110, 110),
        3,
        cv2.LINE_AA,
    )

    # Top title & instructions (clean ASCII so OpenCV renders crisply everywhere)
    cv2.putText(
        canvas,
        "SO-ARM101 A4 Calibration Mat (190 x 110 mm | ArUco DICT_4X4_50 IDs 0-3)",
        pt_mm(60.0, 23.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.3,
        (40, 40, 40),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Touch gripper tip straight down onto inner black corners P0, P1, P2, P3",
        pt_mm(65.0, 35.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (90, 90, 90),
        3,
        cv2.LINE_AA,
    )

    # Bottom orientation guide (robot side) + 100 mm print scale check bar
    cv2.putText(
        canvas,
        "<<< ROBOT BASE SIDE (Place this edge ~12-15 cm in front of SO-101 base) >>>",
        pt_mm(59.0, 176.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.15,
        (40, 40, 40),
        3,
        cv2.LINE_AA,
    )
    bar_x0, bar_x1, bar_y = cx - 50.0, cx + 50.0, 191.0
    cv2.line(canvas, pt_mm(bar_x0, bar_y), pt_mm(bar_x1, bar_y), (40, 40, 40), 5)
    cv2.line(canvas, pt_mm(bar_x0, bar_y - 3.0), pt_mm(bar_x0, bar_y + 3.0), (40, 40, 40), 5)
    cv2.line(canvas, pt_mm(bar_x1, bar_y - 3.0), pt_mm(bar_x1, bar_y + 3.0), (40, 40, 40), 5)
    cv2.putText(
        canvas,
        "Print Scale Check: 100 mm (Print at 100% / Actual Size)",
        pt_mm(cx - 52.0, bar_y + 10.0),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (70, 70, 70),
        3,
        cv2.LINE_AA,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    pil_img.save(str(out_pdf), "PDF", resolution=float(dpi))
    print(f"Generated A4 calibration mat PDF -> {out_pdf} ({W}x{H} px @ {dpi} DPI = {A4_W_MM}x{A4_H_MM} mm)")
    return out_pdf


def _diagonal_intersection(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
) -> tuple[float, float]:
    """Projective invariant center V = intersection of diagonals (p0-p2) and (p1-p3)."""
    l1 = np.cross([p0[0], p0[1], 1.0], [p2[0], p2[1], 1.0])
    l2 = np.cross([p1[0], p1[1], 1.0], [p3[0], p3[1], 1.0])
    v = np.cross(l1, l2)
    return float(v[0] / v[2]), float(v[1] / v[2])


def _capture_front(bridge_url: str) -> np.ndarray:
    with DualCameraRig(bridge_url=bridge_url) as rig:
        return rig.read("front").image


def _draw_detected(
    img: np.ndarray,
    aruco_pts: dict[int, tuple[float, float]],
    tape_pts: list[tuple[str, float, float]],
) -> np.ndarray:
    vis = overlay_pixel_grid(img, step=50)
    if aruco_pts:
        for mid in sorted(aruco_pts):
            u, v = aruco_pts[mid]
            px, py = int(round(u)), int(round(v))
            cv2.circle(vis, (px, py), 9, (0, 0, 0), 3)
            cv2.circle(vis, (px, py), 9, (0, 220, 0), 2)
            cv2.drawMarker(vis, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 12, 1)
            tag = f"P{mid} ({px},{py})"
            cv2.putText(vis, tag, (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(vis, tag, (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 0), 1)
        if all(k in aruco_pts for k in (0, 1, 2, 3)):
            vx, vy = _diagonal_intersection(aruco_pts[0], aruco_pts[1], aruco_pts[2], aruco_pts[3])
            px, py = int(round(vx)), int(round(vy))
            cv2.drawMarker(vis, (px, py), (255, 80, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
            cv2.putText(vis, f"V ({px},{py})", (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(vis, f"V ({px},{py})", (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 140, 0), 1)
    else:
        for idx, (color, u, v) in enumerate(tape_pts, 1):
            px, py = int(round(u)), int(round(v))
            bgr = (255, 160, 0) if color == "blue" else (0, 230, 255)
            cv2.circle(vis, (px, py), 9, (0, 0, 0), 3)
            cv2.circle(vis, (px, py), 9, bgr, 2)
            tag = f"#{idx} {color} ({px},{py})"
            cv2.putText(vis, tag, (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
            cv2.putText(vis, tag, (px + 8, max(18, py - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, bgr, 1)
    return vis


def detect_and_save_markers(
    bridge_url: str,
    out_dir: Path = Path("frames"),
) -> tuple[dict[int, tuple[float, float]], list[tuple[str, float, float]]]:
    img = _capture_front(bridge_url)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "calib_front_raw.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])

    aruco_pts = SO101Arm.detect_aruco_corners(img)
    tape_pts = SO101Arm.detect_tape_markers(img)
    tape_pts.sort(key=lambda m: (round(m[2] / 60.0), m[1]))

    vis = _draw_detected(img, aruco_pts, tape_pts)
    vis_path = out_dir / "calib_markers.jpg"
    cv2.imwrite(str(vis_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])

    if aruco_pts:
        print(f"Detected {len(aruco_pts)}/4 ArUco mat corners (saved {vis_path}):")
        for mid in sorted(aruco_pts):
            u, v = aruco_pts[mid]
            print(f"  P{mid} (ArUco ID {mid}): px=({u:.2f}, {v:.2f})")
        if all(k in aruco_pts for k in (0, 1, 2, 3)):
            vx, vy = _diagonal_intersection(aruco_pts[0], aruco_pts[1], aruco_pts[2], aruco_pts[3])
            print(f"  V  (Center test): px=({vx:.2f}, {vy:.2f})")
    else:
        print(f"No ArUco markers detected; found {len(tape_pts)} colored tape marks (saved {vis_path}):")
        for idx, (color, u, v) in enumerate(tape_pts, 1):
            print(f"  #{idx}: {color:6s} px=({u:.1f}, {v:.1f})")
    return aruco_pts, tape_pts


def run_table_calibration(port: str, robot_id: str, bridge_url: str, num_points: int = 4) -> None:
    if num_points < 4:
        raise ValueError("Table calibration requires at least four points.")
    print("=== Step 1: Capture clean unobstructed overhead image of the calibration mat ===")
    input("Move the arm aside so all 4 ArUco markers (IDs 0-3) are clearly visible, then press ENTER...")
    aruco_pts, tape_pts = detect_and_save_markers(bridge_url)
    raw_front = cv2.imread("frames/calib_front_raw.jpg")
    all_aruco = SO101Arm.detect_aruco_all_corners(raw_front) if raw_front is not None else {}
    img_size = [int(raw_front.shape[1]), int(raw_front.shape[0])] if raw_front is not None else [640, 480]
    aruco_mode = all(k in aruco_pts for k in (0, 1, 2, 3)) and num_points == 4
    if aruco_mode:
        print("ArUco 4-corner mode active! You will simply touch P0, P1, P2, P3 in order (no pixel typing).")
    else:
        print(
            "Manual/tape mode: inspect frames/calib_markers.jpg and enter 'u v' or '#N' for each point."
        )

    kin = SO101Kinematics()
    points: list[dict] = []
    print("\n=== Step 2: Hand-guided touch points ===")
    input("HOLD THE ARM with your hand (motors are about to go limp), then press ENTER...")
    with serial_access(port):
        with raw_bus_session(port) as bus:
            bus.disable_torque()
        print("Motors are now LIMP (torque OFF). Gently touch the gripper tip STRAIGHT DOWN to each corner.")

        try:
            while len(points) < num_points:
                idx = len(points)
                if aruco_mode:
                    u, v = aruco_pts[idx]
                    input(f"\nPoint {idx+1}/4 — touch inner corner P{idx} (ID {idx}) pointing straight down, press ENTER...")
                else:
                    default_hint = f"#{idx+1}" if idx < len(tape_pts) else ""
                    raw = input(
                        f"\nPoint {idx+1}/{num_points} — touch mark, enter 'u v' or '#N' [{default_hint}]: "
                    ).strip() or default_hint
                    if raw.startswith("#"):
                        m_i = int(raw[1:]) - 1
                        u, v = tape_pts[m_i][1], tape_pts[m_i][2]
                    else:
                        u, v = [float(x) for x in raw.replace(",", " ").split()]

                info = _read_only_diagnose(port, robot_id)
                if not info.get("pose_deg"):
                    raise RuntimeError("Robot is not calibrated. Run lerobot-calibrate first.")
                q = np.array([float(info["pose_deg"][j]) for j in ARM_JOINTS], dtype=float)
                xyz = kin.tcp(q)
                tilt = kin.tilt_from_down_deg(q)
                print(
                    f"  Recorded P{idx} px=({u:.1f}, {v:.1f}) <-> TCP=({xyz[0]*100:.2f}, {xyz[1]*100:.2f}, {xyz[2]*100:.2f}) cm "
                    f"| tilt={tilt:.1f} deg"
                )
                if tilt > 22.0:
                    redo = input("  WARNING: gripper tilted > 22 deg. Redo this point? [Y/n]: ").strip().lower()
                    if redo != "n":
                        continue
                points.append({
                    "id": idx,
                    "px": [float(u), float(v)],
                    "xyz": xyz.tolist(),
                    "joint_deg": {j: info["pose_deg"][j] for j in ARM_JOINTS},
                    "gripper_pct": info["pose_deg"]["gripper"],
                    "tilt_deg": round(tilt, 2),
                })
        finally:
            input("\nHold the arm in a safe clear pose above the table, then press ENTER to re-enable torque...")
            with raw_bus_session(port) as bus:
                _sync_goals_to_present(bus)
                bus.enable_torque()
            print("Torque ON (holding current pose safely).")

    # Fit Homography H (pixel -> XY metres) and tilted plane z = a + bx + cy
    src = np.array([p["px"] for p in points], dtype=np.float64)
    dst = np.array([p["xyz"][:2] for p in points], dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise RuntimeError("Homography fit failed — ensure the 4 points are spread out, not collinear.")

    P = np.array([p["xyz"] for p in points], dtype=np.float64)
    A = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1]])
    plane_abc = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
    z_pred = A @ plane_abc
    z_err_mm = np.abs(P[:, 2] - z_pred) * 1000.0

    table: dict = {
        "H": H.tolist(),
        "image_size": img_size,
        "table_z": float(np.mean(P[:, 2])),
        "plane_abc": plane_abc.tolist(),
        "points": points,
        "aruco_px": {str(k): [float(u), float(v)] for k, (u, v) in aruco_pts.items()} if aruco_mode else {},
        "aruco_all_corners_px": (
            {str(k): pts.tolist() for k, pts in all_aruco.items()} if len(all_aruco) >= 2 else {}
        ),
        "markers_px": [[c, float(u), float(v)] for c, u, v in tape_pts],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if aruco_mode:
        vx, vy = _diagonal_intersection(aruco_pts[0], aruco_pts[1], aruco_pts[2], aruco_pts[3])
        table["center_test_px"] = [round(vx, 2), round(vy, 2)]
    if len(all_aruco) >= 2:
        try:
            pinhole = TablePinholeModel.from_aruco_corners(all_aruco, (img_size[0], img_size[1]))
            table["pinhole_summary"] = pinhole.summary()
        except Exception:
            pass
    save_table_calibration(table)

    print("\n=== Calibration Saved (table_calibration.local.json) ===")
    print(f"  Mean table_z: {table['table_z']*100:.2f} cm | Max plane Z residual: {float(np.max(z_err_mm)):.2f} mm")
    if "pinhole_summary" in table:
        ps = table["pinhole_summary"]
        print(
            f"  Overhead camera pose (IPPE): height={ps['camera_height_cm']} cm, "
            f"tilt={ps['camera_tilt_deg']} deg, hfov~{ps['hfov_deg']} deg, err={ps['reproj_err_px']} px"
        )
    if aruco_mode:
        w1 = float(np.linalg.norm(P[1, :2] - P[0, :2]) * 1000.0)
        w2 = float(np.linalg.norm(P[2, :2] - P[3, :2]) * 1000.0)
        d1 = float(np.linalg.norm(P[3, :2] - P[0, :2]) * 1000.0)
        d2 = float(np.linalg.norm(P[2, :2] - P[1, :2]) * 1000.0)
        print(
            f"  FK scale check vs printed {RECT_W_MM:.0f}x{RECT_H_MM:.0f} mm: "
            f"widths=({w1:.1f}, {w2:.1f}) mm, depths=({d1:.1f}, {d2:.1f}) mm"
        )
    print("\nNext: verify open-loop accuracy at center target V:")
    print("  ~/.venvs/robot_arm/bin/python calibrate.py --verify")
    print("  ~/.venvs/robot_arm/bin/python calibrate.py --verify --verify-grasp")


def verify_point(
    port: str,
    robot_id: str,
    bridge_url: str,
    px: tuple[float, float] | None,
    hover_cm: float = 1.5,
    verify_grasp: bool = False,
) -> None:
    table = load_table_calibration()
    if table is None:
        raise SystemExit("No table calibration found. Run `python calibrate.py --table` first.")

    front_img = None
    try:
        front_img = _capture_front(bridge_url)
    except (OSError, RuntimeError, cv2.error) as exc:
        if px is None:
            raise RuntimeError(f"Automatic center verification requires a live front image: {exc}") from exc

    if px is None:
        if front_img is not None:
            aruco_pts = SO101Arm.detect_aruco_corners(front_img)
            if all(k in aruco_pts for k in (0, 1, 2, 3)):
                px = _diagonal_intersection(aruco_pts[0], aruco_pts[1], aruco_pts[2], aruco_pts[3])
                print(f"Auto-detected center target V at live px=({px[0]:.1f}, {px[1]:.1f})")
        if px is None:
            raise SystemExit("Automatic center verification requires all four markers in the live front image.")

    u, v = px
    with SO101Arm(port=port, robot_id=robot_id) as arm:
        if front_img is not None:
            print("Camera shift check:", arm.refresh_camera_shift(front_img))
        xy = arm.pixel_to_xy(u, v)
        z0 = arm.table_z(xy)
        span = arm._gripper_span_deg()
        if verify_grasp:
            grip_pct = arm.kin.pre_grasp_open_pct(0.035, span_deg=span)
            jk = arm.kin.jaw_kinematics(grip_pct, span_deg=span)
            jaw_off_x = jk["mid_x_m"]
            mode_desc = (
                f"SYMMETRIC STRADDLE (open={grip_pct:.1f}%, gap={jk['gap_x_m']*1000:.0f}mm, "
                f"mid_x=+{jaw_off_x*100:.2f}cm)"
            )
        else:
            grip_pct = 0.0
            jaw_off_x = 0.0
            mode_desc = "CLOSED-TIP TCP (0%)"
        print(
            f"[{mode_desc}] Pixel ({u:.1f}, {v:.1f}) -> table XY=({xy[0]*100:.2f}, {xy[1]*100:.2f}) cm, "
            f"table_z={z0*100:.2f} cm."
        )
        print(f"Moving smoothly to hover {HOVER_M*100:.1f} cm, then lowering to +{hover_cm:.1f} cm above table...")
        arm.calibration_hover(xy, grip_pct, jaw_off_x)
        res = arm.move_to(xy[0] * 100.0, xy[1] * 100.0, (z0 + hover_cm / 100.0) * 100.0, point_down=True, jaw_offset_x_m=jaw_off_x)
        print("Arrived:", res)
        prompt = (
            "Check that BOTH open jaws straddle center V symmetrically, then press ENTER to lift..."
            if verify_grasp
            else "Check that the CLOSED JAW TIP aligns directly over center V, then press ENTER to lift..."
        )
        input(prompt)
        arm.move_to(xy[0] * 100.0, xy[1] * 100.0, (z0 + HOVER_M) * 100.0, point_down=True, jaw_offset_x_m=jaw_off_x)


def run_calibrate_gripper(port: str, robot_id: str) -> None:
    """Measure real empty closed-jaw aperture and save `gripper_empty_pct` to config.json."""
    print("=== Gripper Empty-Jaw Calibration ===")
    input("Move the arm clear of the table, empty the jaws, then press ENTER...")
    with SO101Arm(port=port, robot_id=robot_id) as arm:
        arm.set_gripper(OPEN_PCT)
        time.sleep(0.3)
        open_pct = arm._read_pose()["gripper"]
        arm.set_gripper(0.0)
        time.sleep(GRIPPER_SETTLE_S)
        empty_pct = arm._read_pose()["gripper"]
        margin = float(arm.cfg.get("grasp_empty_margin_pct", GRASP_EMPTY_MARGIN_PCT))
        threshold = empty_pct + margin
        arm.set_gripper(OPEN_PCT * 0.5)
        if not 0.0 <= empty_pct < threshold < open_pct <= 100.0:
            raise RuntimeError("Empty-jaw and open readings are inconsistent. Check the gripper and retry.")
    save_config({"gripper_empty_pct": round(float(empty_pct), 2)})
    print(
        f"Measured gripper_empty_pct={empty_pct:.2f}% (open={open_pct:.1f}%). "
        f"Saved to config.json (minimum grasp threshold = {threshold:.1f}%)."
    )


def run_wrist_anchor(port: str, robot_id: str, bridge_url: str) -> None:
    table = load_table_calibration()
    if table is None:
        raise SystemExit("Run `python calibrate.py --table` first.")
    cfg = load_config()
    mask_y_frac = float(cfg.get("wrist_jaw_mask_y_frac", DEFAULT_WRIST_JAW_MASK_Y_FRAC))
    pts = np.array([p["xyz"][:2] for p in table["points"]], dtype=float)
    xy = pts.mean(axis=0)
    with SO101Arm(port=port, robot_id=robot_id) as arm:
        span = arm._gripper_span_deg()
        pre_open = arm.kin.pre_grasp_open_pct(0.035, span_deg=span)
        jaw_off_x = arm.kin.jaw_kinematics(pre_open, span_deg=span)["mid_x_m"]
        print(
            f"Hovering open gripper ({pre_open:.1f}%, symmetric mid_x=+{jaw_off_x*100:.2f} cm) "
            f"over table center ({xy[0]*100:.1f}, {xy[1]*100:.1f}) cm..."
        )
        arm.calibration_hover(xy, pre_open, jaw_off_x)
        input(
            "Slide a small high-contrast object directly at the midpoint between BOTH open jaw tips on the table "
            "(check from two angles), then press ENTER..."
        )
        with DualCameraRig(bridge_url=bridge_url) as rig:
            w_img = rig.read("wrist").image
        out_dir = Path("frames")
        out_dir.mkdir(parents=True, exist_ok=True)
        grid_path = out_dir / "wrist_anchor_grid.jpg"
        cv2.imwrite(str(out_dir / "wrist_anchor_raw.jpg"), w_img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        vis_grid = overlay_pixel_grid(w_img, step=50)
        my = int(round(w_img.shape[0] * mask_y_frac))
        cv2.line(vis_grid, (0, my), (w_img.shape[1], my), (0, 140, 255), 1)
        cv2.putText(vis_grid, f"jaw mask y={my} ({mask_y_frac:.2f})", (6, max(16, my - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 140, 255), 1)
        cv2.imwrite(str(grid_path), vis_grid, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"Saved {grid_path}. Read the object's center pixel (u, v) from the yellow grid.")
        raw = input("Enter jaw target pixel 'u v' (or blank to skip saving): ").strip()
        if raw:
            u, v = [float(x) for x in raw.replace(",", " ").split()]
            save_config({"jaw_target_px": [round(u, 1), round(v, 1)], "wrist_jaw_mask_y_frac": mask_y_frac})
            chk_path = out_dir / "wrist_anchor_check.jpg"
            cv2.imwrite(str(chk_path), overlay_wrist_target(w_img, (u, v), mask_y_frac), [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"Saved jaw_target_px={[round(u, 1), round(v, 1)]} to config.json (check {chk_path}).")


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 ArUco A4 tabletop & wrist calibration")
    parser.add_argument("--make-pdf", action="store_true", help="Generate printable A4 ArUco calibration PDF")
    parser.add_argument("--detect-markers", action="store_true", help="Detect ArUco P0..P3 / tape on front camera")
    parser.add_argument("--table", action="store_true", help="Run 4-point hand-guided tabletop calibration")
    parser.add_argument("--points", type=int, default=4, help="Number of table touch points (default 4)")
    parser.add_argument("--verify", action="store_true", help="Hover over center target V (or --px U V)")
    parser.add_argument("--verify-grasp", action="store_true", help="Verify straddle over the target with open jaws")
    parser.add_argument("--px", nargs=2, type=float, metavar=("U", "V"), help="Optional front-camera pixel for --verify")
    parser.add_argument("--hover-cm", type=float, default=1.5, help="Height above table for --verify")
    parser.add_argument("--calibrate-gripper", action="store_true", help="Measure empty closed-jaw aperture -> config.json")
    parser.add_argument("--wrist-anchor", action="store_true", help="Calibrate wrist-camera jaw anchor pixel")
    parser.add_argument("--port", type=str, default=None)
    parser.add_argument("--id", type=str, default=None)
    parser.add_argument("--bridge", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config()
    port = args.port or cfg.get("port", DEFAULT_PORT)
    robot_id = args.id or cfg.get("robot_id", DEFAULT_ROBOT_ID)
    bridge = args.bridge or cfg.get("bridge_url", "http://127.0.0.1:8765")

    if args.make_pdf:
        generate_a4_aruco_pdf()
    elif args.detect_markers:
        detect_and_save_markers(bridge)
    elif args.table:
        run_table_calibration(port, robot_id, bridge, num_points=args.points)
    elif args.verify or args.verify_grasp:
        verify_point(
            port,
            robot_id,
            bridge,
            tuple(args.px) if args.px else None,
            hover_cm=args.hover_cm,
            verify_grasp=args.verify_grasp,
        )
    elif args.calibrate_gripper:
        run_calibrate_gripper(port, robot_id)
    elif args.wrist_anchor:
        run_wrist_anchor(port, robot_id, bridge)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
