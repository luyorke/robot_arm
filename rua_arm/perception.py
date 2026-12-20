"""Set-of-Mark perception from uncompressed BGR and camera calibration only."""
import math
from typing import Any, Sequence

import cv2
import numpy as np

from rua_arm.protocol import SceneMarkModel

DETECTOR_VERSION: str = "som_rgb_v1"
_ZONE_SAT = {"red": 195, "green": 183, "blue": 193}


def _project(x, y, shape, H, pin, height, size):
    h, w = shape[:2]
    cw, ch = size or (w, h)
    u, v = x * cw / w, y * ch / h
    if pin is not None and height > 1e-4:
        u, v = pin.parallax_correct_pixel(u, v, height_m=height)
    a, b, z = H @ (u, v, 1.)
    # Local area factor from the homography Jacobian, in mm? per source pixel.
    scale = abs(np.linalg.det(H) / z**3) * 1e6 * cw * ch / (w * h)
    return (float(a * 1000 / z), float(b * 1000 / z)), scale


def _components(mask, minimum):
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    for i in range(1, count):
        x, y, w, h, area = map(int, stats[i])
        if area >= minimum:
            yield centers[i], (x, y, w, h), area


def detect_scene_marks(front_bgr: np.ndarray, empty_table_bgr: np.ndarray | None,
                       H_px_to_m: np.ndarray | None, pinhole: Any | None = None, *,
                       object_height_m: float = 0.016,
                       calib_size: tuple[int, int] | None = None) -> list[SceneMarkModel]:
    if (empty_table_bgr is None or H_px_to_m is None or H_px_to_m.shape != (3, 3)
            or front_bgr.shape != empty_table_bgr.shape or front_bgr.ndim != 3
            or front_bgr.shape[2] != 3 or not front_bgr.size):
        return []
    h, w = front_bgr.shape[:2]
    hue, sat, val = cv2.split(cv2.cvtColor(front_bgr, cv2.COLOR_BGR2HSV))
    bg_h, bg_s, bg_v = cv2.split(cv2.cvtColor(empty_table_bgr, cv2.COLOR_BGR2HSV))
    table = bg_v > 170
    arm = (bg_s > 65) & (bg_h < 36)
    table &= ~arm
    # Reference the brightest tabletop pixels so uniform exposure changes cancel.
    bright = np.max(val, where=table, initial=0) * .98
    masks = {
        "red": (hue < 6) | (hue > 165),
        "orange": (hue >= 6) & (hue < 20),
        "yellow": (hue >= 20) & (hue < 40),
        "green": (hue >= 40) & (hue < 80),
        "teal": (hue >= 80) & (hue < 99),
        "blue": (hue >= 99) & (hue < 125),
        "purple": (hue >= 125) & (hue <= 165),
        "white": (sat < 8) & (val > bright),
    }
    marks = []
    for color, mask in masks.items():
        mask &= table
        if color != "white":
            mask &= sat > 105
            if color == "green":
                mask &= (bg_s < 60) | (sat > 180)
        # Flat pigments are less saturated than the lit faces of matching objects.
        # Split before labeling so touching projections remain separate.
        cutoff = _ZONE_SAT.get(color)
        groups = [("object", mask)]
        if cutoff:
            flat = mask & (sat < cutoff) & (val > bright * .82)
            groups = [("zone", flat), ("object", mask & ~flat)]
        for kind, pixels in groups:
            height = 0. if kind == "zone" else object_height_m
            for (x, y), (l, t, bw, bh), area in _components(pixels, 25):
                if color == "white":
                    # Only the white top survives thresholding. Include the shaded side.
                    y += bh * .12
                xy, scale = _project(x, y, front_bgr.shape, H_px_to_m, pinhole, height, calib_size)
                # Physical working area excludes the base and peripheral mat highlights.
                if not (145 < xy[0] < 400 and abs(xy[1]) < 190):
                    continue
                mm2 = area * scale
                if not (2300 < mm2 < 5500 if kind == "zone" else 360 < mm2 < 4200):
                    continue
                marks.append(SceneMarkModel(
                    id="?", kind=kind, x_norm=x*1000/w, y_norm=y*1000/h,
                    bbox_norm=(t*1000/h, l*1000/w, (t+bh)*1000/h, (l+bw)*1000/w),
                    area_px=area, area_mm2=mm2, approx_color=color, table_xy_mm=xy))
    marks.sort(key=lambda m: (m.kind, m.x_norm, m.y_norm))
    for kind, prefix in (("object", ""), ("zone", "Z")):
        for i, mark in enumerate((m for m in marks if m.kind == kind), 1):
            mark.id = f"{prefix}{i}"
    return marks


def render_som_overlay(front_bgr: np.ndarray, marks: Sequence[SceneMarkModel], *,
                       output_size: tuple[int, int] | None = None) -> np.ndarray:
    h, w = front_bgr.shape[:2]
    image = (cv2.resize(front_bgr, output_size, interpolation=cv2.INTER_CUBIC)
             if output_size and output_size != (w, h) else front_bgr.copy())
    h, w = image.shape[:2]
    scale = max(.36, min(w, h) / 780)
    stroke = max(1, round(scale * 2))
    font = cv2.FONT_HERSHEY_SIMPLEX
    ink = (18, 18, 24)
    boxes = [tuple(np.rint(np.array(m.bbox_norm) * [h,w,h,w] / 1000).astype(int)) for m in marks]
    occupied = boxes.copy()
    badges = []
    for m, (t, l, b, r) in zip(marks, boxes):
        color = (50, 225, 255) if m.kind == "object" else (255, 222, 90)
        for shade, width in ((ink, stroke+2), (color, stroke)):
            cv2.rectangle(image, (l,t), (r,b), shade, width, cv2.LINE_AA)
        (tw, th), base = cv2.getTextSize(m.id, font, scale, stroke)
        bw, bh = tw + 6, th + base + 5
        choices = []
        for x, y in ((l,t-bh-2), (r+2,t), (l-bw-2,t), (l,b+2), (r-bw,t-bh-2)):
            x, y = max(0,min(w-bw-1,x)), max(0,min(h-bh-1,y))
            overlap = sum(max(0,min(x+bw,R)-max(x,L))*max(0,min(y+bh,B)-max(y,T))
                          for T,L,B,R in occupied)
            choices.append((overlap,x,y))
        _, x, y = min(choices, key=lambda c: c[0])
        occupied.append((y,x,y+bh,x+bw))
        badges.append((x,y,bw,bh,th,color,m.id))
    for x,y,bw,bh,th,color,label in badges:
        cv2.rectangle(image, (x,y), (x+bw,y+bh), ink, -1)
        cv2.rectangle(image, (x+1,y+1), (x+bw-1,y+bh-1), color, -1)
        cv2.putText(image, label, (x+3,y+th+2), font, scale, ink, stroke, cv2.LINE_AA)
    return image


def _color_mask(hue: np.ndarray, sat: np.ndarray, val: np.ndarray, color: str, bright: float) -> np.ndarray:
    if color == "red":
        return ((hue < 6) | (hue > 165)) & (sat > 105)
    if color == "orange":
        return (hue >= 6) & (hue < 20) & (sat > 105)
    if color == "yellow":
        return (hue >= 20) & (hue < 40) & (sat > 105)
    if color == "green":
        return (hue >= 40) & (hue < 80) & (sat > 105)
    if color == "teal":
        return (hue >= 80) & (hue < 99) & (sat > 105)
    if color == "blue":
        return (hue >= 99) & (hue < 125) & (sat > 105)
    if color == "purple":
        return (hue >= 125) & (hue <= 165) & (sat > 105)
    if color == "white":
        return (sat < 8) & (val > bright)
    return sat > 105


def estimate_mark_grasp_yaw_deg(
    front_bgr: np.ndarray,
    mark: SceneMarkModel,
    H_px_to_m: np.ndarray | None,
    pinhole: Any | None = None,
    *,
    object_height_m: float = 0.016,
    calib_size: tuple[int, int] | None = None,
) -> float | None:
    """Estimate cable-safe `jaw_yaw_deg` in [-90, 90] aligned across an elongated object's short axis (pure RGB)."""
    if H_px_to_m is None or H_px_to_m.shape != (3, 3) or front_bgr.ndim != 3 or not front_bgr.size:
        return None
    h, w = front_bgr.shape[:2]
    t, l, b, r = mark.bbox_norm
    y0 = max(0, int(math.floor(t * h / 1000.0)) - 2)
    x0 = max(0, int(math.floor(l * w / 1000.0)) - 2)
    y1 = min(h, int(math.ceil(b * h / 1000.0)) + 2)
    x1 = min(w, int(math.ceil(r * w / 1000.0)) + 2)
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    crop = front_bgr[y0:y1, x0:x1]
    hue, sat, val = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    mask = _color_mask(hue, sat, val, mark.approx_color, float(val.max()) * 0.92)
    if mark.approx_color in _ZONE_SAT:
        cutoff = _ZONE_SAT[mark.approx_color]
        non_flat = mask & (sat >= cutoff)
        if int(non_flat.sum()) >= 20:
            mask = non_flat
    if int(mask.sum()) >= 36:
        top_mask = mask & (val >= float(np.percentile(val[mask], 55)))
        if int(top_mask.sum()) >= 16:
            mask = top_mask
    ys, xs = np.nonzero(mask)
    if xs.size < 16:
        return None
    cw, ch = calib_size or (w, h)
    us = (xs.astype(np.float64) + x0) * (cw / w)
    vs = (ys.astype(np.float64) + y0) * (ch / h)
    pts = np.stack([us, vs, np.ones_like(us)], axis=0)
    proj = H_px_to_m @ pts
    if np.any(np.abs(proj[2]) < 1e-9):
        return None
    xy = (proj[:2] / proj[2:3]).T
    cov = np.cov(xy.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[0] <= 1e-10 or math.sqrt(max(0.0, eigvals[1]) / eigvals[0]) < 1.18:
        return None
    short_vec = eigvecs[:, 0]
    cx, cy = float(xy[:, 0].mean()), float(xy[:, 1].mean())
    short_ang = math.degrees(math.atan2(float(short_vec[1]), float(short_vec[0])))
    pan_ang = math.degrees(math.atan2(cy, cx))
    yaw = ((short_ang - pan_ang + 90.0) % 180.0) - 90.0
    return float(np.clip(round(yaw, 1), -90.0, 90.0))


def estimate_placed_object_offset_mm(pre_place_bgr: np.ndarray, post_place_bgr: np.ndarray,
                                    zone_mark: SceneMarkModel, H_px_to_m: np.ndarray,
                                    pinhole: Any | None = None, *, object_height_m: float = 0.016,
                                    zone_half_size_mm: float = 32.0,
                                    calib_size: tuple[int, int] | None = None,
                                    zone_bounds_mm: tuple[tuple[float, float], tuple[float, float]] | None = None) -> dict[str, Any] | None:
    """Estimate base supports from the bright roof and the full changed silhouette.

    Both are projected onto the calibration plane. The camera-facing edges give
    the parallax ratio, so neither object height nor its dimensions are needed.
    """
    color = zone_mark.approx_color
    cutoff = _ZONE_SAT.get(color)
    if (cutoff is None or H_px_to_m is None or H_px_to_m.shape != (3, 3)
            or not np.all(np.isfinite(H_px_to_m))
            or zone_mark.table_xy_mm is None or pre_place_bgr.shape != post_place_bgr.shape
            or post_place_bgr.ndim != 3 or post_place_bgr.shape[2] != 3 or not post_place_bgr.size):
        return None
    h, w = post_place_bgr.shape[:2]
    cw, ch = calib_size or (w, h)

    def largest(mask):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        return labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]) if n > 1 else mask

    def plane_points(mask):
        y, x = np.nonzero(mask)
        p = np.c_[x * (cw / w), y * (ch / h), np.ones(len(x))] @ H_px_to_m.T
        p = p[np.isfinite(p[:, 2]) & (np.abs(p[:, 2]) > 1e-9)]
        out = p[:, :2] * 1000 / p[:, 2:]
        return out[np.all(np.isfinite(out), axis=1)]

    hue, sat, val = cv2.split(cv2.cvtColor(post_place_bgr, cv2.COLOR_BGR2HSV))
    changed = cv2.absdiff(pre_place_bgr, post_place_bgr).max(axis=2) >= 7
    pixels = _color_mask(hue, sat, val, color, 150) & changed & (val > 45)
    mask = largest(pixels & ((sat >= cutoff) | (val < 180)))
    whole = plane_points(mask)
    if len(whole) < 40:
        return None
    top = plane_points(largest(mask & (val >= 180)))
    hue, sat, val = cv2.split(cv2.cvtColor(pre_place_bgr, cv2.COLOR_BGR2HSV))
    flat = plane_points(largest(_color_mask(hue, sat, val, color, 150) & (sat < cutoff) & (val > 185)))
    zone = np.asarray(zone_mark.table_xy_mm, dtype=float)
    lo, hi = zone - zone_half_size_mm, zone + zone_half_size_mm
    zone_fit_ok = False
    if len(flat) >= 30:
        f_lo, f_hi = np.percentile(flat, [1, 99], axis=0)
        # Trim asymmetric contamination on the longer side of the square.
        widths = f_hi - f_lo
        side = float(min(widths))
        for j in range(2):
            if widths[j] > 1.12 * side:
                if (f_hi[j] + f_lo[j]) / 2 > np.median(flat[:, j]):
                    f_hi[j] = f_lo[j] + side
                else:
                    f_lo[j] = f_hi[j] - side
        fit_center = (f_lo + f_hi) / 2
        if (side >= 1.35 * zone_half_size_mm and float(max(f_hi - f_lo)) <= 2.4 * zone_half_size_mm
                and float(np.hypot(*(fit_center - zone))) <= 18.0):
            lo, hi = f_lo, f_hi
            zone = fit_center
            zone_fit_ok = True
    if not zone_fit_ok and zone_bounds_mm is not None:
        c_lo = np.asarray(zone_bounds_mm[0], dtype=float)
        c_hi = np.asarray(zone_bounds_mm[1], dtype=float)
        if c_lo.shape == (2,) and c_hi.shape == (2,) and np.all(np.isfinite(c_lo)) and np.all(np.isfinite(c_hi)) and np.all(c_hi > c_lo):
            lo, hi = c_lo, c_hi
            zone = (lo + hi) / 2
            zone_fit_ok = True

    phi = np.arange(36) * np.pi / 18
    axes = np.array([np.cos(phi), np.sin(phi)])
    full = (whole @ axes).max(axis=0)
    base = full
    reliable = False
    short_axis = None
    if len(top) >= 10:
        vals, vecs = np.linalg.eigh(np.cov(top.T))
        if vals[0] > 1e-9 and vals[1] >= 1.18**2 * vals[0]:
            short_axis = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
        if pinhole is not None:
            # H and the pinhole may use different table frames.
            try:
                cx, cy, _ = pinhole.centre_mm
                proj_px = pinhole.project([cx, cy, 0])
                eye_h = H_px_to_m @ [float(proj_px[0]), float(proj_px[1]), 1.]
            except Exception:
                eye_h = None
            if eye_h is not None and np.all(np.isfinite(eye_h)) and abs(eye_h[2]) > 1e-9:
                eye = eye_h[:2] * 1000 / eye_h[2]
                roof = (top @ axes).max(axis=0)
                camera = eye @ axes
                front = camera - roof > .55 * np.linalg.norm(eye - zone)
                if front.any():
                    ratio = float(np.median((full - roof)[front] / (camera - roof)[front]))
                    if math.isfinite(ratio):
                        base = np.minimum(full, full + np.clip(ratio, 0, .25) * (camera - full))
                        reliable = bool(zone_fit_ok)
    # Opposing support midpoints constrain the center along each direction.
    center = np.linalg.lstsq(axes[:, :18].T, (base[:18] - base[18:]) / 2, rcond=None)[0]
    signed = float(np.max(base[::9] - np.r_[hi, -lo]))
    if not (np.all(np.isfinite(center)) and math.isfinite(signed)):
        return None
    dx, dy = float(center[0] - zone[0]), float(center[1] - zone[1])
    y, x = np.nonzero(mask)
    return dict(detected=True, dx_mm=dx, dy_mm=dy, err_mm=math.hypot(dx, dy),
                overhang=signed > -1., signed_overhang_mm=signed, margin_reliable=reliable,
                grasp_world_axis_deg=short_axis,
                zone_bounds_mm=(tuple(map(float, lo)), tuple(map(float, hi))) if zone_fit_ok else None,
                obj_xy_mm=tuple(map(float, center)),
                obj_yx_norm=(float(y.mean()*1000/h), float(x.mean()*1000/w)), area_px=len(x))
