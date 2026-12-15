# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "opencv-python-headless>=4.10",
#   "numpy>=2.0",
# ]
# ///
"""Dual RGB camera capture + optional localhost HTTP bridge for SO-ARM101 (Scheme 4A).

Why this single file supports both direct capture and HTTP bridge:
- On native Linux/Windows: opens USB cameras directly via V4L2/DSHOW in background threads.
- On Windows + WSL2: usbipd-win drops UVC isochronous packets (green/striped frames), so
  run `--serve` on Windows (native lossless 30 fps) and read via `--bridge http://127.0.0.1:8765`
  inside WSL2 (mirrored localhost, <1 ms latency) with the exact same `DualCameraRig` API.

CLI examples:
    # Scan cameras on current OS (Windows: `uv run cameras.py --scan --save`)
    uv run cameras.py --scan --save

    # Start lossless Windows camera bridge (run on Windows)
    uv run cameras.py --serve --front 1 --wrist 2 --port 8765

    # Verify bridge from WSL2
    ~/.venvs/robot_arm/bin/python cameras.py --test --bridge http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
import glob
import json
import platform
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FramePacket:
    image: np.ndarray  # BGR uint8, raw clean frame
    timestamp: float   # time.monotonic()
    wall_time: float   # time.time()
    frame_id: int
    camera_name: str
    capture_age_s: float = 0.0  # upstream capture age when fetched over HTTP bridge

    @property
    def age_s(self) -> float:
        return (time.monotonic() - self.timestamp) + self.capture_age_s


def _open_capture(index: int | str) -> cv2.VideoCapture:
    sys_name = platform.system()
    if sys_name == "Linux":
        return cv2.VideoCapture(index, cv2.CAP_V4L2)
    if sys_name == "Windows":
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        return cv2.VideoCapture(index, cv2.CAP_MSMF)
    return cv2.VideoCapture(index)


def _rotate_frame(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    deg = int(rotate_deg) % 360
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class LatestCamera:
    """Continuously reads a local USB camera in a daemon thread and serves the freshest frame."""

    def __init__(
        self,
        index: int | str,
        name: str = "cam",
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        use_mjpg: bool = True,
        rotate_deg: int = 0,
        exposure: float | None = None,
    ) -> None:
        self.index = index
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self.use_mjpg = use_mjpg
        self.rotate_deg = int(rotate_deg) % 360
        self.exposure = exposure

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FramePacket | None = None
        self._frame_id = 0
        self._fps_count = 0
        self._fps_t0 = time.monotonic()
        self.measured_fps = 0.0

    def _open_configured_cap(self) -> cv2.VideoCapture:
        cap = _open_capture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera '{self.name}' at index={self.index}")
        # On Windows CAP_DSHOW, setting WIDTH/HEIGHT after FOURCC resets FOURCC back to YUY2
        # (saturating shared USB 2.0 hubs). Always set size/fps first, then FOURCC=MJPG last.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        if self.use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        except Exception:
            pass
        if self.exposure is not None:
            try:
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                cap.set(cv2.CAP_PROP_EXPOSURE, float(self.exposure))
            except Exception:
                pass
        return cap

    def start(self) -> "LatestCamera":
        self._cap = self._open_configured_cap()
        self._stop.clear()
        self._fps_t0 = time.monotonic()
        self._fps_count = 0
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.name}", daemon=True)
        self._thread.start()
        return self

    def _reopen_cap(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        time.sleep(0.4)
        if self._stop.is_set():
            return
        try:
            self._cap = self._open_configured_cap()
            print(f"[cam-{self.name}] auto-reopened USB capture after stall/black-frame", flush=True)
        except Exception as e:
            print(f"[cam-{self.name}] auto-reopen failed: {e}", flush=True)

    def _loop(self) -> None:
        bad_streak = 0
        while not self._stop.is_set():
            if self._cap is None:
                self._reopen_cap()
                continue
            t_read0 = time.monotonic()
            ok, frame = self._cap.read()
            now_mono = time.monotonic()
            now_wall = time.time()
            read_dt = now_mono - t_read0
            is_black = bool(
                ok and frame is not None and float(frame.mean()) < 3.0 and float(frame.std()) < 8.0
            )
            if (not ok) or (frame is None) or is_black or (read_dt > 1.5):
                bad_streak += 1
                if bad_streak >= 10:
                    bad_streak = 0
                    self._reopen_cap()
                else:
                    time.sleep(0.05)
                continue
            bad_streak = 0
            if self.rotate_deg:
                frame = _rotate_frame(frame, self.rotate_deg)
            with self._lock:
                self._frame_id += 1
                self._latest = FramePacket(
                    image=frame,
                    timestamp=now_mono,
                    wall_time=now_wall,
                    frame_id=self._frame_id,
                    camera_name=self.name,
                )
            self._fps_count += 1
            dt = now_mono - self._fps_t0
            if dt >= 1.0:
                self.measured_fps = self._fps_count / dt
                self._fps_count = 0
                self._fps_t0 = now_mono

    def read(self, max_age_s: float = 2.0, wait_s: float = 3.0) -> FramePacket:
        """Return a copy of the latest raw clean frame; raises if missing or stale."""
        deadline = time.monotonic() + wait_s
        while True:
            with self._lock:
                pkt = self._latest
                if pkt is not None and pkt.age_s <= max_age_s:
                    return FramePacket(
                        image=pkt.image.copy(),
                        timestamp=pkt.timestamp,
                        wall_time=pkt.wall_time,
                        frame_id=pkt.frame_id,
                        camera_name=pkt.camera_name,
                    )
            if time.monotonic() >= deadline:
                if pkt is None:
                    raise RuntimeError(f"Camera '{self.name}' produced no frames within {wait_s:.1f}s.")
                raise RuntimeError(
                    f"Camera '{self.name}' frame is stale ({pkt.age_s:.2f}s > {max_age_s:.2f}s)."
                )
            time.sleep(0.02)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class HttpCamera:
    """Reads raw clean frames from the localhost camera bridge (`cameras.py --serve`)."""

    def __init__(self, base_url: str, name: str, timeout_s: float = 2.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.timeout_s = timeout_s
        self.measured_fps = 0.0

    def start(self) -> "HttpCamera":
        return self

    def stop(self) -> None:
        pass

    def read(self, max_age_s: float = 2.0, wait_s: float = 3.0) -> FramePacket:
        url = f"{self.base_url}/{self.name}.jpg"
        deadline = time.monotonic() + wait_s
        last_err: Exception | None = None
        while True:
            try:
                requested_at = time.monotonic()
                timeout = min(self.timeout_s, max(0.01, deadline - requested_at))
                with urllib.request.urlopen(url, timeout=timeout) as resp:
                    data = resp.read()
                    frame_id = int(resp.headers["X-Frame-Id"])
                    wall_time = float(resp.headers["X-Wall-Time"])
                    age_ms = float(resp.headers["X-Age-Ms"])
                    self.measured_fps = float(resp.headers.get("X-Fps", "0"))
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Failed to decode JPEG from {url}")
                received_at = time.monotonic()
                age_s = age_ms / 1000.0 + (received_at - requested_at)
                if not (0.0 <= age_ms and age_s <= max_age_s):
                    raise RuntimeError(
                        f"Bridge camera '{self.name}' returned an invalid or stale age ({age_s*1000:.0f}ms)."
                    )
                return FramePacket(
                    image=img,
                    timestamp=received_at,
                    wall_time=wall_time,
                    frame_id=frame_id,
                    camera_name=self.name,
                    capture_age_s=age_s,
                )
            except Exception as e:
                last_err = e
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Failed reading '{self.name}' from {url}: {last_err}") from e
                time.sleep(0.05)


class DualCameraRig:
    """Unified front (global) + wrist camera rig (local USB or localhost HTTP bridge)."""

    def __init__(
        self,
        front_index: int | str | None = None,
        wrist_index: int | str | None = None,
        bridge_url: str | None = None,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        front_rotate_deg: int = 0,
        wrist_rotate_deg: int = 0,
        front_exposure: float | None = None,
        wrist_exposure: float | None = None,
    ) -> None:
        self.bridge_url = bridge_url
        if bridge_url:
            self.front: LatestCamera | HttpCamera = HttpCamera(bridge_url, name="front")
            self.wrist: LatestCamera | HttpCamera = HttpCamera(bridge_url, name="wrist")
        else:
            if front_index is None or wrist_index is None:
                raise ValueError("Provide either bridge_url or both front_index and wrist_index.")
            self.front = LatestCamera(
                front_index,
                name="front",
                width=width,
                height=height,
                fps=fps,
                rotate_deg=front_rotate_deg,
                exposure=front_exposure,
            )
            self.wrist = LatestCamera(
                wrist_index,
                name="wrist",
                width=width,
                height=height,
                fps=fps,
                rotate_deg=wrist_rotate_deg,
                exposure=wrist_exposure,
            )

    def start(self) -> "DualCameraRig":
        self.front.start()
        try:
            self.wrist.start()
        except BaseException:
            self.front.stop()
            raise
        return self

    def stop(self) -> None:
        self.front.stop()
        self.wrist.stop()

    def __enter__(self) -> "DualCameraRig":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def read(self, camera: str, max_age_s: float = 2.0, wait_s: float = 3.0) -> FramePacket:
        if camera == "front":
            return self.front.read(max_age_s=max_age_s, wait_s=wait_s)
        if camera == "wrist":
            return self.wrist.read(max_age_s=max_age_s, wait_s=wait_s)
        raise ValueError(f"Unknown camera '{camera}', expected 'front' or 'wrist'.")


def overlay_pixel_grid(img: np.ndarray, step: int = 50) -> np.ndarray:
    """Return a copy of img with a yellow pixel coordinate grid (never mutates raw frame)."""
    out = img.copy()
    h, w = out.shape[:2]
    for gx in range(step, w, step):
        cv2.line(out, (gx, 0), (gx, h), (0, 255, 255), 1)
        cv2.putText(out, str(gx), (gx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for gy in range(step, h, step):
        cv2.line(out, (0, gy), (w, gy), (0, 255, 255), 1)
        cv2.putText(out, str(gy), (2, gy - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return out


def zoom_crop_with_grid(img: np.ndarray, x: float, y: float, half: int = 80, scale: int = 3) -> np.ndarray:
    """Return a 3x zoomed crop around pixel (x, y) with 10px original-coordinate grid lines."""
    h, w = img.shape[:2]
    x0 = int(max(0, min(w - 2 * half, x - half)))
    y0 = int(max(0, min(h - 2 * half, y - half)))
    crop = cv2.resize(
        img[y0 : y0 + 2 * half, x0 : x0 + 2 * half],
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    ch, cw = crop.shape[:2]
    for gx in range(int(np.ceil(x0 / 10) * 10), x0 + 2 * half + 1, 10):
        px = int((gx - x0) * scale)
        if 0 <= px < cw:
            cv2.line(crop, (px, 0), (px, ch), (0, 255, 255), 1)
            cv2.putText(crop, str(gx), (px + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for gy in range(int(np.ceil(y0 / 10) * 10), y0 + 2 * half + 1, 10):
        py = int((gy - y0) * scale)
        if 0 <= py < ch:
            cv2.line(crop, (0, py), (cw, py), (0, 255, 255), 1)
            cv2.putText(crop, str(gy), (2, py - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return crop


def overlay_wrist_target(
    img: np.ndarray,
    jaw_target_px: tuple[float, float] | list[float],
    jaw_mask_y_frac: float | None = None,
) -> np.ndarray:
    """Draw calibrated jaw-capture crosshair on a copy of a wrist frame (never mutates raw)."""
    out = img.copy()
    h, w = out.shape[:2]
    tx, ty = int(round(float(jaw_target_px[0]))), int(round(float(jaw_target_px[1])))
    cv2.circle(out, (tx, ty), 16, (0, 0, 0), 3)
    cv2.circle(out, (tx, ty), 16, (0, 230, 0), 2)
    cv2.drawMarker(out, (tx, ty), (0, 255, 0), cv2.MARKER_CROSS, 28, 2)
    label = f"JAW TARGET ({tx},{ty})"
    lx = min(max(8, tx + 14), max(8, w - 185))
    ly = max(20, ty - 14)
    cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
    cv2.putText(out, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if jaw_mask_y_frac is not None and 0.2 < float(jaw_mask_y_frac) < 0.98:
        my = int(round(h * float(jaw_mask_y_frac)))
        for x0 in range(0, w, 16):
            cv2.line(out, (x0, my), (min(w, x0 + 8), my), (0, 180, 255), 1)
        cv2.putText(out, "jaw region below", (8, max(16, my - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1)
    return out


def _load_local_cam_config() -> dict:
    cfg_path = Path(__file__).resolve().parent / "config.json"
    if cfg_path.exists():
        try:
            return json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_local_cam_indices(
    front_idx: int,
    wrist_idx: int,
    *,
    front_rotate_deg: int | None = None,
    wrist_rotate_deg: int | None = None,
    front_exposure: float | None = None,
    wrist_exposure: float | None = None,
) -> None:
    cfg_path = Path(__file__).resolve().parent / "config.json"
    cfg = _load_local_cam_config()
    cfg["front_camera_index"] = int(front_idx)
    cfg["wrist_camera_index"] = int(wrist_idx)
    if front_rotate_deg is not None:
        cfg["front_rotate_deg"] = int(front_rotate_deg) % 360
    if wrist_rotate_deg is not None:
        cfg["wrist_rotate_deg"] = int(wrist_rotate_deg) % 360
    if front_exposure is not None:
        cfg["front_exposure"] = float(front_exposure)
    if wrist_exposure is not None:
        cfg["wrist_exposure"] = float(wrist_exposure)
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _linux_device_name(idx: int) -> str:
    name_file = Path(f"/sys/class/video4linux/video{idx}/name")
    if name_file.exists():
        return name_file.read_text(encoding="utf-8", errors="ignore").strip()
    return "unknown"


def scan_cameras(
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    save_dir: Path | None = None,
) -> list[int]:
    """Probe available video capture indices and optionally save sample frames."""
    if platform.system() == "Linux":
        devs = sorted(glob.glob("/dev/video*"), key=lambda p: int(p.replace("/dev/video", "")))
        indices = [int(p.replace("/dev/video", "")) for p in devs]
    else:
        indices = list(range(6))

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    found: list[int] = []
    for idx in indices:
        cap = _open_capture(idx)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        frame = None
        ok = False
        for _ in range(5):  # warm up auto-exposure
            ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            h, w = frame.shape[:2]
            label = _linux_device_name(idx) if platform.system() == "Linux" else f"index {idx}"
            extra = ""
            if save_dir is not None:
                out_path = save_dir / f"scan_idx{idx}.jpg"
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                extra = f"  saved={out_path}"
            print(f"[OK] index={idx}  size={w}x{h}  name={label}{extra}", flush=True)
            found.append(idx)
    if not found:
        print("No working cameras found.", flush=True)
    return found


ARUCO_INNER_CORNER_IDX = {0: 2, 1: 3, 2: 0, 3: 1}


def annotate_aruco_live(img_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """Overlay live ArUco P0..P3 corners, center V, and status badge on a copy of img_bgr."""
    vis = img_bgr.copy()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)
    corners, ids, _ = detector.detectMarkers(gray)
    pts: dict[int, tuple[float, float]] = {}
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(vis, corners, ids)
        for c, mid_val in zip(corners, ids.ravel()):
            mid = int(mid_val)
            if mid in ARUCO_INNER_CORNER_IDX:
                pt = c[0][ARUCO_INNER_CORNER_IDX[mid]]
                pts[mid] = (float(pt[0]), float(pt[1]))
                px, py = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(vis, (px, py), 7, (0, 220, 0), 2)
                cv2.putText(vis, f"P{mid}", (px + 8, max(18, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
                cv2.putText(vis, f"P{mid}", (px + 8, max(18, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    if all(k in pts for k in (0, 1, 2, 3)):
        l1 = np.cross([pts[0][0], pts[0][1], 1.0], [pts[2][0], pts[2][1], 1.0])
        l2 = np.cross([pts[1][0], pts[1][1], 1.0], [pts[3][0], pts[3][1], 1.0])
        v = np.cross(l1, l2)
        if abs(v[2]) > 1e-6:
            vx, vy = int(round(v[0] / v[2])), int(round(v[1] / v[2]))
            cv2.drawMarker(vis, (vx, vy), (255, 140, 0), cv2.MARKER_TILTED_CROSS, 16, 2)
            cv2.putText(vis, "V", (vx + 8, vy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 140, 0), 2)
    badge = f"ArUco: {len(pts)}/4 {'READY' if len(pts) == 4 else '(adjust mat/cam)'}"
    color = (0, 200, 0) if len(pts) == 4 else (0, 165, 255)
    cv2.rectangle(vis, (8, 8), (330, 36), (20, 20, 20), -1)
    cv2.putText(vis, badge, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
    return vis, len(pts)


_PREVIEW_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>SO-ARM101 实时双摄预览</title>
<style>
  body { margin: 16px; background: #11161c; color: #e6edf3; font-family: system-ui, sans-serif; }
  h2 { margin: 0 0 12px; font-size: 18px; }
  .row { display: flex; flex-wrap: wrap; gap: 16px; align-items: flex-start; }
  .card { background: #1b222c; border: 1px solid #303a46; border-radius: 10px; padding: 12px; }
  .card h3 { margin: 0 0 8px; font-size: 14px; color: #9fb3c8; }
  img { display: block; width: 640px; max-width: 100%; border-radius: 6px; background: #000; }
  .tip { margin-top: 10px; font-size: 13px; color: #8b9bb0; }
</style></head><body>
  <h2>SO-ARM101 实时双摄校准预览（全局 + 腕部）</h2>
  <div class="row">
    <div class="card">
      <h3>全局俯视（实时 ArUco P0-P3 识别）</h3>
      <img src="/stream/front_aruco" />
    </div>
    <div class="card">
      <h3>腕部相机（原始实时画面）</h3>
      <img src="/stream/wrist" />
    </div>
  </div>
  <div class="tip">调整全局摄像头和 A4 标定垫，直到左上角显示绿色 <b>ArUco: 4/4 READY</b>，且工作区居于机械臂正前方即可。</div>
</body></html>""".encode("utf-8")


def serve_bridge(
    front_idx: int,
    wrist_idx: int,
    host: str = "127.0.0.1",
    port: int = 8765,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    jpeg_quality: int = 92,
    front_rotate_deg: int = 0,
    wrist_rotate_deg: int = 0,
    front_exposure: float | None = None,
    wrist_exposure: float | None = None,
) -> None:
    """Serve raw clean frames + live MJPEG calibration preview over localhost HTTP."""
    rig = DualCameraRig(
        front_idx,
        wrist_idx,
        width=width,
        height=height,
        fps=fps,
        front_rotate_deg=front_rotate_deg,
        wrist_rotate_deg=wrist_rotate_deg,
        front_exposure=front_exposure,
        wrist_exposure=wrist_exposure,
    ).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass  # keep terminal clean

        def _stream_mjpeg(self, cam_name: str, overlay_aruco: bool = False) -> None:
            cam = rig.front if cam_name == "front" else rig.wrist
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                cfg_cache: dict = {}
                cfg_t0 = 0.0
                while True:
                    pkt = cam.read(max_age_s=2.0, wait_s=1.0)
                    if overlay_aruco:
                        img = annotate_aruco_live(pkt.image)[0]
                    elif cam_name == "wrist":
                        now = time.monotonic()
                        if now - cfg_t0 > 2.0:
                            cfg_cache = _load_local_cam_config()
                            cfg_t0 = now
                        jt = cfg_cache.get("jaw_target_px")
                        img = (
                            overlay_wrist_target(pkt.image, jt, cfg_cache.get("wrist_jaw_mask_y_frac"))
                            if jt and len(jt) == 2
                            else pkt.image
                        )
                    else:
                        img = pkt.image
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        continue
                    data = buf.tobytes()
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(data)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + data + b"\r\n")
                    self.wfile.flush()
                    time.sleep(0.05)  # ~20 fps smooth browser preview
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:
            if self.path in ("/", "/preview"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(_PREVIEW_HTML)))
                self.end_headers()
                self.wfile.write(_PREVIEW_HTML)
                return
            if self.path == "/stream/front_aruco":
                self._stream_mjpeg("front", overlay_aruco=True)
                return
            if self.path == "/stream/front":
                self._stream_mjpeg("front", overlay_aruco=False)
                return
            if self.path == "/stream/wrist":
                self._stream_mjpeg("wrist", overlay_aruco=False)
                return
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
                return
            if self.path == "/status":
                info = {}
                for name, cam in (("front", rig.front), ("wrist", rig.wrist)):
                    try:
                        pkt = cam.read(max_age_s=2.0, wait_s=0.5)
                        info[name] = {
                            "ok": True,
                            "size": [pkt.image.shape[1], pkt.image.shape[0]],
                            "fps": round(cam.measured_fps, 1),
                            "age_ms": round(pkt.age_s * 1000, 1),
                            "frame_id": pkt.frame_id,
                        }
                    except Exception as e:
                        info[name] = {"ok": False, "error": str(e)}
                payload = json.dumps(info).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if self.path in ("/front.jpg", "/wrist.jpg"):
                name = "front" if self.path == "/front.jpg" else "wrist"
                cam = rig.front if name == "front" else rig.wrist
                try:
                    pkt = cam.read(max_age_s=2.0, wait_s=1.0)
                    ok, buf = cv2.imencode(".jpg", pkt.image, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                    if not ok:
                        raise RuntimeError("JPEG encode failed")
                    data = buf.tobytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.send_header("X-Frame-Id", str(pkt.frame_id))
                    self.send_header("X-Wall-Time", f"{pkt.wall_time:.6f}")
                    self.send_header("X-Age-Ms", f"{pkt.age_s * 1000:.1f}")
                    self.send_header("X-Fps", f"{cam.measured_fps:.1f}")
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as e:
                    msg = str(e).encode("utf-8")
                    self.send_response(503)
                    self.send_header("Content-Type", "text/plain")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    print(
        f"Camera bridge listening on http://{host}:{port}  |  Live preview: http://{host}:{port}/preview "
        f"(front=idx {front_idx}, wrist=idx {wrist_idx}, {width}x{height}@{fps}fps)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        rig.stop()


def test_dual_stream(
    front_idx: int | None,
    wrist_idx: int | None,
    bridge_url: str | None,
    duration_s: float = 2.0,
    out_dir: Path = Path("frames"),
    width: int = 640,
    height: int = 480,
    fps: int = 30,
) -> None:
    """Simultaneously stream both cameras, verify FPS/freshness, and save sample JPEGs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with DualCameraRig(
        front_index=front_idx,
        wrist_index=wrist_idx,
        bridge_url=bridge_url,
        width=width,
        height=height,
        fps=fps,
    ) as rig:
        t0 = time.monotonic()
        while time.monotonic() - t0 < duration_s:
            rig.read("front")
            rig.read("wrist")
            time.sleep(0.1)
        f_pkt = rig.read("front")
        w_pkt = rig.read("wrist")
        f_path = out_dir / "front_test.jpg"
        w_path = out_dir / "wrist_test.jpg"
        cv2.imwrite(str(f_path), f_pkt.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(w_path), w_pkt.image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(
            f"front: {f_pkt.image.shape[1]}x{f_pkt.image.shape[0]} "
            f"fps~{rig.front.measured_fps:.1f} age={f_pkt.age_s*1000:.0f}ms -> {f_path}"
        )
        print(
            f"wrist: {w_pkt.image.shape[1]}x{w_pkt.image.shape[0]} "
            f"fps~{rig.wrist.measured_fps:.1f} age={w_pkt.age_s*1000:.0f}ms -> {w_path}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="SO-ARM101 dual camera utility & localhost bridge")
    parser.add_argument("--scan", action="store_true", help="Scan available video indices")
    parser.add_argument("--save", action="store_true", help="With --scan, save frames/scan_idxN.jpg")
    parser.add_argument("--serve", action="store_true", help="Start localhost HTTP camera bridge")
    parser.add_argument("--test", action="store_true", help="Test dual capture and save snapshots")
    parser.add_argument("--bridge", type=str, default=None, help="Bridge URL, e.g. http://127.0.0.1:8765")
    cfg = _load_local_cam_config()
    default_front = int(cfg.get("front_camera_index", 1))
    default_wrist = int(cfg.get("wrist_camera_index", 2))
    default_frot = int(cfg.get("front_rotate_deg", 0))
    default_wrot = int(cfg.get("wrist_rotate_deg", 0))
    default_fexp = cfg.get("front_exposure", None)
    default_wexp = cfg.get("wrist_exposure", None)
    parser.add_argument("--front", type=int, default=default_front, help=f"Global/front camera index (default {default_front})")
    parser.add_argument("--wrist", type=int, default=default_wrist, help=f"Wrist camera index (default {default_wrist})")
    parser.add_argument("--front-rotate", type=int, choices=[0, 90, 180, 270], default=default_frot, help="Clockwise rotation for front camera")
    parser.add_argument("--wrist-rotate", type=int, choices=[0, 90, 180, 270], default=default_wrot, help="Clockwise rotation for wrist camera")
    parser.add_argument("--front-exposure", type=float, default=default_fexp, help="Optional manual DSHOW exposure for front cam (e.g. -7)")
    parser.add_argument("--wrist-exposure", type=float, default=default_wexp, help="Optional manual DSHOW exposure for wrist cam")
    parser.add_argument("--save-indices", action="store_true", help="Persist camera indices/rotation/exposure into config.json")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()

    if args.save_indices:
        _save_local_cam_indices(
            args.front,
            args.wrist,
            front_rotate_deg=args.front_rotate,
            wrist_rotate_deg=args.wrist_rotate,
            front_exposure=args.front_exposure,
            wrist_exposure=args.wrist_exposure,
        )
        print(
            f"Saved camera config to config.json: front={args.front} (rot={args.front_rotate}, exp={args.front_exposure}), "
            f"wrist={args.wrist} (rot={args.wrist_rotate}, exp={args.wrist_exposure})"
        )

    if args.scan:
        scan_cameras(args.width, args.height, args.fps, save_dir=Path("frames") if args.save else None)
    elif args.serve:
        serve_bridge(
            args.front,
            args.wrist,
            args.host,
            args.port,
            args.width,
            args.height,
            args.fps,
            front_rotate_deg=args.front_rotate,
            wrist_rotate_deg=args.wrist_rotate,
            front_exposure=args.front_exposure,
            wrist_exposure=args.wrist_exposure,
        )
    elif args.test:
        test_dual_stream(
            None if args.bridge else args.front,
            None if args.bridge else args.wrist,
            bridge_url=args.bridge,
            duration_s=args.duration,
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
