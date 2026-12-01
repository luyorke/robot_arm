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
    ) -> None:
        self.index = index
        self.name = name
        self.width = width
        self.height = height
        self.fps = fps
        self.use_mjpg = use_mjpg

        self._cap: cv2.VideoCapture | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: FramePacket | None = None
        self._frame_id = 0
        self._fps_count = 0
        self._fps_t0 = time.monotonic()
        self.measured_fps = 0.0

    def start(self) -> "LatestCamera":
        cap = _open_capture(self.index)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera '{self.name}' at index={self.index}")

        if self.use_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._stop.clear()
        self._fps_t0 = time.monotonic()
        self._fps_count = 0
        self._thread = threading.Thread(target=self._loop, name=f"cam-{self.name}", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        assert self._cap is not None
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            now_mono = time.monotonic()
            now_wall = time.time()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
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
                with urllib.request.urlopen(url, timeout=self.timeout_s) as resp:
                    data = resp.read()
                    frame_id = int(resp.headers.get("X-Frame-Id", "0"))
                    wall_time = float(resp.headers.get("X-Wall-Time", str(time.time())))
                    age_ms = float(resp.headers.get("X-Age-Ms", "0"))
                    self.measured_fps = float(resp.headers.get("X-Fps", "0"))
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Failed to decode JPEG from {url}")
                if age_ms / 1000.0 > max_age_s:
                    raise RuntimeError(
                        f"Bridge camera '{self.name}' frame is stale ({age_ms:.0f}ms > {max_age_s*1000:.0f}ms)."
                    )
                return FramePacket(
                    image=img,
                    timestamp=time.monotonic(),
                    wall_time=wall_time,
                    frame_id=frame_id,
                    camera_name=self.name,
                    capture_age_s=age_ms / 1000.0,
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
    ) -> None:
        self.bridge_url = bridge_url
        if bridge_url:
            self.front: LatestCamera | HttpCamera = HttpCamera(bridge_url, name="front")
            self.wrist: LatestCamera | HttpCamera = HttpCamera(bridge_url, name="wrist")
        else:
            if front_index is None or wrist_index is None:
                raise ValueError("Provide either bridge_url or both front_index and wrist_index.")
            self.front = LatestCamera(front_index, name="front", width=width, height=height, fps=fps)
            self.wrist = LatestCamera(wrist_index, name="wrist", width=width, height=height, fps=fps)

    def start(self) -> "DualCameraRig":
        self.front.start()
        self.wrist.start()
        return self

    def stop(self) -> None:
        self.front.stop()
        self.wrist.stop()

    def __enter__(self) -> "DualCameraRig":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    def read(self, camera: str, max_age_s: float = 2.0) -> FramePacket:
        if camera == "front":
            return self.front.read(max_age_s=max_age_s)
        if camera == "wrist":
            return self.wrist.read(max_age_s=max_age_s)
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


def serve_bridge(
    front_idx: int,
    wrist_idx: int,
    host: str = "127.0.0.1",
    port: int = 8765,
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    jpeg_quality: int = 92,
) -> None:
    """Serve raw clean frames from both cameras over localhost HTTP (for WSL2)."""
    rig = DualCameraRig(front_idx, wrist_idx, width=width, height=height, fps=fps).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: object) -> None:
            pass  # keep terminal clean

        def do_GET(self) -> None:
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
        f"Camera bridge listening on http://{host}:{port} "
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
    parser.add_argument("--front", type=int, default=2, help="Global/front camera index")
    parser.add_argument("--wrist", type=int, default=1, help="Wrist camera index")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()

    if args.scan:
        scan_cameras(args.width, args.height, args.fps, save_dir=Path("frames") if args.save else None)
    elif args.serve:
        serve_bridge(args.front, args.wrist, args.host, args.port, args.width, args.height, args.fps)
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
