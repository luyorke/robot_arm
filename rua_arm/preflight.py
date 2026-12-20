"""Read-only host check and optional MuJoCo RGB smoke test; never connects hardware.

Run with the existing WSL robot_arm interpreter. No network, API calls, dependency
installation or model download. JSON records are resource checks, not task scores.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tarfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

BUNDLE_ARCHIVE_ROOT = "robot_arm"
BUNDLE_EXPLICIT_FILES = (
    "rua_arm/__init__.py",
    "rua_arm/protocol.py",
    "rua_arm/runtime.py",
    "rua_arm/perception.py",
    "rua_arm/sorting_env.py",
    "rua_arm/sorting_suite.json",
    "rua_arm/agent_loop.py",
    "rua_arm/preflight.py",
    "rua_arm/test_rua.py",
    "sim_env.py",
    "kinematics.py",
    "visual_prompt_bridge.py",
    "eval_sim_policy.py",
    "assets/so101_new_calib.urdf",
)
BUNDLE_MJCF_DIR = "assets/so101_mjcf"
BUNDLE_ACT_MODEL_DIR = "logs/act_so101_vprompt_v3/pretrained_model"
_ALLOWED_ACT_POLICY_CONFIG = f"{BUNDLE_ACT_MODEL_DIR}/config.json"
_FORBIDDEN_CONFIG_KEYS = frozenset(
    {"port", "follower_port", "front_cam", "wrist_cam", "api_key", "gemini_api_key", "wrist_align_shift_320"}
)


def host_report() -> dict:
    packages = {}
    for name in ("mujoco", "numpy", "opencv-python", "torch", "google-genai", "lerobot"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    memory = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
        for name in ("MemTotal", "MemAvailable", "SwapTotal"):
            memory[name + "_GiB"] = round(int(values[name].split()[0]) / 1024**2, 3)
    return {
        "kind": "resource_preflight_not_task_evaluation",
        "model_loop": "not_implemented",
        "simulation": {"result": "NOT_RUN", "task_success": None},
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "libc": list(platform.libc_ver()),
        "cpu_threads": os.cpu_count(),
        "memory": memory,
        "workspace_free_GiB": round(shutil.disk_usage(ROOT).free / 1024**3, 3),
        "packages": packages,
        "build_tools_present": {name: shutil.which(name) is not None for name in
                                ("cargo", "rustc", "uv", "clang-21", "protoc", "docker")},
        "assets_present": {
            "urdf": (ROOT / "assets/so101_new_calib.urdf").is_file(),
            "mjcf": (ROOT / "assets/so101_mjcf/so101.xml").is_file(),
        },
        "cloud_gpu": "not_checked",
        "gemini_quota": "not_checked",
    }


def simulation_probe(output: Path | None) -> dict:
    # Read state explicitly: get_obs() also contains evaluator-only object truth.
    sys.path.insert(0, str(ROOT))
    import cv2
    import numpy as np
    from sim_env import SO101SimEnv

    start = time.perf_counter()
    result = {"backend": "mujoco", "task_success": None, "cameras": {}}
    with SO101SimEnv(width=320, height=240, control_hz=20, seed=1000) as env:
        joints = env.get_perceived_joint_deg()
        if not all(np.isfinite(value) for value in joints.values()):
            raise ValueError("Nonfinite measured joint state")
        # Hold only the simulated starting position. No real arm imports/connections.
        env.step_joints(joints, steps=10)
        measured = env.get_perceived_joint_deg()
        if not all(np.isfinite(value) for value in measured.values()):
            raise ValueError("Nonfinite state after simulation steps")
        result["measured_joint_deg"] = measured
        for camera in ("front", "wrist"):
            begin = time.perf_counter()
            frame = env.render_camera(camera)
            if frame.shape != (240, 320, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Unexpected {camera} image format")
            if np.ptp(frame) == 0:
                raise ValueError(f"Uniform {camera} image")
            result["cameras"][camera] = {
                "shape": list(frame.shape),
                "render_ms": round((time.perf_counter() - begin) * 1000, 2),
                "pixel_std": round(float(frame.std()), 3),
            }
            if output is not None and not cv2.imwrite(str(output / f"{camera}.jpg"), frame):
                raise OSError(f"Could not save {camera} snapshot")
    result["elapsed_s"] = round(time.perf_counter() - start, 3)
    result["planned_model_input_fields"] = ["front_rgb", "wrist_rgb", "measured_joint_deg"]
    result["result"] = "PASS: physics stepping and two RGB cameras only"
    return result


def _should_skip_tree_file(path: Path) -> bool:
    name = path.name
    if name in (".DS_Store", "train_config.json") or name.endswith((".pyc", ".pyo")):
        return True
    return "__pycache__" in path.parts


def _find_forbidden_keys_recursive(obj: Any, prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            path = f"{prefix}.{k}" if prefix else str(k)
            if kl in _FORBIDDEN_CONFIG_KEYS:
                hits.append(path)
            hits.extend(_find_forbidden_keys_recursive(v, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_forbidden_keys_recursive(item, f"{prefix}[{idx}]"))
    return hits


def _assert_bundle_member_safe(rel_posix: str, src_path: Path, *, include_act: bool) -> None:
    if rel_posix.startswith("/") or ".." in rel_posix.split("/"):
        raise RuntimeError(f"Security violation: unsafe archive path {rel_posix!r}")
    parts = rel_posix.split("/")
    filename = parts[-1]
    if "__pycache__" in parts or filename in (".DS_Store", "train_config.json") or filename.endswith((".pyc", ".pyo")):
        raise RuntimeError(f"Security violation: cache/training metadata file not allowed in bundle: {rel_posix}")
    if any(p == ".env" or p.startswith(".env.") for p in parts) or rel_posix.endswith(".env"):
        raise RuntimeError(f"Security violation: secret .env file not allowed in bundle: {rel_posix}")
    for forbidden_prefix in ("frames/", "datasets/", "logs/rua_arm/"):
        if rel_posix.startswith(forbidden_prefix):
            raise RuntimeError(f"Security violation: forbidden directory in bundle: {rel_posix}")
    if filename == "config.json":
        if include_act and rel_posix == _ALLOWED_ACT_POLICY_CONFIG:
            # LeRobot ACTPolicy.from_pretrained() requires pretrained_model/config.json (model architecture only).
            data = json.loads(src_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or data.get("type") != "act":
                raise RuntimeError(f"Security violation: unexpected ACT config.json payload at {rel_posix}")
            bad_keys = _find_forbidden_keys_recursive(data)
            if bad_keys:
                raise RuntimeError(f"Security violation: local hardware/secret keys {sorted(bad_keys)} in {rel_posix}")
        else:
            raise RuntimeError(f"Security violation: local config.json not allowed in bundle: {rel_posix}")
    elif include_act and rel_posix.startswith(f"{BUNDLE_ACT_MODEL_DIR}/") and filename.endswith(".json"):
        data = json.loads(src_path.read_text(encoding="utf-8"))
        bad_keys = _find_forbidden_keys_recursive(data)
        if bad_keys:
            raise RuntimeError(f"Security violation: local hardware/secret keys {sorted(bad_keys)} in {rel_posix}")


def _collect_colab_bundle_entries(*, include_act: bool = False) -> list[tuple[str, Path]]:
    entries: dict[str, Path] = {}

    for rel in BUNDLE_EXPLICIT_FILES:
        src = ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Required bundle file not found: {src}")
        _assert_bundle_member_safe(rel, src, include_act=include_act)
        entries[rel] = src

    mjcf_root = ROOT / BUNDLE_MJCF_DIR
    if not mjcf_root.is_dir():
        raise FileNotFoundError(f"Required MJCF assets directory not found: {mjcf_root}")
    mjcf_files = sorted(p for p in mjcf_root.rglob("*") if p.is_file() and not _should_skip_tree_file(p))
    if not mjcf_files:
        raise FileNotFoundError(f"MJCF assets directory contains no files: {mjcf_root}")
    for src in mjcf_files:
        rel = src.relative_to(ROOT).as_posix()
        _assert_bundle_member_safe(rel, src, include_act=include_act)
        entries[rel] = src

    if include_act:
        act_root = ROOT / BUNDLE_ACT_MODEL_DIR
        if not act_root.is_dir():
            raise FileNotFoundError(
                f"ACT v3 pretrained model directory not found: {act_root}. "
                "Re-run without --include-act for geometric_only, or restore logs/act_so101_vprompt_v3/pretrained_model/."
            )
        act_files = sorted(p for p in act_root.rglob("*") if p.is_file() and not _should_skip_tree_file(p))
        if not act_files:
            raise FileNotFoundError(f"ACT v3 pretrained model directory is empty: {act_root}")
        for src in act_files:
            rel = src.relative_to(ROOT).as_posix()
            _assert_bundle_member_safe(rel, src, include_act=include_act)
            entries[rel] = src

    ordered = [(f"{BUNDLE_ARCHIVE_ROOT}/{rel}", entries[rel]) for rel in sorted(entries)]

    # Final pre-write security assertion over every archive member path.
    for arcname, _ in ordered:
        base = arcname.rsplit("/", 1)[-1]
        assert not arcname.endswith(".env") and base != ".env", f"Forbidden .env member in bundle: {arcname}"
        if not include_act:
            assert base != "config.json" and not arcname.endswith("/config.json"), (
                f"Forbidden config.json member in bundle: {arcname}"
            )
        elif base == "config.json":
            assert arcname == f"{BUNDLE_ARCHIVE_ROOT}/{_ALLOWED_ACT_POLICY_CONFIG}", (
                f"Forbidden config.json member in bundle: {arcname}"
            )
        assert "__pycache__" not in arcname.split("/"), f"Forbidden __pycache__ member in bundle: {arcname}"
        assert not arcname.endswith((".pyc", ".pyo")), f"Forbidden bytecode member in bundle: {arcname}"

    return ordered


def _deterministic_tarinfo(tarinfo: tarfile.TarInfo) -> tarfile.TarInfo:
    tarinfo.uid = 0
    tarinfo.gid = 0
    tarinfo.uname = ""
    tarinfo.gname = ""
    tarinfo.mtime = 0
    tarinfo.mode = 0o644
    return tarinfo


def pack_colab_bundle(output_path: Path, *, include_act: bool = False) -> dict:
    """Create a reproducible, allowlist-only .tar.gz bundle for Colab Pro RUA evaluation."""
    dest = Path(output_path).expanduser().resolve()
    entries = _collect_colab_bundle_entries(include_act=include_act)
    for _, src in entries:
        if src.resolve() == dest:
            raise ValueError(f"Output path cannot overwrite source file: {dest}")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        with tmp_path.open("wb") as raw_fp:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fp, mtime=0) as gz_fp:
                with tarfile.open(fileobj=gz_fp, mode="w", format=tarfile.PAX_FORMAT) as tar:
                    for arcname, src in entries:
                        tar.add(src, arcname=arcname, recursive=False, filter=_deterministic_tarinfo)

        hasher = hashlib.sha256()
        with tmp_path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                hasher.update(chunk)
        size_bytes = tmp_path.stat().st_size
        digest = hasher.hexdigest()
        os.replace(tmp_path, dest)
        sha_path = dest.with_name(dest.name + ".sha256")
        sha_path.write_text(f"{digest}  {dest.name}\n", encoding="utf-8")
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "output_path": str(dest),
        "sha256_path": str(sha_path),
        "include_act": bool(include_act),
        "file_count": len(entries),
        "size_mib": round(size_bytes / (1024 * 1024), 3),
        "sha256": digest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="store_true", help="Run local MuJoCo RGB smoke test")
    parser.add_argument("--output", type=Path, help="Optional directory for JSON and simulated snapshots")
    parser.add_argument(
        "--pack-colab-bundle",
        type=Path,
        metavar="OUTPUT_TAR_GZ",
        help="Pack an allowlist-only reproducible .tar.gz bundle for Colab Pro",
    )
    parser.add_argument(
        "--include-act",
        action="store_true",
        help="Include logs/act_so101_vprompt_v3/pretrained_model/** in --pack-colab-bundle",
    )
    args = parser.parse_args()
    if args.include_act and args.pack_colab_bundle is None:
        parser.error("--include-act requires --pack-colab-bundle")
    if args.pack_colab_bundle is not None:
        summary = pack_colab_bundle(args.pack_colab_bundle, include_act=args.include_act)
        print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    output = args.output.resolve() if args.output else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
    report = host_report()
    exit_code = 0
    if args.sim:
        os.environ.setdefault("MUJOCO_GL", "egl")
        try:
            report["simulation"] = simulation_probe(output)
        except Exception as error:
            report["simulation"] = {"result": "FAIL", "error_type": type(error).__name__,
                                    "error": str(error), "task_success": None}
            exit_code = 1
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(encoded)
    if output is not None:
        (output / "preflight.json").write_text(encoded + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
