"""MuJoCo color-sorting tabletop environment, frozen scene suite, and physical evaluator.

Subclasses `sim_env.SO101SimEnv` without modifying `sim_env.py`:
- Attaches three flat non-colliding color target zones (`red_zone`, `green_zone`, `blue_zone`)
  directly to `table_body` so they track optional `table_tilt_deg` rigidly.
- Parks `place_pad` below the table so only the three color zones appear visually.
- Uses ONLY existing `OBJECT_CATALOG` items (`red_cube`, `green_block`, `blue_cylinder`).
- Evaluates sorting strictly from MuJoCo physical state: full 3D-projected footprint inside
  the assigned zone polygon, zero arm/gripper contact, non-airborne table clearance, and
  sustained linear/angular velocity stability over `STABILITY_DURATION_S = 0.5 s`.
- Generates and SHA-256-verifies the frozen `rua_arm/sorting_suite.json` (`dev` 100 scenes
  seeds 3000..3099; `eval` 100 scenes seeds 4000..4099).

CLI usage (WSL2):
    MUJOCO_GL=egl ~/.venvs/robot_arm/bin/python rua_arm/sorting_env.py
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kinematics import ARM_JOINTS, SO101Kinematics
from sim_env import (
    ALL_OBJECTS_CATALOG,
    DEFAULT_HOME_DEG,
    MAT_CENTER_XY,
    MJCF_PATH,
    PerturbationConfig,
    SO101SimEnv,
    _euler_xyz_to_quat,
    _lookat_xyaxes,
    gripper_pct_to_rad,
)

# ---------------------------------------------------------------------------
# Frozen Sorting Geometry, Catalog Mapping & Acceptance Thresholds
# ---------------------------------------------------------------------------

SORTING_OBJECT_COLORS: dict[str, str] = {
    "red_cube": "red",
    "green_block": "green",
    "blue_cylinder": "blue",
}

COLOR_TO_ZONE: dict[str, str] = {
    "red": "red_zone",
    "green": "green_zone",
    "blue": "blue_zone",
}


def _rect_polygon_xy(cx: float, cy: float, hx: float, hy: float) -> list[list[float]]:
    return [
        [round(cx - hx, 6), round(cy - hy, 6)],
        [round(cx + hx, 6), round(cy - hy, 6)],
        [round(cx + hx, 6), round(cy + hy, 6)],
        [round(cx - hx, 6), round(cy + hy, 6)],
    ]


SORTING_ZONES: dict[str, dict[str, Any]] = {
    "red_zone": {
        "color": "red",
        "center_xy": (0.175, 0.105),
        "half_extents_xy": (0.032, 0.032),
        "polygon_xy": _rect_polygon_xy(0.175, 0.105, 0.032, 0.032),
        "rgba": (0.86, 0.22, 0.20, 0.92),
    },
    "green_zone": {
        "color": "green",
        "center_xy": (0.175, 0.000),
        "half_extents_xy": (0.032, 0.032),
        "polygon_xy": _rect_polygon_xy(0.175, 0.000, 0.032, 0.032),
        "rgba": (0.20, 0.68, 0.30, 0.92),
    },
    "blue_zone": {
        "color": "blue",
        "center_xy": (0.175, -0.105),
        "half_extents_xy": (0.032, 0.032),
        "polygon_xy": _rect_polygon_xy(0.175, -0.105, 0.032, 0.032),
        "rgba": (0.20, 0.44, 0.88, 0.92),
    },
}

SPAWN_BOUNDS: dict[str, tuple[float, float]] = {
    "x": (0.232, 0.258),
    "y": (-0.066, 0.066),
}
MIN_SPAWN_SPACING_M = 0.056

STABILITY_LINEAR_MPS = 0.01
STABILITY_ANGULAR_RADPS = 0.1
STABILITY_DURATION_S = 0.5
AIRBORNE_MAX_CLEARANCE_M = 0.015

DEFAULT_SORTING_SUITE_PATH = Path(__file__).resolve().parent / "sorting_suite.json"

_IK_LIMITS: list[tuple[float, float]] = [
    (-105.0, 105.0),
    (-95.0, 95.0),
    (-92.0, 92.0),
    (-92.0, 92.0),
    (-95.0, 95.0),
]

_PLACE_PAD_PARKED_POS = np.array([0.24, 0.115, -1.0], dtype=float)

# Pure natural-language task instructions (never mention internal catalog keys)
_SORTING_TASK_TEMPLATES: dict[tuple[str, ...], str] = {
    ("blue", "red"): (
        "Sort all colored blocks and cylinders on the table into their matching colored target zones "
        "(red to the red zone, blue to the blue zone), release each object cleanly, and move the arm away."
    ),
    ("blue", "green"): (
        "Sort all colored blocks and cylinders on the table into their matching colored target zones "
        "(green to the green zone, blue to the blue zone), release each object cleanly, and move the arm away."
    ),
    ("blue", "green", "red"): (
        "Sort all colored blocks and cylinders on the table into their matching colored target zones "
        "(red to the red zone, green to the green zone, blue to the blue zone), release each object cleanly, "
        "and move the arm away."
    ),
}


def _point_in_polygon(xy_pts: np.ndarray, polygon_xy: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Return boolean mask (N,) for points inside or on the boundary of a simple 2D polygon."""
    pts = np.asarray(xy_pts, dtype=np.float64).reshape(-1, 2)
    poly = np.asarray(polygon_xy, dtype=np.float64).reshape(-1, 2)
    n_poly = len(poly)
    if n_poly < 3 or len(pts) == 0:
        return np.zeros(len(pts), dtype=bool)

    px = pts[:, 0]
    py = pts[:, 1]
    inside = np.zeros(len(pts), dtype=bool)
    on_edge = np.zeros(len(pts), dtype=bool)

    for i in range(n_poly):
        x1, y1 = float(poly[i, 0]), float(poly[i, 1])
        x2, y2 = float(poly[(i + 1) % n_poly, 0]), float(poly[(i + 1) % n_poly, 1])
        dx, dy = x2 - x1, y2 - y1
        seg_len = math.hypot(dx, dy)
        if seg_len > eps:
            dist = np.abs(dx * (py - y1) - dy * (px - x1)) / seg_len
            within_bbox = (
                (px >= min(x1, x2) - eps)
                & (px <= max(x1, x2) + eps)
                & (py >= min(y1, y2) - eps)
                & (py <= max(y1, y2) + eps)
            )
            on_edge |= (dist <= eps) & within_bbox

        cond = (y1 > py) != (y2 > py)
        if np.any(cond):
            x_intersect = x1 + (py - y1) * (x2 - x1) / (y2 - y1)
            inside ^= cond & (px < x_intersect)

    return inside | on_edge


def _build_task_instruction(colors: list[str]) -> str:
    key = tuple(sorted(set(colors)))
    if key in _SORTING_TASK_TEMPLATES:
        task = _SORTING_TASK_TEMPLATES[key]
    else:
        pairs = ", ".join(f"{c} to the {c} zone" for c in key)
        task = (
            f"Sort all colored blocks and cylinders on the table into their matching colored target zones "
            f"({pairs}), release each object cleanly, and move the arm away."
        )
    for cat_key in ALL_OBJECTS_CATALOG:
        if cat_key in task:
            raise AssertionError(f"Internal catalog key {cat_key!r} leaked into natural-language task string.")
    return task


def _serialized_zones() -> dict[str, dict[str, Any]]:
    return {
        zid: {
            "color": str(spec["color"]),
            "center_xy": [round(float(spec["center_xy"][0]), 6), round(float(spec["center_xy"][1]), 6)],
            "half_extents_xy": [
                round(float(spec["half_extents_xy"][0]), 6),
                round(float(spec["half_extents_xy"][1]), 6),
            ],
            "polygon_xy": [[round(float(p[0]), 6), round(float(p[1]), 6)] for p in spec["polygon_xy"]],
            "rgba": [round(float(v), 4) for v in spec["rgba"]],
        }
        for zid, spec in SORTING_ZONES.items()
    }


# ---------------------------------------------------------------------------
# MuJoCo Color-Sorting Environment
# ---------------------------------------------------------------------------


class SO101SortingEnv(SO101SimEnv):
    """SO-101 MuJoCo tabletop environment extended with 3 color sorting zones & exact physical scoring."""

    def __init__(
        self,
        *,
        perturbation: PerturbationConfig | None = None,
        width: int = 640,
        height: int = 480,
        control_hz: int = 30,
        seed: int = 0,
    ) -> None:
        super().__init__(
            perturbation=perturbation,
            width=width,
            height=height,
            control_hz=control_hz,
            seed=seed,
        )
        self._zone_geom_ids: dict[str, int] = {
            zid: int(self.model.geom(f"zone_{zid}").id) for zid in SORTING_ZONES
        }
        self._zone_base_rgba: dict[str, np.ndarray] = {
            zid: np.array(spec["rgba"], dtype=float) for zid, spec in SORTING_ZONES.items()
        }
        self._arm_geom_ids: set[int] = {
            gid
            for gid in range(self.model.ngeom)
            if self.model.body(int(self.model.geom_bodyid[gid])).name.startswith("arm_")
        }
        self._place_pad_body_id: int = int(self.model.body("place_pad").id)
        self._zones_visible: bool = True
        self._sorting_scene: dict[str, Any] | None = None
        self._stable_steps: int = 0
        self._stable_duration_s: float = 0.0

        self._park_place_pad()
        self.set_zones_visible(True)
        mujoco.mj_forward(self.model, self.data)

    def _compile_model(self) -> mujoco.MjModel:
        front_pos = np.array([0.555, -0.225, 0.495], dtype=float)
        front_target = np.array([MAT_CENTER_XY[0] - 0.02, MAT_CENTER_XY[1], 0.005], dtype=float)
        xy = _lookat_xyaxes(front_pos, front_target)
        xy_str = " ".join(f"{v:.6f}" for v in xy)

        obj_xml_parts: list[str] = []
        for name, spec in ALL_OBJECTS_CATALOG.items():
            rgba = " ".join(f"{v:.3f}" for v in spec["rgba"])
            fric = " ".join(f"{v:.4f}" for v in spec["friction"])
            shape = spec["shape"]
            sz = spec["size"]
            if shape == "box":
                geoms = (
                    f'<geom name="g_{name}" type="box" size="{sz[0]} {sz[1]} {sz[2]}" '
                    f'mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" '
                    f'rgba="{rgba}"/>'
                )
            elif shape == "rounded_box":
                hx, hy, hz = sz
                r = min(hx * 0.45, hz)
                geoms = (
                    f'<geom name="g_{name}_core" type="box" size="{max(0.004, hx - r):.5f} {hy:.5f} {hz:.5f}" '
                    f'mass="{spec["mass"]*0.65:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                    f'<geom name="g_{name}_e1" type="cylinder" fromto="{hx-r:.5f} {-hy:.5f} 0 {hx-r:.5f} {hy:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]*0.175:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                    f'<geom name="g_{name}_e2" type="cylinder" fromto="{-(hx-r):.5f} {-hy:.5f} 0 {-(hx-r):.5f} {hy:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]*0.175:.4f}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            elif shape == "cylinder":
                geoms = (
                    f'<geom name="g_{name}" type="cylinder" size="{sz[0]} {sz[1]}" '
                    f'mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            elif shape == "capsule_horiz":
                r, hl = sz
                geoms = (
                    f'<geom name="g_{name}" type="capsule" fromto="0 {-hl:.5f} 0 0 {hl:.5f} 0" '
                    f'size="{r:.5f}" mass="{spec["mass"]}" condim="6" friction="{fric}" solref="0.008 1" rgba="{rgba}"/>'
                )
            else:
                raise ValueError(f"Unknown shape: {shape}")

            obj_xml_parts.append(
                f'<body name="obj_{name}" pos="0.24 0.0 -0.50">'
                f'<freejoint name="free_{name}"/>{geoms}</body>'
            )

        zone_xml_parts: list[str] = []
        for zone_id, spec in SORTING_ZONES.items():
            cx, cy = spec["center_xy"]
            hx, hy = spec["half_extents_xy"]
            lx = float(cx) - float(MAT_CENTER_XY[0])
            ly = float(cy) - float(MAT_CENTER_XY[1])
            rgba = " ".join(f"{v:.3f}" for v in spec["rgba"])
            zone_xml_parts.append(
                f'<geom name="zone_{zone_id}" type="box" size="{hx:.4f} {hy:.4f} 0.0004" '
                f'pos="{lx:.4f} {ly:.4f} 0.0004" rgba="{rgba}" contype="0" conaffinity="0"/>'
            )

        scene_xml = f"""
        <mujoco model="so101_sorting_scene">
          <option integrator="implicitfast" timestep="0.005" cone="elliptic" iterations="10" ls_iterations="20" impratio="10"/>
          <statistic center="0.22 0 0.08" extent="0.65"/>
          <visual>
            <headlight diffuse="0.32 0.32 0.32" ambient="0.24 0.24 0.24" specular="0.05 0.05 0.05"/>
            <quality shadowsize="512" offsamples="0"/>
            <global offwidth="{max(640, self.width)}" offheight="{max(480, self.height)}"/>
            <map znear="0.01" zfar="5.0"/>
          </visual>
          <asset>
            <texture type="skybox" builtin="gradient" rgb1="0.82 0.84 0.88" rgb2="0.48 0.50 0.55" width="256" height="512"/>
            <texture name="mat_tex" type="2d" file="{self._mat_tex_path.as_posix()}"/>
            <material name="mat_mtl" texture="mat_tex" texrepeat="1 1" specular="0.03" shininess="0.05"/>
            <material name="table_mtl" rgba="0.86 0.83 0.78 1" specular="0.06" shininess="0.1"/>
            <material name="tray_mtl" rgba="0.22 0.58 0.34 0.9" specular="0.1" shininess="0.2"/>
          </asset>
          <worldbody>
            <light name="sun" pos="0.1 0.1 2.2" dir="0 0 -1" diffuse="0.62 0.62 0.60" directional="true"/>
            <light name="fill" pos="0.4 -0.5 0.9" dir="-0.3 0.4 -1" diffuse="0.30 0.30 0.30" castshadow="false"/>
            <body name="table_body" pos="{MAT_CENTER_XY[0]:.4f} {MAT_CENTER_XY[1]:.4f} 0">
              <geom name="table_top" type="box" size="0.45 0.45 0.020" pos="0 0 -0.020"
                    material="table_mtl" condim="6" friction="0.75 0.01 0.001"/>
              <!-- A4 mat (297 x 210 mm): image +u -> -y (right), image +v -> -x (near arm) -->
              <geom name="aruco_mat" type="box" size="0.1485 0.105 0.0002" pos="0 0 0.0002"
                    quat="0.7071068 0 0 -0.7071068" material="mat_mtl" contype="0" conaffinity="0"/>
              {"".join(zone_xml_parts)}
            </body>
            <!-- Parked legacy place_pad (hidden below table for sorting scenes) -->
            <body name="place_pad" pos="0.24 0.115 -1.0">
              <geom name="place_pad_geom" type="cylinder" size="0.036 0.0004" material="tray_mtl"
                    contype="0" conaffinity="0"/>
            </body>
            <site name="so101_mount" pos="0 0 0"/>
            <camera name="front" pos="{front_pos[0]:.4f} {front_pos[1]:.4f} {front_pos[2]:.4f}"
                    xyaxes="{xy_str}" fovy="56.5"/>
            {"".join(obj_xml_parts)}
          </worldbody>
        </mujoco>
        """
        scene_spec = mujoco.MjSpec.from_string(scene_xml)
        arm_spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
        mount = scene_spec.site("so101_mount")
        scene_spec.attach(arm_spec, prefix="arm_", site=mount)
        return scene_spec.compile()

    def _park_place_pad(self) -> None:
        self.model.body_pos[self._place_pad_body_id] = _PLACE_PAD_PARKED_POS

    def set_zones_visible(self, visible: bool) -> None:
        """Toggle visibility of the 3 sorting zone pads via geom alpha."""
        self._zones_visible = bool(visible)
        for zid, gid in self._zone_geom_ids.items():
            base = self._zone_base_rgba[zid]
            self.model.geom_rgba[gid, :3] = base[:3]
            self.model.geom_rgba[gid, 3] = float(base[3]) if self._zones_visible else 0.0

    def reset_stability_counter(self) -> None:
        self._stable_steps = 0
        self._stable_duration_s = 0.0

    def reset_sorting(
        self,
        scene: dict[str, Any],
        *,
        home_deg: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Reset to a frozen sorting scene with perturbations, crisp zones, and settled objects."""
        self.rng = np.random.default_rng(int(scene["seed"]))
        mujoco.mj_resetData(self.model, self.data)
        self._apply_perturbations()

        # Always keep zone pads crisp & visible and keep legacy place_pad underground
        self.set_zones_visible(True)
        self._park_place_pad()

        # Set robot to Home pose & fill action-delay queue
        home = dict(home_deg or DEFAULT_HOME_DEG)
        q_ctrl = np.zeros(6, dtype=float)
        for i, j in enumerate(ARM_JOINTS):
            rad = float(np.deg2rad(home[j] - self._joint_offset_deg[j]))
            self.data.qpos[self._jnt_qpos[j]] = rad
            q_ctrl[i] = rad
        g_rad = gripper_pct_to_rad(home["gripper"])
        self.data.qpos[self._jnt_qpos["gripper"]] = g_rad
        q_ctrl[5] = g_rad
        self.data.ctrl[:] = q_ctrl
        self._delay_queue = deque([q_ctrl.copy() for _ in range(max(1, self.cfg.control_delay_steps + 1))])

        # Update kinematics before reading tilted table_surface_z
        mujoco.mj_forward(self.model, self.data)

        # Park ALL catalog objects safely outside camera view
        for idx, name in enumerate(ALL_OBJECTS_CATALOG.keys()):
            qa = self._obj_qpos[name]
            self.data.qpos[qa : qa + 3] = [-2.0, 2.0 + 0.25 * idx, -2.0]
            self.data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[self._obj_qvel[name] : self._obj_qvel[name] + 6] = 0.0

        # Place ONLY this scene's sorting objects on the tilted tabletop
        active_names: list[str] = []
        for entry in scene["objects"]:
            name = str(entry.get("name") or entry["object_id"])
            if name not in ALL_OBJECTS_CATALOG:
                raise KeyError(f"Unknown catalog object in sorting scene: {name!r}")
            spec = ALL_OBJECTS_CATALOG[name]
            x = float(entry["x"])
            y = float(entry["y"])
            yaw_deg = float(entry.get("yaw_deg", 0.0))
            z = self.table_surface_z([x, y]) + spec["height_m"] * 0.5 + 0.002
            qa = self._obj_qpos[name]
            self.data.qpos[qa : qa + 3] = [x, y, z]
            self.data.qpos[qa + 3 : qa + 7] = _euler_xyz_to_quat(0.0, 0.0, float(np.deg2rad(yaw_deg)))
            self.data.qvel[self._obj_qvel[name] : self._obj_qvel[name] + 6] = 0.0
            active_names.append(name)

        self._active_objects = active_names
        self._target_object = active_names[0] if active_names else "red_cube"

        # Let objects settle physically on table (0.35 s)
        for _ in range(int(round(0.35 / self._sim_dt))):
            mujoco.mj_step(self.model, self.data)

        self._sim_time = 0.0
        self._frame_seq += 1
        self._sorting_scene = scene
        self.reset_stability_counter()
        return self.get_obs(render=False)

    # --- Table-local geometry & physical contact / stability helpers ---

    def _active_zones(self) -> dict[str, dict[str, Any]]:
        if self._sorting_scene is not None and isinstance(self._sorting_scene.get("zones"), dict):
            return self._sorting_scene["zones"]
        return SORTING_ZONES

    def world_to_table_local(self, pts_world: np.ndarray) -> np.ndarray:
        """Transform `(N, 3)` world points to canonical table-aligned coordinates (XY aligned with SORTING_ZONES)."""
        pts = np.asarray(pts_world, dtype=float)
        single = pts.ndim == 1
        if single:
            pts = pts.reshape(1, 3)
        p_table = self.data.xpos[self._table_body_id]
        r_table = self.data.xmat[self._table_body_id].reshape(3, 3)
        local = (pts - p_table[None, :]) @ r_table
        local[:, 0] += float(MAT_CENTER_XY[0])
        local[:, 1] += float(MAT_CENTER_XY[1])
        return local[0] if single else local

    def object_table_footprint_xy(self, name: str) -> tuple[np.ndarray, float]:
        """Return `(xy_pts (N, 2), min_local_z)` of the object's 3D surface vertices in table-local frame."""
        pos, rot = self.get_object_pose(name)
        spec = ALL_OBJECTS_CATALOG[name]
        shape = spec["shape"]
        sz = spec["size"]

        if shape in ("box", "rounded_box"):
            hx, hy, hz = float(sz[0]), float(sz[1]), float(sz[2])
            local_verts = np.array(
                [
                    (sx * hx, sy * hy, sz_s * hz)
                    for sx in (-1.0, 1.0)
                    for sy in (-1.0, 1.0)
                    for sz_s in (-1.0, 1.0)
                ],
                dtype=float,
            )
        elif shape == "cylinder":
            r, hh = float(sz[0]), float(sz[1])
            angles = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
            xs = r * np.cos(angles)
            ys = r * np.sin(angles)
            top = np.column_stack([xs, ys, np.full_like(xs, hh)])
            bot = np.column_stack([xs, ys, np.full_like(xs, -hh)])
            local_verts = np.vstack([top, bot])
        elif shape == "capsule_horiz":
            r, hl = float(sz[0]), float(sz[1])
            angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
            xs = r * np.cos(angles)
            zs = r * np.sin(angles)
            ring1 = np.column_stack([xs, np.full_like(xs, -hl), zs])
            ring2 = np.column_stack([xs, np.full_like(xs, hl), zs])
            tips = np.array([[0.0, -(hl + r), 0.0], [0.0, hl + r, 0.0]], dtype=float)
            local_verts = np.vstack([ring1, ring2, tips])
        else:
            raise ValueError(f"Unsupported object shape: {shape}")

        world_verts = pos[None, :] + local_verts @ rot.T
        table_verts = self.world_to_table_local(world_verts)
        min_local_z = float(np.min(table_verts[:, 2]))
        return table_verts[:, :2], min_local_z

    def point_in_zone(self, xy_pts: np.ndarray, zone_id: str) -> bool:
        """Return True iff ALL points in `xy_pts` lie inside (or on the boundary of) `zone_id`."""
        pts = np.asarray(xy_pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return False
        zones = self._active_zones()
        if zone_id not in zones:
            raise KeyError(f"Unknown sorting zone: {zone_id!r}")
        poly = np.asarray(zones[zone_id]["polygon_xy"], dtype=np.float64)
        return bool(np.all(_point_in_polygon(pts, poly)))

    def has_arm_contact(self, name: str) -> bool:
        """Return True if ANY geom of `name` is in physical contact with ANY arm/gripper geom."""
        obj_gids = set(self._obj_geom_ids[name])
        arm_gids = self._arm_geom_ids
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if (g1 in obj_gids and g2 in arm_gids) or (g2 in obj_gids and g1 in arm_gids):
                return True
        return False

    def object_velocities(self, name: str) -> tuple[float, float]:
        """Return `(||v_lin|| m/s, ||w_ang|| rad/s)` for object `name`."""
        qa = self._obj_qvel[name]
        v_lin = float(np.linalg.norm(self.data.qvel[qa : qa + 3]))
        w_ang = float(np.linalg.norm(self.data.qvel[qa + 3 : qa + 6]))
        return v_lin, w_ang

    def evaluate_sorting_step(self, *, dt_s: float | None = None) -> dict[str, Any]:
        """Evaluate current physics step against frozen sorting acceptance criteria and update stability timer."""
        if self._sorting_scene is None:
            raise RuntimeError("evaluate_sorting_step() called before reset_sorting().")

        dt = float(dt_s) if dt_s is not None else (1.0 / float(self.control_hz))
        per_object_details: dict[str, dict[str, Any]] = {}

        for entry in self._sorting_scene["objects"]:
            name = str(entry.get("name") or entry["object_id"])
            color = str(entry.get("color") or SORTING_OBJECT_COLORS[name])
            target_zone = str(entry.get("target_zone") or COLOR_TO_ZONE[color])

            xy_pts, min_local_z = self.object_table_footprint_xy(name)
            in_zone = self.point_in_zone(xy_pts, target_zone)
            arm_contact = self.has_arm_contact(name)
            airborne = bool(min_local_z > AIRBORNE_MAX_CLEARANCE_M)
            fell_off_table = bool(min_local_z < -0.020)
            lin_vel, ang_vel = self.object_velocities(name)
            velocity_stable = bool(
                lin_vel <= STABILITY_LINEAR_MPS and ang_vel <= STABILITY_ANGULAR_RADPS
            )
            ok_now = bool(in_zone and (not arm_contact) and (not airborne) and (not fell_off_table) and velocity_stable)

            pos_world, _ = self.get_object_pose(name)
            center_local = self.world_to_table_local(pos_world)
            per_object_details[name] = {
                "color": color,
                "target_zone": target_zone,
                "in_zone": in_zone,
                "arm_contact": arm_contact,
                "airborne": airborne,
                "fell_off_table": fell_off_table,
                "min_local_z_m": round(min_local_z, 5),
                "linear_vel_mps": round(lin_vel, 5),
                "angular_vel_radps": round(ang_vel, 5),
                "velocity_stable": velocity_stable,
                "center_table_xy": [round(float(center_local[0]), 5), round(float(center_local[1]), 5)],
                "ok_now": ok_now,
            }

        total_objects = len(per_object_details)
        per_object_correct_now = sum(1 for d in per_object_details.values() if d["ok_now"])
        all_ok_now = bool(total_objects > 0 and per_object_correct_now == total_objects)

        if all_ok_now:
            self._stable_steps += 1
            self._stable_duration_s += dt
        else:
            self._stable_steps = 0
            self._stable_duration_s = 0.0

        scene_success = bool(self._stable_duration_s >= STABILITY_DURATION_S - 1e-9)
        per_object_accuracy_now = (per_object_correct_now / total_objects) if total_objects > 0 else 0.0

        return {
            "scene_success": scene_success,
            "all_ok_now": all_ok_now,
            "stable_steps": self._stable_steps,
            "stable_duration_s": round(self._stable_duration_s, 6),
            "required_duration_s": STABILITY_DURATION_S,
            "per_object_correct_now": per_object_correct_now,
            "total_objects": total_objects,
            "per_object_accuracy_now": round(per_object_accuracy_now, 4),
            "per_object_details": per_object_details,
        }


# ---------------------------------------------------------------------------
# Frozen Sorting Suite Generator & SHA-256 Integrity Loader
# ---------------------------------------------------------------------------


def _verify_top_down_reachable(
    kin: SO101Kinematics,
    x: float,
    y: float,
    q_seed: np.ndarray,
    *,
    z_heights_m: tuple[float, ...] = (0.025, 0.080),
    max_pos_err_m: float = 0.005,
    max_tilt_deg: float = 10.0,
) -> bool:
    for z in z_heights_m:
        _, pos_err, tilt_err = kin.ik(
            [x, y, z],
            q_seed,
            roll_deg=0.0,
            limits=_IK_LIMITS,
            point_down=True,
        )
        if pos_err >= max_pos_err_m or tilt_err >= max_tilt_deg:
            return False
    return True


def _sample_scene_objects(
    *,
    rng: np.random.Generator,
    object_names: list[str],
    kin: SO101Kinematics,
    q_seed: np.ndarray,
) -> list[dict[str, Any]]:
    x_lo, x_hi = SPAWN_BOUNDS["x"]
    y_lo, y_hi = SPAWN_BOUNDS["y"]

    for _ in range(5000):
        coords: list[tuple[float, float]] = []
        ok = True
        for _name in object_names:
            x = round(float(rng.uniform(x_lo, x_hi)), 5)
            y = round(float(rng.uniform(y_lo, y_hi)), 5)
            if any(math.hypot(x - px, y - py) < MIN_SPAWN_SPACING_M for px, py in coords):
                ok = False
                break
            coords.append((x, y))
        if not ok:
            continue
        if not all(_verify_top_down_reachable(kin, x, y, q_seed) for x, y in coords):
            continue

        entries: list[dict[str, Any]] = []
        for name, (x, y) in zip(object_names, coords):
            color = SORTING_OBJECT_COLORS[name]
            entries.append(
                {
                    "name": name,
                    "color": color,
                    "target_zone": COLOR_TO_ZONE[color],
                    "x": x,
                    "y": y,
                    "yaw_deg": round(float(rng.uniform(-90.0, 90.0)), 2),
                }
            )
        return entries

    raise RuntimeError(f"Failed to sample valid non-overlapping IK-reachable poses for {object_names}.")


def compute_sorting_suite_sha256(suite: dict[str, Any]) -> str:
    """Compute canonical SHA-256 over the sorting suite body (excluding the `sha256` field)."""
    body = {k: v for k, v in suite.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def generate_sorting_suite(
    output_path: Path | None = DEFAULT_SORTING_SUITE_PATH,
    *,
    dev_count: int = 100,
    eval_count: int = 100,
) -> dict[str, Any]:
    """Generate deterministic frozen dev (3000..) & eval (4000..) sorting scenes with IK checks & SHA-256."""
    kin = SO101Kinematics()
    q_seed = np.array([DEFAULT_HOME_DEG[j] for j in ARM_JOINTS], dtype=float)

    # Verify all 3 zone centers are top-down reachable before generating scenes
    for zid, spec in SORTING_ZONES.items():
        cx, cy = spec["center_xy"]
        if not _verify_top_down_reachable(kin, float(cx), float(cy), q_seed):
            raise RuntimeError(f"Sorting zone {zid!r} center {(cx, cy)} failed top-down IK verification.")

    zones_json = _serialized_zones()

    def _build_split(split_name: str, seed_start: int, count: int) -> list[dict[str, Any]]:
        scenes: list[dict[str, Any]] = []
        for idx in range(count):
            seed = seed_start + idx
            rng = np.random.default_rng(seed)
            # Alternate 50% 2-object (block + cylinder) and 50% 3-object (all 3)
            if idx % 2 == 0:
                if idx % 4 == 0:
                    obj_names = ["red_cube", "blue_cylinder"]
                else:
                    obj_names = ["green_block", "blue_cylinder"]
            else:
                obj_names = ["red_cube", "green_block", "blue_cylinder"]

            objects = _sample_scene_objects(rng=rng, object_names=obj_names, kin=kin, q_seed=q_seed)
            colors = [obj["color"] for obj in objects]
            scenes.append(
                {
                    "scene_id": f"{split_name}_{idx:03d}",
                    "split": split_name,
                    "index": idx,
                    "seed": seed,
                    "num_objects": len(objects),
                    "task": _build_task_instruction(colors),
                    "color_to_zone": dict(COLOR_TO_ZONE),
                    "zones": zones_json,
                    "objects": objects,
                }
            )
        return scenes

    suite: dict[str, Any] = {
        "schema_version": "sorting_suite_v1",
        "description": "Frozen SO-ARM101 color sorting dev and eval scene suite (blocks & cylinders).",
        "object_colors": dict(SORTING_OBJECT_COLORS),
        "color_to_zone": dict(COLOR_TO_ZONE),
        "zones": zones_json,
        "spawn_bounds": {
            "x": [SPAWN_BOUNDS["x"][0], SPAWN_BOUNDS["x"][1]],
            "y": [SPAWN_BOUNDS["y"][0], SPAWN_BOUNDS["y"][1]],
            "min_spacing_m": MIN_SPAWN_SPACING_M,
        },
        "stability_criteria": {
            "linear_vel_mps": STABILITY_LINEAR_MPS,
            "angular_vel_radps": STABILITY_ANGULAR_RADPS,
            "duration_s": STABILITY_DURATION_S,
            "airborne_max_clearance_m": AIRBORNE_MAX_CLEARANCE_M,
            "require_full_footprint_in_zone": True,
            "require_zero_arm_contact": True,
        },
        "splits": {
            "dev": {"seed_start": 3000, "count": int(dev_count)},
            "eval": {"seed_start": 4000, "count": int(eval_count)},
        },
        "dev": _build_split("dev", 3000, int(dev_count)),
        "eval": _build_split("eval", 4000, int(eval_count)),
    }
    suite["sha256"] = compute_sorting_suite_sha256(suite)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(suite, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return suite


def load_and_verify_sorting_suite(path: Path = DEFAULT_SORTING_SUITE_PATH) -> dict[str, Any]:
    """Load `sorting_suite.json` and verify its SHA-256 integrity hash."""
    p = Path(path)
    suite = json.loads(p.read_text(encoding="utf-8"))
    recorded = suite.get("sha256")
    if not isinstance(recorded, str) or not recorded:
        raise ValueError(f"Sorting suite at {p} is missing a valid 'sha256' field.")
    computed = compute_sorting_suite_sha256(suite)
    if recorded != computed:
        raise ValueError(
            f"Sorting suite SHA-256 mismatch for {p}: recorded={recorded!r}, computed={computed!r}."
        )
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and verify frozen SO-101 color sorting suite.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SORTING_SUITE_PATH,
        help="Path to write frozen sorting_suite.json",
    )
    parser.add_argument("--dev-count", type=int, default=100, help="Number of dev scenes (seeds 3000..)")
    parser.add_argument("--eval-count", type=int, default=100, help="Number of eval scenes (seeds 4000..)")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Explicitly regenerate and overwrite sorting_suite.json (default is verify-only).",
    )
    args = parser.parse_args()

    if not args.regenerate:
        suite = load_and_verify_sorting_suite(args.output)
        print(
            f"Verified {args.output}: dev={len(suite['dev'])}, eval={len(suite['eval'])}, "
            f"sha256={suite['sha256']}"
        )
    else:
        suite = generate_sorting_suite(
            output_path=args.output,
            dev_count=args.dev_count,
            eval_count=args.eval_count,
        )
        verified = load_and_verify_sorting_suite(args.output)
        assert verified["sha256"] == suite["sha256"]
        print(
            f"Generated & verified {args.output}: dev={len(verified['dev'])}, eval={len(verified['eval'])}, "
            f"sha256={verified['sha256']}"
        )


if __name__ == "__main__":
    main()
