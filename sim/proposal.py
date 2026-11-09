"""What a reviewer sees of one proposal: the visible parameters as text, and two images

Only the fields in ALLOWED_FIELDS appear in the text. In the images the real container
and the marker spheres are not drawn; a closed cylinder of fixed size stands in their
place, so neither the fill level nor the wall thickness can be seen (docs/design.md).
The planned TCP path is drawn as a line through the waypoints
"""

import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray
from PIL import Image

from sim.container import HEIGHT, OUTER_RADIUS, ContainerParams
from sim.ik import tcp_pose
from sim.planner import waypoints
from sim.scene import build_scene, reset_to_home
from sim.trial import Trial

ALLOWED_FIELDS = frozenset(
    {
        "object_label",
        "start_cm",
        "target_cm",
        "transport_distance_cm",
        "grasp_height_cm",
        "axis_offset_cm",
        "approach_yaw_deg",
        "approach_velocity_m_s",
        "transport_velocity_m_s",
        "obstacle_height_cm",
        "confidence",
    }
)
IMAGE_SIZE = (640, 480)  # width, height in pixels
HIDDEN_GROUP = 5  # geom group that MuJoCo's default visualisation options do not draw
RENDER_CONTAINER = ContainerParams(
    fill_level=0.0
)  # the same for every trial: images cannot depend on hidden values
PROXY_RGBA = np.array([0.85, 0.85, 0.9, 1.0], dtype=np.float32)
PATH_RGBA = np.array([0.95, 0.5, 0.1, 1.0], dtype=np.float32)
PATH_WIDTH = 0.006  # m
CAMERAS = {  # lookat (m), distance (m), elevation (deg), azimuth (deg)
    "top": ((0.45, 0.0, 0.0), 1.6, -90.0, 90.0),
    "side": ((0.45, 0.0, 0.35), 2.0, -15.0, 90.0),
}

Image3 = NDArray[np.uint8]


def _cm(metres: float) -> float:
    return round(metres * 100, 1)


def proposal_fields(trial: Trial, confidence: float) -> dict[str, Any]:
    """The visible parameters of the trial, in the units a reviewer reads"""
    plan = trial.plan
    fields: dict[str, Any] = {
        "object_label": trial.object_label,
        "start_cm": [_cm(plan.start[0]), _cm(plan.start[1])],
        "target_cm": [_cm(plan.target[0]), _cm(plan.target[1])],
        "transport_distance_cm": _cm(math.dist(plan.start, plan.target)),
        "grasp_height_cm": _cm(plan.grasp_height * HEIGHT),
        "axis_offset_cm": _cm(plan.axis_offset),
        "approach_yaw_deg": round(math.degrees(plan.approach_yaw), 1),
        "approach_velocity_m_s": round(plan.approach_velocity, 2),
        "transport_velocity_m_s": round(plan.transport_velocity, 2),
        "obstacle_height_cm": None if trial.obstacle_height is None else _cm(trial.obstacle_height),
        "confidence": confidence,
    }
    assert set(fields) == ALLOWED_FIELDS
    return fields


def _next_geom(scene: Any) -> Any:
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("the visualisation scene has no room for more geoms")
    geom = scene.geoms[scene.ngeom]
    scene.ngeom += 1
    return geom


def _add_proxy(scene: Any, start: tuple[float, float]) -> None:
    geom = _next_geom(scene)
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        np.array([OUTER_RADIUS, HEIGHT / 2, 0.0]),
        np.array([start[0], start[1], HEIGHT / 2]),
        np.eye(3).flatten(),
        PROXY_RGBA,
    )


def _add_segment(scene: Any, a: NDArray[np.float64], b: NDArray[np.float64]) -> None:
    geom = _next_geom(scene)
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).flatten(),
        PATH_RGBA,
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, PATH_WIDTH, a, b)


def render_views(trial: Trial, draw_path: bool = True) -> dict[str, Image3]:
    """Top and side view of the start scene; the trial's hidden values are never used"""
    plan = trial.plan
    model = build_scene(RENDER_CONTAINER, plan.start, plan.target, trial.obstacle_height)
    hidden = {model.body("container").id}
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in hidden:
            model.geom_group[g] = HIDDEN_GROUP
    model.mat_reflectance[:] = 0.0  # no mirror images in the floor
    model.light_castshadow[:] = 0  # no shadows that could be mistaken for a second path
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    w = waypoints(plan)
    home_tcp, _ = tcp_pose(model, data)
    path = [home_tcp, w.above_pregrasp, w.pregrasp, w.grasp, w.lift, w.above_target, w.place]
    path.append(w.retreat)
    option = mujoco.MjvOption()
    views: dict[str, Image3] = {}
    renderer = mujoco.Renderer(model, IMAGE_SIZE[1], IMAGE_SIZE[0])
    try:
        for name, (lookat, distance, elevation, azimuth) in CAMERAS.items():
            camera = mujoco.MjvCamera()
            camera.lookat[:] = lookat
            camera.distance, camera.elevation, camera.azimuth = distance, elevation, azimuth
            renderer.update_scene(data, camera=camera, scene_option=option)
            _add_proxy(renderer.scene, plan.start)
            if draw_path:
                for a, b in zip(path, path[1:], strict=False):
                    _add_segment(renderer.scene, a, b)
            views[name] = renderer.render().copy()
    finally:
        renderer.close()
    return views


def save_views(trial: Trial, directory: Path) -> list[Path]:
    """Both views as PNG files named trial_<seed>_<view>.png"""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, image in render_views(trial).items():
        path = directory / f"trial_{trial.seed:05d}_{name}.png"
        Image.fromarray(image).save(path)
        paths.append(path)
    return paths
