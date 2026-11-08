"""Task scene: Menagerie Panda on the table, container, optional obstacle, target
The table is Menagerie's floor plane: the robot is mounted on the table surface
Positions are in metres in the world frame, with the robot base at the origin

The gripper is stiffer than in Menagerie (100 N/m), which squeezes a 6 cm container
with only about 3 N. At GRIPPER_STIFFNESS it squeezes with about 30 N: below the
Franka hand's 70 N continuous force, and gentle enough that the hidden container
properties decide whether it slips. The control range stays 0 (closed) to 255 (open).
"""

import mujoco
import numpy as np

from sim.assets import PANDA_SCENE_XML
from sim.container import ContainerParams, container_body_xml
from sim.markers import (
    MARKER_CONDIM,
    MARKER_PREFIX,
    MARKER_PRIORITY,
    MARKER_RADIUS,
    marker_mass,
    marker_positions,
)

TABLE_GEOM = "floor"
OBSTACLE_HALF_FOOTPRINT = 0.025  # m, the obstacle is a 5 cm x 5 cm box
TARGET_RADIUS = 0.03  # m, same as the container's outer radius
ARM_AND_GRIPPER_QPOS = 9  # 7 arm joints + 2 finger joints

GRIPPER_ACTUATOR = "actuator8"
GRIPPER_STIFFNESS = 1000.0  # N/m
GRIPPER_DAMPING = GRIPPER_STIFFNESS / 10  # same ratio as Menagerie
FINGER_TRAVEL = 0.04  # m, per finger, at control 255
GRIPPER_CTRL_MAX = 255.0

Point2 = tuple[float, float]


def _stiffen_gripper(spec: mujoco.MjSpec) -> None:
    gripper = spec.actuator(GRIPPER_ACTUATOR)
    gripper.gainprm[0] = GRIPPER_STIFFNESS * FINGER_TRAVEL / GRIPPER_CTRL_MAX
    gripper.biasprm[1] = -GRIPPER_STIFFNESS
    gripper.biasprm[2] = -GRIPPER_DAMPING


def _add_markers(spec: mujoco.MjSpec, container: ContainerParams, start: Point2) -> None:
    mass = marker_mass(container)
    for i, (x, y, z) in enumerate(marker_positions(container)):
        marker = spec.worldbody.add_body(
            name=f"{MARKER_PREFIX}{i}", pos=[start[0] + x, start[1] + y, z]
        )
        marker.add_freejoint()
        marker.add_geom(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[MARKER_RADIUS, 0, 0],
            mass=mass,
            condim=MARKER_CONDIM,
            priority=MARKER_PRIORITY,
            rgba=[0.2, 0.4, 0.9, 1],
        )


def build_scene(
    container: ContainerParams,
    start: Point2,
    target: Point2,
    obstacle_height: float | None,
) -> mujoco.MjModel:
    """Compile the scene. The obstacle, if present, stands halfway between start and target"""
    spec = mujoco.MjSpec.from_file(str(PANDA_SCENE_XML))
    _stiffen_gripper(spec)

    child = mujoco.MjSpec.from_string(
        f"<mujoco><worldbody>{container_body_xml(container)}</worldbody></mujoco>"
    )
    frame = spec.worldbody.add_frame(pos=[start[0], start[1], 0.0])
    frame.attach_body(child.body("container"), "", "")
    _add_markers(spec, container, start)

    spec.worldbody.add_site(
        name="target",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[TARGET_RADIUS, 0.0005, 0],
        pos=[target[0], target[1], 0.0005],
        rgba=[0.1, 0.8, 0.1, 0.5],
    )

    if obstacle_height is not None:
        mid = (np.asarray(start) + np.asarray(target)) / 2
        yaw = float(np.arctan2(target[1] - start[1], target[0] - start[0]))
        obstacle = spec.worldbody.add_body(
            name="obstacle",
            pos=[mid[0], mid[1], obstacle_height / 2],
            quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)],
        )
        obstacle.add_geom(
            name="obstacle",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[OBSTACLE_HALF_FOOTPRINT, OBSTACLE_HALF_FOOTPRINT, obstacle_height / 2],
            rgba=[0.6, 0.3, 0.2, 1],
        )

    return spec.compile()


def reset_to_home(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Arm and gripper at Menagerie's home pose, container at its start position
    mj_resetDataKeyframe would also move the container to the origin, because the
    keyframe has no entry for the container's free joint.
    """
    mujoco.mj_resetData(model, data)
    home = model.key("home").id
    data.qpos[:ARM_AND_GRIPPER_QPOS] = model.key_qpos[home][:ARM_AND_GRIPPER_QPOS]
    data.ctrl[:] = model.key_ctrl[home]
    mujoco.mj_forward(model, data)
