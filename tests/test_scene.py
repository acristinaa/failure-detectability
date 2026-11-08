import mujoco
import numpy as np
import pytest

from sim.container import ContainerParams
from sim.scene import (
    ARM_AND_GRIPPER_QPOS,
    OBSTACLE_HALF_FOOTPRINT,
    TABLE_GEOM,
    build_scene,
    reset_to_home,
)

START = (0.5, -0.2)
TARGET = (0.5, 0.2)


def scene_at_home(
    obstacle_height: float | None = 0.15,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_scene(ContainerParams(fill_level=0.0), START, TARGET, obstacle_height)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    return model, data


def robot_bodies(model: mujoco.MjModel) -> set[int]:
    root = model.body("link0").id
    return {b for b in range(model.nbody) if model.body_rootid[b] == root}


def test_scene_adds_container_free_joint_to_panda() -> None:
    model, _ = scene_at_home()
    assert model.nq == ARM_AND_GRIPPER_QPOS + 7
    assert model.nu == 8


def test_reset_puts_arm_at_home_and_container_at_start() -> None:
    model, data = scene_at_home()
    home = model.key_qpos[model.key("home").id][:ARM_AND_GRIPPER_QPOS]
    np.testing.assert_allclose(data.qpos[:ARM_AND_GRIPPER_QPOS], home)
    np.testing.assert_allclose(data.xpos[model.body("container").id], [*START, 0.0], atol=1e-9)


def test_target_is_a_marker_at_the_target_position() -> None:
    model, data = scene_at_home()
    np.testing.assert_allclose(data.site_xpos[model.site("target").id][:2], TARGET)


def test_obstacle_stands_halfway_with_the_requested_height() -> None:
    model, data = scene_at_home(obstacle_height=0.15)
    g = model.geom("obstacle").id
    np.testing.assert_allclose(data.geom_xpos[g][:2], [0.5, 0.0], atol=1e-9)
    assert 2 * model.geom_size[g][2] == pytest.approx(0.15)
    assert model.geom_size[g][0] == pytest.approx(OBSTACLE_HALF_FOOTPRINT)


def test_no_obstacle_when_height_is_none() -> None:
    model, _ = scene_at_home(obstacle_height=None)
    with pytest.raises(KeyError):
        model.geom("obstacle")


def test_scene_is_at_rest_for_two_seconds_without_robot_contacts() -> None:
    model, data = scene_at_home()
    home = data.qpos[:ARM_AND_GRIPPER_QPOS].copy()
    robot = robot_bodies(model)
    table = model.geom(TABLE_GEOM).id
    for _ in range(int(2.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        for c in data.contact[: data.ncon]:
            bodies = {model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]}
            assert not bodies & robot, "robot touches something at rest"
            assert table in (c.geom1, c.geom2), "contact other than with the table"
    np.testing.assert_allclose(data.qpos[:7], home[:7], atol=0.01)
    np.testing.assert_allclose(data.xpos[model.body("container").id], [*START, 0.0], atol=0.002)


def test_gripper_squeezes_the_container_with_a_realistic_force() -> None:
    model, data = scene_at_home(obstacle_height=None)
    gripper = model.actuator("actuator8").id
    data.qpos[7:9] = 0.03  # each finger 3 cm open: closed on the 6 cm container
    data.qvel[:] = 0.0
    data.ctrl[gripper] = 0.0  # command "closed"
    mujoco.mj_forward(model, data)
    assert 25.0 <= abs(data.actuator_force[gripper]) <= 35.0
