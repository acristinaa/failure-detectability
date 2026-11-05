import itertools
import math

import mujoco
import numpy as np
import pytest

from sim.container import BOTTOM_HALF_THICKNESS, HEIGHT, ContainerParams, inner_radius
from sim.markers import (
    LIQUID_DENSITY,
    MARKER_FRICTION,
    MARKER_RADIUS,
    container_tilt,
    count_escaped,
    marker_body_ids,
    marker_mass,
    marker_positions,
)
from sim.scene import build_scene, reset_to_home

FLOOR = 2 * BOTTOM_HALF_THICKNESS  # top of the container's bottom disc
START = (0.5, -0.2)


def fill_height(params: ContainerParams) -> float:
    return params.fill_level * (HEIGHT - FLOOR)


def scene(params: ContainerParams) -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = build_scene(params, START, (0.5, 0.2), None)
    data = mujoco.MjData(model)
    reset_to_home(model, data)
    return model, data


def free_joint_qpos(model: mujoco.MjModel, body: int) -> int:
    return int(model.jnt_qposadr[model.body_jntadr[body]])


def test_empty_container_has_no_markers() -> None:
    params = ContainerParams(fill_level=0.0)
    assert marker_positions(params) == []
    assert marker_mass(params) == 0.0


@pytest.mark.parametrize("wall_thickness", [0.002, 0.006])
@pytest.mark.parametrize("fill_level", [0.2, 0.5, 0.9])
def test_markers_lie_inside_the_container_below_the_fill_height(
    wall_thickness: float, fill_level: float
) -> None:
    params = ContainerParams(wall_thickness=wall_thickness, fill_level=fill_level)
    positions = marker_positions(params)
    assert positions
    for x, y, z in positions:
        assert math.hypot(x, y) + MARKER_RADIUS < inner_radius(params)
        assert z - MARKER_RADIUS > FLOOR
        assert z + MARKER_RADIUS <= FLOOR + fill_height(params) + 1e-9


def test_markers_do_not_overlap() -> None:
    positions = marker_positions(ContainerParams(wall_thickness=0.002, fill_level=0.9))
    for a, b in itertools.combinations(positions, 2):
        assert math.dist(a, b) >= 2 * MARKER_RADIUS


def test_more_fill_gives_more_markers() -> None:
    counts = [len(marker_positions(ContainerParams(fill_level=f))) for f in (0.2, 0.5, 0.9)]
    assert counts[0] < counts[1] < counts[2]


@pytest.mark.parametrize("fill_level", [0.2, 0.5, 0.9])
def test_markers_carry_the_mass_of_the_liquid(fill_level: float) -> None:
    params = ContainerParams(fill_level=fill_level)
    liquid = LIQUID_DENSITY * math.pi * inner_radius(params) ** 2 * fill_height(params)
    assert len(marker_positions(params)) * marker_mass(params) == pytest.approx(liquid)


def test_scene_has_one_free_body_per_marker() -> None:
    params = ContainerParams(fill_level=0.5)
    model, _ = scene(params)
    count = len(marker_positions(params))
    assert len(marker_body_ids(model)) == count
    assert model.nq == 9 + 7 + 7 * count


def test_markers_start_inside_the_container_at_its_start_position() -> None:
    params = ContainerParams(fill_level=0.5)
    model, data = scene(params)
    x, y, z = marker_positions(params)[0]
    first = marker_body_ids(model)[0]
    np.testing.assert_allclose(data.xpos[first], [START[0] + x, START[1] + y, z], atol=1e-9)
    assert count_escaped(model, data) == 0


def test_markers_stay_in_a_full_container_at_rest() -> None:
    model, data = scene(ContainerParams(fill_level=0.9))
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    assert count_escaped(model, data) == 0


def test_markers_moved_out_of_the_container_count_as_escaped() -> None:
    model, data = scene(ContainerParams(fill_level=0.5))
    for i, body in enumerate(marker_body_ids(model)[:3]):
        adr = free_joint_qpos(model, body)
        data.qpos[adr : adr + 3] = [0.2, 0.3 + 0.05 * i, MARKER_RADIUS]
    mujoco.mj_forward(model, data)
    assert count_escaped(model, data) == 3


def test_markers_slide_on_the_container_with_low_friction() -> None:
    model, data = scene(ContainerParams(fill_level=0.5, friction=1.0))
    for _ in range(100):
        mujoco.mj_step(model, data)
    container = model.body("container").id
    markers = set(marker_body_ids(model))
    checked = 0
    for contact in data.contact[: data.ncon]:
        bodies = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
        if container in bodies and bodies & markers:
            assert contact.friction[0] == pytest.approx(MARKER_FRICTION)
            checked += 1
    assert checked > 0


def test_tilt_is_zero_upright_and_follows_a_rotation() -> None:
    model, data = scene(ContainerParams(fill_level=0.0))
    assert container_tilt(model, data) == pytest.approx(0.0, abs=1e-9)
    adr = free_joint_qpos(model, model.body("container").id)
    angle = math.radians(30)
    data.qpos[adr + 3 : adr + 7] = [math.cos(angle / 2), math.sin(angle / 2), 0.0, 0.0]
    mujoco.mj_forward(model, data)
    assert container_tilt(model, data) == pytest.approx(angle)
