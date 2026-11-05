import math

import mujoco
import numpy as np
import pytest

from sim.container import (
    HEIGHT,
    N_WALLS,
    OUTER_RADIUS,
    ContainerParams,
    container_body_xml,
    inner_radius,
)


def load(params: ContainerParams, floor: bool = False) -> mujoco.MjModel:
    plane = '<geom name="floor" type="plane" size="1 1 0.01"/>' if floor else ""
    xml = f"<mujoco><worldbody>{plane}{container_body_xml(params)}</worldbody></mujoco>"
    return mujoco.MjModel.from_xml_string(xml)


def container_geoms(model: mujoco.MjModel) -> np.ndarray:
    return np.flatnonzero(model.geom_bodyid == model.body("container").id)


def wall_geoms(model: mujoco.MjModel) -> list[int]:
    return [model.geom(f"container_wall{i}").id for i in range(N_WALLS)]


def test_container_has_bottom_and_twenty_walls() -> None:
    model = load(ContainerParams())
    assert N_WALLS == 20
    assert len(container_geoms(model)) == 1 + N_WALLS


def test_outer_radius_and_height_match_design() -> None:
    model = load(ContainerParams())
    for g in wall_geoms(model):
        centre = math.hypot(model.geom_pos[g][0], model.geom_pos[g][1])
        half_thickness = model.geom_size[g][0]
        assert centre + half_thickness == pytest.approx(OUTER_RADIUS)
        assert 2 * model.geom_size[g][2] == pytest.approx(HEIGHT)
    assert OUTER_RADIUS == pytest.approx(0.03)
    assert HEIGHT == pytest.approx(0.10)


def test_wall_thickness_changes_inner_but_not_outer_radius() -> None:
    thin, thick = ContainerParams(wall_thickness=0.002), ContainerParams(wall_thickness=0.006)
    assert inner_radius(thin) == pytest.approx(0.028)
    assert inner_radius(thick) == pytest.approx(0.024)
    for params in (thin, thick):
        model = load(params)
        g = wall_geoms(model)[0]
        outer = math.hypot(*model.geom_pos[g][:2]) + model.geom_size[g][0]
        assert outer == pytest.approx(OUTER_RADIUS)


def test_walls_leave_no_gaps() -> None:
    params = ContainerParams(wall_thickness=0.006)
    model = load(params)
    tangential_half_length = model.geom_size[wall_geoms(model)[0]][1]
    centreline = 2 * math.pi * (OUTER_RADIUS - params.wall_thickness / 2)
    assert N_WALLS * 2 * tangential_half_length > centreline


def test_friction_applies_to_every_container_geom() -> None:
    model = load(ContainerParams(friction=0.3))
    np.testing.assert_allclose(model.geom_friction[container_geoms(model), 0], 0.3)


def test_centre_of_mass_offset_moves_the_body_centre_of_mass() -> None:
    model = load(ContainerParams(com_offset=0.015))
    assert model.body_ipos[model.body("container").id][0] == pytest.approx(0.015)


@pytest.mark.parametrize(
    "bad",
    [
        {"wall_thickness": 0.001},
        {"wall_thickness": 0.007},
        {"friction": 0.2},
        {"friction": 1.1},
        {"com_offset": -0.001},
        {"com_offset": 0.016},
        {"fill_level": -0.1},
        {"fill_level": 0.95},
    ],
)
def test_values_outside_design_ranges_are_rejected(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        ContainerParams(**bad)


def test_container_rests_upright_on_floor_for_one_second() -> None:
    model = load(ContainerParams(), floor=True)
    data = mujoco.MjData(model)
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    body = model.body("container").id
    z_axis = data.xmat[body].reshape(3, 3)[:, 2]
    assert z_axis[2] > math.cos(math.radians(1))
    assert abs(data.xpos[body][2]) < 0.002


def test_container_friction_decides_contact_friction() -> None:
    xml = (
        "<mujoco><worldbody>"
        '<geom name="floor" type="plane" size="1 1 0.01" friction="1.0 0.005 0.0001"/>'
        f"{container_body_xml(ContainerParams(friction=0.3))}"
        "</worldbody></mujoco>"
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(100):
        mujoco.mj_step(model, data)
    assert data.ncon > 0
    for contact in data.contact[: data.ncon]:
        assert contact.friction[0] == pytest.approx(0.3)
