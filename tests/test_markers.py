import itertools
import math

import pytest

from sim.container import BOTTOM_HALF_THICKNESS, HEIGHT, ContainerParams, inner_radius
from sim.markers import LIQUID_DENSITY, MARKER_RADIUS, marker_mass, marker_positions

FLOOR = 2 * BOTTOM_HALF_THICKNESS  # top of the container's bottom disc


def fill_height(params: ContainerParams) -> float:
    return params.fill_level * (HEIGHT - FLOOR)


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
