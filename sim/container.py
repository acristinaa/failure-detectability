"""Open cylindrical container: a bottom disc plus a ring of overlapping wall boxes
Ported from ego2robot's BowlObject (robosuite) to plain MJCF. Sizes and parameter
ranges come from docs/design.md
All container geoms have priority 1, so in every contact (fingers, table, obstacle)
MuJoCo uses the container's friction. Without it, MuJoCo takes the larger of the two
frictions, and the finger pads' 1.0 would override the hidden friction parameter.
"""

import math
from dataclasses import dataclass

OUTER_RADIUS = 0.03  # m
HEIGHT = 0.10  # m
N_WALLS = 20
BOTTOM_HALF_THICKNESS = 0.003  # m
MASS = 0.10  # kg, empty container
WALL_OVERLAP = 1.08  # each wall box is 8% longer than its arc, so neighbours overlap

WALL_THICKNESS_RANGE = (0.002, 0.006)  # m
FRICTION_RANGE = (0.3, 1.0)
COM_OFFSET_RANGE = (0.0, 0.015)  # m
FILL_RANGE = (0.0, 0.9)  # fraction of the inner height


def _check(name: str, value: float, bounds: tuple[float, float]) -> None:
    low, high = bounds
    if not low <= value <= high:
        raise ValueError(f"{name}={value} is outside [{low}, {high}]")


@dataclass(frozen=True)
class ContainerParams:
    """Hidden container parameters. Defaults are the nominal values from docs/design.md"""

    wall_thickness: float = 0.004
    friction: float = 0.8
    com_offset: float = 0.0
    fill_level: float = 0.5

    def __post_init__(self) -> None:
        _check("wall_thickness", self.wall_thickness, WALL_THICKNESS_RANGE)
        _check("friction", self.friction, FRICTION_RANGE)
        _check("com_offset", self.com_offset, COM_OFFSET_RANGE)
        _check("fill_level", self.fill_level, FILL_RANGE)


def inner_radius(params: ContainerParams) -> float:
    return OUTER_RADIUS - params.wall_thickness


def container_body_xml(params: ContainerParams, name: str = "container") -> str:
    """MJCF <body> for the container, origin at the centre of its base

    Mass and inertia are set explicitly (thin-walled cylinder) so that the centre of
    mass can be shifted along x by params.com_offset without changing the geometry
    """
    t = params.wall_thickness
    r_wall = OUTER_RADIUS - t / 2  # wall centreline
    half_arc = math.pi * r_wall / N_WALLS * WALL_OVERLAP
    contact = f'friction="{params.friction} 0.005 0.0001" priority="1"'

    i_zz = MASS * OUTER_RADIUS**2
    i_xx = MASS * (OUTER_RADIUS**2 / 2 + HEIGHT**2 / 12)

    geoms = [
        f'<geom name="{name}_bottom" type="cylinder" '
        f'size="{r_wall} {BOTTOM_HALF_THICKNESS}" pos="0 0 {BOTTOM_HALF_THICKNESS}" '
        f"{contact}/>"
    ]
    for i in range(N_WALLS):
        a = 2 * math.pi * i / N_WALLS
        geoms.append(
            f'<geom name="{name}_wall{i}" type="box" '
            f'size="{t / 2} {half_arc} {HEIGHT / 2}" '
            f'pos="{r_wall * math.cos(a)} {r_wall * math.sin(a)} {HEIGHT / 2}" '
            f'quat="{math.cos(a / 2)} 0 0 {math.sin(a / 2)}" {contact}/>'
        )
    return (
        f'<body name="{name}">'
        f"<freejoint/>"
        f'<inertial pos="{params.com_offset} 0 {HEIGHT / 2}" mass="{MASS}" '
        f'diaginertia="{i_xx} {i_xx} {i_zz}"/>' + "".join(geoms) + "</body>"
    )
