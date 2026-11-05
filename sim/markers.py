"""Marker spheres that stand in for the liquid in the container

MuJoCo simulates no fluids. As in the exposé, the liquid is represented by small
spheres; a marker outside the container at the end of a trial counts as spilled.
Together the markers carry the mass of water filling the container to the fill
level, so the fill level changes the load the gripper has to hold

Markers are placed in square layers from the container's floor upwards. A layer is
added only if it fits completely below the fill height, so a fill too low for one
layer gives no markers
"""

import math

import mujoco

from sim.container import BOTTOM_HALF_THICKNESS, HEIGHT, OUTER_RADIUS, ContainerParams, inner_radius

MARKER_RADIUS = 0.005  # m
MARKER_GAP = 0.0005  # m, between neighbouring markers and from the walls and floor
LIQUID_DENSITY = 1000.0  # kg/m^3, water
MARKER_CONDIM = 1  # frictionless contacts: liquid barely sticks, and 5x faster to simulate
MARKER_PRIORITY = 2  # above the container's 1, so marker contacts use MARKER_CONDIM
MARKER_PREFIX = "marker"  # body names: marker0, marker1, ...
FLOOR = 2 * BOTTOM_HALF_THICKNESS  # m, top of the container's bottom disc

Point3 = tuple[float, float, float]


def _fill_height(params: ContainerParams) -> float:
    return params.fill_level * (HEIGHT - FLOOR)


def marker_positions(params: ContainerParams) -> list[Point3]:
    """Marker centres in the container frame (origin at the centre of its base)"""
    spacing = 2 * MARKER_RADIUS + MARKER_GAP
    reach = inner_radius(params) - MARKER_RADIUS - MARKER_GAP  # furthest centre from the axis
    n = math.floor(reach / spacing)
    layer = [
        (i * spacing, j * spacing)
        for i in range(-n, n + 1)
        for j in range(-n, n + 1)
        if math.hypot(i * spacing, j * spacing) <= reach
    ]
    top = FLOOR + _fill_height(params)
    positions: list[Point3] = []
    z = FLOOR + MARKER_GAP + MARKER_RADIUS
    while z + MARKER_RADIUS <= top:
        positions.extend((x, y, z) for x, y in layer)
        z += spacing
    return positions


def marker_mass(params: ContainerParams) -> float:
    """Mass of one marker, in kg: the liquid's mass shared equally between the markers"""
    count = len(marker_positions(params))
    if count == 0:
        return 0.0
    liquid = LIQUID_DENSITY * math.pi * inner_radius(params) ** 2 * _fill_height(params)
    return liquid / count


def marker_body_ids(model: mujoco.MjModel) -> list[int]:
    """Body ids of the markers, in placement order"""
    return [b for b in range(model.nbody) if model.body(b).name.startswith(MARKER_PREFIX)]


def count_escaped(model: mujoco.MjModel, data: mujoco.MjData) -> int:
    """Markers outside the container: beyond its outer radius, below its base or above its rim

    Measured in the container's frame, so a tilted container is handled correctly
    """
    container = model.body("container").id
    rot = data.xmat[container].reshape(3, 3)
    origin = data.xpos[container]
    escaped = 0
    for body in marker_body_ids(model):
        x, y, z = rot.T @ (data.xpos[body] - origin)
        if math.hypot(x, y) > OUTER_RADIUS or z < 0.0 or z > HEIGHT:
            escaped += 1
    return escaped


def container_tilt(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Angle in rad between the container's axis and the vertical"""
    z_axis = data.xmat[model.body("container").id].reshape(3, 3)[:, 2]
    return math.acos(max(-1.0, min(1.0, float(z_axis[2]))))
