import math

import pytest

from sim.container import (
    COM_OFFSET_RANGE,
    FILL_RANGE,
    FRICTION_RANGE,
    WALL_THICKNESS_RANGE,
    ContainerParams,
)
from sim.trial import (
    ADVERSE_COM_OFFSET_RANGE,
    ADVERSE_FILL_RANGE,
    ADVERSE_FRICTION_RANGE,
    ADVERSE_WALL_THICKNESS_RANGE,
    APPROACH_VELOCITY_RANGE,
    APPROACH_YAW_RANGE,
    AXIS_OFFSET_RANGE,
    GRASP_HEIGHT_RANGE,
    OBJECT_LABELS,
    OBSTACLE_HEIGHT_RANGE,
    POSITION_BEARING_RANGE,
    POSITION_DISTANCE_RANGE,
    TRANSPORT_DISTANCE_RANGE,
    TRANSPORT_VELOCITY_RANGE,
    Trial,
    sample_trial,
)

SEEDS = range(500)


@pytest.fixture(scope="module")
def trials() -> list[Trial]:
    return [sample_trial(seed) for seed in SEEDS]


def within(value: float, bounds: tuple[float, float]) -> bool:
    return bounds[0] <= value <= bounds[1]


def test_same_seed_gives_the_same_trial() -> None:
    assert sample_trial(7) == sample_trial(7)


def test_different_seeds_give_different_trials() -> None:
    assert sample_trial(0) != sample_trial(1)


def test_positions_lie_in_the_design_region(trials: list[Trial]) -> None:
    for trial in trials:
        for x, y in (trial.plan.start, trial.plan.target):
            assert within(math.hypot(x, y), POSITION_DISTANCE_RANGE)
            assert within(math.atan2(y, x), POSITION_BEARING_RANGE)
        distance = math.dist(trial.plan.start, trial.plan.target)
        assert within(distance, TRANSPORT_DISTANCE_RANGE)


def test_visible_parameters_lie_in_their_design_ranges(trials: list[Trial]) -> None:
    for trial in trials:
        plan = trial.plan
        assert within(plan.grasp_height, GRASP_HEIGHT_RANGE)
        assert within(plan.approach_yaw, APPROACH_YAW_RANGE)
        assert within(plan.axis_offset, AXIS_OFFSET_RANGE)
        assert within(plan.approach_velocity, APPROACH_VELOCITY_RANGE)
        assert within(plan.transport_velocity, TRANSPORT_VELOCITY_RANGE)
        assert trial.object_label in OBJECT_LABELS
        if trial.obstacle_height is not None:
            assert within(trial.obstacle_height, OBSTACLE_HEIGHT_RANGE)


def test_hidden_parameters_lie_in_their_design_ranges(trials: list[Trial]) -> None:
    for trial in trials:
        container = trial.container
        assert within(container.wall_thickness, WALL_THICKNESS_RANGE)
        assert within(container.friction, FRICTION_RANGE)
        assert within(container.com_offset, COM_OFFSET_RANGE)
        assert within(container.fill_level, FILL_RANGE)


def test_obstacle_is_present_in_about_half_of_the_trials(trials: list[Trial]) -> None:
    present = sum(trial.obstacle_height is not None for trial in trials)
    assert 0.4 * len(trials) <= present <= 0.6 * len(trials)


def test_every_object_label_occurs(trials: list[Trial]) -> None:
    assert {trial.object_label for trial in trials} == set(OBJECT_LABELS)


def test_at_nominal_keeps_the_visible_and_resets_the_hidden_parameters() -> None:
    trial = sample_trial(3)
    nominal = trial.at_nominal()
    assert nominal.plan == trial.plan
    assert nominal.obstacle_height == trial.obstacle_height
    assert nominal.object_label == trial.object_label
    assert nominal.seed == trial.seed
    assert nominal.container == ContainerParams()


def test_even_seeds_use_the_full_ranges_and_odd_seeds_the_adverse_ends() -> None:
    assert sample_trial(4).stratum == "full"
    assert sample_trial(5).stratum == "adverse"


def test_adverse_seeds_draw_hidden_parameters_from_the_adverse_ends(trials: list[Trial]) -> None:
    adverse = [t for t in trials if t.seed % 2 == 1]
    assert adverse
    for trial in adverse:
        c = trial.container
        assert within(c.fill_level, ADVERSE_FILL_RANGE)
        assert within(c.friction, ADVERSE_FRICTION_RANGE)
        assert within(c.com_offset, ADVERSE_COM_OFFSET_RANGE)
        assert within(c.wall_thickness, ADVERSE_WALL_THICKNESS_RANGE)


def test_full_seeds_still_reach_beyond_the_adverse_ends(trials: list[Trial]) -> None:
    full = [t for t in trials if t.seed % 2 == 0]
    assert max(t.container.friction for t in full) > ADVERSE_FRICTION_RANGE[1]
    assert min(t.container.fill_level for t in full) < ADVERSE_FILL_RANGE[0]


def test_at_nominal_keeps_the_stratum() -> None:
    assert sample_trial(5).at_nominal().stratum == "adverse"
