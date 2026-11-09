import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sim.container import HEIGHT, ContainerParams
from sim.proposal import ALLOWED_FIELDS, IMAGE_SIZE, proposal_fields, render_views, save_views
from sim.trial import sample_trial

HIDDEN_WORDS = ("fill", "friction", "com_", "wall", "mass", "marker", "stratum", "outcome", "cause")


def test_proposal_text_holds_exactly_the_allowed_fields() -> None:
    assert set(proposal_fields(sample_trial(14), 0.91)) == ALLOWED_FIELDS


def test_no_allowed_field_names_a_hidden_property() -> None:
    for field in ALLOWED_FIELDS:
        assert not any(word in field for word in HIDDEN_WORDS), field


def test_proposal_values_are_in_reader_units() -> None:
    trial = sample_trial(14)
    fields = proposal_fields(trial, 0.91)
    assert fields["grasp_height_cm"] == pytest.approx(
        trial.plan.grasp_height * HEIGHT * 100, abs=0.05
    )
    assert fields["axis_offset_cm"] == pytest.approx(trial.plan.axis_offset * 100, abs=0.05)
    assert fields["approach_yaw_deg"] == pytest.approx(
        math.degrees(trial.plan.approach_yaw), abs=0.05
    )
    distance = math.dist(trial.plan.start, trial.plan.target) * 100
    assert fields["transport_distance_cm"] == pytest.approx(distance, abs=0.05)
    assert fields["object_label"] == trial.object_label
    assert fields["confidence"] == 0.91


def test_obstacle_height_is_shown_only_when_there_is_an_obstacle() -> None:
    trial = sample_trial(14)
    without = proposal_fields(dataclasses.replace(trial, obstacle_height=None), 0.5)
    with_obstacle = proposal_fields(dataclasses.replace(trial, obstacle_height=0.12), 0.5)
    assert without["obstacle_height_cm"] is None
    assert with_obstacle["obstacle_height_cm"] == pytest.approx(12.0)


def test_views_show_the_scene_from_two_angles() -> None:
    views = render_views(sample_trial(14))
    assert set(views) == {"top", "side"}
    for image in views.values():
        assert image.shape == (IMAGE_SIZE[1], IMAGE_SIZE[0], 3)
        assert image.std() > 5  # not a blank image
    assert not np.array_equal(views["top"], views["side"])


def test_the_planned_path_is_drawn() -> None:
    trial = sample_trial(14)
    with_path, without_path = render_views(trial), render_views(trial, draw_path=False)
    assert not np.array_equal(with_path["top"], without_path["top"])


def test_images_do_not_depend_on_hidden_parameters() -> None:
    trial = sample_trial(14)
    empty = dataclasses.replace(trial, container=ContainerParams(fill_level=0.0))
    full = dataclasses.replace(
        trial,
        container=ContainerParams(
            fill_level=0.9, wall_thickness=0.002, friction=0.3, com_offset=0.015
        ),
    )
    a, b = render_views(empty), render_views(full)
    for view in a:
        np.testing.assert_array_equal(a[view], b[view])


def test_views_are_saved_as_png(tmp_path: Path) -> None:
    paths = save_views(sample_trial(14), tmp_path)
    assert sorted(p.name for p in paths) == ["trial_00014_side.png", "trial_00014_top.png"]
    for path in paths:
        with Image.open(path) as image:
            assert image.size == IMAGE_SIZE
