"""Unit tests for control/planner_blocks.py (no ROS needed): python3 -m pytest ws/src/control/test/test_planner_blocks.py"""
import itertools
import re
from pathlib import Path

import pytest

from control.planner_blocks import COMMON_PARAMS, PLANNERS, node_params, resolve

SRC = Path(__file__).resolve().parents[2]   # ws/src


def legacy_planner(avoid, segments):
    """What race.launch.py did before the registry (obstacle_spliner in the launch file)."""
    if avoid not in ('true', '1'):
        return None
    return 'segments' if segments in ('true', '1') else 'spliner'


@pytest.mark.parametrize('avoid,segments', list(itertools.product(
    ['true', 'false', '1', '0', 'True'], ['true', 'false', '1', '0'])))
def test_old_switches_resolve_as_before(avoid, segments):
    # the old code matched exactly 'true' and '1' (after lower()) for avoid and segments
    expected = legacy_planner(avoid.lower(), segments.lower())
    got = resolve(avoid=avoid, segments=segments)
    assert got.name == (expected or 'none')


def test_defaults_are_no_planner():
    assert resolve().name == 'none'
    assert resolve().executable is None


def test_named_planners():
    assert resolve(planner='none').name == 'none'
    assert resolve(planner='spliner').executable == 'obstacle_spliner_node'
    assert resolve(planner='segments').executable == 'segment_planner_node'


def test_unknown_planner_is_an_error():
    with pytest.raises(ValueError, match='planner must be one of'):
        resolve(planner='overtake')


def test_planner_with_old_switch_is_an_error():
    with pytest.raises(ValueError):
        resolve(planner='spliner', avoid='true')
    with pytest.raises(ValueError):
        resolve(planner='segments', segments='true')


def test_node_params_match_the_old_launch_file():
    values = {'raceline_path': '/r.csv', 'map_yaml': '/m.yaml', 'pose_topic': '/localized_pose',
              'pass_line': True, 'speed_scale': 0.5}
    assert node_params(PLANNERS['spliner'], values) == {
        'raceline_path': '/r.csv', 'map_yaml': '/m.yaml', 'pose_topic': '/localized_pose', 'pass_line': True}
    assert node_params(PLANNERS['segments'], values) == {
        'raceline_path': '/r.csv', 'map_yaml': '/m.yaml', 'pose_topic': '/localized_pose',
        'pass_line': True, 'speed_scale': 0.5}


def test_every_planner_with_a_node_has_a_declared_entry_point():
    """Each planner's executable is a console_scripts entry in planning/setup.py."""
    setup = (SRC / 'planning' / 'setup.py').read_text()
    for planner in PLANNERS.values():
        if planner.executable:
            assert re.search(rf"'{planner.executable} = planning\.\w+:main'", setup), planner.executable

