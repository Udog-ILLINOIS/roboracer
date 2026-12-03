"""Unit tests for control/controller_blocks.py (no ROS needed): python3 -m pytest ws/src/control/test/test_controller_blocks.py"""
from pathlib import Path

import pytest

from control.controller_blocks import CONTROLLERS, PURSUIT_ARGS, resolve

CONTROL = Path(__file__).resolve().parents[1]   # ws/src/control


def test_default_controller_is_pure_pursuit():
    assert resolve('pure_pursuit') is CONTROLLERS['pure_pursuit']


def test_unknown_controller_is_an_error():
    with pytest.raises(ValueError, match='controller must be one of pure_pursuit'):
        resolve('map')


@pytest.mark.parametrize('controller', list(CONTROLLERS.values()), ids=lambda c: c.name)
def test_launch_file_exists(controller):
    assert (CONTROL / 'launch' / controller.launch_file).is_file()


@pytest.mark.parametrize('controller', list(CONTROLLERS.values()), ids=lambda c: c.name)
def test_controller_takes_the_contract_arguments(controller):
    # every controller gets the pose topic and the track (its path), and says whether to follow /local_path
    assert {'track', 'pose_topic', 'avoid'} <= set(controller.args)


def test_pure_pursuit_args_are_the_ones_race_launch_passes():
    # the args race.launch used to pass pure_pursuit, in the same set
    assert set(PURSUIT_ARGS) == {
        'track', 'pose_topic', 'speed_scale', 'max_speed', 'avoid',
        'adaptive_lookahead', 'adaptive_lookahead_cut', 'adaptive_lookahead_min_time',
        'max_lateral_accel', 'use_sim_time'}
