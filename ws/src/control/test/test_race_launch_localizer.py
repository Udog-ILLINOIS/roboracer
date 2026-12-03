"""localizer:= through the real race.launch functions (ROS launch: runs in the club container, skipped on the host).

Unlike the registry tests, this does not stub launch: it loads race.launch.py, runs its real OpaqueFunction
callables on a real LaunchContext, the way `ros2 launch` does.
"""
import importlib.util
from pathlib import Path

import pytest

try:
    # not importorskip('launch'): control/launch is a folder that Python can read as a namespace package
    from launch import LaunchContext
    from launch.actions import IncludeLaunchDescription
except ImportError:
    pytest.skip('needs ROS launch (the club container)', allow_module_level=True)

RACE_LAUNCH = Path(__file__).resolve().parents[1] / 'launch' / 'race.launch.py'


def _race():
    spec = importlib.util.spec_from_file_location('race_launch', RACE_LAUNCH)
    race = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(race)
    return race


def _context(**launch_configurations):
    context = LaunchContext()
    context.launch_configurations.update(launch_configurations)
    return context


@pytest.mark.parametrize('localizer', ['cartographer', 'mcl'])
def test_known_localizer_includes_its_launch_file(localizer):
    (include,) = _race().localizer_block(_context(localizer=localizer))
    assert isinstance(include, IncludeLaunchDescription)


def test_unknown_localizer_raises_with_the_choices():
    with pytest.raises(ValueError, match="cartographer, mcl, not 'bogus'"):
        _race().localizer_block(_context(localizer='bogus'))


def test_unknown_localizer_starts_no_controller_or_planner():
    context = _context(localizer='bogus', controller='pure_pursuit', planner='none', track='porto')
    assert _race().controller_and_planner(context) == []
