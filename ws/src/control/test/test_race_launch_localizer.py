"""localizer:= through the real race.launch description (ROS launch: runs in the club container, skipped on the host).

Unlike the registry tests, this does not stub launch: it builds race.launch's real LaunchDescription, takes the
localizer_block OpaqueFunction out of it and runs it on a real LaunchContext, the way `ros2 launch` does.
"""
import importlib.util
from pathlib import Path

import pytest

try:
    # not importorskip('launch'): control/launch is a folder that Python can read as a namespace package
    from launch import LaunchContext
    from launch.actions import EmitEvent, IncludeLaunchDescription, LogInfo, OpaqueFunction
    from launch.events import Shutdown
except ImportError:
    pytest.skip('needs ROS launch (the club container)', allow_module_level=True)

RACE_LAUNCH = Path(__file__).resolve().parents[1] / 'launch' / 'race.launch.py'


def _localizer_block():
    spec = importlib.util.spec_from_file_location('race_launch', RACE_LAUNCH)
    race = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(race)
    entities = race.generate_launch_description().entities
    (block,) = [e.function for e in entities if isinstance(e, OpaqueFunction) and e.function.__name__ == 'localizer_block']
    return block


def _run(localizer):
    context = LaunchContext()
    context.launch_configurations['localizer'] = localizer
    return _localizer_block()(context)


@pytest.mark.parametrize('localizer', ['cartographer', 'mcl'])
def test_known_localizer_includes_its_launch_file(localizer):
    (include,) = _run(localizer)
    assert isinstance(include, IncludeLaunchDescription)


def test_unknown_localizer_shuts_the_launch_down_and_includes_nothing():
    actions = _run('bogus')
    assert not any(isinstance(a, IncludeLaunchDescription) for a in actions)
    assert isinstance(actions[0], LogInfo)
    shutdowns = [a for a in actions if isinstance(a, EmitEvent)]
    assert len(shutdowns) == 1 and isinstance(shutdowns[0].event, Shutdown)
