"""Planner block registry: which path the car follows and which node (if any) makes it.

race.launch.py asks this module, so a planner is swapped by one name and nothing else changes:

    planner:=none      follow the raceline, no avoidance (default)
    planner:=spliner   obstacle_spliner_node: the raceline shifted sideways around obstacles the map did not have
    planner:=segments  segment_planner_node: minimum-time overtaking segments

Contract every planner node meets: it takes the raceline (raceline_path), the map (map_yaml) and the pose
(pose_topic), and publishes /local_path, one point per raceline point. pure_pursuit follows /local_path
instead of the raceline whenever a planner other than none is running.

Planned extension: a planner that reasons about obstacles as objects (the predictive spliner on the
ForzaETH-style Obstacle/Wpnt messages) takes an obstacle array as a second input. The output stays one path
on /local_path, so the controller side does not change.

The old switches still work: avoid:=true means spliner, avoid:=true segments:=true means segments. Give
either planner:= or avoid:=/segments:=, not both.

No ROS imports here, so the choice can be tested on the host.
"""
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class Planner:
    name: str
    executable: Optional[str]          # console_scripts entry of the node, None = no node
    params: Tuple[str, ...] = ()       # launch values passed to the node besides the common ones


PLANNERS = {
    'none': Planner('none', None),
    'spliner': Planner('spliner', 'obstacle_spliner_node', ('pass_line',)),
    'segments': Planner('segments', 'segment_planner_node', ('pass_line', 'speed_scale')),
}

COMMON_PARAMS = ('raceline_path', 'map_yaml', 'pose_topic')


def _true(value):
    return str(value).lower() in ('true', '1')


def resolve(planner='', avoid='false', segments='false'):
    """The planner to run, from the launch args (strings, as launch passes them).

    planner: a name in PLANNERS, or '' to derive it from the old switches.
    avoid, segments: 'true' / 'false' (also '1' / '0').
    """
    if planner:
        if planner not in PLANNERS:
            raise ValueError(f'planner must be one of {", ".join(PLANNERS)}, not {planner!r}')
        if _true(avoid) or _true(segments):
            raise ValueError('give planner:= alone, not together with avoid:= or segments:=')
        return PLANNERS[planner]
    if not _true(avoid):
        return PLANNERS['none']
    return PLANNERS['segments' if _true(segments) else 'spliner']


def node_params(planner, values):
    """Node parameters for a planner, from a dict of launch values (keys: COMMON_PARAMS + planner.params).

    Values are passed through as given; the launch file converts them to the node's types.
    """
    return {key: values[key] for key in COMMON_PARAMS + planner.params}
