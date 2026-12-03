"""Controller block registry: the race controller that turns the car's pose and a path into /drive.

race.launch.py asks this module, so a controller is swapped by one name:

    controller:=pure_pursuit   pure_pursuit_node on the raceline, or on /local_path when a planner runs (default)

Contract every controller node meets: it takes the car's pose in the map frame (pose_topic, a PoseStamped
from the localizer block), the path to follow (raceline.csv, or /local_path when a planner block runs) and
publishes AckermannDriveStamped on /drive. It stops the car when it has no pose or no path.

Adding a controller: a launch file in control/launch with the same arguments, one row in CONTROLLERS, and
its name in the controller:= description of race.launch.py. A controller with other arguments declares its
own tuple in `args`; race.launch passes exactly those.

No ROS imports here, so the choice can be tested on the host.
"""
from dataclasses import dataclass
from typing import Tuple

# race.launch arguments that pure pursuit takes (avoid is set from the planner block, not from the user)
PURSUIT_ARGS = (
    'track', 'pose_topic', 'speed_scale', 'max_speed', 'avoid',
    'adaptive_lookahead', 'adaptive_lookahead_cut', 'adaptive_lookahead_min_time',
    'max_lateral_accel', 'use_sim_time')


@dataclass(frozen=True)
class Controller:
    name: str
    launch_file: str            # in control/launch
    args: Tuple[str, ...]       # race.launch arguments passed to that launch file


CONTROLLERS = {
    'pure_pursuit': Controller('pure_pursuit', 'pure_pursuit.launch.py', PURSUIT_ARGS),
}


def resolve(name):
    """The controller block called `name` (race.launch's controller:=)."""
    if name not in CONTROLLERS:
        raise ValueError(f'controller must be one of {", ".join(CONTROLLERS)}, not {name!r}')
    return CONTROLLERS[name]
