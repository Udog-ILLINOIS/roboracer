"""Localizer block registry: which localizer gives the car's pose in the map frame.

race.launch.py asks this module, so a localizer is swapped by one name:

    localizer:=cartographer   Cartographer pure localization on map.pbstream, relayed by localization_gate (default)
    localizer:=mcl            Monte Carlo particle filter (mcl_node) on map.yaml

Contract every localizer meets: it publishes /localized_pose (geometry_msgs/PoseStamped, map frame) once it
has localized, and the TF map -> odom. Only one localizer runs at a time (both publish map -> odom).

Adding a localizer: a launch file in perception/launch with the same arguments, the node that publishes
/localized_pose, and one row in LOCALIZERS. The map it loads is named in map_file.

No ROS imports here, so the choice can be tested on the host.
"""
from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Localizer:
    name: str
    launch_file: str            # in perception/launch
    args: Tuple[str, ...]       # race.launch arguments passed to that launch file
    map_file: str               # the map under tracks/<name>/ that it loads


LOCALIZERS = {
    'cartographer': Localizer('cartographer', 'localization.launch.py', ('track', 'use_sim_time'), 'map.pbstream'),
    'mcl': Localizer('mcl', 'mcl.launch.py', ('track', 'use_sim_time'), 'map.yaml'),
}


def resolve(name):
    """The localizer block called `name` (race.launch's localizer:=)."""
    if name not in LOCALIZERS:
        raise ValueError(f'localizer must be one of {", ".join(LOCALIZERS)}, not {name!r}')
    return LOCALIZERS[name]
