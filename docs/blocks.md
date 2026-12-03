# Blocks: swapping the planner, controller and localizer

The race stack (`ros2 launch control race.launch.py`) is built from three blocks. Each block is a
registry: one table that names the implementations, the launch file or node each one runs, and the
arguments it takes. `race.launch.py` asks the registry and nothing else changes.

| Block | Registry | Picked by | Choices today |
|---|---|---|---|
| Localizer | `ws/src/perception/perception/localizer_blocks.py` | `localizer:=` | `cartographer` (default), `mcl` |
| Controller | `ws/src/control/control/controller_blocks.py` | `controller:=` | `pure_pursuit` (default) |
| Planner | `ws/src/control/control/planner_blocks.py` | `planner:=` (or the old `avoid:=`, `segments:=`) | `none` (default), `spliner`, `segments` |

The registries import no ROS code, so `pytest` runs them on any machine. The launch wiring needs ROS.

## Contracts

Each block has one job and one input and output. Anything that meets the contract can take its place.

- **Localizer** publishes `/localized_pose` (`geometry_msgs/PoseStamped`, map frame) once it has
  localized, plus the TF `map -> odom`. Only one localizer runs at a time, because both publish that TF.
- **Controller** takes the car's pose (`pose_topic`, from the localizer), the path to follow
  (`raceline.csv`, or `/local_path` when a planner runs) and publishes `AckermannDriveStamped` on `/drive`.
  It stops the car when it has no pose or no path.
- **Planner** takes the raceline (`raceline_path`), the map (`map_yaml`) and the pose (`pose_topic`) and
  publishes `/local_path`, one point per raceline point. The controller follows `/local_path` whenever a
  planner other than `none` is running. A planner may take extra inputs; the predictive spliner
  (obstacle messages) is planned that way, with the same output.

## Swapping a block

Pick the name in the launch command. The registry does the rest:

```bash
ros2 launch control race.launch.py track:=porto localizer:=mcl planner:=spliner
```

- `planner:=` replaces `avoid:=` and `segments:=`. `avoid:=true` still means `spliner`, and
  `avoid:=true segments:=true` still means `segments`. Give `planner:=` alone, not together with the old switches.
- An unknown name is an error that lists the choices.
- `pass_line:=false` (with a planner) selects the eased shift instead of the solved pass line.

## Adding a block

Adding a localizer, a controller or a planner is the same three steps.

1. **Write the node** (or reuse one). For a planner, add a `console_scripts` entry in `planning/setup.py`.
   For a localizer or controller, add the launch file if it is new. Keep to the contract above.
2. **Add one row** to the registry: the name, the launch file or node, and the arguments or parameters
   it takes. A planner row lists its extra launch params (`params`); a controller row lists the
   `race.launch` arguments it takes (`args`); a localizer row lists its `args` and the `map_file` it loads.
3. **Add a test** in the package's `test/` folder. The registry tests already cover the basics; add the
   checks for the new row (for example, that its launch file exists and that its node publishes the contract
   topic). Then add the name to the `race.launch.py` description if it is user-facing.

The registries hold the list of names, and `race.launch.py` looks each one up there. A new row is enough for
the localizer and controller choices. A new planner also needs its `console_scripts` entry, because its node has to be installed.

## Checks

- Host (no ROS): `python3 -m pytest ws/src/control/test/test_planner_blocks.py ws/src/control/test/test_controller_blocks.py ws/src/perception/test/test_localizer_blocks.py`
- Container (ROS, the club image): `ros2 launch control race.launch.py` with the defaults must start the same
  nodes and arguments as before. A new block is checked by running it once on a mapped track with the sim (through the tester).

## What is not a block yet

- The bridge (`autodrive_bridge`) and the mapping pipeline (`map_track.sh`, `save_map`) are fixed. They are not swappable today.
- The mapping-lap drivers (`wall_follow`, `disparity_gap`, `follow_the_gap`) are separate launch files, not part of `race.launch`.
- Designer-owned planning code (`segment_planner_node`, `obstacle_spliner_node` and their helpers) is wrapped through the planner registry, not changed by it.
