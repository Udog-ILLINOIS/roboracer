"""Race a mapped track: localization + pure pursuit on its raceline.

    ros2 launch control race.launch.py track:=<name> [speed_scale:=0.5] [max_speed:=0.0] [pose_topic:=/localized_pose]
        [controller:=pure_pursuit] [planner:=none|spliner|segments] [avoid:=false] [localizer:=cartographer|mcl] [adaptive_lookahead:=true]
        [adaptive_lookahead_cut:=0.1] [adaptive_lookahead_min_time:=0.25] [max_lateral_accel:=9.5] [use_sim_time:=false]

Needs tracks/<name>/map.pbstream (map.yaml for localizer:=mcl) and raceline.csv (ws/scripts/map_track.sh
<name>), and the car at the pose mapping started from (ws/scripts/race.sh resets the sim car there).
/localized_pose is published once the localizer has localized (Cartographer: localization_gate; mcl: the
particle cloud has converged), so the car waits for that. localizer:=mcl is the particle filter
(perception mcl.launch.py); the default is Cartographer pure localization.
controller:= picks the controller block (control/controller_blocks.py); pure_pursuit is the only one so far.
planner:= picks the planner block (control/planner_blocks.py): none (follow the raceline, the default),
spliner (planning's obstacle_spliner_node: the raceline shifted around obstacles the map did not have) or
segments (planning's segment_planner_node: minimum-time overtaking segments). With a planner other than none,
pure pursuit follows its /local_path instead of the raceline (stopping when there is none).
The old switches still work: avoid:=true is planner:=spliner, avoid:=true segments:=true is planner:=segments.
pass_line:=false (with a planner) goes round obstacles on the eased shift instead of the solved pass line.
adaptive_lookahead:=true (the default) caps pure pursuit's lookahead by the curvature of the raceline ahead (see
pure_pursuit_node), for tight corners at full speed.
use_sim_time:=true runs every node (the included launches' too) on /clock: the AutoDRIVE sim's time, published
by its fast_bridge started with use_sim_time:=true. Off by default: the real car runs on the wall clock.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node, SetParameter
from launch_ros.substitutions import FindPackageShare

from control.controller_blocks import resolve as resolve_controller
from control.planner_blocks import node_params, resolve
from perception.localizer_blocks import resolve as resolve_localizer
from perception.tracks import track_dir


def localizer_block(context):
    """The localizer block that localizer:= picks (perception/localizer_blocks.py).

    An unknown name shuts the launch down with the list of choices, so no localizer starts.
    """
    try:
        localizer = resolve_localizer(LaunchConfiguration('localizer').perform(context))
    except ValueError as error:
        return [LogInfo(msg=str(error)), EmitEvent(event=Shutdown(reason=str(error)))]
    return [IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('perception'), 'launch', localizer.launch_file]),
        launch_arguments=[(a, LaunchConfiguration(a)) for a in localizer.args])]


def controller_and_planner(context):
    """The controller block (controller:=) and the planner block that planner:= (or avoid:=/segments:=) picks."""
    try:
        resolve_localizer(LaunchConfiguration('localizer').perform(context))
    except ValueError:
        return []   # localizer_block has shut the launch down: start nothing
    controller = resolve_controller(LaunchConfiguration('controller').perform(context))
    planner = resolve(**{a: LaunchConfiguration(a).perform(context) for a in ('planner', 'avoid', 'segments')})
    # the controller follows /local_path exactly when a planner node runs
    follows_local_path = 'true' if planner.executable else 'false'
    pursuit = IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare('control'), 'launch', controller.launch_file]),
        launch_arguments=[(a, LaunchConfiguration(a)) for a in controller.args if a != 'avoid']
        + [('avoid', follows_local_path)])
    if planner.executable is None:
        return [pursuit]

    d = track_dir(LaunchConfiguration('track').perform(context))
    values = {
        'raceline_path': os.path.join(d, 'raceline.csv'),
        'map_yaml': os.path.join(d, 'map.yaml'),
        'pose_topic': LaunchConfiguration('pose_topic'),
    }
    if 'pass_line' in planner.params:
        values['pass_line'] = LaunchConfiguration('pass_line').perform(context).lower() in ('true', '1')
    if 'speed_scale' in planner.params:
        values['speed_scale'] = float(LaunchConfiguration('speed_scale').perform(context))
    node = Node(package='planning', executable=planner.executable, output='screen',
                parameters=[node_params(planner, values)])
    return [pursuit, node]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='false',
                              description="true: every node runs on the sim's /clock (AutoDRIVE fast_bridge publishes it); "
                                          'false (the real car): wall clock'),
        # first: a global parameter for every node after it, the included launches' too
        SetParameter(name='use_sim_time', value=LaunchConfiguration('use_sim_time')),
        DeclareLaunchArgument('track', description='track name under ws/tracks/'),
        DeclareLaunchArgument('pose_topic', default_value='/localized_pose',
                              description="a localizer's PoseStamped in the map frame"),
        DeclareLaunchArgument('speed_scale', default_value='0.5', description='drive speed = raceline vx * speed_scale'),
        DeclareLaunchArgument('max_speed', default_value='0.0', description='cap on the drive speed [m/s], 0 = no cap'),
        DeclareLaunchArgument('controller', default_value='pure_pursuit',
                              description='the race controller (control/controller_blocks.py): pure_pursuit'),
        DeclareLaunchArgument('planner', default_value='',
                              description='none, spliner or segments (control/planner_blocks.py); empty = from avoid:= and segments:='),
        DeclareLaunchArgument('avoid', default_value='false',
                              description='avoid obstacles the map did not have (obstacle_spliner_node); same as planner:=spliner'),
        DeclareLaunchArgument('segments', default_value='false',
                              description='with avoid: minimum-time overtaking segments (segment_planner_node) instead of the spliner'),
        DeclareLaunchArgument('pass_line', default_value='true',
                              description='with a planner: pass line (solved around the obstacle, back onto the raceline); false: the eased shift'),
        DeclareLaunchArgument('localizer', default_value='cartographer',
                              description='localizer block (perception/localizer_blocks.py): cartographer (default) or mcl'),
        DeclareLaunchArgument('adaptive_lookahead', default_value='true',
                              description='cap the lookahead by the curvature of the raceline'),
        DeclareLaunchArgument('adaptive_lookahead_cut', default_value='0.1',
                              description='with adaptive_lookahead: corner cut [m], lookahead <= sqrt(2 cut / kappa)'),
        DeclareLaunchArgument('adaptive_lookahead_min_time', default_value='0.25',
                              description='with adaptive_lookahead: but lookahead >= min_time x speed [s]'),
        DeclareLaunchArgument('max_lateral_accel', default_value='9.5',
                              description='grip limit [m/s^2]: speed capped so v^2 tan|steering| / wheelbase stays below; 0 = off'),
        OpaqueFunction(function=localizer_block),
        OpaqueFunction(function=controller_and_planner),
    ])
