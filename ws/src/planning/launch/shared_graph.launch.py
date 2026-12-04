"""Bring up the shared overtaking graph on a mapped track.

    ros2 launch planning shared_graph.launch.py track:=<name>
        [localizer:=cartographer|mcl|external] [state:=GB_TRACK|TRAILING|OVERTAKE]
        [use_sim_time:=true] [opponent_mode:=constant_speed] [opponent_speed:=2.0]
        [opponent_s0:=5.0] [opponent_d:=0.0] [opponent_seed:=0] [opponent_max_range:=10.0]
        [tracker:=true|false] [gp:=none|dense] [opponent_truth_topic:=]
        [detector:=fake|oracle] [sim_only:=true] [oracle_truth_topic:=/autodrive/roboracer_2/odom]
        [oracle_truth_source:=topic|ctl] [oracle_ctl_host:=127.0.0.1] [oracle_ctl_port:=4580]

Starts, in one launch:

    localizer                       perception localization.launch.py (Cartographer +
                                    localization_gate) or mcl.launch.py -> /localized_pose
    global_waypoints_publisher_node tracks/<track>/raceline.csv -> /global_waypoints,
                                    /global_waypoints_scaled (latched)
    state_machine_stub_node         fixed `state` -> /state_machine (a stand-in)
    frenet_state_node               /localized_pose + /odom -> /car_state/odom_frenet
    fake_opponent_node              -> /perception/detections (its Marker moved to
                                    /fake_opponent/marker: opponent_trajectory_node
                                    publishes a MarkerArray on /opponent_marker, and two
                                    types on one topic breaks every subscriber)
    obstacle_tracker_node           /perception/detections -> /perception/obstacles
    opponent_trajectory_node        -> /proj_opponent_trajectory
    dense_gp_opp_traj_node          -> /opponent_trajectory (gp:=dense only)
    predictor_opponent_trajectory_node -> /opponent_trajectory
    update_waypoints_node           -> /global_waypoints_updated
    collision_prediction_node       -> /collision_prediction/obstacles, .../force_trailing

THE LOCALIZER IS REQUIRED. frenet_state_node consumes /localized_pose only, and
every planner here waits on its output. There is no 'none' option and no
fallback to /tracked_pose (AGENTS.md: racing consumes the gated pose).
cartographer needs tracks/<track>/map.pbstream, mcl needs map.yaml, and both
need sensors: the AutoDRIVE bridge (autodrive_bridge autodrive_launch.py) or the
car. localizer:=external starts none, for when one is already running, e.g. under
race.launch.py, or when a test publishes /localized_pose itself. Never run two.
With no pose arriving, frenet_state_node logs an ERROR every 5 s saying so.

THE TRACKER (tracker:=true, the default) stands where a real detector's tracker
will: the planners consume tracked obstacles, whose ids, velocities, variances
and is_static come from obstacle_tracker_node, not from the fake publisher. Both
opponent_trajectory and collision_prediction discard obstacles whose is_static
is True, so the tracker's classification decides whether they see the opponent.
Every field of the fake's own output except the position and footprint is
ignored. tracker:=false wires fake_opponent_node straight to
/perception/obstacles, as before, with its ground-truth vs, vd and is_static.

THE MAIN GP (gp:=none, the default) is the one part that differs between the
comparison branches, so this shared graph starts none by default, and then
predictor_opponent_trajectory and collision_prediction wait forever for an
/opponent_trajectory. gp:=dense starts Predictive Spliner's dense GP
(dense_gp_opp_traj_node). It publishes after the opponent's first half lap, and
collision_prediction's force_trailing clears only from its whole lap on.

NOTHING HERE DRIVES. No node in this graph publishes /drive; the car stays where
it is unless a controller is started separately (race.launch.py, with
localizer:=external here so the localizer is not started twice).
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue

from perception.tracks import track_dir, tracks_dir
from planning.launch_helpers import localizer


def graph(context):
    track = LaunchConfiguration('track').perform(context)
    d = track_dir(track)
    for f in ('raceline.csv', 'centerline.csv'):
        if not os.path.isfile(os.path.join(d, f)):
            raise RuntimeError(f'{os.path.join(d, f)} not found; map and plan the track first '
                               f'(scripts/map_track.sh {track})')

    track_params = {'tracks_dir': tracks_dir(), 'track_name': track, 'reference': 'raceline'}
    tracked = LaunchConfiguration('tracker').perform(context).lower()
    if tracked not in ('true', 'false'):
        raise RuntimeError(f'tracker must be true or false, got {tracked!r}')
    tracked = tracked == 'true'
    gp = LaunchConfiguration('gp').perform(context).lower()
    if gp not in ('none', 'dense'):
        raise RuntimeError(f'gp must be none or dense, got {gp!r}')
    detector = LaunchConfiguration('detector').perform(context).lower()
    if detector not in ('fake', 'oracle'):
        raise RuntimeError(f'detector must be fake or oracle, got {detector!r}')
    if detector == 'oracle':
        # SIM ONLY: the oracle publishes another car's ground truth as a detection.
        if LaunchConfiguration('sim_only').perform(context).lower() != 'true':
            raise RuntimeError('detector:=oracle is SIM ONLY (ground truth as a detection); '
                               'pass sim_only:=true, and only in the simulator')
        if not tracked:
            raise RuntimeError('detector:=oracle needs tracker:=true: it feeds /perception/detections')

    def node(executable, extra=None):
        return Node(package='planning', executable=executable, output='screen',
                    parameters=[{**track_params, **(extra or {})}])

    def plain(executable, params):
        return Node(package='planning', executable=executable, output='screen',
                    parameters=[params])

    opponent = {
        'mode': LaunchConfiguration('opponent_mode'),
        'speed': ParameterValue(LaunchConfiguration('opponent_speed'), value_type=float),
        's0': ParameterValue(LaunchConfiguration('opponent_s0'), value_type=float),
        'd': ParameterValue(LaunchConfiguration('opponent_d'), value_type=float),
        'seed': ParameterValue(LaunchConfiguration('opponent_seed'), value_type=int),
        'max_range': ParameterValue(LaunchConfiguration('opponent_max_range'), value_type=float),
        'marker_topic': '/fake_opponent/marker',
        # Evaluation only (fake_opponent_node TRUTH): empty, the default, publishes nothing.
        'truth_topic': LaunchConfiguration('opponent_truth_topic'),
        'out_topic': '/perception/detections' if tracked else '/perception/obstacles',
    }
    tracker = [node('obstacle_tracker_node', {'in_topic': '/perception/detections',
                                              'out_topic': '/perception/obstacles'})]
    return [
        node('global_waypoints_publisher_node'),
        plain('state_machine_stub_node', {'state': LaunchConfiguration('state')}),
        node('frenet_state_node'),
        *([node('fake_opponent_node', opponent)] if detector == 'fake' else
          [node('oracle_detector_node', {'sim_only': True,
                                         'truth_source': LaunchConfiguration('oracle_truth_source'),
                                         'truth_topic': LaunchConfiguration('oracle_truth_topic'),
                                         'ctl_host': LaunchConfiguration('oracle_ctl_host'),
                                         'ctl_port': LaunchConfiguration('oracle_ctl_port'),
                                         'out_topic': '/perception/detections'})]),
        *(tracker if tracked else []),
        node('opponent_trajectory_node'),
        *([node('dense_gp_opp_traj_node')] if gp == 'dense' else []),
        node('predictor_opponent_trajectory_node'),
        # update_waypoints takes no track: it works on the waypoints it receives.
        plain('update_waypoints_node', {}),
        node('collision_prediction_node'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('track', description='track name under ws/tracks/'),
        DeclareLaunchArgument('localizer', default_value='cartographer',
                              description='cartographer | mcl | external (one already running)'),
        DeclareLaunchArgument('state', default_value='GB_TRACK',
                              description='the stand-in state machine\'s fixed state: '
                                          'GB_TRACK | TRAILING | OVERTAKE'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('opponent_mode', default_value='constant_speed',
                              description='fake_opponent_node mode: static | constant_speed | '
                                          'weaving | replay'),
        DeclareLaunchArgument('opponent_speed', default_value='2.0'),
        DeclareLaunchArgument('opponent_s0', default_value='5.0',
                              description='opponent start, m along the raceline'),
        DeclareLaunchArgument('opponent_d', default_value='0.0',
                              description='opponent offset, m left of the raceline'),
        DeclareLaunchArgument('opponent_seed', default_value='0'),
        DeclareLaunchArgument('opponent_max_range', default_value='10.0',
                              description='fake sensor range ahead of the ego, m'),
        DeclareLaunchArgument('tracker', default_value='true',
                              description='true: fake_opponent_node -> obstacle_tracker_node -> '
                                          'planners; false: the fake feeds the planners directly'),
        DeclareLaunchArgument('opponent_truth_topic', default_value='',
                              description='evaluation only: publish the fake opponent\'s true '
                                          'pose here (PoseStamped, map); empty = off'),
        DeclareLaunchArgument('detector', default_value='fake',
                              description='fake: fake_opponent_node (software opponent). oracle: '
                                          'SIM ONLY, car 2\'s ground truth as the detection '
                                          '(needs sim_only:=true and tracker:=true)'),
        DeclareLaunchArgument('sim_only', default_value='false',
                              description='must be true for detector:=oracle; never on the car'),
        DeclareLaunchArgument('oracle_truth_topic', default_value='/autodrive/roboracer_2/odom',
                              description='detector:=oracle, truth_source:=topic: the other car\'s '
                                          'sim-world odometry'),
        DeclareLaunchArgument('oracle_truth_source', default_value='topic',
                              description='detector:=oracle: topic (odometry) | ctl (control port '
                                          '`cars` poll, car 2; SIM ONLY)'),
        DeclareLaunchArgument('oracle_ctl_host', default_value='127.0.0.1'),
        DeclareLaunchArgument('oracle_ctl_port', default_value='4580'),
        DeclareLaunchArgument('gp', default_value='none',
                              description='the main GP: none (wait for one) | dense '
                                          '(Predictive Spliner\'s, dense_gp_opp_traj_node)'),
        SetParameter(name='use_sim_time',
                     value=ParameterValue(LaunchConfiguration('use_sim_time'), value_type=bool)),
        OpaqueFunction(function=localizer),
        OpaqueFunction(function=graph),
    ])
