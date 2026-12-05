"""FsdpNode: an unreachable lateral bound makes the MPC infeasible and the node still publishes a
moving path (never an empty or zero-speed one). rclpy tests: they run in the Docker env, not on the host.
"""
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402

from f1t_msgs.msg import Obstacle, ObstacleArray  # noqa: E402

import planning.fsdp_node as fn  # noqa: E402

R, N = 4.0, 200


@pytest.fixture(scope='module')
def tracks(tmp_path_factory):
    root = tmp_path_factory.mktemp('tracks')
    d = root / 'ring'
    d.mkdir()
    th = np.linspace(0, 2 * np.pi, N, endpoint=False)
    xy = np.column_stack((R * np.cos(th), R * np.sin(th)))
    np.savetxt(d / 'centerline.csv', np.column_stack((xy, np.full(N, 1.0), np.full(N, 1.0))),
               delimiter=',', header='x_m,y_m,w_tr_right_m,w_tr_left_m')
    np.savetxt(d / 'raceline.csv',
               np.column_stack((np.arange(N) * (2 * np.pi * R / N), xy[:, 0], xy[:, 1],
                                th, np.full(N, 1 / R), np.full(N, 3.0), np.zeros(N))),
               delimiter=';', header='s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2')
    return root


@pytest.fixture(scope='module')
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


class Recorder:
    def __init__(self):
        self.msgs = []

    def publish(self, msg):
        self.msgs.append(msg)


@pytest.fixture
def trail_node(ros, tracks):
    """Trailing on: no collision prediction yet, perception only (the cold start)."""
    n = fn.FsdpNode(parameter_overrides=[Parameter('tracks_dir', value=str(tracks)),
                                         Parameter('track_name', value='ring'),
                                         Parameter('max_ego_age', value=0.2),
                                         Parameter('trail_obs_topic', value='/perception/obstacles')])
    n.pub = Recorder()
    n.status_pub = Recorder()
    n.marker_pub = Recorder()
    yield n
    n.destroy_node()


def feed_trail(n, s, d, v, perceived):
    odom = Odometry()
    odom.header.stamp = n.get_clock().now().to_msg()
    odom.pose.pose.position.x = float(s)
    odom.pose.pose.position.y = float(d)
    odom.twist.twist.linear.x = float(v)
    n.ego_cb(odom)
    arr = ObstacleArray()
    arr.obstacles = perceived
    n.perceived_cb(arr)


@pytest.fixture
def node(ros, tracks):
    n = fn.FsdpNode(parameter_overrides=[Parameter('tracks_dir', value=str(tracks)),
                                         Parameter('track_name', value='ring'),
                                         Parameter('max_ego_age', value=0.2)])
    n.pub = Recorder()
    n.status_pub = Recorder()
    n.marker_pub = Recorder()
    yield n
    n.destroy_node()


def wall_across_the_track(s0, s1, is_static=True, vs=0.0):
    o = Obstacle()
    o.id = 1
    o.s_start, o.s_end, o.s_center = s0, s1, (s0 + s1) / 2
    o.d_left, o.d_right, o.d_center = 1.2, -1.2, 0.0   # wider than the track (edges at +-1.0)
    o.is_static = is_static
    o.vs = vs
    return o


def feed(n, s, d, v, obstacles):
    odom = Odometry()
    odom.header.stamp = n.get_clock().now().to_msg()
    odom.pose.pose.position.x = float(s)
    odom.pose.pose.position.y = float(d)
    odom.twist.twist.linear.x = float(v)
    n.ego_cb(odom)
    arr = ObstacleArray()
    arr.obstacles = obstacles
    n.obs_cb(arr)


def test_a_confirmed_static_obstacle_with_no_room_is_a_stop(node):
    """NO_ROOM with an empty trajectory: the stop the consumer ramps (the existing rule)."""
    feed(node, 5.0, 0.0, 3.0, [wall_across_the_track(8.0, 9.0, is_static=True)])
    node.tick()
    msg = node.pub.msgs[0]
    assert len(msg.wpnts) == 0
    assert node.status_pub.msgs[0].status == 'no room'


def test_a_moving_obstacle_with_no_room_is_followed_at_the_speed_cap(node):
    feed(node, 5.0, 0.0, 3.0, [wall_across_the_track(8.0, 9.0, is_static=False, vs=2.0)])
    node.tick()
    msg = node.pub.msgs[0]
    status = node.status_pub.msgs[0]
    assert len(msg.wpnts) == 0
    assert status.status == 'following'
    assert status.speed_cap > 0.0


def test_a_plan_round_the_obstacle_is_published_with_positive_speed(node):
    """A narrow obstacle leaves a corridor: the MPC plans round it (not the fallback)."""
    o = wall_across_the_track(8.0, 9.0)
    o.d_left, o.d_right = 0.4, 0.1               # the right side is clear
    feed(node, 5.0, 0.0, 3.0, [o])
    node.tick()
    msg = node.pub.msgs[0]
    assert len(msg.wpnts) > 0 and min(w.vx_mps for w in msg.wpnts) > 0.0
    assert msg.ot_line == 'fsdp'
    assert node.status_pub.msgs[0].status == 'evading'


def test_a_start_with_no_obstacles_anywhere_still_drives(trail_node):
    """The chain's deadlock (2026-12-04): no collision prediction, no obstacles. The node must
    publish a plan the car can drive (CLEAR, empty trajectory, so it follows the raceline), not stall."""
    feed_trail(trail_node, 5.0, 0.0, 3.0, [])
    trail_node.tick()
    assert len(trail_node.status_pub.msgs) == 1, 'the node must publish, not wait for collision prediction'
    status = trail_node.status_pub.msgs[0]
    assert status.status == 'clear'
    assert len(trail_node.pub.msgs[0].wpnts) == 0
    assert trail_node.last_stale is None


def test_a_cold_start_with_a_moving_car_ahead_follows_it(trail_node):
    """Trailing (no collision prediction): a moving car ahead is followed, never passed blind."""
    # inside trail_gap (2.0 m): the car's nose is at 5.45 m, the car's near edge at 7.0 m, a gap of 1.55 m.
    # (At 2.55 m the spliner's rule is CLEAR: trailing starts at trail_gap, by design.)
    car = wall_across_the_track(7.0, 8.0, is_static=False, vs=2.0)
    car.d_left, car.d_right = 0.3, -0.3              # not a wall: a car in the lane
    feed_trail(trail_node, 5.0, 0.0, 3.0, [car])
    trail_node.tick()
    status = trail_node.status_pub.msgs[0]
    assert status.status == 'following'
    assert status.speed_cap > 0.0
    assert len(trail_node.pub.msgs[0].wpnts) == 0


def test_an_mpc_value_error_does_not_kill_the_node(node, monkeypatch):
    """Audit MEDIUM: plan_mpc raises ValueError (e.g. 1 - kappa*n <= 0). The node must publish a
    fallback status and keep running, not die (local_path would go stale)."""
    def boom(*args, **kwargs):
        raise ValueError('1 - kappa*n must be > 0')
    monkeypatch.setattr(fn, 'plan_mpc', boom)
    feed(node, 5.0, 0.0, 3.0, [])
    node.tick()                                       # must not raise
    assert len(node.status_pub.msgs) == 1
    # No obstacles: the spliner's fallback says CLEAR (nothing in the way, empty path), which drives the
    # raceline. A failed MPC is not a stop, and it is not an obstacle.
    status = node.status_pub.msgs[0]
    assert status.status == 'clear'
    assert len(node.pub.msgs[0].wpnts) == 0
