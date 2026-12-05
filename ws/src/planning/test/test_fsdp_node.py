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
def node(ros, tracks):
    n = fn.FsdpNode(parameter_overrides=[Parameter('tracks_dir', value=str(tracks)),
                                         Parameter('track_name', value='ring'),
                                         Parameter('max_ego_age', value=0.2)])
    n.pub = Recorder()
    n.status_pub = Recorder()
    n.marker_pub = Recorder()
    yield n
    n.destroy_node()


def wall_across_the_track(s0, s1):
    o = Obstacle()
    o.id = 1
    o.s_start, o.s_end, o.s_center = s0, s1, (s0 + s1) / 2
    o.d_left, o.d_right, o.d_center = 1.2, -1.2, 0.0   # wider than the track (edges at +-1.0)
    o.is_static = True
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


def test_an_unreachable_lateral_bound_still_publishes_a_moving_path(node):
    feed(node, 5.0, 0.0, 3.0, [wall_across_the_track(8.0, 9.0)])
    node.tick()
    assert len(node.pub.msgs) == 1, 'a stale or stopped node would publish nothing'
    msg = node.pub.msgs[0]
    assert len(msg.wpnts) > 0
    speeds = [w.vx_mps for w in msg.wpnts]
    assert min(speeds) > 0.0 and min(speeds) >= node.fsdp.v_min - 1e-6
    status = node.status_pub.msgs[0]
    assert status.status == 'clear'            # raceline at the floor, flagged in the note
    assert 'raceline' in status.note


def test_a_plan_round_the_obstacle_is_published_with_positive_speed(node):
    """A narrow obstacle leaves a corridor: the MPC plans round it (not the fallback)."""
    o = wall_across_the_track(8.0, 9.0)
    o.d_left, o.d_right = 0.4, 0.1               # the right side is clear
    feed(node, 5.0, 0.0, 3.0, [o])
    node.tick()
    msg = node.pub.msgs[0]
    assert len(msg.wpnts) > 0 and min(w.vx_mps for w in msg.wpnts) > 0.0
    assert msg.ot_line == 'fsdp'
