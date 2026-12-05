"""spliner_node's ego guard: a non-finite or stale ego state is withheld, and plan() is not called (review carry-over).

rclpy tests: they run in the Docker env, not on the host.
"""
import numpy as np
import pytest

rclpy = pytest.importorskip('rclpy')
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402

from f1t_msgs.msg import Obstacle, ObstacleArray  # noqa: E402

import planning.spliner_node as sn  # noqa: E402
from planning.spliner import CLEAR, PlanResult  # noqa: E402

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
                                th, np.full(N, 1 / R), np.full(N, 3.0), np.zeros(N))),  # TUM psi
               delimiter=';', header='s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2')
    return root


@pytest.fixture(scope='module')
def ros():
    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def node(ros, tracks, monkeypatch):
    calls = []

    def fake_step(self, ego_s, ego_d, obstacles):
        # the node plans through Spliner.step (the committed planner), not a module-level plan()
        calls.append((ego_s, ego_d))
        return PlanResult(status=CLEAR, note='test')

    monkeypatch.setattr(sn.Spliner, 'step', fake_step)
    n = sn.SplinerNode(parameter_overrides=[Parameter('tracks_dir', value=str(tracks)),
                                            Parameter('track_name', value='ring'),
                                            Parameter('max_ego_age', value=0.2)])
    # plan_inputs needs a fresh obstacle array as well as the ego state (no array = withheld)
    n.obs_cb(ObstacleArray())
    n.plan_calls = calls
    yield n
    n.destroy_node()


def ego_msg(node, s, d, age):
    """An Odometry as frenet_state_node publishes it, stamped `age` seconds before the node's clock."""
    now = node.get_clock().now().nanoseconds * 1e-9 - age
    m = Odometry()
    m.header.stamp.sec = int(now)
    m.header.stamp.nanosec = int((now - int(now)) * 1e9)
    m.pose.pose.position.x = s
    m.pose.pose.position.y = d
    return m


def test_fresh_finite_ego_is_planned_from(node):
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=0.0))
    node.tick()
    assert len(node.plan_calls) == 1


def test_non_finite_ego_is_withheld(node):
    record_publishes(node)
    node.ego_cb(ego_msg(node, float('nan'), 0.0, age=0.0))
    node.tick()
    assert node.plan_calls == []
    assert node.last_status.status == 'following'     # degraded: a follow, not a stop (audit item 7)
    node.ego_cb(ego_msg(node, 1.0, float('inf'), age=0.0))
    node.tick()
    assert node.plan_calls == []
    assert node.last_status.status == 'following'


def test_stale_ego_skips_the_cycle_and_recovers(node):
    record_publishes(node)
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=1.0))   # 1 s old, limit 0.2 s
    node.tick()
    assert node.plan_calls == []
    assert node.last_status.status == 'following'   # a degraded follow, not a stop (manager, item 7)
    assert len(node.published[-1].wpnts) == 0
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=0.0))   # a fresh one plans again
    node.tick()
    assert len(node.plan_calls) == 1


def test_no_ego_state_yet_plans_nothing(node):
    record_publishes(node)
    node.tick()
    assert node.plan_calls == []
    assert node.last_status.status == 'following'   # missing ego: degraded follow at the floor speed
    assert len(node.published[-1].wpnts) == 0


def test_a_stale_obstacle_array_with_a_fresh_ego_still_publishes_nothing(node):
    """Only an ego-caused stale is degraded to a follow: the other inputs stay silent, as before."""
    record_publishes(node)
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=0.0))
    node.obstacles_received = node.now() - 10.0      # the obstacle array is 10 s old
    node.tick()
    assert node.plan_calls == []
    assert node.published == []


def stamped_array(node, age):
    """An ObstacleArray stamped `age` seconds before the node's clock (audit item 6)."""
    arr = ObstacleArray()
    now = node.get_clock().now().nanoseconds * 1e-9 - age
    arr.header.stamp.sec = int(now)
    arr.header.stamp.nanosec = int((now - int(now)) * 1e9)
    return arr


def test_a_delayed_obstacle_array_does_not_refresh_the_gate(node):
    """Audit item 6: an array stamped 5 s ago is not used, so it cannot keep the planner alive."""
    before = node.obstacles
    node.obs_cb(stamped_array(node, age=5.0))
    assert node.obstacles is before                    # not replaced by the delayed array


def record_publishes(node):
    """Capture what the node publishes: (OTWpntArray, PlannerStatus) pairs, in order."""
    node.published = []
    node.last_status = None

    def pub(msg):
        node.published.append(msg)

    def status_pub(msg):
        node.last_status = msg

    node.pub.publish = pub
    node.status_pub.publish = status_pub


def test_an_ego_state_in_the_wrong_frame_is_a_degraded_follow_not_a_stop(node):
    """Audit item 7 (manager, 2026-12-04): a wrong-frame ego plans nothing, but it must not stop the car:
    local_path would go stale and pure pursuit would ramp to a stop. It publishes FOLLOWING at its speed."""
    record_publishes(node)
    m = ego_msg(node, 1.0, 0.1, age=0.0)
    m.header.frame_id = 'cartesian/map'
    m.twist.twist.linear.x = 2.5
    node.ego_cb(m)
    node.tick()
    assert node.plan_calls == []
    assert 'not frenet' in node.last_stale
    assert node.last_status.status == 'following'
    assert node.last_status.speed_cap == pytest.approx(2.5)
    assert len(node.published[-1].wpnts) == 0


def test_a_non_finite_obstacle_is_dropped_not_a_no_room_stop(node):
    """Audit item 8 (manager, 2026-12-04): the bad obstacle is dropped; the plan is not a NO_ROOM stop."""
    record_publishes(node)
    bad = Obstacle()
    bad.id, bad.s_start, bad.s_end, bad.s_center = 1, float('nan'), 6.0, 5.5
    bad.d_left, bad.d_right, bad.d_center, bad.is_static = 0.3, -0.3, 0.0, True
    arr = ObstacleArray()
    arr.obstacles = [bad]
    node.obs_cb(arr)
    assert node.obstacles == []
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=0.0))
    node.tick()
    assert node.last_status.status != 'no room'
    assert len(node.published[-1].wpnts) == 0


def test_a_recent_drop_holds_the_last_follow_cap(node):
    """Audit item 8: with a known speed cap, a recent drop is a FOLLOWING at that cap, not a CLEAR."""
    record_publishes(node)
    node.follow_cap, node.follow_cap_time = 2.0, node.now()
    node.dropped_at = node.now()
    node.ego_cb(ego_msg(node, 1.0, 0.1, age=0.0))
    node.tick()
    assert node.last_status.status == 'following'
    assert node.last_status.speed_cap == pytest.approx(2.0)


def test_the_tuning_parameters_are_declared(node):
    """Audit item 10: the follow and reduced-tier parameters are ROS parameters, so tuning them works."""
    from planning.spliner import SplinerParams
    d = SplinerParams()
    for name, value in [('ttc_min', d.ttc_min), ('follow_gain', d.follow_gain),
                        ('follow_min_speed', d.follow_min_speed),
                        ('follow_creep_speed', d.follow_creep_speed),
                        ('reduced_bound_margin', d.reduced_bound_margin),
                        ('reduced_evasion_dist', d.reduced_evasion_dist)]:
        assert node.get_parameter(name).value == pytest.approx(value)
