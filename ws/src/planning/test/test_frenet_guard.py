"""Pose and odometry checks for frenet_state_node (review of PR #30, items 3 and 4). Pure, no rclpy."""
import math

from planning.frenet_guard import odom_problem, pose_problem


def test_fresh_pose_in_map_passes():
    assert pose_problem(1.0, 2.0, 0.3, stamp=100.0, frame='map', now=100.1) is None


def test_non_finite_pose_is_refused():
    for bad in (math.nan, math.inf, -math.inf):
        assert pose_problem(bad, 0.0, 0.0, 100.0, 'map', 100.0) == 'non-finite pose'
        assert pose_problem(0.0, 0.0, bad, 100.0, 'map', 100.0) == 'non-finite pose'


def test_pose_in_another_frame_is_refused():
    reason = pose_problem(1.0, 2.0, 0.0, 100.0, frame='odom', now=100.0)
    assert reason is not None and "'odom'" in reason


def test_stale_pose_is_refused_and_so_is_a_pose_from_the_future():
    assert 'old' in pose_problem(1.0, 2.0, 0.0, 100.0, 'map', now=100.5, max_age=0.2)
    assert 'ahead' in pose_problem(1.0, 2.0, 0.0, 100.5, 'map', now=100.0, max_age=0.2)


def test_odom_missing_stale_or_non_finite_is_refused():
    assert odom_problem(None, now=10.0) == 'no odometry yet'
    assert 'old' in odom_problem(9.0, now=10.0, max_age=0.2)
    assert odom_problem(9.95, now=10.0, max_age=0.2) is None
    assert odom_problem(math.nan, now=10.0) == 'non-finite odometry stamp'


def test_ego_state_guard():
    from planning.frenet_guard import ego_problem
    assert ego_problem(5.0, 0.1, stamp=100.0, now=100.05, max_age=0.2) is None
    assert ego_problem(None, 0.0, stamp=None, now=100.0) == 'no ego state yet'
    assert ego_problem(math.nan, 0.0, stamp=100.0, now=100.0) == 'non-finite ego state'
    assert ego_problem(5.0, math.inf, stamp=100.0, now=100.0) == 'non-finite ego state'
    assert 'old' in ego_problem(5.0, 0.1, stamp=99.0, now=100.0, max_age=0.2)
