"""Checks on the pose and odometry that frenet_state_node may turn into a Frenet state.

Pure functions, no rclpy, so they run under plain pytest. Each returns the reason the input must not be used,
or None when it may be. The node logs the reason (throttled) and publishes nothing for that cycle, rather
than publishing a state it cannot stand behind: every planner downstream reads /car_state/odom_frenet as truth.

AGENTS.md (stop on stale): a pose or odometry too old, from another frame, or not finite is not used.
"""

import math


def pose_problem(x, y, yaw, stamp, frame, now, pose_frame='map', max_age=0.2):
    """Why a pose (x, y, yaw at stamp, in frame) must not be used at time now, or None.

    Times are seconds on the same clock. A stamp more than max_age in the future is as wrong as one
    older than max_age: it means the clocks disagree.
    """
    if not all(math.isfinite(v) for v in (x, y, yaw, stamp)):
        return 'non-finite pose'
    if frame != pose_frame:
        return f"pose in frame '{frame}', expected '{pose_frame}'"
    age = now - stamp
    if age > max_age:
        return f'pose is {age:.2f} s old (limit {max_age:.2f} s)'
    if age < -max_age:
        return f'pose stamp is {-age:.2f} s ahead of the clock'
    return None


def odom_problem(stamp, now, max_age=0.2):
    """Why the last odometry (stamp, seconds) must not be used at time now, or None.

    stamp None means no odometry has arrived yet: the speed is unknown, so no state can be published.
    """
    if stamp is None:
        return 'no odometry yet'
    if not math.isfinite(stamp):
        return 'non-finite odometry stamp'
    age = now - stamp
    if age > max_age:
        return f'odometry is {age:.2f} s old (limit {max_age:.2f} s)'
    if age < -max_age:
        return f'odometry stamp is {-age:.2f} s ahead of the clock'
    return None


def ego_problem(s, d, stamp, now, max_age=0.2):
    """Why an ego Frenet state (s, d measured at stamp, seconds) must not be planned from at time now, or None.

    stamp None means no ego state has arrived yet.
    """
    if stamp is None:
        return 'no ego state yet'
    if not (math.isfinite(s) and math.isfinite(d)):
        return 'non-finite ego state'
    return odom_problem(stamp, now, max_age)
