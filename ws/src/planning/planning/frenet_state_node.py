"""Publish the car's own state in Frenet coordinates on /car_state/odom_frenet.

Both overtaking planners subscribe to this topic and nothing in the stack
produced it, so every planner node is blocked until it exists. The work is only
a wrapper around FrenetConverter; the value is that one node owns the
conversion and every consumer agrees about what s and d mean.

WHICH REFERENCE LINE. d is measured against the raceline by default. ForzaETH
measure it against the centerline. The choice is arbitrary but it must be the
same everywhere, because d = 0 meaning two different curves on two branches
would make any comparison between those branches meaningless while looking
entirely healthy. The reference is named in header.frame_id so a consumer can
detect the mismatch at runtime instead of discovering it in a race.

PACKING. nav_msgs/Odometry is reused with Frenet values in the Cartesian slots,
following ForzaETH so their planner code ports unedited:

    pose.pose.position.x  = s        twist.twist.linear.x = vs
    pose.pose.position.y  = d        twist.twist.linear.y = vd

pose.pose.orientation additionally carries the car's heading relative to the
reference tangent, as a yaw-only quaternion. ForzaETH leave it empty; a planner
running a bicycle model in Frenet needs it, and filling it costs nothing.

POSE SOURCE. The pose comes from /localized_pose: perception's
localization_gate (Cartographer) or mcl_node, one of which race.launch.py
always starts. AGENTS.md: racing consumes /localized_pose and must not
bypass the gate with /tracked_pose. The gate withholds the pose until the
car is localized and while Cartographer extrapolates it past the sensors:
in a sim stall /tracked_pose ran 0.8-3 m ahead of a car that stood still,
then snapped back (localization_gate.py), and every planner downstream of
this node would have planned from that. So nothing is published until the
car is localized, which is what the consumers should see. Only for a run
without a localizer, such as mapping, set pose_topic:=/tracked_pose.

NO LOCALIZER. Every planner downstream waits on this node, so a missing
localizer used to look like a hang. While nothing arrives on pose_topic for
pose_timeout seconds (steady time, so it also fires with use_sim_time and no
/clock), the node logs an ERROR naming the localizer it needs, every
pose_timeout seconds. It never falls back to another pose source.
"""

import math
import os
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from planning.frenet import FrenetConverter
from planning.frenet_guard import odom_problem, pose_problem


def yaw_from_quaternion(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap_to_pi(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class FrenetStateNode(Node):

    def __init__(self, **kwargs):
        super().__init__('frenet_state_node', **kwargs)   # kwargs: Node's, e.g. parameter_overrides (tests)
        p = lambda n, v: self.declare_parameter(n, v).value

        tracks_dir = p('tracks_dir', os.environ.get('TRACKS_DIR',
                                                    os.path.expanduser('~/ws/tracks')))
        track_name = p('track_name', '')
        reference = p('reference', 'raceline')       # 'raceline' | 'centerline'
        pose_topic = p('pose_topic', '/localized_pose')   # see POSE SOURCE
        odom_topic = p('odom_topic', '/odom')
        out_topic = p('out_topic', '/car_state/odom_frenet')
        self.pose_frame = p('pose_frame', 'map')             # localized poses are in 'map'
        self.max_pose_age = float(p('max_pose_age', 0.2))    # s; older poses are not used
        self.max_odom_age = float(p('max_odom_age', 0.2))    # s; stale speed is not used
        self.pose_timeout = float(p('pose_timeout', 5.0))

        if not track_name:
            raise RuntimeError('frenet_state_node needs the track_name parameter')
        track_dir = os.path.join(tracks_dir, track_name)

        if reference == 'raceline':
            self.conv = FrenetConverter.from_track(track_dir)
        elif reference == 'centerline':
            self.conv = FrenetConverter.from_centerline(
                os.path.join(track_dir, 'centerline.csv'))
        else:
            raise RuntimeError(f"reference must be 'raceline' or 'centerline', got {reference!r}")

        self.frame = f'frenet/{reference}'
        self.speed = 0.0
        self.odom_stamp = None   # seconds, of the last odometry message
        self.last_problem = None

        self.pub = self.create_publisher(Odometry, out_topic, 10)
        self.create_subscription(Odometry, odom_topic, self.odom_cb, 10)
        self.create_subscription(PoseStamped, pose_topic, self.pose_cb, 10)

        self.pose_topic = pose_topic
        self.started = time.monotonic()
        self.last_pose = None          # time.monotonic() of the last pose
        if self.pose_timeout > 0:
            self.create_timer(self.pose_timeout, self.check_pose,
                              clock=Clock(clock_type=ClockType.STEADY_TIME))

        self.get_logger().info(
            f'{self.conv!r} on {track_name}: d measured against the {reference}, '
            f'lap {self.conv.length:.2f} m, publishing {out_topic} as {self.frame}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def stamp_seconds(self, header):
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def refuse(self, problem):
        # publish nothing for this cycle; say why, but not every cycle
        if problem != self.last_problem:
            self.get_logger().warning(f'frenet state withheld: {problem}')
            self.last_problem = problem
        return None

    def odom_cb(self, msg):
        # nav_msgs/Odometry twist is in the body frame by convention, and
        # wheel_odom fills linear.x with forward speed only.
        speed = float(msg.twist.twist.linear.x)
        if not math.isfinite(speed):
            return
        self.speed = speed
        self.odom_stamp = self.stamp_seconds(msg.header)

    def pose_silence(self, now):
        """Seconds without a pose on pose_topic (since start if none ever came)."""
        return now - (self.started if self.last_pose is None else self.last_pose)

    def check_pose(self):
        silent = self.pose_silence(time.monotonic())
        if silent < self.pose_timeout:
            return
        what = 'no pose yet' if self.last_pose is None else 'no pose'
        self.get_logger().error(
            f'{what} on {self.pose_topic} for {silent:.0f} s: nothing is published on '
            f'/car_state/odom_frenet and every planner downstream is waiting. A localizer is '
            f'required (perception localization.launch.py or mcl.launch.py), and it must have '
            f'localized. Not falling back to /tracked_pose.')

    def pose_cb(self, msg):
        self.last_pose = time.monotonic()
        x = msg.pose.position.x
        y = msg.pose.position.y
        yaw = yaw_from_quaternion(msg.pose.orientation)
        now = self.now()
        # Without fresh odometry the speed is unknown, so the velocity would be wrong: publish nothing.
        problem = (pose_problem(x, y, yaw, self.stamp_seconds(msg.header), msg.header.frame_id, now,
                                self.pose_frame, self.max_pose_age)
                   or odom_problem(self.odom_stamp, now, self.max_odom_age))
        if problem is not None:
            return self.refuse(problem)
        self.last_problem = None

        s, d = self.conv.to_frenet(x, y)
        s, d = float(s), float(d)

        vs, vd = self.conv.velocity_to_frenet(
            s, d, self.speed * math.cos(yaw), self.speed * math.sin(yaw))

        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = self.frame
        out.child_frame_id = 'base_link'
        out.pose.pose.position.x = s
        out.pose.pose.position.y = d
        heading_error = wrap_to_pi(yaw - float(self.conv.heading_at(s)))
        out.pose.pose.orientation.z = math.sin(heading_error / 2.0)
        out.pose.pose.orientation.w = math.cos(heading_error / 2.0)
        out.twist.twist.linear.x = float(vs)
        out.twist.twist.linear.y = float(vd)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = FrenetStateNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
