#!/usr/bin/env python3
"""SIM ONLY: ORACLE detector. Publishes another car's GROUND-TRUTH pose as /perception/detections.

This is not perception. It hands the planner the other car's true position, noise-free and
with no latency, so a race against a real car can run before the lidar detector exists. It
replaces fake_opponent_node in shared_graph.launch.py (detector:=oracle) and feeds
obstacle_tracker_node exactly as the fake does. It must never run on the car, and it refuses
to start unless sim_only:=true.

Inputs:
    truth_topic   nav_msgs/Odometry of the other car, in the simulator's world frame
                  (default /autodrive/roboracer_2/odom, the restricted sim odometry the
                  bridge reads for car 1; the bridge must be started for car 2)
    ego_topic     /car_state/odom_frenet (range gate, as fake_opponent_node)
    track_name    the map's map_to_world.yaml (world_T_map) turns the truth into the map frame

Output: ObstacleArray on out_topic (default /perception/detections), one obstacle when the
other car is within the sensor range ahead, an empty array otherwise. Same fields as
fake_opponent_node. The sensor model is ideal (no noise, no dropouts), so every field is
truth. TRUTH IS NOT PERCEPTION: nothing about this node is a validated opponent model.
"""

import math
import os
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from f1t_msgs.msg import Obstacle, ObstacleArray
from planning.frenet import FrenetConverter
from planning.opponent_models import SensorModel, observe
from planning.oracle_truth import (CtlPoller, TruthMotion, load_map_origin, require_sim_only,
                                   world_to_map)


class OracleDetectorNode(Node):

    def __init__(self):
        super().__init__('oracle_detector_node')
        p = lambda n, v: self.declare_parameter(n, v).value

        require_sim_only(p('sim_only', False))
        tracks_dir = p('tracks_dir', os.environ.get('TRACKS_DIR',
                                                    os.path.expanduser('~/ws/tracks')))
        track_name = p('track_name', '')
        self.reference = p('reference', 'raceline')
        ego_topic = p('ego_topic', '/car_state/odom_frenet')
        truth_topic = p('truth_topic', '/autodrive/roboracer_2/odom')
        # topic: the other car's odometry topic (only in a domain that has it).
        # ctl: poll the simulator control port's `cars` reply (car 2) on a thread; the pose is
        # stale past ctl_max_age and then nothing is published for it.
        self.truth_source = p('truth_source', 'topic')
        ctl_host = p('ctl_host', '127.0.0.1')
        ctl_port = int(p('ctl_port', 4580))
        ctl_car = int(p('ctl_car', 2))
        ctl_rate = float(p('ctl_rate', 20.0))
        self.ctl_max_age = float(p('ctl_max_age', 0.2))
        if self.truth_source not in ('topic', 'ctl'):
            raise RuntimeError(f"truth_source must be 'topic' or 'ctl', not {self.truth_source!r}")
        if ctl_rate <= 0.0 or ctl_rate > 20.0:
            raise RuntimeError('ctl_rate must be in (0, 20] Hz: the sim control port is not for more')
        out_topic = p('out_topic', '/perception/detections')
        self.max_range = float(p('max_range', 10.0))
        rate = float(p('rate', 40.0))

        if not track_name:
            raise RuntimeError('oracle_detector_node needs the track_name parameter')
        track_dir = os.path.join(tracks_dir, track_name)
        if self.reference == 'raceline':
            self.conv = FrenetConverter.from_track(track_dir)
        else:
            self.conv = FrenetConverter.from_centerline(
                os.path.join(track_dir, 'centerline.csv'))
        self.lap = float(self.conv.length)
        self.origin = load_map_origin(os.path.join(track_dir, 'map_to_world.yaml'))

        self.sensor = SensorModel(max_range=self.max_range, rear_range=0.0,
                                  detection_prob=1.0, sigma_s=0.0, sigma_d=0.0,
                                  sigma_vs=0.0, sigma_vd=0.0, latency=0.0)
        self.motion = TruthMotion(self.lap)
        self.rng = np.random.default_rng(0)       # unused: the sensor model is noise-free
        self.ego_s = None
        self.t0 = self.get_clock().now()
        self._last_ctl_t = None
        self.ctl_stale_ticks = 0     # ticks published empty because the ctl pose was not fresh
        self.ctl_fresh_ticks = 0

        self.pub = self.create_publisher(ObstacleArray, out_topic, 10)
        if self.truth_source == 'topic':
            self.create_subscription(Odometry, truth_topic, self.truth_cb, 10)
            truth_desc = truth_topic
        else:
            self.poller = CtlPoller(ctl_host, ctl_port, car=ctl_car)
            self._ctl_period = 1.0 / ctl_rate
            threading.Thread(target=self._ctl_loop, daemon=True).start()
            truth_desc = f'ctl {ctl_host}:{ctl_port} car {ctl_car}'
        self.create_subscription(Odometry, ego_topic, self.ego_cb, 10)
        self.create_timer(1.0 / rate, self.tick)
        if self.truth_source == 'ctl':
            self.create_timer(2.0, self._report_ctl)

        self.get_logger().warn(
            f'SIM ONLY: oracle detector on {track_name} publishes {truth_desc} (ground truth) '
            f'on {out_topic}. Not perception; never on the car.')

    def _ctl_loop(self):
        while True:
            self.poller.poll_once(self.now())
            time.sleep(self._ctl_period)

    def _report_ctl(self):
        # Without this, a dead or slow control port looks like an empty track.
        p = self.poller
        self.get_logger().info(
            f'ctl truth: polls {p.polls}, errors {p.errors}'
            f'{" (last: " + p.last_error + ")" if p.errors else ""}; '
            f'ticks fresh {self.ctl_fresh_ticks}, stale {self.ctl_stale_ticks}')

    def _truth_frenet(self, x, y, yaw):
        x, y, yaw = world_to_map(self.origin, x, y, yaw)
        s, d = self.conv.to_frenet(x, y)
        return float(np.asarray(s).reshape(-1)[0]), float(np.asarray(d).reshape(-1)[0])

    def now(self):
        return (self.get_clock().now() - self.t0).nanoseconds * 1e-9

    def ego_cb(self, msg):
        self.ego_s = float(msg.pose.pose.position.x)

    def truth_cb(self, msg):
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        s, d = self._truth_frenet(msg.pose.pose.position.x, msg.pose.pose.position.y, yaw)
        self.motion.update(self.now(), s, d)

    def _ctl_update(self, now):
        """Feed the newest ctl sample to the motion model, once; False when it is stale/absent."""
        if self.poller.ghost:      # ghost on: the other cars are not there; publish none
            return False
        sample = self.poller.fresh(now, self.ctl_max_age)
        if sample is None:
            return False
        t, x, y, yaw = sample
        if t != self._last_ctl_t:
            s, d = self._truth_frenet(x, y, yaw)
            self.motion.update(t, s, d)
            self._last_ctl_t = t
        return True

    def tick(self):
        msg = ObstacleArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f'frenet/{self.reference}'
        if self.truth_source == 'ctl':
            if not self._ctl_update(self.now()):
                self.ctl_stale_ticks += 1  # no fresh truth: publish nothing, not a stale car
                self.pub.publish(msg)
                return
            self.ctl_fresh_ticks += 1
        if self.ego_s is not None and self.motion.has_state:
            obs = observe(self.motion, self.now(), self.ego_s, self.lap, self.sensor, self.rng)
            if obs is not None:
                msg.obstacles = [self._to_msg(obs)]
        self.pub.publish(msg)

    def _to_msg(self, o):
        m = Obstacle()
        m.id = int(o.id)
        for f in ('s_start', 's_end', 'd_right', 'd_left', 's_center', 'd_center',
                  'size', 'vs', 'vd', 's_var', 'd_var', 'vs_var', 'vd_var'):
            setattr(m, f, float(getattr(o, f)))
        m.is_actually_a_gap = bool(o.is_actually_a_gap)
        m.is_static = bool(o.is_static)
        m.is_visible = bool(o.is_visible)
        return m


def main(args=None):
    rclpy.init(args=args)
    node = OracleDetectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
