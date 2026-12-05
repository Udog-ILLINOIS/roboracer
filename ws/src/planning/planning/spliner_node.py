"""Reactive overtaking planner. Publishes an evasion trajectory on /planner/avoidance/otwpnts.

Topic names and message shapes follow ForzaETH so their planners, and ours, are
interchangeable behind the same interface. Swapping this node for Predictive
Spliner or FSDP should require changing nothing downstream, which is the whole
point of fixing the interface before writing any planner.

All the planning lives in spliner.py, which imports no ROS and is unit tested.
This file reads topics, calls Spliner.step() on a timer, and publishes.

STATUS. Each cycle also publishes f1t_msgs/PlannerStatus on status_topic
(/planner/avoidance/status) with the same header stamp as that cycle's
OTWpntArray. An empty OTWpntArray means "clear" or "cannot get round" (no room,
too close); the status says which, and consumers must pair the two by stamp
(local_path_node does). OTWpntArray itself stays identical to ForzaETH's.

STALE INPUTS. Nothing is published while the ego state or the obstacle array
is older than max_input_age (time since arrival, node clock), so a dead
perception or localizer stack makes the planner output go stale downstream
rather than keep reporting the last obstacles, or "clear", forever.

TRAILING (trail_obs_topic set; off by default). For obs_topic =
/collision_prediction/obstacles. Until collision_prediction first publishes, and
while its force_trailing (force_trailing_topic) is fresh and True, the node
plans on the tracked obstacles from trail_obs_topic instead, and never starts an
evasion around a moving one (spliner.trail). The car can then start from
standing: it trails the opponent, which lets the opponent GP learn, which lets
collision_prediction publish. local_path_node is unchanged, and so is what
stops the car: NO_ROOM and TOO_CLOSE still mean stop. A moving obstacle inside trail_gap is FOLLOWED
(FOLLOWING: raceline, speed_cap matched to its speed, never zero), so the car does not stop for it. Every mode needs
fresh inputs (spliner.plan_inputs; the ego state also by its own stamp, frenet_guard.ego_problem). An evasion committed on the regions is
kept to its end if force_trailing flickers on mid-way; it is still released by
the usual conditions against the regions.
"""

import os

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from visualization_msgs.msg import Marker

from std_msgs.msg import Bool

from f1t_msgs.msg import ObstacleArray, OTWpntArray, PlannerStatus, Wpnt
from planning.frenet import FrenetConverter
from planning.frenet_guard import ego_problem
from planning.spliner import (FOLLOWING, REGIONS, Spliner, SplinerParams, degrade_for_dropped,
                              degraded_follow, finite_obstacles, plan_inputs, trail)


class SplinerNode(Node):

    LINE = 'spliner'           # ot_line on the published OTWpntArray

    def __init__(self, **kwargs):
        super().__init__('spliner_node', **kwargs)   # kwargs: Node's, e.g. parameter_overrides (tests)
        p = lambda n, v: self.declare_parameter(n, v).value

        tracks_dir = p('tracks_dir', os.environ.get('TRACKS_DIR',
                                                    os.path.expanduser('~/ws/tracks')))
        track_name = p('track_name', '')
        self.reference = p('reference', 'raceline')
        ego_topic = p('ego_topic', '/car_state/odom_frenet')
        obs_topic = p('obs_topic', '/perception/obstacles')
        out_topic = p('out_topic', '/planner/avoidance/otwpnts')
        status_topic = p('status_topic', '/planner/avoidance/status')
        self.max_input_age = float(p('max_input_age', 0.5))   # s since arrival
        marker_topic = p('marker_topic', '/planner/avoidance/markers')
        self.map_frame = p('map_frame', 'map')
        rate = float(p('rate', 20.0))
        trail_topic = p('trail_obs_topic', '')         # '' = no trailing mode (old behaviour)
        force_topic = p('force_trailing_topic', '/collision_prediction/force_trailing')
        self.trail_gap = float(p('trail_gap', 2.0))    # m, nose to a moving obstacle's s_start
        self.trailing = bool(trail_topic)

        if not track_name:
            raise RuntimeError('spliner_node needs the track_name parameter')
        track_dir = os.path.join(tracks_dir, track_name)
        if self.reference == 'raceline':
            self.conv = FrenetConverter.from_track(track_dir)
        else:
            self.conv = FrenetConverter.from_centerline(
                os.path.join(track_dir, 'centerline.csv'))

        _dflt = SplinerParams()
        self.params = SplinerParams(
            lookahead=float(p('lookahead', 10.0)),
            on_line_threshold=float(p('on_line_threshold', 1.0)),
            car_width=float(p('car_width', 0.30)),
            evasion_dist=float(p('evasion_dist', 0.35)),
            bound_margin=float(p('bound_margin', 0.10)),
            back_to_raceline_after=float(p('back_to_raceline_after', 2.0)),
            car_front=float(p('car_front', 0.45)),
            car_rear=float(p('car_rear', 0.10)),
            apex_margin=float(p('apex_margin', 0.15)),
            max_lateral_slope=float(p('max_lateral_slope', 0.5)),
            max_commit_offset=float(p('max_commit_offset', 0.30)),
            match_tolerance=float(p('match_tolerance', 0.5)),
            speed_scale=float(p('speed_scale', 0.8)),
            resolution=float(p('resolution', 0.10)),
            switch_hysteresis=float(p('switch_hysteresis', 0.25)),
            rejoin_threshold=float(p('rejoin_threshold', 0.10)),
            # declared here so tuning them is not silently ignored (audit item 10)
            reduced_bound_margin=float(p('reduced_bound_margin', _dflt.reduced_bound_margin)),
            reduced_evasion_dist=float(p('reduced_evasion_dist', _dflt.reduced_evasion_dist)),
            follow_gain=float(p('follow_gain', _dflt.follow_gain)),
            follow_min_speed=float(p('follow_min_speed', _dflt.follow_min_speed)),
            follow_creep_speed=float(p('follow_creep_speed', _dflt.follow_creep_speed)),
            ttc_min=float(p('ttc_min', _dflt.ttc_min)),
        )

        self.ego_s = None
        self.ego_d = 0.0
        self.ego_v = None         # along-track speed from the odometry twist, m/s
        self.ego = None         # (s, d, stamp in seconds) of the last ego message; see ego_gate()
        self.max_ego_age = float(p('max_ego_age', 0.2))   # s; a stale-stamped ego state is not planned from
        self.ego_received = None
        self.obstacles = []
        self.obstacles_received = None
        self.perceived = []
        self.perceived_received = None
        self.force = None
        self.force_received = None
        self.last_mode = None
        self.committed_on_regions = False
        self.last_stale = None
        self.planner = Spliner(self.conv, self.params)   # commits to an evasion once begun
        self.side = None
        self.last_switch = self.get_clock().now()
        self.last_note = None
        self.warned_frame = False
        self.bad_frame = None       # the ego frame when it is not frenet/<reference>: degraded FOLLOWING
        self.dropped_at = None      # node clock when an obstacle with non-finite fields was dropped
        self.clamps_seen = 0        # the planner's clamped-rejoin count, as last reported
        self.follow_cap = None      # speed cap of the last FOLLOWING published, and when
        self.follow_cap_time = None

        self.pub = self.create_publisher(OTWpntArray, out_topic, 10)
        self.status_pub = self.create_publisher(PlannerStatus, status_topic, 10)
        self.marker_pub = self.create_publisher(Marker, marker_topic, 10)
        self.create_subscription(Odometry, ego_topic, self.ego_cb, 10)
        self.create_subscription(ObstacleArray, obs_topic, self.obs_cb, 10)
        if self.trailing:
            self.create_subscription(ObstacleArray, trail_topic, self.perceived_cb, 10)
            self.create_subscription(Bool, force_topic, self.force_cb, 10)
        self.create_timer(1.0 / rate, self.tick)

        self.get_logger().info(
            f'spliner on {track_name} against the {self.reference}, lookahead '
            f'{self.params.lookahead:.1f} m, publishing {out_topic} at {rate:.0f} Hz')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def ego_gate(self):
        """Why the ego state cannot be planned from (non-finite, stale by its stamp, missing, or in the
        wrong frame), or None."""
        if self.bad_frame is not None:
            return f'ego state is in {self.bad_frame}, not frenet/{self.reference}: not planning'
        s, d, stamp = self.ego if self.ego is not None else (float('nan'), float('nan'), None)
        return ego_problem(s, d, stamp, self.now(), self.max_ego_age)

    def ego_cb(self, msg):
        self.ego_received = self.now()
        self.ego_s = float(msg.pose.pose.position.x)
        self.ego_d = float(msg.pose.pose.position.y)
        self.ego_v = float(msg.twist.twist.linear.x)
        self.ego = (self.ego_s, self.ego_d, msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)
        expect = f'frenet/{self.reference}'
        self.bad_frame = msg.header.frame_id if (msg.header.frame_id and msg.header.frame_id != expect) else None
        if self.bad_frame is not None and not self.warned_frame:
            self.warned_frame = True
            self.get_logger().error(
                f'ego state is measured against {msg.header.frame_id}, this node uses '
                f'{expect}. Every overtake will pick the wrong side. Fix the reference '
                f'parameter before trusting anything.')

    def _array_fresh(self, msg, what):
        """False for an array whose own stamp is older than max_input_age: it must not refresh the gate.
        An unstamped array (stamp 0, e.g. a test or a source that does not stamp) is taken on arrival."""
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if stamp > 0.0 and self.now() - stamp > self.max_input_age:
            self.get_logger().warn(f'{what} stamped {self.now() - stamp:.2f} s ago: not used', throttle_duration_sec=2.0)
            return False
        return True

    def obs_cb(self, msg):
        if not self._array_fresh(msg, 'obstacle array'):
            return
        self.obstacles = self._finite(msg.obstacles, 'obstacle')
        self.obstacles_received = self.now()

    def perceived_cb(self, msg):
        if not self._array_fresh(msg, 'perceived obstacles'):
            return
        self.perceived = self._finite(msg.obstacles, 'perceived obstacle')
        self.perceived_received = self.now()

    def _finite(self, obstacles, what):
        """The obstacles with finite fields. A non-finite one is dropped, warned (throttled), and recorded
        so the next plans do not trust an empty CLEAR (degrade_for_dropped)."""
        kept = finite_obstacles(obstacles)
        if len(kept) != len(obstacles):
            self.dropped_at = self.now()
            self.get_logger().warn(f'{len(obstacles) - len(kept)} {what}(s) with non-finite fields dropped',
                                   throttle_duration_sec=2.0)
        return kept

    def _report_clamps(self):
        """Warn (throttled) when the planner drove a clamped rejoin since the last report: a count that says
        whether a rejoin ever did not fit the track (refiner item 9, manager 2026-12-04)."""
        n = self.planner.clamped_rejoins
        if n > self.clamps_seen:
            self.clamps_seen = n
            self.get_logger().warn(f'rejoin path does not fit the track: driven clamped at the follow speed '
                                   f'({n} so far)', throttle_duration_sec=2.0)

    def _guard_dropped(self, status, note, speed_cap):
        """A recent drop turns an empty CLEAR into FOLLOWING at the last known cap (or stays CLEAR)."""
        now = self.now()
        recent = self.dropped_at is not None and now - self.dropped_at <= self.max_input_age
        known = (self.follow_cap if self.follow_cap_time is not None
                 and now - self.follow_cap_time <= self.max_input_age else None)
        return degrade_for_dropped(status, note, speed_cap, recent, known)

    def _remember_follow(self, status, speed_cap):
        if status == FOLLOWING:
            self.follow_cap = float(speed_cap)
            self.follow_cap_time = self.now()

    def _publish_degraded(self, reason):
        r = degraded_follow(self.ego_v, self.params.follow_min_speed, reason)
        self._publish_empty(r.status, r.note, r.speed_cap)

    def _publish_empty(self, status, note, speed_cap):
        msg = OTWpntArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.last_switch_time = self.last_switch.to_msg()
        msg.side_switch = False
        msg.ot_side = ''
        msg.ot_line = self.LINE
        msg.wpnts = []
        status_msg = PlannerStatus(status=status, note=note, speed_cap=float(speed_cap))
        status_msg.header.stamp = msg.header.stamp
        status_msg.header.frame_id = self.map_frame
        self.pub.publish(msg)
        self.status_pub.publish(status_msg)
        self._publish_marker([])
        self._remember_follow(status, speed_cap)

    def force_cb(self, msg):
        self.force = bool(msg.data)
        self.force_received = self.now()

    def tick(self):
        ego_reason = self.ego_gate()
        if ego_reason is not None:
            mode, stale = None, ego_reason      # a stale or non-finite ego state stops planning (AGENTS.md)
        else:
            mode, stale = plan_inputs(self.now(), self.max_input_age, self.ego_received,
                                      self.obstacles_received, self.trailing,
                                      self.perceived_received, self.force, self.force_received)
        if stale != self.last_stale:
            if stale:
                self.get_logger().error(f'not planning: {stale}')
            elif self.last_stale is not None:
                self.get_logger().info('inputs fresh again, planning')
            self.last_stale = stale
        if stale:
            # An ego state that cannot be planned from (wrong frame, stale, missing, non-finite) is not a
            # stop: a stop here would starve local_path. The car follows at its speed; if localization
            # is really lost, pure pursuit's own pose check stops it. Other stale inputs publish nothing.
            if ego_reason is not None:
                self._publish_degraded(stale)
            return

        if self.trailing and mode != self.last_mode:
            what = ('the collision regions' if mode == REGIONS
                    else f'the tracked obstacles, trailing ({mode})')
            self.get_logger().warn(f'planning on {what}')
            self.last_mode = mode
        if mode == REGIONS or (self.planner.committed is not None and self.committed_on_regions):
            result = self.planner.step(self.ego_s, self.ego_d, self.obstacles)
            self.committed_on_regions = self.planner.committed is not None
        else:
            statics = [o for o in self.perceived if o.is_static]
            result = trail(self.planner.step(self.ego_s, self.ego_d, statics), self.ego_s,
                           self.perceived, self.conv, self.params, self.trail_gap, mode,
                           ego_v=self.ego_v)
            self.committed_on_regions = False
        self._report_clamps()
        s, d, v, side, note = result.s, result.d, result.v, result.side, result.note
        status, note, speed_cap = self._guard_dropped(result.status, note, float(result.speed_cap))
        if result.released:
            self.get_logger().warn(f'evasion released: {result.released}; now {result.status}')
        if result.replanned:
            self.get_logger().info(f'evasion re-planned on the {result.side}: the region moved')

        switched = side is not None and self.side is not None and side != self.side
        if switched:
            self.last_switch = self.get_clock().now()
            self.get_logger().warn(f'switched overtaking side to {side}')
        self.side = side

        if note != self.last_note:
            self.get_logger().info(note)
            self.last_note = note

        msg = OTWpntArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        status_msg = PlannerStatus(status=status, note=note, speed_cap=speed_cap)
        status_msg.header.stamp = msg.header.stamp
        status_msg.header.frame_id = self.map_frame
        msg.header.frame_id = self.map_frame
        msg.last_switch_time = self.last_switch.to_msg()
        msg.side_switch = switched
        msg.ot_side = side or ''
        msg.ot_line = self.LINE
        msg.wpnts = self._waypoints(s, d, v)
        # An empty array published every cycle is the planner saying "no overtake",
        # which a consumer must be able to tell from the planner having died.
        self.pub.publish(msg)
        self.status_pub.publish(status_msg)
        self._publish_marker(msg.wpnts)
        self._remember_follow(status, speed_cap)

    def _waypoints(self, s, d, v):
        if len(s) == 0:
            return []
        x, y = self.conv.to_cartesian(s, d)
        psi = self.conv.heading_at(s)
        kappa = self.conv.curvature_at(s)
        hi, lo = self.conv.width_at(s)
        out = []
        for i in range(len(s)):
            w = Wpnt()
            w.id = i
            w.s_m, w.d_m = float(s[i]), float(d[i])
            w.x_m, w.y_m = float(x[i]), float(y[i])
            w.d_left, w.d_right = float(np.asarray(hi)[i]), float(np.asarray(lo)[i])
            w.psi_rad = float(np.asarray(psi)[i])
            w.kappa_radpm = float(np.asarray(kappa)[i])
            w.vx_mps = float(v[i])
            w.ax_mps2 = 0.0
            out.append(w)
        return out

    def _publish_marker(self, wpnts):
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = 'evasion'
        m.id = 0
        m.type = Marker.LINE_STRIP
        if not wpnts:
            m.action = Marker.DELETE
            self.marker_pub.publish(m)
            return
        m.action = Marker.ADD
        m.scale.x = 0.05
        m.color.a = 1.0
        m.color.r, m.color.g, m.color.b = (0.2, 0.8, 1.0)
        m.pose.orientation.w = 1.0
        for w in wpnts:
            pt = Point()
            pt.x, pt.y, pt.z = w.x_m, w.y_m, 0.05
            m.points.append(pt)
        self.marker_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = SplinerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
