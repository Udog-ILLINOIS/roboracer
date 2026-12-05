"""FSDP planner node: the Frenet MPC plan, with the spliner and the raceline as fallbacks.

Same topics, message shapes, stamp rule and stale-input gate as spliner_node, so local_path_node
and pure pursuit need no change. It is a subclass of SplinerNode: its constructor, subscriptions,
publishers and waypoint writer are the spliner's. Only tick() differs.

Each cycle:
  - the stale-input gate, as the spliner's: nothing is published on stale or non-finite inputs.
  - fsdp_planner.plan_mpc: the MPC plan round the nearest obstacle (or the raceline if there is none).
  - if the MPC is not solved, the spliner's step() is run as the second choice, and
    fsdp_planner.choose_output picks: a held MPC plan while fresh, then a collision-free spliner
    plan, then the stop-or-follow rule (fsdp_planner's module doc). A stop is NO_ROOM with an
    empty trajectory, only for a confirmed static obstacle with no room, or a time to contact
    under ttc_min. Otherwise the car follows at the speed cap, never a zero-speed plan.

The spliner's memory (its commitment) is only advanced on the cycles it is used as a fallback.
This is a first version; see the limits in fsdp_planner's module doc.
"""

import rclpy
from rclpy.executors import ExternalShutdownException

from f1t_msgs.msg import OTWpntArray, PlannerStatus
from planning.fsdp_planner import FsdpParams, choose_output, plan_mpc
from planning.spliner import plan_inputs
from planning.spliner_node import SplinerNode


class FsdpNode(SplinerNode):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        p = lambda n, v: self.declare_parameter(n, v).value
        self.fsdp = FsdpParams(
            horizon=int(p('fsdp_horizon', 30)),
            dt=float(p('fsdp_dt', 0.1)),
            wheelbase=float(p('fsdp_wheelbase', 0.33)),
            car_width=float(p('fsdp_car_width', 0.30)),
            margin=float(p('fsdp_margin', 0.10)),
            v_min=float(p('fsdp_v_min', 1.0)),
            v_max=float(p('fsdp_v_max', 8.0)),
            max_accel=float(p('fsdp_max_accel', 4.0)),
            max_decel=float(p('fsdp_max_decel', 4.0)),
            max_steer=float(p('fsdp_max_steer', 0.4)),
            max_steer_rate=float(p('fsdp_max_steer_rate', 2.0)),
            hold_age=float(p('fsdp_hold_age', 0.3)),
        )
        self.held = None            # the last valid MPC output, for the hold fallback
        self.held_time = None       # node clock when it was made
        self.last_source = None

    def tick(self):
        ego_reason = self.ego_gate()
        if ego_reason is not None:
            stale = ego_reason
        else:
            _, stale = plan_inputs(self.now(), self.max_input_age, self.ego_received,
                                   self.obstacles_received, False)
        if stale:
            if stale != self.last_stale:
                self.get_logger().error(f'not planning: {stale}')
                self.last_stale = stale
            return
        if self.last_stale is not None:
            self.get_logger().info('inputs fresh again, planning')
            self.last_stale = None

        now = self.now()
        mpc = plan_mpc(self.ego_s, self.ego_d, self.ego_v, self.obstacles, self.conv, self.fsdp)
        spliner = None
        if mpc['status'] != 'solved':
            spliner = self.planner.step(self.ego_s, self.ego_d, self.obstacles)
        age = None if self.held_time is None else now - self.held_time
        out = choose_output(mpc, self.held, spliner, self.ego_s, self.ego_v, self.conv,
                            self.fsdp, age)
        if out.source == 'mpc':
            self.held = out
            self.held_time = now

        if out.source != self.last_source:
            if out.degraded:
                self.get_logger().warn(f'fsdp fallback ({out.status}): {out.note}')
            elif self.last_source is not None:
                self.get_logger().info(f'fsdp plan from {out.source}: {out.note}')
            self.last_source = out.source

        msg = OTWpntArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame
        msg.last_switch_time = self.last_switch.to_msg()
        msg.side_switch = False
        msg.ot_side = out.side or ''
        msg.ot_line = 'fsdp'
        msg.wpnts = self._waypoints(out.s, out.d, out.v)
        status = PlannerStatus(status=out.status, note=out.note, speed_cap=float(out.speed_cap))
        status.header.stamp = msg.header.stamp
        status.header.frame_id = self.map_frame
        self.pub.publish(msg)
        self.status_pub.publish(status)
        self._publish_marker(msg.wpnts)


def main(args=None):
    rclpy.init(args=args)
    node = FsdpNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
