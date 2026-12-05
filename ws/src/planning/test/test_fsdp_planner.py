"""FSDP planner block: the MPC corridor and the fallback chain. Offline, no ROS.

The key case: an obstacle that covers the whole track makes the lateral corridor empty, so the
MPC is infeasible, and the block must still publish a moving plan (never zero speed).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from planning.frenet import FrenetConverter
from planning.fsdp_planner import FsdpParams, Output, choose_output, corridor, plan_mpc
from planning.spliner import CLEAR, EVADING, NO_ROOM, PlanResult

R, N = 4.0, 200


@pytest.fixture(scope='module')
def conv(tmp_path_factory):
    d = tmp_path_factory.mktemp('ring')
    th = np.linspace(0, 2 * np.pi, N, endpoint=False)
    xy = np.column_stack((R * np.cos(th), R * np.sin(th)))
    np.savetxt(d / 'centerline.csv', np.column_stack((xy, np.full(N, 1.0), np.full(N, 1.0))),
               delimiter=',', header='x_m,y_m,w_tr_right_m,w_tr_left_m')
    np.savetxt(d / 'raceline.csv',
               np.column_stack((np.arange(N) * (2 * np.pi * R / N), xy[:, 0], xy[:, 1],
                                th, np.full(N, 1 / R), np.full(N, 3.0), np.zeros(N))),
               delimiter=';', header='s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2')
    return FrenetConverter.from_track(str(d))


P = FsdpParams()


def obstacle(s0, s1, d_left, d_right):
    return SimpleNamespace(s_start=s0, s_end=s1, s_center=(s0 + s1) / 2,
                           d_left=d_left, d_right=d_right, d_center=(d_left + d_right) / 2,
                           is_static=True)


def wall_across_the_track(s0=8.0, s1=9.0):
    """Covers the whole track (edges at +-1.0): both sides blocked, so the corridor is empty."""
    return obstacle(s0, s1, d_left=1.2, d_right=-1.2)


def test_with_no_obstacle_the_mpc_plan_is_used_and_moves(conv):
    m = plan_mpc(5.0, 0.0, 3.0, [], conv, P)
    assert m['status'] == 'solved'
    out = choose_output(m, None, None, 5.0, P)
    assert out.source == 'mpc' and out.status == CLEAR and not out.degraded
    assert np.all(out.v >= P.v_min - 1e-6)


def test_an_obstacle_across_the_track_makes_the_mpc_infeasible(conv):
    lb, ub, _ = corridor(wall_across_the_track(), np.array([7.0, 8.0]), conv, P)
    assert np.any(lb > ub)                      # the unreachable lateral bound
    m = plan_mpc(5.0, 0.0, 3.0, [wall_across_the_track()], conv, P)
    assert m['status'] == 'infeasible'


def test_the_node_still_publishes_a_moving_path_when_the_mpc_is_infeasible(conv):
    """Manager's requirement: infeasible QP -> a non-empty path with positive speed, not a stop."""
    ego_s = 5.0
    m = plan_mpc(ego_s, 0.0, 3.0, [wall_across_the_track()], conv, P)
    assert m['status'] == 'infeasible'
    # spliner's own answer for this cycle is NO_ROOM (the stop it would normally give)
    spliner = PlanResult(NO_ROOM, 'no room')
    out = choose_output(m, None, spliner, ego_s, P)
    assert out.source == 'raceline' and out.degraded
    assert len(out.s) == P.horizon and len(out.v) == P.horizon
    assert np.all(out.v >= P.v_min - 1e-9) and np.all(out.v > 0.0)
    assert np.all(np.diff(out.s) > 0.0)         # ahead of the car, in order


def test_an_infeasible_mpc_holds_the_last_valid_plan_while_it_is_fresh(conv):
    ego_s = 5.0
    good = plan_mpc(ego_s, 0.0, 3.0, [], conv, P)
    held = choose_output(good, None, None, ego_s, P)
    later = plan_mpc(ego_s + 0.2, 0.0, 3.0, [wall_across_the_track(5.0, 6.0)], conv, P)
    assert later['status'] == 'infeasible'
    out = choose_output(later, held, None, ego_s + 0.2, P, age_of_held=0.1)
    assert out.source == 'hold'
    assert len(out.s) > 0 and np.all(out.v > 0.0)
    assert np.all(out.s >= ego_s + 0.2 - 1e-9)  # trimmed to the car


def test_a_stale_held_plan_is_not_reused(conv):
    ego_s = 5.0
    good = plan_mpc(ego_s, 0.0, 3.0, [], conv, P)
    held = choose_output(good, None, None, ego_s, P)
    bad = plan_mpc(ego_s, 0.0, 3.0, [wall_across_the_track()], conv, P)
    out = choose_output(bad, held, None, ego_s, P, age_of_held=P.hold_age + 0.1)
    assert out.source == 'raceline' and np.all(out.v > 0.0)


def test_a_collision_free_spliner_plan_is_the_next_fallback(conv):
    ego_s = 5.0
    bad = plan_mpc(ego_s, 0.0, 3.0, [wall_across_the_track()], conv, P)
    s = np.linspace(ego_s + 0.5, ego_s + 5.0, 10)
    spliner = PlanResult(EVADING, 'evading', s=s, d=np.zeros(10), v=np.full(10, 2.5))
    out = choose_output(bad, None, spliner, ego_s, P)
    assert out.source == 'spliner' and out.status == EVADING
    assert np.allclose(out.v, 2.5)


def test_no_fallback_output_is_ever_a_zero_speed_or_empty_plan(conv):
    ego_s = 5.0
    bad = plan_mpc(ego_s, 0.0, 0.0, [wall_across_the_track()], conv, P)  # car at rest
    for spliner in (None, PlanResult(NO_ROOM, 'x'), PlanResult('too close', 'x')):
        out = choose_output(bad, None, spliner, ego_s, P)
        assert len(out.s) > 0
        assert np.all(out.v >= P.v_min - 1e-9)


def test_an_obstacle_is_passed_on_the_side_with_more_room(conv):
    # obstacle on the left (d in [0.2, 0.8]): the right side has more room, so the car goes right
    ob = obstacle(7.0, 8.0, d_left=0.8, d_right=0.2)
    lb, ub, side = corridor(ob, np.array([7.5]), conv, P)
    assert side == 'right'
    assert ub[0] == pytest.approx(0.2 - (P.car_width / 2 + P.margin))


def test_a_narrow_obstacle_is_planned_round_on_the_open_side(conv):
    """A gap on the right leaves a corridor: the MPC solves and the plan goes right of the obstacle."""
    ob = obstacle(8.0, 9.0, d_left=0.4, d_right=0.1)
    m = plan_mpc(5.0, 0.0, 3.0, [ob], conv, P)
    assert m['status'] == 'solved'
    assert m['side'] == 'right'
    out = choose_output(m, None, None, 5.0, P)
    assert out.source == 'mpc' and out.status == EVADING and out.side == 'right'
    # the bound is evaluated at the reference s (Eq 12c), so the window is tested on s_ref
    inside = (m['s_ref'] >= ob.s_start - P.car_rear) & (m['s_ref'] <= ob.s_end + P.car_front)
    assert np.any(inside)
    clear_right = ob.d_right - (P.car_width / 2 + P.margin)
    assert np.all(out.d[inside] <= clear_right + 1e-4)   # right of the obstacle while passing it
