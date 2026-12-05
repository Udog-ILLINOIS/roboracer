"""FSDP planner block: the MPC corridor and the fallback chain. Offline, no ROS.

The key case: an obstacle that covers the whole track makes the lateral corridor empty, so the
MPC is infeasible, and the block must still publish a moving plan (never zero speed).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from planning.frenet import FrenetConverter
from planning.fsdp_planner import FsdpParams, choose_output, corridor, nearest_obstacle, plan_mpc
from planning.spliner import CLEAR, EVADING, FOLLOWING, NO_ROOM, PlanResult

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
EMPTY_OK = (CLEAR, NO_ROOM, FOLLOWING)


def obstacle(s0, s1, d_left, d_right, is_static=True, vs=0.0):
    return SimpleNamespace(s_start=s0, s_end=s1, s_center=(s0 + s1) / 2,
                           d_left=d_left, d_right=d_right, d_center=(d_left + d_right) / 2,
                           is_static=is_static, vs=vs)


def wall_across_the_track(s0=8.0, s1=9.0, is_static=True, vs=0.0):
    """Covers the whole track (edges at +-1.0): both sides blocked, so the corridor is empty."""
    return obstacle(s0, s1, d_left=1.2, d_right=-1.2, is_static=is_static, vs=vs)


def run_chain(conv, ego_s, ego_v, obstacles, held=None, spliner=None, age=None):
    m = plan_mpc(ego_s, 0.0, ego_v, obstacles, conv, P)
    return m, choose_output(m, held, spliner, ego_s, ego_v, conv, P, age)


def assert_contract(out):
    """planning.local_path's contract: CLEAR and FOLLOWING empty, EVADING non-empty, NO_ROOM empty."""
    if out.status in (CLEAR, FOLLOWING, NO_ROOM):
        assert len(out.s) == 0
    if out.status == EVADING:
        assert len(out.s) > 0 and np.all(out.v > 0.0)


def test_a_clear_road_is_clear_with_an_empty_trajectory(conv):
    m, out = run_chain(conv, 5.0, 3.0, [])
    assert m['status'] == 'solved'
    assert out.source == 'clear' and out.status == CLEAR and not out.degraded
    assert_contract(out)


def test_an_obstacle_across_the_track_makes_the_mpc_infeasible(conv):
    lb, ub, _ = corridor(wall_across_the_track(), np.array([7.0, 8.0]), conv, P)
    assert np.any(lb > ub)
    m = plan_mpc(5.0, 0.0, 3.0, [wall_across_the_track()], conv, P)
    assert m['status'] == 'infeasible'


def test_a_static_obstacle_with_no_room_is_a_stop(conv):
    """Manager's rule: confirmed static, no room -> stop (NO_ROOM, empty; the consumer ramps it)."""
    m, out = run_chain(conv, 5.0, 3.0, [wall_across_the_track(is_static=True)])
    assert m['status'] == 'infeasible'
    assert out.source == 'stop' and out.status == NO_ROOM
    assert len(out.s) == 0 and out.degraded
    assert_contract(out)


def test_a_moving_obstacle_with_no_room_is_followed_at_the_speed_cap(conv):
    """A moving car with no room is followed, never stopped (time to contact is comfortable here)."""
    ob = wall_across_the_track(is_static=False, vs=2.0)
    m, out = run_chain(conv, 5.0, 3.0, [ob])
    assert m['status'] == 'infeasible'
    assert out.source == 'follow' and out.status == FOLLOWING
    assert out.speed_cap >= P.v_min and out.speed_cap > 0.0
    assert len(out.s) == 0
    assert_contract(out)


def test_a_moving_obstacle_inside_the_time_to_contact_is_a_stop(conv):
    """Closing fast on a moving obstacle: time to contact under ttc_min stops the car."""
    ob = wall_across_the_track(is_static=False, vs=0.0)
    m, out = run_chain(conv, 5.0, 6.0, [ob])            # gap ~3 m, closing 6 m/s: 0.5 s
    assert out.source == 'stop' and out.status == NO_ROOM
    assert len(out.s) == 0


def test_a_failed_solve_with_no_obstacle_follows_at_the_current_speed(conv):
    """Degraded or unknown plan: follow at the speed cap, never a zero-speed stop."""
    fake = {'status': 'failed', 'side': None, 'obstacle': None, 's_ref': None}
    out = choose_output(fake, None, None, 5.0, 3.0, conv, P)
    assert out.source == 'follow' and out.status == FOLLOWING and out.degraded
    assert out.speed_cap == pytest.approx(3.0)
    assert_contract(out)


def test_a_failed_solve_with_a_static_obstacle_keeps_moving(conv):
    """A failed solve is not proof of no room: a static obstacle then does not stop the car."""
    fake = {'status': 'failed', 'side': None, 'obstacle': obstacle(8.0, 9.0, 0.4, 0.1), 's_ref': None}
    out = choose_output(fake, None, None, 5.0, 3.0, conv, P)
    assert out.status == FOLLOWING and out.speed_cap > 0.0


def test_an_obstacle_is_planned_round_on_the_open_side(conv):
    ob = obstacle(8.0, 9.0, d_left=0.4, d_right=0.1)
    m = plan_mpc(5.0, 0.0, 3.0, [ob], conv, P)
    assert m['status'] == 'solved' and m['side'] == 'right'
    out = choose_output(m, None, None, 5.0, 3.0, conv, P)
    assert out.source == 'mpc' and out.status == EVADING and out.side == 'right'
    inside = (m['s_ref'] >= ob.s_start - P.car_rear) & (m['s_ref'] <= ob.s_end + P.car_front)
    assert np.any(inside)
    clear_right = ob.d_right - (P.car_width / 2 + P.margin)
    assert np.all(out.d[inside] <= clear_right + 1e-4)


def test_an_infeasible_mpc_holds_the_last_valid_plan_while_it_is_fresh(conv):
    ego_s = 5.0
    good = plan_mpc(ego_s, 0.0, 3.0, [obstacle(8.0, 9.0, 0.4, 0.1)], conv, P)
    held = choose_output(good, None, None, ego_s, 3.0, conv, P)
    later = plan_mpc(ego_s + 0.2, 0.0, 3.0, [wall_across_the_track(5.0, 6.0)], conv, P)
    assert later['status'] == 'infeasible'
    out = choose_output(later, held, None, ego_s + 0.2, 3.0, conv, P, age_of_held=0.1)
    assert out.source == 'hold' and out.status == EVADING
    assert np.all(out.s >= ego_s + 0.2 - 1e-9)


def test_a_stale_held_plan_is_not_reused(conv):
    ego_s = 5.0
    good = plan_mpc(ego_s, 0.0, 3.0, [obstacle(8.0, 9.0, 0.4, 0.1)], conv, P)
    held = choose_output(good, None, None, ego_s, 3.0, conv, P)
    bad = plan_mpc(ego_s, 0.0, 3.0, [wall_across_the_track()], conv, P)
    out = choose_output(bad, held, None, ego_s, 3.0, conv, P, age_of_held=P.hold_age + 0.1)
    assert out.source == 'stop'


def test_a_collision_free_spliner_plan_is_the_next_fallback(conv):
    ego_s = 5.0
    bad = plan_mpc(ego_s, 0.0, 3.0, [wall_across_the_track()], conv, P)
    s = np.linspace(ego_s + 0.5, ego_s + 5.0, 10)
    spliner = PlanResult(EVADING, 'evading', s=s, d=np.zeros(10), v=np.full(10, 2.5))
    out = choose_output(bad, None, spliner, ego_s, 3.0, conv, P)
    assert out.source == 'spliner' and out.status == EVADING
    assert np.allclose(out.v, 2.5)


def test_every_output_obeys_the_status_contract(conv):
    """Sweep: clear, evading, stop, follow and hold all keep the local_path contract."""
    cases = [
        ([], 3.0), ([wall_across_the_track()], 3.0),
        ([wall_across_the_track(is_static=False, vs=2.0)], 3.0),
        ([wall_across_the_track(is_static=False, vs=0.0)], 6.0),
        ([obstacle(8.0, 9.0, 0.4, 0.1)], 3.0),
    ]
    for obs, v in cases:
        m, out = run_chain(conv, 5.0, v, obs)
        assert_contract(out)
        assert out.status in (CLEAR, EVADING, NO_ROOM, FOLLOWING)


def test_a_moving_obstacles_window_moves_with_its_speed(conv):
    """Constant-velocity prediction: at t the window is [s_start + vs t, s_end + vs t] (+ buffers)."""
    ob = obstacle(8.0, 9.0, d_left=0.4, d_right=0.1, is_static=False, vs=2.0)
    s_k = np.array([8.5, 8.5, 10.5])
    t = np.array([0.1, 2.0, 1.0])                 # at 2 s the window is at 12 m: 8.5 is outside
    lb, ub, side = corridor(ob, s_k, conv, P, t)
    assert side == 'right'
    clear_right = ob.d_right - (P.car_width / 2 + P.margin)
    assert ub[0] == pytest.approx(clear_right)    # 8.5 in the window at 0.1 s
    track_hi = float(conv.width_at(8.5)[0])
    assert ub[1] == pytest.approx(track_hi - P.car_width / 2)   # outside the window: the track edge
    assert ub[2] == pytest.approx(clear_right)    # 10.5 in the window at 1 s (9..11.45)


def test_a_static_obstacle_has_no_shift_in_time(conv):
    ob = obstacle(8.0, 9.0, d_left=0.4, d_right=0.1, is_static=True, vs=2.0)
    s_k = np.array([8.5, 8.5])
    t = np.array([0.1, 2.0])
    lb, ub, _ = corridor(ob, s_k, conv, P, t)
    clear_right = ob.d_right - (P.car_width / 2 + P.margin)
    assert ub == pytest.approx([clear_right, clear_right])   # both steps inside, no drift


def test_an_obstacle_just_past_the_start_line_is_ahead_of_a_car_approaching_it(conv):
    """Lap wrap (audit HIGH 1): the car is 0.5 m before the line, the obstacle 0.8 m after it.
    It is ahead by 1.3 m and must be found and corridored, not dropped."""
    L = float(conv.length)
    ego_s = L - 0.5
    ob = obstacle(0.8, 1.8, d_left=0.4, d_right=0.1)
    assert nearest_obstacle([ob], ego_s, conv, P) is ob
    s_k = np.array([L + 0.3, L + 1.0])            # reference s is not wrapped, as in plan_mpc
    lb, ub, side = corridor(ob, s_k, conv, P, np.zeros(2), ego_s=ego_s)
    clear_right = ob.d_right - (P.car_width / 2 + P.margin)
    assert side == 'right'
    assert ub[0] == pytest.approx(float(conv.width_at(s_k[0])[0]) - P.car_width / 2)   # 0.3 ahead: not in window yet
    assert ub[1] == pytest.approx(clear_right)                                          # 1.0 ahead: inside


def test_an_obstacle_the_car_is_inside_is_nearest_not_dropped(conv):
    """The car is inside the obstacle's footprint: it is still the nearest, not passed."""
    ob = obstacle(4.8, 6.0, d_left=0.4, d_right=0.1)
    assert nearest_obstacle([ob], 5.0, conv, P) is ob


def test_an_overlapping_moving_obstacle_is_followed_not_stopped(conv):
    """Audit HIGH 2: the car is inside a moving obstacle's footprint. The raw gap was negative, and a
    stop beside the opponent. The gap is clamped and an overlap is a follow."""
    ob = wall_across_the_track(4.8, 6.0, is_static=False, vs=1.0)
    m = plan_mpc(5.0, 0.0, 3.0, [ob], conv, P)
    assert m['status'] == 'infeasible'
    out = choose_output(m, None, None, 5.0, 3.0, conv, P)
    assert out.source == 'follow' and out.status == FOLLOWING
    assert out.speed_cap > 0.0 and len(out.s) == 0


def test_a_moving_obstacle_just_ahead_inside_ttc_is_still_a_stop(conv):
    """The overlap fix must not remove the time-to-contact stop: a car 0.5 m ahead, closing fast."""
    ob = wall_across_the_track(5.5, 6.5, is_static=False, vs=0.0)
    m = plan_mpc(5.0, 0.0, 6.0, [ob], conv, P)
    out = choose_output(m, None, None, 5.0, 6.0, conv, P)
    assert out.source == 'stop' and out.status == NO_ROOM
