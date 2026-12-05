"""Reactive overtaking planner, checked on a circular track with known geometry."""
import numpy as np
import pytest

from planning.frenet import FrenetConverter
from planning.spliner import (CLEAR, EVADING, LEFT, NO_ROOM, RIGHT, STATUSES, TOO_CLOSE,
                              SplinerParams, build_evasion, choose_side, obstacles_ahead, plan)

R, W_LEFT, W_RIGHT = 10.0, 1.5, 1.5


class FakeObs:
    """Stands in for f1t_msgs/Obstacle, which needs a built workspace to import."""

    def __init__(self, s_center, d_center=0.0, length=0.5, width=0.3):
        self.s_center = s_center
        self.s_start = s_center - length / 2
        self.s_end = s_center + length / 2
        self.d_center = d_center
        self.d_left = d_center + width / 2
        self.d_right = d_center - width / 2
        self.is_static = True
        self.is_visible = True


@pytest.fixture(scope='module')
def track(tmp_path_factory):
    d = tmp_path_factory.mktemp('circle')
    n = 600
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xy = np.column_stack((R * np.cos(th), R * np.sin(th)))
    np.savetxt(d / 'centerline.csv',
               np.column_stack((xy, np.full(n, W_RIGHT), np.full(n, W_LEFT))),
               delimiter=',', header='x_m,y_m,w_tr_right_m,w_tr_left_m')
    # psi_rad in TUM convention (yaw - pi/2), as build_raceline writes it; yaw here is th + pi/2
    np.savetxt(d / 'raceline.csv',
               np.column_stack((np.arange(n) * (2 * np.pi * R / n), xy[:, 0], xy[:, 1],
                                th, np.full(n, 1 / R), np.full(n, 5.0),
                                np.zeros(n))),
               delimiter=';', header='s_m; x_m; y_m; psi_rad; kappa_radpm; vx_mps; ax_mps2')
    return FrenetConverter.from_track(str(d))


@pytest.fixture
def params():
    return SplinerParams()


# ------------------------------------------------------------------ filtering

def test_only_obstacles_ahead_and_close_are_considered(track, params):
    near = FakeObs(5.0)
    far = FakeObs(40.0)
    behind = FakeObs(track.length - 5.0)
    got = obstacles_ahead([far, behind, near], 0.0, track, params)
    assert [o.s_center for o in got] == [5.0]


def test_filtering_uses_lap_distance_not_subtraction(track, params):
    """An obstacle 3 m past the line is ahead of a car 2 m before it."""
    obs = FakeObs(3.0)
    assert obstacles_ahead([obs], track.length - 2.0, track, params) == [obs]


def test_obstacles_off_the_line_are_ignored(track, params):
    """Something parked against the wall is not in our way."""
    assert obstacles_ahead([FakeObs(5.0, d_center=2.0)], 0.0, track, params) == []


def long_obs(s_start, s_end, d_right=-0.3, d_left=0.3):
    """A region long in s, like collision_prediction's: s_center far beyond s_start."""
    o = FakeObs((s_start + s_end) / 2)
    o.s_start, o.s_end = s_start, s_end
    o.d_right, o.d_left = d_right, d_left
    o.d_center = (d_right + d_left) / 2
    return o


def test_a_long_obstacle_that_starts_close_is_in_our_way(track, params):
    """Its near edge is 2 m ahead; its centre (11 m) is past the 10 m lookahead."""
    obs = long_obs(2.0, 20.0)
    assert obstacles_ahead([obs], 0.0, track, params) == [obs]


def test_a_wall_region_that_starts_close_is_not_clear(track, params):
    """collision_prediction's region with no end: d -10..10, s_center past the lookahead."""
    wall = long_obs(3.0, 21.0, d_right=-10.0, d_left=10.0)
    r = plan(0.0, 0.0, [wall], track, params)
    assert r.status == NO_ROOM and not r.collision_free


def test_an_obstacle_whose_near_edge_is_past_the_lookahead_is_ignored(track, params):
    assert obstacles_ahead([long_obs(10.5, 12.0)], 0.0, track, params) == []


def test_obstacles_are_ordered_by_their_near_edge(track, params):
    """A long region starting at 2 m comes before a short obstacle centred at 4 m."""
    long_one, short = long_obs(2.0, 14.0), FakeObs(4.0)
    assert obstacles_ahead([short, long_one], 0.0, track, params) == [long_one, short]


def test_nearest_obstacle_comes_first(track, params):
    a, b, c = FakeObs(8.0), FakeObs(2.0), FakeObs(5.0)
    assert [o.s_center for o in obstacles_ahead([a, b, c], 0.0, track, params)] == [2.0, 5.0, 8.0]


# ------------------------------------------------------------------ side choice

def test_obstacle_on_the_right_is_passed_on_the_left(track, params):
    """The apex clears the obstacle's left edge. It is not necessarily left of the
    reference line: an obstacle far enough right is passed without crossing over."""
    obs = FakeObs(5.0, d_center=-0.8)
    choice = choose_side(obs, track, params)
    assert choice.side == LEFT
    assert choice.d_apex - obs.d_left == pytest.approx(params.car_width / 2 + params.evasion_dist)


def test_obstacle_on_the_left_is_passed_on_the_right(track, params):
    obs = FakeObs(5.0, d_center=0.8)
    choice = choose_side(obs, track, params)
    assert choice.side == RIGHT
    assert obs.d_right - choice.d_apex == pytest.approx(params.car_width / 2 + params.evasion_dist)


def test_a_wall_to_wall_obstacle_has_no_feasible_side(track, params):
    """Refusing to plan is the correct answer, not squeezing through."""
    blocker = FakeObs(5.0, d_center=0.0, width=2.8)
    choice = choose_side(blocker, track, params)
    assert choice.side is None
    assert 'no feasible' in choice.reason


def test_apex_stays_inside_the_track(track, params):
    """An obstacle hard against one edge must not push the apex through the other."""
    choice = choose_side(FakeObs(5.0, d_center=-1.0), track, params)
    assert choice.d_apex <= W_LEFT - params.bound_margin + 1e-9


def test_hysteresis_keeps_the_committed_side(track, params):
    """Both sides clear and nearly equal: stay where we are rather than flip."""
    obs = FakeObs(5.0, d_center=0.02)       # a hair left, so right is marginally roomier
    assert choose_side(obs, track, params, current_side=LEFT).side == LEFT
    assert choose_side(obs, track, params, current_side=None).side == RIGHT


def test_hysteresis_still_yields_when_the_other_side_is_much_better(track, params):
    obs = FakeObs(5.0, d_center=1.0)        # firmly left, right is far roomier
    assert choose_side(obs, track, params, current_side=LEFT).side == RIGHT


# ------------------------------------------------------------------ the spline

def test_evasion_starts_at_the_car_and_ends_on_the_raceline(track, params):
    obs = FakeObs(6.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    assert d[0] == pytest.approx(0.0, abs=1e-6)
    assert d[-1] == pytest.approx(0.0, abs=1e-6)


def test_evasion_clears_the_obstacle_at_its_closest_point(track, params):
    """The whole job: at the obstacle, be far enough off it to not hit it."""
    obs = FakeObs(6.0, d_center=-0.5)
    choice = choose_side(obs, track, params)
    s, d, v = build_evasion(0.0, 0.0, obs, choice, track, params)
    at_obs = [d[i] for i in range(len(s)) if obs.s_start <= s[i] <= obs.s_end]
    assert at_obs, 'the path never reaches the obstacle'
    clearance = min(at_obs) - obs.d_left
    assert clearance >= params.car_width / 2


def test_evasion_stays_within_the_track(track, params):
    obs = FakeObs(6.0, d_center=-1.0)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    assert np.all(d <= W_LEFT - params.bound_margin + 1e-9)
    assert np.all(d >= -W_RIGHT + params.bound_margin - 1e-9)


def test_evasion_is_smooth(track, params):
    """A kink is a path the controller cannot follow. Check curvature of d(u) is bounded."""
    obs = FakeObs(8.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    second = np.diff(d, 2) / params.resolution ** 2
    assert np.max(np.abs(second)) < 5.0


def test_evasion_wraps_across_the_start_line(track, params):
    """Planning from just before s=0 around an obstacle just after it."""
    ego = track.length - 3.0
    obs = FakeObs(2.0, d_center=-0.5)
    s, d, v = build_evasion(ego, 0.0, obs, choose_side(obs, track, params), track, params)
    assert np.all(s >= 0) and np.all(s < track.length)
    assert np.all(np.abs(np.diff(d)) < 0.2), 'd jumped, so the wrap was mishandled'


def test_speed_is_scaled_down_through_the_manoeuvre(track, params):
    obs = FakeObs(6.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    assert np.allclose(v, 5.0 * params.speed_scale)


def test_an_obstacle_on_top_of_us_is_not_planned_around(track, params):
    """No room for a lead-in means no spline; trailing is the honest answer."""
    assert build_evasion(0.0, 0.0, FakeObs(0.2), choose_side(FakeObs(0.2), track, params),
                         track, params) is None


# ------------------------------------------------------------------ end to end

def test_clear_track_is_clear_with_no_trajectory(track, params):
    r = plan(0.0, 0.0, [], track, params)
    assert r.status == CLEAR and r.collision_free
    assert len(r.s) == 0 and r.side is None and r.obstacle is None and r.note == 'clear'


def test_an_obstacle_produces_an_evasion(track, params):
    obs = FakeObs(6.0, d_center=-0.5)
    r = plan(0.0, 0.0, [obs], track, params)
    assert r.status == EVADING and r.collision_free
    assert len(r.s) > 10 and len(r.s) == len(r.d) == len(r.v)
    assert r.side == LEFT and r.obstacle is obs
    assert 'overtaking left' in r.note


def test_a_blocked_track_is_no_room_and_not_collision_free(track, params):
    """Same empty trajectory as CLEAR, opposite meaning: this one must stop the car."""
    blocker = FakeObs(6.0, width=2.8)
    r = plan(0.0, 0.0, [blocker], track, params)
    assert r.status == NO_ROOM and not r.collision_free
    assert len(r.s) == 0 and r.side is None and r.obstacle is blocker
    assert r.note.startswith('trailing')


def test_an_obstacle_on_top_of_us_is_too_close_and_not_collision_free(track, params):
    """The lead-in collapses (see build_evasion), so there is nothing safe to publish."""
    obs = FakeObs(0.5, d_center=-0.5)
    r = plan(0.0, 0.0, [obs], track, params)
    assert r.status == TOO_CLOSE and not r.collision_free
    assert len(r.s) == 0 and r.side is None and r.obstacle is obs


def test_the_empty_cases_differ_only_in_status(track, params):
    """Before PlanResult these three were indistinguishable to a caller."""
    results = [plan(0.0, 0.0, obs, track, params)
               for obs in ([], [FakeObs(6.0, width=2.8)], [FakeObs(0.5, d_center=-0.5)])]
    assert all(len(r.s) == 0 for r in results)
    assert [r.status for r in results] == [CLEAR, NO_ROOM, TOO_CLOSE]
    assert [r.collision_free for r in results] == [True, False, False]


@pytest.mark.parametrize('obstacles', [[], [FakeObs(6.0, d_center=-0.5)], [FakeObs(6.0, width=2.8)],
                                       [FakeObs(0.5, d_center=-0.5)], [FakeObs(40.0)]])
def test_status_and_trajectory_always_agree(track, params, obstacles):
    r = plan(0.0, 0.0, obstacles, track, params)
    assert r.status in STATUSES
    assert (len(r.s) > 0) == (r.status == EVADING)
    assert (r.side is not None) == (r.status == EVADING)


def test_the_nearest_obstacle_is_the_one_planned_around(track, params):
    """Two in the way: handle the one about to hit us, not the far one."""
    near, far = FakeObs(4.0, d_center=-0.6), FakeObs(9.0, d_center=0.6)
    r = plan(0.0, 0.0, [far, near], track, params)
    assert r.status == EVADING and r.obstacle is near
    assert r.side == LEFT, 'planned around the far obstacle instead of the near one'


# ------------------------------------------------------------------ problem 1: the shape

from planning.spliner import Spliner, body_fits, path_clear  # noqa: E402


def _apex_index(s, d, apex):
    return int(np.argmax(np.isclose(d, apex, atol=1e-9)))


@pytest.mark.parametrize('ego_d', [-0.3, 0.0, 0.3])
@pytest.mark.parametrize('obs_d', [-0.5, 0.5])
def test_the_path_only_moves_toward_the_apex(track, params, ego_d, obs_d):
    """The cubic bulged up to 0.3 m the wrong way first. From any start, d must head toward
    the chosen side at once and never back away before the apex."""
    obs = FakeObs(7.0, d_center=obs_d)
    choice = choose_side(obs, track, params)
    s, d, v = build_evasion(0.0, ego_d, obs, choice, track, params)
    i = _apex_index(s, d, choice.d_apex)
    assert i > 0, 'the apex is never reached'
    toward = np.sign(choice.d_apex - ego_d)
    steps = np.diff(d[:i + 1]) * toward
    assert np.all(steps >= -1e-12), f'moved away from the apex by {-steps.min():.4f} m'
    assert steps[1] > 0, 'the first step does not head toward the chosen side'


def test_the_rejoin_only_moves_back_toward_the_raceline(track, params):
    obs = FakeObs(7.0, d_center=-0.5)
    choice = choose_side(obs, track, params)
    s, d, v = build_evasion(0.0, 0.0, obs, choice, track, params)
    last_apex = len(d) - 1 - int(np.argmax(np.isclose(d[::-1], choice.d_apex, atol=1e-9)))
    back = np.diff(d[last_apex:]) * np.sign(-choice.d_apex)
    assert np.all(back >= -1e-12) and d[-1] == pytest.approx(0.0, abs=1e-9)


def test_transitions_respect_the_slope_limit(track, params):
    obs = FakeObs(7.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    slope = np.abs(np.diff(d)) / params.resolution
    assert slope.max() <= params.max_lateral_slope * 1.02


def test_the_apex_is_held_across_the_whole_footprint(track, params):
    """Full offset before the nose meets the obstacle, until the tail has left it."""
    obs = FakeObs(7.0, d_center=-0.5)
    choice = choose_side(obs, track, params)
    s, d, v = build_evasion(0.0, 0.0, obs, choice, track, params)
    held = (s >= obs.s_start - params.car_front - params.apex_margin + 0.01) & \
           (s <= obs.s_end + params.car_rear + params.apex_margin - 0.01)
    assert held.any() and np.allclose(d[held], choice.d_apex)


def test_too_close_when_even_the_steepest_transition_does_not_fit(track, params):
    obs = FakeObs(1.2, d_center=-0.5)      # full tier: reach by 1.2 - 0.25 - 0.45 - 0.15 = 0.35 m
    choice = choose_side(obs, track, params)
    assert build_evasion(0.0, 0.0, obs, choice, track, params) is None
    # The reduced tier can reach it (smaller apex offset), so this is an evasion there, not a stop.
    r = plan(0.0, 0.0, [obs], track, params)
    assert r.status == EVADING and r.tier == REDUCED
    # Nearer still: neither tier can reach, so it is too close.
    assert plan(0.0, 0.0, [FakeObs(0.6, d_center=-0.5)], track, params).status == TOO_CLOSE


def test_plan_refuses_a_way_round_that_another_obstacle_blocks(track, params):
    """Room at the first obstacle, but a second sits on the evasion line."""
    first = FakeObs(6.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, first, choose_side(first, track, params), track, params)
    second = FakeObs(6.8, d_center=float(d[np.argmin(np.abs(s - 6.8))]), width=0.3)
    assert not path_clear(s, d, [first, second], track, params)
    # A second obstacle that blocks the way round on either side (wide enough for both paths)
    wall = FakeObs(6.8, d_center=0.0, width=2.5)
    r = plan(0.0, 0.0, [first, wall], track, params)
    assert r.status == NO_ROOM and not r.collision_free


def test_path_clear_accepts_the_evasion_against_its_own_obstacle(track, params):
    obs = FakeObs(6.0, d_center=-0.5)
    s, d, v = build_evasion(0.0, 0.0, obs, choose_side(obs, track, params), track, params)
    assert path_clear(s, d, [obs], track, params)
    # this one sits off the line: the raceline itself clears it (car edge -0.15, its edge -0.35)
    assert path_clear(s, np.zeros_like(d), [obs], track, params)
    on_line = FakeObs(6.0, d_center=0.0)
    assert not path_clear(s, np.zeros_like(d), [on_line], track, params)   # the raceline hits it


# ------------------------------------------------------------------ problem 2: commitment


@pytest.fixture
def committed(track, params):
    """A Spliner that has just committed to passing an obstacle 7 m ahead, on the line."""
    sp = Spliner(track, params)
    obs = FakeObs(7.0, d_center=0.0)
    r = sp.step(0.0, 0.0, [obs])
    assert r.status == EVADING and not r.committed and sp.committed is not None
    return sp, obs


def _d_on(sp, s):
    c = sp.committed
    return float(np.interp(s, c.s, c.d))


def test_the_commitment_holds_where_stateless_planning_gives_up(track, params, committed):
    """0.25 m before the obstacle the stateless plan() says too close (the bug); the
    committed evasion carries on, unchanged."""
    sp, obs = committed
    first = sp.committed.s.copy(), sp.committed.d.copy()
    ego = obs.s_start - 0.25
    assert plan(ego, _d_on(sp, ego), [obs], track, params).status == TOO_CLOSE
    r = sp.step(ego, _d_on(sp, ego), [obs])
    assert r.status == EVADING and r.committed and r.released is None
    assert np.array_equal(sp.committed.s, first[0]) and np.array_equal(sp.committed.d, first[1])
    assert r.s[0] >= ego - params.resolution and len(r.s) < len(first[0])   # the rest of it


def test_release_when_passed(track, params, committed):
    sp, obs = committed
    end = sp.committed.s[-1]
    r = sp.step(end + 0.2, 0.0, [obs])
    assert r.released == 'passed' and r.status == CLEAR and sp.committed is None


def test_release_when_the_obstacle_is_gone_while_still_ahead(track, params, committed):
    sp, obs = committed
    d = _d_on(sp, 2.0)
    r = sp.step(2.0, d, [])
    assert r.released == 'gone' and r.collision_free and sp.committed is None
    # Out wide when released: back to the raceline from where the car is (REJOIN).
    assert abs(d) > params.rejoin_threshold
    assert r.status == EVADING and r.d[0] == pytest.approx(d) and r.obstacle is None


def test_an_obstacle_lost_from_view_alongside_is_held_until_passed(track, params, committed):
    """A forward sensor drops it once it is beside the car. Releasing then would steer the car
    back into it, so the commitment holds until 'passed'."""
    sp, obs = committed
    beside = obs.s_center - 0.2                  # nose well past the obstacle's start
    r = sp.step(beside, _d_on(sp, beside), [])
    assert r.status == EVADING and r.committed and r.released is None
    r = sp.step(sp.committed.s[-1] + 0.2, 0.0, [])
    assert r.released == 'passed'


def test_a_moved_obstacle_is_still_the_committed_one_within_tolerance(track, params, committed):
    sp, obs = committed
    nudged = FakeObs(obs.s_center + 0.1, d_center=obs.d_center + 0.03)
    r = sp.step(2.0, _d_on(sp, 2.0), [nudged])
    assert r.committed and r.released is None


def test_release_when_the_rest_is_no_longer_collision_free(track, params, committed):
    """Something new on the committed line: drop the evasion, and never return its path."""
    sp, obs = committed
    stale = sp.committed.s.copy(), sp.committed.d.copy()
    blocker = FakeObs(6.0, d_center=_d_on(sp, 6.0))
    r = sp.step(2.0, _d_on(sp, 2.0), [obs, blocker])
    assert r.released == 'blocked'
    assert not (r.status == EVADING and np.allclose(np.interp(6.0, r.s, r.d),
                                                    np.interp(6.0, *stale), atol=0.05))
    assert path_clear(r.s, r.d, [obs, blocker], track, params) or not r.collision_free


def test_release_when_the_car_is_too_far_off_the_committed_line(track, params, committed):
    sp, obs = committed
    on = _d_on(sp, 2.0)
    assert sp.step(2.0, on + params.max_commit_offset * 0.9, [obs]).committed
    actual = _d_on(sp, 2.1) + params.max_commit_offset + 0.05
    r = sp.step(2.1, actual, [obs])
    assert r.released == 'off line' and not r.committed
    assert r.status == EVADING                    # replanned, from where the car actually is
    assert r.s[0] == pytest.approx(2.1) and r.d[0] == pytest.approx(actual)


def test_a_commitment_is_not_kept_after_release(track, params, committed):
    sp, obs = committed
    sp.step(2.0, _d_on(sp, 2.0), [])              # gone
    assert sp.committed is None
    r = sp.step(2.05, 0.0, [])
    assert r.status == CLEAR and not r.committed and r.released is None


# ------------------------------------------------------------------ trailing (cold start)

from planning.spliner import (FOLLOWING, REGIONS, TRAIL_COLD, TRAIL_FORCED, PlanResult,  # noqa: E402
                              plan_inputs, trail, trailing_mode)

AGE = 0.5


def moving(s_center, d_center=0.0, vs=1.0):
    o = FakeObs(s_center, d_center)
    o.is_static = False
    o.vs = vs                                       # along-track speed, m/s (the tracker's)
    return o


def test_trail_before_collision_prediction_has_spoken():
    assert trailing_mode(False, None) == TRAIL_COLD
    assert trailing_mode(False, False) == TRAIL_COLD


def test_trail_while_collision_prediction_forces_it():
    assert trailing_mode(True, True) == TRAIL_FORCED


def test_regions_when_not_forced_or_no_opponent():
    assert trailing_mode(True, False) == REGIONS
    assert trailing_mode(True, None) == REGIONS


def test_without_trailing_the_old_staleness_rule_holds():
    assert plan_inputs(10.0, AGE, 9.9, None) == (REGIONS, 'no obstacle array yet')
    assert plan_inputs(10.0, AGE, 9.9, 9.0)[1] == 'obstacle array 1.00 s old'
    assert plan_inputs(10.0, AGE, 9.9, 9.9) == (REGIONS, None)
    assert plan_inputs(10.0, AGE, None, 9.9)[1] == 'no ego state yet'


def test_cold_start_plans_on_fresh_perceived_obstacles():
    assert plan_inputs(10.0, AGE, 9.9, None, True, 9.9) == (TRAIL_COLD, None)


def test_cold_start_without_perception_does_not_plan():
    assert plan_inputs(10.0, AGE, 9.9, None, True, None)[1] == 'no perceived obstacles yet'
    assert plan_inputs(10.0, AGE, 9.9, None, True, 9.0)[1] == 'perceived obstacles 1.00 s old'


def test_once_collision_prediction_has_spoken_its_silence_stops_planning():
    """No fallback to perception after the first region array: a dead node stops the car."""
    mode, why = plan_inputs(10.0, AGE, 9.9, 9.0, True, 9.9)
    assert mode == REGIONS and why == 'obstacle array 1.00 s old'


def test_forced_trailing_needs_both_inputs_fresh():
    assert plan_inputs(10.0, AGE, 9.9, 9.9, True, 9.9, True, 9.9) == (TRAIL_FORCED, None)
    assert plan_inputs(10.0, AGE, 9.9, 9.0, True, 9.9, True, 9.9)[1] == 'obstacle array 1.00 s old'
    assert plan_inputs(10.0, AGE, 9.9, 9.9, True, 9.0, True, 9.9)[1] == \
        'perceived obstacles 1.00 s old'


def test_a_stale_force_trailing_is_no_reason_to_trail():
    assert plan_inputs(10.0, AGE, 9.9, 9.9, True, 9.9, True, 9.0) == (REGIONS, None)


def test_trailing_follows_a_moving_obstacle_inside_the_gap_instead_of_stopping(track, params):
    opp = moving(2.5, vs=1.0)                       # s_start 2.25, nose at 0.45: 1.8 m
    r = trail(PlanResult(CLEAR, 'clear'), 0.0, [opp], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING and r.collision_free and r.obstacle is opp
    assert 'no collision prediction yet' in r.note
    # cap = vs - gain * (trail_gap - gap) = 1.0 - 1.0 * (2.0 - 1.8)
    assert r.speed_cap == pytest.approx(0.8)


def test_trailing_drives_on_while_the_moving_obstacle_is_further(track, params):
    clear = PlanResult(CLEAR, 'clear')
    assert trail(clear, 0.0, [moving(6.0)], track, params, 2.0, TRAIL_COLD) is clear


def test_trailing_never_passes_a_moving_obstacle(track, params):
    """Approached from 9 m to alongside: CLEAR or NO_ROOM, never an evasion round it."""
    sp = Spliner(track, params)
    for ego_s in np.arange(0.0, 9.5, 0.1):
        opp = moving(9.5)
        r = trail(sp.step(ego_s, 0.0, []), ego_s, [opp], track, params, 2.0, TRAIL_COLD)
        assert r.status in (CLEAR, FOLLOWING)       # never an evasion round a moving one
        if track.ds(ego_s + params.car_front, opp.s_start) < 2.0:
            assert r.status == FOLLOWING and r.speed_cap > 0.0


def test_trailing_follows_alongside_a_moving_obstacle(track, params):
    """Rear axle past its near edge, tail not past its far edge: still in the way, so followed."""
    opp = moving(5.0)
    r = trail(PlanResult(CLEAR, 'clear'), 5.1, [opp], track, params, 2.0, TRAIL_FORCED)
    assert r.status == FOLLOWING and 'forces trailing' in r.note and r.speed_cap > 0.0


def test_trailing_lets_go_once_the_moving_obstacle_is_behind(track, params):
    clear = PlanResult(CLEAR, 'clear')
    assert trail(clear, 5.5, [moving(5.0)], track, params, 2.0, TRAIL_COLD) is clear


def test_trailing_still_plans_round_a_static_obstacle(track, params):
    cone = FakeObs(6.0, d_center=-0.5)
    sp = Spliner(track, params)
    r = trail(sp.step(0.0, 0.0, [cone]), 0.0, [cone], track, params, 2.0, TRAIL_COLD)
    assert r.status == EVADING and r.side == LEFT


def test_trailing_refuses_a_way_round_a_static_obstacle_that_crosses_a_moving_one(track, params):
    cone, car = FakeObs(6.0, d_center=-0.5), moving(7.5, d_center=0.4)
    sp = Spliner(track, params)
    r = trail(sp.step(0.0, 0.0, [cone]), 0.0, [cone, car], track, params, 2.0, TRAIL_COLD)
    assert r.status == NO_ROOM and 'on the way left' in r.note


@pytest.mark.parametrize('refusal', [PlanResult(NO_ROOM, 'trailing: no feasible side'),
                                     PlanResult(TOO_CLOSE, 'too close')])
@pytest.mark.parametrize('others', [[], [moving(6.0)], [moving(1.0)]])
def test_trailing_never_turns_a_refusal_into_driving_on(track, params, refusal, others):
    assert not trail(refusal, 0.0, others, track, params, 2.0, TRAIL_COLD).collision_free


# ------------------------------------------------------------------ the clearance violation

def test_an_obstacle_the_car_is_inside_is_still_in_the_way(track, params):
    """Near edge behind the rear axle, far edge ahead: not passed, so not ignored."""
    region = long_obs(-1.0 % track.length, 2.0)
    assert obstacles_ahead([region], 0.0, track, params) == [region]


def test_an_obstacle_fully_passed_is_ignored(track, params):
    assert obstacles_ahead([long_obs(track.length - 3.0, track.length - 0.5)], 0.0,
                           track, params) == []


def test_inside_a_region_the_replan_refuses_instead_of_clearing(track, params):
    """The violation: released mid-pass, the replan said CLEAR beside the opponent."""
    region = long_obs(track.length - 0.5, 2.5, d_right=-0.4, d_left=0.2)
    r = plan(0.0, 0.0, [region], track, params)
    assert r.status == TOO_CLOSE and not r.collision_free and r.obstacle is region


def test_an_obstacle_the_car_is_inside_comes_first(track, params):
    inside, ahead = long_obs(track.length - 0.5, 1.5), FakeObs(3.0)
    assert obstacles_ahead([ahead, inside], 0.0, track, params) == [inside, ahead]


def test_the_committed_region_moving_onto_the_path_alongside_is_held(track, params):
    """collision_prediction's region, recomputed while the car is beside it, shifts 1 m on
    and onto the rest of the path. Releasing was the violation; it is held until passed."""
    sp = Spliner(track, params)
    region = long_obs(6.0, 9.0, d_right=-0.3, d_left=0.3)
    assert sp.step(0.0, 0.0, [region]).status == EVADING
    side = 1.0 if sp.committed.side == LEFT else -1.0
    beside = region.s_start - 0.3                 # nose 0.15 m into the region
    moved = long_obs(7.0, 10.0, d_right=-0.3 + 0.4 * side, d_left=0.3 + 0.4 * side)
    assert sp._is_committed_one(moved)
    assert not path_clear(sp.committed.s, sp.committed.d, [moved], track, params)
    r = sp.step(beside, _d_on(sp, beside), [moved])
    assert r.status == EVADING and r.committed and r.released is None
    assert sp.step(sp.committed.s[-1] + 0.2, 0.0, [moved]).released == 'passed'


def test_a_new_obstacle_on_the_path_alongside_still_releases(track, params, committed):
    """Holding is for the committed obstacle only; a different one must still block."""
    sp, obs = committed
    beside = obs.s_start - 0.3
    u_end = sp.committed.s[-1]
    new_s = obs.s_end + 0.6 + (u_end - obs.s_end - 0.6) / 2      # on the rejoin, clear of it
    newcomer = FakeObs(new_s, d_center=_d_on(sp, new_s))
    assert not sp._is_committed_one(newcomer)
    r = sp.step(beside, _d_on(sp, beside), [obs, newcomer])
    assert r.released == 'blocked'


def test_before_the_nose_reaches_it_a_moved_committed_obstacle_still_blocks(track, params,
                                                                            committed):
    sp, obs = committed
    side = 1.0 if sp.committed.side == LEFT else -1.0
    moved = FakeObs(obs.s_center, d_center=obs.d_center + 0.4 * side)   # within tolerance
    assert sp._matches(moved)
    r = sp.step(2.0, _d_on(sp, 2.0), [moved])
    assert r.released == 'blocked'


def test_a_region_that_slid_clear_of_its_old_span_is_still_the_committed_one(track, params):
    """Same id: the porto case, where the recomputed region slid 1.3 m in 0.7 s. It is the
    same obstacle, and the car is not alongside it as it is now (its start is still ahead of
    the nose), so it is re-planned on the committed side. Moved onto the committed side
    with no room left there, that re-plan fails and the evasion is released: the car stops
    rather than hold a path the region now crosses."""
    sp = Spliner(track, params)
    region = long_obs(6.0, 7.5, d_right=-0.3, d_left=0.3)
    region.id = 0
    assert sp.step(0.0, 0.0, [region]).status == EVADING
    side = 1.0 if sp.committed.side == LEFT else -1.0
    slid = long_obs(7.8, 9.3, d_right=-0.3 + 0.5 * side, d_left=0.3 + 0.5 * side)
    slid.id = 0
    beside = region.s_start - 0.3
    assert sp._is_committed_one(slid)
    r = sp.step(beside, _d_on(sp, beside), [slid])
    # Either released (no room / too close on the committed side), or re-planned on the reduced
    # tier with a body-clear path: the squeeze may find room the full tier did not.
    if r.status == EVADING:
        assert r.tier == REDUCED and r.replanned
        assert body_fits(r.s, r.d, track, params)
    else:
        assert r.released in ('no room on the committed side', 'too close') and not r.collision_free


def test_an_obstacle_with_another_id_is_not_the_committed_one(track, params, committed):
    sp, obs = committed
    obs.id = 3
    other = FakeObs(obs.s_center, obs.d_center)
    other.id = 4
    assert not sp._is_committed_one(other)


# ------------------------------------------------------------------ hold from commit, by id

from planning.spliner import arc  # noqa: E402

def _committed_on_region(track, params, rid=0):
    sp = Spliner(track, params)
    region = long_obs(7.0, 8.5, d_right=-0.3, d_left=0.3)
    region.id = rid
    r = sp.step(0.0, 0.0, [region])
    assert r.status == EVADING and sp.committed is not None
    side = 1.0 if sp.committed.side == LEFT else -1.0
    return sp, region, side


def test_a_region_moving_beyond_tolerance_is_re_planned_on_the_same_side(track, params):
    """Run 4's 77 'gone' drops: same id, moved 1 m. Re-planned round where it is now."""
    sp, region, side = _committed_on_region(track, params)
    first_side = sp.committed.side
    moved = long_obs(8.0, 9.5, d_right=-0.3, d_left=0.3)        # s_center moved 1 m
    moved.id = 0
    assert not sp._matches(moved)
    ego_d = _d_on(sp, 2.0)
    r = sp.step(2.0, ego_d, [moved])
    assert r.replanned and r.committed and r.released is None
    assert r.status == EVADING and r.side == first_side and r.obstacle is moved
    assert r.d[0] == pytest.approx(ego_d) and track.ds(2.0, r.s[0]) == pytest.approx(0.0)
    assert path_clear(r.s, r.d, [moved], track, params)
    # Full clearance at the apex, round the region as it is now, not where it was.
    apex = r.d[np.argmax(np.abs(r.d))]
    assert abs(apex) == pytest.approx(0.3 + params.car_width / 2 + params.evasion_dist)


def test_a_region_moving_onto_the_path_is_re_planned_round_it_on_the_same_side(track, params):
    """Run 4's 42 'blocked' drops: same id, now across the committed path. Holding planned
    through the opponent; the re-plan goes round where it is now, on the same side."""
    sp, region, side = _committed_on_region(track, params)
    first_side = sp.committed.side
    onto = long_obs(7.5, 9.0, d_right=-0.3 + 0.4 * side, d_left=0.3 + 0.4 * side)
    onto.id = 0
    assert not path_clear(sp.committed.s, sp.committed.d, [onto], track, params)
    r = sp.step(2.0, _d_on(sp, 2.0), [onto])
    assert r.replanned and r.side == first_side and r.released is None
    assert path_clear(r.s, r.d, [onto], track, params)


def test_no_room_on_the_committed_side_releases(track, params):
    """The region moved over to the committed side, against the wall: release, plan afresh."""
    sp, region, side = _committed_on_region(track, params)
    wall_side = long_obs(7.5, 9.0, d_right=-0.3 + 1.1 * side, d_left=0.3 + 1.1 * side)
    wall_side.id = 0
    r = sp.step(2.0, _d_on(sp, 2.0), [wall_side])
    assert r.released == 'no room on the committed side' and not r.replanned


def test_a_region_that_slid_past_the_committed_one_is_re_planned_not_held(track, params):
    """The porto failure: the nose passed the COMMITTED region's start, but the region (same
    id) had slid ahead of the car. Holding as if alongside kept a path whose rejoin cut into
    the opponent; the car is not alongside the region as it is now, so re-plan round it."""
    sp, region, side = _committed_on_region(track, params)
    first_side = sp.committed.side
    ego_s = region.s_start - 0.3                       # nose 0.15 m past the committed start
    ego_d = _d_on(sp, ego_s)
    ahead = long_obs(11.0, 12.5, d_right=-0.3, d_left=0.3)
    ahead.id = 0
    r = sp.step(ego_s, ego_d, [ahead])
    assert r.replanned and r.side == first_side and r.released is None
    # Out wide across the region as it is now, not back on the raceline before it.
    u = arc(r.s, track.length)
    at = np.interp(track.ds(ego_s, 11.75), u, r.d)
    assert abs(at) >= 0.3 + params.car_width / 2 + params.evasion_dist - 1e-6
    assert path_clear(r.s, r.d, [ahead], track, params)


def test_a_region_that_has_not_moved_keeps_its_path(track, params):
    sp, region, side = _committed_on_region(track, params)
    first = sp.committed.s.copy(), sp.committed.d.copy()
    same = long_obs(7.05, 8.55, d_right=-0.3, d_left=0.3)
    same.id = 0
    r = sp.step(2.0, _d_on(sp, 2.0), [same])
    assert r.committed and not r.replanned and r.released is None
    assert np.array_equal(sp.committed.s, first[0]) and np.array_equal(sp.committed.d, first[1])


def test_a_region_that_disappears_before_the_car_reaches_it_is_gone(track, params):
    sp, region, side = _committed_on_region(track, params)
    r = sp.step(2.0, _d_on(sp, 2.0), [])
    assert r.released == 'gone'


def test_another_id_on_the_path_still_releases_before_the_car_reaches_it(track, params):
    sp, region, side = _committed_on_region(track, params)
    other = FakeObs(5.0, d_center=_d_on(sp, 5.0))
    other.id = 7
    r = sp.step(2.0, _d_on(sp, 2.0), [region, other])
    assert r.released == 'blocked'


# ------------------------------------------------------------------ rejoin from the car

def test_after_a_release_the_new_plan_starts_where_the_car_is(track, params):
    """Released out wide: no snap back to d = 0, a path from the car's d to the raceline."""
    sp, region, side = _committed_on_region(track, params)
    ego_s = 6.0
    ego_d = _d_on(sp, ego_s)
    assert abs(ego_d) > 0.3
    r = sp.step(ego_s, ego_d, [])                      # gone: but the nose is short of it
    assert r.released == 'gone'
    assert r.status == EVADING and r.obstacle is None and 'rejoining' in r.note
    assert sp.committed is None                         # never committed
    assert r.d[0] == pytest.approx(ego_d, abs=1e-9) and abs(r.d[-1]) < 1e-9
    assert track.ds(ego_s, r.s[0]) == pytest.approx(0.0, abs=1e-9)
    assert np.all(np.diff(np.abs(r.d)) <= 1e-12)        # only ever towards the raceline
    slope = np.abs(np.diff(r.d) / np.diff(arc(r.s, track.length)))
    assert slope.max() <= params.max_lateral_slope + 1e-6


def test_rejoining_is_re_derived_from_the_car_and_ends_near_the_raceline(track, params):
    sp, region, side = _committed_on_region(track, params)
    sp.step(6.0, 0.4 * side, [])                         # released out wide
    r = sp.step(6.5, 0.2 * side, [])
    assert r.status == EVADING and r.d[0] == pytest.approx(0.2 * side)
    r = sp.step(7.0, 0.05 * side, [])
    assert r.status == CLEAR and len(r.s) == 0
    assert sp.step(7.5, 0.3 * side, []).status == CLEAR  # no evasion behind it any more


def test_plain_driving_off_the_raceline_stays_clear(track, params):
    """No evasion behind it: tracking error alone never produces a rejoin path."""
    assert Spliner(track, params).step(0.0, 0.4, []).status == CLEAR


def test_a_rejoin_with_something_on_it_refuses(track, params):
    sp, region, side = _committed_on_region(track, params)
    blocker = FakeObs(6.6, d_center=0.25 * side)
    blocker.is_static = False
    r = sp.step(6.0, 0.4 * side, [blocker])
    assert not r.collision_free


# ------------------------------------------------------ speed-matched trailing (adaptive cruise)


def test_a_slower_moving_opponent_ahead_never_commands_zero_speed(track, params):
    """Inside the trail gap at any closeness, the cap stays at or above follow_min_speed."""
    for gap in np.linspace(-0.5, 1.9, 25):       # strictly inside the 2.0 m trail gap
        opp = moving(0.45 + gap + 0.25, vs=0.05)    # nose at 0.45; s_start = gap + nose
        r = trail(PlanResult(CLEAR, 'clear'), 0.0, [opp], track, params, 2.0, TRAIL_COLD)
        assert r.status == FOLLOWING and r.collision_free
        assert r.speed_cap >= params.follow_creep_speed - 1e-9 > 0.0


def test_a_decelerating_opponent_keeps_the_gap_and_the_car_never_stops(track, params):
    """Closed loop: the car drives at the cap while following. The opponent slows from 1.5 m/s
    to 0.4 m/s. The gap must stay clear of contact and settle toward the trail gap."""
    dt, ego_s = 0.05, 0.0
    opp_s, opp_v = 2.2, 1.5                       # s_start 1.95: gap 1.5 m, inside trail_gap 2.0
    ego_v = opp_v                                 # matched already: a full-speed car would be a TTC stop
    gaps, caps = [], []
    for _ in range(int(30.0 / dt)):
        opp = moving(opp_s, vs=opp_v)
        r = trail(PlanResult(CLEAR, 'clear'), ego_s, [opp], track, params, 2.0, TRAIL_COLD,
                  ego_v=ego_v)
        assert r.status == FOLLOWING, r.note     # never a stop
        caps.append(r.speed_cap)
        gaps.append(float(track.ds(ego_s + params.car_front, opp.s_start)))
        ego_v = min(5.0, r.speed_cap)            # the car drives at the cap
        ego_s += ego_v * dt
        opp_v = max(0.4, opp_v - 0.5 * dt)       # decelerates, then cruises at 0.4 m/s
        opp_s += opp_v * dt
        if gaps[-1] >= 2.0:                      # the gap is clear: the cap no longer binds
            ego_v = 5.0
    assert min(gaps) > 0.0                       # no contact
    assert min(caps) >= 0.4 - 1e-9              # never faster than the opponent's 0.4 m/s floor
    assert gaps[-1] == pytest.approx(2.0, abs=0.35)   # settles at the trail gap


def test_a_closing_obstacle_inside_time_to_contact_stops(track, params):
    """Closing at 4.5 m/s on an obstacle 0.5 m ahead: time to contact 0.1 s, under ttc_min."""
    opp = moving(0.45 + 0.5 + 0.25, vs=0.5)
    r = trail(PlanResult(CLEAR, 'clear'), 0.0, [opp], track, params, 2.0, TRAIL_COLD, ego_v=5.0)
    assert r.status == NO_ROOM and 'time to contact' in r.note and not r.collision_free


def test_no_time_to_contact_stop_without_the_ego_speed(track, params):
    """ego_v None keeps the speed-matched follow (the check needs the speed it is given)."""
    opp = moving(0.45 + 0.5 + 0.25, vs=0.5)
    r = trail(PlanResult(CLEAR, 'clear'), 0.0, [opp], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING


# A geometry where plan() says TOO_CLOSE on the test circle (both static and moving): the
# obstacle's near edge sits just ahead of the nose, and no apex is reachable.
TOO_CLOSE_CENTRE, TOO_CLOSE_D = 0.8, -0.5


def test_too_close_behind_a_moving_obstacle_is_followed_not_stopped(track, params):
    """The Manager's rule (c92889f chain run, 473.9-474.6 s): a moving car ahead with no
    reachable apex is FOLLOWING at a non-zero cap, never a stop."""
    assert plan(0.0, 0.0, [FakeObs(TOO_CLOSE_CENTRE, d_center=TOO_CLOSE_D)], track,
                params).status == TOO_CLOSE
    opp = moving(TOO_CLOSE_CENTRE, d_center=TOO_CLOSE_D, vs=1.0)
    upstream = plan(0.0, 0.0, [opp], track, params)
    assert upstream.status == TOO_CLOSE and upstream.obstacle is opp
    r = trail(upstream, 0.0, [opp], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING and r.collision_free
    assert r.speed_cap >= params.follow_creep_speed > 0.0
    assert 'too close' not in r.note


def test_a_static_obstacle_that_is_too_close_still_stops(track, params):
    static = FakeObs(TOO_CLOSE_CENTRE, d_center=TOO_CLOSE_D)
    up = plan(0.0, 0.0, [static], track, params)
    assert up.status == TOO_CLOSE
    r = trail(up, 0.0, [static], track, params, 2.0, TRAIL_COLD)
    assert r.status == TOO_CLOSE and not r.collision_free


def test_too_close_behind_a_moving_obstacle_still_stops_on_time_to_contact(track, params):
    opp = moving(TOO_CLOSE_CENTRE, d_center=TOO_CLOSE_D, vs=0.5)
    up = plan(0.0, 0.0, [opp], track, params)
    assert up.status == TOO_CLOSE
    r = trail(up, 0.0, [opp], track, params, 2.0, TRAIL_COLD, ego_v=5.0)
    assert r.status == NO_ROOM and 'time to contact' in r.note and not r.collision_free


def test_an_evasion_into_a_moving_car_inside_the_gap_is_abandoned_for_a_follow(track, params):
    """An EVADING plan (round a moving obstacle) with a moving car inside trail_gap: follow."""
    evader = moving(6.0, d_center=-0.5)
    r = trail(PlanResult(EVADING, 'overtaking left', side=LEFT, obstacle=evader), 0.0,
              [moving(2.5, vs=1.0)], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING and r.collision_free and r.speed_cap > 0.0


def test_a_moving_car_on_the_evasion_path_is_followed_not_stopped(track, params):
    """Evading a moving obstacle; another moving car sits on the evasion path (outside the
    gap): the evasion is abandoned and the car follows at a non-zero cap."""
    evader = moving(5.0, d_center=-0.5)
    sp = Spliner(track, params)
    first = sp.step(0.0, 0.0, [evader])
    assert first.status == EVADING and first.obstacle is evader
    car = moving(7.5, d_center=0.4)
    r = trail(first, 0.0, [evader, car], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING and r.collision_free and r.speed_cap > 0.0


def test_an_evasion_round_a_static_obstacle_with_a_moving_car_inside_the_gap_still_stops(track, params):
    """Zero speed stays for the static obstacle round which the car is evading."""
    cone = FakeObs(6.0, d_center=-0.5)
    r = trail(PlanResult(EVADING, 'overtaking left', side=LEFT, obstacle=cone), 0.0,
              [moving(2.5, vs=1.0)], track, params, 2.0, TRAIL_COLD)
    assert r.status == NO_ROOM and not r.collision_free


def test_an_upstream_stop_is_never_turned_into_a_follow(track, params):
    opp = moving(2.5, vs=1.0)
    stop = PlanResult(NO_ROOM, 'trailing: no feasible side')
    assert trail(stop, 0.0, [opp], track, params, 2.0, TRAIL_COLD) is stop


# ------------------------------------------------------------ margin tiers (porto, static car)

import os as _os  # noqa: E402
from planning.spliner import FULL, REDUCED, choose_side_tiered, reduced_params, side_limits  # noqa: E402

_PORTO = _os.path.join(_os.path.dirname(__file__), 'fixtures', 'porto_odom_trial')


@pytest.fixture(scope='module')
def porto():
    return FrenetConverter.from_track(_PORTO)


def test_the_porto_static_car_passes_on_the_right_via_the_reduced_tier(porto):
    """The oracle run's stop: a static car on the line, 4 m ahead, 1.2 m road at s 23.3, the
    oracle's 0.40 m footprint (+-0.20). Full margins: no side. Reduced: right, with room."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    full = choose_side(car, porto, p)
    assert full.side is None and full.reason == 'no feasible side'
    r = plan(19.3, 0.0, [car], porto, p)
    assert r.status == EVADING and r.side == RIGHT and r.tier == REDUCED
    assert 'reduced margins' in r.note
    assert r.collision_free


def test_the_reduced_tier_is_only_the_squeeze_not_the_default(porto):
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    choice, tier, used = choose_side_tiered(car, porto, p)
    assert tier == REDUCED and used == reduced_params(p)
    assert used.bound_margin == p.reduced_bound_margin
    assert used.evasion_dist == p.reduced_evasion_dist


def test_a_wide_section_still_uses_full_margins(track, params):
    """Enough room at full margins: the first choice holds, no squeeze, no tier note."""
    cone = FakeObs(6.0, d_center=-0.5)
    sp = Spliner(track, params)
    r = trail(sp.step(0.0, 0.0, [cone]), 0.0, [cone], track, params, 2.0, TRAIL_COLD)
    assert r.status == EVADING and r.tier == FULL
    assert 'reduced margins' not in r.note


def test_a_truly_blocked_section_still_stops(porto):
    """Free width under car + reduced margins on both sides: stop, and say both tiers failed."""
    blocker = FakeObs(23.3, d_center=0.0, length=0.5, width=1.7)   # 0.85 m each side
    p = SplinerParams()
    r = plan(19.3, 0.0, [blocker], porto, p)
    assert r.status == NO_ROOM and not r.collision_free
    assert 'full and reduced margins' in r.note


def test_a_committed_squeeze_is_replanned_on_the_reduced_tier(porto):
    """A squeeze started on the reduced tier keeps it on re-plan (no drop back to full)."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    sp = Spliner(porto, p)
    assert sp.step(19.3, 0.0, [car]).tier == REDUCED
    assert sp.committed is not None and sp.committed.tier == REDUCED



# ------------------------------------------------- body clearance (porto; one definition)

def _edge_clearances(r, conv, car, params):
    """Body clearance along an evasion: (min wall, min obstacle) on the squeezed side."""
    half = params.car_width / 2.0
    left, right = conv.width_at(np.asarray(r.s, dtype=float))
    wall = np.minimum((np.asarray(r.d) - half) - np.asarray(right, dtype=float),
                      np.asarray(left, dtype=float) - (np.asarray(r.d) + half))
    near = (np.asarray(r.s) > car.s_start - 0.5) & (np.asarray(r.s) < car.s_end + 0.5)
    obs = np.where(near, (car.d_right - (np.asarray(r.d) + half)) if r.side == RIGHT
                   else ((np.asarray(r.d) - half) - car.d_left), np.inf)
    return float(wall.min()), float(obs.min())


def test_porto_full_tier_is_short_on_the_right_by_the_body_arithmetic(porto):
    """Full: wall 0.10, obstacle 0.35 body clearance. Right side needs 0.70 m, has 0.657."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    lo_l, hi_l, lo_r, hi_r = side_limits(car, porto, SplinerParams())
    assert hi_r - lo_r == pytest.approx(-0.043, abs=1e-3)       # short by 4.3 cm
    assert hi_l - lo_l < 0.0


def test_porto_reduced_tier_passes_with_body_clearance_on_both_sides(porto):
    """The oracle geometry (s 23.3, obstacle +-0.20): right side via the reduced tier, with
    at least 5 cm of real body clearance to the wall and to the obstacle, on the planned path."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    r = plan(19.3, 0.0, [car], porto, p)
    assert r.status == EVADING and r.side == RIGHT and r.tier == REDUCED
    tp = reduced_params(p)                       # the tier the path was planned on
    assert body_fits(r.s, r.d, porto, tp)
    wall, obs = _edge_clearances(r, porto, car, tp)
    assert wall >= 0.05 and obs >= 0.05, (wall, obs)


def test_the_s14_to_18_ramp_never_crosses_the_edge(porto):
    """Nearer to the obstacle, the early ramp crosses the narrow stretch (right edge -0.28 at
    s 16). Either the planner refuses that ramp and holds the line, or the path it plans stays
    clear of the edge. It must never plan a path that crosses it."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    for ego in np.arange(13.0, 18.01, 0.5):
        r = plan(float(ego), 0.0, [car], porto, p)
        if r.status == EVADING:
            tp = reduced_params(p) if r.tier == REDUCED else p
            assert body_fits(r.s, r.d, porto, tp), f'ego {ego}: path crosses the body clearance'
            wall, _ = _edge_clearances(r, porto, car, tp)
            assert wall >= 0.0


def test_a_blocked_section_still_stops_with_body_clearances(porto):
    blocker = FakeObs(23.3, d_center=0.0, length=0.5, width=1.7)     # 0.85 m each side
    r = plan(19.3, 0.0, [blocker], porto, SplinerParams())
    assert r.status == NO_ROOM and not r.collision_free
    assert 'full and reduced margins' in r.note


def test_body_fits_refuses_a_path_into_the_edge(porto):
    """A centre-line at the edge is a body crossing: refused, not clamped."""
    s = np.array([16.0, 17.0])
    left, right = porto.width_at(s)
    d = np.asarray(right, float) + 0.0      # centre on the right edge itself
    assert not body_fits(s, d, porto, SplinerParams())


def test_the_evasion_path_is_not_clamped_into_the_track(porto):
    """build_evasion no longer pushes the path inside the margin: a path that needs it is refused."""
    car = FakeObs(23.3, d_center=0.0, length=0.5, width=0.4)
    p = SplinerParams()
    choice = choose_side(car, porto, p)
    if choice.side is None:
        choice = choose_side(car, porto, reduced_params(p))
    built = build_evasion(19.3, 0.0, car, choice, porto, reduced_params(p))
    assert built is not None
    s, d, _ = built
    assert body_fits(s, d, porto, reduced_params(p))          # fits by its own check, not a clamp


def test_a_refusal_round_a_moving_car_beyond_the_trail_gap_is_followed_not_stopped(track, params):
    """Porto 33f0f25, 986-998 s: NO_ROOM ("body does not fit") with car 2 MOVING 3-7 m ahead, beyond
    trail_gap. The refusal must be a follow (cap > 0), not a zero-speed stop."""
    opp = moving(5.0, vs=1.0)                         # nose 4.5 m behind its near edge: beyond 2.0 m
    refusal = PlanResult(NO_ROOM, 'trailing: the body does not fit the right side of the track',
                         obstacle=opp)
    r = trail(refusal, 0.0, [opp], track, params, 2.0, TRAIL_COLD)
    assert r.status == FOLLOWING and r.collision_free and r.speed_cap > 0.0


def test_a_refusal_round_a_static_obstacle_still_stops_with_a_moving_car_ahead(track, params):
    cone = FakeObs(6.0, d_center=-0.5)
    refusal = PlanResult(NO_ROOM, 'trailing: no feasible side', obstacle=cone)
    r = trail(refusal, 0.0, [moving(5.0, vs=1.0)], track, params, 2.0, TRAIL_COLD)
    assert r.status == NO_ROOM and not r.collision_free
