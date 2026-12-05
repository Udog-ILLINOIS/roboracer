"""Spliner robustness (refiner audit items 8 and 9): a rejoin that does not fit is refused, not
clamped; a non-finite obstacle is dropped (never NO_ROOM), and a dropped one does not leave a trusted CLEAR.
Offline, host."""
from types import SimpleNamespace

import numpy as np
import pytest

from planning.frenet import FrenetConverter
from planning.spliner import (CLEAR, EVADING, FOLLOWING, NO_ROOM, Spliner, SplinerParams,
                              degrade_for_dropped, degraded_follow, finite_obstacles, non_finite, trail)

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


def test_a_rejoin_that_does_not_fit_the_track_is_refused_not_clamped(conv):
    """Audit item 9: the car is at d = 0.95, outside the body-clear band (edge 1.0, half car 0.15, margin 0.10).
    The old code clamped the rejoin path into the track and planned it. It must be refused."""
    planner = Spliner(conv, SplinerParams())
    r = planner._rejoin(5.0, 0.95, [], None)
    assert r.status == NO_ROOM
    assert len(r.s) == 0


def test_a_rejoin_that_fits_still_rejoins(conv):
    """The refusal must not stop a normal rejoin: from d = 0.4 the path fits and is planned."""
    planner = Spliner(conv, SplinerParams())
    r = planner._rejoin(5.0, 0.4, [], None)
    assert r.status == EVADING
    assert len(r.s) > 0


def test_non_finite_obstacle_is_dropped_not_a_stop(conv):
    """Refiner audit item 8 (manager, 2026-12-04): a non-finite obstacle is dropped, never NO_ROOM. The
    plan is the one the rest of the obstacles give: here none, so the same as an empty road."""
    bad = SimpleNamespace(s_start=float('nan'), s_end=6.0, d_left=0.3, d_right=-0.3, is_static=True,
                          vs=0.0, vd=0.0, s_center=5.5, d_center=0.0, id=1)
    assert non_finite([bad])
    r = Spliner(conv, SplinerParams()).step(5.0, 0.0, [bad])
    assert r.status == CLEAR
    assert r.status == Spliner(conv, SplinerParams()).step(5.0, 0.0, []).status


def test_a_nan_speed_is_also_non_finite(conv):
    """vs is read by the follow speed cap: a NaN there must be dropped too."""
    bad = SimpleNamespace(s_start=7.0, s_end=8.0, d_left=0.3, d_right=-0.3, is_static=False,
                          vs=float('nan'), vd=0.0, s_center=7.5, d_center=0.0, id=4)
    assert non_finite([bad])
    assert finite_obstacles([bad]) == []


def test_non_finite_perceived_obstacle_dropped_in_trailing(conv):
    bad = SimpleNamespace(s_start=5.5, s_end=float('inf'), d_left=0.3, d_right=-0.3, is_static=False,
                          vs=1.0, vd=0.0, s_center=6.0, d_center=0.0, id=2)
    base = Spliner(conv, SplinerParams()).step(5.0, 0.0, [])
    r = trail(Spliner(conv, SplinerParams()).step(5.0, 0.0, []), 5.0, [bad], conv,
              SplinerParams(), 2.0, 'test', ego_v=3.0)
    assert r.status == base.status == CLEAR


def test_finite_obstacles_are_not_refused(conv):
    ok = SimpleNamespace(s_start=7.0, s_end=8.0, d_left=0.3, d_right=-0.3, is_static=True,
                         vs=0.0, vd=0.0, s_center=7.5, d_center=0.0, id=3)
    assert not non_finite([ok])


def test_a_recent_drop_turns_an_empty_clear_into_following_at_the_known_cap():
    st, note, cap = degrade_for_dropped(CLEAR, 'clear road', 0.0, True, 2.5)
    assert st == FOLLOWING and cap == 2.5 and 'non-finite' in note


def test_a_recent_drop_with_no_known_cap_stays_clear():
    st, note, cap = degrade_for_dropped(CLEAR, 'clear road', 0.0, True, None)
    assert st == CLEAR and 'no speed cap known' in note


def test_no_drop_leaves_the_plan_alone():
    assert degrade_for_dropped(CLEAR, 'clear road', 0.0, False, 2.5) == (CLEAR, 'clear road', 0.0)


def test_a_drop_never_changes_an_evasion_or_a_follow():
    assert degrade_for_dropped(FOLLOWING, 'f', 1.0, True, 2.5) == (FOLLOWING, 'f', 1.0)
    assert degrade_for_dropped(NO_ROOM, 'n', 0.0, True, 2.5) == (NO_ROOM, 'n', 0.0)


def test_a_wrong_frame_ego_follows_at_its_own_speed_not_a_stop():
    r = degraded_follow(3.2, 1.0, 'frame')
    assert r.status == FOLLOWING and r.speed_cap == 3.2 and len(r.s) == 0


def test_a_wrong_frame_ego_at_a_crawl_still_has_the_floor_never_zero():
    assert degraded_follow(0.1, 1.0, 'frame').speed_cap == 1.0
    assert degraded_follow(None, 1.0, 'frame').speed_cap == 1.0
    assert degraded_follow(float('nan'), 1.0, 'frame').speed_cap == 1.0
