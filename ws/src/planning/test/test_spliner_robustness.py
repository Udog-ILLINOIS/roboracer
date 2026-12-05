"""Spliner robustness (refiner audit items 8 and 9): a rejoin that does not fit is refused, not
clamped; a non-finite obstacle is refused (NO_ROOM), not silently dropped. Offline, host."""
from types import SimpleNamespace

import numpy as np
import pytest

from planning.frenet import FrenetConverter
from planning.spliner import NO_ROOM, EVADING, Spliner, SplinerParams, non_finite, trail, CLEAR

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


def test_non_finite_obstacle_extents_are_refused_not_dropped(conv):
    """Audit item 8: a NaN s_start made every comparison False, so the obstacle was dropped and the planner
    said CLEAR. It must say NO_ROOM."""
    bad = SimpleNamespace(s_start=float('nan'), s_end=6.0, d_left=0.3, d_right=-0.3, is_static=True,
                          vs=0.0, vd=0.0, s_center=5.5, d_center=0.0, id=1)
    assert non_finite([bad])
    r = Spliner(conv, SplinerParams()).step(5.0, 0.0, [bad])
    assert r.status == NO_ROOM


def test_non_finite_perceived_obstacle_refused_in_trailing(conv):
    bad = SimpleNamespace(s_start=5.5, s_end=float('inf'), d_left=0.3, d_right=-0.3, is_static=False,
                          vs=1.0, vd=0.0, s_center=6.0, d_center=0.0, id=2)
    r = trail(Spliner(conv, SplinerParams()).step(5.0, 0.0, []), 5.0, [bad], conv,
              SplinerParams(), 2.0, 'test', ego_v=3.0)
    assert r.status == NO_ROOM


def test_finite_obstacles_are_not_refused(conv):
    ok = SimpleNamespace(s_start=7.0, s_end=8.0, d_left=0.3, d_right=-0.3, is_static=True,
                         vs=0.0, vd=0.0, s_center=7.5, d_center=0.0, id=3)
    assert not non_finite([ok])
