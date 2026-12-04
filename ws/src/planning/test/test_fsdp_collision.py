"""FSDP collision interval (planning/fsdp_collision.py), Eq 7-8 of arXiv 2503.06075."""
import numpy as np
import pytest

from planning.fsdp_collision import collision_interval, forward_simulate, wrap_gap

BIG_LAP = 1000.0


def const(v):
    return lambda s: np.full(np.shape(s), float(v))


def test_wrap_gap_takes_the_short_way_round():
    assert wrap_gap(99.0, 1.0, 100.0) == pytest.approx(2.0)
    assert wrap_gap(1.0, 99.0, 100.0) == pytest.approx(-2.0)


def test_forward_simulate_constant_acceleration_and_speed():
    se, so = forward_simulate(0.0, 2.0, 1.0, 10.0, 3.0, const(3.0), horizon=4, dt=0.5, lap=BIG_LAP)
    # ego: s(k+1) = s + v dt + 0.5 a dt^2, v(k+1) = v + a dt
    assert se[1] == pytest.approx(0.0 + 2.0 * 0.5 + 0.5 * 1.0 * 0.25)
    assert se[2] == pytest.approx(se[1] + 2.5 * 0.5 + 0.5 * 0.25)
    assert so[-1] == pytest.approx(10.0 + 3.0 * 0.5 * 4)


def test_no_interval_when_the_cars_stay_apart():
    out = collision_interval(0.0, 1.0, 0.0, 50.0, 1.0, const(1.0), lambda s: 0 * s,
                             horizon=40, dt=0.05, s_c=1.0, lap=BIG_LAP)
    assert out['found'] is False
    assert out['c_start'] is None and out['d_opp'] is None


def test_constant_speeds_close_and_part_at_the_analytic_times():
    # gap = s_opp - s_ego = 2 - 2t, so |gap| < 0.5 from t = 0.75 and > 0.5 again from t = 1.25
    out = collision_interval(0.0, 3.0, 0.0, 2.0, 1.0, const(1.0), lambda s: 0 * s,
                             horizon=300, dt=0.01, s_c=0.5, lap=BIG_LAP)
    assert out['found'] is True
    assert out['c_start'] == pytest.approx(3.0 * 0.75, abs=0.05)
    assert out['c_end'] == pytest.approx(3.0 * 1.25, abs=0.05)


def test_the_interval_is_on_the_lap_across_the_start_line():
    lap = 100.0
    out = collision_interval(99.0, 3.0, 0.0, 1.0, 1.0, const(1.0), lambda s: 0 * s,
                             horizon=300, dt=0.01, s_c=0.5, lap=lap)
    assert out['found'] is True
    assert out['c_start'] == pytest.approx(99.0 + 3.0 * 0.75, abs=0.05)


def test_speed_profile_is_read_at_each_predicted_position():
    # the opponent is at 5 m moving at 1 m/s, then its profile stops it at s >= 5.0 m
    def stop_after_5(s):
        return np.where(np.asarray(s) >= 5.0, 0.0, 1.0)
    out = collision_interval(0.0, 1.0, 0.0, 5.0, 1.0, stop_after_5, lambda s: 0 * s,
                             horizon=600, dt=0.01, s_c=0.5, lap=BIG_LAP)
    assert out['found'] is True
    assert out['c_start'] == pytest.approx(4.5, abs=0.03)     # ego reaches 4.5 m while it stops


def test_the_lateral_position_is_the_sgp_d_over_the_interval():
    out = collision_interval(0.0, 3.0, 0.0, 2.0, 1.0, const(1.0), lambda s: 0.3 + 0 * s,
                             horizon=300, dt=0.01, s_c=0.5, lap=BIG_LAP)
    assert out['found'] is True
    assert len(out['d_opp']) == len(out['s_grid'])
    assert np.allclose(out['d_opp'], 0.3)
    assert out['s_grid'][0] == pytest.approx(out['c_start'])
    assert out['s_grid'][-1] == pytest.approx(out['c_end'])


def test_rejects_bad_parameters():
    with pytest.raises(ValueError):
        collision_interval(0.0, 1.0, 0.0, 5.0, 1.0, const(1.0), lambda s: 0 * s,
                           horizon=10, dt=0.1, s_c=0.0, lap=BIG_LAP)
    with pytest.raises(ValueError):
        forward_simulate(0.0, 1.0, 0.0, 5.0, 1.0, const(1.0), horizon=0, dt=0.1, lap=BIG_LAP)
