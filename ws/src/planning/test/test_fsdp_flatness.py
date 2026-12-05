import numpy as np
import pytest

from planning.fsdp_flatness import flat_states, poly_val


def test_poly_derivatives_match_the_closed_form():
    c = [1.0, 2.0, -3.0, 0.5]                    # 1 + 2t - 3t^2 + 0.5t^3
    t = np.array([0.0, 1.0, 2.0])
    assert poly_val(c, t) == pytest.approx(1 + 2 * t - 3 * t ** 2 + 0.5 * t ** 3)
    assert poly_val(c, t, 1) == pytest.approx(2 - 6 * t + 1.5 * t ** 2)
    assert poly_val(c, t, 2) == pytest.approx(-6 + 3 * t)


def test_a_straight_constant_speed_line_has_zero_heading_and_steering():
    r = flat_states([0.0, 2.0], [0.0, 0.0], np.array([0.0, 1.0]), wheelbase=0.33)
    assert r['v'] == pytest.approx([2.0, 2.0])
    assert r['theta'] == pytest.approx([0.0, 0.0])
    assert r['a_t'] == pytest.approx([0.0, 0.0])
    assert r['delta'] == pytest.approx([0.0, 0.0])


def test_a_line_speeding_up_gives_the_longitudinal_acceleration():
    # x = t^2 (speed 2t, accel 2), y = 0
    r = flat_states([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], np.array([1.0]), wheelbase=0.33)
    assert r['v'] == pytest.approx([2.0])
    assert r['a_t'] == pytest.approx([2.0])
    assert r['delta'] == pytest.approx([0.0])


def test_the_steering_at_a_curve_is_atan_of_wheelbase_times_curvature():
    """y = k t^2 / 2 with x = t: at t = 0 the path curves with curvature k at speed 1."""
    k, L = 0.8, 0.33
    r = flat_states([0.0, 1.0], [0.0, 0.0, k / 2.0], np.array([0.0]), wheelbase=L)
    assert r['v'] == pytest.approx([1.0])
    assert r['delta'] == pytest.approx([np.arctan(L * k)])


def test_the_heading_follows_the_velocity_direction():
    # x = t, y = t: heading 45 degrees at speed sqrt(2)
    r = flat_states([0.0, 1.0], [0.0, 1.0], np.array([0.5]), wheelbase=0.33)
    assert r['theta'] == pytest.approx([np.pi / 4])
    assert r['v'] == pytest.approx([np.sqrt(2.0)])


def test_a_stopped_point_has_no_defined_steering_or_acceleration():
    r = flat_states([0.0], [0.0], np.array([0.0, 1.0]), wheelbase=0.33)
    assert np.isnan(r['delta']).all() and np.isnan(r['a_t']).all()
    assert r['theta'] == pytest.approx([0.0, 0.0])


def test_a_non_positive_wheelbase_is_refused():
    with pytest.raises(ValueError):
        flat_states([0.0, 1.0], [0.0, 1.0], np.array([0.0]), wheelbase=0.0)
