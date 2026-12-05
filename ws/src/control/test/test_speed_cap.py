"""Avoid-mode speed cap (control/speed_cap.py): only ever lowers the speed, never reads 0 as a stop."""
import math

import pytest

from control.speed_cap import SpeedCapLatch, capped_speed


def test_a_positive_cap_lowers_the_speed():
    assert capped_speed(3.0, 1.2) == pytest.approx(1.2)


def test_a_cap_above_the_speed_does_not_raise_it():
    assert capped_speed(0.8, 1.2) == pytest.approx(0.8)


@pytest.mark.parametrize('cap', [0.0, -1.0, float('nan'), float('inf'), None])
def test_no_cap_leaves_the_speed_alone(cap):
    assert capped_speed(3.0, cap) == pytest.approx(3.0)


def test_a_cap_is_never_turned_into_a_stop():
    # a zero cap means "no cap", so a planner's floor must be > 0; the helper must not invent 0
    assert capped_speed(2.0, 0.2) == pytest.approx(0.2)
    assert math.isfinite(capped_speed(2.0, 0.2))


def test_a_fresh_cap_is_held():
    latch = SpeedCapLatch(max_age=0.5)
    assert latch.update(1.2, now=10.0)
    assert latch.current(now=10.4) == pytest.approx(1.2)


def test_a_cap_older_than_max_age_expires_to_no_cap():
    latch = SpeedCapLatch(max_age=0.5)
    latch.update(1.2, now=10.0)
    assert latch.current(now=10.6) == 0.0


def test_no_cap_has_arrived_means_no_cap():
    assert SpeedCapLatch(max_age=0.5).current(now=10.0) == 0.0


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), float('-inf')])
def test_a_non_finite_cap_is_refused_and_the_last_valid_one_holds(bad):
    latch = SpeedCapLatch(max_age=0.5)
    latch.update(1.2, now=10.0)
    assert not latch.update(bad, now=10.1)
    assert latch.current(now=10.2) == pytest.approx(1.2)   # the last valid cap, not a stop, not cleared


def test_a_non_finite_cap_does_not_refresh_the_last_valid_one():
    latch = SpeedCapLatch(max_age=0.5)
    latch.update(1.2, now=10.0)
    latch.update(float('nan'), now=10.4)
    assert latch.current(now=10.6) == 0.0   # still expires from its own arrival time


def test_a_zero_cap_clears_the_cap():
    latch = SpeedCapLatch(max_age=0.5)
    latch.update(1.2, now=10.0)
    latch.update(0.0, now=10.1)
    assert latch.current(now=10.2) == 0.0


def test_a_latched_cap_lowers_the_speed_only_while_fresh():
    latch = SpeedCapLatch(max_age=0.5)
    latch.update(1.2, now=10.0)
    assert capped_speed(3.0, latch.current(now=10.2)) == pytest.approx(1.2)
    assert capped_speed(3.0, latch.current(now=11.0)) == pytest.approx(3.0)
