"""Avoid-mode speed cap (control/speed_cap.py): only ever lowers the speed, never reads 0 as a stop."""
import math

import pytest

from control.speed_cap import capped_speed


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
