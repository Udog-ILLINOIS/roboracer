import pytest

from control.stop_ramp import ramp_stop


def test_a_stop_from_speed_brakes_at_the_decel_not_to_zero():
    speed, steer = ramp_stop(5.0, 0.1, dt=0.05, decel=4.0)
    assert speed == pytest.approx(5.0 - 4.0 * 0.05)          # 0.2 m/s less per tick, not 5 to 0
    assert speed > 0.0


def test_the_speed_reaches_zero_and_stays_there():
    speed = 5.0
    for _ in range(200):
        speed, _ = ramp_stop(speed, 0.0, dt=0.05, decel=4.0)
    assert speed == 0.0


def test_the_steering_is_held_on_the_last_command():
    _, steer = ramp_stop(4.5, 0.35, dt=0.05, decel=4.0)
    assert steer == pytest.approx(0.35)


def test_the_ramp_never_brakes_harder_than_the_decel_over_the_tick():
    s0 = 5.0
    s1, _ = ramp_stop(s0, 0.0, dt=0.05, decel=4.0)
    assert (s0 - s1) / 0.05 == pytest.approx(4.0)


def test_a_long_gap_is_clipped_so_a_hitch_cannot_brake_in_one_step():
    speed, _ = ramp_stop(5.0, 0.0, dt=3.0, decel=4.0)
    assert speed == pytest.approx(5.0 - 4.0 * 0.2)


def test_a_negative_gap_does_not_add_speed():
    speed, _ = ramp_stop(2.0, 0.0, dt=-1.0, decel=4.0)
    assert speed == pytest.approx(2.0)
