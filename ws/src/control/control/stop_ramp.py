"""A stop as a ramp, not a step to zero.

A zero-speed command from 4-5 m/s asks for more deceleration than the tyres have; the car slid
(porto regression 9b179fc: three wall hits, each after a stop at speed). So every stop brakes
at max_brake_decel from the last command, and holds the last steering (the car keeps the line
it was on, it does not snap the wheel to zero). Speed reaches zero and stays there.
"""
import math


def ramp_stop(last_speed, last_steer, dt, decel):
    """(speed, steering) for one stop tick, dt seconds after the last command.

    dt is clipped to [0, 0.2] so a long gap (a hitch, a paused node) cannot brake in one step.
    """
    dt = min(max(float(dt), 0.0), 0.2)
    speed = max(0.0, float(last_speed) - float(decel) * dt)
    return speed, float(last_steer)


def stop_ticks(speed, decel, period, max_time):
    """How many stop ticks, `period` s apart, brake `speed` to zero at `decel` m/s^2: at least 1, at most max_time s.

    The node's shutdown brakes until the car stands with this, not for a fixed count of ticks.
    """
    limit = max(1, round(max_time / period))
    if speed <= 0.0:
        return 1
    if decel <= 0.0:
        return limit
    return min(limit, max(1, math.ceil(speed / (decel * period))))
