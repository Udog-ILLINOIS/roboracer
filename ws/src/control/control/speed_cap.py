"""Speed cap for avoid mode (no ROS, unit tested).

While planning follows a moving obstacle (planner status FOLLOWING), /local_path/speed_cap
carries the speed the car may not exceed. 0 means no cap. The cap only ever lowers the speed:
it never raises it, and a cap of zero or less is ignored rather than read as a stop.
"""

import math


def capped_speed(speed, cap):
    """speed, lowered to cap when cap is a positive finite number; otherwise speed unchanged."""
    if cap is None or not math.isfinite(cap) or cap <= 0.0:
        return speed
    return min(speed, cap)


class SpeedCapLatch:
    """The latest /local_path/speed_cap, held for at most max_age s after it arrived (then 0 = no cap).

    A non-finite value is refused and the last valid cap stays, until it expires: it never becomes a
    stop and never clears the cap silently. A cap of 0 (or less) is a valid "no cap".
    """

    def __init__(self, max_age):
        self.max_age = float(max_age)
        self.cap, self.stamp = 0.0, None

    def update(self, cap, now):
        """Take a new cap at time now. Returns False (and keeps the last valid one) when cap is not finite."""
        if not math.isfinite(cap):
            return False
        self.cap, self.stamp = float(cap), float(now)
        return True

    def current(self, now):
        """The cap in force at time now: 0 when none has arrived or the last one is older than max_age."""
        if self.stamp is None or now - self.stamp > self.max_age or self.cap <= 0.0:
            return 0.0
        return self.cap
