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
