"""FSDP collision interval (Eq 7-8 of arXiv 2503.06075), clean-room. Pure numpy.

Forward-simulate the ego (constant acceleration) and the opponent (speed from the sparse GP
speed model SGP_v, evaluated at the opponent's predicted s) over a horizon. The ego's travel
distance s_ego(k) where the two are closer than s_c is the start of the collision interval;
where they part by more than s_c again, the end. Inside the interval the opponent's lateral
position comes from the sparse GP lateral model SGP_d (Eq 8). The planner then keeps the ego
out of that lateral band (see fsdp_mpc, later).

The paper's text uses "less than s_c" for the start and "exceeds s_c" for the end. The code
uses |gap| < s_c and |gap| > s_c, which is the same test with the sign taken out. Gaps wrap
on the lap so the start line is not a jump.
"""

import numpy as np


def wrap_gap(s_from, s_to, lap):
    """Signed travel-distance gap from s_from to s_to on a closed lap, in (-lap/2, lap/2]."""
    return ((s_to - s_from + lap / 2.0) % lap) - lap / 2.0


def forward_simulate(s_ego, v_ego, a_ego, s_opp, v_opp, speed_fn, horizon, dt, lap):
    """Eq 7. Returns (s_ego, s_opp) over horizon steps, index 0 = now.

    The ego moves with constant acceleration a_ego. The opponent moves at its speed, and that
    speed is re-read from speed_fn(s) at each predicted position (the SGP_v update), so it
    follows the learned speed profile, not a constant.
    """
    if horizon < 1 or dt <= 0:
        raise ValueError('horizon must be >= 1 step and dt positive')
    se = np.empty(horizon + 1)
    so = np.empty(horizon + 1)
    se[0], so[0] = s_ego, s_opp
    v_e, v_o = float(v_ego), float(v_opp)
    for k in range(horizon):
        se[k + 1] = se[k] + v_e * dt + 0.5 * a_ego * dt * dt
        v_e = v_e + a_ego * dt
        so[k + 1] = so[k] + v_o * dt
        v_o = float(np.asarray(speed_fn(np.array([so[k + 1] % lap]))).reshape(-1)[0])
    return se, so


def collision_interval(s_ego, v_ego, a_ego, s_opp, v_opp, speed_fn, lateral_fn,
                       horizon, dt, s_c, lap):
    """Eq 7-8. Returns a dict:

        found     bool, whether the ego and the opponent come within s_c in the horizon
        c_start   ego s where they first come within s_c (None if not found)
        c_end     ego s where they part again by more than s_c, or the horizon's end
        s_grid    n points from c_start to c_end (None if not found)
        d_opp     the opponent's lateral position at s_grid, from lateral_fn (Eq 8)
    """
    if s_c <= 0:
        raise ValueError('s_c must be positive')
    se, so = forward_simulate(s_ego, v_ego, a_ego, s_opp, v_opp, speed_fn, horizon, dt, lap)
    gap = np.abs(wrap_gap(se, so, lap))
    close = gap < s_c

    if not np.any(close):
        return {'found': False, 'c_start': None, 'c_end': None, 's_grid': None, 'd_opp': None}

    k0 = int(np.argmax(close))                  # first step within s_c
    start = se[k0]
    after = np.flatnonzero(gap[k0:] > s_c)
    k1 = k0 + int(after[0]) if len(after) else horizon
    end = se[k1]
    grid = np.linspace(start, end, max(2, k1 - k0 + 1))
    d_opp = np.asarray(lateral_fn(grid % lap), dtype=float).reshape(-1)
    return {'found': True, 'c_start': float(start), 'c_end': float(end),
            's_grid': grid, 'd_opp': d_opp}
