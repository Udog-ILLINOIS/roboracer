"""FSDP reference states and inputs by differential flatness (Eq 10 of arXiv 2503.06075).

Clean-room from the paper's text (no code read). For the kinematic bicycle with state
[x, y, v, theta] (rear-axle position, speed, heading) and input [a_t, delta], the flat outputs
are the rear-axle position (x(t), y(t)). Their derivatives give everything else:

    v     = sqrt(xdot^2 + ydot^2)                       (10a)
    theta = atan2(ydot, xdot)                           (10b; the paper writes atan, the
                                                         atan2 form is the same up to pi and
                                                         keeps the quadrant)
    a_t   = (xdot xddot + ydot yddot) / v               (10c)
    delta = atan(L (xdot yddot - ydot xddot) / v^3)     (10d)

The paper's Eq 10 is over the Cartesian path. The Eq 9 polynomial is the lateral offset over
time; turning it into x(t), y(t) needs the racing line's geometry (the Frenet-to-Cartesian map),
which the MPC step uses. This module takes x(t) and y(t) as polynomials in time (coefficients
ascending, as fsdp_init does) and returns the references at each t.
"""

import numpy as np


def poly_val(c, t, order=0):
    """Value (order 0), first (1) or second (2) derivative of sum c_i t^i at t."""
    c = np.asarray(c, float)
    t = np.atleast_1d(np.asarray(t, float))
    out = np.zeros_like(t)
    for i in range(order, len(c)):
        coef = c[i]
        for j in range(order):
            coef = coef * (i - j)
        out += coef * t ** (i - order)
    return out


def flat_states(cx, cy, t, wheelbase):
    """Reference (v, theta, a_t, delta) at each time in t, from the flat outputs x(t), y(t).

    Returns a dict of arrays: x, y, v, theta, a_t, delta. A point where v is zero has no
    heading or curvature: theta is 0 there, and the inverse-flatness terms are undefined, so
    they are returned as NaN (the caller must not use them as a reference).
    """
    if wheelbase <= 0.0:
        raise ValueError('wheelbase must be > 0')
    x, y = poly_val(cx, t), poly_val(cy, t)
    xd, yd = poly_val(cx, t, 1), poly_val(cy, t, 1)
    xdd, ydd = poly_val(cx, t, 2), poly_val(cy, t, 2)
    v = np.hypot(xd, yd)
    with np.errstate(divide='ignore', invalid='ignore'):
        theta = np.arctan2(yd, xd)
        a_t = (xd * xdd + yd * ydd) / v
        delta = np.arctan(wheelbase * (xd * ydd - yd * xdd) / v ** 3)
    still = v < 1e-9
    theta = np.where(still, 0.0, theta)
    a_t = np.where(still, np.nan, a_t)
    delta = np.where(still, np.nan, delta)
    return {'x': x, 'y': y, 'v': v, 'theta': theta, 'a_t': a_t, 'delta': delta}
