"""FSDP initial trajectory: a quintic fitted to a rough evasion by QP (Eq 9 of arXiv 2503.06075).

Clean-room from the paper's text (no code read). The lateral position d(t) over the manoeuvre
horizon T is a fifth-degree polynomial P(t) = k . beta(t), beta = [1, t, ..., t^5]. Eq 9 fits it to
the rough path P*(t) (the key points' d, linearly interpolated) by minimising the squared
difference over [0, T], subject to position and velocity matching P*, at both ends:

    min  integral_0^T (P(t) - P*(t))^2 dt
    s.t. P^(j)(0) = P*^(j)(0),  P^(j)(T) = P*^(j)(T),  j = 0, 1

The integral is exact in k: H_ij = integral t^(i+j) = T^(i+j+1)/(i+j+1), f_i = integral t^i P* dt
(trapezoid on the sampled P*). The QP is solved by OSQP (pinned 0.6.3 in install_deps.sh; this
module uses only the setup/solve API that 0.6 and 1.x share).

The paper's Eq 9 writes the cost over time; the travel-distance form is later, with the MPC.
"""

import numpy as np
import osqp
import scipy.sparse as sp

DEGREE = 5                     # n = 3: 2n = 6 coefficients, a fifth-degree polynomial


def basis(t):
    """beta(t) rows for the polynomial value: shape (len(t), 6)."""
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([t ** i for i in range(DEGREE + 1)])


def basis_d1(t):
    """Derivative of the basis: P'(t) = k . basis_d1(t)."""
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([i * t ** (i - 1) if i > 0 else np.zeros_like(t) for i in range(DEGREE + 1)])


def rough_path(key_t, key_d, t_grid):
    """P*(t): the key points' d, linearly interpolated onto t_grid (the paper's key-point step)."""
    return np.interp(np.asarray(t_grid, float), np.asarray(key_t, float), np.asarray(key_d, float))


def _trapezoid(y, x):
    """Trapezoid rule, written out: np.trapezoid is numpy >= 2.0, and the humble-design image
    ships numpy 1.21 (found by the image run, 089215c)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2.0)


def _cost(T, t_grid, p_star):
    """H (6x6) and f (6,) so that the Eq 9 cost is k^T H k - 2 f^T k + const."""
    i = np.arange(DEGREE + 1)
    ii, jj = np.meshgrid(i, i, indexing='ij')
    H = T ** (ii + jj + 1) / (ii + jj + 1.0)
    beta = basis(t_grid)
    f = np.array([_trapezoid(beta[:, k] * p_star, t_grid) for k in range(DEGREE + 1)])
    return H, f


def fit_quintic(T, p0, v0, pT, vT, t_grid, p_star):
    """The Eq 9 quintic k (6,) for the rough path p_star sampled at t_grid on [0, T].

    p0, v0: position and velocity at t = 0 (must equal P*'s); pT, vT at t = T. Solved with OSQP.
    Returns (k, status). status is 'solved' on success; a failed solve raises RuntimeError.
    """
    T = float(T)
    if T <= 0.0:
        raise ValueError('horizon T must be > 0')
    t_grid = np.asarray(t_grid, float)
    p_star = np.asarray(p_star, float)
    if t_grid.shape != p_star.shape or t_grid.size < 2:
        raise ValueError('t_grid and p_star must be matching arrays of at least 2 samples')
    H, f = _cost(T, t_grid, p_star)
    # equality constraints: P(0), P'(0), P(T), P'(T) = the given values
    A = np.vstack([basis(0.0), basis_d1(0.0), basis(T), basis_d1(T)])
    b = np.array([p0, v0, pT, vT], float)
    P = sp.csc_matrix(2.0 * H)
    q = -2.0 * f
    prob = osqp.OSQP()
    prob.setup(P=P, q=q, A=sp.csc_matrix(A), l=b, u=b, verbose=False,
               eps_abs=1e-9, eps_rel=1e-9, polish=True, max_iter=20000)
    res = prob.solve()
    status = res.info.status
    if status != 'solved' or res.x is None:
        raise RuntimeError(f'OSQP did not solve the polynomial fit: {status}')
    return np.asarray(res.x, float), status


def evaluate(k, t):
    """P(t) for coefficients k."""
    return basis(t) @ np.asarray(k, float)


def evaluate_d1(k, t):
    """P'(t) for coefficients k."""
    return basis_d1(t) @ np.asarray(k, float)
