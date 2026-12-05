"""FSDP Frenet MPC: one QP over the horizon, linearised along the reference (Eq 11-13 of arXiv 2503.06075).

Clean-room from the paper's text (no code read). State x = [s, n, theta] (travel distance along
the racing line, lateral deviation, heading error), input u = [v, delta] (speed, steering).
Frenet kinematic bicycle (Eq 11), with kappa = kappa_r(s) the reference curvature:

    sdot     = v cos(theta) / (1 - kappa n)
    ndot     = v sin(theta)
    thetadot = v tan(delta) / L - kappa v cos(theta) / (1 - kappa n)

Discretised by forward Euler with step dt: x_k = x_{k-1} + dt f(x_{k-1}, u_{k-1}).

The model is linearised along the reference (X_ref, U_ref) step by step, as in Eq 12b. Two
choices of ours, stated here because the paper's text does not fix them:

- The linear model keeps the affine offset w_k = dt (f_l - A_c x_l - B_c u_l), so the reference
  is a feasible trajectory of the linear model. Without the offset the states are not absolute.
- Step k is linearised at (x_lin, u_lin) = (x_{k-1,ref}, u_{k-1,ref}), the state at the start of the
  step, which is the Euler step's own point. The paper writes A_k at x_{k,ref}; the two differ by one step.

kappa is frozen over a step (its value at the step's reference state), so the Jacobian has no
d/ds term. The collision bounds (Eq 12c, 13) are the caller's: lb and ub are per-step arrays on
the lateral deviation n, already evaluated at each step's s_k (from the collision interval
and the track edge, see fsdp_collision and frenet.FrenetConverter.width_at).

The QP is solved with OSQP (pinned 0.6.3 in install_deps.sh; this module uses the setup/solve
API that 0.6 and 1.x share). Infeasible bounds return status 'infeasible' with no plan, so the
caller falls back the same way the spliner does.
"""

import numpy as np
import osqp
import scipy.sparse as sp

NX = 3          # [s, n, theta]
NU = 2          # [v, delta]
DEFAULT_Q = np.diag([0.0, 10.0, 1.0])     # s is free (paper: only lateral and heading weighted)
DEFAULT_R = np.diag([0.1, 1.0])           # speed, steering


def f_nonlinear(x, u, kappa, wheelbase):
    """Eq 11 right-hand side: xdot = f(x, u) at reference curvature kappa."""
    _, n, th = np.asarray(x, float)
    v, delta = np.asarray(u, float)
    den = 1.0 - kappa * n
    if den <= 0.0:
        raise ValueError('1 - kappa*n must be > 0 (the point is outside the valid Frenet region)')
    c, sn = np.cos(th), np.sin(th)
    return np.array([
        v * c / den,
        v * sn,
        v * np.tan(delta) / wheelbase - kappa * v * c / den,
    ])


def jacobians(x, u, kappa, wheelbase):
    """Continuous-time A_c = df/dx (3x3) and B_c = df/du (3x2) at (x, u)."""
    _, n, th = np.asarray(x, float)
    v, delta = np.asarray(u, float)
    den = 1.0 - kappa * n
    if den <= 0.0:
        raise ValueError('1 - kappa*n must be > 0 (the point is outside the valid Frenet region)')
    c, sn = np.cos(th), np.sin(th)
    A = np.zeros((NX, NX))
    B = np.zeros((NX, NU))
    # d/dn of v cos(th)/den is v cos(th) kappa / den^2, and d/dtheta is -v sin(th)/den
    A[0, 1] = v * c * kappa / den ** 2
    A[0, 2] = -v * sn / den
    A[1, 2] = v * c
    A[2, 1] = -kappa ** 2 * v * c / den ** 2
    A[2, 2] = kappa * v * sn / den
    B[0, 0] = c / den
    B[1, 0] = sn
    B[2, 0] = np.tan(delta) / wheelbase - kappa * c / den
    B[2, 1] = v / (wheelbase * np.cos(delta) ** 2)
    return A, B


def linearise(x_lin, u_lin, kappa, wheelbase, dt):
    """Discrete affine model x_k = Ad x_{k-1} + Bd u_{k-1} + w about (x_lin, u_lin).

    Returns (Ad, Bd, w): Ad = I + dt A_c, Bd = dt B_c, w = dt (f_l - A_c x_l - B_c u_l).
    """
    Ac, Bc = jacobians(x_lin, u_lin, kappa, wheelbase)
    f_l = f_nonlinear(x_lin, u_lin, kappa, wheelbase)
    Ad = np.eye(NX) + dt * Ac
    Bd = dt * Bc
    w = dt * (f_l - Ac @ np.asarray(x_lin, float) - Bc @ np.asarray(u_lin, float))
    return Ad, Bd, w


def _check(x0, X_ref, U_ref, kappa, lb, ub, wheelbase, dt, u_min, u_max, du_min, du_max, u_prev):
    if wheelbase <= 0.0 or dt <= 0.0:
        raise ValueError('wheelbase and dt must be > 0')
    N = len(X_ref)
    if N < 1:
        raise ValueError('horizon must have at least one step')
    shapes = {'X_ref': (N, NX), 'U_ref': (N, NU), 'kappa': (N,), 'lb': (N,), 'ub': (N,)}
    arrs = {'X_ref': X_ref, 'U_ref': U_ref, 'kappa': kappa, 'lb': lb, 'ub': ub}
    for name, shape in shapes.items():
        if np.shape(arrs[name]) != shape:
            raise ValueError(f'{name} must have shape {shape}, got {np.shape(arrs[name])}')
    if np.shape(x0) != (NX,):
        raise ValueError('x0 must be [s, n, theta]')
    if np.shape(u_min) != (NU,) or np.shape(u_max) != (NU,):
        raise ValueError('u_min and u_max must be length 2 ([v, delta])')
    if np.shape(du_min) != (NU,) or np.shape(du_max) != (NU,):
        raise ValueError('du_min and du_max must be length 2 ([v, delta])')
    if u_prev is not None and np.shape(u_prev) != (NU,):
        raise ValueError('u_prev must be length 2 ([v, delta]) or None')
    for name, a in [('x0', x0), ('X_ref', X_ref), ('U_ref', U_ref), ('kappa', kappa)]:
        if not np.all(np.isfinite(a)):
            raise ValueError(f'{name} must be finite (NaN from the flatness step is not a reference)')
    return N


def solve(x0, X_ref, U_ref, kappa, lb, ub, wheelbase, dt, u_min, u_max, du_min, du_max,
          u_prev=None, Q=DEFAULT_Q, R=DEFAULT_R):
    """Solve the Frenet MPC QP (Eq 12) over the horizon N = len(X_ref).

    Inputs (all per step k = 1..N unless noted):
      x0        current [s, n, theta]
      X_ref     (N, 3) reference states, row k-1 for step k
      U_ref     (N, 2) reference inputs, row k for u_k (k = 0..N-1)
      kappa     (N,) reference curvature for step k (at the start of the step)
      lb, ub    (N,) lateral deviation bounds on n_k (use -inf / +inf for none)
      u_min, u_max, du_min, du_max   (2,) input and rate bounds on [v, delta]
      u_prev    (2,) the input applied before u_0, for the first rate bound; None skips it

    Returns a dict: status ('solved', 'infeasible' or 'failed'), X (N, 3) and U (N, 2) when
    solved, else None. Infeasible bounds (lb > ub, u_min > u_max) return 'infeasible' without
    calling OSQP.
    """
    x0 = np.asarray(x0, float)
    X_ref = np.asarray(X_ref, float)
    U_ref = np.asarray(U_ref, float)
    kappa = np.asarray(kappa, float)
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    u_min = np.asarray(u_min, float)
    u_max = np.asarray(u_max, float)
    du_min = np.asarray(du_min, float)
    du_max = np.asarray(du_max, float)
    up = None if u_prev is None else np.asarray(u_prev, float)
    N = _check(x0, X_ref, U_ref, kappa, lb, ub, wheelbase, dt, u_min, u_max, du_min, du_max, up)
    Q = np.asarray(Q, float)
    R = np.asarray(R, float)

    if np.any(lb > ub) or np.any(u_min > u_max) or np.any(du_min > du_max):
        return {'status': 'infeasible', 'X': None, 'U': None}

    # linearisation points: step k starts at x_lin[k-1] with input U_ref[k-1]
    X_lin = np.vstack([x0[None, :], X_ref[:-1]])
    lin = [linearise(X_lin[k], U_ref[k], kappa[k], wheelbase, dt) for k in range(N)]

    # variables z = [x_1..x_N (3N), u_0..u_{N-1} (2N)]
    nx_tot = NX * N
    nz = nx_tot + NU * N

    def ix(k):          # x_k, k = 1..N
        return slice((k - 1) * NX, k * NX)

    def iu(k):          # u_k, k = 0..N-1
        return slice(nx_tot + k * NU, nx_tot + (k + 1) * NU)

    # dynamics equalities (Eq 12b): x_k - Ad x_{k-1} - Bd u_{k-1} = w; x_0 = x0 is data
    E = np.zeros((NX * N, nz))
    l_eq = np.zeros(NX * N)
    for k in range(1, N + 1):
        Ad, Bd, w = lin[k - 1]
        r = (k - 1) * NX
        E[r:r + NX, ix(k)] = np.eye(NX)
        E[r:r + NX, iu(k - 1)] = -Bd
        if k >= 2:
            E[r:r + NX, ix(k - 1)] = -Ad
        else:
            l_eq[r:r + NX] = Ad @ x0
        l_eq[r:r + NX] += w
    u_eq = l_eq

    # box bounds on every variable: lateral bounds on n_k, input bounds on u_k
    lo = np.full(nz, -np.inf)
    hi = np.full(nz, np.inf)
    for k in range(1, N + 1):
        lo[ix(k).start + 1] = lb[k - 1]
        hi[ix(k).start + 1] = ub[k - 1]
    for k in range(N):
        lo[iu(k)] = u_min
        hi[iu(k)] = u_max

    # rate bounds (Eq 12d): du_min <= u_k - u_{k-1} <= du_max, first one against u_prev if given
    rate_rows, rate_lo, rate_hi = [], [], []
    for k in range(N):
        if k == 0 and up is None:
            continue
        for j in range(NU):
            row = np.zeros(nz)
            row[nx_tot + k * NU + j] = 1.0
            off_lo = off_hi = 0.0
            if k >= 1:
                row[nx_tot + (k - 1) * NU + j] = -1.0
            else:
                off_lo = off_hi = up[j]
            rate_rows.append(row)
            rate_lo.append(du_min[j] + off_lo)
            rate_hi.append(du_max[j] + off_hi)
    R_rate = np.vstack(rate_rows) if rate_rows else np.zeros((0, nz))

    A = sp.vstack([sp.csc_matrix(E), sp.identity(nz, format='csc'), sp.csc_matrix(R_rate)], format='csc')
    l = np.concatenate([l_eq, lo, np.array(rate_lo, float)])
    u = np.concatenate([u_eq, hi, np.array(rate_hi, float)])

    # cost (Eq 12a): sum (x_k - x_ref_k)' Q (x_k - x_ref_k) + sum (u_k - u_ref_k)' R (u_k - u_ref_k)
    P_blocks = [sp.csc_matrix(2.0 * Q)] * N + [sp.csc_matrix(2.0 * R)] * N
    P = sp.block_diag(P_blocks, format='csc')
    q = np.zeros(nz)
    for k in range(1, N + 1):
        q[ix(k)] = -2.0 * Q @ X_ref[k - 1]
    for k in range(N):
        q[iu(k)] = -2.0 * R @ U_ref[k]

    prob = osqp.OSQP()
    prob.setup(P=sp.triu(P, format='csc'), q=q, A=A, l=l, u=u, verbose=False,
               eps_abs=1e-7, eps_rel=1e-7, polish=True, max_iter=20000)
    res = prob.solve()
    status = res.info.status
    if status == 'solved' and res.x is not None:
        z = np.asarray(res.x, float)
        return {'status': 'solved', 'X': z[:nx_tot].reshape(N, NX), 'U': z[nx_tot:].reshape(N, NU)}
    if 'infeasible' in status:
        return {'status': 'infeasible', 'X': None, 'U': None}
    return {'status': 'failed', 'X': None, 'U': None}
