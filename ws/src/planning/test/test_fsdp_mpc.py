import numpy as np
import pytest

from planning.fsdp_mpc import f_nonlinear, jacobians, linearise, solve

L = 0.33
DT = 0.1
N = 12
INF = np.inf
U_MIN = np.array([0.0, -0.4])
U_MAX = np.array([8.0, 0.4])
DU_MIN = np.array([-1.0, -0.2])
DU_MAX = np.array([1.0, 0.2])


def straight_reference(v=2.0):
    """Zero curvature, centre line: the reference keeps n = 0, theta = 0, speed v."""
    X_ref = np.column_stack([v * DT * np.arange(1, N + 1), np.zeros(N), np.zeros(N)])
    U_ref = np.column_stack([np.full(N, v), np.zeros(N)])
    return X_ref, U_ref, np.zeros(N)


def run(x0, X_ref, U_ref, kappa, lb=None, ub=None, u_prev=None):
    lb = np.full(N, -INF) if lb is None else lb
    ub = np.full(N, INF) if ub is None else ub
    return solve(x0, X_ref, U_ref, kappa, lb, ub, L, DT, U_MIN, U_MAX, DU_MIN, DU_MAX, u_prev=u_prev)


def test_on_a_straight_line_the_reference_is_followed_and_nothing_binds():
    X_ref, U_ref, kappa = straight_reference()
    r = run(np.zeros(3), X_ref, U_ref, kappa, u_prev=np.array([2.0, 0.0]))
    assert r['status'] == 'solved'
    assert r['X'] == pytest.approx(X_ref, abs=1e-4)
    assert r['U'] == pytest.approx(U_ref, abs=1e-4)


def test_a_start_off_the_line_is_pulled_back_towards_it():
    X_ref, U_ref, kappa = straight_reference()
    r = run(np.array([0.0, 0.3, 0.0]), X_ref, U_ref, kappa)
    assert r['status'] == 'solved'
    # with theta = 0 the first step cannot move n (it changes by dt v sin(theta)); the heading
    # has to turn first, so the heading goes negative and n comes back to the line by the end
    assert np.min(r['X'][:, 2]) < 0.0
    assert abs(r['X'][-1, 1]) < 0.05


def test_the_lateral_bound_is_respected_at_every_step():
    X_ref, U_ref, kappa = straight_reference()
    # the reference sits at n = 0; the bound says n >= 0.2 from step 6 on. Reachable under the
    # linearised model within the horizon (a 0.2 bound from step 4 is not: see the next test)
    lb = np.full(N, -INF)
    lb[5:] = 0.2
    ub = np.full(N, 1.0)
    r = run(np.zeros(3), X_ref, U_ref, kappa, lb=lb, ub=ub)
    assert r['status'] == 'solved'
    assert np.all(r['X'][5:, 1] >= 0.2 - 1e-5)
    assert np.all(r['X'][:, 1] <= 1.0 + 1e-5)


def test_a_bound_the_linear_dynamics_cannot_reach_is_infeasible_with_no_plan():
    """n >= 0.3 from step 4 needs more lateral travel than Eq 12b allows in 4 steps: no plan."""
    X_ref, U_ref, kappa = straight_reference()
    lb = np.full(N, -INF)
    lb[3:] = 0.3
    r = run(np.zeros(3), X_ref, U_ref, kappa, lb=lb, ub=np.full(N, 1.0))
    assert r['status'] == 'infeasible'
    assert r['X'] is None and r['U'] is None


def test_input_and_rate_limits_are_respected_when_they_bind():
    X_ref, U_ref, kappa = straight_reference(v=2.0)
    U_ref = U_ref.copy()
    U_ref[:, 0] = 7.5                                # reference far above what a jump can reach
    u_prev = np.array([2.0, 0.0])
    r = run(np.zeros(3), X_ref, U_ref, kappa, u_prev=u_prev)
    assert r['status'] == 'solved'
    U = r['U']
    assert np.all(U >= U_MIN - 1e-6) and np.all(U <= U_MAX + 1e-6)
    steps = np.diff(np.vstack([u_prev, U]), axis=0)  # including the first step from u_prev
    assert np.all(steps[:, 0] <= DU_MAX[0] + 1e-5)
    assert np.all(steps[:, 0] >= DU_MIN[0] - 1e-5)
    assert np.all(np.abs(steps[:, 1]) <= DU_MAX[1] + 1e-5)
    # and the speed really was rate-limited: it cannot reach 7.5 in one step
    assert U[0, 0] <= u_prev[0] + DU_MAX[0] + 1e-5


def test_a_straight_line_with_zero_curvature_has_s_dot_equal_to_v():
    v = 1.7
    xd = f_nonlinear(np.array([0.0, 0.0, 0.0]), np.array([v, 0.0]), 0.0, L)
    assert xd == pytest.approx([v, 0.0, 0.0])
    A, B = jacobians(np.array([0.0, 0.0, 0.0]), np.array([v, 0.0]), 0.0, L)
    assert B[0] == pytest.approx([1.0, 0.0])          # ds/dv = cos(0) = 1
    assert A[0, 1] == pytest.approx(0.0)              # no curvature, no lateral coupling


def test_infeasible_bounds_return_no_plan():
    X_ref, U_ref, kappa = straight_reference()
    lb = np.full(N, 0.5)
    ub = np.full(N, 0.1)                             # lb > ub at every step
    r = run(np.zeros(3), X_ref, U_ref, kappa, lb=lb, ub=ub)
    assert r['status'] == 'infeasible'
    assert r['X'] is None and r['U'] is None


def test_an_empty_input_range_is_infeasible_before_the_solver():
    X_ref, U_ref, kappa = straight_reference()
    r = solve(np.zeros(3), X_ref, U_ref, kappa, np.full(N, -INF), np.full(N, INF), L, DT,
              np.array([3.0, 0.0]), np.array([1.0, 0.4]), DU_MIN, DU_MAX)
    assert r['status'] == 'infeasible' and r['X'] is None


def test_the_linear_model_matches_the_nonlinear_step_near_the_linearisation_point():
    kappa, eps = 0.5, 1e-4
    x_l = np.array([0.0, 0.1, 0.05])
    u_l = np.array([2.0, 0.1])
    Ad, Bd, w = linearise(x_l, u_l, kappa, L, DT)
    rng = np.random.default_rng(0)
    for _ in range(5):
        dx = eps * rng.standard_normal(3)
        du = eps * rng.standard_normal(2)
        exact = (x_l + dx) + DT * f_nonlinear(x_l + dx, u_l + du, kappa, L)
        lin = Ad @ (x_l + dx) + Bd @ (u_l + du) + w
        assert lin == pytest.approx(exact, abs=1e-7)  # second-order error only


def test_the_jacobians_match_finite_differences_of_the_model():
    kappa = 0.4
    x = np.array([0.0, 0.2, 0.1])
    u = np.array([1.8, 0.15])
    A, B = jacobians(x, u, kappa, L)
    h = 1e-6
    A_fd = np.column_stack([(f_nonlinear(x + h * e, u, kappa, L) - f_nonlinear(x - h * e, u, kappa, L)) / (2 * h)
                            for e in np.eye(3)])
    B_fd = np.column_stack([(f_nonlinear(x, u + h * e, kappa, L) - f_nonlinear(x, u - h * e, kappa, L)) / (2 * h)
                            for e in np.eye(2)])
    assert A == pytest.approx(A_fd, abs=1e-6)
    assert B == pytest.approx(B_fd, abs=1e-6)


def test_the_dynamics_hold_on_the_returned_plan():
    """Each returned step satisfies the Eq 12b equality against its own inputs (to solver tolerance)."""
    X_ref, U_ref, kappa = straight_reference()
    x0 = np.array([0.0, 0.2, 0.0])
    r = run(x0, X_ref, U_ref, kappa)
    assert r['status'] == 'solved'
    for j in range(N):
        # step j (0-based) is linearised at the reference: start state X_ref[j-1] (x0 for j = 0)
        x_lin = x0 if j == 0 else X_ref[j - 1]
        Ad, Bd, w = linearise(x_lin, U_ref[j], kappa[j], L, DT)
        x_plan_prev = x0 if j == 0 else r['X'][j - 1]
        pred = Ad @ x_plan_prev + Bd @ r['U'][j] + w
        assert r['X'][j] == pytest.approx(pred, abs=1e-4)
