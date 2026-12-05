import numpy as np
import pytest

from planning.fsdp_init import basis, basis_d1, evaluate, evaluate_d1, fit_quintic, rough_path


def closed_form(T, p0, v0, pT, vT, t_grid, p_star):
    """Reference: the same QP solved by its KKT system (dense, no OSQP)."""
    from planning.fsdp_init import _cost
    H, f = _cost(T, t_grid, p_star)
    A = np.vstack([basis(0.0), basis_d1(0.0), basis(T), basis_d1(T)])
    b = np.array([p0, v0, pT, vT], float)
    K = np.block([[2 * H, A.T], [A, np.zeros((4, 4))]])
    rhs = np.concatenate([2 * f, b])
    return np.linalg.solve(K, rhs)[:6]


def grid(T, n=200):
    return np.linspace(0.0, T, n)


def test_the_fit_meets_the_position_and_velocity_at_both_ends():
    T, t = 3.0, grid(3.0)
    p_star = rough_path([0.0, 1.5, 3.0], [0.0, 0.8, 0.2], t)
    p0, v0, pT, vT = 0.0, 0.0, 0.2, 0.0
    k, status = fit_quintic(T, p0, v0, pT, vT, t, p_star)
    assert status == 'solved'
    assert evaluate(k, 0.0) == pytest.approx(p0, abs=1e-6)
    assert evaluate_d1(k, 0.0) == pytest.approx(v0, abs=1e-6)
    assert evaluate(k, T) == pytest.approx(pT, abs=1e-6)
    assert evaluate_d1(k, T) == pytest.approx(vT, abs=1e-6)


def test_the_osqp_fit_matches_the_kkt_solution():
    T, t = 2.5, grid(2.5)
    p_star = rough_path([0.0, 1.0, 2.5], [0.1, -0.5, 0.3], t)
    k, _ = fit_quintic(T, 0.1, 0.0, 0.3, 0.0, t, p_star)
    k_ref = closed_form(T, 0.1, 0.0, 0.3, 0.0, t, p_star)
    assert np.allclose(k, k_ref, atol=1e-5)


def test_a_rough_path_that_is_already_a_quintic_is_returned_exactly():
    T, t = 2.0, grid(2.0)
    k_true = np.array([0.2, 0.0, 0.3, -0.4, 0.1, 0.05])     # satisfies the constraints below
    p0, v0 = evaluate(k_true, 0.0), evaluate_d1(k_true, 0.0)
    pT, vT = evaluate(k_true, T), evaluate_d1(k_true, T)
    p_star = evaluate(k_true, t)
    k, _ = fit_quintic(T, p0, v0, pT, vT, t, p_star)
    assert np.allclose(k, k_true, atol=1e-5)


def test_the_fit_is_close_to_the_rough_path_in_the_squared_sense():
    """The Eq 9 objective is minimised: a fit no closer to P* than the KKT one would be a bug."""
    T, t = 2.5, grid(2.5)
    p_star = rough_path([0.0, 1.25, 2.5], [0.0, 0.6, 0.1], t)
    k, _ = fit_quintic(T, 0.0, 0.0, 0.1, 0.0, t, p_star)
    k_ref = closed_form(T, 0.0, 0.0, 0.1, 0.0, t, p_star)
    err = np.mean((evaluate(k, t) - p_star) ** 2)
    err_ref = np.mean((evaluate(k_ref, t) - p_star) ** 2)
    assert err <= err_ref + 1e-9


def test_a_zero_or_negative_horizon_is_refused():
    with pytest.raises(ValueError):
        fit_quintic(0.0, 0.0, 0.0, 0.0, 0.0, grid(1.0), np.zeros(200))


def test_mismatched_samples_are_refused():
    with pytest.raises(ValueError):
        fit_quintic(2.0, 0.0, 0.0, 0.0, 0.0, grid(2.0), np.zeros(10))


def test_rough_path_is_linear_between_key_points():
    t = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    p = rough_path([0.0, 2.0], [0.0, 1.0], t)
    assert p == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
