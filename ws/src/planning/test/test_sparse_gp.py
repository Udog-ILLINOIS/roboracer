"""Sparse GP prototype (planning/sparse_gp.py), checked against the dense GP it approximates.

Pure numpy and scipy: no ROS, so it runs without a built workspace.
"""
import numpy as np
import pytest

from planning.sparse_gp import SparseGP, exact_gp, exact_log_marginal, fit_hyper


def _toy(n, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 10.0, n))
    y = np.sin(x) + 0.3 * np.cos(2.3 * x) + noise * rng.standard_normal(n)
    return x, y


def test_with_inducing_points_at_the_data_it_is_the_dense_gp():
    x, y = _toy(40)
    ls, sf, sn = 1.2, 1.0, 0.15
    xs = np.linspace(-1.0, 11.0, 60)
    gp = SparseGP(Z=x, lengthscales=ls, sf=sf, sn=sn).fit(x, y)
    mean, var = gp.predict(xs)
    m_ref, v_ref = exact_gp(x, y, ls, sf, sn, xs)
    # Looser than exact: the K_mm jitter (1e-8 sf^2) is amplified when Z == X, ~1e-5 here.
    assert np.max(np.abs(mean - m_ref)) < 1e-4
    assert np.max(np.abs(var - v_ref)) < 1e-4


def test_bound_equals_exact_marginal_when_z_is_x():
    x, y = _toy(30, seed=3)
    gp = SparseGP(Z=x, lengthscales=0.9, sf=0.8, sn=0.2)
    assert gp.elbo(x, y) == pytest.approx(exact_log_marginal(x, y, 0.9, 0.8, 0.2), abs=1e-5)


def test_bound_is_a_lower_bound_with_fewer_inducing_points():
    x, y = _toy(120, seed=4)
    exact = exact_log_marginal(x, y, 1.0, 1.0, 0.2)
    for m in (5, 15, 40):
        z = np.linspace(x.min(), x.max(), m)
        assert SparseGP(Z=z, lengthscales=1.0, sf=1.0, sn=0.2).elbo(x, y) <= exact + 1e-8


def test_approximates_the_dense_gp_with_far_fewer_points():
    x, y = _toy(400, seed=5, noise=0.1)
    xs = np.linspace(0.5, 9.5, 200)
    truth = np.sin(xs) + 0.3 * np.cos(2.3 * xs)
    m_dense, _ = exact_gp(x, y, 1.0, 1.0, 0.1, xs)
    gp = SparseGP(Z=np.linspace(0.0, 10.0, 25), lengthscales=1.0, sf=1.0, sn=0.1).fit(x, y)
    m_sparse, v_sparse = gp.predict(xs)
    rmse_dense = np.sqrt(np.mean((m_dense - truth) ** 2))
    rmse_sparse = np.sqrt(np.mean((m_sparse - truth) ** 2))
    assert rmse_sparse < 0.05
    assert rmse_sparse < rmse_dense + 0.02
    assert np.all(v_sparse >= 0.0)


def test_variance_is_positive_and_small_where_there_is_data():
    x, y = _toy(200, seed=6)
    gp = SparseGP(Z=np.linspace(0, 10, 20), lengthscales=1.0, sf=1.0, sn=0.1).fit(x, y)
    _, var_in = gp.predict(x)
    _, var_far = gp.predict(np.array([50.0]))
    assert np.all(var_in >= 0.0)
    assert var_in.mean() < 0.5 * var_far[0]
    assert var_far[0] == pytest.approx(1.0, abs=1e-6)     # prior variance far from data


def test_noise_option_adds_observation_noise():
    x, y = _toy(50, seed=7)
    gp = SparseGP(Z=np.linspace(0, 10, 10), lengthscales=1.0, sf=1.0, sn=0.3).fit(x, y)
    _, latent = gp.predict(x[:5])
    _, observed = gp.predict(x[:5], noise=True)
    assert np.allclose(observed - latent, 0.3 ** 2)


def test_hyperparameter_fit_improves_the_bound():
    x, y = _toy(150, seed=8)
    gp = SparseGP(Z=np.linspace(0, 10, 15), lengthscales=3.0, sf=0.3, sn=1.0)
    before = gp.elbo(x, y)
    fit_hyper(gp, x, y)
    assert gp.elbo(x, y) > before + 1.0
    assert 0.01 < gp.sn2 ** 0.5 < 0.5                     # recovers roughly the 0.1 noise


def test_rejects_bad_input():
    gp = SparseGP(Z=np.linspace(0, 1, 4))
    with pytest.raises(ValueError):
        gp.elbo(np.array([0.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        gp.fit(np.array([0.0, 1.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        SparseGP(Z=np.linspace(0, 1, 4), sn=0.0)
    with pytest.raises(RuntimeError):
        SparseGP(Z=np.linspace(0, 1, 4)).predict(np.array([0.5]))
