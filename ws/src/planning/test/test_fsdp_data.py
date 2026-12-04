"""FSDP data selection (planning/fsdp_data.py) and the info_variance it gates on."""
import numpy as np
import pytest

from planning.fsdp_data import kmeans_1d, prune, range_mask, select, time_bin_filter
from planning.sparse_gp import SparseGP


def test_time_bin_keeps_the_latest_sample_per_bin():
    s = np.array([1.0, 1.5, 12.0, 21.2])
    t = np.array([0.0, 5.0, 1.0, 2.0])
    # bins of 10 m: [0, 0, 1, 2] -> the latest of the first two is index 1
    assert list(time_bin_filter(s, t, lap=100.0, bin_width=10.0)) == [1, 2, 3]


def test_time_bin_treats_the_start_line_as_a_wrap():
    s = np.array([99.5, 0.2])                       # one metre apart across the line
    t = np.array([0.0, 1.0])
    assert list(time_bin_filter(s, t, lap=100.0, bin_width=1.0)) == [0, 1]


def test_range_mask_is_inclusive():
    assert list(range_mask([-1.0, 0.0, 0.5, 1.0, 2.0], 0.0, 1.0)) == [False, True, True, True, False]


def test_info_variance_at_an_inducing_point_is_the_noise_and_far_away_is_prior_plus_noise():
    z = np.linspace(0.0, 10.0, 6)
    gp = SparseGP(Z=z, lengthscales=1.0, sf=1.0, sn=0.2)
    assert gp.info_variance(z[:, None]) == pytest.approx(np.full(6, 0.2 ** 2), abs=1e-6)
    assert gp.info_variance(np.array([[500.0]]))[0] == pytest.approx(1.0 + 0.2 ** 2)


def test_kmeans_recovers_two_clusters_from_their_centres():
    x = np.concatenate([np.linspace(0, 1, 20), np.linspace(9, 10, 20)])
    labels, c = kmeans_1d(x, np.array([0.5, 9.5]))
    assert set(labels[:20]) == {labels[0]} and set(labels[20:]) == {labels[20]}
    assert labels[0] != labels[20]
    assert c[labels[0]] == pytest.approx(0.5) and c[labels[20]] == pytest.approx(9.5)


def test_prune_never_returns_more_than_the_target():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.0, 50.0, 400)
    gp = SparseGP(Z=np.linspace(0.0, 50.0, 10), lengthscales=5.0, sf=1.0, sn=0.1)
    keep = prune(gp, s, n_target=60)
    assert 0 < len(keep) <= 60
    assert len(np.unique(keep)) == len(keep)


def _scene():
    gp = SparseGP(Z=np.linspace(0.0, 40.0, 8), lengthscales=4.0, sf=0.5, sn=0.1)
    rng = np.random.default_rng(2)
    s_tr = np.sort(rng.uniform(0.0, 40.0, 30))
    y_tr = 0.3 * np.sin(s_tr / 5.0)
    gp.fit(s_tr[:, None], y_tr)
    return gp, (s_tr, np.arange(30, dtype=float), y_tr)


def test_select_drops_out_of_range_and_adds_only_informative_points():
    gp, train = _scene()
    s_in = np.array([5.0, 20.0, 25.0, 30.0])
    t_in = np.array([100.0, 101.0, 102.0, 103.0])
    y_in = np.array([0.1, 0.1, 99.0, 0.1])          # index 2 is outside the range
    (s_new, _, y_new), idx = select(gp, train, (s_in, t_in, y_in), lap=40.0, bin_width=0.5,
                                    y_range=(-1.0, 1.0), n_target=200)
    assert 2 not in idx
    assert np.all(np.abs(y_new) <= 1.0)
    assert len(s_new) >= len(train[0])


def test_select_respects_the_target_after_the_merge():
    gp, train = _scene()
    rng = np.random.default_rng(3)
    n = 500
    s_in = rng.uniform(0.0, 40.0, n)
    t_in = np.arange(n, dtype=float)
    y_in = 0.3 * np.sin(s_in / 5.0) + 0.01 * rng.standard_normal(n)
    (s_new, t_new, y_new), _ = select(gp, train, (s_in, t_in, y_in), lap=40.0, bin_width=0.2,
                                      y_range=(-1.0, 1.0), n_target=40)
    assert len(s_new) <= 40
    assert len(s_new) == len(t_new) == len(y_new)


def test_select_rejects_non_finite_and_mismatched_inputs():
    gp, train = _scene()
    with pytest.raises(ValueError):
        select(gp, train, (np.array([1.0]), np.array([0.0]), np.array([np.nan])),
               lap=40.0, bin_width=0.5, y_range=(-1, 1), n_target=40)
    with pytest.raises(ValueError):
        select(gp, train, (np.array([1.0, 2.0]), np.array([0.0]), np.array([0.0])),
               lap=40.0, bin_width=0.5, y_range=(-1, 1), n_target=40)
