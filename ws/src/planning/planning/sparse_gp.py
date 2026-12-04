"""Variational sparse Gaussian process (Titsias' VFE) for the opponent's trajectory.

Clean-room prototype for the FSDP planner (arXiv 2503.06075, Eq. 1-2). Written from the
paper's equations and the variational free energy bound it cites (Titsias 2009; the
review in Liu et al. 2020). Nothing here is taken from the FSDP repository or from the
Predictive Spliner port, and it imports nothing from ROS.

What it is: a GP over one input (the opponent's travel distance s) with M inducing
points Z. Training cost is O(N M^2) and prediction is O(T M^2), against O(N^3) and
O(N^2) for the dense GP that Predictive Spliner uses (dense_gp_opp_traj.py).

What it is not, yet: inducing points stay fixed (the paper optimises them jointly with
the hyperparameters), and the data selection of Algorithm 1 is not here. Both come
after this is checked offline.

Conventions. Kernel: squared exponential with per-dimension length scales,
k(x, x') = sf^2 exp(-0.5 sum_d (x_d - x'_d)^2 / l_d^2). Noise variance sn^2. Mean
function zero. The predictive variance returned is for the latent function f, and
adding sn^2 gives the variance of an observation.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

JITTER = 1e-8          # added to K_mm: inducing points can sit close together


def _as_2d(x, name):
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2:
        raise ValueError(f'{name} must be 1-D or 2-D, got shape {a.shape}')
    if not np.all(np.isfinite(a)):
        raise ValueError(f'{name} must be finite')
    return a


def rbf(A, B, lengthscales, sf2):
    """Squared-exponential kernel matrix between rows of A (n, d) and B (m, d)."""
    ls = np.asarray(lengthscales, dtype=float)
    Aw = A / ls
    Bw = B / ls
    d2 = (np.sum(Aw * Aw, axis=1)[:, None] + np.sum(Bw * Bw, axis=1)[None, :]
          - 2.0 * Aw @ Bw.T)
    return sf2 * np.exp(-0.5 * np.maximum(d2, 0.0))


class SparseGP:
    """Titsias' variational sparse GP with fixed inducing inputs Z.

    hyp = (lengthscales (d,), sf, sn), all positive.
    """

    def __init__(self, Z, lengthscales=1.0, sf=1.0, sn=0.1):
        self.Z = _as_2d(Z, 'Z')
        self.set_hyper(lengthscales, sf, sn)
        self._fitted = False

    @property
    def n_inducing(self):
        return self.Z.shape[0]

    def set_hyper(self, lengthscales, sf, sn):
        ls = np.broadcast_to(np.asarray(lengthscales, dtype=float), (self.Z.shape[1],)).copy()
        if not (np.all(ls > 0) and sf > 0 and sn > 0 and np.isfinite(sf) and np.isfinite(sn)):
            raise ValueError('lengthscales, sf and sn must be positive and finite')
        self.lengthscales = ls
        self.sf2 = float(sf) ** 2
        self.sn2 = float(sn) ** 2
        self._fitted = False

    # ----- bound and posterior ---------------------------------------------------------

    def _factors(self, X, y):
        """Cholesky factors shared by the bound and the posterior.

        With Lm Lm^T = K_mm and V = Lm^{-1} K_mn, the matrix B = I + V V^T / sn2 gives
        Q_nn + sn2 I = sn2 (I + V^T V / sn2), and LB LB^T = B.
        """
        Kmm = rbf(self.Z, self.Z, self.lengthscales, self.sf2)
        Kmm[np.diag_indices_from(Kmm)] += JITTER * self.sf2 + 1e-12
        Lm = np.linalg.cholesky(Kmm)
        Kmn = rbf(self.Z, X, self.lengthscales, self.sf2)
        V = solve_triangular(Lm, Kmn, lower=True)          # (m, n)
        B = np.eye(self.n_inducing) + V @ V.T / self.sn2
        LB = np.linalg.cholesky(B)
        Vy = V @ y
        c = solve_triangular(LB, Vy, lower=True)           # LB^{-1} V y
        trace_gap = X.shape[0] * self.sf2 - float(np.sum(V * V))   # tr(K_nn - Q_nn)
        return Lm, V, LB, c, trace_gap

    def elbo(self, X, y):
        """Variational lower bound on log p(y | X), Titsias (2009)."""
        X = _as_2d(X, 'X')
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.shape[0] != X.shape[0]:
            raise ValueError('X and y disagree on the number of points')
        if not np.all(np.isfinite(y)):
            raise ValueError('y must be finite')
        n = X.shape[0]
        _, V, LB, c, trace_gap = self._factors(X, y)
        logdet = n * np.log(self.sn2) + 2.0 * np.sum(np.log(np.diag(LB)))
        quad = (y @ y - (c @ c) / self.sn2) / self.sn2      # y^T (Q_nn + sn2 I)^{-1} y
        log_marginal = -0.5 * (n * np.log(2.0 * np.pi) + logdet + quad)
        return log_marginal - 0.5 / self.sn2 * trace_gap

    def fit(self, X, y):
        """Condition on the data. Stores what predict() needs; O(N M^2)."""
        X = _as_2d(X, 'X')
        y = np.asarray(y, dtype=float).reshape(-1)
        if y.shape[0] != X.shape[0]:
            raise ValueError('X and y disagree on the number of points')
        if not np.all(np.isfinite(y)):
            raise ValueError('y must be finite')
        self.X_train = X
        self.Lm, V, self.LB, _, _ = self._factors(X, y)
        # mean(x*) = V*^T B^{-1} V y / sn2, with B = LB LB^T; w holds B^{-1} V y / sn2
        self.w = cho_solve((self.LB, True), V @ y) / self.sn2
        self._fitted = True
        return self

    def info_variance(self, X):
        """Eq 4 of arXiv 2503.06075: k(x,x) - k_xZ K_ZZ^{-1} k_Zx + sn2.

        The information value of a point relative to the inducing points. It needs only Z and
        the hyperparameters, not the data, so it is cheap to compare candidates against the
        training set (Algorithm 1 uses it as its gate).
        """
        X = _as_2d(X, 'X')
        Kmm = rbf(self.Z, self.Z, self.lengthscales, self.sf2)
        Kmm[np.diag_indices_from(Kmm)] += JITTER * self.sf2 + 1e-12
        Lm = np.linalg.cholesky(Kmm)
        Kxm = rbf(X, self.Z, self.lengthscales, self.sf2)
        V = solve_triangular(Lm, Kxm.T, lower=True)
        return np.maximum(self.sf2 - np.sum(V * V, axis=0) + self.sn2, 0.0)

    def predict(self, Xs, noise=False):
        """Mean and variance at test inputs Xs (t, d). Variance is latent unless noise=True."""
        if not self._fitted:
            raise RuntimeError('call fit() before predict()')
        Xs = _as_2d(Xs, 'Xs')
        Ksm = rbf(Xs, self.Z, self.lengthscales, self.sf2)              # (t, m)
        Vs = solve_triangular(self.Lm, Ksm.T, lower=True)               # (m, t)
        mean = Vs.T @ self.w
        W = solve_triangular(self.LB, Vs, lower=True)                    # (m, t)
        var = self.sf2 - np.sum(Vs * Vs, axis=0) + np.sum(W * W, axis=0)
        var = np.maximum(var, 0.0)
        if noise:
            var = var + self.sn2
        return mean, var


def exact_gp(X, y, lengthscales, sf, sn, Xs):
    """Dense GP posterior, used as the reference in the tests and for N small."""
    X = _as_2d(X, 'X')
    Xs = _as_2d(Xs, 'Xs')
    y = np.asarray(y, dtype=float).reshape(-1)
    K = rbf(X, X, lengthscales, sf ** 2) + (sn ** 2) * np.eye(X.shape[0])
    cf = cho_factor(K, lower=True)
    Ks = rbf(Xs, X, lengthscales, sf ** 2)
    mean = Ks @ cho_solve(cf, y)
    v = solve_triangular(cf[0], Ks.T, lower=True)
    var = np.maximum(sf ** 2 - np.sum(v * v, axis=0), 0.0)
    return mean, var


def exact_log_marginal(X, y, lengthscales, sf, sn):
    X = _as_2d(X, 'X')
    y = np.asarray(y, dtype=float).reshape(-1)
    K = rbf(X, X, lengthscales, sf ** 2) + (sn ** 2) * np.eye(X.shape[0])
    cf = cho_factor(K, lower=True)
    n = X.shape[0]
    return -0.5 * (y @ cho_solve(cf, y) + 2.0 * np.sum(np.log(np.diag(cf[0])))
                   + n * np.log(2.0 * np.pi))


def fit_hyper(model, X, y, max_iter=200):
    """Maximise the bound over (log lengthscales, log sf, log sn), inducing points fixed.

    Returns the optimiser result. The model is left set to the optimum.
    """
    d = model.Z.shape[1]

    def unpack(theta):
        return np.exp(theta[:d]), float(np.exp(theta[d])), float(np.exp(theta[d + 1]))

    def neg(theta):
        ls, sf, sn = unpack(theta)
        try:
            model.set_hyper(ls, sf, sn)
            value = -model.elbo(X, y)
        except (np.linalg.LinAlgError, FloatingPointError):
            return 1e12
        return value if np.isfinite(value) else 1e12

    theta0 = np.concatenate([np.log(model.lengthscales), [np.log(np.sqrt(model.sf2))],
                             [np.log(np.sqrt(model.sn2))]])
    res = minimize(neg, theta0, method='L-BFGS-B', options={'maxiter': max_iter})
    model.set_hyper(*unpack(res.x))
    return res
