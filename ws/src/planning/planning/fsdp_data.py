"""FSDP data selection (Algorithm 1 and Eq 3-6 of arXiv 2503.06075), clean-room.

Keeps the opponent's sparse-GP training set small and informative as laps accumulate:
  1. time-bin filter (Eq 3): per spatial bin, keep the latest sample of the incoming data;
  2. range filter: keep y inside [y_min, y_max];
  3. confidence filter, only when the training set is over 2/3 of the target: keep y inside
     the model's predictive interval (mu +- 1.96 sigma);
  4. information gate (Eq 4-5): keep a new point only if its info_variance is above the
     training set's mean info_variance;
  5. merge, then if the merged set reaches the target, K-means with the inducing points as
     initial centroids (Eq 6), drop points below their cluster's mean variance, and trim each
     cluster proportionally to its size until the target is met.

Ambiguities in the paper, and what is done here (see the design note):
  * the confidence interval is written with sigma^2; the code uses sigma (the usual form);
  * Algorithm 1 prunes when |merged| >= target, the text says "exceeds"; the code follows the
    algorithm.

Pure numpy. The model is any object with info_variance(X), predict(X) and attribute Z.
"""

import numpy as np

CONFIDENCE_Z = 1.96


def time_bin_filter(s, t, lap, bin_width):
    """Eq 3: for each spatial bin of width bin_width on a lap of length lap, keep the sample
    with the latest timestamp. Returns sorted indices into s."""
    s = np.asarray(s, dtype=float)
    t = np.asarray(t, dtype=float)
    if s.shape != t.shape:
        raise ValueError('s and t disagree in shape')
    if bin_width <= 0 or lap <= 0:
        raise ValueError('bin_width and lap must be positive')
    bins = np.floor((s % lap) / bin_width).astype(np.int64)
    latest = {}
    for i in np.lexsort((t, bins)):       # by bin, then time: the last of each bin is the latest
        latest[bins[i]] = i
    return np.sort(np.fromiter(latest.values(), dtype=np.int64, count=len(latest)))


def range_mask(y, y_min, y_max):
    y = np.asarray(y, dtype=float)
    return (y >= y_min) & (y <= y_max)


def confidence_mask(model, s, y):
    """Keep points whose y lies inside the model's mu +- 1.96 sigma at s."""
    mu, var = model.predict(s)
    sigma = np.sqrt(np.maximum(var, 0.0) + getattr(model, 'sn2', 0.0))
    return np.abs(np.asarray(y, dtype=float) - mu) <= CONFIDENCE_Z * sigma


def kmeans_1d(x, centroids, iters=50):
    """Lloyd's K-means on scalar inputs, starting from the given centroids (the inducing
    points, as in Eq 6). Returns (labels, centroids)."""
    x = np.asarray(x, dtype=float).reshape(-1)
    c = np.asarray(centroids, dtype=float).reshape(-1).copy()
    labels = None
    for _ in range(iters):
        new = np.argmin(np.abs(x[:, None] - c[None, :]), axis=1)
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for k in range(len(c)):
            members = x[labels == k]
            if len(members):
                c[k] = members.mean()
    return labels, c


def prune(model, s, n_target):
    """Eq 6 and the pruning step of Algorithm 1 on a merged set of inputs s.

    Returns indices into s to keep. Assumes len(s) >= n_target.
    """
    s = np.asarray(s, dtype=float).reshape(-1)
    var = model.info_variance(s[:, None])
    labels, _ = kmeans_1d(s, model.Z[:, 0])
    keep = np.zeros(len(s), dtype=bool)
    for k in range(model.Z.shape[0]):
        idx = np.flatnonzero(labels == k)
        if len(idx) == 0:
            continue
        ok = idx[var[idx] >= var[idx].mean()]        # drop points below the cluster's mean
        quota = int(np.floor(n_target * len(idx) / len(s)))
        if len(ok) > quota:
            ok = ok[np.argsort(-var[ok])[:max(quota, 0)]]
        keep[ok] = True
    return np.flatnonzero(keep)


def select(model, train, incoming, lap, bin_width, y_range, n_target):
    """Algorithm 1. train and incoming are (s, t, y) tuples of arrays; model is the sparse GP
    already fitted on train (it supplies the Z, the hyperparameters, predict and info_variance).

    Returns ((s, t, y) of the new training set, idx), where idx are the incoming indices that
    passed the gates before the merge (pruning can drop some of them from the set).
    """
    s_tr, t_tr, y_tr = (np.asarray(a, dtype=float) for a in train)
    s_in, t_in, y_in = (np.asarray(a, dtype=float) for a in incoming)
    if len(s_tr) != len(y_tr) or len(s_in) != len(y_in):
        raise ValueError('s and y disagree in length')
    if not (np.all(np.isfinite(y_in)) and np.all(np.isfinite(s_in))):
        raise ValueError('incoming data must be finite')

    # 1-2: spatial time bins, then the range
    idx = time_bin_filter(s_in, t_in, lap, bin_width)
    idx = idx[range_mask(y_in[idx], *y_range)]

    # 3: confidence filter, once the training set is large
    if len(s_tr) > 2.0 / 3.0 * n_target and len(idx):
        idx = idx[confidence_mask(model, s_in[idx], y_in[idx])]

    # 4: information gate against the training set's mean information value
    if len(idx) and len(s_tr):
        gate = model.info_variance(s_tr[:, None]).mean()
        idx = idx[model.info_variance(s_in[idx][:, None]) > gate]

    # 5: merge, then prune if the merged set reaches the target
    s_m = np.concatenate([s_tr, s_in[idx]])
    t_m = np.concatenate([t_tr, t_in[idx]])
    y_m = np.concatenate([y_tr, y_in[idx]])
    if len(s_m) >= n_target:
        keep = prune(model, s_m, n_target)
        s_m, t_m, y_m = s_m[keep], t_m[keep], y_m[keep]
    return (s_m, t_m, y_m), idx
