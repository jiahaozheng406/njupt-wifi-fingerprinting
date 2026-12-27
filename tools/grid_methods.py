"""Point-held-out Wi-Fi evaluation helpers for an arbitrary local fingerprint matrix.

Rows are windows, columns are anonymous radio indices. A missing measurement is NaN.
The caller retains the data. These functions do not log individual queries or read files.
"""
from collections.abc import Iterator

import numpy as np
from scipy.spatial.distance import cdist

K_GRID = (1, 3, 5, 7, 9, 11, 15)


def position_folds(group, seed=20261224, count=5) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Keep every repeat at the same position on the same side of each split."""
    group = np.asarray(group)
    labels = np.unique(group)
    if group.ndim != 1 or not 2 <= count <= len(labels):
        raise ValueError("Need at least one distinct position per fold.")
    for held in np.array_split(np.random.default_rng(seed).permutation(labels), count):
        mask = np.isin(group, held)
        yield np.flatnonzero(~mask), np.flatnonzero(mask)


def observed_means(windows):
    """Return the observed-only mean at each prefix of one ordered group."""
    x = np.asarray(windows, dtype=float)
    mask = np.isfinite(x)
    n = np.cumsum(mask, axis=0)
    total = np.cumsum(np.where(mask, x, 0), axis=0)
    return np.divide(total, n, where=n > 0, out=np.full_like(total, np.nan))


def neighborhood(ref, ref_xy, queries, k_values=K_GRID):
    """One training vocabulary, one stable L1 ordering, two weight rules."""
    ref, ref_xy, queries = map(np.asarray, (ref, ref_xy, queries))
    k_values = tuple(k_values)
    if not k_values or min(k_values) < 1 or max(k_values) > len(ref):
        raise ValueError("K must be positive and no larger than the reference set.")
    columns = np.isfinite(ref).any(axis=0)
    train = ref[:, columns]
    test = queries[:, columns]
    distances = cdist(
        np.nan_to_num(test, nan=-110.0), np.nan_to_num(train, nan=-110.0), "cityblock"
    )
    rank = np.argsort(distances, axis=1, kind="stable")[:, : max(k_values)]
    sorted_dist = np.take_along_axis(distances, rank, axis=1)
    blank = ~np.isfinite(test).any(axis=1)
    for k in k_values:
        xy = ref_xy[rank[:, :k]]
        weights = 1.0 / np.maximum(sorted_dist[:, :k], 1e-6)
        for rule, w in (("KNN", np.ones_like(weights)), ("WKNN", weights)):
            points = (xy * w[..., None]).sum(axis=1) / w.sum(axis=1)[:, None]
            points[blank] = ref_xy.mean(axis=0)
            yield rule, k, points


def paired_interval(first, second, group, seed=20261224, draws=10000):
    """Query-weighted first minus second. Bootstrap whole locations, not windows."""
    a, b, group = map(np.asarray, (first, second, group))
    if not (a.ndim == 1 and a.shape == b.shape == group.shape and a.size):
        raise ValueError("Use nonempty, paired query errors and position labels.")
    delta = a - b
    if not np.isfinite(delta).all():
        raise ValueError("All paired errors must be finite.")
    _, index = np.unique(group, return_inverse=True)
    sums = np.bincount(index, weights=delta)
    counts = np.bincount(index)
    rng = np.random.default_rng(seed)
    replicates = []
    for start in range(0, draws, 500):
        take = rng.integers(len(counts), size=(min(500, draws - start), len(counts)))
        replicates.append(sums[take].sum(axis=1) / counts[take].sum(axis=1))
    low, high = np.quantile(np.concatenate(replicates), [0.025, 0.975])
    return float(delta.mean()), float(low), float(high)


def within_one(errors):
    """Fraction within one grid unit, including numerical ties at its boundary."""
    errors = np.asarray(errors, dtype=float)
    if errors.ndim != 1 or not errors.size or not np.all(np.isfinite(errors) & (errors >= 0)):
        raise ValueError("Expected a nonempty vector of finite, nonnegative distances.")
    return float(np.mean(errors <= 1.0 + 1e-9))


def evaluate_knn(signals, xy, group, k_values=K_GRID):
    """Return pooled out-of-fold means. Only references provide coordinates to the estimator."""
    signals, xy, group = map(np.asarray, (signals, xy, group))
    if signals.ndim != 2 or xy.shape != (len(signals), 2) or len(group) != len(signals):
        raise ValueError("Expected N by D signals, N by 2 coordinates and N group labels.")
    out = {}
    for train, test in position_folds(group):
        for name, k, pred in neighborhood(signals[train], xy[train], signals[test], k_values):
            error = np.linalg.norm(pred - xy[test], axis=1)
            out.setdefault((name, k), []).extend(error.tolist())
    return {key: float(np.mean(values)) for key, values in out.items()}
