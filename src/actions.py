"""Causal stopping, fixed-window comparators and paired inference."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from project import CFG, LOG, csvout, digest, dump, getsite, load, note, now


def state(x, yhat):
    # Inputs use only visible radio IDs and real-time estimates up to t.
    vis = np.isfinite(x)
    current = vis[:, 1:4]
    novel = (current & ~vis[:, :3]).sum(-1) / np.maximum(current.sum(-1), 1)
    step = np.linalg.norm(np.diff(yhat[:, :4], axis=1), axis=-1)
    return novel, step


def stop(novel, step, q, d):
    valid = (novel <= q) & (step <= d)
    # Earliest qualifying scan. Force output at the fourth scan.
    return np.where(valid[:, 0], 2, np.where(valid[:, 1], 3, 4))


def select(site):
    tr, md = getsite(site, "train")
    p = np.load(LOG / "fitting" / f"{site}_{CFG['primary']}_validation.npz")
    ii = p["rows"]
    z = p["pred"].mean(0)
    e = np.linalg.norm(z - tr["y"][ii, None], axis=-1)
    x = tr["x"][ii]
    ctx = md.iloc[ii]
    nov, step = state(x, z)
    tab = []
    idx = np.arange(len(ii))
    for q in [0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 1.0]:
        for d in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 1000]:
            n = stop(nov, step, q, d)
            loss = e[idx, n - 1]
            tab.append(
                dict(
                    q=q,
                    d=d,
                    budget=n.mean(),
                    mean=loss.mean(),
                    p90=np.quantile(loss, 0.90),
                    n2=(n == 2).sum(),
                    n3=(n == 3).sum(),
                    n4=(n == 4).sum(),
                )
            )
    frame = pd.DataFrame(tab)
    row = frame[frame.budget <= 2.6].sort_values(["mean", "budget", "q", "d"]).iloc[0]
    rule = dict(
        site=site,
        n_validation=len(ii),
        model=CFG["primary"],
        q=row.q,
        d=row.d,
        budget=row.budget,
        mean=row["mean"],
        decision_time=now(),
        source="Development predictions only",
    )
    csvout(frame, LOG / f"{site}_stop_grid.csv")
    n = stop(nov, step, row.q, row.d)
    d = ctx[["sample", "point", "fold"]].reset_index(drop=True).copy()
    for k in range(4):
        d[f"err{k + 1}"] = e[:, k]
        if k:
            d[f"nov{k + 1}"] = nov[:, k - 1]
            d[f"step{k + 1}"] = step[:, k - 1]
    d["n"] = n
    d["error"] = e[idx, n - 1]
    csvout(d, LOG / f"{site}_validation_stop.csv")
    return rule


def calibrate():
    out = LOG / "policies.json"
    if not out.exists():
        dump({s: select(s) for s in ["HPS", "LIB"]}, out)
    note("policy_frozen", rules=load(out), source=digest(Path(__file__)))


def wknn(ref, labels, x, k=5):
    """Manhattan distance, dBm floor -110; deterministic tie breaking by training row."""
    used = np.isfinite(ref).any(0)

    def prep(t):
        return np.nan_to_num(t[:, used], nan=-110.0)

    a = prep(ref)
    out = []
    for b in range(0, len(x), 512):
        raw = x[b : b + 512]
        d = cdist(prep(raw), a, "cityblock")
        ix = np.argsort(d, axis=1, kind="stable")[:, :k]
        u = 1 / np.maximum(np.take_along_axis(d, ix, 1), 1e-6)
        y = (labels[ix] * u[:, :, None]).sum(1) / u.sum(1)[:, None]
        y[~np.isfinite(raw[:, used]).any(1)] = labels.mean(0)
        out.append(y)
    return np.vstack(out)


def interval(diff, group, reps=10000, seed=20261224):
    """Positive contrast means the second system has lower error. Resample whole clusters."""
    diff = np.asarray(diff, float)
    _, inv = np.unique(np.array(group).astype(str), return_inverse=True)
    a = np.bincount(inv, weights=diff)
    n = np.bincount(inv)
    r = np.random.default_rng(seed)
    scores = []
    for i in range(0, reps, 500):
        take = r.integers(len(n), size=(min(reps - i, 500), len(n)))
        scores.append(np.sum(a[take], axis=1) / np.sum(n[take], axis=1))
    low, hi = np.quantile(np.concatenate(scores), [0.025, 0.975])
    return dict(
        groups=len(n),
        n=len(diff),
        gain=diff.mean(),
        low=low,
        high=hi,
        wins=(diff > 1e-7).sum(),
        ties=(np.abs(diff) <= 1e-7).sum(),
        losses=(diff < -1e-7).sum(),
    )


def matched_stop(E, stop_at, groups):
    """Budget-conserving random policy. Expected loss under assignment independent of the query."""
    weights = np.bincount(stop_at, minlength=5)[1:5] / len(stop_at)
    each = E[:, :4] @ weights
    real = E[np.arange(len(E)), stop_at - 1]
    rng = np.random.default_rng(CFG["master_seed"])
    perm = np.array(
        [E[np.arange(len(E)), rng.permutation(stop_at) - 1].mean() for _ in range(3000)]
    )
    return dict(
        random_expected=each.mean(),
        actual=real.mean(),
        sd=perm.std(ddof=1),
        p_left=(1 + (perm <= real.mean()).sum()) / (len(perm) + 1),
        permutations=len(perm),
        **interval(each - real, groups),
    )


if __name__ == "__main__":
    calibrate()
