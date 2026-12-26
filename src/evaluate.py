"""Evaluation by query, affected coordinate, seed, site, month and device."""

import time

import numpy as np
import pandas as pd

from actions import calibrate, interval, matched_stop, state, stop, wknn
from model import forward, members
from project import CFG, LOG, RES, csvout, getsite, load, metric, note


def evaluate(site):
    t = time.perf_counter()
    tr, _ = getsite(site, "train")
    te, meta = getsite(site, "test")
    rule = load(LOG / "policies.json")[site]
    x = te["x"]
    y = te["y"]
    n = len(y)
    ix = np.arange(n)
    scopes = (
        {"HPS": ix}
        if site == "HPS"
        else {"S3": ix[meta.device == "S3"], "A5": ix[meta.device == "A5"]}
    )
    traincols = np.isfinite(tr["x"][:, 4]).any(0)
    known = np.isfinite(x[:, :, traincols]).sum(-1)
    allrad = np.isfinite(x).sum(-1)
    pred = {}
    seeds = []
    seedout = {}
    totals = []
    paired = []
    policy = []
    bygroup = []
    for arm in CFG["arms"]:
        block = forward(members(site, arm), x)
        pred[arm] = block.mean(0)
        seedout[arm] = block
        for scope, ids in scopes.items():
            for s, k in enumerate(CFG["ensemble_seed"]):
                for m in range(5):
                    e = np.linalg.norm(block[s, ids, m] - y[ids], axis=-1)
                    seeds.append(
                        dict(
                            scope=scope,
                            arm=arm,
                            seed=k,
                            window=["1", "2", "3", "4", "Full"][m],
                            **metric(e),
                        )
                    )
    # LIB uses the fixed month 1 reference set. L1 with zero components omitted is computed in chunks.
    pred["WKNN"] = wknn(tr["x"][:, 4], tr["y"], x.reshape(-1, x.shape[-1])).reshape(n, 5, 2)
    np.savez_compressed(
        RES / f"{site}_seed_predictions.npz",
        sample=meta["sample"].to_numpy(dtype=str),
        truth=y,
        seeds=CFG["ensemble_seed"],
        **seedout,
    )
    csvout(seeds, RES / f"{site}_by_seed.csv")
    errors = {k: np.linalg.norm(p - y[:, None], axis=-1) for k, p in pred.items()}
    main = CFG["primary"]
    nov, step = state(x, pred[main])
    st = stop(nov, step, rule["q"], rule["d"])
    times = meta[[f"t{k}_s" for k in range(1, 5)] + ["span_s"]].to_numpy()
    path = meta[
        ["sample", "point", "true_x", "true_y", "month", "device", "campaign", "angle"]
    ].copy()
    path["stop"] = st
    path["stop_error"] = errors[main][ix, st - 1]
    path["stop_span_s"] = times[ix, st - 1]
    for j in range(3):
        path[f"new{j + 2}"] = nov[:, j]
        path[f"step{j + 2}_m"] = step[:, j]
    for j in range(5):
        key = ["1", "2", "3", "4", "full"][j]
        path["error_" + key] = errors[main][:, j]
        path["span_" + key] = times[:, j]
        path["seen_" + key] = allrad[:, j]
        path["known_" + key] = known[:, j]
    csvout(path, RES / f"{site}_stop.csv")
    blocks = []
    for arm in pred:
        for j, key in enumerate(["1", "2", "3", "4", "Full", "Stop"]):
            if j == 5 and arm != main:
                continue
            win = st - 1 if j == 5 else np.full(n, j)
            actual = pred[arm][ix, win]
            e = errors[arm][ix, win]
            df = meta[["sample", "true_x", "true_y", "device", "month", "campaign", "angle"]].copy()
            df["arm"] = arm
            df["window"] = key
            df["budget"] = np.where(win == 4, meta.scans.to_numpy(), win + 1)
            df["span_s"] = times[ix, win]
            df["known"] = known[ix, win]
            df["fallback"] = (known[ix, win] == 0).astype(int)
            df["pred_x"], df["pred_y"] = actual.T
            df["error"] = e
            blocks.append(df)
            for scope, ids in scopes.items():
                totals.append(
                    dict(
                        scope=scope,
                        arm=arm,
                        window=key,
                        avg_scans=df.budget.iloc[ids].mean(),
                        avg_span=df.span_s.iloc[ids].mean(),
                        blank=df.fallback.iloc[ids].sum(),
                        **metric(e[ids]),
                    )
                )
            col = "angle" if site == "HPS" else "month"
            if arm in (main, "Plain", "PermAE", "WKNN", "Shift") and key in [
                "1",
                "2",
                "4",
                "Full",
                "Stop",
            ]:
                for (dev, val), sub in df.groupby(["device", col]):
                    bygroup.append(
                        dict(
                            site=site,
                            device=dev,
                            arm=arm,
                            window=key,
                            level=val,
                            span=sub.span_s.mean(),
                            coverage=sub.known.sum()
                            / max(allrad[sub.index, win[sub.index]].sum(), 1),
                            **metric(sub.error),
                        )
                    )
    combined = pd.concat(blocks, ignore_index=True)
    csvout(combined, RES / f"{site}_predictions.csv")
    for scope, ids in scopes.items():
        groups = (meta.point if scope != "S3" else meta.month).to_numpy()[ids]
        for a, b in [
            ("PermAE", main),
            ("Plain", main),
            ("Real", main),
            ("Perm", "PermAE"),
            (main, "Pair"),
            ("Pair", "Shift"),
            ("WKNN", main),
            ("Perm", "Real"),
        ]:
            for j, name in enumerate(["1", "2", "3", "4", "Full"]):
                diff = errors[a][ids, j] - errors[b][ids, j]
                paired.append(dict(scope=scope, a=a, b=b, window=name, **interval(diff, groups)))
        E = errors[main][ids]
        S = st[ids]
        for j, key in enumerate(["1", "2", "3", "4", "Full"]):
            paired.append(
                dict(
                    scope=scope,
                    a="Stop",
                    b=key,
                    window="budget",
                    **interval(E[np.arange(len(E)), S - 1] - E[:, j], groups),
                )
            )
        policy.append(
            dict(
                scope=scope,
                n2=(S == 2).sum(),
                n3=(S == 3).sum(),
                n4=(S == 4).sum(),
                **matched_stop(E, S, groups),
            )
        )
    if site == "LIB":
        dev = (
            combined[(combined.month == 25) & (combined.arm == main)]
            .groupby(["device", "campaign", "window"])
            .error.mean()
            .reset_index()
        )
        csvout(dev, RES / "LIB_device_campaign.csv")
    csvout(totals, RES / f"{site}_metrics.csv")
    csvout(paired, RES / f"{site}_paired.csv")
    csvout(bygroup, RES / f"{site}_strata.csv")
    csvout(policy, RES / f"{site}_matched_budget.csv")
    note(
        "scored",
        site=site,
        queries=n,
        rows=len(combined),
        seconds=round(time.perf_counter() - t, 3),
    )


def main():
    calibrate()
    for s in ["HPS", "LIB"]:
        evaluate(s)


if __name__ == "__main__":
    main()
