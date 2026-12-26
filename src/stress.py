"""Single-factor counterfactuals on a complete OpenHPS query, and cross-month matched subsets."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from actions import interval
from model import forward, members
from project import LOG, PRE, RAW, RES, csvout, digest, dump, getsite, load, metric, note


def pressure():
    note("stress_start", source=digest(__file__))
    a, m = getsite("HPS", "test")
    x = a["x"][:, 4].copy()
    samples = m["sample"].to_numpy()
    arms = ["Plain", "PermAE", "RealAE", "Pair", "Shift"]
    rng = np.random.default_rng(2026122401)
    rows = []
    des = []

    def include(kind, level, repeat, v):
        des.append(dict(operation=kind, level=level, repeat=repeat))
        rows.append(v.astype("float32"))

    include("bias", 0, 0, x.copy())
    for size in [-12, -9, -6, -3, 3, 6, 9, 12]:
        include("bias", size, 0, x + size)
    for rate in [10, 25, 40, 60]:
        for kind, reps in [("random", 24), ("strong", 1), ("weak", 1)]:
            for r in range(reps):
                v = x.copy()
                for f in v:
                    valid = np.flatnonzero(np.isfinite(f))
                    n = int(np.rint(len(valid) * rate / 100))
                    if kind == "random":
                        col = rng.choice(valid, n, False)
                    else:
                        order = np.argsort(f[valid], kind="stable")
                        col = valid[order[:n] if kind == "weak" else order[-n:]]
                    f[col] = np.nan
                include(kind, rate, r + 1, v)
    data = np.asarray(rows)
    np.savez_compressed(PRE / "stress_inputs.npz", x=data, sample=samples.astype(str))
    csvout(des, PRE / "stress_plan.csv")
    rec = []
    for arm in arms:
        nets = members("HPS", arm)
        y = forward(nets, data).mean(0)
        z = np.stack([net(x, latent=True)[1] for net in nets])
        norm = np.maximum(np.linalg.norm(z, axis=-1), 1e-8)
        for j, d in enumerate(des):
            lat = np.stack([net(data[j], latent=True)[1] for net in nets])
            delta = np.mean(np.linalg.norm(lat - z, axis=-1) / norm, axis=0)
            frame = m[["sample", "point", "true_x", "true_y"]].copy()
            frame["arm"] = arm
            for key, val in d.items():
                frame[key] = val
            frame["visible"] = np.isfinite(data[j]).sum(axis=1)
            frame["pred_x"], frame["pred_y"] = y[j].T
            frame["error"] = np.linalg.norm(y[j] - a["y"], axis=1)
            frame["feature_displacement"] = delta
            frame["prediction_shift_m"] = np.linalg.norm(y[j] - y[0], axis=1)
            rec.append(frame)
    df = pd.concat(rec)
    csvout(df, RES / "perturb_predictions.csv")
    summary = []
    for (op, r, arm), ss in df.groupby(["operation", "level", "arm"]):
        by = ss.groupby("sample").mean(numeric_only=True)
        summary.append(
            dict(
                operation=op,
                level=r,
                arm=arm,
                distinct=len(by),
                repeats=ss.repeat.nunique(),
                feature=by.feature_displacement.mean(),
                shift=by.prediction_shift_m.mean(),
                **metric(ss.error),
            )
        )
    csvout(summary, RES / "perturb_metrics.csv")
    note("stress_done", conditions=len(rows), predictions=len(df))


def rolling():
    src = pd.read_csv(RAW / "OpenHPS/test/raw/wlan_fingerprints.csv")
    data, m = getsite("HPS", "test")
    link = pd.read_csv(PRE / "HPS_test_link.csv")
    x = src.reindex(columns=data["features"]).to_numpy("float32")
    x[x == 100] = np.nan
    a = []
    ids = []
    shift = []
    equal = []
    t = []
    from actions import state, stop
    from duplicates import identical
    from radio import build

    for i, (_, sub) in enumerate(link.groupby("sample", sort=False)):
        seq = x[sub.raw_line.to_numpy() - 2]
        ts = sub.utc_ms.to_numpy()
        for start in range(len(seq) - 3):
            v = seq[start : start + 4]
            a.append(build(v)[:4])
            ids.append(i)
            shift.append(start + 1)
            equal.append(identical(v[0], v[1]))
            t.append((ts[start : start + 4] - ts[start]) / 1000)
    a = np.stack(a)
    idx = np.arange(len(a))
    equal = np.array(equal)
    t = np.array(t)
    nets = members("HPS", "RealAE")
    y = forward(nets, a).mean(0)
    q = load(LOG / "policies.json")["HPS"]
    n = stop(*state(a, y), q["q"], q["d"])
    safe = np.maximum(n, 2 + equal)
    results = []
    summ = []
    for key, nn in [
        ("Stop", n),
        ("Guard", safe),
        ("Fixed3", np.full(len(a), 3)),
        ("Fixed4", np.full(len(a), 4)),
    ]:
        f = m.iloc[ids][["sample", "point", "true_x", "true_y"]].copy()
        o = y[idx, nn - 1]
        f["start"] = shift
        f["duplicate"] = equal
        f["n"] = nn
        f["span_s"] = t[idx, nn - 1]
        f["method"] = key
        f["pred_x"], f["pred_y"] = o.T
        f["error"] = np.linalg.norm(o - data["y"][ids], axis=1)
        results.append(f)
        for tag, sel in [("all", f), ("start1", f[f.start == 1]), ("later", f[f.start > 1])]:
            by = sel.groupby("sample").mean(numeric_only=True)
            summ.append(
                dict(
                    method=key,
                    group=tag,
                    windows=len(sel),
                    repeat=int(sel.duplicate.sum()),
                    effective_n=len(by),
                    mean_scans=by.n.mean(),
                    span=by.span_s.mean(),
                    macro_error=by.error.mean(),
                    **metric(sel.error),
                )
            )
    csvout(pd.concat(results), RES / "moving_windows.csv")
    csvout(summ, RES / "moving_metrics.csv")


def generalization():
    b, m = getsite("LIB", "test")
    a, tr = getsite("LIB", "train")
    y = pd.read_csv(RES / "LIB_predictions.csv", dtype={"window": str})
    wide = (
        y[y.window == "1"]
        .pivot(index="sample", columns="arm", values="error")
        .loc[m["sample"]]
        .reset_index()
    )
    used = np.isfinite(a["x"][:, 4]).any(0)
    obs = np.isfinite(b["x"][:, 0])
    f = m[["sample", "point", "month", "device", "campaign"]].copy()
    f["novel_point"] = ~m.point.isin(tr.point)
    f["seen"] = obs.sum(1)
    f["valid"] = obs[:, used].sum(1)
    f["coverage"] = f.valid / f.seen.clip(lower=1)
    f["perm"] = wide["PermAE"]
    f["real"] = wide["RealAE"]
    f["difference"] = f.perm - f.real
    f["period"] = pd.cut(
        f.month, [1, 7, 13, 19, 25], labels=["02-07", "08-13", "14-19", "20-25"]
    ).astype(str)
    csvout(f, RES / "library_coverage.csv")
    tab = []
    for (dev, where, period), r in f.groupby(["device", "novel_point", "period"]):
        tab.append(
            dict(
                device=dev,
                novel=where,
                period=period,
                n=len(r),
                points=r.point.nunique(),
                real=r.real.mean(),
                perm=r.perm.mean(),
                gain=r.difference.mean(),
                coverage=r.valid.sum() / r.seen.sum(),
            )
        )
    csvout(tab, RES / "library_periods.csv")
    t = (
        f[f.device == "S3"]
        .groupby("month")
        .agg(
            n=("real", "size"),
            real=("real", "mean"),
            perm=("perm", "mean"),
            gain=("difference", "mean"),
            known=("valid", "sum"),
            total=("seen", "sum"),
        )
        .reset_index()
    )
    t["coverage"] = t.known / t.total
    csvout(t, RES / "library_trend.csv")
    rho = spearmanr(t.coverage, t.gain).statistic
    lag = spearmanr(np.diff(t.coverage), np.diff(t.gain)).statistic
    # Moving-block bootstrap of the 24 monthly means as a dependence sensitivity check.
    rng = np.random.default_rng(2026122403)
    series = t.gain.to_numpy()
    blocks = []
    for length in [1, 2, 3, 4, 6]:
        sets = (rng.integers(0, len(series), (10000, 24 // length, 1)) + np.arange(length)) % len(
            series
        )
        q = np.quantile(series[sets].mean((1, 2)), [0.025, 0.975])
        blocks.append(dict(length=length, mean=series.mean(), low=q[0], high=q[1]))
    csvout(blocks, RES / "month_blocks.csv")
    # Month 25: pair on floor-aware position and corresponding campaign, average repeated visits first.
    g = f[f.month == 25].copy()
    g["route"] = (g.campaign - 1) % 5 + 1
    cmp = (
        g.groupby(["device", "point", "route"])[["perm", "real", "coverage"]]
        .mean()
        .unstack("device")
    )
    cmp.columns = ["_".join(x) for x in cmp.columns]
    pair = cmp.dropna().reset_index()
    csvout(pair, RES / "device_matches.csv")
    items = []
    for field in ["real", "perm", "coverage"]:
        items.append(
            dict(
                name=field,
                columns="A5-S3",
                **interval(pair[field + "_A5"] - pair[field + "_S3"], pair.point),
            )
        )
    csvout(items, RES / "device_gaps.csv")
    note("coverage_done", rho=rho, rho_change=lag, paired=len(pair), unmatched=len(cmp) - len(pair))
    dump(
        dict(
            spearman=rho,
            difference_spearman=lag,
            matched_rows=len(pair),
            unmatched=len(cmp) - len(pair),
        ),
        RES / "monthly_association.json",
    )


def main():
    pressure()
    rolling()
    generalization()


if __name__ == "__main__":
    main()
