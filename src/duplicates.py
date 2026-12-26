"""Exploratory correction for repeated scans. The first two RSSI vectors are compared exactly, treating missing pairs as equal.
Latency denotes elapsed scan timestamps. It is not CPU time or an energy estimate.
"""

import numpy as np
import pandas as pd

from actions import interval, matched_stop
from model import forward, members
from project import PRE, RAW, RES, csvout, digest, getsite, metric, note


def merge(p, q):
    both = np.isfinite(p) & np.isfinite(q)
    return np.where(both, (p + q) / 2, np.where(np.isfinite(p), p, q))


def identical(a, b):
    return np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=-1)


def hps_trace(part):
    src = pd.read_csv(RAW / "OpenHPS" / part / "raw/wlan_fingerprints.csv")
    u, md = getsite("HPS", part)
    m = pd.read_csv(PRE / f"HPS_{part}_link.csv")
    x = src.reindex(columns=u["features"]).to_numpy("float32")
    x[x == 100] = np.nan
    ix = m[m["rank"] == 1].raw_line.to_numpy() - 2
    j = m[m["rank"] == 2].raw_line.to_numpy() - 2
    dup = identical(x[ix], x[j])
    trace = []
    for sid, g in m.groupby("sample", sort=False):
        lines = g.raw_line.to_numpy() - 2
        for t in range(1, len(lines)):
            i, l = lines[t - 1], lines[t]
            trace.append(
                [
                    sid,
                    t + 1,
                    i + 2,
                    l + 2,
                    src.TIMESTAMP[l] - src.TIMESTAMP[i],
                    int(identical(x[i], x[l])),
                    int((np.isfinite(x[l]) & ~np.isfinite(x[i])).sum()),
                ]
            )
    csvout(
        pd.DataFrame(
            trace,
            columns=["sample", "rank", "previous", "current", "gap_ms", "identical", "new_AP"],
        ),
        PRE / f"HPS_{part}_adjacent.csv",
    )
    assert np.array_equal(dup, identical(u["x"][:, 0], u["x"][:, 1]))
    return dup


def check():
    note("duplicate_analysis_start", source=digest(__file__), stage="Post-primary; descriptive")
    hps_trace("train")
    a, m = getsite("HPS", "test")
    equal = hps_trace("test")
    results = pd.read_csv(RES / "HPS_stop.csv")
    pred = pd.read_csv(RES / "HPS_predictions.csv", dtype={"window": str})
    net = members("HPS", "RealAE")
    p = np.stack(
        [
            pred[(pred.arm == "RealAE") & (pred.window == w)][["pred_x", "pred_y"]].to_numpy()
            for w in ["1", "2", "3", "4", "Full"]
        ],
        axis=1,
    )
    y = a["y"]
    i = np.arange(len(y))
    elapsed = m[["t1_s", "t2_s", "t3_s", "t4_s", "span_s"]].to_numpy()
    span = elapsed[:, 1]
    assert np.all((span <= 0.1) == equal)
    # The following uses the first change relative to the first vector; no labels are read to trigger a stop.
    xm = (
        pd.read_csv(RAW / "OpenHPS/test/raw/wlan_fingerprints.csv")
        .reindex(columns=a["features"])
        .to_numpy("float32")
    )
    xm[xm == 100] = np.nan
    ids = pd.read_csv(PRE / "HPS_test_link.csv")
    raw = np.stack([xm[ids[ids["rank"] == k].raw_line.to_numpy() - 2] for k in range(1, 5)], 1)
    different = ~identical(raw[:, 0:1], raw[:, 1:])
    distinct = np.where(different.any(1), 2 + different.argmax(1), 4)
    unique = merge(raw[:, 0], raw[i, distinct - 1])
    correction = forward(net, unique).mean(0)
    old = results.stop.to_numpy(int)
    safe = np.maximum(old, distinct)
    chosen = np.where(equal[:, None], correction, p[i, old - 1])
    entries = [
        ("Fixed2", np.full(len(i), 2), p[:, 1]),
        ("Fixed3", np.full(len(i), 3), p[:, 2]),
        ("Fixed4", np.full(len(i), 4), p[:, 3]),
        ("Full", m.scans.to_numpy(), p[:, 4]),
        ("Stop", old, p[i, old - 1]),
        ("Guard", safe, p[i, safe - 1]),
        ("Unique2", distinct, correction),
        ("UniqueStop", safe, chosen),
    ]
    metrics = []
    output = []
    contrasts = []
    controls = []
    errors = {}
    E = np.linalg.norm(p - y[:, None], axis=2)
    for name, n, coords in entries:
        use = elapsed[:, -1] if name == "Full" else elapsed[i, n - 1]
        out = m[["sample", "point", "true_x", "true_y", "angle"]].copy()
        out["scheme"] = name
        out["same12"] = equal.astype(int)
        out["n"] = n
        out["first_gap_s"] = span
        out["span_s"] = use
        out["pred_x"], out["pred_y"] = coords.T
        err = np.linalg.norm(coords - y, axis=1)
        out["error"] = err
        errors[name] = err
        out["fixed2_delta"] = E[:, 1] - err
        output.append(out)
        for tag, idx in [("all", i), ("same", i[equal]), ("different", i[~equal])]:
            metrics.append(
                dict(
                    method=name,
                    subset=tag,
                    n_scan=n[idx].mean(),
                    span=use[idx].mean(),
                    **metric(err[idx]),
                )
            )
        if name in ["Guard", "Stop", "Unique2", "UniqueStop"]:
            ctrl = matched_stop(E, n, m.point)
            ctrl["policy"] = name
            if name.startswith("Unique"):
                # A two-distinct result also changes the aggregation rule. Its diagnostic reference here is unfiltered.
                ctrl["reducer"] = "distinct vs randomized unfiltered"
                w = np.bincount(n, minlength=5)[1:5] / len(n)
                ctrl.update(interval(E[:, :4] @ w - err, m.point))
                ctrl["actual"] = err.mean()
                ctrl.pop("p_left")
                ctrl.pop("sd")
            else:
                ctrl["reducer"] = "prefix"
            controls.append(ctrl)
    for l, r in [
        ("Stop", "Guard"),
        ("Fixed2", "Unique2"),
        ("Stop", "UniqueStop"),
        ("Guard", "UniqueStop"),
        ("Fixed3", "Unique2"),
        ("Fixed3", "Guard"),
        ("Fixed4", "Guard"),
    ]:
        contrasts.append(dict(a=l, b=r, **interval(errors[l] - errors[r], m.point)))
    csvout(metrics, RES / "duplicate_metrics.csv")
    csvout(pd.concat(output), RES / "duplicate_predictions.csv")
    csvout(contrasts, RES / "duplicate_contrasts.csv")
    csvout(controls, RES / "duplicate_random_controls.csv")
    stats = pd.DataFrame(
        {
            "sample": m["sample"],
            "gap_s": span,
            "repeat": equal,
            "stop": old,
            "safe": safe,
            "pred1": E[:, 0],
            "pred2": E[:, 1],
            "pred3": E[:, 2],
            "pred4": E[:, 3],
            "after": errors["Guard"],
            "before": errors["Stop"],
            "gain": errors["Stop"] - errors["Guard"],
        }
    )
    csvout(stats, RES / "duplicate_deltas.csv")
    # Audit the same pattern in the external corpus (raw first/second rows).
    vals = []
    for path in sorted((RAW / "Library").glob("*/tst*rss.csv")):
        mat = np.loadtxt(path, delimiter=",", dtype=np.float32).reshape(-1, 6, 620)
        vals.extend(identical(mat[:, 0], mat[:, 1]))
    ext = pd.read_csv(RES / "LIB_stop.csv")
    assert len(vals) == len(ext)
    ext["same"] = np.array(vals, dtype=int)
    csvout(ext[["sample", "device", "month", "span_2", "same"]], RES / "LIB_duplicate_check.csv")
    note("duplicate_analysis_done", HPS=int(equal.sum()), LIB=int(sum(vals)), all=len(i))


if __name__ == "__main__":
    check()
