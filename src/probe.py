"""Additional uncertainty diagnostics. All decisions and weights are frozen.
This file adds no estimator selection step. HPS OOF diagnostics reuse development folds.
"""

import numpy as np
import pandas as pd

from actions import interval, state, stop
from project import LOG, PRE, RAW, RES, csvout, digest, getsite, load, note


def report():
    note("secondary_probe_start", source=digest(__file__))
    z = np.load(PRE / "HPS_permutation_examples.npz")
    b = z["reference"]
    signal = np.isfinite(b)
    stats = []
    for law, label in [("original", "true"), ("permuted", "permuted")]:
        for j in range(4):
            detected = np.isfinite(z[law][:, j])
            for name, mask in [
                ("strong > -65", signal & (b > -65)),
                ("middle", signal & (b <= -65) & (b > -80)),
                ("weak <= -80", signal & (b <= -80)),
            ]:
                n = int(mask.sum())
                m = int((mask & detected).sum())
                stats.append(
                    dict(method=label, window=j + 1, bin=name, universe=n, count=m, retention=m / n)
                )
    csvout(stats, RES / "retention.csv")
    # Compare a second set of predictions created with no shared training position in the held-out fold.
    dev, meta = getsite("HPS", "train")
    z = np.load(LOG / "fitting/HPS_RealAE_validation.npz")
    ids = z["rows"]
    p = z["pred"].mean(0)
    x = dev["x"][ids, :4]
    meta = meta.iloc[ids].reset_index(drop=True)
    rule = load(LOG / "policies.json")["HPS"]
    nov, step = state(x, p)
    old = stop(nov, step, rule["q"], rule["d"])

    def same(a, b):
        return np.all((a == b) | (np.isnan(a) & np.isnan(b)), axis=-1)

    # Direct check of the raw scan, not an inference from the coordinate differences.
    raw = (
        pd.read_csv(RAW / "OpenHPS/train/raw/wlan_fingerprints.csv")
        .reindex(columns=dev["features"])
        .to_numpy("float32")
    )
    raw[raw == 100] = np.nan
    lines = pd.read_csv(PRE / "HPS_train_link.csv").pivot(
        index="sample", columns="rank", values="raw_line"
    )
    raw = raw[lines.loc[meta["sample"], [1, 2, 3, 4]].to_numpy(dtype=int) - 2]
    different = ~same(raw[:, 0:1], raw[:, 1:4])
    wait = np.where(different.any(1), 2 + different.argmax(1), 4)
    safe = np.maximum(old, wait)
    i = np.arange(len(ids))
    e = np.linalg.norm(p - dev["y"][ids, None], axis=-1)
    frame = meta[["sample", "point", "fold", "true_x", "true_y"]].copy()
    frame["repeat"] = ~different[:, 0]
    for a, t in [("stop", old), ("guard", safe)]:
        frame[a] = t
        frame[a + "_x"] = p[i, t - 1, 0]
        frame[a + "_y"] = p[i, t - 1, 1]
        frame[a + "_error"] = e[i, t - 1]
    frame["gain"] = frame.stop_error - frame.guard_error
    csvout(frame, RES / "oof_guard.csv")
    d = pd.read_csv(RES / "duplicate_deltas.csv")
    ix = pd.read_csv(PRE / "HPS_test.csv")[["sample", "point"]]
    tbl = d.merge(ix, on="sample", validate="one_to_one")
    out = []
    for name, v in [("OOF", frame), ("Test", tbl)]:
        for label, q in [("all", v), ("same", v[v["repeat"]])]:
            out.append(
                dict(
                    set=name,
                    group=label,
                    repeated=int(q["repeat"].sum()),
                    **interval(q.gain, q.point),
                )
            )
    csvout(out, RES / "oof_transfer.csv")
    # Influence of excluding one entire held-out position. All positions appear, including those with zero gain.
    m = pd.read_csv(RES / "HPS_predictions.csv", dtype={"window": str})
    m = m[(m.window == "1") & m.arm.isin(["PermAE", "RealAE"])]
    piv = m.pivot(index="sample", columns="arm", values="error")
    tbl["primary"] = tbl["sample"].map(piv.PermAE - piv.RealAE)
    keep = []
    for pt, rows in tbl.groupby("point"):
        left = tbl[tbl.point != pt]
        keep.append(
            dict(
                held_out=pt,
                n=len(left),
                stop_guard=left.gain.mean(),
                perm_true=left.primary.mean(),
                dropped_gain=rows.gain.sum(),
            )
        )
    csvout(keep, RES / "leave_one_position.csv")
    print(pd.DataFrame(out).to_string(index=False))
    print(pd.DataFrame(keep).agg({"stop_guard": ["min", "max"], "perm_true": ["min", "max"]}))
    print(frame[["stop", "guard", "stop_error", "guard_error"]].mean())
    note("secondary_probe_end", positions=len(keep), oof=len(frame))


if __name__ == "__main__":
    report()
