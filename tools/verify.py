"""Recompute public metrics offline. Only the optional --run comparison reads local experiments."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from snapshot import ROOT, TABLES, read, tables, traces

ARMS = {"dae": "RealAE", "knn": "WKNN", "perm": "PermAE"}


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def close(x, y, where):
    require(
        math.isclose(float(x), float(y), rel_tol=1e-5, abs_tol=1e-5),
        f"{where}: expected {x}, got {y}",
    )


def summary(x):
    v = sorted(x)
    i = (len(x) - 1) * 0.9
    p = v[int(i)] + (v[math.ceil(i)] - v[int(i)]) * (i - int(i))
    return dict(
        n=len(v),
        mean=statistics.fmean(v),
        median=statistics.median(v),
        rmse=math.sqrt(statistics.fmean(t * t for t in v)),
        p90=p,
        maximum=max(v),
        within2=statistics.fmean(t <= 2 for t in v),
        within5=statistics.fmean(t <= 5 for t in v),
    )


def load_traces():
    raw = (ROOT / "demo" / "frames.js").read_text(encoding="utf-8").strip()
    require(raw.startswith("window.TRACES=") and raw.endswith(";"), "Unexpected trace format")
    return json.loads(raw[len("window.TRACES=") : -1])


def compare(reference, observed, where):
    if isinstance(reference, list):
        require(len(reference) == len(observed), where + " length")
        for i, (x, y) in enumerate(zip(reference, observed)):
            compare(x, y, f"{where}[{i}]")
    elif isinstance(reference, dict):
        require(reference.keys() == observed.keys(), where + " columns")
        for k, v in reference.items():
            compare(v, observed[k], f"{where}.{k}")
    elif reference != observed:
        try:
            left, right = float(reference), float(observed)
        except (TypeError, ValueError):
            raise ValueError(f"{where}: {reference!r} vs {observed!r}") from None
        close(left, right, where)


def verify(run=None):
    saved = {k: read(ROOT / "results" / (k + ".csv")) for k in TABLES}
    seq = load_traces()
    require([q["id"] for q in seq] == list(range(1, 121)), "Expected all 120 ordered queries")
    require(len({tuple(q["xy"]) for q in seq}) == 30, "Expected 30 positions")
    for q in seq:
        f = q["frames"]
        require(len(f) == 4 and f[0]["ms"] == 0, "Four prefixes starting at zero required")
        require(
            all(b["ms"] > a["ms"] and b["aps"] >= a["aps"] for a, b in zip(f, f[1:])),
            "Invalid prefix",
        )
        times = [
            i
            for i in range(1, 3)
            if (f[i]["aps"] - f[i - 1]["aps"]) / f[i]["aps"] <= 0.15
            and math.dist(f[i]["dae"], f[i - 1]["dae"]) <= 2.0
        ]
        cut = min(times, default=3) + 1
        require(q["stop"] == cut and cut <= q["guard"] <= 4, "Invalid stop decision")
        if q["repeated"]:
            require(f[0]["aps"] == f[1]["aps"] and f[0]["dae"] == f[1]["dae"], "Duplicate mismatch")

    def err(q, k, i):
        return math.dist(q["xy"], q["frames"][i][k])

    def check(v, record):
        for name, number in summary(v).items():
            close(record[name], number, name)

    for k, arm in ARMS.items():
        for i in range(4):
            metric = next(
                r
                for r in saved["accuracy"]
                if r["scope"] == "HPS" and r["arm"] == arm and r["window"] == str(i + 1)
            )
            check([err(q, k, i) for q in seq], metric)
    for method in ("stop", "guard"):
        row = next(
            r for r in saved["stopping"] if r["method"].lower() == method and r["subset"] == "all"
        )
        check([err(q, "dae", q[method] - 1) for q in seq], row)
        close(statistics.fmean(q[method] for q in seq), row["n_scan"], "scans")
        close(
            statistics.fmean(q["frames"][q[method] - 1]["ms"] for q in seq) / 1000,
            row["span"],
            "span",
        )
    changes = [err(q, "dae", q["stop"] - 1) - err(q, "dae", q["guard"] - 1) for q in seq]
    pair = next(r for r in saved["stopping_pairs"] if r["a"] == "Stop" and r["b"] == "Guard")
    close(pair["gain"], statistics.fmean(changes), "mean gain")
    tally = [
        sum(v > 1e-7 for v in changes),
        sum(v < -1e-7 for v in changes),
        sum(abs(v) <= 1e-7 for v in changes),
    ]
    require(tally == [int(pair[k]) for k in ("wins", "losses", "ties")], "Counts differ")
    for label, count in (("HPS", 120), ("S3", 12480), ("A5", 520)):
        rows = {
            r["arm"]: r for r in saved["accuracy"] if r["scope"] == label and r["window"] == "1"
        }
        require(
            len(rows) == 8 and all(int(r["n"]) == count for r in rows.values()), label + " samples"
        )
        d = next(
            r
            for r in saved["contrasts"]
            if r["scope"] == label
            and r["a"] == "PermAE"
            and r["b"] == "RealAE"
            and r["window"] == "1"
        )
        close(d["gain"], float(rows["PermAE"]["mean"]) - float(rows["RealAE"]["mean"]), label)
        if label == "S3":
            monthly = saved["drift"]
            require([int(x["month"]) for x in monthly] == list(range(2, 26)), "Missing months")
            for field, arm in (("real", "RealAE"), ("perm", "PermAE")):
                close(
                    sum(float(x[field]) * int(x["n"]) for x in monthly) / count,
                    rows[arm]["mean"],
                    field,
                )
        print(f"{label:4} n={count:5}   Perm-DAE minus True-DAE = {float(d['gain']):+.3f} m")
    print(
        f"120 queries / 480 prefixes. Guard improved {tally[0]}, worsened {tally[1]}, unchanged {tally[2]}."
    )
    if run:
        compare(saved, tables(run / "results"), "metrics")
        compare(seq, traces(run / "results"), "traces")
        print(
            f"Local run agrees with all {len(saved)} tables and 480 prefixes (abs/rel tolerance 1e-5)."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    verify(parser.parse_args().run)
