"""Secondary diagnostic. Equal epochs, one deterministic perturbation bank per seed.
These comparisons are separate from the prespecified contrast in evaluate.py.
"""

import concurrent.futures as cf
import time

import numpy as np
import pandas as pd

from actions import interval
from model import Predictor, fit, forward, substitute, torch
from project import CFG, LOG, RES, csvout, getsite, metric, note


def run_one(q):
    torch.use_deterministic_algorithms(True)
    s, k, variant = q
    a, md = getsite(s, "train")
    x = a["x"]
    original = x.copy()
    full = x[:, 4]
    if variant.startswith("Rand"):
        x[:, :4] = substitute(original, k)
    if variant in ("RandZero", "ActualZero"):
        x[:, :4] = np.where(np.isfinite(x[:, :4]), x[:, 4:5], np.nan)
    if variant == "Shuffled":
        gen = np.random.default_rng(k)
        for i in range(len(x)):
            for m in range(4):
                active = np.isfinite(x[i, m])
                delta = x[i, m, active] - full[i, active]
                x[i, m, active] = full[i, active] + gen.permutation(delta)
    assert np.array_equal(np.isfinite(original).sum(2), np.isfinite(x).sum(2))
    out = LOG / "controlled"
    out.mkdir(exist_ok=True)
    weight = out / f"{s}_{variant}_{k}.pt"
    epochs = 74 if s == "HPS" else 80
    hist, oof, info = fit(
        a, np.arange(len(x)), [], s, "RealAE", k, "controlled_" + variant, epochs, weight
    )
    csvout(hist, out / (weight.stem + ".csv"))
    return dict(variant=variant, **info)


def main(jobs=3):
    t = time.perf_counter()
    variants = ["Actual", "Shuffled", "RandFixed", "ActualZero", "RandZero"]
    note(
        "secondary_start",
        slots=variants,
        dates="post-primary",
        comparison="one view per window length, fixed 74 or 80 epochs",
        weights="one architecture",
    )
    todo = [(s, k, v) for s in ["HPS", "LIB"] for v in variants for k in CFG["ensemble_seed"]]
    tab = []
    with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, v in enumerate(pool.map(run_one, todo)):
            tab.append(v)
            if i % 5 == 4:
                note("secondary_fitted", site=v["site"], variant=v["variant"], repeats=5)
    csvout(tab, LOG / "controlled_runs.csv")
    mean = []
    effects = []
    individual = []
    by_month = []
    for site in ["HPS", "LIB"]:
        a, md = getsite(site, "test")
        scopes = (
            {"HPS": np.arange(len(md))}
            if site == "HPS"
            else {d: np.where(md.device.values == d)[0] for d in ["S3", "A5"]}
        )
        results = {}
        preds = {}
        for v in variants:
            nets = [
                Predictor(LOG / "controlled" / f"{site}_{v}_{k}.pt") for k in CFG["ensemble_seed"]
            ]
            z = forward(nets, a["x"][:, [0, 4]])
            y = z.mean(0)
            preds[v] = z
            err = np.linalg.norm(y - a["y"][:, None], axis=2)
            results[v] = err
            for j, key in enumerate(["1", "Full"]):
                f = md[["sample", "device", "month", "campaign", "true_x", "true_y"]].copy()
                f["variant"] = v
                f["window"] = key
                f["pred_x"] = y[:, j, 0]
                f["pred_y"] = y[:, j, 1]
                f["error"] = err[:, j]
                individual.append(f)
                for scope, idx in scopes.items():
                    mean.append(dict(scope=scope, variant=v, window=key, **metric(err[idx, j])))
                    if scope == "S3":
                        for m, rows in f.iloc[idx].groupby("month"):
                            by_month.append(
                                dict(month=m, variant=v, window=key, **metric(rows.error))
                            )
        np.savez_compressed(
            RES / f"{site}_controlled_seeds.npz",
            sample=md["sample"].to_numpy(str),
            truth=a["y"],
            seeds=CFG["ensemble_seed"],
            **preds,
        )
        for scope, idx in scopes.items():
            cl = (md.month if scope == "S3" else md.point).to_numpy()[idx]
            for l, r in [
                ("RandFixed", "Actual"),
                ("Shuffled", "Actual"),
                ("RandZero", "ActualZero"),
                ("ActualZero", "Actual"),
                ("RandZero", "RandFixed"),
                ("RandFixed", "Shuffled"),
            ]:
                for w, key in enumerate(["1", "Full"]):
                    effects.append(
                        dict(
                            scope=scope,
                            a=l,
                            b=r,
                            window=key,
                            **interval(results[l][idx, w] - results[r][idx, w], cl),
                        )
                    )
    csvout(mean, RES / "controlled_metrics.csv")
    csvout(effects, RES / "controlled_paired.csv")
    csvout(by_month, RES / "controlled_months.csv")
    csvout(pd.concat(individual), RES / "controlled_predictions.csv")
    note("secondary_done", seconds=time.perf_counter() - t)


if __name__ == "__main__":
    import argparse

    pa = argparse.ArgumentParser()
    pa.add_argument("--jobs", type=int, default=2)
    main(pa.parse_args().jobs)
