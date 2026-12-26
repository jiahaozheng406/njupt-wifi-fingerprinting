"""Temporal validation for Library, point-blocked five-fold validation for OpenHPS."""

import argparse
import concurrent.futures as cf
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from model import TR, fit, substitute, torch
from project import CFG, CODE, LOG, MODELS, PLAN, PRE, csvout, digest, dump, getsite, note, now


def train_arm(arg):
    torch.use_deterministic_algorithms(True)
    site, arm = arg
    data, meta = getsite(site, "train")
    fold = meta.fold.to_numpy()
    runs = []
    logs = []
    store = []
    development = []
    splits = range(5) if site == "HPS" else [1]
    for k in splits:
        it = np.flatnonzero(fold != k)
        iv = np.flatnonzero(fold == k)
        if site == "HPS":
            assert not set(meta.point[it]) & set(meta.point[iv])
        else:
            assert meta.time_end[it].max() < meta.time_start[iv].min()
        for seed in CFG["development_seed"]:
            h, collect, info = fit(data, it, iv, site, arm, seed, f"V{k}", TR["epochs"])
            logs.extend(h)
            runs.append(info)
            store.append((iv, seed, collect))
            for ep, pred in collect.items():
                development.append(
                    [ep, len(iv) * 4, np.linalg.norm(pred - data["y"][iv, None], axis=2).sum()]
                )
    grid = (
        pd.DataFrame(development, columns=["epoch", "n", "total"])
        .groupby("epoch", as_index=False)
        .sum()
    )
    grid["mean"] = grid.total / grid.n
    best = grid.sort_values(["mean", "epoch"]).iloc[0]
    ep = int(best.epoch)
    grid["arm"] = arm
    grid["site"] = site
    val = np.flatnonzero(np.isin(fold, list(splits)))
    pred = np.full((len(CFG["development_seed"]), len(meta), 4, 2), np.nan)
    for idx, seed, x in store:
        pred[CFG["development_seed"].index(seed), idx] = x[ep]
    assert np.isfinite(pred[:, val]).all()
    root = LOG / "fitting"
    root.mkdir(exist_ok=True)
    np.savez_compressed(root / f"{site}_{arm}_validation.npz", rows=val, pred=pred[:, val])
    choice = dict(
        site=site,
        arm=arm,
        epoch=ep,
        validation_mean=float(best["mean"]),
        validation_queries=len(val),
        selection_time=now(),
    )
    dump(choice, root / f"{site}_{arm}_choice.json")
    for seed in CFG["ensemble_seed"]:
        p = MODELS / f"{site}_{arm}_{seed}.pt"
        h, _, info = fit(
            data, np.arange(len(meta)), np.array([], int), site, arm, seed, "full", ep, p
        )
        runs.append(info)
        logs.extend(h)
    for name, df in [("history", logs), ("runs", runs), ("grid", grid)]:
        csvout(df, root / f"{site}_{arm}_{name}.csv")
    return choice


def main(jobs=2):
    t = time.perf_counter()
    if list(MODELS.glob("*.pt")):
        raise ValueError("Use a new run id for training")
    torch.use_deterministic_algorithms(True)
    dump(
        dict(
            started=now(),
            python=sys.version,
            os=platform.system(),
            torch=torch.__version__,
            numpy=np.__version__,
            pandas=pd.__version__,
            workers=jobs,
            threads_per_worker=1,
            source={
                p.name: digest(p)
                for p in [Path(__file__), CODE / "project.py", CODE / "model.py", CODE / "radio.py"]
            },
            plan=digest(PLAN),
        ),
        LOG / "training_context.json",
    )
    tasks = [(site, arm) for site in ["HPS", "LIB"] for arm in CFG["arms"]]
    note("train_start", arms=len(tasks), workers=jobs)
    for site in ["HPS", "LIB"]:
        a, m = getsite(site, "train")
        x = a["x"]
        demo = substitute(x, CFG["ensemble_seed"][0])
        np.savez_compressed(
            PRE / f"{site}_permutation_examples.npz",
            original=x[:, :4],
            reference=x[:, 4],
            permuted=demo,
        )
    results = []
    with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
        fut = {pool.submit(train_arm, p): p for p in tasks}
        for job in cf.as_completed(fut):
            q = job.result()
            results.append(q)
            note("trained", **q)
    csvout(pd.DataFrame(results).sort_values(["site", "arm"]), LOG / "selection.csv")
    for kind in ["history", "runs", "grid"]:
        df = pd.concat(
            [pd.read_csv(LOG / "fitting" / f"{s}_{a}_{kind}.csv") for s, a in tasks],
            ignore_index=True,
        )
        csvout(df, LOG / f"{kind}.csv")
    note("train_end", seconds=time.perf_counter() - t, models=len(list(MODELS.glob("*.pt"))))


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--jobs", type=int, default=2)
    main(pa.parse_args().jobs)
