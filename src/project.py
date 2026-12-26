"""Experiment paths, metrics and serialization helpers."""

import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE = Path(__file__).resolve().parent
RAW = Path(os.environ.get("WIFI_DATA_DIR", ROOT / "data")).resolve()
PLAN = ROOT / "config/protocol.json"
CFG = json.loads(PLAN.read_text("utf-8-sig"))
RUN = os.environ.get("WIFI_RUN", "baseline")

if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,39}", RUN):
    raise ValueError("Invalid run name")
HOME = ROOT / "runs" / RUN
PRE = HOME / "prepared"
LOG = HOME / "logs"
RES = HOME / "results"
FIG = HOME / "figures"
MODELS = HOME / "weights"
for d in (PRE, LOG, RES, FIG, MODELS):
    d.mkdir(parents=True, exist_ok=True)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def note(event, **kw):
    msg = json.dumps(dict(at=now(), event=event, run=RUN, **kw), ensure_ascii=False, default=str)
    print(msg, flush=True)
    with (LOG / "events.jsonl").open("a", encoding="utf8") as f:
        f.write(msg + "\n")


def csvout(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(df).to_csv(
        path, index=False, encoding="utf-8-sig", float_format="%.10g", lineterminator="\n"
    )


def dump(data, path):
    path.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        ),
        encoding="utf8",
    )


def load(p):
    return json.loads(p.read_text("utf-8-sig"))


def metric(e):
    a = np.asarray(e, dtype="float64")
    assert len(a) > 0 and np.isfinite(a).all()
    return dict(
        n=len(a),
        mean=a.mean(),
        median=np.median(a),
        rmse=np.sqrt(np.mean(a * a)),
        p90=np.quantile(a, 0.9),
        maximum=a.max(),
        within2=np.mean(a <= 2),
        within5=np.mean(a <= 5),
    )


def summarize(df, keys, col="error"):
    results = []
    for k, s in df.groupby(keys, sort=False, dropna=False):
        if not isinstance(k, tuple):
            k = (k,)
        results.append({**dict(zip(keys, k)), **metric(s[col])})
    return pd.DataFrame(results)


def getsite(site, part):
    d = np.load(PRE / (site + "_" + part + ".npz"), allow_pickle=False)
    g = {k: d[k] for k in d.files}
    d.close()
    meta = pd.read_csv(PRE / (site + "_" + part + ".csv"), encoding="utf-8-sig")
    assert len(meta) == len(g["y"])
    return g, meta


def take(a, ii):
    return {k: (v[ii] if k not in ("features",) else v) for k, v in a.items()}
