"""Export public-dataset aggregates and four-prefix predictions, never raw scan rows."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = "n mean median rmse p90 maximum within2 within5"
DIFF = "groups n gain low high wins ties losses"
# Deliberately list each field. A new input column must never silently become public.
TABLES = {
    "accuracy": (
        ["HPS_metrics", "LIB_metrics"],
        "scope arm window avg_scans avg_span blank " + DIST,
    ),
    "contrasts": (["HPS_paired", "LIB_paired"], "scope a b window " + DIFF),
    "stopping": (["duplicate_metrics"], "method subset n_scan span " + DIST),
    "stopping_pairs": (["duplicate_contrasts"], "a b " + DIFF),
    "equal_budget": (
        ["duplicate_random_controls"],
        "policy reducer random_expected actual " + DIFF,
    ),
    "ablation": (["controlled_paired"], "scope a b window " + DIFF),
    "drift": (["library_trend"], "month n real perm gain known total coverage"),
    "shelves": (
        ["map_metrics"],
        "device arm window inside rate under2 inside_under2 under2_rate old_mean new_mean " + DIFF,
    ),
    "stress": (["perturb_metrics"], "operation level arm distinct repeats feature shift " + DIST),
    "retention": (["retention"], "method window bin universe count retention"),
    "folds": (["oof_transfer"], "set group repeated " + DIFF),
}
ART = {
    "F03": "error-cdf",
    "F05": "ablation",
    "F06": "drift",
    "F07": "stress",
    "F08": "repeated",
    "F18": "library",
    "F19": "headings",
    "F20": "corridor",
}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tables(source):
    output = {}
    for name, (inputs, fields) in TABLES.items():
        output[name] = [
            {k: row[k] for k in fields.split()}
            for stem in inputs
            for row in read(source / (stem + ".csv"))
        ]
    return output


def traces(source):
    """Per-query predictions use public local xy and elapsed times, with no clock times or RSSI."""
    raw = {(r["sample"], r["arm"], r["window"]): r for r in read(source / "HPS_predictions.csv")}
    cuts = {r["sample"]: r for r in read(source / "duplicate_deltas.csv")}
    rows = []
    for i in range(1, 121):
        sid = f"HPS-TE{i:05d}"
        cut = cuts[sid]
        frames = []
        for window in ("1", "2", "3", "4"):
            first = raw[sid, "RealAE", window]
            frame = {"ms": round(float(first["span_s"]) * 1000), "aps": int(first["known"])}
            for name, arm in (("dae", "RealAE"), ("knn", "WKNN"), ("perm", "PermAE")):
                entry = raw[sid, arm, window]
                frame[name] = [float(entry["pred_x"]), float(entry["pred_y"])]
            frames.append(frame)
        rows.append(
            dict(
                id=i,
                xy=[float(first["true_x"]), float(first["true_y"])],
                heading=int(first["angle"]),
                stop=int(cut["stop"]),
                guard=int(cut["safe"]),
                repeated=cut["repeat"] == "True",
                frames=frames,
            )
        )
    return rows


def export(source: Path, dest: Path):
    (dest / "results").mkdir(exist_ok=True, parents=True)
    for name, rows in tables(source).items():
        with (dest / "results" / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    (dest / "demo").mkdir(exist_ok=True, parents=True)
    payload = json.dumps(traces(source), allow_nan=False, separators=(",", ":"))
    (dest / "demo" / "frames.js").write_text(
        "window.TRACES=" + payload + ";\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "baseline")
    parser.add_argument(
        "--out", type=Path, help="Destination for a local snapshot (defaults to RUN/snapshot)"
    )
    args = parser.parse_args()
    out = args.out or args.run / "snapshot"
    export(args.run / "results", out)
    assets = out / "docs" / "assets"
    assets.mkdir(exist_ok=True, parents=True)
    for k, label in ART.items():
        shutil.copyfile(args.run / "figures" / "png" / (k + ".png"), assets / (label + ".png"))
    print(f"Exported {len(TABLES)} tables, 120 sequences and {len(ART)} research figures.")
