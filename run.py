"""Entry points for the published results, a fresh CPU run and local inference."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = (
    "radio",
    "train",
    "evaluate",
    "controlled",
    "duplicates",
    "stress",
    "probe",
    "replay",
    "cases",
    "plots",
    "shelf_map",
    "floors",
    "case_maps",
)


def runner(name, script, *args):
    env = dict(os.environ, WIFI_RUN=name, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    for key in (
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    env.setdefault("MPLCONFIGDIR", str(ROOT / "runs" / name / ".mpl"))
    print(f"→ {script} {' '.join(map(str, args))}", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(ROOT / script), *map(str, args)],
        check=True,
        cwd=ROOT,
        env=env,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cmds = parser.add_subparsers(dest="task")
    cmds.add_parser(
        "verify", help="Check the released traces and print the primary results (stdlib only)"
    )
    for sub, title in (
        ("reproduce", "Fit both sites and evaluate all experiments"),
        ("compare", "Compare a local run against the published results"),
        ("serve", "Run the trained-model demo on localhost"),
        ("predict", "Predict one recorded OpenHPS sequence"),
        ("stage", "Run one stage in an existing run directory"),
    ):
        p = cmds.add_parser(sub, help=title, allow_abbrev=False)
        p.add_argument("--name", default="baseline", help="Subdirectory of runs/")
        if sub in ("reproduce", "stage"):
            p.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
        if sub == "stage":
            p.add_argument("stage", choices=STAGES)
        elif sub == "serve":
            p.add_argument("--port", type=int, default=8799)
        elif sub == "predict":
            p.add_argument("--query", type=int, default=102, metavar="1..120")
            p.add_argument("--frames", type=int, choices=range(1, 5), default=4)
            p.add_argument("--k", type=int, default=5)
            p.add_argument("--bias", type=float, default=0.0, help="Common RSSI offset (dB)")
            p.add_argument("--drop", metavar="WAP_001", help="Exclude one AP column")
    args = parser.parse_args()
    if args.task in (None, "verify"):
        return runner("review", "tools/verify.py")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", args.name):
        parser.error("Use letters, digits, hyphens and underscores for --name")
    dest = ROOT / "runs" / args.name
    if args.task == "reproduce":
        data = Path(os.environ.get("WIFI_DATA_DIR", ROOT / "data"))
        if not all((data / sub / ".source").exists() for sub in ("OpenHPS", "Library")):
            parser.error("Import both datasets with python tools/datasets.py first")
        if dest.exists():
            parser.error("This run already exists. Use a fresh --name to preserve it")
        dest.mkdir(parents=True)
    elif not dest.is_dir():
        parser.error("Run not found. Use python run.py reproduce first")
    if args.task in ("stage", "reproduce"):
        for stage in STAGES if args.task == "reproduce" else [args.stage]:
            extra = ["--jobs", args.jobs] if stage in ("train", "controlled") else []
            runner(args.name, f"src/{stage}.py", *extra)
    if args.task in ("compare", "reproduce"):
        runner(args.name, "tools/verify.py", "--run", dest)
    if args.task == "serve":
        if not 1 <= args.port <= 65535:
            parser.error("Invalid port")
        runner(args.name, "src/online.py", "--serve", "--port", args.port)
    if args.task == "predict":
        if not 1 <= args.query <= 120 or not 1 <= args.k <= 20 or not -30 <= args.bias <= 30:
            parser.error("Expected --query 1..120, --k 1..20 and --bias -30..30")
        if args.drop and not (
            re.fullmatch("WAP_[0-9]{3}", args.drop) and 1 <= int(args.drop[-3:]) <= 220
        ):
            parser.error("Expected WAP_001 to WAP_220")
        runner(
            args.name,
            "src/online.py",
            "--id",
            f"HPS-TE{args.query:05d}",
            "--n",
            args.frames,
            "--k",
            args.k,
            "--bias",
            args.bias,
            *(["--drop", args.drop] if args.drop else []),
        )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
