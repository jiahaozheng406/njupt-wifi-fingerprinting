"""Import only the two pinned public Wi-Fi datasets used in this project.

No location permissions, account, Wi-Fi adapter or live scans are needed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("WIFI_DATA_DIR", ROOT / "data")).resolve()
ARCHIVES = {
    "OpenHPS": (
        "4744380",
        "2021-05-09_OpenHPS-Single-Floor-Fingerprinting-and-Trajectory-Dataset.zip",
        "c876e6f9dd1effc02c21f86405c7194c048d34899124a18fbd32f059ae05244c",
    ),
    "Library": (
        "1309317",
        "UJI_LIB_DB_v2.zip",
        "ad8843ca33c9745620edf3d11239f64dfd6571109d8ec16da73a0959001daaf0",
    ),
}


def members(dataset: str):
    """Map explicit ZIP names to local paths. Skip beacons, MAC tables and trajectories."""
    if dataset == "OpenHPS":
        for part in ("train", "test"):
            for view in ("raw", "aggregated"):
                key = f"{part}/{view}/wlan_fingerprints.csv"
                yield key, key
        for file in ("floorplan_medium.png", "datapoints.svg"):
            yield f"misc/{file}", f"misc/{file}"
    else:
        yield "shelves/shelves.csv", "shelves.csv"
        yield "db/Readme.txt", "db_Readme.txt"
        yield "Readme.txt", "Readme.txt"
        for month in range(1, 26):
            if month == 1:
                part, batches = "trn", range(2, 14)
            else:
                part, batches = "tst", range(1, 11 if month == 25 else 6)
            for batch in batches:
                for suffix in ("rss", "crd", "tms", "ids"):
                    key = f"{month:02d}/{part}{batch:02d}{suffix}.csv"
                    yield "db/" + key, key


def import_one(dataset: str, local: Path | None):
    rec, filename, expected = ARCHIVES[dataset]
    dest = DATA / dataset
    spec = list(members(dataset))
    if dest.exists():
        if (
            all((dest / name).is_file() for _, name in spec)
            and (dest / ".source").is_file()
            and (dest / ".source").read_text().strip() == expected
        ):
            print(f"{dataset}: using existing import ({len(spec)} files)")
            return
        raise SystemExit(
            f"{dataset}: unrecognized or partial import. Choose another WIFI_DATA_DIR."
        )
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DATA, prefix=".import-") as td:
        stage = Path(td)
        if local is None:
            local = stage / filename
            url = f"https://zenodo.org/records/{rec}/files/{filename}?download=1"
            print(f"Downloading {url}", flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, local.open("wb") as stream:
                shutil.copyfileobj(response, stream)
        if hashlib.sha256(local.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{dataset}: the ZIP does not match Zenodo record {rec}.")
        with zipfile.ZipFile(local) as archive:
            for key, name in spec:
                out = stage / dataset / name
                out.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(key) as src, out.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        (stage / dataset / ".source").write_text(expected + "\n", encoding="ascii")
        (stage / dataset).rename(dest)
    print(f"{dataset}: imported {len(spec)} files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openhps", type=Path, help="Path to the local OpenHPS ZIP")
    parser.add_argument("--uji", type=Path, help="Path to the local UJI v2 ZIP")
    parser.add_argument("--only", choices=["openhps", "uji"], help="Import just this dataset")
    args = parser.parse_args()
    if args.only != "uji":
        import_one("OpenHPS", args.openhps)
    if args.only != "openhps":
        import_one("Library", args.uji)
