"""Rebuild fingerprints from unmodified scans, without using test labels as model features."""

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from project import PLAN, PRE, RAW, csvout, digest, note


def record(
    prefixes,
    truth,
    sample,
    point,
    src,
    start,
    end,
    orient,
    device,
    month,
    campaign,
    part,
    count,
    times,
    first,
    last,
):
    return dict(
        sample=sample,
        point=point,
        true_x=truth[0],
        true_y=truth[1],
        source=src,
        first_line=start,
        last_line=end,
        angle=orient,
        device=device,
        month=month,
        campaign=campaign,
        part=part,
        scans=count,
        time_start=first,
        time_end=last,
        span_s=times[-1],
        **{f"t{i + 1}_s": v for i, v in enumerate(times[:4])},
        **{
            f"ap{k}": int(np.isfinite(prefixes[j]).sum())
            for j, k in enumerate(["1", "2", "3", "4", "Full"])
        },
    )


def build(x):
    keep = np.isfinite(x)
    sums = np.cumsum(np.where(keep, x, 0), 0, dtype=np.float64)
    n = np.cumsum(keep, 0)
    allmean = np.divide(sums, n, where=n > 0, out=np.full_like(sums, np.nan))
    return allmean[[0, 1, 2, 3, -1]].astype(np.float32)


def finalize(site, part, matrix, y, columns, metadata):
    md = pd.DataFrame(metadata)
    assert not md["sample"].duplicated().any()
    if site == "HPS" and part == "train":
        cv = GroupKFold(5, shuffle=True, random_state=20261223)
        for k, (_, val) in enumerate(cv.split(md, groups=md.point)):
            md.loc[val, "fold"] = k
        md["fold"] = md.fold.astype(int)
        assert md.groupby("point").fold.nunique().max() == 1
    elif site == "LIB" and part == "train":
        md["fold"] = (md.campaign >= 10).astype(int)
    else:
        md["fold"] = -1
    arr = np.asarray(matrix, dtype=np.float32)
    assert np.all(~np.isfinite(arr[:, :4]) | np.isfinite(arr[:, 4:5]))
    np.savez_compressed(
        PRE / f"{site}_{part}.npz",
        x=arr,
        y=np.asarray(y, dtype=float),
        features=np.array(columns, dtype=str),
    )
    csvout(md, PRE / f"{site}_{part}.csv")
    note(
        "rebuild",
        site=site,
        part=part,
        sets=len(md),
        scans=int(md.scans.sum()),
        channels=arr.shape[-1],
        zero_first=int((md.ap1 == 0).sum()),
    )
    return md


def hps():
    develop = set()
    for part, s in [("train", "TR"), ("test", "TE")]:
        sub = RAW / "OpenHPS" / part
        raw = pd.read_csv(sub / "raw/wlan_fingerprints.csv")
        raw["line"] = np.arange(len(raw)) + 2
        agg = pd.read_csv(sub / "aggregated/wlan_fingerprints.csv")
        if part == "train":
            cols = sorted(k for k in agg if k.startswith("WAP"))
        data = []
        labels = []
        rows = []
        links = []
        grouped = raw.groupby(["X", "Y", "ORIENTATION"])
        for i, r in agg.iterrows():
            key = (r.X, r.Y, r.ORIENTATION)
            subframe = grouped.get_group(key).sort_values(["TIMESTAMP", "line"])
            x = subframe.reindex(columns=cols).to_numpy(float)
            x[x == 100] = np.nan
            a = build(x)
            data.append(a)
            labels.append(key[:2])
            stamp = subframe.TIMESTAMP.to_numpy()
            times = (stamp - stamp[0]) / 1000
            sid = f"HPS-{s}{i + 1:05d}"
            for j, (line, t) in enumerate(zip(subframe.line, stamp)):
                links.append(dict(sample=sid, rank=j + 1, raw_line=line, utc_ms=t))
            point = f"{r.X:.6f}_{r.Y:.6f}"
            rows.append(
                record(
                    a,
                    key[:2],
                    sid,
                    point,
                    part + "/raw/wlan_fingerprints.csv",
                    int(subframe.line.min()),
                    int(subframe.line.max()),
                    int(key[-1]),
                    "OnePlus5T",
                    0,
                    0,
                    part,
                    len(x),
                    times,
                    stamp[0],
                    stamp[-1],
                )
            )
        ref = agg.reindex(columns=cols).to_numpy(float)
        ref[ref == 100] = np.nan
        assert np.allclose(ref, np.stack(data)[:, -1], equal_nan=True, atol=0.0001)
        csvout(links, PRE / f"HPS_{part}_link.csv")
        m = finalize("HPS", part, data, labels, cols, rows)
        if part == "train":
            develop = set(m.point)
        else:
            assert not set(m.point) & develop


def lib():
    rollovers = []
    for part in ["train", "test"]:
        data = []
        labels = []
        rows = []
        for f in sorted(
            (RAW / "Library").glob("*/" + ("trn" if part == "train" else "tst") + "*rss.csv")
        ):
            month = int(f.parent.name)
            num = int(f.name[3:5])

            def read(s):
                return f.with_name(f.name.replace("rss", s))

            x = pd.read_csv(f, header=None, dtype=np.float32).to_numpy().reshape(-1, 6, 620)
            x[x == 100] = np.nan
            xy = np.loadtxt(read("crd"), delimiter=",").reshape(-1, 6, 3)
            idv = np.loadtxt(read("ids"), dtype=str).reshape(-1, 6)
            ts = np.loadtxt(read("tms"), dtype=str).reshape(-1, 6)
            assert np.all(xy == xy[:, :1])
            for j, batch in enumerate(x):
                ids = idv[j]
                assert len(set(v[:-2] for v in ids)) == 1
                stamps = []
                for h, t in enumerate(ts[j]):
                    assert len(t) == 17 and int(t[12:14]) <= 60
                    stamp = dt.datetime.strptime(t[:12], "%Y%m%d%H%M") + dt.timedelta(
                        milliseconds=int(t[12:])
                    )
                    if t[12:14] == "60":
                        rollovers.append(
                            dict(
                                source=read("tms").relative_to(RAW).as_posix(),
                                line=j * 6 + h + 1,
                                original=str(t),
                                effective=stamp.isoformat(),
                            )
                        )
                    stamps.append(stamp)
                times = [(t - stamps[0]).total_seconds() for t in stamps]
                assert min(np.diff(times)) >= 0
                u, v, z = xy[j, 0]
                key = f"{u:.6f}_{v:.6f}_{int(z)}"
                mat = build(batch)
                labels.append([u, v])
                data.append(mat)
                rows.append(
                    record(
                        mat,
                        [u, v],
                        "LIB-" + ids[0][:-2],
                        key,
                        f.relative_to(RAW / "Library").as_posix(),
                        j * 6 + 1,
                        j * 6 + 6,
                        -1,
                        "A5" if num >= 6 and part == "test" else "S3",
                        month,
                        num,
                        part,
                        6,
                        times,
                        ts[j, 0],
                        ts[j, -1],
                    )
                )
        finalize("LIB", part, data, labels, [f"AP_{k + 1:03d}" for k in range(620)], rows)
    csvout(rollovers, PRE / "time_rollover.csv")
    note("minute_rollover", count=len(rollovers))


def main():
    note("prepare_start", code=digest(__file__), config=digest(PLAN))
    hps()
    lib()
    note("prepare_complete")


if __name__ == "__main__":
    main()
