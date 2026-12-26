"""Map consistency follow-up, held fixed across models. Error labels enter scoring only.
The common 2-D bookshelves are distributed in UJI_LIB_DB_v2/shelves/shelves.csv.
"""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from actions import interval
from plots import (
    BLUE,
    INK,
    MINT,
    SLATE,
    TEAL,
    WINE,
    grid,
    mpl,
    panel,
    plots,
    read,
    save,
    sheet,
)
from project import FIG, PRE, RAW, RES, csvout, digest, metric, note

CLEARANCE = 0.01


def boundaries():
    df = read("shelves", RAW / "Library")
    g = df.groupby("number")[["x", "y"]]
    assert len(g) == 27 and (g.size() == 4).all() and (g.nunique() == 2).all().all()
    return g.min().to_numpy(), g.max().to_numpy()


def lookup(x):
    low, high = boundaries()
    hit = ((x[:, None] >= low) & (x[:, None] <= high)).all(2)
    assert hit.sum(1).max() <= 1
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def project_out(x):
    """Snap to the closest face plus fixed 1 cm, ties L, R, bottom, top."""
    before = lookup(x)
    y = x.copy()
    ok = before > 0
    if ok.any():
        low, high = boundaries()
        k = before[ok] - 1
        a, b = x[ok] - low[k], high[k] - x[ok]
        offsets = np.column_stack([a[:, 0], b[:, 0], a[:, 1], b[:, 1]])
        face = offsets.argmin(1)
        delta = offsets.min(1) + CLEARANCE
        y[np.where(ok)[0], face // 2] += delta * np.where(face % 2 == 0, -1, 1)
    assert not lookup(y).any()
    return y, before


def estimate():
    src = RES / "LIB_predictions.csv"
    points = read("LIB_test", PRE).set_index("sample").point
    labels = read("LIB_test", PRE)[["true_x", "true_y"]].to_numpy()
    assert not lookup(labels).any()
    x = pd.read_csv(src, dtype={"window": str})
    x = x.loc[x.arm.isin(["RealAE", "PermAE", "WKNN"]) & x.window.isin(["1", "Full"])].copy()
    x["point"] = x["sample"].map(points)
    x["floor"] = x.point.str.rsplit("_", n=1).str[-1].astype(int)
    y, b = project_out(x[["pred_x", "pred_y"]].to_numpy())
    x["map_x"], x["map_y"] = y.T
    x["shelf"] = b
    x["after"] = np.linalg.norm(y - x[["true_x", "true_y"]].to_numpy(), axis=1)
    x["gain"] = np.where(b > 0, x.error - x.after, 0)
    rows = []
    for (device, arm, window), q in x.groupby(["device", "arm", "window"]):
        ii = q.shelf > 0
        sm = q.error <= 2
        results = interval(q.gain, q.month if device == "S3" else q.point)
        row = dict(
            device=device,
            arm=arm,
            window=window,
            inside=int(ii.sum()),
            rate=ii.mean(),
            under2=int(sm.sum()),
            inside_under2=int((ii & sm).sum()),
            under2_rate=(ii & sm).sum() / max(1, sm.sum()),
            **{("old_" + k): v for k, v in metric(q.error).items() if k != "n"},
            **{("new_" + k): v for k, v in metric(q.after).items() if k != "n"},
            **results,
        )
        rows.append(row)
    csvout(x, RES / "map_predictions.csv")
    csvout(rows, RES / "map_metrics.csv")
    print(
        pd.DataFrame(rows)[
            [
                "device",
                "arm",
                "window",
                "inside",
                "rate",
                "old_mean",
                "new_mean",
                "gain",
                "low",
                "high",
                "wins",
                "losses",
                "under2",
                "inside_under2",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
    return x


def shelvemap(a, alpha=1):
    low, high = boundaries()
    for i, (p, q) in enumerate(zip(low, high)):
        a.add_patch(
            Rectangle(
                p,
                *(q - p),
                facecolor="#F1EAE0",
                edgecolor="#967F6D",
                lw=0.56,
                zorder=-5,
                alpha=alpha,
            )
        )
    a.set_aspect("equal")


def spatial(x):
    data = x[(x.device == "S3") & (x.window == "1") & (x.arm == "RealAE")].copy()
    data["inside"] = 100 * (data.shelf > 0)
    a = data.groupby(["floor", "point", "true_x", "true_y"], as_index=False).agg(
        rate=("inside", "mean"), avg=("error", "mean"), n=("sample", "size")
    )
    f, axes = sheet(7.15, 3.21, 3, [1.0, 1.0, 1.15])
    cm = LinearSegmentedColormap.from_list(
        "amber", ["#FFFAE6", "#FCD78B", "#F79852", "#E35549", "#B71F49", "#730D38"]
    )
    vmax = int(np.ceil(a.rate.max() / 10) * 10)
    for i, fl in enumerate([3, 5]):
        ax = axes[0, i]
        shelvemap(ax)
        u = a[a.floor == fl]
        s = ax.scatter(
            u.true_x,
            u.true_y,
            c=u.rate,
            s=16,
            edgecolor="#5A4636",
            linewidth=0.32,
            vmin=0,
            vmax=vmax,
            cmap=cm,
            zorder=2,
        )
        ax.set(
            xlim=(2.2, 14.9),
            ylim=(14.9, 31),
            xticks=[3, 6, 9, 12],
            yticks=[16, 19, 22, 25, 28, 31],
            xlabel="x (m)",
            ylabel="y (m)" if not i else "",
        )
        if i:
            ax.tick_params(labelleft=False)
        panel(ax, "ab"[i], "Floor " + str(fl))
    cb = f.colorbar(
        s,
        ax=list(axes[0, :2]),
        orientation="horizontal",
        aspect=31,
        fraction=0.075,
        shrink=0.9,
        pad=0.05,
    )
    cb.set_label("Inside shelves (%)", labelpad=1)
    k = axes[0, 2]
    for arm, col, mk, n in [
        ("RealAE", WINE, "o", "True-DAE"),
        ("PermAE", TEAL, "s", "Perm-DAE"),
        ("WKNN", BLUE, "^", "WKNN"),
    ]:
        h = x[(x.device == "S3") & (x.window == "1") & (x.arm == arm)].copy()
        h["inside"] = 100 * (h.shelf > 0)
        p = h.groupby("month").inside.mean()
        k.plot(
            p.index,
            p,
            marker=mk,
            ms=3,
            mfc="white",
            lw=1,
            ls="--" if arm == "PermAE" else "-",
            color=col,
            label=n,
        )
    k.set(
        xticks=[2, 7, 13, 19, 25],
        xlim=(1.4, 25.6),
        xlabel="Month",
        ylabel="Inside shelves (%)",
        ylim=(0, 52),
    )
    panel(k, "c", "First scan")
    grid(k, "y")
    k.legend(loc="lower right", frameon=False, fontsize=8.25)
    save(
        f,
        "F16",
        "图书馆各实测位置的预测落入书架比例，分楼层与月份",
        "data/Library/shelves.csv · results/map_predictions.csv",
        a,
    )
    print(data.groupby("floor").inside.agg(["size", "mean", "max"]))
    print(data.groupby("month").inside.mean().agg(["min", "max"]))
    c = data[data.shelf > 0].sort_values(["gain", "sample"])
    cases = c.iloc[[-1, 0]].drop(columns="inside").copy()
    csvout(cases, RES / "map_examples.csv")
    print(
        cases[
            ["sample", "floor", "pred_x", "pred_y", "map_x", "map_y", "error", "after", "gain"]
        ].to_string(index=False)
    )
    f, axes = sheet(7.2, 2.85, 3, [1, 1, 1.04])
    for i, (_, r) in enumerate(cases.iterrows()):
        ax = axes[0, i]
        shelvemap(ax)
        t = np.array([r.true_x, r.true_y])
        y = np.array([r.pred_x, r.pred_y])
        z = np.array([r.map_x, r.map_y])
        center = (np.minimum(t, np.minimum(y, z)) + np.maximum(t, np.maximum(y, z))) / 2
        m = max(1.18, np.abs(np.array([t, y, z]) - center).max() + 0.33)
        ax.set(
            xlim=center[0] + m * np.array([-1, 1]),
            ylim=center[1] + m * np.array([-1, 1]),
            xlabel="x (m)",
            ylabel="y (m)" if not i else "",
        )
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        ax.plot([y[0], t[0]], [y[1], t[1]], color=SLATE, lw=0.95, ls="--")
        ax.scatter(*t, marker="+", s=62, color=INK, linewidth=1.5, zorder=6)
        ax.scatter(*y, marker="o", s=32, facecolor=WINE, edgecolor="white", lw=0.6, zorder=6)
        ax.annotate(
            "",
            xy=z,
            xytext=y,
            arrowprops=dict(
                arrowstyle="-|>", lw=1.15, color=TEAL, mutation_scale=10, shrinkA=1.8, shrinkB=2.7
            ),
        )
        ax.scatter(*z, marker="D", s=25, facecolor=TEAL, ec="white", linewidth=0.6, zorder=6)
        panel(ax, "ab"[i], str(r["sample"]))
    ax = axes[0, 2]
    bins = np.linspace(-0.47, 0.47, 31)
    ax.hist(c.gain[c.gain >= 0], bins=bins, color=MINT, ec=INK, lw=0.47)
    ax.hist(c.gain[c.gain < 0], bins=bins, color="#F49B80", ec=INK, lw=0.47)
    ax.axvline(0, color=SLATE, lw=0.9)
    ax.set(
        xlim=(-0.49, 0.49),
        xticks=[-0.4, -0.2, 0, 0.2, 0.4],
        xlabel="Error reduction (m)",
        ylabel="Predictions",
    )
    ax.tick_params(labelsize=8)
    panel(ax, "c", "Shelf hits")
    save(
        f,
        "F17",
        "最近边界校正的最大改善与最大退化案例",
        "results/map_examples.csv · results/map_predictions.csv",
        cases,
    )


def main():
    note(
        "map_start",
        source=digest(__file__),
        geometry=digest(RAW / "Library/shelves.csv"),
        offset_m=CLEARANCE,
    )
    x = estimate()
    spatial(x)
    d = read("index", FIG)
    csvout(
        pd.concat(
            [d[~d.id.isin(["F16", "F17"])], pd.DataFrame(plots, columns=["id", "topic", "source"])]
        ),
        FIG / "index.csv",
    )
    note("map_end", rows=len(x), source_count=x["sample"].nunique())


if __name__ == "__main__":
    main()
