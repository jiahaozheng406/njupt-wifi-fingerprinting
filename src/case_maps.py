"""Position-balanced first-frame risk and two corridor cases. Run after plots.py."""

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import plots as g
from plots import BLUE, INK, OCHRE, SLATE, TEAL, WINE, Palette, geom, grid, plt, read, save
from project import FIG, csvout


def make(out=FIG):
    g.OUT = out / "png"
    g.PDF = out / "pdf"
    g.SRC = out / "tables"
    for z in (g.OUT, g.PDF, g.SRC):
        z.mkdir(exist_ok=True, parents=True)
    p = read("HPS_predictions", dtype={"window": str})
    raw = p[(p.arm == "RealAE") & (p.window == "1")].sort_values("sample")
    a = raw.pivot(index=["true_x", "true_y"], columns="angle", values="error").reset_index()
    a["mean"] = a[[0, 90, 180, 270]].mean(axis=1)
    a["range"] = a[[0, 90, 180, 270]].max(axis=1) - a[[0, 90, 180, 270]].min(axis=1)
    a = a.sort_values("mean", ascending=False).reset_index(drop=True)
    a["rank"] = a.index + 1
    assert a.shape[0] == 30 and not a.isna().any().any()
    print(a.head(4).round(3).to_string(index=False), a.tail(1).round(3).to_string(index=False))
    print(
        "overall",
        a["mean"].mean(),
        a["mean"].median(),
        (a["mean"] > 3).sum(),
        a["range"].median(),
        a["range"].max(),
    )
    print("two spots", a[a.true_x.isin([31.3, 19.2])].round(3).to_string(index=False))
    f = plt.figure(figsize=(7.26, 4.86))
    ax = f.add_axes([0.072, 0.12, 0.637, 0.805])
    geom(ax, 0.55)
    ax.set(xlim=(-0.5, 47), ylim=(-0.3, 37.9), xlabel="x (m)", ylabel="y (m)")
    m = Palette.from_list("heat", ["#ffefb1", "#f9ab60", "#ed6948", "#b71f49", "#621430"])
    v = ax.scatter(
        a.true_x,
        a.true_y,
        s=126,
        c=a["mean"],
        cmap=m,
        edgecolors="#663328",
        lw=0.68,
        zorder=3,
        norm=Normalize(0, np.ceil(a["mean"].max())),
    )
    for i, r in a.head(5).iterrows():
        ax.text(
            r.true_x,
            r.true_y,
            str(i + 1),
            color="white" if r["mean"] > np.ceil(a["mean"].max()) * 0.43 else INK,
            fontweight="bold",
            ha="center",
            va="center",
            fontsize=8.2,
            zorder=4,
        )
    ax.set_xticks(range(0, 46, 5))
    ax.set_yticks(range(0, 36, 5))
    cb = f.colorbar(v, cax=f.add_axes([0.746, 0.21, 0.022, 0.65]))
    cb.ax.tick_params(labelsize=8.8)
    cb.ax.set_title("m", fontsize=9)
    ax.set_title("(a)  Mean error at each test position", pad=6, fontweight="bold")
    b = f.add_axes([0.854, 0.187, 0.127, 0.678])
    for i, r in a.head(5).iterrows():
        b.plot(
            [0, 1, 2, 3],
            r[[0, 90, 180, 270]].to_numpy(dtype=float),
            color=[WINE, OCHRE, TEAL, BLUE, SLATE][i],
            lw=1.12,
            marker=["o", "D", "^", "s", "v"][i],
            ms=3.65,
            label=str(i + 1),
            mec="white",
            mew=0.4,
        )
    b.set_ylabel("Error (m)", fontsize=9, labelpad=0.5)
    b.yaxis.set_label_position("right")
    b.set_ylabel("")
    b.set(xticks=[0, 1, 2, 3], xticklabels=["0", "90", "180", "270"], ylim=(0, raw.error.max() + 1))
    b.tick_params(labelsize=7.8)
    b.set_xlabel("Heading (°)", fontsize=9)
    grid(b)
    b.set_title("(b)  Heading", fontsize=9.3, pad=9, fontweight="bold")
    b.legend(loc="upper left", borderaxespad=0.22, handlelength=1.1, frameon=False, fontsize=7.5)
    save(
        f, "F19", "OpenHPS 首帧定位误差与朝向", "results/HPS_predictions.csv | data/OpenHPS/misc", a
    )
    q = p[
        (p.arm == "RealAE")
        & p["window"].isin(["2", "3"])
        & p["sample"].isin(["HPS-TE00102", "HPS-TE00050"])
    ].sort_values(["sample", "window"])
    print(
        q[
            ["sample", "window", "true_x", "true_y", "pred_x", "pred_y", "error", "span_s"]
        ].to_string(index=False)
    )
    f = plt.figure(figsize=(7.3, 3.68))
    ax = f.add_axes([0.075, 0.164, 0.902, 0.747])
    geom(ax, 0.55)
    ax.set(
        xlim=(14.9, 34.15),
        ylim=(0.7, 8.7),
        xticks=range(16, 35, 2),
        yticks=range(1, 9),
        xlabel="x (m)",
        ylabel="y (m)",
    )
    halo = [pe.withStroke(linewidth=2.5, foreground="white")]
    for no, col in [(50, TEAL), (102, WINE)]:
        r, t = q[q["sample"] == f"HPS-TE{no:05d}"].to_dict("records")
        p2 = (r["pred_x"], r["pred_y"])
        p3 = (t["pred_x"], t["pred_y"])
        truth = (r["true_x"], r["true_y"])
        ax.plot(
            [p3[0], truth[0]], [p3[1], truth[1]], color=col, ls=(0, (3, 2)), lw=1.25, zorder=1.5
        )
        ax.annotate(
            "",
            p3,
            p2,
            arrowprops=dict(
                arrowstyle="-|>", lw=1.7, color=col, shrinkA=3, shrinkB=5, mutation_scale=11
            ),
        )
        ax.scatter(*p2, marker="o", s=52, fc="white", ec=col, lw=1.5, zorder=5)
        ax.scatter(*p3, marker="D", s=46, fc=col, ec="white", lw=0.9, zorder=5)
        ax.scatter(*truth, marker="P", s=110, fc=INK, ec="white", lw=0.84, zorder=6)
        ax.annotate(
            f"Query {no}",
            truth,
            xytext=(1, -16) if no == 50 else (0, 9),
            textcoords="offset points",
            ha="center",
            color=col,
            fontweight="bold",
            fontsize=10,
            path_effects=halo,
        )
        if no == 102:
            ax.text(
                24.35,
                6.92,
                "13.001 → 4.169 m",
                fontsize=10.5,
                color=col,
                ha="center",
                path_effects=halo,
            )
        else:
            ax.text(
                16.89,
                4.68,
                "1.659 → 4.290 m",
                fontsize=10.5,
                color=col,
                ha="center",
                path_effects=halo,
            )
    items = [
        Line2D([], [], color=INK, ls="", marker=m, ms=6, markerfacecolor=fc, label=lab)
        for m, fc, lab in [
            ("o", "white", "Frame 2"),
            ("D", INK, "Frame 3"),
            ("P", INK, "Ground truth"),
        ]
    ]
    items.extend([Line2D([], [], color=INK, lw=1.2, ls="--", label="Residual at frame 3")])
    f.legend(
        handles=items,
        loc="upper center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.52, 1),
        fontsize=9.8,
        columnspacing=1.65,
    )
    save(
        f,
        "F20",
        "两条静止查询的估计位移和第三帧残差",
        "results/HPS_predictions.csv | data/OpenHPS/misc",
        q,
    )
    existing = read("index", FIG)
    new = pd.DataFrame(g.plots, columns=["id", "topic", "source"])
    csvout(pd.concat([existing[~existing.id.isin(new.id)], new]), FIG / "index.csv")


if __name__ == "__main__":
    make()
