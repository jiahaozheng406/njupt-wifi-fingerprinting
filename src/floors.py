"""Projected UJI library floors. Vertices are local coordinates, vertical offsets are schematic."""

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon

from plots import (
    INK,
    SLATE,
    SRC,
    TEAL,
    WINE,
    grid,
    mpl,
    panel,
    plots,
    plt,
    read,
    save,
)
from project import FIG, csvout, digest, note
from shelf_map import boundaries


def draw():
    x = read("map_predictions", dtype={"window": str})
    a = x[(x.arm == "RealAE") & (x.window == "1") & (x.device == "S3")].copy()
    a["section"] = np.select([a.month <= 7, a.month >= 20], ["early", "late"], default="middle")
    b = (
        a[a.section != "middle"]
        .groupby(["floor", "point", "true_x", "true_y", "section"], as_index=False)
        .agg(error=("error", "mean"), vis=("known", "mean"), n=("error", "size"))
    )
    c = b.pivot(
        index=["floor", "point", "true_x", "true_y"], columns="section", values="error"
    ).reset_index()
    c["late_minus_early"] = c.late - c.early
    f = plt.figure(figsize=(7.15, 4.05))
    ax = f.add_axes([0.014, 0.025, 0.456, 0.945])
    ax.set_aspect("equal")
    ax.axis("off")
    cm = LinearSegmentedColormap.from_list(
        "fade", ["#16666E", "#63BFA8", "#FDFCDA", "#F58D53", "#B71F49"]
    )
    lim = np.ceil(np.abs(c.late_minus_early).max() * 2) / 2
    n = TwoSlopeNorm(0, -lim, lim)

    def lift(pts, z, h=0):
        u, v = np.asarray(pts).T
        return np.column_stack(
            [0.92 * (u - 8.5) - 0.68 * (v - 23), 0.37 * (u - 8.5) + 0.44 * (v - 23) + z + h]
        )

    def slab(x1, y1, x2, y2, z, h, clrs, edge, width):
        v = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
        u = lift(v, z)
        w = lift(v, z, h)
        for j, (s, e) in enumerate([(3, 0), (0, 1)]):
            ax.add_patch(
                Polygon([u[s], u[e], w[e], w[s]], closed=True, fc=clrs[j], ec=edge, lw=width)
            )
        ax.add_patch(Polygon(w, closed=True, fc=clrs[2], ec=edge, lw=width))

    low, high = boundaries()
    for pt in [[2.2, 14.82], [14.8, 30.98]]:
        t = lift([pt, pt], np.array([0, 13.55]))
        ax.plot(*t.T, lw=0.7, color="#A79C89", dashes=(2, 3), zorder=0)
    for k, fl in enumerate([3, 5]):
        z = k * 13.55
        slab(
            2.2,
            14.82,
            14.8,
            30.98,
            z - 0.36,
            0.36,
            ["#C7B8A8", "#E7DACD", "#FAF9F5"],
            "#8F8274",
            0.55,
        )
        for p, q in zip(low[::-1], high[::-1]):
            slab(*p, *q, z, 0.36, ["#D1B79E", "#E6CFB7", "#EFE4D4"], "#A28469", 0.35)
        v = c[c.floor == fl]
        projected = lift(v[["true_x", "true_y"]], z, 0.14)
        ax.scatter(
            *projected.T,
            c=v.late_minus_early,
            cmap=cm,
            norm=n,
            ec="#3B211D",
            s=12.5,
            lw=0.32,
            zorder=4,
        )
        ax.text(
            -11.6, z + 4.45, "F" + str(fl), fontsize=10.2, fontweight="bold", ha="left", color=INK
        )
    ax.set(xlim=(-11.8, 11.8), ylim=(-7.1, 20.6))
    k = f.add_axes([0.555, 0.255, 0.415, 0.625])
    for fl, col, m in [(3, WINE, "o"), (5, TEAL, "^")]:
        v = c[c.floor == fl]
        k.scatter(
            v.early,
            v.late,
            fc="white",
            ec=col,
            marker=m,
            lw=0.82,
            alpha=0.84,
            label="Floor " + str(fl),
            s=15,
        )
    lim2 = np.ceil(max(c.early.max(), c.late.max()))
    k.plot([0, lim2], [0, lim2], "--", lw=0.95, color=SLATE)
    k.set(xlim=(0, lim2), ylim=(0, lim2), xlabel="Months 2–7 (m)", ylabel="Months 20–25 (m)")
    k.legend(loc="lower right", frameon=False, fontsize=8.4)
    panel(k, "b", "Same-position error")
    grid(k)
    ax.set_title("(a)  Late − early", fontweight="bold", fontsize=10.4, y=0.975, pad=1)
    cb = f.colorbar(
        mpl.cm.ScalarMappable(cmap=cm, norm=n),
        cax=f.add_axes([0.555, 0.103, 0.415, 0.025]),
        orientation="horizontal",
    )
    cb.set_ticks(np.linspace(-lim, lim, 5))
    cb.set_label("Change in mean error (m)", labelpad=1.8)
    cb.ax.tick_params(labelsize=8.5)
    print(c.groupby("floor").late_minus_early.agg(["count", "min", "max", "mean"]))
    print((c.late_minus_early > 0).groupby(c.floor).sum())
    f.savefig(
        SRC / "shelves.png",
        bbox_inches=mpl.transforms.Bbox.from_extents(0.01, 0.025, 3.41, 3.82),
        dpi=375,
        facecolor="white",
    )
    save(
        f,
        "F18",
        "两层书架及相同位置的首帧误差变化",
        "results/map_predictions.csv · data/Library/shelves.csv",
        c,
    )
    d = read("index", FIG)
    s = pd.DataFrame(plots, columns=["id", "topic", "source"])
    csvout(pd.concat([d[~d.id.isin(s.id)], s]), FIG / "index.csv")
    note("spatial_map", points=len(c), source=digest(__file__))


if __name__ == "__main__":
    draw()
