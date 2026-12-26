"""Draw figures from experiment output. No synthetic curves, no reconstructed screenshots."""

import matplotlib
import numpy as np
import pandas as pd

from project import FIG, LOG, PRE, RAW, RES, csvout, getsite

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as Palette
from matplotlib.font_manager import fontManager
from PIL import Image

mpl.rcParams.update(
    {
        "font.family": [
            name
            for name in ["Times New Roman", "SimSun", "DejaVu Serif"]
            if name in {i.name for i in fontManager.ttflist}
        ],
        "font.size": 9.6,
        "font.weight": "normal",
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "axes.linewidth": 0.78,
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.6,
        "legend.framealpha": 1,
        "legend.edgecolor": "0.6",
        "legend.fancybox": False,
        "legend.borderpad": 0.25,
        "legend.handletextpad": 0.42,
        "legend.columnspacing": 1.12,
        "legend.handlelength": 2.05,
        "legend.labelspacing": 0.35,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.pad": 3.9,
        "ytick.major.pad": 3.5,
        "grid.linewidth": 0.42,
        "grid.color": "#CFCAC4",
        "grid.linestyle": (0, (3, 2)),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.markersize": 4.25,
        "lines.linewidth": 1.3,
        "hatch.linewidth": 0.45,
        "savefig.facecolor": "white",
        "axes.axisbelow": True,
        "axes.labelpad": 2,
    }
)
WINE = "#B71F49"
CORAL = "#E35549"
AMBER = "#F58D53"
OCHRE = "#CA6B27"
PEACH = "#F9AB60"
SUN = "#FDC676"
PALE = "#FFF1B5"
MINT = "#67C2A5"
TEAL = "#197A7B"
PINE = "#316966"
SKY = "#4BA3B0"
INDIGO = "#262262"
BLUE = "#4A6AAE"
INK = "#272522"
SLATE = "#6B665F"
LIME = "#ABD6A3"
COL = {
    "RealAE": WINE,
    "Real": CORAL,
    "PermAE": TEAL,
    "Plain": SLATE,
    "Perm": OCHRE,
    "Pair": INDIGO,
    "Shift": "#A55524",
    "WKNN": BLUE,
}
NAME = {
    "RealAE": "True-DAE",
    "Real": "True-MLP",
    "PermAE": "Perm-DAE",
    "Plain": "MLP",
    "Perm": "Perm-MLP",
    "Pair": "Pair",
    "Shift": "Shift",
    "WKNN": "WKNN",
}
OUT = FIG / "png"
PDF = FIG / "pdf"
SRC = FIG / "tables"
for p in (OUT, PDF, SRC):
    p.mkdir(exist_ok=True)
plots = []


def sheet(w=7, h=2.55, n=2, rat=None, rows=1):
    return plt.subplots(
        rows,
        n,
        figsize=(w, h),
        squeeze=False,
        gridspec_kw={"width_ratios": rat} if rat else {},
        layout="constrained",
    )


def panel(a, code, t):
    a.set_title("(" + code + ")  " + t, fontweight="bold", fontsize=10.4, pad=5)


def grid(a, axis="both"):
    a.grid(True, axis=axis)
    for k in a.spines.values():
        k.set_linewidth(0.75)
        k.set_color(INK)


def save(f, n, t, source, df=None):
    if f.get_layout_engine():
        f.get_layout_engine().set(w_pad=0.046, h_pad=0.045, wspace=0.048, hspace=0.055)
    f.savefig(OUT / (n + ".png"), dpi=375)
    f.savefig(
        PDF / (n + ".pdf"),
        dpi=300,
        metadata=dict(Title=t, Creator="Wi-Fi Fingerprinting", CreationDate=None),
    )
    if df is not None:
        csvout(df, SRC / (n + ".csv"))
    plots.append([n, t, source])
    plt.close(f)


def read(n, root=RES, **opts):
    return pd.read_csv(root / (n + ".csv"), **opts)


def geom(a, alpha=0.44):
    p = RAW / "OpenHPS/misc"
    im = np.asarray(Image.open(p / "floorplan_medium.png").convert("RGBA"))
    # Local scale is obtained from the source axes ticks and image bounds in datapoints.svg.
    assert "matrix(0.060413 0 0 0.06029 25.409688 -0.8408)" in (p / "datapoints.svg").read_text(
        "utf8"
    )
    dx = (76.431743 - 25.409688) / 10
    y = (190.1592 + 0.8408) / dx
    a.imshow(
        im,
        extent=(0, 3923 * 0.060413 / dx, y - 3168 * 0.06029 / dx, y),
        origin="upper",
        alpha=alpha,
        aspect="equal",
        interpolation="lanczos",
        zorder=-5,
    )


def first():
    d = read("HPS_train", PRE)
    q = read("HPS_test", PRE)
    f, r = sheet(7.16, 2.64, 3, [1.37, 1, 1.08])
    a, b, c = r[0]
    geom(a)
    for u, t, color, m in [(d, "Train", TEAL, "o"), (q, "Test", WINE, "^")]:
        v = u.drop_duplicates("point")
        a.scatter(
            v.true_x,
            v.true_y,
            marker=m,
            s=12 if m == "o" else 19,
            c=color,
            edgecolor="white",
            lw=0.38,
            zorder=3,
            label=t + " (" + str(len(v)) + ")",
        )
    a.set(
        xlim=(-0.5, 47),
        ylim=(-0.6, 37.8),
        xticks=[0, 10, 20, 30, 40],
        yticks=[0, 10, 20, 30],
        xlabel="x (m)",
        ylabel="y (m)",
    )
    a.legend(loc="lower left", fontsize=7.7, markerscale=1.23, borderaxespad=0.44, handlelength=0.9)
    panel(a, "a", "OpenHPS")
    x = np.arange(5)
    for j, (v, clr, lbl, hatch) in enumerate(
        [(d, PEACH, "Train", "//"), (q, "#A2DACA", "Test", "..")]
    ):
        t = v[[f"ap{k}" for k in (1, 2, 3, 4, "Full")]].to_numpy()
        b.bar(
            x + (j - 0.5) * 0.37,
            t.mean(0),
            0.34,
            yerr=t.std(0, ddof=1),
            color=clr,
            lw=0.65,
            ec=INK,
            hatch=hatch,
            label=lbl,
            error_kw=dict(elinewidth=0.72, capthick=0.75, capsize=1.6),
        )
    b.set(
        xticks=x,
        xticklabels=["1", "2", "3", "4", "All"],
        ylabel="Visible APs",
        xlabel="Scan count",
        ylim=(0, 105),
        yticks=np.arange(0, 101, 20),
    )
    grid(b, "y")
    b.legend(loc="upper left", ncol=2, fontsize=7.8, handlelength=1.05)
    panel(b, "b", "AP coverage")
    t = q[["t2_s", "t3_s", "t4_s", "span_s"]].to_numpy()
    bp = c.boxplot(
        t,
        patch_artist=True,
        showfliers=True,
        widths=0.57,
        flierprops=dict(ms=2, markeredgewidth=0.45),
        medianprops=dict(color=INK, lw=1.1),
        whiskerprops=dict(lw=0.72),
    )
    for o, clr in zip(bp["boxes"], [SUN, PEACH, "#F4A087", MINT]):
        o.set_facecolor(clr)
        o.set_linewidth(0.68)
    c.set(
        xticks=range(1, 5),
        xticklabels=["2", "3", "4", "All"],
        ylabel="Elapsed time (s)",
        xlabel="Scan count",
        ylim=(-0.7, 26),
    )
    grid(c, "y")
    panel(c, "c", "Time span")
    save(
        f,
        "F01",
        "参考点、可见接入点与测量时长",
        "prepared/HPS_{train,test}.csv | data/OpenHPS/misc",
        pd.concat([d, q]),
    )


def curves():
    h = read("history", LOG)
    h = h[h.split != "full"]
    h = h[h.arm == "RealAE"]
    ss = read("selection", LOG)
    f, r = sheet(7.1, 2.38, 3, [1, 1, 1.06])
    for j, (site, title) in enumerate([("HPS", "OpenHPS"), ("LIB", "UJI Library")]):
        a = r[0, j]
        v = h[h.site == site]
        g = v.groupby("epoch")
        for key, co, ls, lab in [
            ("train_eval_loss", TEAL, "--", "Train"),
            ("val_loss", WINE, "-", "Validation"),
        ]:
            u = g[key].mean()
            sd = g[key].std()
            a.fill_between(u.index, np.maximum(u - sd, 0.0001), u + sd, color=co, alpha=0.13, lw=0)
            a.semilogy(u.index, u, ls, color=co, label=lab)
        count = int(ss[(ss.site == site) & (ss.arm == "RealAE")].epoch.iloc[0])
        a.axvline(count, ls=":", color=INK, lw=0.9)
        a.text(
            count - 2, 0.83, str(count), fontsize=9, ha="right", transform=a.get_xaxis_transform()
        )
        a.set(
            xlim=(0, 85),
            xticks=[0, 20, 40, 60, 80],
            xlabel="Epoch",
            ylabel="Smooth L1 loss" if not j else None,
        )
        grid(a)
        a.legend(loc="upper center", bbox_to_anchor=(0.48, 0.98), fontsize=7.8)
        panel(a, "ab"[j], title)
    a = r[0, 2]
    for key, co, ls, lab in [
        ("val_m1", WINE, "-", "1 scan"),
        ("val_m2", OCHRE, "--", "2 scans"),
        ("val_m4", TEAL, ":", "4 scans"),
    ]:
        z = h[h.site == "HPS"].groupby("epoch")[key].mean()
        a.plot(z.index, z, ls, color=co, label=lab, lw=1.45)
    a.set(xlim=(0, 84), xticks=[0, 20, 40, 60, 80], xlabel="Epoch", ylabel="Error (m)")
    a.legend(loc="upper right", fontsize=7.8)
    grid(a)
    panel(a, "c", "Held-out positions")
    save(f, "F02", "坐标损失与分窗验证误差", "logs/history.csv · logs/selection.csv", h)


def ecdf():
    f, r = sheet(7.1, 2.38, 3)
    frames = []
    for j, (site, dev, lim) in enumerate(
        [("HPS", "OnePlus5T", 14), ("LIB", "S3", 12), ("LIB", "A5", 12)]
    ):
        df = read(
            site + "_predictions",
            dtype={"window": str},
            usecols=["sample", "arm", "window", "device", "error"],
        )
        df = df[(df.window == "1") & (df.device == dev)]
        a = r[0, j]
        for k, ls in [("PermAE", "--"), ("RealAE", "-"), ("WKNN", ":")]:
            v = np.sort(df[df.arm == k].error.to_numpy())
            a.step(
                np.r_[0, v],
                np.arange(len(v) + 1) / len(v),
                where="post",
                color=COL[k],
                lw=1.15 if k != "WKNN" else 1.5,
                ls=ls,
                label=NAME[k],
            )
        a.set(
            xlim=(0, lim),
            ylim=(0, 1.03),
            xticks=np.arange(0, lim + 0.01, 3),
            yticks=np.linspace(0, 1, 6),
            xlabel="Error (m)",
            ylabel="CDF" if j == 0 else None,
        )
        grid(a)
        panel(a, "abc"[j], ["OpenHPS", "Library · S3", "Library · A5"][j])
        pair = df.pivot(index="sample", columns="arm", values="error")
        n = (pair.RealAE < pair.PermAE).sum()
        rate = n / len(pair)
        inset = a.inset_axes([0.59, 0.41, 0.37, 0.37])
        inset.pie(
            [rate, 1 - rate],
            colors=[WINE, "#F9CA9D"],
            startangle=90,
            counterclock=False,
            wedgeprops=dict(width=0.38, linewidth=0.5, edgecolor="white"),
        )
        inset.text(0, 0, f"{rate:.0%}", ha="center", va="center", fontsize=8.1, fontweight="bold")
        a.legend(
            loc="lower right", fontsize=7.2, labelspacing=0.18, frameon=False, borderaxespad=0.21
        )
        frames.append(df[df.arm.isin(["PermAE", "RealAE", "WKNN"])])
    save(
        f,
        "F03",
        "单帧定位误差分布与成对胜率",
        "results/HPS_predictions.csv · LIB_predictions.csv",
        pd.concat(frames),
    )


def budgets():
    f, r = sheet(7.1, 2.53, 3, [1, 1, 1.05])
    xx = np.arange(5)
    frames = []
    for j, (site, scope) in enumerate([("HPS", "HPS"), ("LIB", "S3")]):
        v = read(site + "_metrics", dtype={"window": str})
        v = v[(v.scope == scope) & (v.window != "Stop")]
        frames.append(v)
        a = r[0, j]
        for key, mk, ls in [
            ("Plain", "^", ":"),
            ("PermAE", "s", "--"),
            ("RealAE", "o", "-"),
            ("WKNN", "D", "-."),
        ]:
            y = v[v.arm == key].set_index("window").loc[["1", "2", "3", "4", "Full"], "mean"]
            a.plot(xx, y, marker=mk, ms=3.9, mfc="white", color=COL[key], ls=ls, label=NAME[key])
        a.set(
            xticks=xx,
            xticklabels=["1", "2", "3", "4", "All"],
            xlabel="Scan count",
            ylabel="Mean error (m)" if j == 0 else None,
            xlim=(-0.22, 4.22),
            ylim=(1.05, 4.2) if j == 0 else (1.95, 3.46),
        )
        grid(a)
        a.legend(
            ncol=2,
            loc="upper right",
            frameon=False,
            fontsize=7.4,
            columnspacing=0.78,
            handlelength=1.62,
        )
        panel(a, "ab"[j], ["OpenHPS", "Library · S3"][j])
    a = r[0, 2]
    a.axhline(0, color=INK, lw=0.8)
    for j, (site, scope, co, mark) in enumerate(
        [("HPS", "HPS", WINE, "o"), ("LIB", "S3", TEAL, "s")]
    ):
        v = read(site + "_paired")
        v = v[(v.scope == scope) & (v.a == "PermAE") & (v.b == "RealAE")]
        frames.append(v)
        a.fill_between(xx, v.low, v.high, alpha=0.14, color=co, lw=0.4)
        a.plot(
            xx, v.gain, color=co, ls=["-", "--"][j], marker=mark, ms=3.65, label=["HPS", "S3"][j]
        )
    a.set(
        xticks=xx,
        xticklabels=["1", "2", "3", "4", "All"],
        xlabel="Scan count",
        ylabel="Paired gain (m)",
        ylim=(-0.49, 1.03),
    )
    grid(a)
    a.legend(ncol=2, fontsize=7.7, loc="upper right", frameon=False)
    panel(a, "c", "Perm − True")
    save(f, "F04", "扫描量与配对收益", "results/*_metrics.csv · *_paired.csv", pd.concat(frames))


def controlled():
    f, r = sheet(7.15, 2.58, 2, [1.08, 1])
    a, b = r[0]
    t = read("controlled_metrics", dtype={"window": str})
    t = t[t.window == "1"]
    order = ["Actual", "Shuffled", "RandFixed", "ActualZero", "RandZero"]
    labs = ["R", "S", "P", "R0", "P0"]
    for j, (scope, co, h) in enumerate(
        [("HPS", "#F49C84", ".."), ("S3", "#FFCE7B", "//"), ("A5", "#9FD8C9", "\\\\")]
    ):
        z = t[t.scope == scope].set_index("variant").loc[order, "mean"]
        a.bar(
            np.arange(5) + (j - 1) * 0.25,
            z,
            0.23,
            color=co,
            hatch=h,
            edgecolor=INK,
            lw=0.58,
            label=scope,
        )
    a.set(
        ylim=(0, 3.65),
        ylabel="Mean error (m)",
        xticks=np.arange(5),
        xticklabels=labs,
        yticks=[0, 1, 2, 3],
    )
    a.legend(ncol=3, loc="upper center", frameon=False, fontsize=8.5)
    grid(a, "y")
    panel(a, "a", "Fixed training budget")
    p = read("controlled_paired", dtype={"window": str})
    p = p[p.window == "1"]
    b.axvline(0, color=INK, lw=0.8)
    for i, (scope, col, marker) in enumerate(
        [("HPS", WINE, "o"), ("S3", TEAL, "s"), ("A5", OCHRE, "^")]
    ):
        sub = (
            p[p.scope == scope]
            .set_index(["a", "b"])
            .loc[
                [
                    ("RandFixed", "Actual"),
                    ("Shuffled", "Actual"),
                    ("RandZero", "ActualZero"),
                    ("ActualZero", "Actual"),
                ]
            ]
        )
        y = np.arange(4)[::-1] + 0.19 * (1 - i)
        b.errorbar(
            sub.gain,
            y,
            xerr=[sub.gain - sub.low, sub.high - sub.gain],
            color=col,
            marker=marker,
            ecolor=col,
            ls="none",
            capsize=1.7,
            lw=1.05,
            label=scope,
            ms=4,
        )
    b.set(
        yticks=np.arange(4),
        yticklabels=["R0 − R", "P0 − R0", "S − R", "P − R"],
        ylim=(-0.45, 3.5),
        xlabel="Error difference (m)",
        xlim=(-0.73, 1.0),
    )
    grid(b, "x")
    b.legend(loc="lower right", fontsize=7.2, handlelength=1, frameon=False, borderaxespad=0.2)
    panel(b, "b", "Paired contrasts · 95% CI")
    save(
        f,
        "F05",
        "实测漏检位置与幅值残差的分离对照",
        "results/controlled_metrics.csv · controlled_paired.csv",
        pd.concat([t, p]),
    )


def drift():
    f, r = sheet(7.13, 2.6, 2, [1.5, 1.02])
    a, b = r[0]
    t = read("library_trend")
    for key, co, mk, ls, lab in [
        ("real", WINE, "o", "-", "True-DAE"),
        ("perm", TEAL, "s", "--", "Perm-DAE"),
    ]:
        a.plot(t.month, t[key], marker=mk, ls=ls, ms=3.25, mfc="white", color=co, label=lab)
    a.set(
        xlim=(1.6, 25.5),
        ylim=(1.85, 3.42),
        xticks=[2, 5, 8, 11, 14, 17, 20, 23, 25],
        xlabel="Collection month",
        ylabel="Mean error (m)",
    )
    a.legend(ncol=2, loc="upper left", frameon=False)
    grid(a)
    panel(a, "a", "Fixed radio map · S3")
    b.axhline(0, lw=0.7, color=SLATE)
    g = b.scatter(
        100 * t.coverage,
        t.gain,
        c=t.month,
        edgecolors=INK,
        lw=0.4,
        s=33,
        cmap=Palette.from_list("seq", [PALE, PEACH, CORAL, WINE]),
        zorder=3,
    )
    for k in [11]:
        row = t[t.month == k].iloc[0]
        b.annotate(
            "M" + str(k),
            (100 * row.coverage, row.gain),
            xytext=({2: (-15, 8), 11: (2, -10), 25: (3, 6)}[k]),
            textcoords="offset points",
            fontsize=8,
        )
    b.text(81, 0.23, "M2–10", fontsize=8.25, color=INK)
    b.text(52, -0.195, "M12–25", fontsize=8.25, color=INK)
    b.set(ylabel="Perm − True (m)", xlabel="Known readings (%)", ylim=(-0.86, 0.34))
    grid(b)
    c = f.colorbar(g, ax=b, pad=0.015, aspect=25, shrink=0.90)
    c.set_ticks([2, 8, 14, 20, 25])
    panel(b, "b", "Coverage and gain")
    save(f, "F06", "跨月误差、可识别读数占比与相对收益", "results/library_trend.csv", t)


def stress():
    f, r = sheet(7.12, 2.41, 3, [1.1, 1, 1])
    v = read("perturb_metrics")
    a, b, c = r[0]
    for k, sh, ls in [("RealAE", "o", "-"), ("PermAE", "s", "--"), ("Shift", "^", "-.")]:
        d = v[(v.operation == "bias") & (v.arm == k)]
        a.plot(
            d.level, d["mean"], color=COL[k], marker=sh, ms=3.6, mfc="white", ls=ls, label=NAME[k]
        )
    a.set(
        xlabel="RSSI offset (dB)",
        ylabel="Mean error (m)",
        xticks=[-12, -6, 0, 6, 12],
        ylim=(1.77, 2.86),
    )
    grid(a)
    a.legend(frameon=False, loc="upper left", fontsize=7.8)
    panel(a, "a", "Power bias")
    df = v[(v.arm == "RealAE") & (v.operation != "bias")]
    for op, col, mark, ls in [
        ("strong", WINE, "s", "-"),
        ("random", TEAL, "o", "--"),
        ("weak", OCHRE, "^", ":"),
    ]:
        t = df[df.operation == op]
        for ax, var in [(b, "mean"), (c, "feature")]:
            ax.plot(
                t.level,
                t[var],
                color=col,
                marker=mark,
                ls=ls,
                ms=3.9,
                mfc="white",
                label=op.capitalize(),
            )
    for ax in [b, c]:
        ax.set(xlabel="APs removed (%)", xticks=[10, 25, 40, 60], xlim=(6, 64))
        grid(ax)
    b.set(ylabel="Mean error (m)", ylim=(1.5, 12.2))
    b.legend(frameon=False, fontsize=7.8, loc="upper left")
    c.set(ylabel="Relative drift", ylim=(0, df.feature.max() * 1.26))
    panel(b, "b", "Position")
    panel(c, "c", "Latent features")
    save(f, "F07", "信号偏移及三种失效模式", "results/perturb_metrics.csv", v)


def evidence():
    f, r = sheet(7.1, 2.5, 3, [1, 1.28, 1.05])
    a, b, c = r[0]
    tab = read("duplicate_deltas")
    for k, co, mk, lab in [(False, TEAL, "o", "Different"), (True, WINE, "^", "Identical")]:
        d = tab[tab.repeat == k]
        a.scatter(
            1000 * d.gap_s,
            d.pred2,
            s=15,
            c=co,
            marker=mk,
            alpha=0.76,
            label=lab,
            linewidths=0.3,
            edgecolors="white",
        )
    a.set(
        xscale="log",
        xlabel="First gap (ms)",
        ylabel="Error at scan 2 (m)",
        ylim=(0, 14.7),
        xlim=(7, 8500),
        xticks=[10, 100, 1000],
        xticklabels=["10", "100", "1000"],
    )
    a.legend(loc="upper right", fontsize=7.6, frameon=False, handlelength=1)
    grid(a)
    panel(a, "a", "First two scans")
    z = tab[tab.repeat].sort_values("gain", ascending=False)
    b.bar(
        range(1, len(z) + 1),
        z.gain,
        color=np.where(z.gain >= 0, TEAL, CORAL),
        ec=INK,
        lw=0.3,
        width=0.74,
    )
    b.axhline(0, lw=0.65, color=INK)
    b.text(0.52, 0.87, "20 improved", color=TEAL, ha="center", transform=b.transAxes)
    b.text(0.63, 0.11, "11 worse", color="#A22836", ha="center", transform=b.transAxes)
    b.set(
        xlim=(0, 32),
        ylim=(-3.5, 9.6),
        xticks=[1, 10, 20, 31],
        xlabel="Repeated cases by gain",
        ylabel="Gain (m)",
    )
    grid(b, "y")
    panel(b, "b", "Guard vs. Stop")
    z = read("duplicate_metrics")
    z = z[z.subset == "all"].set_index("method")
    offsets = {
        "Fixed2": (2, -11),
        "Fixed3": (3, 5),
        "Fixed4": (3, -12),
        "Full": (-18, 6),
        "Stop": (4, 1),
        "Guard": (-20, 8),
        "Unique2": (5, -2),
    }
    for k, lab, col, mk in [
        ("Fixed2", "2", SLATE, "o"),
        ("Fixed3", "3", SLATE, "o"),
        ("Fixed4", "4", SLATE, "o"),
        ("Full", "All", SLATE, "o"),
        ("Stop", "Stop", WINE, "D"),
        ("Guard", "Guard", TEAL, "s"),
        ("Unique2", "Two distinct", OCHRE, "^"),
    ]:
        h = z.loc[k]
        c.plot(h.span, h["mean"], marker=mk, ms=5.2, color=col)
        c.annotate(
            lab,
            (h.span, h["mean"]),
            xytext=offsets[k],
            textcoords="offset points",
            color=col,
            fontsize=8.25,
        )
    c.set(
        xlim=(0, 21),
        ylim=(1.916, 2.19),
        xticks=range(0, 21, 5),
        xlabel="Mean time span (s)",
        ylabel="Mean error (m)",
    )
    grid(c)
    panel(c, "c", "Stopping rules")
    save(
        f,
        "F08",
        "重复帧分组、逐样本变化与等待代价",
        "results/duplicate_deltas.csv · duplicate_metrics.csv",
        tab,
    )


def caseplot():
    f, r = sheet(7.05, 2.32, 3, [1.38, 1.14, 1])
    a, b, c = r[0]
    t = read("HPS_predictions", dtype={"window": str})
    t = t[
        (t["sample"].isin(["HPS-TE00102", "HPS-TE00050"]))
        & (t.arm == "RealAE")
        & (t.window.isin(["1", "2", "3", "4"]))
    ]
    for j, (id, ax, lims) in enumerate(
        [
            ("HPS-TE00102", a, ((15.8, 34.3), (1.5, 12.3))),
            ("HPS-TE00050", b, ((14, 22.7), (1, 8.8))),
        ]
    ):
        v = t[t["sample"] == id].set_index("window")
        geom(ax, 0.49)
        truth = v.loc["1", ["true_x", "true_y"]].to_numpy(float)
        ax.scatter(*truth, marker="+", color=INK, s=84, lw=1.7, zorder=6)
        for k, co, mk in [("2", WINE, "o"), ("3", TEAL, "D")]:
            hat = v.loc[k, ["pred_x", "pred_y"]].to_numpy(float)
            ax.plot(
                [hat[0], truth[0]],
                [hat[1], truth[1]],
                color=co,
                lw=1,
                ls="--" if k == "2" else "-",
                zorder=2,
            )
            ax.scatter(*hat, c=co, marker=mk, s=34, lw=0.48, ec="white", zorder=6)
            ax.annotate(
                "t = " + k,
                hat,
                xytext=((-7, -12) if k == "2" else (-10, 7)),
                textcoords="offset points",
                color=co,
                fontsize=8.5,
            )
        ax.set(xlim=lims[0], ylim=lims[1], xlabel="x (m)", ylabel="y (m)" if j == 0 else None)
        panel(ax, "ab"[j], id[-7:])
        c.plot(
            range(1, 5),
            v.error,
            color=[WINE, TEAL][j],
            marker="os"[j],
            ls=["-", "--"][j],
            mfc="white",
            label=id[-7:],
        )
    c.set(xlabel="Scan count", ylabel="Error (m)", xticks=range(1, 5), ylim=(0, 18.6))
    c.legend(loc="upper right", frameon=False)
    panel(c, "c", "Prefix error")
    grid(c)
    save(
        f,
        "F09",
        "改善与退化查询的平面坐标及短窗误差",
        "results/HPS_predictions.csv · data/OpenHPS/misc",
        t,
    )


def trials():
    f, r = sheet(7.12, 2.55, 2, [1.04, 1])
    a, b = r[0]
    cat = ["Plain", "PermAE", "Real", "RealAE", "Pair", "Shift"]
    s = read("HPS_by_seed", dtype={"window": str})
    x = np.arange(len(cat))
    for k, co, dx, mark in [("1", WINE, -0.14, "o"), ("Full", TEAL, 0.14, "s")]:
        for j, aa in enumerate(cat):
            v = s[(s.window == k) & (s.arm == aa)]["mean"]
            a.scatter(
                np.linspace(-0.068, 0.068, len(v)) + j + dx,
                v,
                s=12,
                alpha=0.56,
                c=co,
                marker=mark,
                lw=0,
                label=("First scan" if k == "1" else "All scans") if not j else None,
            )
            a.hlines(v.mean(), j + dx - 0.126, j + dx + 0.126, color=co, lw=1.5)
    a.set(
        xticks=x, xticklabels=["MLP", "P-D", "R-M", "R-D", "Pair", "Shift"], ylabel="Mean error (m)"
    )
    a.set_ylim(top=a.get_ylim()[1] + 0.5)
    a.legend(ncol=2, frameon=False, fontsize=7.9)
    grid(a, "y")
    panel(a, "a", "Five seeds · OpenHPS")
    labels = ["0°", "90°", "180°", "270°"]
    t = read("HPS_predictions", dtype={"window": str})
    t = t[(t.arm == "RealAE") & (t.window.isin(["1", "Full"]))]
    for i, (k, col, lab) in enumerate(
        [("1", "#F4A78E", "First scan"), ("Full", "#A1DCCB", "All scans")]
    ):
        yy = [g.error.to_numpy() for ang, g in t[t.window == k].groupby("angle")]
        o = b.boxplot(
            yy,
            positions=np.arange(4) + (i - 0.5) * 0.33,
            widths=0.28,
            patch_artist=True,
            manage_ticks=False,
            medianprops={"color": INK, "lw": 1.05},
            flierprops={"marker": "o", "ms": 3, "mfc": col, "mew": 0.35},
            boxprops={"lw": 0.65},
            whiskerprops={"lw": 0.7},
        )
        for p in o["boxes"]:
            p.set_facecolor(col)
        o["boxes"][0].set_label(lab)
    b.set(
        xticks=range(4), xticklabels=labels, xlim=(-0.5, 3.5), ylim=(-0.3, 14.3), ylabel="Error (m)"
    )
    b.legend(frameon=False, fontsize=8)
    grid(b, "y")
    panel(b, "b", "Orientation · True-DAE")
    save(f, "F10", "随机种子与朝向分层", "results/HPS_by_seed.csv · HPS_predictions.csv", s)


def gate():
    f, r = sheet(7.10, 2.55, 2, [1.1, 1])
    a, b = r[0]
    u = read("HPS_stop_grid", LOG)
    v = u.pivot(index="q", columns="d", values="mean")
    pcm = a.imshow(
        v.values,
        origin="lower",
        aspect="auto",
        interpolation="none",
        cmap=Palette.from_list("gate", [PALE, PEACH, CORAL, WINE]),
    )
    row = u[u.budget <= 2.6].sort_values(["mean", "budget", "q", "d"]).iloc[0]
    a.scatter(
        list(v.columns).index(row.d),
        list(v.index).index(row.q),
        s=45,
        facecolor="none",
        edgecolor=INK,
        marker="s",
        lw=1.35,
    )
    a.set(
        xticks=[0, 3, 5, 8, 11, 13, 16],
        xticklabels=[".05", ".3", ".5", "1", "2", "3", "∞"],
        yticks=[0, 2, 4, 6, 8, 10],
        yticklabels=["0", ".05", ".10", ".20", ".35", "1"],
        xlabel="Displacement threshold (m)",
        ylabel="New AP fraction",
    )
    cl = f.colorbar(pcm, ax=a, pad=0.02, aspect=20)
    cl.ax.tick_params(labelsize=8)
    panel(a, "a", "Validation error (m)")
    b.scatter(
        u.budget,
        u["mean"],
        s=19,
        c=u.q,
        cmap=Palette.from_list("x", ["#F7B886", CORAL, WINE, INDIGO]),
        edgecolor=INK,
        lw=0.3,
        alpha=0.77,
    )
    b.axvline(2.6, color=SLATE, ls="--", lw=0.9)
    b.scatter(row.budget, row["mean"], s=75, c=TEAL, marker="*", zorder=4, ec=INK, lw=0.45)
    b.annotate(
        "Selected",
        (row.budget, row["mean"]),
        xytext=(20, 17),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", lw=0.7, color=TEAL),
        color=TEAL,
        fontsize=9.1,
    )
    b.set(xlabel="Mean scan count", ylabel="Validation error (m)", xticks=[2, 2.5, 3, 3.5, 4])
    grid(b)
    panel(b, "b", "Budget constraint")
    save(f, "F11", "训练侧停止规则与预算", "logs/HPS_stop_grid.csv", u)


def masks():
    d = np.load(PRE / "HPS_permutation_examples.npz")
    k = 0
    full = d["reference"][k]
    cols = np.flatnonzero(np.isfinite(full))
    order = cols[np.argsort(-full[cols])]
    matrix = np.concatenate([full[None], d["original"][k], d["permuted"][k]], axis=0)[:, order]
    f, r = sheet(7.2, 2.28, 2, [1.62, 1])
    a, b = r[0]
    cm = Palette.from_list("spectrum", ["#FAEAB1", SUN, AMBER, CORAL, WINE])
    cm.set_bad("#F1F0EE")
    m = a.imshow(matrix, cmap=cm, vmin=-100, vmax=-42, aspect="auto", interpolation="nearest")
    a.set(
        yticks=[0, 1, 2, 3, 4, 5, 6, 7, 8],
        yticklabels=["All", "R1", "R2", "R3", "R4", "P1", "P2", "P3", "P4"],
        xlabel="AP rank by mean RSSI",
        xticks=[0, 9, 19, 29, 39, 49],
        xticklabels=[1, 10, 20, 30, 40, 50],
    )
    a.set_xlim(-0.5, len(order) - 0.5)
    a.axhline(0.5, color="white", lw=1.4)
    a.axhline(4.5, color="white", lw=1.6)
    a.tick_params(axis="y", length=0, labelsize=8)
    f.colorbar(m, ax=a, pad=0.015, shrink=0.99, aspect=23, ticks=[-100, -80, -60])
    panel(a, "a", "HPS-TR00001 · RSSI (dBm)")
    table = []
    for v, co, ls, mark, lab in [
        ("original", WINE, "-", "o", "Real"),
        ("permuted", TEAL, "--", "s", "Permuted"),
    ]:
        rank = np.argsort(-np.nan_to_num(d["reference"], nan=-300), axis=1)
        u = np.take_along_axis(np.isfinite(d[v][:, 0]), rank, axis=1)
        sizes = np.sum(np.isfinite(d["reference"]), axis=1)
        y = np.array([np.mean(u[sizes > i, i]) for i in range(55)])
        table.extend([[lab, j + 1, h, (sizes > j).sum()] for j, h in enumerate(y)])
        b.plot(
            np.arange(1, 56),
            100 * y,
            color=co,
            ls=ls,
            lw=1,
            marker=mark,
            markevery=6,
            ms=3.3,
            label=lab,
            mfc="white",
        )
    b.set(
        xlim=(0.5, 56),
        ylim=(0, 106),
        ylabel="Observed at scan 1 (%)",
        xlabel="AP rank by mean RSSI",
    )
    grid(b)
    b.legend(frameon=False, fontsize=8.5, loc="lower left")
    panel(b, "b", "All training queries")
    save(
        f,
        "F12",
        "同强度排序下的实测与置换留存率",
        "prepared/HPS_permutation_examples.npz",
        pd.DataFrame(table, columns=["method", "rank", "retention", "count"]),
    )


def fields():
    a, m = getsite("HPS", "train")
    flt = Palette.from_list("rx", [INDIGO, BLUE, SKY, MINT, "#E3EA99", SUN, AMBER, CORAL, WINE])
    f, r = sheet(7.16, 3.04, 3, [1, 1, 1])
    alldata = []
    for k, ap in enumerate([49, 96, 152]):
        ax = r[0, k]
        geom(ax, 0.39)
        u = m[["point", "true_x", "true_y"]].copy()
        u["rss"] = a["x"][:, 4, ap - 1]
        cells = u.groupby(["point", "true_x", "true_y"], as_index=False).rss.median()
        cells["ap"] = ap
        alldata.append(cells)
        sc = ax.scatter(
            cells.true_x,
            cells.true_y,
            c=cells.rss,
            cmap=flt,
            s=18,
            ec=INK,
            lw=0.24,
            vmin=-95,
            vmax=-30,
        )
        t = cells[cells.rss.isna()]
        ax.scatter(t.true_x, t.true_y, c="#827B73", marker="x", s=9, lw=0.55)
        ax.set(
            xlim=(-0.2, 46),
            ylim=(0.2, 36.4),
            xticks=[0, 10, 20, 30, 40],
            yticks=[5, 15, 25, 35],
            xlabel="x (m)",
            ylabel="y (m)" if not k else None,
        )
        panel(ax, "abc"[k], f"WAP_{ap:03d}")
    cb = f.colorbar(
        sc, ax=r[0].tolist(), location="bottom", aspect=48, shrink=0.77, pad=0.035, fraction=0.08
    )
    cb.set_ticks([-95, -85, -75, -65, -55, -45, -35])
    cb.set_label("Median RSSI (dBm)", labelpad=1)
    save(
        f,
        "F13",
        "三列无线信号的中位强度与空间分布",
        "prepared/HPS_train.npz · data/OpenHPS/misc",
        pd.concat(alldata),
    )


def inventory():
    tr, tm = getsite("LIB", "train")
    te, m = getsite("LIB", "test")
    f, r = sheet(7.12, 2.95, 2, [1.5, 1])
    a, b = r[0]
    base = np.isfinite(tr["x"][:, 4]).mean(0)
    q = np.stack(
        [np.isfinite(te["x"][(m.month == j) & (m.device == "S3"), 0]).mean(0) for j in range(2, 26)]
    )
    known = base > 0
    order = np.argsort(-base, kind="stable")
    active = order[(known | (q.sum(0) > 0))[order]]
    v = q[:, active]
    cm = Palette.from_list("rad", ["#FAF8F2", "#FCE3A3", AMBER, WINE, "#63142B"])
    pcm = a.imshow(
        np.sqrt(v), origin="lower", aspect="auto", cmap=cm, vmin=0, vmax=1, interpolation="nearest"
    )
    a.axvline(known.sum() - 0.5, color=TEAL, ls="--", lw=1)
    a.axhline(8.5, color=INK, ls=":", lw=0.8)
    a.set(
        xticks=[0, 99, 180, 249, len(active) - 1],
        xticklabels=[1, 100, 181, 250, len(active)],
        yticks=[0, 4, 8, 12, 16, 20, 23],
        yticklabels=[2, 6, 10, 14, 18, 22, 25],
        xlabel="AP index after sorting",
        ylabel="Month",
    )
    cl = f.colorbar(pcm, ax=a, aspect=22, pad=0.013)
    cl.set_ticks([0, 0.5, 0.7071, 1], labels=["0", ".25", ".50", "1"])
    panel(a, "a", "First-scan detection frequency")
    h = read("library_trend")
    b.barh(h.month, h.known / 520, height=0.82, color=TEAL, label="Known")
    b.barh(
        h.month,
        (h.total - h.known) / 520,
        left=h.known / 520,
        height=0.82,
        color=PEACH,
        label="New",
    )
    b.set(
        ylim=(1.2, 26),
        yticks=[2, 6, 10, 14, 18, 22, 25],
        xlabel="APs per query",
        xlim=(0, 32),
        xticks=[0, 10, 20, 30],
    )
    b.legend(
        fontsize=7, frameon=False, loc="lower right", bbox_to_anchor=(1.005, 0.00), handlelength=1.2
    )
    grid(b, "x")
    panel(b, "b", "Dictionary turnover")
    df = pd.DataFrame(v, columns=tr["features"][active])
    df.insert(0, "month", range(2, 26))
    save(
        f,
        "F14",
        "首月地址字典与跨月信号更替",
        "prepared/LIB_{train,test}.npz · results/library_trend.csv",
        df,
    )


def delay():
    x = read("HTTP_positions")
    f, r = sheet(7.16, 2.27, 3, [1, 1, 1.12])
    a, b, c = r[0]
    for k, clr, ls in [(1, WINE, "-"), (2, OCHRE, "--"), (3, TEAL, ":"), (4, INDIGO, "-.")]:
        vals = np.sort(x[x.n == k].elapsed_ms)
        a.step(
            np.r_[0, vals],
            np.arange(len(vals) + 1) / len(vals),
            where="post",
            lw=1.17,
            color=clr,
            ls=ls,
            label=str(k),
        )
    grid(a)
    a.set(xlabel="Latency (ms)", ylabel="CDF", ylim=(0, 1.03), xlim=(0, x.elapsed_ms.max() * 1.03))
    a.legend(
        title="Scans", fontsize=7.5, title_fontsize=8, ncol=2, loc="lower right", frameon=False
    )
    panel(a, "a", "Local HTTP")
    g = x.groupby("n")
    b.plot([1, 2, 3, 4], g.elapsed_ms.median(), color=TEAL, marker="o", label="Median")
    b.fill_between(
        [1, 2, 3, 4],
        g.elapsed_ms.quantile(0.1),
        g.elapsed_ms.quantile(0.9),
        color=PEACH,
        alpha=0.48,
        ec="none",
        label="P10–P90",
    )
    b.set(
        xticks=range(1, 5),
        xlabel="Scan count",
        ylabel="Latency (ms)",
        ylim=(0, g.elapsed_ms.quantile(0.9).max() * 1.52),
    )
    b.legend(frameon=False, loc="upper right", ncol=1, fontsize=8)
    grid(b)
    panel(b, "b", "Latency range")
    c.scatter(
        range(1, len(x) + 1),
        x.offline_gap * 1e6,
        s=5,
        lw=0,
        color=WINE,
        alpha=0.65,
        label="Online / batch",
    )
    c.plot(
        range(1, len(x) + 1), x.prefix_gap * 1e6, color=TEAL, lw=0.42, alpha=0.68, label="Prefix"
    )
    c.set(
        xlabel="Request index",
        ylabel="Difference (µm)",
        xlim=(0, len(x)),
        ylim=(0, x.offline_gap.max() * 1.37e6),
    )
    c.legend(frameon=False, fontsize=8.2, loc="upper left")
    grid(c, "y")
    panel(c, "c", "Numerical gap")
    save(f, "F15", "本机请求时延与批量坐标差异", "results/HTTP_positions.csv", x)


def main():
    first()
    curves()
    ecdf()
    budgets()
    controlled()
    drift()
    stress()
    evidence()
    caseplot()
    trials()
    gate()
    masks()
    fields()
    inventory()
    delay()
    csvout(pd.DataFrame(plots, columns=["id", "topic", "source"]), FIG / "index.csv")
    print("reproduced", len(plots), "data figures")


if __name__ == "__main__":
    main()
