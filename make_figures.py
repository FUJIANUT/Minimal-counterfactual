#!/usr/bin/env python3
"""Generate publication-ready experimental figures (vector PDF, Nature/Science style).

Outputs to latex/figures/. Every plotted value is read from experiments/results/*.json.
Style:
  - Sans-serif typography (Helvetica / Arial / DejaVu Sans) with TrueType embedding (fonttype 42)
  - Open top and right spines (despined), outward ticks, subtle major horizontal hairlines
  - Bold lowercase panel tags (a, b, c) aligned above each subplot
  - Okabe-Ito colour-blind-safe palette with redundant marker and line-style encoding
  - Honest non-truncated linear value axes starting at zero (with outward baseline offsets so
    markers at y = 0 are never sliced by the axis stroke)
"""
import json
import os
import random
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter

RESULTS = Path(__file__).resolve().parent / "results"
OUT = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent.parent / "latex" / "figures"))
OUT.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette + crisp neutral ink hierarchy
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILLION = "#D55E00"
PINK = "#CC79A7"
SKY = "#56B4E9"
SERIES = [BLUE, ORANGE, GREEN, VERMILLION, PINK]
MARKERS = ["o", "s", "^", "D", "v"]

INK = "#1B1F23"
MUTED = "#57606A"
SUBTLE = "#8C959F"
GRID = "#EAEEF2"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.5,
    "axes.linewidth": 0.75,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.4,
    "ytick.major.size": 3.4,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.8,
    "legend.frameon": False,
    "legend.fontsize": 7.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def frac_label(s):
    f = Fraction(s)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else f"{f.numerator}"


def style_panel(
    ax,
    letter: str,
    subtitle: str,
    *,
    ygrid: bool = True,
    bottom_outward: float = 0.0,
    left_outward: float = 0.0,
    header_pad_pt: float = 9.0,
    letter_x_pt: float = -16.0,
):
    """Apply Nature/Science open-spine styling and aligned bold lowercase panel header."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if bottom_outward > 0:
        ax.spines["bottom"].set_position(("outward", bottom_outward))
    if left_outward > 0:
        ax.spines["left"].set_position(("outward", left_outward))
    ax.grid(False)
    if ygrid:
        ax.yaxis.grid(True, which="major", color=GRID, linewidth=0.55, linestyle="-")
        ax.set_axisbelow(True)
    ax.annotate(
        letter,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(letter_x_pt, header_pad_pt),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        color="#111111",
        ha="left",
        va="baseline",
        annotation_clip=False,
    )
    ax.annotate(
        subtitle,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, header_pad_pt),
        textcoords="offset points",
        fontsize=8.3,
        fontweight="normal",
        color=INK,
        ha="left",
        va="baseline",
        annotation_clip=False,
    )


# ---------------------------------------------------------------- degree ECDF (Fig. 3)
def fig_thresholds():
    dd = load("degree_distribution.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.85), sharey=True)
    meta = (
        ("unga", "a", "UNGA 2020\u20132025 (mask policy, n = 18,528)"),
        ("uci", "b", "UCI 1984 (mask policy, n = 93,939)"),
    )
    for ax, (ds, letter, sub) in zip(axes, meta):
        style_panel(ax, letter, sub, ygrid=True, bottom_outward=3.0, header_pad_pt=19.0)
        e = dd[ds]
        vals = np.array([float(Fraction(v)) for v in e["all_pairs"]["values"]])
        cnt = np.array(e["all_pairs"]["counts"], dtype=float)
        cdf = np.cumsum(cnt) / cnt.sum()
        xs = np.concatenate([[0.0], vals, [1.0]])
        ys = np.concatenate([[0.0], cdf, [1.0]])

        beta, alpha = e["thresholds"]["beta"], e["thresholds"]["alpha"]
        qb, qa = float(Fraction(beta)), float(Fraction(alpha))

        # Subtle quantile region background tint bands
        ax.axvspan(0.0, qb, color=GREEN, alpha=0.06, lw=0, zorder=0)
        ax.axvspan(qb, qa, color=ORANGE, alpha=0.05, lw=0, zorder=0)
        ax.axvspan(qa, 1.0, color=VERMILLION, alpha=0.06, lw=0, zorder=0)

        # DTRS and primary quantile threshold guides
        ax.axvline(1 / 3, color=SUBTLE, lw=0.9, ls="--", zorder=2)
        ax.axvline(2 / 3, color=SUBTLE, lw=0.9, ls="--", zorder=2)
        ax.axvline(qb, color=INK, lw=1.0, ls="-", zorder=3)
        ax.axvline(qa, color=INK, lw=1.0, ls="-", zorder=3)

        # Empirical CDF curve
        ax.step(xs, ys, where="post", color=BLUE, lw=1.55, zorder=4)

        # Threshold annotations cleanly placed above y = 1.0
        if ds == "unga":
            ax.annotate(
                rf"$\beta={frac_label(beta)}$",
                xy=(qb, 1.0),
                xytext=(max(0.01, qb - 0.055), 1.035),
                fontsize=7.0,
                color=INK,
                ha="left",
                va="bottom",
                annotation_clip=False,
            )
            ax.annotate(
                rf"$\alpha={frac_label(alpha)}$",
                xy=(qa, 1.0),
                xytext=(qa + 0.018, 1.035),
                fontsize=7.0,
                color=INK,
                ha="left",
                va="bottom",
                annotation_clip=False,
            )
        else:
            ax.annotate(
                rf"$\beta={frac_label(beta)}$",
                xy=(qb, 1.0),
                xytext=(qb, 1.035),
                fontsize=7.0,
                color=INK,
                ha="center",
                va="bottom",
                annotation_clip=False,
            )
            ax.annotate(
                rf"$\alpha={frac_label(alpha)}$",
                xy=(qa, 1.0),
                xytext=(qa, 1.035),
                fontsize=7.0,
                color=INK,
                ha="center",
                va="bottom",
                annotation_clip=False,
            )

        # Sampled conflict pairs rug track
        sample = sorted({float(Fraction(v)) for v in e["sample_e2"] + e["sample_baseline"]})
        ax.plot(
            sample,
            np.full(len(sample), 0.022),
            "|",
            color=VERMILLION,
            ms=6.2,
            mew=0.85,
            alpha=0.85,
            zorder=5,
        )

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_xlabel(r"Pairwise conflict degree, $D$")

    axes[0].set_ylabel("Cumulative share of classified pairs")
    handles = [
        Line2D([], [], color=BLUE, lw=1.55, label="Empirical CDF (all classified pairs)"),
        Line2D([], [], color=INK, lw=1.0, ls="-", label="Quantile thresholds (1/3, 9/10)"),
        Line2D([], [], color=SUBTLE, lw=0.9, ls="--", label="Symmetric DTRS (1/3, 2/3)"),
        Line2D([], [], color=VERMILLION, ls="none", marker="|", ms=6.5, mew=0.9, label="Sampled conflict pairs"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.055),
        fontsize=7.0,
        columnspacing=1.3,
        handletextpad=0.5,
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.19, top=0.84, wspace=0.14)
    fig.savefig(OUT / "fig_thresholds.pdf")
    plt.close(fig)
    print("wrote fig_thresholds.pdf")


# ---------------------------------------------------------------- scaling (Fig. 4)
def _err(rows, key):
    med = np.array([r[key]["median"] for r in rows])
    lo = med - np.array([r[key]["q1"] for r in rows])
    hi = np.array([r[key]["q3"] for r in rows]) - med
    return med, np.vstack([lo, hi])


def fig_scaling():
    s = load("stats_results.json")
    r1, r2 = s["R1_issue_count"], s["R2_weight_granularity"]
    fig, (axm, axh) = plt.subplots(1, 2, figsize=(6.9, 2.9))
    style_panel(axm, "a", "Agenda-size scaling (equal weights)", ygrid=True)
    style_panel(axh, "b", "Weight-granularity scaling (m = 256)", ygrid=True)

    for key, label, color, mk, ls in (
        ("griddp_ms", "GridDP (NR)", VERMILLION, "s", "-"),
        ("ilp_nr_ms", "ILP (NR)", ORANGE, "D", ":"),
        ("ilp_ar_ms", "ILP (AR)", GREEN, "^", "--"),
        ("greedy_ms", "GreedyFlip (AR)", BLUE, "o", "-"),
        ("unit_mod_nr_ms", "UnitModNR (NR)", PINK, "v", "-"),
    ):
        rows = [r for r in r1 if key in r]
        if not rows:
            continue
        xs = np.array([r["m"] for r in rows], dtype=float)
        med, err = _err(rows, key)
        axm.errorbar(
            xs,
            med,
            yerr=err,
            fmt=ls,
            color=color,
            lw=1.3,
            elinewidth=0.85,
            capsize=2.0,
            zorder=3,
        )
        axm.plot(
            xs,
            med,
            marker=mk,
            ls="none",
            ms=4.8,
            mfc=color,
            mec="white",
            mew=0.5,
            zorder=4,
        )
        # Combined legend proxy placed later
        axm.plot([], [], marker=mk, ls=ls, color=color, lw=1.3, ms=4.6, mec="white", mew=0.4, label=label)

    # Asymptotic reference slope guides on panel a
    m_ref1 = np.array([256.0, 2048.0])
    axm.plot(m_ref1, 0.34 * (m_ref1 / 256.0) ** 1.0, ls=(0, (3, 2)), lw=0.85, color=SUBTLE, zorder=1)
    axm.text(980.0, 0.92, r"$\propto m$", fontsize=7.0, color=MUTED, ha="left", va="top")

    m_ref2 = np.array([512.0, 1650.0])
    axm.plot(m_ref2, 275.0 * (m_ref2 / 512.0) ** 2.0, ls=(0, (3, 2)), lw=0.85, color=SUBTLE, zorder=1)
    axm.text(980.0, 860.0, r"$\propto m^2$", fontsize=7.0, color=MUTED, ha="left", va="top")

    axm.set_xscale("log", base=2)
    axm.set_yscale("log")
    ticks_m = [64, 128, 256, 512, 1024, 2048, 4096]
    axm.set_xticks(ticks_m)
    axm.set_xticklabels(["64", "128", "256", "512", "1,024", "2,048", "4,096"])
    axm.xaxis.minorticks_off()
    axm.yaxis.set_major_locator(LogLocator(base=10.0, numticks=8))
    axm.set_xlabel(r"Number of issues, $m$")
    axm.set_ylabel("Wall-clock time (ms)")
    axm.legend(loc="upper left", fontsize=6.7, handlelength=1.8, labelspacing=0.28)

    H = np.array([r["H"] for r in r2], dtype=float)
    for key, label, color, mk in (
        ("griddp_ms", "GridDP (NR)", VERMILLION, "s"),
        ("greedy_ms", "GreedyFlip (AR)", BLUE, "o"),
    ):
        med, err = _err(r2, key)
        axh.errorbar(
            H,
            med,
            yerr=err,
            fmt="-",
            color=color,
            lw=1.35,
            elinewidth=0.85,
            capsize=2.2,
            zorder=3,
        )
        axh.plot(H, med, marker=mk, ls="none", ms=5.0, mfc=color, mec="white", mew=0.5, zorder=4)
        axh.plot([], [], marker=mk, ls="-", color=color, lw=1.35, ms=4.8, mec="white", mew=0.4, label=label)

    # Asymptotic reference slope guides on panel b
    h_ref = np.array([634.0, 8169.0])
    axh.plot(h_ref, 140.0 * (h_ref / 634.0) ** 1.0, ls=(0, (3, 2)), lw=0.85, color=SUBTLE, zorder=1)
    axh.text(2600.0, 430.0, r"$\propto H$", fontsize=7.0, color=MUTED, ha="left", va="top")

    axh.set_xscale("log")
    axh.set_yscale("log")
    axh.set_xlabel(r"Total integer weight, $H$ ($m = 256$)")
    axh.set_ylabel("Wall-clock time (ms)")
    axh.legend(loc="upper left", fontsize=7.0, handlelength=1.8)

    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.16, top=0.87, wspace=0.25)
    fig.savefig(OUT / "fig_scaling.pdf")
    plt.close(fig)
    print("wrote fig_scaling.pdf")


# ---------------------------------------------------------------- robustness (Fig. 5)
def fig_robustness():
    d = load("revision_extras.json")
    eps_keys = ["0", "1/100", "1/50", "1/20", "1/10"]
    xpos = np.arange(len(eps_keys), dtype=float)
    rng = random.Random(11)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=False)
    specs = (
        (axes[0], "unga", "a", "UNGA 2020\u20132025 (38 pairs, mask policy)"),
        (axes[1], "uci", "b", "UCI 1984 (40 pairs, mask policy)"),
    )
    for ax, ds, letter, sub in specs:
        style_panel(ax, letter, sub, ygrid=True, bottom_outward=4.0)
        rows = d[ds]["E4"]["rows"]
        n_tot = len(rows)
        meds, q1s, q3s, maxs, counts = [], [], [], [], []
        for x, ek in zip(xpos, eps_keys):
            extras = [r[ek] - r["k0"] for r in rows if isinstance(r[ek], int) and r["k0"] is not None]
            counts.append(len(extras))
            q1, med, q3 = np.percentile(extras, [25, 50, 75])
            meds.append(float(med))
            q1s.append(float(q1))
            q3s.append(float(q3))
            maxs.append(float(max(extras)))
            jitter = [x + rng.uniform(-0.15, 0.15) for _ in extras]
            ax.plot(
                jitter,
                extras,
                "o",
                color=BLUE,
                ms=3.2,
                alpha=0.34,
                mec="none",
                ls="none",
                clip_on=False,
                zorder=2,
            )

        lo_err = np.array(meds) - np.array(q1s)
        hi_err = np.array(q3s) - np.array(meds)
        ax.plot(xpos, meds, ls="--", lw=0.9, color=VERMILLION, alpha=0.65, zorder=3)
        ax.errorbar(
            xpos,
            meds,
            yerr=[lo_err, hi_err],
            fmt="none",
            ecolor=INK,
            elinewidth=1.05,
            capsize=2.8,
            clip_on=False,
            zorder=4,
        )
        ax.plot(
            xpos,
            meds,
            "o",
            ms=5.3,
            mfc=VERMILLION,
            mec="white",
            mew=0.6,
            clip_on=False,
            zorder=5,
        )

        top_val = max(maxs)
        y_top = top_val * 1.17 if ds == "unga" else 2.55
        dy = 0.038 * top_val if ds == "unga" else 0.13
        for x, mx, cnt in zip(xpos, maxs, counts):
            if cnt < n_tot:
                ax.annotate(
                    f"{cnt}/{n_tot}",
                    xy=(x, mx),
                    xytext=(x, mx + dy),
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color=INK,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#D8DEE4", lw=0.45, alpha=0.92),
                    zorder=6,
                )

        ax.set_xlim(-0.5, 4.5)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["0", "0.01", "0.02", "0.05", "0.10"])
        ax.set_ylim(0.0, y_top)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(r"Robustness radius, $\epsilon$")
        if ax is axes[0]:
            ax.set_ylabel(r"Extra changed issues, $k(\epsilon) - k(0)$")

    handles = [
        Line2D([], [], marker="o", ls="--", lw=0.9, color=VERMILLION, mfc=VERMILLION, mec="white", mew=0.5, ms=5.2,
               label="Median and IQR (pairs passing source guard)"),
        Line2D([], [], marker="o", ls="none", color=BLUE, alpha=0.45, ms=3.8,
               label="Individual conflict pairs"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.05),
        fontsize=7.2,
        columnspacing=1.8,
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.19, top=0.87, wspace=0.18)
    fig.savefig(OUT / "fig_robustness.pdf")
    plt.close(fig)
    print("wrote fig_robustness.pdf")


# ---------------------------------------------------------------- Safe study (Fig. 6)
def fig_safe_frontier():
    rows = load("safe_matched_unga.json")["unga"]["rows"]
    fr = load("safe_frontiers_unga.json")["frontiers"]
    seen, recs = set(), []
    for r in rows:
        key = (r["a"], r["b"], r["target"])
        if r["kind"] == "running" or key in seen or r.get("c_loc") is None:
            continue
        seen.add(key)
        recs.append(r)

    pairs = []
    for r in sorted([r for r in recs if r["target"] == "AR"], key=lambda r: -r["default"]["bystander_changes"]):
        pairs.append((r["a"], r["b"]))
    ypos = {p: len(pairs) - 1 - i for i, p in enumerate(pairs)}

    fig, (aa, an, ap) = plt.subplots(
        1, 3, figsize=(7.25, 3.2), gridspec_kw={"width_ratios": [1.06, 1.06, 1.14]}
    )
    style_panel(aa, "a", "Alliance target (AR)", ygrid=False, bottom_outward=3.0, header_pad_pt=13.0, letter_x_pt=-36.0)
    style_panel(an, "b", "Neutrality target (NR)", ygrid=False, bottom_outward=3.0, header_pad_pt=13.0, letter_x_pt=-20.0)
    style_panel(ap, "c", "Cost\u2013safety frontier (NR)", ygrid=True, bottom_outward=3.5, left_outward=3.5, header_pad_pt=13.0)

    for ax, tgt in ((aa, "AR"), (an, "NR")):
        for y in range(len(pairs)):
            ax.axhline(y, color=GRID, lw=0.6, zorder=0)
        max_x = 0
        for r in recs:
            if r["target"] != tgt:
                continue
            y = ypos[(r["a"], r["b"])]
            dflt = r["default"]["bystander_changes"]
            hd = r["h_dagger"]
            max_x = max(max_x, dflt)
            ax.plot([hd["objective"], dflt], [y, y], color="#9AA2AC", lw=1.25, zorder=2)
            ax.plot(
                dflt,
                y,
                "o",
                mfc=VERMILLION,
                mec="white",
                mew=0.5,
                ms=5.2,
                zorder=3,
                clip_on=False,
            )
            filled = hd.get("status") == "OPTIMAL"
            ax.plot(
                hd["objective"],
                y,
                "D",
                ms=4.7,
                zorder=4,
                clip_on=False,
                markerfacecolor=BLUE if filled else "white",
                markeredgecolor=BLUE,
                markeredgewidth=1.1 if not filled else 0.6,
            )
            if r["hard"].get("status") == "OPTIMAL":
                # Dedicated left indicator lane so h=0 feasibility never collides with x=0..3 diamonds
                ax.plot(
                    -0.075,
                    y,
                    "s",
                    color=GREEN,
                    mec="white",
                    mew=0.4,
                    ms=4.5,
                    transform=ax.get_yaxis_transform(),
                    clip_on=False,
                    zorder=5,
                )

        if ax is an:
            ax.text(
                -0.075,
                len(pairs) - 0.45,
                "$h{=}0$",
                transform=ax.get_yaxis_transform(),
                ha="center",
                va="bottom",
                fontsize=6.3,
                color=GREEN,
                fontweight="bold",
                clip_on=False,
            )

        ax.set_yticks(range(len(pairs)))
        if ax is aa:
            ax.set_yticklabels([f"{a}\u2013{b}" for a, b in sorted(pairs, key=lambda p: ypos[p])], fontsize=7.2)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlim(0.0, max_x * 1.06)
        ax.set_ylim(-0.55, len(pairs) - 0.45)
        ax.set_xlabel("Bystander region changes")

    styles = [
        (BLUE, "o", "-"),
        (ORANGE, "s", "--"),
        (VERMILLION, "^", "-."),
        (PINK, "v", ":"),
    ]
    nr = [f for f in fr if f["target"] == "NR"]
    max_y_ap = 0.0
    for (col, mk, ls), f in zip(styles, nr):
        pts = [q for q in f["points"] if q.get("cost") is not None]
        xs = [q["h"] for q in pts]
        ys = [100.0 * (q["cost"] - f["c_loc"]) / f["c_loc"] for q in pts]
        max_y_ap = max(max_y_ap, max(ys))
        ap.plot(xs, ys, ls=ls, color=col, lw=1.3, clip_on=False, zorder=3, label=f"{f['a']}\u2013{f['b']}")
        for x, y, q in zip(xs, ys, pts):
            proven = q["status"] == "OPTIMAL"
            ap.plot(
                x,
                y,
                marker=mk,
                ms=4.8,
                ls="none",
                clip_on=False,
                zorder=4,
                markerfacecolor=col if proven else "white",
                markeredgecolor=col,
                markeredgewidth=1.1 if not proven else 0.6,
            )

    ap.set_xlabel(r"Allowed bystander changes, $h$")
    ap.set_ylabel("Excess cost over local optimum (%)")
    ap.set_xlim(0.0, 3.18)
    ap.set_ylim(0.0, max_y_ap * 1.10)
    ap.xaxis.set_major_locator(MaxNLocator(integer=True))
    ap.legend(loc="upper right", fontsize=6.8, handlelength=1.9, labelspacing=0.25)

    handles = [
        Line2D([], [], marker="o", mfc=VERMILLION, mec="white", mew=0.5, ls="none", ms=5.2,
               label="Returned local optimum"),
        Line2D([], [], marker="D", mfc=BLUE, mec=BLUE, ls="none", ms=4.7,
               label=r"Equal-cost safe optimum ($h^\dagger$)"),
        Line2D([], [], marker="D", mfc="white", mec=BLUE, mew=1.1, ls="none", ms=4.7,
               label="Best in 300 s (unproven)"),
        Line2D([], [], marker="s", mfc=GREEN, mec="white", mew=0.4, ls="none", ms=4.5,
               label="Hard Safe feasible (h = 0)"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.05),
        fontsize=6.9,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.185, top=0.86, wspace=0.31)
    fig.savefig(OUT / "fig_safe_frontier.pdf")
    plt.close(fig)
    print("wrote fig_safe_frontier.pdf")


# ---------------------------------------------------------------- ranking rules (Fig. 7)
def fig_heuristics():
    b = load("baseline_results.json")
    c = load("costdp_results.json")
    rng = random.Random(3)
    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(7.0, 2.95), gridspec_kw={"width_ratios": [0.95, 1.65]}
    )
    style_panel(axa, "a", "Agenda-order rule (unit cost)", ygrid=True, bottom_outward=4.0)
    style_panel(axb, "b", "Heterogeneous-cost alliance", ygrid=True, bottom_outward=4.0)

    # Panel a: unit-cost agenda-order excess (%)
    max_a = 0.0
    for i, ds in enumerate(("unga", "uci")):
        ex = [
            100.0 * (r["AR_liu"]["card"] - r["AR_opt"]) / r["AR_opt"]
            for r in b[ds]["rows"]
            if r["AR_opt"] and r["AR_liu"]["reached"]
        ]
        max_a = max(max_a, max(ex))
        col = SERIES[i]
        q1, med, q3 = np.percentile(ex, [25, 50, 75])
        if q3 > q1:
            axa.add_patch(
                Rectangle(
                    (i - 0.22, q1),
                    0.44,
                    q3 - q1,
                    facecolor=to_rgba(col, 0.14),
                    edgecolor=col,
                    lw=0.9,
                    zorder=2,
                )
            )
        xs = [i + rng.uniform(-0.13, 0.13) for _ in ex]
        axa.plot(
            xs,
            ex,
            MARKERS[i],
            mfc=col,
            mec="white",
            mew=0.4,
            ms=3.9,
            alpha=0.82,
            ls="none",
            clip_on=False,
            zorder=3,
        )
        axa.plot([i - 0.22, i + 0.22], [med, med], color=INK, lw=1.35, clip_on=False, zorder=4)
        if max(ex) == 0:
            axa.annotate(
                f"{len(ex)}/{len(ex)} optimal\n(0%)",
                xy=(i, 0.0),
                xytext=(i, 1.6),
                ha="center",
                va="bottom",
                fontsize=6.9,
                color=MUTED,
            )

    axa.set_xticks([0, 1])
    axa.set_xticklabels([f"UNGA\n(n = {len(b['unga']['rows'])})", f"UCI\n(n = {len(b['uci']['rows'])})"])
    axa.set_xlim(-0.55, 1.55)
    axa.set_ylim(0.0, max_a * 1.13)
    axa.set_ylabel("Excess changed issues (%)")

    # Panel b: heterogeneous-cost excess (%)
    methods = [
        ("Conflict-score ranking", BLUE, "o"),
        ("Cost-ratio rule", ORANGE, "s"),
        (r"Cost-FPTAS ($\eta = 1/2$)", GREEN, "^"),
    ]
    positions, data, colors = [], [], []
    max_b = 0.0
    for gi, ds in enumerate(("unga", "uci")):
        rows = b[ds]["rows"]
        csr = [100.0 * (r["ARcost_csr"]["cost"] / r["ARcost_opt"] - 1) for r in rows if r["ARcost_opt"] and r["ARcost_csr"]["reached"]]
        zh = [100.0 * (r["ARcost_zhai"]["cost"] / r["ARcost_opt"] - 1) for r in rows if r["ARcost_opt"] and r["ARcost_zhai"]["reached"]]
        fp = [100.0 * (r["fptas"]["1/2"]["ratio"] - 1) for r in c[ds]["rows"] if r["fptas"]["1/2"]["ratio"] is not None]
        for mi, vals in enumerate((csr, zh, fp)):
            pos = gi * 4 + mi
            positions.append(pos)
            data.append(vals)
            colors.append(methods[mi][1])
            max_b = max(max_b, max(vals))
            xs = [pos + rng.uniform(-0.17, 0.17) for _ in vals]
            axb.plot(
                xs,
                vals,
                methods[mi][2],
                mfc=methods[mi][1],
                mec="white",
                mew=0.35,
                ms=3.3,
                alpha=0.72,
                ls="none",
                clip_on=False,
                zorder=3,
            )

    bp = axb.boxplot(
        data,
        positions=positions,
        widths=0.56,
        showfliers=False,
        patch_artist=True,
        medianprops={"color": INK, "lw": 1.25},
        whiskerprops={"color": MUTED, "lw": 0.8},
        capprops={"color": MUTED, "lw": 0.8},
        boxprops={"lw": 0.9},
        zorder=2,
    )
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(to_rgba(col, 0.14))
        patch.set_edgecolor(col)

    axb.set_xticks([1, 5])
    axb.set_xticklabels([f"UNGA (n = {len(b['unga']['rows'])})", f"UCI (n = {len(b['uci']['rows'])})"])
    axb.set_xlim(-0.7, 6.7)
    axb.set_ylim(0.0, max_b * 1.07)
    axb.set_ylabel("Excess cost over optimum (%)")

    # Framed, despined Nature-style zoomed inset on [0%, 2.0%]
    axin = axb.inset_axes([0.08, 0.43, 0.46, 0.48])
    axin.set_facecolor("white")
    axin.spines["top"].set_visible(False)
    axin.spines["right"].set_visible(False)
    axin.spines["left"].set_linewidth(0.65)
    axin.spines["bottom"].set_linewidth(0.65)
    axin.spines["bottom"].set_position(("outward", 2.5))
    axin.yaxis.grid(True, color=GRID, linewidth=0.45)
    axin.set_axisbelow(True)

    rng_in = random.Random(7)
    in_specs = [
        ("unga", ORANGE, "s", [100.0 * (r["ARcost_zhai"]["cost"] / r["ARcost_opt"] - 1) for r in b["unga"]["rows"] if r["ARcost_opt"] and r["ARcost_zhai"]["reached"]]),
        ("unga", GREEN, "^", [100.0 * (r["fptas"]["1/2"]["ratio"] - 1) for r in c["unga"]["rows"] if r["fptas"]["1/2"]["ratio"] is not None]),
        ("uci", ORANGE, "s", [100.0 * (r["ARcost_zhai"]["cost"] / r["ARcost_opt"] - 1) for r in b["uci"]["rows"] if r["ARcost_opt"] and r["ARcost_zhai"]["reached"]]),
        ("uci", GREEN, "^", [100.0 * (r["fptas"]["1/2"]["ratio"] - 1) for r in c["uci"]["rows"] if r["fptas"]["1/2"]["ratio"] is not None]),
    ]
    for xi, (_, col, mk, vals) in enumerate(in_specs):
        jx = [xi + rng_in.uniform(-0.16, 0.16) for _ in vals]
        axin.plot(jx, vals, mk, mfc=col, mec="white", mew=0.3, ms=2.9, alpha=0.82, ls="none", clip_on=False, zorder=3)
        axin.plot([xi - 0.25, xi + 0.25], [np.median(vals)] * 2, color=INK, lw=1.1, clip_on=False, zorder=4)

    axin.set_xlim(-0.5, 3.5)
    axin.set_xticks([0, 1, 2, 3])
    axin.set_xticklabels(["U-CR", "U-FP", "C-CR", "C-FP"], fontsize=6.4)
    axin.set_ylim(0.0, 2.0)
    axin.set_yticks([0.0, 1.0, 2.0])
    axin.tick_params(axis="both", labelsize=6.5, length=2.6, width=0.65)
    axin.set_title("Zoom: 0\u20132.0%", fontsize=6.9, fontweight="bold", color=MUTED, pad=3)

    fig.legend(
        handles=[
            Line2D([], [], marker=mk, mfc=col, mec="white", mew=0.4, ls="none", ms=4.8, label=lab)
            for lab, col, mk in methods
        ],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.66, -0.05),
        fontsize=7.1,
        columnspacing=1.4,
    )
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.87, wspace=0.23)
    fig.savefig(OUT / "fig_heuristics.pdf")
    plt.close(fig)
    print("wrote fig_heuristics.pdf")


if __name__ == "__main__":
    import sys
    wanted = sys.argv[1:] or ["thresholds", "scaling", "robustness", "safe_frontier", "heuristics"]
    for name in wanted:
        globals()[f"fig_{name}"]()
    print("figures written to", OUT)
