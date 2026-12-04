"""Render the four revised figures from the archived FIGTAB01 display data."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "labelbias-figtab01-mpl"))
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


INK = "#172A39"
MUTED = "#486071"
GRID = "#DCE5EA"
FILL = "#F0F5F8"
M = "#006DA0"
R = "#A83E17"
BOTH = "#675587"
TARGET_COLORS = {"M": M, "R": R}
TARGET_MARKERS = {"M": "o", "R": "s"}
MODELS = ("B0", "B1", "M1", "M3")
MODEL_MARKERS = {"B0": "o", "B1": "D", "M1": "s", "M3": "^"}
RANK_DIAGNOSTICS = "Supplementary/S02_ORIGINAL_RANK_DIAGNOSTICS.csv"
COHORTS = ("CHARLS", "ELSA", "HRS CORR01")
SCOPES = (("CHARLS", "FULL"), ("CHARLS", "BASE"), ("ELSA", "BASE"), ("HRS CORR01", "BASE"))
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 7.6, "axes.labelsize": 7.6, "axes.titlesize": 8.4,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.linewidth": .55,
    "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "labelbias-figtab01",
}


def source(root, number):
    return pd.read_csv(root / f"Source_Data/FIG{number:02d}_SOURCE_DATA.csv", float_precision="round_trip")


def row(frame, **conditions):
    for col, value in conditions.items():
        frame = frame.loc[frame[col].isna() if value is None else frame[col].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one plotting record for {conditions}, got {len(frame)}")
    return frame.iloc[0]


def figure(height):
    return plt.figure(figsize=(178 / 25.4, height / 25.4))


def panel(fig, letter, title, x, y):
    fig.text(x, y, letter, size=11.6, weight="bold", va="center")
    fig.text(x + .033, y, title, size=9.5, weight="bold", va="center")


def plain_axes(fig, bounds):
    ax = fig.add_axes(bounds)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return ax


def h_rule(ax, y, color=GRID, lw=.55, end=1, start=0):
    ax.plot([start, end], [y, y], color=color, lw=lw, clip_on=False)


def grid_x(ax, hide_left=True):
    ax.grid(axis="x", color=GRID, linewidth=.55)
    ax.tick_params(axis="y", length=0)
    if hide_left:
        ax.spines["left"].set_visible(False)


def box(ax, x, y, w, h, text, color=MUTED, face="white", size=7.4, weight="normal"):
    ax.add_patch(Rectangle((x, y), w, h, edgecolor=color, facecolor=face, linewidth=.65))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", size=size, weight=weight)


def arrow(ax, x1, y1, x2, y2, end=True):
    if end:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=.72, color=MUTED, shrinkA=0, shrinkB=0, mutation_scale=7))
    else:
        ax.plot([x1, x2], [y1, y2], lw=.72, color=MUTED, solid_capstyle="butt")


def fig1(root):
    data = source(root, 1)
    fig = figure(153)
    panel(fig, "A", "Longitudinal prediction cohorts", .046, .956)
    ax = plain_axes(fig, [.046, .706, .910, .215])
    columns = [
        (.012, "Cohort and waves"),
        (.275, "Nominal\nfollow-up"),
        (.444, "Baseline eligible\nM−/R−"),
        (.590, "Paired\npopulation"),
        (.708, "M events"),
        (.810, "R events"),
        (.938, "Places\nper list"),
    ]
    ax.add_patch(Rectangle((0, .69), 1, .29, facecolor=FILL, linewidth=0))
    for i, (x, label) in enumerate(columns):
        ax.text(x, .83, label, va="center", ha="left" if i == 0 else "center", size=7.2, weight="bold")
    roles = {}
    for y, name in zip([.58, .36, .14], COHORTS, strict=True):
        d = data.loc[data.cohort.eq(name) & data.panel.eq("A")].set_index("metric")
        eligible = d.loc["baseline_eligible"]
        roles[name] = eligible.display_role
        ax.text(columns[0][0], y + .042, eligible.display_cohort, size=8, va="center", weight="bold")
        ax.text(columns[0][0], y - .064, eligible.wave_window, size=7.1, va="center", color=MUTED)
        values = [f"~{eligible.horizon_years:.0f} years",
                  *(f"{d.loc[key, 'estimate']:,.0f}" for key in ["baseline_eligible", "paired_prediction",
                                                                  "M_events", "R_events", "capacity"])]
        for i, ((x, _), val) in enumerate(zip(columns[1:], values, strict=True)):
            color = {3: M, 4: R}.get(i, INK)
            ax.text(x, y, val, ha="center", va="center", size=8.1, color=color, weight="semibold" if i == 2 else "normal")
        h_rule(ax, y - .110)
    for y, role in zip([.678, .653], [roles["CHARLS"], roles["ELSA"]], strict=True):
        fig.text(.054, y, role, size=7.3, color=MUTED)
    panel(fig, "B", "Paired target-specific prediction", .046, .618)
    ax = plain_axes(fig, [.046, .360, .910, .220])
    box(ax, 0, .055, .448, .90, "", color=GRID, face=FILL)
    ax.text(.025, .805, "Shared design within each comparison", size=8.0, weight="bold", va="center")
    for yy, label in zip([.65, .52, .39, .26, .13], [
        "Participants", "Baseline predictors", "Training-partition preprocessing",
        "Grouped validation folds (CHARLS)", "Ridge logistic model specification",
    ], strict=True):
        ax.text(.030, yy, label, va="center", size=7.35)
    arrow(ax, .448, .50, .516, .50, end=False)
    arrow(ax, .516, .756, .516, .244, end=False)
    arrow(ax, .516, .756, .566, .756)
    arrow(ax, .516, .244, .566, .244)
    for y, c, target in [(.555, M, "M"), (.044, R, "R")]:
        definition = row(data, panel="B", metric=f"target_{target}")
        box(ax, .566, y, .434, .40, "", color=c)
        ax.text(.589, y + .298, f"{target} training target", weight="bold", size=8.0, color=c, va="center")
        body = definition.label_text
        if pd.notna(definition.definition_text):
            body = f"{body}\n{definition.definition_text}"
        ax.text(.589, y + .134, body, size=7.05, va="center", linespacing=1.2)
    fig.text(.054, .337, "SBP, systolic blood pressure. DBP, diastolic blood pressure.",
             size=7.3, color=MUTED)
    panel(fig, "C", "Sources of variation and evaluation of fixed-capacity prioritization", .046, .272)
    ax = plain_axes(fig, [.046, .055, .910, .168])
    box(ax, .001, .574, .209, .365, "Prediction target\nvariation", face=FILL)
    box(ax, .001, .061, .209, .365, "Training-sample\nvariation", face=FILL)
    arrow(ax, .210, .755, .241, .755, end=False)
    arrow(ax, .210, .242, .241, .242, end=False)
    arrow(ax, .241, .755, .241, .242, end=False)
    arrow(ax, .241, .50, .275, .50)
    steps = [( .275, .148, "Predicted risks\nand rankings"),
             ( .456, .136, "Top-K\nselection"), ( .625, .169, "Membership and\nevent capture"),
             ( .827, .173, "Mitigation\nevaluation")]
    for i, (x, w, title) in enumerate(steps):
        box(ax, x, .305, w, .39, title, size=7.1)
        if i:
            start = steps[i - 1][0] + steps[i - 1][1]
            arrow(ax, start, .50, x, .50)
    return fig


def fig2(root):
    data = source(root, 2)
    fig = figure(161)
    panel(fig, "A", "Paired risk rankings", .045, .952)
    q = row(data, panel="A", metric="spearman_rho")
    fig.text(.108, .898, f"Spearman ρ = {q.estimate:.3f}  [95% CI {q.lower:.3f}–{q.upper:.3f}]",
             size=7.6)
    ranks = pd.read_csv(root / RANK_DIAGNOSTICS, float_precision="round_trip")
    ranks = ranks.loc[ranks.dataset.eq("CHARLS") & ranks.domain.eq("INTERNAL_COMMON_PAIR") & ranks.block.eq("FULL")]
    ax = fig.add_axes([.114, .449, .376, .356])
    ys = [4, 3, 2, 1, 0]
    for y, quantile in zip(ys, [.05, .25, .5, .75, .95], strict=True):
        z = row(ranks, metric="rank_percentile_movement_q" + str(quantile))
        if z.N != 5303 or z.valid_bootstrap_N != 200:
            raise ValueError("Figure 2A requires the frozen CHARLS FULL rank summary")
        estimate, low, high = (100 * value for value in (z.value, z.CI95_low, z.CI95_high))
        if not np.isfinite((estimate, low, high)).all() or not low <= estimate <= high:
            raise ValueError("Figure 2A requires a valid frozen interval for every quantile")
        ax.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]], fmt="D",
                    color=BOTH, capsize=2.4, lw=1.1, ms=4.3)
    ax.axvline(0, color=MUTED, lw=.75, ls=(0, (3, 2)))
    ax.set(xlim=(-40, 40), ylim=(-.55, 4.55), xticks=[-40, -20, 0, 20, 40], yticks=ys,
           yticklabels=["5th", "25th", "50th", "75th", "95th"],
           xlabel="R minus M percentile rank (points)")
    ax.grid(axis="x", color=GRID, lw=.55)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    fig.text(.108, .844, "Quantiles of the within-person rank difference", size=7.45, weight="bold")
    fig.text(.108, .361, "Points and 95% bootstrap CIs use the original\nCHARLS FULL grouped cross-fitted scores.",
             size=7.0, color=MUTED, va="top")
    panel(fig, "B", "Fixed-capacity membership", .535, .952)
    ax = fig.add_axes([.674, .744, .275, .125])
    settings = dict(cohort="CHARLS", predictor_set="FULL", panel="B")
    k = row(data, metric="shared", **settings).capacity
    fig.text(.568, .887, f"CHARLS FULL · {k:.0f} places per list", weight="bold", size=7.8)
    shared = row(data, metric="shared", **settings).estimate
    for yy, target in [(1, "M"), (0, "R")]:
        unique = row(data, metric=f"{target}_only", **settings).estimate
        ax.barh(yy, shared, height=.60, color=BOTH)
        ax.barh(yy, unique, left=shared, height=.60, color=TARGET_COLORS[target])
        ax.text(shared / 2, yy, f"{shared:.0f} shared", ha="center", va="center", color="white", size=7.0)
        ax.text(shared + unique / 2, yy, f"{unique:.0f} only", ha="center", va="center", color="white", size=6.75)
    ax.set(xlim=(0, k), ylim=(-.55, 1.55), yticks=[1, 0], yticklabels=["M list", "R list"], xticks=[])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax = fig.add_axes([.679, .452, .219, .226])
    scope_labels = []
    for i, (name, block) in enumerate(SCOPES):
        z = row(data, panel="B", metric="overlap", cohort=name, predictor_set=block)
        scope_labels.append(f"{z.display_cohort} {block}")
        y = 3 - i
        if pd.notna(z.lower):
            ax.errorbar(100 * z.estimate, y, xerr=[[100 * (z.estimate-z.lower)], [100 * (z.upper-z.estimate)]],
                        color=BOTH, fmt="D", markersize=4, lw=1.0, capsize=2.4)
        else:
            ax.scatter(100 * z.estimate, y, marker="D", facecolors="white", edgecolors=BOTH, linewidths=.9, s=15, zorder=3)
        ax.text(1.095, y, f"{z.numerator:.0f}/{z.denominator:.0f}", transform=ax.get_yaxis_transform(),
                size=7.1, va="center")
    ax.set(xlim=(0, 100), ylim=(-.56, 3.56), xticks=[0, 50, 100], yticks=[3, 2, 1, 0],
           yticklabels=scope_labels,
           xlabel="Shared / K (%)")
    grid_x(ax)
    fig.text(.574, .381, "CHARLS FULL whisker shows the 95% bootstrap CI.\nBASE estimates are descriptive.",
             size=7.0, va="top", color=MUTED)
    panel(fig, "C", "Membership overlap under historical training perturbations", .045, .302)
    ax = fig.add_axes([.306, .073, .405, .169])
    ax.axvline(100 * shared / k, color=MUTED, lw=.7, linestyle=(0, (3, 2)))
    labels = []
    for y, (target, label, color, marker) in zip([2, 1, 0], [
        ("M", "M–M independent refits", M, "o"), ("R", "R–R independent refits", R, "s"),
        ("M_vs_R", "M–R matched perturbations", BOTH, "D"),
    ], strict=True):
        q = row(data, panel="C", metric="overlap", target=target)
        labels.append(f"{label}  (n={q.uncertainty_n:.0f})")
        ax.hlines(y, q.lower, q.upper, color=color, lw=2.15)
        ax.plot(q.estimate, y, marker, color=color, markeredgecolor="white", markeredgewidth=.4, ms=5.1)
        ax.text(1.11, y, f"{q.estimate:.2f}%  [{q.lower:.2f}–{q.upper:.2f}]",
                transform=ax.get_yaxis_transform(), size=7.2, va="center")
    ax.text(1.11, 1.055, "Mean [empirical P5–P95]", transform=ax.transAxes, size=7.0, weight="bold")
    ax.plot([1.055, 1.099], [-.008, -.008], color=MUTED, lw=.7, linestyle=(0, (3, 2)),
            transform=ax.transAxes, clip_on=False)
    ax.text(1.11, -.025, f"Original M–R overlap ({100*shared/k:.1f}%)",
            transform=ax.transAxes, size=7.0, color=MUTED)
    ax.set(xlim=(0, 100), ylim=(-.55, 2.55), xticks=[0, 25, 50, 75, 100], yticks=[2, 1, 0],
           yticklabels=labels, xlabel="Shared / K (%)")
    grid_x(ax)
    return fig


def signed(v, decimals=0):
    if abs(v) < .5 * 10**(-decimals):
        return f"{0:.{decimals}f}"
    return f"{v:+.{decimals}f}".replace("-", "−")


def fig3(root):
    data = source(root, 3)
    fig = figure(178)
    panel(fig, "A", "List places replaced", .046, .962)
    ax = fig.add_axes([.31, .764, .603, .145])
    for y, (key, c) in enumerate([("R refitting", R), ("M refitting", M), ("Target switch", BOTH)]):
        v = row(data, panel="A", metric="replaced_places", comparison=key).estimate
        ax.barh(y, v, color=c, height=.45)
        ax.annotate(f"{v:.0f}" if key == "Target switch" else f"{v:.2f}", (v, y), (5, 0),
                    textcoords="offset points", va="center", size=7.9, weight="semibold")
    ax.set(xlim=(0, 200), ylim=(-.5, 2.5), yticks=[2, 1, 0],
           yticklabels=["Target switch (1 comparison)", "M refitting\nMean of 25 independent pairs",
                        "R refitting\nMean of 25 independent pairs"],
           xticks=np.arange(0, 201, 50), xlabel="Replaced places in one 531-person list")
    grid_x(ax)
    panel(fig, "B", "Net capture difference and event identity turnover", .046, .682)
    keys = [
        Line2D([0], [0], marker="o", mfc="white", mec=INK, ms=4.9, linestyle="none",
               label="Absolute net capture difference"),
        Line2D([0], [0], marker="D", mfc=INK, mec=INK, ms=4.7, linestyle="none",
               label="Event-positive individuals unique to either list"),
    ]
    fig.legend(handles=keys, loc="center", bbox_to_anchor=(.621, .634), fontsize=7.35, frameon=False,
               ncols=2, handletextpad=.28, columnspacing=1.2)
    ax = fig.add_axes([.338, .386, .601, .214])
    entries = [("Target switch", "M", 3.48), ("Target switch", "R", 2.48),
               ("M refitting", "M", 1.11), ("R refitting", "R", .10)]
    ax.axhline(1.78, color=GRID, lw=.55)
    for comparison, target, y in entries:
        label = target
        if comparison == "Target switch":
            q = row(data, panel="B", target=target, comparison=comparison, metric="net_capture_difference")
            label += f" ({signed(q.estimate)})"
        color = TARGET_COLORS[target]
        n = row(data, panel="B", target=target, comparison=comparison, metric="absolute_capture_difference").estimate
        t = row(data, panel="B", target=target, comparison=comparison, metric="event_identity_turnover").estimate
        ax.text(-.028, y, label, transform=ax.get_yaxis_transform(), va="center", ha="right",
                size=7.6, color=color, weight="bold")
        ax.hlines(y, n, t, color=color, alpha=.35, linewidth=1.1)
        ax.plot(n, y, "o", mfc="white", mec=color, mew=1.05, ms=5.2, zorder=3)
        ax.plot(t, y, "D", color=color, ms=5, zorder=3)
        fmt = ".0f" if comparison == "Target switch" else ".2f"
        ax.annotate(f"{n:{fmt}}", (n, y), (-4, 5), textcoords="offset points", ha="center", size=7.3, color=color)
        ax.annotate(f"{t:{fmt}}", (t, y), (5, 0), textcoords="offset points", va="center", size=7.6, color=color)
    for y, name in [(2.98, "M-to-R target switch\nOne comparison"), (.60, "Same-target refitting\nMean of 25 pairs")]:
        ax.text(-.487, y, name, transform=ax.get_yaxis_transform(), va="center", size=7.6)
    ax.set(xlim=(0, 88), ylim=(-.45, 4.15), xticks=[0, 20, 40, 60, 80], yticks=[], xlabel="Observed events, n")
    grid_x(ax)
    panel(fig, "C", "Capture differences and event denominators", .046, .298)
    dots = data.loc[data.panel.eq("C") & data.metric.eq("absolute_capture_difference") & data.refit_pair.notna()]
    max_stack = int(dots.groupby(["target", "estimate"]).size().max())
    for i, target in enumerate(["M", "R"]):
        ax = fig.add_axes([.098 + i * .225, .079, .186, .143])
        amounts = dots.loc[dots.target.eq(target)].sort_values(["estimate", "refit_pair"])
        ax.scatter(amounts.estimate, amounts.groupby("estimate").cumcount() + 1, color=TARGET_COLORS[target],
                   marker=TARGET_MARKERS[target], s=10, linewidths=0, gid=f"capture-pairs-{target}")
        ax.set(xlim=(-.5, 10.5), ylim=(0, max_stack+.58), xticks=np.arange(0, 11, 2),
               yticks=np.arange(0, max_stack + 1, 2))
        if i == 0:
            ax.set_ylabel("Pairs")
        else:
            ax.tick_params(labelleft=False)
        ax.text(.5, 1.07, target, transform=ax.transAxes, ha="center", color=TARGET_COLORS[target],
                size=8.0, weight="bold")
        ax.grid(axis="y", color=GRID, linewidth=.55)
    fig.text(.303, .034, "Absolute observed capture difference, n", size=7.55, ha="center")
    ax = plain_axes(fig, [.548, .084, .404, .175])
    ax.add_patch(Rectangle((0, .74), 1, .22, facecolor=FILL, linewidth=0))
    cols = [.02, .738, .902]
    for x, label, color in zip(cols, ["Metric", "M", "R"], [INK, M, R], strict=True):
        ax.text(x, .845, label, ha="left" if x == cols[0] else "center", va="center", size=7.5, weight="bold", color=color)
    for y, metric, text, places in [
        (.63, "total_events", "Total observed events", 0),
        (.41, "absolute_capture_difference_mean", "Mean absolute count difference", 2),
        (.17, "absolute_recall_difference_mean", "Mean absolute recall difference, pp", 3),
    ]:
        ax.text(cols[0], y, text, size=7.05, va="center")
        for x, target in zip(cols[1:], ["M", "R"], strict=True):
            v = row(data, panel="C", target=target, metric=metric).estimate
            ax.text(x, y, f"{v:.{places}f}", size=7.6, ha="center", va="center")
        h_rule(ax, y - .11)
    return fig


def fig4(root):
    data = source(root, 4)
    fig = figure(206)
    panel(fig, "A", "Decision-level mitigation by equal-weight rank fusion", .044, .963)
    fig.text(.077, .927, "Each contrast uses the original list for the evaluated outcome.", size=7.5, color=MUTED)
    ax = fig.add_axes([.246, .701, .445, .188])
    ax.axvline(0, color=MUTED, lw=.8)
    for i, (name, block) in enumerate(SCOPES):
        yy = 7 - 2 * i
        scope = row(data, panel="A", metric="recall_change", cohort=name, predictor_set=block, target="M")
        ax.text(-.445, yy - .50, f"{scope.display_cohort}\n{block}", transform=ax.get_yaxis_transform(),
                va="center", size=7.45)
        if i:
            ax.axhline(yy + 1.50, color=GRID, lw=.5)
        for j, target in enumerate(["M", "R"]):
            y = yy - j
            q = row(data, panel="A", metric="recall_change", cohort=name, predictor_set=block, target=target)
            c = TARGET_COLORS[target]
            ax.text(-.055, y, target, transform=ax.get_yaxis_transform(), ha="right", va="center", color=c, weight="bold")
            if pd.notna(q.lower):
                ax.errorbar(q.estimate, y, xerr=[[q.estimate-q.lower], [q.upper-q.estimate]],
                            color=c, fmt=TARGET_MARKERS[target], markersize=4.25, lw=.93, capsize=2.1)
            else:
                ax.plot(q.estimate, y, marker=TARGET_MARKERS[target], mec=c, mfc="white", mew=1.0, ms=4.6)
            ax.text(1.205, y, signed(q.numerator), transform=ax.get_yaxis_transform(), va="center", ha="center", size=7.65)
            ax.text(1.459, y, signed(q.estimate, 2), transform=ax.get_yaxis_transform(), va="center", ha="center", size=7.65)
    for x, title in [(1.205, "Δ Events"), (1.459, "Δ Recall, pp")]:
        ax.text(x, 1.043, title, transform=ax.transAxes, ha="center", size=7.3, weight="bold")
    ax.set(xlim=(-6.5, 6.5), xticks=[-6, -4, -2, 0, 2, 4, 6], ylim=(-.7, 7.7), yticks=[],
           xlabel="Change in recall, percentage points")
    grid_x(ax)
    fig.text(.077, .631, "BASE whiskers show conditional 95% paired cluster-bootstrap CIs. FULL shows point estimates.",
             size=7.05, color=MUTED)

    panel(fig, "B", "Model-level membership stability", .044, .589)
    fig.text(.077, .560, "CHARLS FULL, 25 independent refit pairs per target", size=7.25, color=MUTED)
    for i, target in enumerate(["M", "R"]):
        ax = fig.add_axes([.148 + i*.418, .411, .265, .116])
        c = TARGET_COLORS[target]
        ax.text(.50, 1.055, f"{target} target", transform=ax.transAxes, ha="center", weight="bold", color=c, size=8.0)
        for j, model in enumerate(MODELS):
            y = 3 - j
            q = row(data, panel="B", metric="mean_overlap", target=target, model=model)
            ax.hlines(y, q.lower, q.upper, color=c, lw=1.85, alpha=.73)
            ax.scatter(q.estimate, y, marker=MODEL_MARKERS[model], color=c,
                       edgecolors="white", linewidths=.45, s=24, zorder=4)
            ax.text(1.047, y, f"{q.estimate:.3f}", transform=ax.get_yaxis_transform(), va="center", size=7.4)
        ax.set(xlim=(0, 100), xticks=[0, 50, 100], ylim=(-.53, 3.53),
               yticks=[3, 2, 1, 0] if i == 0 else [])
        if i == 0:
            ax.set_yticklabels(MODELS)
        grid_x(ax)
    fig.text(.50, .365, "Shared / K (%) with empirical P5–P95", ha="center", size=7.6)

    panel(fig, "C", "R event capture and prediction error", .044, .325)
    ax = plain_axes(fig, [.047, .081, .912, .207])
    columns = [.012, .337, .429, .522, .615, .755, .918]
    ax.add_patch(Rectangle((0, .834), 1, .165, facecolor=FILL, linewidth=0))
    for i, (x, label) in enumerate(zip(columns, ["Metric", *MODELS, "M1 − B1", "M3 − B1"], strict=True)):
        ax.text(x, .917, label, va="center", ha="left" if i == 0 else "center", weight="bold", size=8.45)
    specs = [
        (.736, "Mean capture, events", "mean_observed_capture", 2),
        (.548, "Capture SD, events", "capture_SD", 2),
        (.358, "Mean absolute pair\ndifference, events", "mean_absolute_capture_difference", 2),
        (.165, "Mean log loss", "mean_log_loss", 6),
    ]
    for y, title, metric, decimals in specs:
        ax.text(columns[0], y, title, size=8.15, va="center", linespacing=1.07)
        for x, model in zip(columns[1:5], MODELS, strict=True):
            q = row(data, panel="C", metric=metric, comparison="Model estimate", model=model)
            ax.text(x, y, f"{q.estimate:.{decimals}f}", size=8.15, va="center", ha="center")
        for x, model in zip(columns[5:], ["M1", "M3"], strict=True):
            q = row(data, panel="C", metric=metric, comparison="Candidate minus B1", model=model)
            label = signed(q.estimate, decimals)
            if metric == "mean_log_loss":
                label = f"{compact_exponent(q.estimate, True)}\n({compact_exponent(q.mcse)})"
            elif pd.notna(q.mcse):
                label += f" ({q.mcse:.{decimals}f})"
            ax.text(x, y, label, size=8.05, va="center", ha="center", linespacing=1.03)
        h_rule(ax, y - .097)
    fig.text(.054, .061, "Parentheses show Monte Carlo SEs for matched mean differences.",
             size=7.4, color=MUTED)
    fig.text(.054, .041, "Capture SD contrasts are descriptive.", size=7.4, color=MUTED)
    return fig


def compact_exponent(value, with_sign=False):
    mantissa, exponent = (f"{value:+.2e}" if with_sign else f"{value:.1e}").split("e")
    return f"{mantissa}e{int(exponent)}".replace("-", "−")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Built FIGTAB01 directory")
    parser.add_argument("--figures", nargs="+", type=int, choices=(1, 2, 3, 4),
                        default=(1, 2, 3, 4), help="Figure numbers to render")
    args = parser.parse_args()
    if 2 in args.figures and not (args.output / RANK_DIAGNOSTICS).is_file():
        parser.error(f"Figure 2 requires the frozen aggregate rank diagnostics at {RANK_DIAGNOSTICS}.")
    (args.output / "Main_Figures").mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        for number, (name, draw) in enumerate(zip([
            "FIG01_Study_design", "FIG02_Rankings_and_membership",
            "FIG03_Membership_and_event_capture", "FIG04_Mitigation_tradeoffs",
        ], [fig1, fig2, fig3, fig4], strict=True), start=1):
            if number not in args.figures:
                continue
            fig = draw(args.output)
            for ext in ("svg", "pdf", "png"):
                destination = args.output / "Main_Figures" / f"{name}.{ext}"
                metadata = {"pdf": {"CreationDate": None}, "svg": {"Date": None}, "png": {}}[ext]
                fig.savefig(destination, dpi=300, metadata=metadata)
            plt.close(fig)
    print(f"Rendered figures {sorted(set(args.figures))} at 178 mm with Matplotlib {mpl.__version__}.")


if __name__ == "__main__":
    main()
