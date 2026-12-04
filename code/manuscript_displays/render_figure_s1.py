#!/usr/bin/env python3
"""Render Supplementary Figure S1 from a locally screened aggregate workbook.

Use the reader-facing Additional file 2 with the disclosure-screened calibration
section. Empty bins and withheld observations leave gaps in both target series.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from openpyxl import load_workbook

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, StrMethodFormatter

INTERNAL = "INTERNAL_COMMON_PAIR"
COMPLETE = "EXTERNAL_FULL_COMMON_PAIR"
EDUCATION = "EXTERNAL_MAPPABLE_EDUCATION_COMMON_PAIR"
PANELS = (
    ("CHARLS", INTERNAL, "BASE"),
    ("CHARLS", INTERNAL, "BASE_SES"),
    ("CHARLS", INTERNAL, "BASE_ACCESS"),
    ("CHARLS", INTERNAL, "FULL"),
    ("ELSA", COMPLETE, "BASE"),
    ("ELSA", EDUCATION, "BASE"),
    ("ELSA", EDUCATION, "BASE_SES"),
    ("HRS", COMPLETE, "BASE"),
    ("HRS", EDUCATION, "BASE"),
    ("HRS", EDUCATION, "BASE_SES"),
)
DOMAINS = {
    INTERNAL: "Complete paired cohort",
    COMPLETE: "Complete paired cohort",
    EDUCATION: "Education-mappable subset",
}
STYLES = {"M": ("#006DA0", "o"), "R": ("#A83E17", "s")}
INK, MUTED = "#172A39", "#486071"
X_LIMIT = (0, 0.65)
Y_LIMIT = (0, 1)
BIN_EDGES = (0, 0.02, 0.05, 0.1, 0.2, 0.4, 1)
FILE_STEM = "FIG_S1_Calibration"
CALIBRATION_SECTION = "Original calibration bins underlying Figure S1"
WORKBOOK_DOMAINS = {
    "CHARLS paired sample": INTERNAL,
    "Complete external paired sample": COMPLETE,
    "Education-mappable external sample": EDUCATION,
}


def calibration_rows(workbook):
    sheet = workbook["S4 Performance"]
    rows = iter(sheet.values)
    for values in rows:
        if values[0] == CALIBRATION_SECTION:
            break
    else:
        raise ValueError("The workbook is missing the screened Figure S1 source section")
    next(rows)  # Source note before the column headers.
    headers = next(rows)
    required = {
        "Cohort", "Evaluation domain", "Predictor set", "Target", "Bin", "Bin low",
        "Bin high", "N", "Events", "Mean predicted probability",
        "Observed event proportion", "95% CI lower", "95% CI upper", "Presentation note",
    }
    if not required.issubset(headers):
        raise ValueError("Use the reader-facing calibration section with disclosure notes")
    for values in rows:
        if values[0] is None:
            break
        yield dict(zip(headers, values, strict=True))


def source_rows(path):
    series = {}
    withheld_elsa = False
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for row in calibration_rows(workbook):
            key = (row["Cohort"], WORKBOOK_DOMAINS[row["Evaluation domain"]],
                   row["Predictor set"], row["Target"])
            bins = series.setdefault(key, {})
            index = int(row["Bin"])
            if index in bins or index not in range(6):
                raise ValueError(f"Duplicate or unexpected bin {index} in {key}")
            if (row["Bin low"], row["Bin high"]) != BIN_EDGES[index:index + 2]:
                raise ValueError(f"Unexpected bin boundaries in {key}, bin {index}")

            n = row["N"]
            observed = row["Observed event proportion"]
            lower, upper = row["95% CI lower"], row["95% CI upper"]
            if "withheld" in str(row["Presentation note"]).casefold():
                if any(value is not None for value in (row["Events"], observed, lower, upper)):
                    raise ValueError(f"Withheld bin in {key} contains observed results or limits")
                withheld_elsa |= key[0] == "ELSA"
                bins[index] = None
            elif n == 0:
                if observed is not None:
                    raise ValueError(f"Empty bin in {key} contains an observed result")
                bins[index] = None
            else:
                mean = row["Mean predicted probability"]
                if not n or observed is None or mean is None:
                    raise ValueError(f"Visible point is missing a value in {key}, bin {index}")
                bins[index] = (mean, observed, lower, upper)
    finally:
        workbook.close()

    expected = {(*panel, target) for panel in PANELS for target in STYLES}
    if set(series) != expected or any(set(bins) != set(range(6)) for bins in series.values()):
        raise ValueError("Figure S1 requires the 10 panels, both targets and all six bin positions")
    if not withheld_elsa:
        raise ValueError("Use the workbook with the reviewed ELSA omissions already applied")
    return series


def plot_target(ax, series, target, panel_index):
    color, marker = STYLES[target]
    x, y, interval_x, low, high = [], [], [], [], []
    for index in range(6):
        point = series[index]
        if point is None:
            x.append(math.nan)
            y.append(math.nan)
            continue
        point_x, point_y, lo, hi = point
        if not (X_LIMIT[0] <= point_x <= X_LIMIT[1] and 0 <= point_y <= 1):
            raise ValueError(f"Point outside displayed probability range in panel {panel_index}")
        x.append(point_x)
        y.append(point_y)
        if (lo is None) != (hi is None):
            raise ValueError(f"Incomplete interval in panel {panel_index}, bin {index}")
        if lo is not None:
            if not 0 <= lo <= hi <= 1:
                raise ValueError(f"Interval outside displayed probability range in panel {panel_index}")
            interval_x.append(point_x)
            low.append(lo)
            high.append(hi)

    # Disable clipping for the cap strokes centered at exactly 0 or 1.
    bars = ax.vlines(interval_x, low, high, color=color, lw=0.8, alpha=0.78,
                     zorder=2, clip_on=False)
    bars.set_gid(f"panel-{panel_index}-{target}-intervals")
    for suffix, endpoints in (("lower", low), ("upper", high)):
        caps, = ax.plot(interval_x, endpoints, linestyle="none", marker="_",
                        color=color, alpha=0.86, ms=4.7, mew=0.9,
                        clip_on=False, zorder=2.1)
        caps.set_gid(f"panel-{panel_index}-{target}-{suffix}-caps")
    series_line, = ax.plot(x, y, color=color, marker=marker, ms=3.1, lw=0.75,
                           markeredgecolor="white", markeredgewidth=0.34,
                           zorder=3, clip_on=False)
    series_line.set_gid(f"panel-{panel_index}-{target}-points")
    return sum(math.isfinite(v) for v in x), len(interval_x)


def render(source, destination):
    data = source_rows(source)
    style = {
        "font.family": "DejaVu Sans", "font.size": 7.6,
        "axes.titlesize": 8.4, "axes.labelsize": 7.6, "xtick.labelsize": 7.2, "ytick.labelsize": 7.2,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": MUTED, "axes.linewidth": 0.55,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 2.4, "ytick.major.size": 2.4,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "labelbias-supp01-rev1",
    }
    n_points = n_intervals = 0
    with mpl.rc_context(style):
        fig, axes = plt.subplots(5, 2, figsize=(170 / 25.4, 210 / 25.4))
        fig.subplots_adjust(left=0.115, right=0.965, bottom=0.077, top=0.902,
                            wspace=0.30, hspace=0.79)
        for i, (ax, key) in enumerate(zip(axes.flat, PANELS, strict=True), 1):
            cohort, domain, block = key
            ax.set_title(f"{cohort} {block}", loc="left", fontweight="bold", pad=15)
            ax.text(0, 1.048, DOMAINS[domain], va="bottom", transform=ax.transAxes,
                    size=7.1, color=MUTED)
            for target in STYLES:
                points, intervals = plot_target(ax, data[(*key, target)], target, i)
                n_points += points
                n_intervals += intervals
            equality, = ax.plot(X_LIMIT, X_LIMIT, color="#758797",
                                linewidth=0.72, linestyle=(0, (3, 2)), zorder=1)
            equality.set_gid(f"panel-{i}-equality")
            ax.set(xlim=X_LIMIT, ylim=Y_LIMIT)
            ax.xaxis.set_major_locator(FixedLocator((0, 0.2, 0.4, 0.6)))
            ax.yaxis.set_major_locator(FixedLocator((0, 0.25, 0.5, 0.75, 1)))
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.spines["bottom"].set_zorder(0.8)
            ax.grid(axis="y", color="#E4EBEF", lw=0.5, zorder=0)
            ax.tick_params(axis="both", pad=2.6)
        handles = [Line2D([], [], color=color, marker=marker, ms=4, lw=0.8, label=target)
                   for target, (color, marker) in STYLES.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.986),
                   frameon=False, ncol=2, columnspacing=2.4, handletextpad=0.5)
        fig.supxlabel("Mean predicted probability", x=0.54, y=0.027, fontsize=8.3)
        fig.supylabel("Observed event proportion", x=0.023, y=0.49, fontsize=8.3)
        fig.canvas.draw()
        # Endpoint positions must have page clearance even with axis clipping disabled.
        for ax in axes.flat:
            _, bottom = ax.transData.transform((0, 0))
            _, top = ax.transData.transform((0, 1))
            assert 4 < bottom < top < fig.bbox.height - 4
        destination.mkdir(parents=True, exist_ok=True)
        metadata = {
            "pdf": {"Title": "Figure S1. Calibration plots", "Subject": "Screened aggregate calibration display."},
            "svg": {"Title": "Figure S1. Calibration plots", "Description": "Screened aggregate calibration display."},
            "png": {"Title": "Figure S1. Calibration plots", "Description": "Screened aggregate calibration display."},
        }
        for suffix, fields in metadata.items():
            fig.savefig(destination / f"{FILE_STEM}.{suffix}", dpi=300, facecolor="white",
                        metadata=fields)
        plt.close(fig)
    print(f"Rendered 10 panels, {n_points} bin points and {n_intervals} anchored intervals")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, required=True, help="Prior disclosure-screened aggregate workbook")
    parser.add_argument("--output-dir", type=Path, required=True, help="Authorized local figure destination")
    args = parser.parse_args()
    render(args.workbook, args.output_dir)
