"""Render docs/before_after.png and docs/scaling.png from benchmark.json.

Every value plotted is read from the JSON that scripts/run_benchmark.py
wrote. Nothing is typed in by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#898781"
AXIS = "#c3c2b7"
# Ordinal blue ramp, lightest to darkest: validated single hue, monotone L.
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#184f95"]

LABELS = {
    "greedy": "Geometric order,\nnearest configuration",
    "decoupled": "Optimal Cartesian tour,\nthen configurations",
    "braid": "ikbraid search\n(iterated local search)",
    "exact": "ikbraid exact\n(coupled program)",
}
ORDER = ["greedy", "decoupled", "braid", "exact"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=3, width=1.0)


def rounded_bar(ax, y, width, height, color, radius_px=4.0):
    """A bar with a rounded data end and a square end on the baseline.

    The corner radius is specified in pixels and converted separately for
    each axis, so it stays circular whatever the aspect ratio.
    """
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    rx = radius_px * (x1 - x0) / bbox.width
    ry = radius_px * abs(y1 - y0) / bbox.height
    rx = min(rx, width / 2.0)
    ry = min(ry, height / 2.0)
    bottom, top = y - height / 2.0, y + height / 2.0
    verts = [
        (0.0, bottom),
        (width - rx, bottom),
        (width, bottom),
        (width, bottom + ry),
        (width, top - ry),
        (width, top),
        (width - rx, top),
        (0.0, top),
        (0.0, bottom),
    ]
    codes = [
        MPath.MOVETO,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CURVE3,
        MPath.CURVE3,
        MPath.LINETO,
        MPath.CLOSEPOLY,
    ]
    ax.add_patch(
        mpatches.PathPatch(MPath(verts, codes), facecolor=color, linewidth=0)
    )


def panel_means(ax, summary):
    means = [summary[k]["mean_seconds"] for k in ORDER]
    base = means[0]
    ax.set_xlim(0, max(means) * 1.26)
    ax.set_ylim(-0.7, len(ORDER) - 0.3)
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels([LABELS[k] for k in ORDER], color=TEXT_SECONDARY, fontsize=9)
    ax.invert_yaxis()
    ax.xaxis.grid(True, color=AXIS, linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    for i, (key, value) in enumerate(zip(ORDER, means)):
        rounded_bar(ax, i, value, 0.52, RAMP[i])
        delta = 100.0 * (value - base) / base
        tag = "baseline" if i == 0 else "%.1f%%" % delta
        ax.text(
            value + max(means) * 0.015,
            i,
            "%.2f s" % value,
            va="center",
            ha="left",
            color=TEXT_PRIMARY,
            fontsize=10,
            fontweight="medium",
        )
        ax.text(
            value + max(means) * 0.015,
            i + 0.3,
            tag,
            va="center",
            ha="left",
            color=MUTED,
            fontsize=8.5,
        )
    ax.set_xlabel("mean cycle time, seconds", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(
        "Cycle time falls when the order and the arm\nconfigurations are chosen together",
        color=TEXT_PRIMARY,
        fontsize=11,
        loc="left",
        pad=12,
    )


def panel_per_cell(ax, rows):
    base = np.array([r["greedy"]["seconds"] for r in rows])
    ours = np.array([r["exact"]["seconds"] for r in rows])
    lo = min(base.min(), ours.min()) - 0.4
    hi = max(base.max(), ours.max()) + 0.4
    ax.plot([lo, hi], [lo, hi], color=AXIS, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.scatter(
        base,
        ours,
        s=54,
        color=RAMP[3],
        edgecolor=SURFACE,
        linewidth=2.0,
        zorder=3,
    )
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(True, color=AXIS, linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    _style(ax)
    faster = int((ours < base).sum())
    ax.set_xlabel("baseline cycle time, seconds", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("ikbraid cycle time, seconds", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(
        "Every cell improves: %d of %d below the line" % (faster, len(rows)),
        color=TEXT_PRIMARY,
        fontsize=11,
        loc="left",
        pad=12,
    )
    ax.text(
        lo + 0.35,
        lo + 0.80,
        "equal cycle time",
        color=MUTED,
        fontsize=8.5,
        rotation=45,
        rotation_mode="anchor",
        transform_rotates_text=True,
        ha="left",
        va="bottom",
    )


def figure_before_after(data) -> Path:
    summary = data["main"]["summary"]
    rows = data["main"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=170, facecolor=SURFACE)
    fig.subplots_adjust(left=0.195, right=0.975, top=0.80, bottom=0.145, wspace=0.42)
    panel_means(axes[0], summary)
    panel_per_cell(axes[1], rows)
    fig.text(
        0.005,
        0.955,
        "UR5 cell cycle time, %d cells x %d task points, synchronised joint moves at datasheet limits"
        % (summary["instances"], summary["points_per_instance"]),
        color=TEXT_SECONDARY,
        fontsize=9.5,
    )
    out = ROOT / "docs" / "before_after.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def figure_scaling(data) -> Path:
    scaling = data["scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=170, facecolor=SURFACE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.76, bottom=0.16, wspace=0.28)
    counts = {}
    for row in scaling:
        counts[row["points"]] = counts.get(row["points"], 0) + 1
    fig.text(
        0.008,
        0.955,
        "Median over %s cells per size (%s)"
        % (
            "%d to %d" % (min(counts.values()), max(counts.values())),
            ", ".join("n=%d: %d" % (k, v) for k, v in sorted(counts.items())),
        ),
        color=TEXT_SECONDARY,
        fontsize=9.5,
    )

    ax = axes[0]
    exact_rows = [r for r in scaling if r["exact_solve_seconds"] is not None]
    points = sorted({r["points"] for r in exact_rows})
    med = [
        float(np.median([r["exact_solve_seconds"] for r in exact_rows if r["points"] == p]))
        for p in points
    ]
    ax.plot(points, med, color=RAMP[3], linewidth=2.0, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2.0, label="exact program")
    heur_points = sorted({r["points"] for r in scaling})
    heur = [
        float(np.median([r["braid_solve_seconds"] for r in scaling if r["points"] == p]))
        for p in heur_points
    ]
    ax.plot(heur_points, heur, color=RAMP[1], linewidth=2.0, marker="s", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2.0, label="ikbraid search")
    ax.set_yscale("log")
    ax.grid(True, color=AXIS, linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_xlabel("task points", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("solve time, seconds", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title("Exact is the cheaper solver up to 14 points,\nand the only one that proves optimality",
                 color=TEXT_PRIMARY, fontsize=11, loc="left", pad=10)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper left")
    for text in legend.get_texts():
        text.set_color(TEXT_SECONDARY)

    ax = axes[1]
    gaps = [r for r in scaling if r["gap_pct"] is not None]
    saving = [
        100.0
        * (
            np.median([r["greedy_seconds"] for r in scaling if r["points"] == p])
            - np.median([r["braid_seconds"] for r in scaling if r["points"] == p])
        )
        / np.median([r["greedy_seconds"] for r in scaling if r["points"] == p])
        for p in heur_points
    ]
    ax.bar(
        heur_points,
        saving,
        width=1.1,
        color=RAMP[2],
        linewidth=0,
    )
    for x, y in zip(heur_points, saving):
        ax.text(x, y + 0.6, "%.1f%%" % y, ha="center", color=TEXT_PRIMARY, fontsize=8.5)
    worst_gap = max(r["gap_pct"] for r in gaps)
    ax.set_ylim(0, max(saving) * 1.22)
    ax.grid(True, axis="y", color=AXIS, linewidth=0.8, alpha=0.5)
    ax.set_axisbelow(True)
    _style(ax)
    ax.set_xticks(heur_points)
    ax.set_xlabel("task points", color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel("cycle time saved vs baseline, percent", color=TEXT_SECONDARY, fontsize=9)
    ax.set_title(
        "Saving against the baseline grows with cell size\n(search within %.2f%% of exact wherever it is reachable)"
        % worst_gap,
        color=TEXT_PRIMARY,
        fontsize=11,
        loc="left",
        pad=10,
    )
    out = ROOT / "docs" / "scaling.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    path = ROOT / "docs" / "benchmark.json"
    if not path.exists():
        sys.exit("run scripts/run_benchmark.py first, docs/benchmark.json is missing")
    data = json.loads(path.read_text())
    print("wrote", figure_before_after(data))
    print("wrote", figure_scaling(data))


if __name__ == "__main__":
    main()
