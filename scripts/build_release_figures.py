"""Build minimal, docs-native release figures from measured 2.0 benchmarks.

Reads ``docs/_static/pyphi-2.0-metrics.json`` (produced by
``scripts/benchmark_2_0_release.py``) and emits:

1. ``docs/_static/whats-new-performance.svg`` and ``.png``:
   A three-panel scientific figure matching ``docs/matplotlib.rc`` (exact
   system SIA scaling through 16 units, measured workload speedups over
   the recorded baseline, and approximations for large systems). The SVG is
   transparent with mid-grey text for both light and dark documentation
   themes; the PNG is rendered on an opaque white ground (``#ffffff``) with
   print-contrast ink for standalone sharing.
2. ``docs/_static/pyphi-social-card.png``:
   An evergreen 1280 x 640 OpenGraph / GitHub social preview card on the
   documentation's warm paper ground (``#fbfaf7``), pairing the PyPhi wordmark
   with the real 5-unit IIT 4.0 Figure 7 substrate and its computed
   31-distinction Φ-structure.
"""

from __future__ import annotations

import argparse
import json
import math
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.offsetbox import OffsetImage
from matplotlib.patches import Circle
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import Polygon
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "docs" / "_static"
METRICS_PATH = STATIC_DIR / "pyphi-2.0-metrics.json"
LOGO_PATH = STATIC_DIR / "pyphi-logo-text-noborder-776x196.png"

# Documentation design tokens (from docs/_static/custom.css and docs/matplotlib.rc)
PAPER = "#fbfaf7"
INK = "#1d1f22"
MUTED = "#5b6068"
FAINT = "#8d939c"
MID_GREY = "#80858c"
RULE = "#d5d1c8"
TEAL = "#007c85"
BLUE = "#0072B2"
VERMILION = "#d55c00"
CAUSE = VERMILION
EFFECT = "#009e73"

WORKLOAD_ORDER = [
    ("estimate_analysis", "Cost estimate, 10 units"),
    ("state_reachable", "Reachability check, 26 units"),
    ("analytical_differentiation", "Differentiation, 16 structures"),
    ("richness", "Perceptual richness"),
    ("macro_sequences", "Macro unit sequences"),
    ("factored_row", "Factored TPM row, 63 units"),
    ("provenance", "Provenance capture"),
    ("ces_fig6d", "Cause\u2013effect structure, 6 units"),
    ("plot_ces_matrix", "Cause\u2013effect structure plot"),
    ("ces_fig7", "Cause\u2013effect structure, 5 units"),
]


# Commits that are better known by another name.
RELEASES = {
    "4ebee8686d703e68e602f74236b8a600b55247f8": "2.0.0rc4",
    "bffcf18ead745db4f426e7589983766f750c9760": "main, 26 December 2026",
}


def _baseline_label(metrics: dict[str, Any]) -> str:
    """Use the measured revisions when a report reuses older baseline runs."""
    commits = {
        run["commit"]
        for run in metrics.get("raw_runs", ())
        if run.get("tree") == "baseline" and run.get("commit")
    }
    if len(commits) > 1:
        return "mixed baselines"
    commit = next(iter(commits), metrics["trees"]["baseline"]["commit"])
    return RELEASES.get(commit, commit[:8])


def _generated_at(metrics: dict[str, Any]) -> str:
    """Read the harness start time or the archived chart's refresh timestamp."""
    generated = metrics["generated"]
    return generated["started_utc"] if isinstance(generated, dict) else generated


def _load_font(font_dir: Path | None) -> str:
    sans = "DejaVu Sans"
    if font_dir and font_dir.is_dir():
        for ttf in sorted(font_dir.glob("*.ttf")):
            fm.fontManager.addfont(str(ttf))
        families = {f.name for f in fm.fontManager.ttflist}
        if "IBM Plex Sans" in families:
            sans = "IBM Plex Sans"
    return sans


def _fmt_time(seconds: float) -> str:
    if seconds < 1e-3:
        return f"{seconds * 1e6:.1f} µs"
    if seconds < 1.0:
        ms = seconds * 1e3
        return (
            f"{ms:.2f} ms"
            if ms < 10
            else (f"{ms:.1f} ms" if ms < 100 else f"{ms:.0f} ms")
        )
    if seconds < 90.0:
        return f"{seconds:.2f} s" if seconds < 10 else f"{seconds:.1f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f} min"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.1f} h"
    return f"{seconds / 86400.0:.2f} d"


def _fmt_speedup(x: float) -> str:
    if x >= 1e6:
        return f"{x / 1e6:.1f} million×"
    if x >= 1000:
        return f"{round(x, -2):,.0f}×" if x >= 10000 else f"{round(x, -1):,.0f}×"
    if x >= 100:
        return f"{x:,.0f}×"
    if x >= 10:
        return f"{x:.0f}×"
    return f"{x:.1f}×"


def _fmt_count(n: int) -> str:
    if n >= 1_000_000_000_000:
        val = n / 1_000_000_000_000
        return f"{val:.0f}T" if val >= 10 else f"{val:.1f}T"
    if n >= 1_000_000_000:
        val = n / 1_000_000_000
        return f"{val:.0f}B" if val >= 10 else f"{val:.1f}B"
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{val:.0f}M" if val >= 10 else f"{val:.1f}M"
    if n >= 1_000:
        val = n / 1_000
        return f"{val:.0f}K" if val >= 10 else f"{val:.1f}K"
    return str(n)


FRONTIER_LABELS = {
    "ub_sia_ring_100": "φₛ, ring of 100 units",
    "ub_sia_grid_64": "φₛ, grid of 8 × 8 units",
    "ub_sia_ring_200": "φₛ, ring of 200 units",
    "scoped_ces_ring_200": "Φ up to pairs of units, ring of 200",
    "scoped_dists_grid_225": "Φ up to pairs of units, 15 × 15 grid",
}


def _frontier_note(item: dict[str, Any]) -> str:
    info = item.get("info", {})
    sec = _fmt_time(float(item["seconds"]))
    if "distinctions" in info:
        return f"{sec}  ({info['distinctions']:,} distinctions)"
    return sec


def _draw_workloads_panel(
    ax2: Any,
    w_rows: list[tuple[str, float, float, float]],
    *,
    baseline: str,
    title_col: str,
    label_col: str,
    curve_col: str,
    grid_alpha: float,
) -> None:
    """Draw Panel B: time ratios for workloads with completed measurements."""
    y_pos = np.arange(len(w_rows))[::-1]
    ax2.set_xscale("log")
    ax2.set_xlim(1.0, max(2.0e5, 1.5 * w_rows[0][1]))
    ax2.set_ylim(-0.65, len(w_rows) - 0.35)
    for spine in ("top", "right", "left"):
        ax2.spines[spine].set_visible(False)
    ax2.spines["bottom"].set_linewidth(0.8)
    ax2.xaxis.grid(True, color=curve_col, alpha=grid_alpha, linewidth=0.6)
    ax2.set_axisbelow(True)

    for y, (_label, sp, before_s, after_s) in zip(y_pos, w_rows, strict=True):
        ax2.hlines(y, 1.0, sp, color=BLUE, alpha=0.45, linewidth=1.7, zorder=2)
        ax2.scatter([sp], [y], color=BLUE, s=36, zorder=3)
        ax2.text(
            1.035,
            y,
            _fmt_speedup(sp),
            transform=ax2.get_yaxis_transform(),
            fontsize=8.9,
            fontweight="semibold",
            color=title_col,
            va="center",
            ha="left",
            clip_on=False,
        )
        ax2.text(
            1.31,
            y,
            f"{_fmt_time(before_s)} to {_fmt_time(after_s)}",
            transform=ax2.get_yaxis_transform(),
            fontsize=8.5,
            color=label_col,
            va="center",
            ha="left",
            clip_on=False,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in w_rows], fontsize=8.9, color=label_col)
    ax2.tick_params(axis="y", length=0, pad=6)
    ax2.set_xticks([1, 10, 100, 1000, 10000])
    ax2.set_xticklabels(["1×", "10×", "100×", "1,000×", "10,000×"], fontsize=8.6)
    ax2.minorticks_off()
    ax2.set_xlabel(f"Speedup over {baseline} (1 core)", fontsize=9.1, labelpad=5)


def _draw_frontier_panel(
    ax3: Any,
    frontier_sorted: list[dict[str, Any]],
    *,
    title_col: str,
    label_col: str,
    curve_col: str,
    grid_alpha: float,
) -> None:
    """Draw Panel C: approximations for large systems."""
    fy_pos = np.arange(len(frontier_sorted))[::-1]
    ax3.set_xscale("log")
    ax3.set_xlim(0.5, 600.0)
    ax3.set_ylim(-0.65, len(frontier_sorted) - 0.35)
    for spine in ("top", "right", "left"):
        ax3.spines[spine].set_visible(False)
    ax3.spines["bottom"].set_linewidth(0.8)
    ax3.xaxis.grid(True, color=curve_col, alpha=grid_alpha, linewidth=0.6)
    ax3.set_axisbelow(True)

    for y, item in zip(fy_pos, frontier_sorted, strict=True):
        sec = float(item["seconds"])
        ax3.hlines(y, 0.5, sec, color=TEAL, alpha=0.45, linewidth=1.7, zorder=2)
        ax3.scatter([sec], [y], color=TEAL, s=36, zorder=3)
        ax3.text(
            780.0,
            y,
            _frontier_note(item),
            fontsize=8.5,
            color=title_col,
            va="center",
            ha="left",
            clip_on=False,
        )

    ax3.set_yticks(fy_pos)
    ax3.set_yticklabels(
        [FRONTIER_LABELS[item["id"]] for item in frontier_sorted],
        fontsize=8.9,
        color=label_col,
    )
    ax3.tick_params(axis="y", length=0, pad=6)
    ax3.set_xticks([1, 10, 60, 300])
    ax3.set_xticklabels(["1 s", "10 s", "1 min", "5 min"], fontsize=8.6)
    ax3.minorticks_off()
    ax3.set_xlabel("Wall time (1 core)", fontsize=9.1, labelpad=5)


def _measured_workloads(
    metrics: dict[str, Any],
) -> list[tuple[str, float, float, float]]:
    """Exclude timed-out or extrapolated baselines from the measured ratios."""
    workloads_by_id = {w["id"]: w for w in metrics["workloads"]}
    w_rows = []
    for wid, label in WORKLOAD_ORDER:
        w = workloads_by_id.get(wid)
        if not w or w.get("provenance") != "measured_live" or "speedup" not in w:
            continue
        w_rows.append(
            (
                label,
                float(w["speedup"]),
                float(w["baseline_seconds"]),
                float(w["candidate_seconds"]),
            )
        )
    if not w_rows:
        raise ValueError("The release figure requires completed workload comparisons")
    w_rows.sort(key=lambda r: r[1], reverse=True)
    return w_rows


def _draw_performance_figure(
    metrics: dict[str, Any],
    sans: str,
    *,
    transparent: bool,
    also: dict[str, Any] | None = None,
) -> Figure:
    """Render the three-panel performance figure for transparent or white ground."""
    face = "none" if transparent else "#ffffff"
    title_col = MID_GREY if transparent else INK
    label_col = MID_GREY if transparent else MUTED
    curve_col = MID_GREY
    grid_alpha = 0.22 if transparent else 0.28

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [sans, "DejaVu Sans"],
            "svg.fonttype": "none",
            "svg.hashsalt": "pyphi-release",
            "figure.facecolor": face,
            "axes.facecolor": face,
            "savefig.facecolor": face,
            "text.color": label_col,
            "axes.labelcolor": label_col,
            "axes.edgecolor": label_col,
            "axes.linewidth": 0.8,
            "xtick.color": label_col,
            "ytick.color": label_col,
        }
    )

    baseline = _baseline_label(metrics)
    sia = metrics["sia_scaling"]
    if not sia or any("candidate_seconds" not in r for r in sia):
        raise ValueError(
            "The release figure requires the complete candidate ring series"
        )
    units = np.array([r["units"] for r in sia], dtype=float)
    parts = [int(r["partitions"]) for r in sia]
    v20_s = np.array([r["candidate_seconds"] for r in sia], dtype=float)

    # Long baseline runs can extend the measured series from six to seven units.
    base_live = [
        (r["units"], r["baseline_seconds"])
        for r in sia
        if r["provenance"] == "measured_live"
    ]
    base_ext = [
        (r["units"], r["baseline_seconds"])
        for r in sia
        if r["provenance"] == "measured_extrapolated_baseline"
    ]
    if 6 not in dict(base_live) or 10 not in dict(base_ext):
        raise ValueError("Expected a measured 6-unit baseline and a 10-unit estimate")
    base_live_x = np.array([u for u, _ in base_live], dtype=float)
    base_live_y = np.array([s for _, s in base_live], dtype=float)
    base_ext_x = np.array([u for u, _ in base_ext], dtype=float)
    base_ext_y = np.array([s for _, s in base_ext], dtype=float)

    w_rows = _measured_workloads(metrics)

    frontier = metrics.get("large_system_frontier", [])
    frontier_sorted = sorted(frontier, key=lambda r: float(r["seconds"]))

    has_frontier = bool(frontier_sorted)
    fig = plt.figure(figsize=(7.6, 8.75 if has_frontier else 6.75), facecolor=face)
    if has_frontier:
        gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.25, 0.62], hspace=0.52)
    else:
        gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12], hspace=0.48)

    # --- Panel A: Exact system SIA scaling frontier (3..16 units) -------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=curve_col, alpha=grid_alpha, linewidth=0.6)
    ax.set_axisbelow(True)

    # Shade the range beyond the last live baseline measurement.
    x_max = float(units[-1]) + 0.65
    ax.axvspan(base_live_x[-1] + 0.5, x_max, color=curve_col, alpha=0.06, zorder=0)

    # Baseline measured & extrapolated
    ax.plot(
        base_live_x,
        base_live_y,
        color=curve_col,
        linewidth=1.9,
        marker="o",
        markersize=5.2,
        zorder=3,
    )
    if len(base_ext_x):
        ext_x = np.concatenate(([base_live_x[-1]], base_ext_x))
        ext_y = np.concatenate(([base_live_y[-1]], base_ext_y))
        ax.plot(
            ext_x,
            ext_y,
            color=curve_col,
            linewidth=1.6,
            linestyle="--",
            zorder=2,
        )
        ax.scatter(
            base_ext_x,
            base_ext_y,
            facecolors="none",
            edgecolors=curve_col,
            s=28,
            linewidths=1.4,
            zorder=3,
        )

    # PyPhi 2.0 exact measured (table/streamed <= 9u, exact Dinkelbach-DP >= 10u)
    ax.plot(
        units,
        v20_s,
        color=BLUE,
        linewidth=2.4,
        marker="o",
        markersize=5.4,
        zorder=4,
    )

    # A second baseline, only where it was measured
    if also is not None:
        measured = [
            (r["units"], r["baseline_seconds"])
            for r in also["sia_scaling"]
            if r["provenance"] == "measured_live"
        ]
        ax.plot(
            *zip(*measured, strict=True),
            color=VERMILION,
            linewidth=1.9,
            marker="o",
            markersize=5.2,
            zorder=3,
        )
        last_units, last_seconds = measured[-1]
        ax.text(
            last_units - 0.25,
            last_seconds * 1.5,
            f"{_baseline_label(also)}\n{_fmt_time(last_seconds)}",
            color=VERMILION,
            fontsize=8.8,
            ha="right",
            va="bottom",
            fontweight="semibold",
        )

    # Callouts on Panel A
    y_6_base = base_live_y[base_live_x == 6][0]
    y_10_base = base_ext_y[base_ext_x == 10][0]
    y_10_20 = v20_s[units == 10][0]
    short_series = units[-1] == 10

    # Vertical speedup bracket at 10u.
    ax.plot(
        [10, 10],
        [y_10_20 * 1.9, y_10_base * 0.55],
        color=BLUE,
        linestyle=":",
        linewidth=1.15,
        alpha=0.85,
        zorder=2,
    )
    ax.text(
        9.88,
        600 if short_series else 20,
        f"Estimated {_fmt_speedup(y_10_base / y_10_20)}",
        color=BLUE,
        fontsize=9.0,
        fontweight="semibold",
        va="center",
        ha="right",
    )

    ax.text(
        5.82,
        y_6_base * 1.65,
        f"{y_6_base:.1f} s",
        color=label_col,
        fontsize=8.8,
        ha="right",
        fontweight="semibold",
    )
    ax.text(
        9.85,
        y_10_base * 1.65,
        f"~{y_10_base / 86400:.2f} d",
        color=label_col,
        fontsize=8.6,
        ha="right",
    )
    ax.text(
        10.0,
        y_10_20 * (0.18 if short_series else 0.34),
        f"{y_10_20:.2f} s",
        color=BLUE,
        fontsize=8.8,
        ha="center",
        fontweight="semibold",
    )
    if units[-1] > 10:
        ax.text(
            float(units[-1]) + 0.1,
            v20_s[-1] * 0.2,
            _fmt_time(v20_s[-1]),
            color=BLUE,
            fontsize=8.8,
            ha="right",
            va="bottom",
            fontweight="semibold",
        )
    ax.text(
        3.05, 8.5, f"{baseline}\n(measured)", color=label_col, fontsize=8.4, va="bottom"
    )
    ax.text(
        8.3,
        1.6e4,
        "Baseline estimate",
        color=label_col,
        fontsize=8.2,
        ha="right",
        style="italic",
    )
    label_x = 4.5 if short_series else 13.5
    ax.text(
        label_x,
        2e5 if short_series else 0.17,
        "PyPhi 2.0",
        color=BLUE,
        fontsize=9.0,
        fontweight="semibold",
        ha="center",
    )
    ax.text(
        label_x,
        4e4 if short_series else 0.055,
        f"Report dated {_generated_at(metrics)[:10]}",
        color=label_col,
        fontsize=8.0,
        alpha=0.85,
        ha="center",
    )

    ax.set_xlim(2.6, x_max)
    ax.set_ylim(0.03, 2.2e6)
    ax.set_xticks(units)
    ax.set_xticklabels([str(int(u)) for u in units], fontsize=8.9)
    ax.set_yticks([0.1, 1, 10, 60, 600, 3600, 86400, 604800])
    ax.set_yticklabels(
        ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "1 d", "1 wk"], fontsize=8.6
    )
    ax.minorticks_off()
    ax.set_xlabel(
        "Units in the system (noisy-majority ring, 1 core)", fontsize=9.1, labelpad=5
    )
    ax.set_ylabel("Wall time per System.sia()", fontsize=9.1, labelpad=6)
    ax.set_title(
        f"Exact analysis of a system ({units[0]:g}\u2013{units[-1]:g} units)",
        fontsize=10.6,
        fontweight="semibold",
        color=title_col,
        loc="left",
        pad=32,
    )

    # Top axis: exact partition counts
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(units)
    ax_top.set_xticklabels([_fmt_count(p) for p in parts], fontsize=7.9, color=label_col)
    ax_top.tick_params(axis="x", length=0, pad=4)
    for spine in ax_top.spines.values():
        spine.set_visible(False)
    ax_top.set_xlabel(
        "Number of partitions",
        fontsize=8.3,
        color=label_col,
        labelpad=7,
    )

    # --- Panel B: Speedup across 10 measured workloads ------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    _draw_workloads_panel(
        ax2,
        w_rows,
        baseline=baseline,
        title_col=title_col,
        label_col=label_col,
        curve_col=curve_col,
        grid_alpha=grid_alpha,
    )

    # --- Panel C: Large systems (1 core) ---------------------------------
    ax3 = None
    if has_frontier:
        ax3 = fig.add_subplot(gs[2, 0])
        _draw_frontier_panel(
            ax3,
            frontier_sorted,
            title_col=title_col,
            label_col=label_col,
            curve_col=curve_col,
            grid_alpha=grid_alpha,
        )

    # Align Panel A across full width; leave room in B & C for labels and notes.
    fig.subplots_adjust(
        left=0.10,
        right=0.96,
        top=0.92 if has_frontier else 0.885,
        bottom=0.055 if has_frontier else 0.095,
    )
    pos_b = ax2.get_position()
    ax2.set_position((0.33, pos_b.y0, 0.36, pos_b.height))
    fig.text(
        0.10,
        pos_b.y1 + 0.014,
        f"Time comparisons across {len(w_rows)} workloads",
        fontsize=10.6,
        fontweight="semibold",
        color=title_col,
        ha="left",
        va="bottom",
    )
    if ax3 is not None:
        pos_c = ax3.get_position()
        ax3.set_position((0.38, pos_c.y0, 0.31, pos_c.height))
        fig.text(
            0.10,
            pos_c.y1 + 0.014,
            "Large systems, with an upper bound on φₛ (64\u2013200 units)",
            fontsize=10.6,
            fontweight="semibold",
            color=title_col,
            ha="left",
            va="bottom",
        )
    return fig


def build_performance_figure(
    metrics: dict[str, Any],
    out_dir: Path,
    sans: str,
    also: dict[str, Any] | None = None,
) -> list[Path]:
    """Build the transparent SVG (docs) and white-ground PNG (sharing)."""
    svg_path = out_dir / "whats-new-performance.svg"
    png_path = out_dir / "whats-new-performance.png"

    fig_svg = _draw_performance_figure(metrics, sans, transparent=True, also=also)
    fig_svg.savefig(
        svg_path,
        format="svg",
        transparent=True,
        metadata={"Date": _generated_at(metrics)},
    )
    plt.close(fig_svg)
    # Matplotlib leaves spaces at the ends of some SVG path commands.
    lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text(
        "".join(line.rstrip() + "\n" for line in lines), encoding="utf-8"
    )

    fig_png = _draw_performance_figure(metrics, sans, transparent=False, also=also)
    fig_png.savefig(png_path, format="png", dpi=220, facecolor="#ffffff")
    plt.close(fig_png)

    # Strip alpha channel so standalone viewers always see an opaque white ground
    im = Image.open(png_path).convert("RGB")
    im.save(png_path, optimize=True)
    return [svg_path, png_path]


def _compute_fig7_structure() -> dict[str, Any]:
    """Compute the real 5-unit IIT 4.0 (2026) Figure 7 Φ-structure."""
    import pyphi
    from pyphi.visualize.projection import project_ces

    sub = pyphi.examples.iit4_2023_fig7_substrate()
    state = (0, 0, 0, 0, 0)
    with pyphi.config.override(parallel=False, progress_bars=False):
        analysis = pyphi.analyze(
            sub, state, subset=tuple(sub.unit_labels), formalism="IIT_4_0_2026"
        )
    assert analysis.ces is not None

    dists = [
        {
            "mechanism": tuple(d.mechanism),
            "cause": tuple(d.cause.purview),
            "effect": tuple(d.effect.purview),
            "phi": float(d.phi),
        }
        for d in analysis.ces.distinctions
    ]

    proj = project_ces(analysis.ces, max_relations=400)
    # Which triangles are drawn if there are too many. The number is the φ of a face or,
    # for those added below, the lowest φ_d times the number of shared units. It isn't
    # the φ_r of the relation.
    priority: dict[tuple[tuple[int, ...], ...], float] = {}
    for face in proj.faces:
        distinct_mechs = sorted(
            {
                proj.nodes[proj.endpoints[eid].distinction_id].mechanism
                for eid in face.endpoints
            }
        )
        if len(distinct_mechs) == 3:
            key = tuple(distinct_mechs)
            priority[key] = max(priority.get(key, 0.0), float(face.phi))

    # Add cross-order congruent 3-distinction overlaps so all 5 tiers are
    # represented (in the all-0 state, every purview specifies 0).
    purviews = {
        d["mechanism"]: (set(d["cause"]) | set(d["effect"]), d["phi"]) for d in dists
    }
    mechs = [d["mechanism"] for d in dists]
    for m1, m2, m3 in combinations(mechs, 3):
        key = tuple(sorted((m1, m2, m3)))
        if key in priority or len({len(m1), len(m2), len(m3)}) < 2:
            continue
        overlap = purviews[m1][0] & purviews[m2][0] & purviews[m3][0]
        if overlap:
            lowest = min(purviews[m1][1], purviews[m2][1], purviews[m3][1])
            priority[key] = lowest * len(overlap)

    triangles = sorted(priority, key=priority.__getitem__, reverse=True)[:220]
    return {
        "labels": tuple(sub.unit_labels),
        "cm": np.asarray(sub.cm, dtype=int),
        "phi_s": float(analysis.phi),
        "distinctions": dists,
        "triangles": triangles,
    }


def _project_3d(
    pts: np.ndarray, elev_deg: float = 17.5, azim_deg: float = 19.0, fov: float = 8.2
) -> tuple[np.ndarray, np.ndarray]:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    ca, sa = math.cos(az), math.sin(az)
    ce, se = math.cos(el), math.sin(el)

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x1 = ca * x - sa * y
    y1 = sa * x + ca * y
    y2 = se * y1 + ce * z
    depth = ce * y1 - se * z
    scale = fov / (fov - depth)
    return np.column_stack([x1 * scale, y2 * scale]), depth


def _build_5shell_coords(
    mechs: list[tuple[int, ...]],
) -> dict[tuple[int, ...], np.ndarray]:
    """Place the 31 subsets of {0..4} on symmetrical 5-fold order shells."""
    base_ang = {i: math.radians(90 - 72 * i) for i in range(5)}
    pos3d: dict[tuple[int, ...], np.ndarray] = {}

    def circ_mean(indices: tuple[int, ...]) -> float:
        return math.atan2(
            sum(math.sin(base_ang[i]) for i in indices),
            sum(math.cos(base_ang[i]) for i in indices),
        )

    for m in mechs:
        k = len(m)
        if k == 1:
            a = base_ang[m[0]]
            pos3d[m] = np.array([0.88 * math.cos(a), 0.88 * math.sin(a), -1.45])
        elif k == 2:
            is_adj = ((m[1] - m[0]) % 5) in (1, 4)
            a = circ_mean(m)
            r, z = (1.32, -0.68) if is_adj else (0.74, -0.56)
            pos3d[m] = np.array([r * math.cos(a), r * math.sin(a), z])
        elif k == 3:
            missing = tuple(i for i in range(5) if i not in m)
            is_adj_miss = ((missing[1] - missing[0]) % 5) in (1, 4)
            a = circ_mean(m)
            r, z = (1.24, 0.22) if is_adj_miss else (0.68, 0.34)
            pos3d[m] = np.array([r * math.cos(a), r * math.sin(a), z])
        elif k == 4:
            missing = next(i for i in range(5) if i not in m)
            a = base_ang[missing] + math.pi
            pos3d[m] = np.array([0.78 * math.cos(a), 0.78 * math.sin(a), 1.04])
        else:
            pos3d[m] = np.array([0.0, 0.0, 1.66])
    return pos3d


def _curved_2d(
    p0: np.ndarray, p1: np.ndarray, bend: float
) -> tuple[np.ndarray, np.ndarray]:
    mid = 0.5 * (p0 + p1)
    d = p1 - p0
    ctrl = mid + bend * np.array([-d[1], d[0]])
    t = np.linspace(0.0, 1.0, 20)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t**2 * p1
    return pts[:, 0], pts[:, 1]


def _draw_relation_facets(
    ax: Axes,
    triangles: list[tuple[tuple[int, ...], ...]],
    p2: dict[tuple[int, ...], np.ndarray],
    dep: dict[tuple[int, ...], float],
    pos3d: dict[tuple[int, ...], np.ndarray],
    cmap: LinearSegmentedColormap,
    depth_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
) -> None:
    d_min, d_span = depth_bounds
    z_min, z_span = z_bounds
    selected: list[tuple[float, float, np.ndarray]] = []
    tier_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    for m1, m2, m3 in triangles:
        top_ord = max(len(m1), len(m2), len(m3))
        if tier_counts[top_ord] >= 36:
            continue
        pts_tri = np.array([p2[m1], p2[m2], p2[m3]])
        area = 0.5 * abs(
            (pts_tri[1, 0] - pts_tri[0, 0]) * (pts_tri[2, 1] - pts_tri[0, 1])
            - (pts_tri[2, 0] - pts_tri[0, 0]) * (pts_tri[1, 1] - pts_tri[0, 1])
        )
        if area < 0.05 or area > 2.2:
            continue
        tier_counts[top_ord] += 1
        z_cam = (dep[m1] + dep[m2] + dep[m3]) / 3.0
        z_world = float((pos3d[m1][2] + pos3d[m2][2] + pos3d[m3][2]) / 3.0)
        selected.append((z_cam, z_world, pts_tri))
        if len(selected) >= 115:
            break

    selected.sort(key=lambda item: item[0])
    for z_cam, z_world, poly_pts in selected:
        dt = (z_cam - d_min) / d_span
        ht = (z_world - z_min) / z_span
        col = cmap(ht)
        mist_fade = 1.0 - 0.30 * max(0.0, ht - 0.65) / 0.35
        alpha = 0.024 * (0.65 + 0.65 * dt) * mist_fade
        ax.add_patch(
            Polygon(
                poly_pts,
                closed=True,
                facecolor=(col[0], col[1], col[2], alpha),
                edgecolor=(col[0], col[1], col[2], min(alpha * 2.1, 0.22)),
                linewidth=0.32,
                zorder=2 + dt,
            )
        )


def _draw_social_phi_structure(ax: Axes, data: dict[str, Any]) -> None:
    """Draw the fine-line 5-order PyPhi editorial teal Φ-structure."""
    mechs = [d["mechanism"] for d in data["distinctions"]]
    phis = {d["mechanism"]: d["phi"] for d in data["distinctions"]}
    causes = {d["mechanism"]: d["cause"] for d in data["distinctions"]}
    effects = {d["mechanism"]: d["effect"] for d in data["distinctions"]}

    pos3d = _build_5shell_coords(mechs)
    pts3 = np.array([pos3d[m] for m in mechs])
    pts2, depths = _project_3d(pts3)
    p2 = {m: pts2[i] for i, m in enumerate(mechs)}
    dep = {m: float(depths[i]) for i, m in enumerate(mechs)}

    d_min = float(depths.min())
    d_span = max(float(depths.max()) - d_min, 1e-6)
    z_min = float(pts3[:, 2].min())
    z_span = max(float(pts3[:, 2].max()) - z_min, 1e-6)

    cmap = LinearSegmentedColormap.from_list(
        "pyphi_glass", ["#006e77", TEAL, BLUE, "#4d7899"]
    )

    # Whisper-thin horizontal order-shell ellipses
    theta = np.linspace(0, 2 * math.pi, 110)
    for rad, zv in ((0.88, -1.45), (1.32, -0.68), (1.24, 0.22), (0.78, 1.04)):
        ring3 = np.column_stack(
            [rad * np.cos(theta), rad * np.sin(theta), np.full_like(theta, zv)]
        )
        ring2, _ = _project_3d(ring3)
        ax.plot(
            ring2[:, 0],
            ring2[:, 1],
            color=RULE,
            linewidth=0.42,
            linestyle=(0, (2.5, 3.5)),
            alpha=0.45,
            zorder=1,
        )

    _draw_relation_facets(
        ax,
        data["triangles"],
        p2,
        dep,
        pos3d,
        cmap,
        (d_min, d_span),
        (z_min, z_span),
    )

    # Exact 5-cube Hasse inclusion wireframe
    mech_set = set(mechs)
    for m in mechs:
        for u in range(5):
            if u not in m:
                sup = tuple(sorted((*m, u)))
                if sup in mech_set:
                    dt = (0.5 * (dep[m] + dep[sup]) - d_min) / d_span
                    ax.plot(
                        [p2[m][0], p2[sup][0]],
                        [p2[m][1], p2[sup][1]],
                        color=MUTED,
                        linewidth=0.35 + 0.30 * dt,
                        alpha=0.14 + 0.22 * dt,
                        zorder=3.2 + dt,
                        solid_capstyle="round",
                    )

    # Real cause (burnt-orange) & effect (emerald) purview threads
    for m in mechs:
        for target, col, bend in ((causes[m], CAUSE, 0.13), (effects[m], EFFECT, -0.13)):
            if target != m and target in p2:
                dt = (0.5 * (dep[m] + dep[target]) - d_min) / d_span
                xs, ys = _curved_2d(p2[m], p2[target], bend)
                ax.plot(
                    xs,
                    ys,
                    color=col,
                    linewidth=0.45 + 0.42 * dt,
                    alpha=0.24 + 0.36 * dt,
                    zorder=4.2 + dt,
                    solid_capstyle="round",
                )

    # Jewel-like distinction vertices scaled by real phi
    phi_vals = np.array([phis[m] for m in mechs])
    p_min = float(phi_vals.min())
    p_span = max(float(phi_vals.max()) - p_min, 1e-6)
    for m in sorted(mechs, key=dep.__getitem__):
        x, y = p2[m]
        dt = (dep[m] - d_min) / d_span
        norm_phi = (phis[m] - p_min) / p_span
        is_apex = len(m) == 5
        size = 28.0 if is_apex else (8.5 + 17.5 * norm_phi) * (0.80 + 0.30 * dt)
        col = INK if is_apex else TEAL
        ax.scatter(
            [x], [y], s=size * 1.45, color=PAPER, edgecolors="none", zorder=6.0 + dt
        )
        ax.scatter(
            [x],
            [y],
            s=size,
            color=col,
            edgecolors="none",
            alpha=0.72 + 0.28 * dt,
            zorder=6.2 + dt,
        )
        if is_apex:
            ax.scatter([x], [y], s=5.5, color=TEAL, edgecolors="none", zorder=6.5 + dt)

    ax.set_aspect("equal")
    pad = 0.18
    ax.set_xlim(float(pts2[:, 0].min()) - pad, float(pts2[:, 0].max()) + pad)
    ax.set_ylim(float(pts2[:, 1].min()) - pad, float(pts2[:, 1].max()) + pad)
    ax.axis("off")


def _draw_social_substrate(ax: Axes, data: dict[str, Any], sans: str) -> None:
    """Draw the fine-line 5-unit schematic of iit4_2023_fig7_substrate."""
    labels = data["labels"]
    cm = data["cm"]
    n = len(labels)
    coords = {
        i: np.array(
            [
                0.86 * math.cos(math.radians(90 - 72 * i)),
                0.86 * math.sin(math.radians(90 - 72 * i)),
            ]
        )
        for i in range(n)
    }

    for i in range(n):
        for j in range(n):
            if cm[i, j] == 0:
                continue
            if i == j:
                p = coords[i]
                u = p / np.linalg.norm(p)
                ax.add_patch(
                    Circle(
                        (float(p[0] + u[0] * 0.20), float(p[1] + u[1] * 0.20)),
                        radius=0.105,
                        facecolor="none",
                        edgecolor=FAINT,
                        linewidth=0.65,
                        alpha=0.55,
                        zorder=1,
                    )
                )
            else:
                rad = -0.18 if cm[j, i] else 0.0
                is_ring = (j - i) % n in (1, n - 1)
                ax.add_patch(
                    FancyArrowPatch(
                        posA=(float(coords[i][0]), float(coords[i][1])),
                        posB=(float(coords[j][0]), float(coords[j][1])),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=3.2,head_width=1.8",
                        shrinkA=9.5,
                        shrinkB=9.5,
                        color=TEAL if is_ring else FAINT,
                        linewidth=0.90 if is_ring else 0.60,
                        alpha=0.78 if is_ring else 0.40,
                        zorder=2,
                    )
                )

    for i, p in coords.items():
        ax.add_patch(
            Circle(
                (float(p[0]), float(p[1])),
                radius=0.20,
                facecolor=PAPER,
                edgecolor=MUTED,
                linewidth=0.95,
                zorder=4,
            )
        )
        ax.text(
            float(p[0]),
            float(p[1]) - 0.008,
            labels[i],
            fontfamily=sans,
            fontsize=7.6,
            fontweight="medium",
            color=INK,
            ha="center",
            va="center",
            zorder=5,
        )

    ax.set_aspect("equal")
    ax.set_xlim(-1.32, 1.32)
    ax.set_ylim(-1.32, 1.32)
    ax.axis("off")


def build_social_card(out_dir: Path, sans: str) -> Path:
    """Build the evergreen 1280x640 PyPhi social preview card on #fbfaf7."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [sans, "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
        }
    )

    data = _compute_fig7_structure()

    # Exact 1280 x 640 px at 160 dpi -> 8.0 x 4.0 inches
    fig = plt.figure(figsize=(8.0, 4.0), dpi=160, facecolor=PAPER)
    canvas = fig.add_axes((0.0, 0.0, 1.0, 1.0), facecolor=PAPER)
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")

    left_margin = 0.060

    # Top-left: commanding evergreen Φ PYPHI wordmark (~53% width)
    logo_img = np.asarray(Image.open(LOGO_PATH).convert("RGBA"))
    ab = AnnotationBbox(
        OffsetImage(logo_img, zoom=0.39, interpolation="nearest"),
        (left_margin, 0.765),
        xycoords="axes fraction",
        box_alignment=(0.0, 0.5),
        frameon=False,
    )
    canvas.add_artist(ab)

    canvas.text(
        left_margin + 0.003,
        0.585,
        "Integrated Information Theory in Python",
        fontfamily=sans,
        fontsize=14.8,
        color=MUTED,
        va="top",
        ha="left",
    )

    # Right: real 5-order, 31-distinction editorial teal Φ-structure
    ax_phi = fig.add_axes((0.565, 0.092, 0.415, 0.865), facecolor="none")
    _draw_social_phi_structure(ax_phi, data)

    n_dists = len(data["distinctions"])
    caption = (
        rf"$\Phi$-structure  $\cdot$  {n_dists} distinctions"
        rf"  $\cdot$  $\varphi_s = {data['phi_s']:.2f}$"
    )
    canvas.text(
        0.772,
        0.058,
        caption,
        fontfamily=sans,
        fontsize=7.6,
        color=FAINT,
        ha="center",
        va="center",
    )

    # Bottom-left: delicate 5-unit Substrate schematic + hairline connector
    ax_sub = fig.add_axes((0.044, 0.105, 0.175, 0.375), facecolor="none")
    _draw_social_substrate(ax_sub, data, sans)

    canvas.text(
        0.131,
        0.058,
        "Substrate",
        fontfamily=sans,
        fontsize=7.8,
        color=FAINT,
        ha="center",
        va="center",
    )

    canvas.add_patch(
        FancyArrowPatch(
            posA=(0.238, 0.292),
            posB=(0.560, 0.292),
            arrowstyle="-|>,head_length=4.8,head_width=2.6",
            color=RULE,
            linewidth=0.95,
            alpha=0.95,
            transform=canvas.transAxes,
        )
    )
    canvas.text(
        0.399,
        0.318,
        "pyphi.analyze(substrate, state)",
        fontfamily="DejaVu Sans Mono",
        fontsize=7.3,
        color=FAINT,
        ha="center",
        va="bottom",
    )

    out_path = out_dir / "pyphi-social-card.png"
    fig.savefig(out_path, format="png", dpi=160, facecolor=PAPER)
    plt.close(fig)

    # Strip alpha channel (opaque RGB PNG) and verify exact 1280 x 640 dimensions
    im = Image.open(out_path).convert("RGB")
    assert im.size == (1280, 640), f"expected 1280x640, got {im.size}"
    im.save(out_path, optimize=True)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=METRICS_PATH)
    parser.add_argument(
        "--also",
        type=Path,
        help="results of a run with --live-baseline; its baseline is drawn too",
    )
    parser.add_argument("--out-dir", type=Path, default=STATIC_DIR)
    parser.add_argument("--font-dir", type=Path, default=None)
    parser.add_argument(
        "--only",
        choices=("all", "performance", "social"),
        default="all",
        help="Which figure(s) to build.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sans = _load_font(args.font_dir)
    written: list[Path] = []
    if args.only in ("all", "performance"):
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        also = json.loads(args.also.read_text(encoding="utf-8")) if args.also else None
        written.extend(build_performance_figure(metrics, args.out_dir, sans, also))
    if args.only in ("all", "social"):
        written.append(build_social_card(args.out_dir, sans))
    for p in written:
        print(f"wrote {p.name}: {p.stat().st_size:,} bytes (font: {sans})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
