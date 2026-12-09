"""Build minimal, docs-native release figures from measured 2.0 benchmarks.

Reads ``docs/_static/pyphi-2.0-metrics.json`` (produced by
``scripts/benchmark_2_0_release.py``) and emits:

1. ``docs/_static/whats-new-performance.svg`` and ``.png``:
   A two-panel scientific figure matching ``docs/matplotlib.rc`` (system SIA
   scaling frontier and measured workload speedups). The SVG is transparent
   with mid-grey text for both light and dark documentation themes; the PNG is
   rendered on an opaque white ground (``#ffffff``) with print-contrast ink for
   standalone sharing.
2. ``docs/_static/pyphi-2.0-social-card.png``:
   A quiet 1280 x 640 editorial preview card on the documentation's warm paper
   ground (``#fbfaf7``), pairing the PyPhi wordmark with a minimal SIA scaling
   curve.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox
from matplotlib.offsetbox import OffsetImage
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = REPO_ROOT / "docs" / "_static"
METRICS_PATH = STATIC_DIR / "pyphi-2.0-metrics.json"
LOGO_PATH = STATIC_DIR / "pyphi-logo-text-noborder-776x196.png"

# Documentation design tokens (from docs/_static/custom.css and docs/matplotlib.rc)
PAPER = "#fbfaf7"
INK = "#1d1f22"
MUTED = "#5b6068"
MID_GREY = "#80858c"
RULE = "#d9d6ce"
TEAL = "#007c85"
BLUE = "#0072B2"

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
    if x >= 1000:
        return f"{round(x, -2):,.0f}×" if x >= 10000 else f"{round(x, -1):,.0f}×"
    if x >= 100:
        return f"{x:,.0f}×"
    if x >= 10:
        return f"{x:.0f}×"
    return f"{x:.1f}×"


def _fmt_count(n: int) -> str:
    if n >= 1_000_000:
        val = n / 1_000_000
        return f"{val:.0f}M" if val >= 10 else f"{val:.1f}M"
    if n >= 1_000:
        val = n / 1_000
        return f"{val:.0f}K" if val >= 10 else f"{val:.1f}K"
    return str(n)


def _draw_performance_figure(
    metrics: dict[str, Any], sans: str, *, transparent: bool
) -> Figure:
    """Render the two-panel performance figure for transparent or white ground."""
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

    sia = metrics["sia_scaling"]
    units = np.array([r["units"] for r in sia], dtype=float)
    parts = [int(r["partitions"]) for r in sia]
    rc4_s = np.array([r["baseline_seconds"] for r in sia], dtype=float)
    v20_s = np.array([r["candidate_seconds"] for r in sia], dtype=float)
    measured_mask = np.array([r["provenance"] == "measured_live" for r in sia])

    workloads_by_id = {w["id"]: w for w in metrics["workloads"]}
    w_rows = []
    for wid, label in WORKLOAD_ORDER:
        w = workloads_by_id[wid]
        w_rows.append(
            (
                label,
                float(w["speedup"]),
                float(w["baseline_seconds"]),
                float(w["candidate_seconds"]),
            )
        )

    fig = plt.figure(figsize=(7.6, 6.75), facecolor=face)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.12], hspace=0.48)

    # --- Panel A: Exact system SIA scaling frontier ---------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=curve_col, alpha=grid_alpha, linewidth=0.6)
    ax.set_axisbelow(True)

    # Subtle shaded band for extrapolated baseline region
    ax.axvspan(7.5, 10.42, color=curve_col, alpha=0.07, zorder=0)

    # rc4 measured & extrapolated
    m_idx = np.where(measured_mask)[0]
    e_idx = np.where(~measured_mask)[0]
    ax.plot(
        units[m_idx],
        rc4_s[m_idx],
        color=curve_col,
        linewidth=1.9,
        marker="o",
        markersize=5.4,
        zorder=3,
    )
    ext_x = np.concatenate(([units[m_idx[-1]]], units[e_idx]))
    ext_y = np.concatenate(([rc4_s[m_idx[-1]]], rc4_s[e_idx]))
    ax.plot(
        ext_x,
        ext_y,
        color=curve_col,
        linewidth=1.6,
        linestyle="--",
        zorder=2,
    )
    ax.scatter(
        units[e_idx],
        rc4_s[e_idx],
        facecolors="none",
        edgecolors=curve_col,
        s=30,
        linewidths=1.4,
        zorder=3,
    )

    # PyPhi 2.0 measured
    ax.plot(
        units,
        v20_s,
        color=BLUE,
        linewidth=2.4,
        marker="o",
        markersize=5.8,
        zorder=4,
    )

    # Subtle reference hairline linking rc4 6u (35.5 s) and 2.0 10u (31.4 s)
    y_6_rc4 = rc4_s[units == 6][0]
    y_6_20 = v20_s[units == 6][0]
    y_10_20 = v20_s[units == 10][0]
    ax.plot(
        [6, 10],
        [y_6_rc4, y_10_20],
        color=curve_col,
        alpha=0.42,
        linewidth=0.9,
        zorder=1,
    )
    ax.plot(
        [6, 6],
        [y_6_20 * 1.4, y_6_rc4 * 0.72],
        color=BLUE,
        linestyle=":",
        linewidth=1.15,
        alpha=0.85,
    )
    ax.text(
        6.14,
        np.sqrt(y_6_rc4 * y_6_20),
        f"{round(y_6_rc4 / y_6_20):.0f}×",
        color=BLUE,
        fontsize=9.2,
        fontweight="semibold",
        va="center",
    )

    # Direct endpoint & series labels
    ax.text(
        5.82,
        y_6_rc4 * 1.65,
        f"{y_6_rc4:.1f} s",
        color=label_col,
        fontsize=9.0,
        ha="right",
        fontweight="semibold",
    )
    ax.text(
        10.02,
        y_10_20 * 2.25,
        f"{y_10_20:.1f} s",
        color=BLUE,
        fontsize=9.2,
        ha="right",
        fontweight="semibold",
    )
    ax.text(
        9.92,
        rc4_s[-1] * 2.15,
        f"~{rc4_s[-1] / 86400:.2f} d",
        color=label_col,
        fontsize=8.6,
        ha="right",
    )
    ax.text(
        3.08, 9.0, "2.0.0rc4\n(measured)", color=label_col, fontsize=8.6, va="bottom"
    )
    ax.text(
        7.48,
        6800,
        "extrapolated",
        color=label_col,
        fontsize=8.4,
        ha="right",
        style="italic",
    )
    ax.text(
        8.85,
        0.22,
        "PyPhi 2.0",
        color=BLUE,
        fontsize=9.5,
        fontweight="semibold",
        ha="center",
    )
    ax.text(
        9.0, 0.042, "rc4 not run", color=label_col, fontsize=8.2, alpha=0.85, ha="center"
    )

    ax.set_xlim(2.7, 10.42)
    ax.set_ylim(0.03, 2.2e6)
    ax.set_xticks(units)
    ax.set_xticklabels([str(int(u)) for u in units], fontsize=9.2)
    ax.set_yticks([0.1, 1, 10, 60, 600, 3600, 86400, 604800])
    ax.set_yticklabels(
        ["0.1 s", "1 s", "10 s", "1 min", "10 min", "1 h", "1 d", "1 wk"], fontsize=8.8
    )
    ax.minorticks_off()
    ax.set_xlabel("Units in the system (ring, 1 core)", fontsize=9.2, labelpad=5)
    ax.set_ylabel("Wall time per System.sia()", fontsize=9.2, labelpad=6)
    ax.set_title(
        "Exact system analysis scaling",
        fontsize=10.8,
        fontweight="semibold",
        color=title_col,
        loc="left",
        pad=26,
    )

    # Top axis: exact partition counts
    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.set_xticks(units)
    ax_top.set_xticklabels([_fmt_count(p) for p in parts], fontsize=8.2, color=label_col)
    ax_top.tick_params(axis="x", length=0, pad=3)
    for spine in ax_top.spines.values():
        spine.set_visible(False)
    ax_top.set_xlabel(
        "Directed set partitions evaluated", fontsize=8.4, color=label_col, labelpad=4
    )

    # --- Panel B: Speedup across 10 measured workloads ------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    y_pos = np.arange(len(w_rows))[::-1]

    ax2.set_xscale("log")
    ax2.set_xlim(1.0, 9.0e4)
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
            1.35e5,
            y,
            _fmt_speedup(sp),
            fontsize=9.0,
            fontweight="semibold",
            color=title_col,
            va="center",
            ha="left",
            clip_on=False,
        )
        ax2.text(
            1.65e6,
            y,
            f"{_fmt_time(before_s)} to {_fmt_time(after_s)}",
            fontsize=8.6,
            color=label_col,
            va="center",
            ha="left",
            clip_on=False,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in w_rows], fontsize=9.1, color=label_col)
    ax2.tick_params(axis="y", length=0, pad=6)
    ax2.set_xticks([1, 10, 100, 1000, 10000])
    ax2.set_xticklabels(["1×", "10×", "100×", "1,000×", "10,000×"], fontsize=8.8)
    ax2.minorticks_off()
    ax2.set_xlabel(
        "Speedup over 2.0.0rc4 (median first call, 1 core)", fontsize=9.2, labelpad=5
    )

    # Align Panel A across the full visual width while giving Panel B room for
    # workload labels on the left and speedup/timing annotations on the right.
    fig.subplots_adjust(left=0.10, right=0.96, top=0.90, bottom=0.07)
    pos_b = ax2.get_position()
    ax2.set_position((0.32, pos_b.y0, 0.37, pos_b.height))
    fig.text(
        0.10,
        pos_b.y1 + 0.018,
        "Speedup across 10 measured workloads",
        fontsize=10.8,
        fontweight="semibold",
        color=title_col,
        ha="left",
        va="bottom",
    )
    return fig


def build_performance_figure(
    metrics: dict[str, Any], out_dir: Path, sans: str
) -> list[Path]:
    """Build the transparent SVG (docs) and white-ground PNG (sharing)."""
    svg_path = out_dir / "whats-new-performance.svg"
    png_path = out_dir / "whats-new-performance.png"

    fig_svg = _draw_performance_figure(metrics, sans, transparent=True)
    fig_svg.savefig(svg_path, format="svg", transparent=True)
    plt.close(fig_svg)

    fig_png = _draw_performance_figure(metrics, sans, transparent=False)
    fig_png.savefig(png_path, format="png", dpi=220, facecolor="#ffffff")
    plt.close(fig_png)

    # Strip alpha channel so standalone viewers always see an opaque white ground
    im = Image.open(png_path).convert("RGB")
    im.save(png_path, optimize=True)
    return [svg_path, png_path]


def build_social_card(metrics: dict[str, Any], out_dir: Path, sans: str) -> Path:
    """Build a quiet, monograph-grade 1280x640 social preview card on #fbfaf7."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [sans, "DejaVu Sans"],
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
        }
    )

    sia = metrics["sia_scaling"]
    units = np.array([r["units"] for r in sia], dtype=float)
    rc4_s = np.array([r["baseline_seconds"] for r in sia], dtype=float)
    v20_s = np.array([r["candidate_seconds"] for r in sia], dtype=float)
    measured = np.array([r["provenance"] == "measured_live" for r in sia])

    # Exact 1280 x 640 px at 160 dpi -> 8.0 x 4.0 inches
    fig = plt.figure(figsize=(8.0, 4.0), dpi=160, facecolor=PAPER)

    # Full-canvas coordinate frame for quiet editorial composition
    canvas = fig.add_axes((0.0, 0.0, 1.0, 1.0), facecolor=PAPER)
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)
    canvas.axis("off")

    # Place the iconic pixel-geometric Φ PYPHI wordmark cleanly on the left
    logo_img = np.asarray(Image.open(LOGO_PATH).convert("RGBA"))
    imagebox = OffsetImage(logo_img, zoom=0.22, interpolation="nearest")
    ab = AnnotationBbox(
        imagebox,
        (0.075, 0.60),
        xycoords="axes fraction",
        box_alignment=(0.0, 0.5),
        frameon=False,
    )
    canvas.add_artist(ab)

    # Quiet version mark in deep teal right of the wordmark (clear breathing room)
    canvas.text(
        0.383,
        0.598,
        "2.0",
        fontfamily=sans,
        fontsize=18,
        fontweight="medium",
        color=TEAL,
        va="center",
        ha="left",
    )

    # Calm two-line editorial subtitle matching docs/index.md (zero clutter)
    canvas.text(
        0.077,
        0.465,
        "The toolbox for\nIntegrated Information Theory",
        fontfamily=sans,
        fontsize=12.5,
        color=MUTED,
        linespacing=1.42,
        va="top",
        ha="left",
    )

    # Quiet hairline divider between identity and data plate
    canvas.plot([0.505, 0.505], [0.20, 0.80], color=RULE, linewidth=1.0)

    # Minimal, uncrowded Tufte-style SIA curve on the right half (measured only)
    ax = fig.add_axes((0.585, 0.24, 0.345, 0.50), facecolor=PAPER)
    ax.set_yscale("log")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(RULE)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.grid(axis="y", color=RULE, alpha=0.75, linewidth=0.6)
    ax.set_axisbelow(True)

    m_idx = np.where(measured)[0]
    ax.plot(
        units[m_idx],
        rc4_s[m_idx],
        color="#9aa0a6",
        linewidth=1.8,
        marker="o",
        markersize=4.0,
        zorder=3,
    )
    ax.plot(
        units,
        v20_s,
        color=TEAL,
        linewidth=2.3,
        marker="o",
        markersize=4.4,
        zorder=4,
    )

    y_6_rc4 = rc4_s[units == 6][0]
    y_10_20 = v20_s[units == 10][0]
    ax.plot(
        [6, 10], [y_6_rc4, y_10_20], color=RULE, linewidth=1.0, linestyle=":", zorder=2
    )

    # Quiet direct labels — no loud brackets or marketing copy
    ax.text(
        5.85,
        y_6_rc4 * 2.05,
        "2.0.0rc4  35.5 s",
        color=MUTED,
        fontsize=7.9,
        ha="right",
    )
    ax.text(
        10.05,
        y_10_20 * 2.05,
        "2.0  31.4 s",
        color=TEAL,
        fontsize=8.2,
        fontweight="semibold",
        ha="right",
    )
    ax.set_title(
        "Exact system analysis (ring, 1 core)",
        fontsize=8.8,
        color=MUTED,
        loc="left",
        pad=10,
    )

    ax.set_xlim(2.7, 10.35)
    ax.set_ylim(0.04, 800)
    ax.set_xticks([3, 4, 5, 6, 7, 8, 9, 10])
    ax.set_xticklabels(
        ["3", "4", "5", "6", "7", "8", "9", "10"], fontsize=8.0, color=MUTED
    )
    ax.set_yticks([0.1, 1, 10, 60, 600])
    ax.set_yticklabels(
        ["0.1 s", "1 s", "10 s", "1 min", "10 min"], fontsize=7.8, color=MUTED
    )
    ax.tick_params(axis="both", colors=MUTED, length=2.5, width=0.8)
    ax.minorticks_off()
    ax.set_xlabel("Units", fontsize=8.2, color=MUTED, labelpad=4)

    out_path = out_dir / "pyphi-2.0-social-card.png"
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
    parser.add_argument("--out-dir", type=Path, default=STATIC_DIR)
    parser.add_argument("--font-dir", type=Path, default=None)
    args = parser.parse_args()

    sans = _load_font(args.font_dir)
    metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
    perf_paths = build_performance_figure(metrics, args.out_dir, sans)
    card_path = build_social_card(metrics, args.out_dir, sans)
    for p in (*perf_paths, card_path):
        print(f"wrote {p.name}: {p.stat().st_size:,} bytes (font: {sans})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
