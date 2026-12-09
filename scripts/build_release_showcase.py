#!/usr/bin/env python
"""Render the PyPhi 2.0 release figures and HTML report from measured data.

Reads ``docs/_static/pyphi-2.0-metrics.json``, which
``scripts/benchmark_2_0_release.py`` writes, and produces beside it:

- ``pyphi-2.0-overview.svg`` and ``pyphi-2.0-overview.png``: a three-part
  figure (wall time of a system analysis from 3 to 10 units, speedups of
  other workloads timed on both versions, and the release at a glance);
- ``pyphi-2.0-capabilities.svg`` and ``pyphi-2.0-capabilities.png``: a
  companion figure of the same size and style (the papers and formalisms
  PyPhi implements, six areas of capability against PyPhi 1.2, and counts
  of the code base);
- ``pyphi-2.0-social-card.png``: a 1280 by 640 pixel card on an opaque
  ground, for the repository's social preview, with the release in four
  lines and a small version of the system-analysis chart;
- ``pyphi-2.0-showcase.html``: one self-contained page with the same data
  and more: a summary of the release, an interactive chart, every workload,
  the algorithms behind the speedups, the papers PyPhi implements, what is
  new, and code before and after. It has a print style sheet, so the
  browser's "Save as PDF" gives a handout of a few pages.

Usage::

    python scripts/build_release_showcase.py
    python scripts/build_release_showcase.py --font-dir DIR
    python scripts/build_release_showcase.py --metrics FILE --out-dir DIR --no-check

Every number drawn or written comes from the metrics file. The curated text
(``SUMMARY``, ``INSIGHTS``, ``CAPABILITIES``, ``CODE_COMPARISONS``,
``PAPER_TOPICS`` and ``PILLARS``) is in this script. Unless ``--no-check``
is given, the build resolves every public name that text mentions, compares
the constants it quotes with the code (``QUOTED_CONSTANTS``) and runs the
PyPhi 2.0 examples it shows, in this interpreter's environment, and the page
says how many ran.

After writing, the script checks its own output and exits non-zero when a
check fails: no text of a figure leaves the canvas or overlaps another, in
IBM Plex Sans and, for the two figures saved as SVG, in a wider fallback
face; the metrics have no null or NaN; each SVG is well-formed and keeps its
text as text; the two large PNGs are 4200 by 1860 pixels and every PNG is at
most 500,000 bytes, which the repository's commit hook requires (see
``fit_png``); the card is 1280 by 640 pixels with no transparency; the
summary and the insight cards keep to their word limits; the page's tags
balance, it is under 165 KB, it loads no script, image or style sheet, and
its JavaScript passes ``node --check``.

The output is the same for the same metrics file and font. The figures use
IBM Plex Sans, the documentation's typeface, when Matplotlib can find it:
installed, as TrueType files in ``--font-dir``, or decoded from the WOFF2
files in ``docs/_static/fonts`` when the ``brotli`` module is importable.
Otherwise they use DejaVu Sans and the build says so.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "docs" / "_static"

# Colours of the documentation site (docs/_static/custom.css and
# docs/matplotlib.rc). The figure has a transparent ground and mid-grey
# text, so one image reads on the light and the dark theme.
GREY = "#80858c"
BLUE = "#0072B2"
SVG_FONT_STACK = "'IBM Plex Sans', 'Helvetica Neue', Helvetica, Arial, sans-serif"

# Workloads timed on both versions, in the order of preference for the
# figure's speedup panel, with the label each gets there. The last four are
# a second system or a second view of a workload already listed, and two
# system analyses, which the left panel covers; they stand in when an earlier
# one was not timed. The panel holds FIGURE_ROWS of them, says how many it
# leaves out, and always includes the one with the smallest speedup.
FIGURE_WORKLOADS = {
    "estimate_analysis": "Cost estimate, 10 units",
    "state_reachable": "Reachability check, 26 units",
    "analytical_differentiation": "Differentiation, 16 structures",
    "richness": "Perceptual richness",
    "macro_sequences": "Macro unit sequences",
    "factored_row": "Factored TPM row, 63 units",
    "provenance": "Provenance record",
    "plot_ces_lattice": "Cause-effect structure plot",
    "ces_fig7": "Cause-effect structure, 5 units",
    "ces_fig6d": "Cause-effect structure, 6 units",
    "ces_fig6a": "Cause-effect structure, 6 units (A)",
    "sia_fig6d": "System analysis, 6 units",
    "sia_fig7": "System analysis, 5 units",
    "plot_ces_matrix": "Cause-effect structure matrix",
}
FIGURE_ROWS = 10

# The repository's commit hook refuses added files over 500 KB.
PNG_LIMIT = 500_000

# The page stays small enough to send as an attachment.
HTML_LIMIT = 165_000

# The social card has an opaque ground, so its text can be darker than the
# mid-grey that the transparent figures need to read on both site themes.
# The ink and the muted grey are the page's light-theme text colours.
CARD_GROUND = "#FAFAFA"
CARD_INK = "#1d1f22"
CARD_MUTED = "#5b6068"
CARD_PIXELS = (1280, 640)

# Longest summary bullet and insight card, in words, title included.
SUMMARY_WORDS = 34
INSIGHT_WORDS = 44

TIME_TICKS = (
    (1e-3, "1 ms"),
    (1e-2, "10 ms"),
    (1e-1, "0.1 s"),
    (1, "1 s"),
    (10, "10 s"),
    (60, "1 min"),
    (600, "10 min"),
    (3600, "1 hour"),
    (86400, "1 day"),
    (604800, "1 week"),
)

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def format_seconds(seconds: float) -> str:
    """Format a duration with three significant figures at most."""
    if seconds < 1e-3:
        return f"{seconds * 1e6:.3g} µs"
    if seconds < 1:
        return f"{seconds * 1e3:.3g} ms"
    if seconds < 120:
        return f"{seconds:.3g} s"
    if seconds < 7200:
        return f"{seconds / 60:.3g} min"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.3g} h"
    return f"{seconds / 86400:.3g} days"


def format_factor(factor: float, digits: int = 3) -> str:
    """Format a ratio such as ``212×``, rounded to ``digits`` figures."""
    if factor < 10:
        return f"{factor:.1f}×"
    magnitude = 10 ** (math.floor(math.log10(factor)) - digits + 1)
    rounded = round(factor / magnitude) * magnitude
    return f"{int(rounded):,}×"


def format_count(count: int) -> str:
    """Format a count in words: 7,896 or 40.1 million."""
    if count < 1_000_000:
        return f"{count:,}"
    if count < 1_000_000_000:
        return f"{count / 1e6:.3g} million"
    return f"{count / 1e9:.3g} billion"


def short_count(count: int) -> str:
    """Format a count in a few characters, for axis ticks."""
    for scale, suffix in ((1e6, "M"), (1e3, "K")):
        if count >= scale:
            value = count / scale
            return f"{value:.1f}{suffix}" if value < 10 else f"{value:.0f}{suffix}"
    return str(count)


def format_date(iso: str) -> str:
    """Format ``2026-12-08`` as ``8 December 2026``."""
    year, month, day = (int(part) for part in iso[:10].split("-"))
    return f"{day} {MONTHS[month - 1]} {year}"


# ---------------------------------------------------------------------------
# Facts derived from the metrics, shared by the figure and the page
# ---------------------------------------------------------------------------


def baseline_name(describe: str) -> dict[str, Any]:
    """Name the baseline from ``git describe``, e.g. ``v2.0.0rc4-10-g134a8f31``."""
    match = re.fullmatch(
        r"v?(\d+\.\d+\.\d+)((?:rc|a|b)\d+)?(?:-(\d+)-g[0-9a-f]+)?", describe
    )
    if not match:
        return {"short": "baseline", "tag": describe, "ahead": 0}
    release, pre, ahead = match.groups()
    return {
        "short": pre or release,
        "tag": release + (pre or ""),
        "ahead": int(ahead or 0),
    }


def derive(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute the numbers the figure and the page state in words."""
    series = [e for e in metrics["sia_scaling"] if "candidate" in e]
    largest = max(series, key=lambda e: e["units"])
    live = [e for e in series if "baseline" in e]
    # The smaller system whose live baseline time is nearest, as a ratio, to
    # the time the candidate needs for its largest. Wherever the two are named
    # together both times are stated, so neither is said to be the shorter.
    target = largest["candidate"]["cold"]
    smaller = [e for e in live if e["units"] < largest["units"]]
    workloads = {w["id"]: w for w in metrics["workloads"]}
    both_live = [
        w
        for w in metrics["workloads"]
        if w.get("provenance") == "measured_live" and "speedup" in w
    ]
    repository = metrics["repository"]
    suite = {run["tree"]: run for run in repository["prior_runs"]["test_suite"]}
    facts: dict[str, Any] = {
        "series": series,
        "largest": largest,
        "live": live,
        "matched": min(
            smaller, key=lambda e: abs(math.log(e["baseline"]["cold"] / target))
        )
        if smaller
        else None,
        "workloads": workloads,
        "both_live": both_live,
        "median_speedup": statistics.median(w["speedup"] for w in both_live),
        "min_speedup": min(both_live, key=lambda w: w["speedup"]),
        "max_speedup": max(both_live, key=lambda w: w["speedup"]),
        "snapshots": {s["label"]: s for s in repository["snapshots"]},
        "suite": suite,
        "baseline": baseline_name(metrics["trees"]["baseline"]["describe"]),
        "baseline_commit": metrics["trees"]["baseline"]["commit"][:8],
        "candidate_commit": metrics["trees"]["candidate"]["commit"][:8],
        "date": format_date(metrics["generated"]["started_utc"]),
    }
    # Tests pytest collects now, when the harness counted them; otherwise the
    # tests that passed in the last full run on record.
    collected = repository.get("test_collection", {})
    facts["tests"] = {
        tree: collected[tree]["tests"]
        if collected.get(tree, {}).get("status") == "collected"
        else suite[tree]["passed"]
        for tree in ("baseline", "candidate")
    }
    facts["tests_are_collected"] = all(
        collected.get(tree, {}).get("status") == "collected"
        for tree in ("baseline", "candidate")
    )
    # Runs made in several fresh processes: the slowest over the fastest.
    spreads = [
        {"ratio": max(values) / min(values), "entry": entry, "side": side}
        for entry in [*metrics["sia_scaling"], *metrics["workloads"]]
        for side in ("baseline", "candidate")
        if len(values := entry.get(side, {}).get("replicates", ())) > 1
    ]
    facts["processes"] = metrics["method"].get("processes_per_run", 1)
    if spreads:
        facts["replication"] = {
            "runs": len(spreads),
            "median": statistics.median(s["ratio"] for s in spreads),
            "within": sum(s["ratio"] <= 1.15 for s in spreads),
            "worst": max(spreads, key=lambda s: s["ratio"]),
        }
    wheel = repository.get("wheel", {})
    if all(wheel.get(k, {}).get("status") == "built" for k in ("baseline", "candidate")):
        before, after = wheel["baseline"]["bytes"], wheel["candidate"]["bytes"]
        facts["wheel"] = {
            "before": before,
            "after": after,
            "change": (after - before) / before,
        }
    return facts


def quantities(metrics: dict[str, Any], facts: dict[str, Any]) -> dict[str, Any]:
    """Format the numbers that the curated text quotes, by name.

    ``SUMMARY`` and ``INSIGHTS`` name these in ``str.format`` placeholders
    such as ``{w[richness][speedup]}``, so no number is typed into the text.
    """
    workloads: dict[str, dict[str, Any]] = {}
    for workload in metrics["workloads"]:
        entry: dict[str, Any] = {"after": format_seconds(workload["candidate_seconds"])}
        if "speedup" in workload:
            entry["before"] = format_seconds(workload["baseline_seconds"])
            entry["speedup"] = format_factor(workload["speedup"])
        ours = workload.get("candidate", {}).get("info", {})
        theirs = workload.get("baseline", {}).get("info", {})
        if "units" in ours:
            entry["units"] = ours["units"]
        if "partitions" in ours:
            entry["partitions"] = format_count(ours["partitions"])
        if "peak_mib" in ours and "peak_mib" in theirs:
            entry["memory"] = f"{theirs['peak_mib']:.0f} → {ours['peak_mib']:.1f} MiB"
        workloads[workload["id"]] = entry

    def scaling(entry: dict[str, Any]) -> dict[str, Any]:
        row = {
            "units": entry["units"],
            "after": format_seconds(entry["candidate"]["cold"]),
            "partitions": format_count(entry["partitions"]),
            "speedup": format_factor(entry["speedup"]),
        }
        if "baseline" in entry:
            row["before"] = format_seconds(entry["baseline"]["cold"])
            row["basis"] = "measured"
        elif "baseline_extrapolated" in entry:
            seconds = entry["baseline_extrapolated"]["seconds"]
            row["before"] = "about " + format_seconds(seconds)
            row["basis"] = "extrapolated"
        return row

    values: dict[str, Any] = {
        "old": facts["baseline"]["short"],
        "w": workloads,
        "sia_top": scaling(facts["largest"]),
    }
    if facts["live"]:
        values["sia_live"] = scaling(max(facts["live"], key=lambda e: e["units"]))
    papers = metrics.get("papers")
    if papers:
        verified = papers["verification"]
        passed, cases = verified["passed"], verified["test_cases"]
        values["papers"] = len(papers["entries"])
        values["paper_tests"] = (
            f"all {cases:,} tests"
            if passed == cases
            else f"{passed:,} of {cases:,} tests"
        )
    return values


def fill(template: str, values: dict[str, Any]) -> str:
    """Fill a sentence's placeholders; return ``""`` if a number is missing."""
    try:
        return template.format(**values)
    except (KeyError, IndexError):
        return ""


def count_words(text: str) -> int:
    """Count the words of a text, leaving out symbols that stand alone."""
    return sum(1 for token in text.replace("`", "").split() if re.search(r"\w", token))


def figure_rows(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Choose the workloads of the figure's speedup panel, smallest first."""
    live = {w["id"]: w for w in facts["both_live"]}
    chosen = [name for name in FIGURE_WORKLOADS if name in live][:FIGURE_ROWS]
    smallest = facts["min_speedup"]["id"]
    if smallest not in chosen:
        # Never leave out the least favourable result.
        chosen[-1] = smallest
    return sorted((live[name] for name in chosen), key=lambda w: w["speedup"])


# ---------------------------------------------------------------------------
# The static figure
# ---------------------------------------------------------------------------


def register_plex(font_dir: Path | None) -> str:
    """Make IBM Plex Sans available to Matplotlib; return how it was found."""
    from matplotlib import font_manager

    def available() -> bool:
        return any(f.name == "IBM Plex Sans" for f in font_manager.fontManager.ttflist)

    if available():
        return "installed"
    if font_dir is not None:
        for path in sorted(font_dir.glob("*.[ot]tf")):
            font_manager.fontManager.addfont(str(path))
        if available():
            return f"TrueType files in {font_dir.name}/"
    try:
        import brotli  # noqa: F401  (fontTools needs it to read WOFF2)
        from fontTools.ttLib import TTFont
        from fontTools.varLib import instancer
    except ImportError:
        return "unavailable"
    cache = Path(tempfile.gettempdir()) / "pyphi-showcase-fonts"
    cache.mkdir(exist_ok=True)
    source = STATIC / "fonts" / "IBMPlexSans-Variable.woff2"
    for weight, style in ((400, "Regular"), (500, "Medium"), (600, "SemiBold")):
        target = cache / f"IBMPlexSans-{style}.ttf"
        if not target.exists():
            # fontTools' table classes are untyped: their fields exist at run time.
            font: Any = instancer.instantiateVariableFont(
                TTFont(source), {"wght": weight}
            )
            font["OS/2"].usWeightClass = weight
            for record in font["name"].names:
                if record.nameID in (1, 16):
                    record.string = "IBM Plex Sans"
                elif record.nameID in (2, 17):
                    record.string = style
                elif record.nameID == 4:
                    record.string = f"IBM Plex Sans {style}"
                elif record.nameID == 6:
                    record.string = f"IBMPlexSans-{style}"
            font.flavor = None
            font.save(target)
        font_manager.fontManager.addfont(str(target))
    return "decoded from docs/_static/fonts"


def _time_axis(axis: Any, low: float, high: float) -> None:
    """Label a logarithmic time axis in everyday units."""
    shown = [(value, label) for value, label in TIME_TICKS if low <= value <= high]
    axis.set_yscale("log")
    axis.set_ylim(low, high)
    axis.set_yticks([value for value, _ in shown])
    axis.set_yticklabels([label for _, label in shown])
    axis.minorticks_off()


def draw_scaling(axis: Any, facts: dict[str, Any]) -> None:
    """Panel A: wall time of a system analysis against the number of units."""
    series, live = facts["series"], facts["live"]
    old = facts["baseline"]["short"]
    units = [e["units"] for e in series]
    last_live = max(live, key=lambda e: e["units"])
    beyond = [
        e
        for e in series
        if "baseline_extrapolated" in e and e["units"] > last_live["units"]
    ]

    def note(
        text: str, point: tuple[float, float], offset: tuple[float, float], **style: Any
    ) -> None:
        axis.annotate(text, point, xytext=offset, textcoords="offset points", **style)

    # The baseline beyond the sizes it was run on: extrapolated.
    xs = [last_live["units"]] + [e["units"] for e in beyond]
    ys = [last_live["baseline"]["cold"]] + [
        e["baseline_extrapolated"]["seconds"] for e in beyond
    ]
    if beyond:
        axis.axvspan(
            last_live["units"] + 0.5, units[-1] + 0.5, color=GREY, alpha=0.1, lw=0
        )
        axis.plot(xs, ys, color=GREY, lw=1.8, ls=(0, (4, 3)), zorder=2)
        axis.vlines(
            xs[1:],
            [e["baseline_extrapolated"]["seconds_low"] for e in beyond],
            [e["baseline_extrapolated"]["seconds_high"] for e in beyond],
            color=GREY,
            lw=1.2,
            zorder=2,
        )
        axis.plot(
            xs[1:],
            ys[1:],
            ls="none",
            marker="o",
            ms=7.5,
            mfc="none",
            mec=GREY,
            mew=1.6,
            zorder=3,
        )
    # The baseline where it ran to completion.
    axis.plot(
        [e["units"] for e in live],
        [e["baseline"]["cold"] for e in live],
        color=GREY,
        lw=2.2,
        marker="o",
        ms=7.5,
        zorder=4,
    )
    # The candidate, measured at every size.
    axis.plot(
        units,
        [e["candidate"]["cold"] for e in series],
        color=BLUE,
        lw=2.6,
        marker="o",
        ms=8,
        zorder=6,
    )

    low = min(e["candidate"]["cold"] for e in series) / 2.5
    high = max(ys) * 8
    _time_axis(axis, low, high)
    axis.set_xlim(units[0] - 0.45, units[-1] + 0.5)
    axis.set_xticks(units)
    axis.set_xlabel("Units in the system")
    axis.set_ylabel("Wall time of one analysis")
    axis.grid(axis="x", visible=False)

    top = axis.secondary_xaxis("top")
    top.set_xticks(units)
    top.set_xticklabels([short_count(e["partitions"]) for e in series])
    top.set_xlabel("Partitions of the system, each one evaluated", labelpad=6)
    top.tick_params(length=0)
    top.spines["top"].set_visible(False)

    # Line labels. The baseline's sits on the segment that ends at the size
    # the claim compares with, clear of that point's own value.
    largest, matched = facts["largest"], facts["matched"]
    reference = matched or last_live
    at = max(live.index(reference), 1)
    first, second = live[at - 1], live[at]
    middle = (
        (first["units"] + second["units"]) / 2,
        math.sqrt(first["baseline"]["cold"] * second["baseline"]["cold"]),
    )
    note(
        f"{old}, measured",
        middle,
        (-12, 4),
        ha="right",
        va="bottom",
        color=GREY,
        fontweight="semibold",
    )
    note(
        "PyPhi 2.0",
        (units[-1] + 0.38, series[-2]["candidate"]["cold"]),
        (0, -20),
        ha="right",
        va="top",
        color=BLUE,
        fontweight="semibold",
    )
    if beyond:
        axis.text(
            units[-1] + 0.38,
            0.03,
            f"{old} not run",
            transform=axis.get_xaxis_transform(),
            ha="right",
            va="bottom",
            color=GREY,
        )
        note(
            f"{old}, extrapolated",
            (
                (xs[0] + xs[1]) / 2,
                math.sqrt(ys[0] * ys[1]),
            ),
            (-12, 4),
            ha="right",
            va="bottom",
            color=GREY,
            fontweight="semibold",
        )
        far = beyond[-1]
        note(
            "≈ " + format_seconds(far["baseline_extrapolated"]["seconds"]),
            (far["units"], far["baseline_extrapolated"]["seconds"]),
            (-11, 6),
            ha="right",
            va="center",
            color=GREY,
        )

    # The claim: the largest system now takes what a smaller one took before.
    note(
        format_seconds(reference["baseline"]["cold"]),
        (reference["units"], reference["baseline"]["cold"]),
        (-10, 3),
        ha="right",
        va="bottom",
        color=GREY,
        fontweight="semibold",
    )
    if matched is not None:
        # A level line at the baseline's time, out to the largest system.
        axis.plot(
            [matched["units"], largest["units"]],
            [matched["baseline"]["cold"]] * 2,
            color=GREY,
            lw=1.1,
            zorder=1,
        )
    note(
        format_seconds(largest["candidate"]["cold"]),
        (largest["units"], largest["candidate"]["cold"]),
        (2, 9),
        ha="right",
        va="bottom",
        color=BLUE,
        fontweight="semibold",
    )
    # The speedup at that smaller size.
    axis.plot(
        [reference["units"]] * 2,
        [reference["candidate"]["cold"], reference["baseline"]["cold"]],
        color=BLUE,
        lw=1.1,
        ls=(0, (1, 2.5)),
        zorder=1,
    )
    note(
        format_factor(reference["speedup"]) + " faster",
        (
            reference["units"],
            math.sqrt(reference["candidate"]["cold"] * reference["baseline"]["cold"]),
        ),
        (7, 0),
        ha="left",
        va="center",
        color=BLUE,
    )


def draw_speedups(
    figure: Any, axis: Any, rows: list[dict[str, Any]], left: float
) -> None:
    """Panel B: speedup of workloads timed live on both versions."""
    from matplotlib.transforms import blended_transform_factory

    positions = range(len(rows))
    for position, row in zip(positions, rows, strict=True):
        axis.plot([1, row["speedup"]], [position] * 2, color=BLUE, lw=1.6, alpha=0.4)
    axis.plot(
        [row["speedup"] for row in rows],
        list(positions),
        ls="none",
        marker="o",
        ms=8,
        color=BLUE,
        zorder=3,
    )
    axis.set_xscale("log")
    high = max(row["speedup"] for row in rows) * 1.9
    axis.set_xlim(1, high)
    decades = [10**k for k in range(math.floor(math.log10(high)) + 1)]
    axis.set_xticks(decades)
    # Every decade has a grid line; every other one is labelled.
    axis.set_xticklabels(
        [f"{d:,}×" if k % 2 == 0 else "" for k, d in enumerate(decades)]
    )
    axis.minorticks_off()
    axis.set_yticks([])
    axis.set_ylim(-0.6, len(rows) - 0.4)
    axis.grid(axis="y", visible=False)
    axis.spines["left"].set_visible(False)
    names = blended_transform_factory(figure.transFigure, axis.transData)
    for position, row in zip(positions, rows, strict=True):
        axis.text(
            left,
            position,
            FIGURE_WORKLOADS[row["id"]],
            transform=names,
            ha="left",
            va="center",
        )
        for text, offset, style in (
            (
                format_factor(row["speedup"]),
                12,
                {"color": GREY, "fontweight": "semibold"},
            ),
            (
                f"{format_seconds(row['baseline_seconds'])} → "
                f"{format_seconds(row['candidate_seconds'])}",
                78,
                {"color": GREY},
            ),
        ):
            axis.annotate(
                text,
                (1, position),
                xycoords=("axes fraction", "data"),
                xytext=(offset, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                annotation_clip=False,
                **style,
            )


def glance_rows(facts: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the rows of the at-a-glance panel: a heading and a line each."""
    workloads = facts["workloads"]
    candidate = facts["snapshots"]["candidate"]
    scale = []
    mip = workloads.get("mip_88_cause")
    if mip and "candidate" in mip:
        scale.append(
            f"{mip['candidate']['info']['partitions'] / 1e9:.1f} billion mechanism "
            f"partitions in {format_seconds(mip['candidate_seconds'])}"
        )
    build = workloads.get("factored_build")
    if build and "candidate" in build:
        scale.append(f"{build['candidate']['info']['units']}-unit TPMs")
    if "candidate" in workloads.get("exact_matching", {}):
        scale.append("exact matching")
    quality = [
        f"{facts['tests']['candidate']:,} tests",
        f"{candidate['pyright_strict_modules']} strictly typed modules",
        f"{candidate['type_ignore_comments']} “type: ignore”",
    ]
    if "wheel" in facts:
        change = facts["wheel"]["change"]
        quality.append(
            f"wheel {abs(change):.0%} {'smaller' if change < 0 else 'larger'}"
        )
    return [
        (
            "FORMALISMS",
            "IIT 4.0 (2026 and 2023) · IIT 3.0 (2014) · actual causation (2019)",
        ),
        ("SCALE", " · ".join(scale)),
        ("QUALITY", " · ".join(quality)),
        (
            "ECOSYSTEM",
            "Intrinsic units · HPC campaigns · MCP server · provenance on every result",
        ),
    ]


def figure_texts(figure: Any) -> list[Any]:
    """Return every text the figure draws."""
    texts = list(figure.texts)
    for axis in figure.axes:
        texts.extend(axis.texts)
        if not axis.axison:
            continue
        axes = [axis, *axis.child_axes]
        for each in axes:
            texts.extend([each.xaxis.label, each.yaxis.label])
            texts.extend(each.get_xticklabels())
            texts.extend(each.get_yticklabels())
    return [t for t in texts if t.get_visible() and t.get_text().strip()]


def layout_problems(figure: Any) -> list[str]:
    """List texts that leave the figure or overlap one another."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    width, height = figure.canvas.get_width_height()
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in figure_texts(figure)]
    problems = [
        f"outside the figure: {text!r}"
        for text, box in boxes
        if box.x0 < 0 or box.y0 < 0 or box.x1 > width or box.y1 > height
    ]
    for index, (text, box) in enumerate(boxes):
        inner = box.padded(-1)
        problems.extend(
            f"overlap: {text!r} and {other!r}"
            for other, other_box in boxes[index + 1 :]
            if inner.overlaps(other_box)
        )
    return problems


def fit_png(path: Path, title: str) -> int:
    """Rewrite the PNG to fit ``PNG_LIMIT`` bytes; return the opacity step used.

    The file is first compressed as far as zlib goes, which changes no pixel.
    While it is still too large, the opacity of the partly transparent pixels
    (the smoothed edges of text and lines) is rounded to multiples of 2, then
    4, 8 and 16. Rounding to multiples of 4 moves no pixel by more than 3
    parts in 255 against any background.
    """
    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    pixels = np.asarray(Image.open(path).convert("RGBA"))
    opacity = pixels[..., 3].astype(int)
    partial = (opacity > 0) & (opacity < 255)
    text = PngInfo()
    text.add_text("Title", title)
    step = 1
    for step in (1, 2, 4, 8, 16):
        rounded = pixels.copy()
        nearest = np.clip(np.round(opacity / step) * step, step, 255 - step)
        rounded[..., 3] = np.where(partial, nearest, opacity)
        Image.fromarray(rounded).save(path, optimize=True, dpi=(300, 300), pnginfo=text)
        if path.stat().st_size <= PNG_LIMIT:
            break
    return step


def figure_style(font_dir: Path | None) -> tuple[str, list[str]]:
    """Set Matplotlib up for the figures; return the font found and its stack."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font = register_plex(font_dir)
    families = (
        ["DejaVu Sans"] if font == "unavailable" else ["IBM Plex Sans", "DejaVu Sans"]
    )
    plt.style.use(str(ROOT / "docs" / "matplotlib.rc"))
    plt.rcParams.update(
        {
            "font.family": families,
            "font.size": 12.5,
            "axes.labelsize": 12.5,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "svg.fonttype": "none",
            "svg.hashsalt": "pyphi-2.0",
        }
    )
    return font, families


def checked_layout(figure: Any, families: list[str], fallback: bool) -> list[str]:
    """List the layout problems of a figure, in its font and a wider one.

    An SVG keeps its text as text, so a reader without IBM Plex Sans sees
    another face; ``fallback`` checks the layout again in DejaVu Sans.
    """
    problems = layout_problems(figure)
    if fallback:
        texts = figure_texts(figure)
        for text in texts:
            text.set_fontfamily(["DejaVu Sans"])
        problems += [f"in the fallback font, {p}" for p in layout_problems(figure)]
        for text in texts:
            text.set_fontfamily(families)
    return problems


def save_figure(
    figure: Any,
    out_dir: Path,
    stem: str,
    title: str,
    description: str,
    families: list[str],
) -> dict[str, Any]:
    """Write a figure as SVG and as a PNG that fits the size limit."""
    import matplotlib.pyplot as plt

    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"
    figure.savefig(
        svg_path, metadata={"Date": None, "Title": title, "Description": description}
    )
    figure.savefig(png_path, dpi=300, metadata={"Title": title, "Software": None})
    plt.close(figure)
    opacity_step = fit_png(png_path, title)
    # Name the faces a browser should try, in the documentation's order.
    quoted = ", ".join(f"'{family}'" for family in families)
    svg = svg_path.read_text(encoding="utf-8").replace(
        f"font-family: {quoted}", f"font-family: {SVG_FONT_STACK}"
    )
    svg_path.write_text(svg, encoding="utf-8")
    return {"svg": svg_path, "png": png_path, "opacity_step": opacity_step}


def build_figure(
    facts: dict[str, Any], out_dir: Path, font: str, families: list[str]
) -> dict[str, Any]:
    """Write the SVG and PNG of the overview figure."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    old, rows = facts["baseline"], figure_rows(facts)
    column = 0.425  # left edge of the right-hand panels
    # Any: what pyplot.figure is declared to return differs between releases.
    figure: Any = plt.figure(figsize=(14, 6.2))
    draw_scaling(figure.add_axes((0.076, 0.105, 0.294, 0.57)), facts)
    draw_speedups(figure, figure.add_axes((0.61, 0.405, 0.19, 0.385)), rows, column)

    def heading(x: float, y: float, text: str) -> None:
        figure.text(x, y, text, fontsize=14, fontweight="semibold", va="top")

    heading(0.012, 0.845, "Exact system integrated information, ring of units")
    timed = len(facts["both_live"])
    shown = f"{len(rows)} of the {timed}" if len(rows) < timed else f"the {timed}"
    heading(column, 0.845, f"Speedup on {shown} other workloads timed on both versions")
    figure.add_artist(
        Line2D([column, 0.992], [0.305, 0.305], color=GREY, lw=0.8, alpha=0.6)
    )
    for index, (name, line) in enumerate(glance_rows(facts)):
        y = 0.25 - 0.066 * index
        figure.text(column, y, name, fontsize=10.5, fontweight="semibold", va="center")
        figure.text(column + 0.085, y, line, va="center")

    largest, matched = facts["largest"], facts["matched"]
    title = (
        f"PyPhi 2.0 analyzes {largest['units']} units in "
        f"{format_seconds(largest['candidate']['cold'])}"
    )
    if matched is not None:
        # Both times are stated, so the title claims no more than was measured.
        title += (
            f", while {old['short']} needed "
            f"{format_seconds(matched['baseline']['cold'])} for {matched['units']}"
        )
    figure.text(0.012, 0.975, title, fontsize=20, fontweight="semibold", va="top")
    ahead = f", {old['ahead']} commits after {old['tag']}" if old["ahead"] else ""
    timed = (
        f"Median first call of up to {facts['processes']} fresh processes on one core."
        if facts["processes"] > 1
        else "First call in a fresh process on one core."
    )
    figure.text(
        0.012,
        0.905,
        f"{timed} “{old['short']}” is main at "
        f"{facts['baseline_commit']}{ahead}; “2.0” is the release branch at "
        f"{facts['candidate_commit']}. {facts['date']}.",
        fontsize=11,
        va="top",
    )

    problems = checked_layout(figure, families, fallback=True)
    description = (
        f"{title}. Left: wall time of one system irreducibility analysis of a ring "
        f"of {facts['series'][0]['units']} to {largest['units']} binary units, on "
        f"{old['tag']} (measured where it ran to completion, extrapolated beyond) "
        "and on PyPhi 2.0. Top right: speedups of other workloads timed on both "
        "versions. Bottom right: formalisms, scale, quality and ecosystem of the "
        "release."
    )
    saved = save_figure(
        figure, out_dir, "pyphi-2.0-overview", title, description, families
    )
    return {
        "font": font,
        "title": title,
        "description": description,
        **saved,
        "problems": problems,
        "rows": [row["id"] for row in rows],
    }


# ---------------------------------------------------------------------------
# The capabilities figure
# ---------------------------------------------------------------------------

# What PyPhi implements from each paper, in a few words, by the paper's id in
# the metrics file. A paper without an entry is listed by its title. The four
# papers that define a formalism name it as the row of formalisms does.
PAPER_TOPICS = {
    "oizumi2014": "IIT 3.0 formalism",
    "mayner2018": "PyPhi toolbox",
    "albantakis2019": "Actual causation formalism",
    "barbosa2020": "Intrinsic difference measure",
    "barbosa2021": "Mechanism integrated information",
    "albantakis2023": "IIT 4.0 (2023) formalism",
    "marshall2023": "System integrated information",
    "mayner2024": "Perception and matching",
    "marshall2026": "Intrinsic units and macro grains",
    "mayner2026": "IIT 4.0 (2026): intrinsic information",
}

# Names of the registered formalisms as the papers call them.
FORMALISM_NAMES = {
    "IIT_3_0": "IIT 3.0",
    "IIT_4_0_2023": "IIT 4.0 (2023)",
    "IIT_4_0_2026": "IIT 4.0 (2026)",
    "AC_2019": "Actual causation",
}

# Six areas of the release: a title, and what PyPhi 1.2 had against what 2.0
# has. The 1.2 side follows the sources at the tag 1.2.0, as CODE_COMPARISONS
# does (pyphi/actual.py and pyphi/macro.py are in that tree); "New" marks an
# area with no counterpart there.
PILLARS = (
    (
        "Core IIT 4.0 and closed-form relations",
        "IIT 3.0, actual causation → plus IIT 4.0, the default",
    ),
    (
        "Intrinsic units across scales",
        "IIT 3.0 macro module → intrinsic-unit criteria, grain search",
    ),
    (
        "Multi-valued units and compact FactoredTPM",
        "Binary units, one dense TPM → multi-valued, a table per unit",
    ),
    (
        "Exact matching, landscapes and uncertainty",
        "New: matching without sampling, sweeps, substrate posteriors",
    ),
    (
        "HPC campaigns and parallelism",
        "Local worker processes → HTCondor campaigns, Dask backend",
    ),
    (
        "MCP server, display and frozen models",
        "New: server for AI assistants, frozen results with provenance",
    ),
)


def formalism_labels(papers: dict[str, Any]) -> list[tuple[str, bool]]:
    """Name the registered formalisms, newest first, and mark the default.

    A name that does not carry its year gets the year of the first paper
    whose scope in the metrics file names the formalism.
    """
    registered = papers.get("formalisms", {})
    default = registered.get("default_formalism")
    names = [
        *reversed(registered.get("formalisms", [])),
        *registered.get("actual_causation_formalisms", []),
    ]
    labels: list[tuple[str, bool]] = []
    for name in names:
        text: str = FORMALISM_NAMES.get(name) or name.replace("_", " ")
        years = [
            entry["year"]
            for entry in papers["entries"]
            if re.search(rf"formalism {name}\b", entry["scope"])
        ]
        if years and not text.endswith(")"):
            text += f" ({min(years)})"
        labels.append((text + (", default" if name == default else ""), name == default))
    return labels


def distinct_tests(tests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop each cited test that lies inside another test cited by the same paper.

    A paper may cite a test file and also one test of that file. The cases of
    the inner test are part of the file's, so they are counted once, with it.
    """
    nodes = [test["node"] for test in tests]
    return [
        test
        for test in tests
        if not any(
            test["node"].startswith((f"{other}::", f"{other}["))
            for other in nodes
            if other != test["node"]
        )
    ]


def paper_cases(tests: list[dict[str, Any]]) -> tuple[int, int]:
    """Count a paper's distinct test cases, and those of them that pass."""
    distinct = distinct_tests(tests)
    return sum(t["cases"] for t in distinct), sum(t["passed"] for t in distinct)


def cases_cited_twice(papers: dict[str, Any]) -> int | None:
    """Count the test cases that more than one paper cites.

    The papers' counts add up to the number of distinct test cases plus this
    number. Return None when they do not, which means the metrics file cites
    tests in a way these counts do not cover.
    """
    citing: dict[str, int] = {}
    cases: dict[str, int] = {}
    for paper in papers["entries"]:
        for test in distinct_tests(paper["tests"]):
            citing[test["node"]] = citing.get(test["node"], 0) + 1
            cases[test["node"]] = test["cases"]
    twice = sum(cases[node] for node, count in citing.items() if count == 2)
    by_paper = sum(paper_cases(paper["tests"])[0] for paper in papers["entries"])
    consistent = (
        max(citing.values(), default=0) <= 2
        and by_paper - twice == papers["verification"]["test_cases"]
    )
    return twice if consistent else None


def paper_rows(papers: dict[str, Any]) -> list[dict[str, str]]:
    """Return one row per implemented paper, oldest first."""
    rows = []
    for paper in sorted(papers["entries"], key=lambda entry: entry["year"]):
        cases, passed = paper_cases(paper["tests"])
        rows.append(
            {
                "year": str(paper["year"]),
                "cite": paper["short"].removesuffix(f" {paper['year']}"),
                "topic": PAPER_TOPICS.get(paper["id"], paper["title"]),
                "tests": f"{passed} of {cases}" if cases else "no tests",
            }
        )
    return rows


def build_capabilities(
    metrics: dict[str, Any],
    facts: dict[str, Any],
    out_dir: Path,
    families: list[str],
) -> dict[str, Any]:
    """Write the SVG and PNG of the capabilities figure.

    It has the size and the type of the overview figure. Left: the
    registered formalisms, and the papers PyPhi implements with the test
    cases of their results that pass. Right: six areas of the release
    against PyPhi 1.2. Bottom: counts of the code base at 1.2.0 and now.
    Blue marks the default formalism and the line on the tests, which are
    what the title rests on; the counts are in the grey of the text.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    papers = metrics["papers"]
    rows, verified = paper_rows(papers), papers["verification"]
    formalisms = formalism_labels(papers)
    snapshots, repository = facts["snapshots"], metrics["repository"]
    first, new = snapshots["v1.2.0"], snapshots["candidate"]
    figure: Any = plt.figure(figsize=(14, 6.2))
    left, right = 0.012, 0.992

    def rule(y: float, start: float, end: float) -> None:
        figure.add_artist(Line2D([start, end], [y, y], color=GREY, lw=0.8, alpha=0.6))

    def label(x: float, y: float, text: str, **style: Any) -> None:
        figure.text(
            x, y, text, fontsize=10.5, fontweight="semibold", va="center", **style
        )

    title = (
        "PyPhi 2.0 rebuilds the library for IIT 4.0, intrinsic units and "
        "reproducible research"
    )
    figure.text(left, 0.975, title, fontsize=20, fontweight="semibold", va="top")
    figure.text(
        left,
        0.905,
        f"From PyPhi 1.2.0 ({format_date(first['date'])}) to 2.0: "
        f"{repository['commits']['since_v1.2.0']:,} commits, and "
        f"{first['source_lines']:,} → {new['source_lines']:,} lines of package "
        "source.",
        fontsize=11,
        va="top",
    )

    # Left: the formalisms in one row, then the papers, oldest first.
    tests_edge = 0.545
    figure.text(
        left,
        0.845,
        f"{in_words(len(formalisms)).capitalize()} formalisms and the {len(rows)} "
        "papers implemented",
        fontsize=14,
        fontweight="semibold",
        va="top",
    )
    for index, (name, is_default) in enumerate(formalisms):
        figure.text(
            left + (0.158 + 0.105 * (index - 1) if index else 0),
            0.762,
            name,
            fontsize=12.5,
            fontweight="semibold",
            va="center",
            color=BLUE if is_default else GREY,
        )
    columns = {"year": left, "cite": 0.054, "topic": 0.226}
    header = 0.69
    for key, text in (("year", "YEAR"), ("cite", "PAPER"), ("topic", "TOPIC")):
        label(columns[key], header, text)
    label(tests_edge, header, "TESTS PASSING", ha="right")
    rule(header - 0.027, left, tests_edge)
    step = 0.0432
    for index, row in enumerate(rows):
        y = header - 0.058 - step * index
        for key, x in columns.items():
            figure.text(x, y, row[key], fontsize=12, va="center")
        figure.text(tests_edge, y, row["tests"], fontsize=12, va="center", ha="right")
    foot = header - 0.058 - step * len(rows) - 0.006
    rule(foot + 0.029, left, tests_edge)
    # The rows count a test case once for each paper that cites it, so they
    # can add up to more than the distinct cases; the line says by how many.
    twice = cases_cited_twice(papers)
    shared = (
        f"; {in_words(twice)} is cited by two papers"
        if twice == 1
        else f"; {in_words(twice)} are cited by two papers"
        if twice
        else ""
    )
    figure.text(
        tests_edge,
        foot,
        f"{verified['passed']:,} of {verified['test_cases']:,} distinct test cases "
        f"pass{shared}",
        fontsize=12,
        fontweight="semibold",
        va="center",
        ha="right",
        color=BLUE,
    )

    # Right: six areas, each with what 1.2 had and what 2.0 has.
    column = 0.618
    figure.text(
        column,
        0.845,
        f"{in_words(len(PILLARS)).capitalize()} areas of capability, PyPhi 1.2 → 2.0",
        fontsize=14,
        fontweight="semibold",
        va="top",
    )
    for index, (name, change) in enumerate(PILLARS):
        y = 0.762 - 0.0985 * index
        figure.text(
            column, y, str(index + 1), fontsize=12.5, fontweight="semibold", va="center"
        )
        figure.text(
            column + 0.02, y, name, fontsize=12.5, fontweight="semibold", va="center"
        )
        figure.text(column + 0.02, y - 0.043, change, fontsize=11.5, va="center")

    # Bottom: the code base at 1.2.0 and now, and where the counts come from.
    rule(0.152, left, right)
    tests = facts["tests"]["candidate"]
    collected = "collected" if facts["tests_are_collected"] else "passed"
    counts = (
        (
            f"{first['source_modules']} → {new['source_modules']}",
            "modules in the package",
        ),
        (
            f"{first['test_functions']:,} → {new['test_functions']:,}",
            f"test functions ({tests:,} cases {collected})",
        ),
        (
            f"{first['pyright_strict_modules']} → {new['pyright_strict_modules']}",
            "modules under strict type checking",
        ),
    )
    label(left, 0.08, "PYPHI 1.2 → 2.0")
    for index, (value, what) in enumerate(counts):
        x = 0.15 + 0.235 * index
        figure.text(x, 0.1, value, fontsize=17, fontweight="semibold", va="center")
        figure.text(x, 0.043, what, fontsize=11.5, va="center")
    figure.text(
        right,
        0.072,
        "Counted from git and in the\nrelease tree at "
        f"{facts['candidate_commit']},\n{facts['date']}.",
        fontsize=9.5,
        va="center",
        ha="right",
        linespacing=1.4,
    )

    problems = checked_layout(figure, families, fallback=True)
    if twice is None:
        problems.append(
            "the papers' test counts do not add up to the number of distinct "
            "test cases in the metrics file"
        )
    description = (
        f"{title}. Left: the {len(formalisms)} registered formalisms, and the "
        f"{len(rows)} papers PyPhi 2.0 implements, oldest first, with what it "
        "implements from each and how many test cases of the paper's results "
        f"pass ({verified['passed']} of {verified['test_cases']} in all). "
        f"Right: {in_words(len(PILLARS))} areas of capability, each with what "
        "PyPhi 1.2 had and what 2.0 has. Bottom: modules, test functions and "
        "strictly typed modules at PyPhi 1.2.0 and in 2.0."
    )
    saved = save_figure(
        figure, out_dir, "pyphi-2.0-capabilities", title, description, families
    )
    return {"title": title, "description": description, **saved, "problems": problems}


# ---------------------------------------------------------------------------
# The social card
# ---------------------------------------------------------------------------


def card_lines(metrics: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    """Return the four lines of the social card, with their measured numbers."""
    largest = facts["largest"]
    papers = metrics.get("papers")
    count = f" · {len(papers['entries'])} papers implemented" if papers else ""
    tests = "tests" if facts["tests_are_collected"] else "tests passed"
    return [
        f"IIT 4.0 (2026) by default{count}",
        f"Exact system analysis of a {largest['units']}-unit ring in "
        f"{largest['candidate']['cold']:.0f} s",
        "Intrinsic units · exact matching · multi-valued units",
        f"{facts['tests']['candidate']:,} {tests} · MCP server for AI assistants",
    ]


def draw_card_chart(axis: Any, facts: dict[str, Any]) -> None:
    """Draw the system-analysis chart of the social card.

    Only measured times are drawn: the earlier version stops at the largest
    system it was run on. The darkest marks are the two comparisons the card
    states: the line joining the earlier version's time for a smaller system
    to the candidate's for its largest, and the gap between the two versions
    at that smaller system.
    """
    series, live = facts["series"], facts["live"]
    largest, matched = facts["largest"], facts["matched"]
    last_live = max(live, key=lambda e: e["units"])
    reference = matched or last_live
    units = [e["units"] for e in series]

    def note(
        text: str, point: tuple[float, float], offset: tuple[float, float], **style: Any
    ) -> None:
        axis.annotate(
            text,
            point,
            xytext=offset,
            textcoords="offset points",
            **{"fontsize": 17, "fontweight": "semibold", "linespacing": 1.15, **style},
        )

    axis.plot(
        [e["units"] for e in live],
        [e["baseline"]["cold"] for e in live],
        color=GREY,
        lw=2.8,
        marker="o",
        ms=5.5,
        zorder=4,
    )
    axis.plot(
        units,
        [e["candidate"]["cold"] for e in series],
        color=BLUE,
        lw=3.6,
        marker="o",
        ms=6.5,
        zorder=6,
    )
    # The points the card's numbers are read from.
    axis.plot(
        reference["units"],
        reference["baseline"]["cold"],
        ls="none",
        marker="o",
        ms=13,
        color=GREY,
        zorder=7,
    )
    axis.plot(
        [reference["units"], largest["units"]],
        [reference["candidate"]["cold"], largest["candidate"]["cold"]],
        ls="none",
        marker="o",
        ms=13,
        color=BLUE,
        zorder=7,
    )
    low = min(e["candidate"]["cold"] for e in series) / 2.2
    high = max(e["baseline"]["cold"] for e in live) * 4.5
    ticks = [(0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (60, "1 min"), (600, "10 min")]
    shown = [(value, text) for value, text in ticks if low <= value <= high]
    axis.set_yscale("log")
    axis.set_ylim(low, high)
    axis.set_yticks([value for value, _ in shown])
    axis.set_yticklabels([text for _, text in shown])
    axis.minorticks_off()
    axis.set_xlim(units[0] - 0.4, units[-1] + 0.45)
    axis.set_xticks(units)
    axis.set_xlabel("Units in the system", color=CARD_MUTED)
    axis.grid(visible=False)
    axis.tick_params(colors=CARD_MUTED, labelsize=15.5, length=0)
    axis.xaxis.label.set_fontsize(15.5)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(CARD_MUTED)

    # Line names: over the last point of the earlier version, and in the
    # empty corner under the candidate's curve where it rises.
    note(
        facts["baseline"]["tag"],
        (last_live["units"], last_live["baseline"]["cold"]),
        (0, 11),
        ha="center",
        va="bottom",
        color=CARD_MUTED,
    )
    rising = series[max(len(series) - 3, 0)]
    note(
        "PyPhi 2.0",
        (largest["units"], rising["candidate"]["cold"]),
        (9, -22),
        ha="right",
        va="top",
        color=BLUE,
    )
    # The claim: the largest system now takes what a smaller one took before.
    if matched is not None:
        axis.plot(
            [matched["units"], largest["units"]],
            [matched["baseline"]["cold"], largest["candidate"]["cold"]],
            color=CARD_INK,
            lw=2.2,
            zorder=3,
        )
    note(
        f"{reference['units']} units\n{format_seconds(reference['baseline']['cold'])}",
        (reference["units"], reference["baseline"]["cold"]),
        (-12, 7),
        ha="right",
        va="bottom",
        color=CARD_MUTED,
    )
    note(
        f"{largest['units']} units\n{format_seconds(largest['candidate']['cold'])}",
        (largest["units"], largest["candidate"]["cold"]),
        (9, 13),
        ha="right",
        va="bottom",
        color=BLUE,
    )
    # The gap at the smaller system, in the ink of the text so that it does
    # not read as part of the candidate's label.
    axis.plot(
        [reference["units"]] * 2,
        [reference["candidate"]["cold"] * 1.5, reference["baseline"]["cold"] / 1.7],
        color=CARD_INK,
        lw=1.6,
        marker="_",
        ms=9,
        mew=1.6,
        zorder=3,
    )
    note(
        format_factor(reference["speedup"]) + " faster",
        (
            reference["units"],
            math.sqrt(reference["candidate"]["cold"] * reference["baseline"]["cold"]),
        ),
        (9, 26),
        ha="left",
        va="center",
        color=CARD_INK,
    )


def build_card(
    metrics: dict[str, Any], facts: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    """Write the social card: 1280 by 640 pixels on an opaque ground.

    Left: the name of the release, a line saying what PyPhi is, and four
    lines of what is in it. Right: wall time of one system analysis against
    the number of units, for the earlier version and for PyPhi 2.0.
    """
    import matplotlib.pyplot as plt
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    width, height = CARD_PIXELS
    figure: Any = plt.figure(figsize=(width / 100, height / 100), facecolor=CARD_GROUND)
    left = 0.05
    figure.text(
        left,
        0.885,
        "PyPhi 2.0",
        fontsize=60,
        fontweight="semibold",
        va="top",
        color=CARD_INK,
    )
    figure.text(
        left,
        0.672,
        "Exact integrated information theory\nand causal structure in Python",
        fontsize=19,
        va="top",
        linespacing=1.35,
        color=CARD_MUTED,
    )
    for index, line in enumerate(card_lines(metrics, facts)):
        y = 0.46 - 0.083 * index
        figure.text(left, y, "•", fontsize=19, va="center", color=BLUE)
        figure.text(left + 0.022, y, line, fontsize=17.5, va="center", color=CARD_INK)
    figure.text(
        left,
        0.085,
        "github.com/wmayner/pyphi · pyphi.readthedocs.io",
        fontsize=15,
        va="center",
        color=CARD_MUTED,
    )
    figure.text(
        0.598,
        0.89,
        "Wall time of one exact system analysis",
        fontsize=16,
        fontweight="semibold",
        va="top",
        color=CARD_INK,
    )
    figure.text(
        0.598,
        0.832,
        "A ring of units, on one core; measured",
        fontsize=14,
        va="top",
        color=CARD_MUTED,
    )
    draw_card_chart(figure.add_axes((0.668, 0.185, 0.305, 0.555)), facts)

    problems = checked_layout(figure, [], fallback=False)
    largest = facts["largest"]
    title = (
        f"PyPhi 2.0: exact integrated information theory and causal structure in "
        f"Python. {largest['units']} units in "
        f"{format_seconds(largest['candidate']['cold'])}"
    )
    path = out_dir / "pyphi-2.0-social-card.png"
    figure.savefig(
        path, dpi=100, facecolor=CARD_GROUND, metadata={"Title": title, "Software": None}
    )
    plt.close(figure)
    # Drop the opacity channel: the card is opaque wherever it is shown.
    ground = Image.new("RGB", CARD_PIXELS, CARD_GROUND)
    drawn = Image.open(path).convert("RGBA")
    ground.paste(drawn, mask=drawn.getchannel("A"))
    text = PngInfo()
    text.add_text("Title", title)
    ground.save(path, optimize=True, pnginfo=text)
    return {"title": title, "png": path, "problems": problems}


# ---------------------------------------------------------------------------
# The HTML page: curated content
# ---------------------------------------------------------------------------

CAPABILITY_CATEGORIES = (
    "Formalism & Math",
    "Exact Algorithms",
    "API & Models",
    "Visualization & MCP",
    "HPC Campaigns",
    "Quality & Packaging",
)

# What is new since PyPhi 1.2. ``api`` lists the public names an entry
# concerns; check_content resolves each. ``measured`` adds a sentence with
# timings from the metrics file: a workload id and the sentence, or "wheel".
CAPABILITIES: list[dict[str, Any]] = [
    {
        "title": "IIT 4.0 (2026) is the default formalism",
        "category": "Formalism & Math",
        "summary": "System integrated information is φₛ = min(φ_c, φ_e, ii(s)): the "
        "system's intrinsic information enters the minimum (Mayner, "
        "Marshall & Tononi 2026). A deterministic system therefore has φₛ "
        "= 0.",
        "api": ["pyphi.analyze", "pyphi.iit4_2026"],
    },
    {
        "title": "Earlier versions of IIT, selected whole",
        "category": "Formalism & Math",
        "summary": "IIT 3.0 (Oizumi et al. 2014) and IIT 4.0 as published in 2023 "
        "are selected with `formalism=` or a preset, so results published "
        "under them can be reproduced. Setting the version alone, without "
        "the rest of its settings, raises a `ConfigurationError`.",
        "api": ["pyphi.iit3", "pyphi.iit4_2023"],
    },
    {
        "title": "Multi-valued units",
        "category": "Formalism & Math",
        "summary": "Units can have any number of states, and one substrate can mix "
        "alphabets. Pass `state_space=` or `alphabet=` to `Substrate`; "
        "repertoires, partitions, the system irreducibility analysis, "
        "cause-effect structures and relations all support such units.",
        "api": ["pyphi.Substrate"],
    },
    {
        "title": "Intrinsic units and macro grains",
        "category": "Formalism & Math",
        "summary": "`pyphi.macro` implements the macro-unit framework of Marshall et "
        "al. (2026): macro units defined by coarse-graining or "
        "blackboxing constituents over units and update steps, the "
        "intrinsic-unit criteria, and a bounded search over grains for "
        "the complexes.",
        "api": [
            "pyphi.macro.MacroSystem",
            "pyphi.macro.is_intrinsic_unit",
            "pyphi.macro.complexes",
        ],
    },
    {
        "title": "Analytical relations",
        "category": "Formalism & Math",
        "summary": "The number of relations, their summed φ, the degree spectrum and "
        "the histogram of φ_r are computed in closed form from the "
        "distinctions, without enumerating a relation. This is the "
        "default way relations are computed.",
        "api": ["pyphi.relations.AnalyticalRelations"],
    },
    {
        "title": "Relation sums beyond float64 range",
        "category": "Formalism & Math",
        "summary": "`sum_phi_scaled()` and `log2_sum_phi()` give the summed φ of the "
        "relations as a scaled sum or as its base-2 logarithm, so Φ stays "
        "finite where a float would overflow (for example, 21-unit "
        "structures).",
        "api": [
            "pyphi.relations.AnalyticalRelations.log2_sum_phi",
            "pyphi.relations.AnalyticalRelations.sum_phi_scaled",
            "pyphi.combinatorics.ScaledSum",
        ],
    },
    {
        "title": "Upper bounds with certificates",
        "category": "Formalism & Math",
        "summary": "`pyphi.formalism.iit4.bounds` gives the upper bounds of "
        "Zaeemzadeh & Tononi (2024) on distinction, relation, system and "
        "structure quantities, each returned with its certificate and "
        "assumptions. It also has an upper bound on intrinsic information "
        "for IIT 4.0 (2026).",
        "api": [
            "pyphi.formalism.iit4.bounds.system_phi_upper_bound",
            "pyphi.formalism.iit4.bounds.big_phi_upper_bound",
            "pyphi.formalism.iit4.bounds.intrinsic_information_upper_bound",
        ],
    },
    {
        "title": "Ties resolved by the postulates",
        "category": "Formalism & Math",
        "summary": "Ties among specified states, mechanism partitions, purviews, "
        "system partitions and overlapping candidate systems are resolved "
        "by escalating through the postulates. A tie that remains is "
        "reported on the result, for example in `sia.ties`.",
        "api": ["pyphi.resolve_ties"],
    },
    {
        "title": "Complexes by recursive exclusion",
        "category": "Formalism & Math",
        "summary": "`Substrate.complexes()` returns the non-overlapping local maxima "
        "of φₛ, resolving overlaps by the recursive exclusion cascade "
        "(Marshall et al. 2023, Algorithm A1). Each `Complex` records the "
        "candidates excluded in its favor and its exclusion margin.",
        "api": ["pyphi.Substrate.complexes", "pyphi.models.Complex"],
    },
    {
        "title": "Exact system partition search",
        "category": "Exact Algorithms",
        "summary": "For systems of up to 10 units under the default settings, every "
        "directed set partition is evaluated from tables of per-unit "
        "factors, with no approximation.",
        "api": ["pyphi.System.sia", "pyphi.formalism.iit4.sia"],
        "measured": (
            "sia_fig6d",
            "Measured for this report: the system analysis of the 6-unit "
            "Fig. 6D system of Albantakis et al. (2023) went from {before} "
            "to {after} on the first call.",
        ),
    },
    {
        "title": "Exact mechanism partition search",
        "category": "Exact Algorithms",
        "summary": "The minimum partition of a mechanism and purview is found "
        "exactly: pairs with at most 10,000 joint partitions are "
        "tabulated, and larger pairs, up to nine units on each side, are "
        "searched with a bound that rules out groups of partitions before "
        "the rest are evaluated exactly.",
        "api": ["pyphi.System.find_mip", "pyphi.System.find_mice"],
        "measured": (
            "ces_fig6d",
            "Measured for this report: the cause-effect structure of the "
            "6-unit Fig. 6D system of Albantakis et al. (2023) went from "
            "{before} to {after}.",
        ),
    },
    {
        "title": "Closed-form forward repertoires",
        "category": "Exact Algorithms",
        "summary": "The forward cause repertoire is computed in closed form and the "
        "unconstrained forward effect repertoire by variable elimination, "
        "which replaces the former 16-unit limit with a limit on array "
        "size.",
        "api": [
            "pyphi.core.repertoire_algebra.forward_cause_repertoire",
            "pyphi.core.repertoire_algebra.unconstrained_forward_effect_repertoire",
        ],
    },
    {
        "title": "Exact matching",
        "category": "Exact Algorithms",
        "summary": "`exact_matching` computes matching (Mayner, Juel & Tononi 2024) "
        "as the expectation over every stimulus sequence of a given "
        "length, in closed form, so the value has no sampling error and "
        "needs no seed. The sampled estimate, "
        "`MatchingAnalysis.matching()`, remains.",
        "api": [
            "pyphi.matching.exact_matching",
            "pyphi.matching.PerceptualSystem",
            "pyphi.matching.ExactMatchingResult",
        ],
    },
    {
        "title": "Compact parent-only FactoredTPM",
        "category": "Exact Algorithms",
        "summary": "Each unit's factor is stored over that unit's inputs alone, so "
        "the size of a TPM grows with the number of connections and not "
        "with 2^n. `FactoredTPM.from_factors` builds TPMs of more than 64 "
        "units; analyzing a system still needs a substrate of at most 63 "
        "units.",
        "api": [
            "pyphi.FactoredTPM.from_factors",
            "pyphi.FactoredTPM.compact_factor",
            "pyphi.FactoredTPM.row",
        ],
    },
    {
        "title": "Reachability test without the joint distribution",
        "category": "Exact Algorithms",
        "summary": "Testing whether a state is reachable no longer expands the joint "
        "distribution over all units, and `estimate_analysis` counts "
        "partitions from closed forms.",
        "api": ["pyphi.validate.state_reachable", "pyphi.estimate_analysis"],
        "measured": (
            "state_reachable",
            "Measured for this report: the test on a sparsely connected "
            "26-unit ring went from {before} to {after}.",
        ),
    },
    {
        "title": "One call from substrate to analysis",
        "category": "API & Models",
        "summary": "`pyphi.analyze(substrate, state)` returns an `Analysis` with the "
        "system irreducibility analysis, the cause-effect structure, φₛ "
        "(`.phi`) and Φ (`.big_phi`). It replaces the `pyphi.compute` "
        "functions of 1.x.",
        "api": ["pyphi.analyze", "pyphi.Analysis"],
    },
    {
        "title": "Substrate and System replace Network and Subsystem",
        "category": "API & Models",
        "summary": "`pyphi.Network` is now `pyphi.Substrate`, and "
        "`pyphi.Subsystem(network, state, nodes)` is "
        "`pyphi.System(substrate, state, subset=nodes)`. A substrate's "
        "TPM is a `FactoredTPM`, with one conditional distribution per "
        "unit.",
        "api": ["pyphi.Substrate", "pyphi.System"],
    },
    {
        "title": "Cost estimate before a run",
        "category": "API & Models",
        "summary": "`pyphi.estimate_analysis` counts the system partitions, "
        "mechanisms, purview evaluations and mechanism-partition sweeps "
        "of an analysis without computing any φ. The MCP server and the "
        "campaign planner use these counts for their admission checks.",
        "api": ["pyphi.estimate_analysis", "pyphi.AnalysisEstimate"],
    },
    {
        "title": "Trajectory analysis",
        "category": "API & Models",
        "summary": "`pyphi.analyze_trajectory(substrate, states)` analyzes each "
        "distinct state of a trajectory once and returns the results in "
        "the order of the trajectory, as a table with one row per time "
        "step.",
        "api": ["pyphi.analyze_trajectory", "pyphi.TrajectoryAnalysis"],
    },
    {
        "title": "Sweeps over substrates, states and subsets",
        "category": "API & Models",
        "summary": "`pyphi.sweep` runs the cartesian product of substrates, states "
        "and candidate subsets, records unreachable states instead of "
        "stopping, and returns a long-format DataFrame together with the "
        "result objects.",
        "api": ["pyphi.sweep", "pyphi.SweepResult"],
    },
    {
        "title": "Frozen, hashable result models",
        "category": "API & Models",
        "summary": "Analyses, cause-effect structures, distinctions, partitions and "
        "state specifications are immutable: assigning to a field raises, "
        "and a partition's cut matrix is read-only. They are hashable, so "
        "results can be dictionary keys and set members.",
        "api": [
            "pyphi.models.frozen.Frozen",
            "pyphi.formalism.iit4.SystemIrreducibilityAnalysis",
            "pyphi.models.Distinction",
        ],
    },
    {
        "title": "Provenance on results and files",
        "category": "API & Models",
        "summary": "System irreducibility analyses and cause-effect structures carry "
        "the configuration that produced them and a provenance record "
        "(PyPhi version, git revision, timestamp, dependency versions). "
        "The `pyphi.provenance` writers put the parameters in the "
        "filename, do not overwrite, and embed the record in the file.",
        "api": [
            "pyphi.provenance.Provenance",
            "pyphi.provenance.save_json",
            "pyphi.provenance.read_metadata",
        ],
    },
    {
        "title": "Save and load for every result type",
        "category": "API & Models",
        "summary": "`pyphi.save` and `pyphi.load` serialize results through typed "
        "schemas as JSON or msgpack, with gzip for `.gz` paths. They "
        "replace `pyphi.jsonify`; results saved by 1.x cannot be loaded.",
        "api": ["pyphi.save", "pyphi.load"],
    },
    {
        "title": "Five views of a cause-effect structure",
        "category": "Visualization & MCP",
        "summary": "`plot_ces` draws a cause-effect structure as a lattice, a 3-D "
        "hypergraph, a scatter, a matrix or a degree spectrum, chosen "
        "with `view=`. Four of the views read closed-form totals over "
        "every relation; the hypergraph draws the strongest "
        "`max_relations` relations.",
        "api": ["pyphi.visualize.plot_ces", "pyphi.visualize.project_ces"],
    },
    {
        "title": "Plots of TPMs, repertoires and dynamics",
        "category": "Visualization & MCP",
        "summary": "`plot_tpm` shows a transition probability matrix as a heatmap, "
        "`plot_repertoires` compares the intact system's repertoires with "
        "those under its minimum partition, and `plot_dynamics` draws a "
        "raster of a trajectory of states.",
        "api": [
            "pyphi.visualize.plot_tpm",
            "pyphi.visualize.plot_repertoires",
            "pyphi.visualize.plot_dynamics",
        ],
    },
    {
        "title": "Result cards and pandas export",
        "category": "Visualization & MCP",
        "summary": "Every result type prints as a structured card in the terminal "
        "and as HTML in notebooks, and `to_pandas()` returns a labeled "
        "DataFrame from every displayable type.",
        "api": ["pyphi.Analysis.to_pandas"],
    },
    {
        "title": "MCP server for AI assistants",
        "category": "Visualization & MCP",
        "summary": "The `pyphi-mcp` console script runs a local Model Context "
        "Protocol server whose tools build substrates, run and inspect "
        "analyses, render plots, estimate costs, and prepare and collect "
        "campaigns. Its `analyze` tool counts the work first and refuses "
        "a large run unless it is confirmed.",
        "api": ["pyphi.mcp.main"],
    },
    {
        "title": "Bounded server memory, list_results and forget",
        "category": "Visualization & MCP",
        "summary": "The server keeps the 64 most recently used results and 128 "
        "substrates (both limits can be changed) and drops the least "
        "recently used. The `list_results` and `forget` tools show and "
        "release what it holds.",
        "api": ["pyphi.mcp.server.list_results", "pyphi.mcp.server.forget"],
    },
    {
        "title": "pyphi-mcp install, agent skill, IIT reference",
        "category": "Visualization & MCP",
        "summary": "`pyphi-mcp install` registers the server with Claude Code or "
        "Claude Desktop and offers a `pyphi` skill for Claude Code, Codex "
        "and Cursor. The server bundles a reference on the theory, the "
        "equations and common pitfalls, which assistants read with "
        "`get_iit_reference`.",
        "api": ["pyphi.mcp.install", "pyphi.mcp.content.load"],
    },
    {
        "title": "Campaigns for HTCondor pools",
        "category": "HPC Campaigns",
        "summary": "`campaign.prepare` writes a sweep as a directory of "
        "self-contained batch jobs with a submit file. `status` and "
        "`collect` work from the output files alone, and `collect` "
        "rebuilds the `SweepResult` that a local `pyphi.sweep` would have "
        "returned.",
        "api": [
            "pyphi.campaign.prepare",
            "pyphi.campaign.status",
            "pyphi.campaign.collect",
        ],
    },
    {
        "title": "Scoped cause-effect structures over many jobs",
        "category": "HPC Campaigns",
        "summary": "`prepare_ces` distributes the cause-effect structure of one "
        "system over jobs. A `CESScope` declares which mechanisms and "
        "purviews are computed; within the scope every value is exact, "
        "and `collect` merges the shards with tie sets preserved.",
        "api": [
            "pyphi.campaign.prepare_ces",
            "pyphi.campaign.scope.CESScope",
            "pyphi.campaign.scope.AxisScope",
        ],
    },
    {
        "title": "Scope report",
        "category": "HPC Campaigns",
        "summary": "`scope_report` records what a scoped campaign computed and what "
        "the scope excluded. The computed Σφ_r is an exact lower bound "
        "for the full structure, and it is reported with upper bounds on "
        "Σφ_r and Φ.",
        "api": ["pyphi.campaign.scope_report", "pyphi.campaign.ScopeReport"],
    },
    {
        "title": "Cost-balanced packing and admission control",
        "category": "HPC Campaigns",
        "summary": "Each cell is weighted by `estimate_analysis` counts and packed "
        "into tasks with `jobs=` or `units_per_job=`. `prepare` warns, or "
        "raises with `strict=True`, when one cell's estimate exceeds "
        "`infeasible_threshold` (10^9 work units by default).",
        "api": ["pyphi.cost.estimate_analysis", "pyphi.cost.units_for_runtime"],
    },
    {
        "title": "Workers that respect cluster allocations",
        "category": "HPC Campaigns",
        "summary": "The number of worker processes respects "
        "`PYPHI_PARALLEL_WORKERS`, Slurm and HTCondor allocations, cgroup "
        "quotas and CPU affinity. BLAS threads are pinned to 1 in "
        "workers, and nested worker pools are disabled.",
        "api": ["pyphi.parallel.get_num_processes"],
    },
    {
        "title": "Lazy imports",
        "category": "Quality & Packaging",
        "summary": "Submodules and optional dependencies load on first use, and "
        "`from pyphi import *` works on a base install. The welcome "
        "banner goes to stderr.",
        "api": [],
    },
    {
        "title": "Type checking",
        "category": "Quality & Packaging",
        "summary": "pyright checks the package in standard mode, and modules that "
        "pass strict mode opt in with a `# pyright: strict` first line. "
        "The package ships a `py.typed` marker and the `Typing :: Typed` "
        "classifier.",
        "api": [],
    },
    {
        "title": "Dependency floors tested in CI",
        "category": "Quality & Packaging",
        "summary": "The minimum version declared for each direct dependency is one "
        "the test suite passes with on Python 3.13, a combination that "
        "continuous integration runs.",
        "api": [],
    },
    {
        "title": "Python 3.13+, one pyproject.toml, smaller wheel",
        "category": "Quality & Packaging",
        "summary": "Packaging uses a single `pyproject.toml` with the hatchling "
        "backend and uv for development, and requires Python 3.13 or "
        "later.",
        "api": [],
        "measured": "wheel",
    },
    {
        "title": "Parallel results identical to sequential",
        "category": "Quality & Packaging",
        "summary": "Parallel execution runs on one scheduler abstraction with "
        "process, thread and Dask backends. Workers install the caller's "
        "configuration, and parallel results are identical to sequential "
        "ones, including tie resolution.",
        "api": [],
    },
    {
        "title": "Published results reproduced",
        "category": "Quality & Packaging",
        "summary": "The worked examples of the IIT 4.0, IIT 3.0, macro-unit, "
        "actual-causation and multi-valued papers are reproduced at their "
        "published precision, with two documented exceptions: Φ of Fig. "
        "6D, and the relation count and Φ of Fig. 7B, of Albantakis et "
        "al. (2023), where PyPhi resolves tied distinction states by the "
        "rule of the paper's S1 supplement.",
        "api": [
            "pyphi.examples.iit4_2023_fig6d_substrate",
            "pyphi.examples.iit4_2023_fig7_substrate",
        ],
    },
]

# The same task in PyPhi 1.2 and in 2.0. The 1.2 code follows the sources and
# documentation at the tag 1.2.0. check_content runs each ``after_code`` whose
# ``run`` is true and the notes quote what they print.
CODE_COMPARISONS: list[dict[str, Any]] = [
    {
        "id": "core",
        "label": "Core analysis",
        "before_title": "PyPhi 1.2: Network, Subsystem, pyphi.compute",
        "before_code": "import pyphi\n"
        "\n"
        "network = pyphi.examples.basic_network()      # a "
        "pyphi.Network(tpm, cm)\n"
        "state = (1, 0, 0)\n"
        "subsystem = pyphi.Subsystem(network, state)   # all three "
        "nodes\n"
        "\n"
        "phi = pyphi.compute.phi(subsystem)            # Φ of IIT "
        "3.0\n"
        "ces = pyphi.compute.ces(subsystem)            # the "
        "concepts\n"
        "print(phi, len(ces))\n",
        "before_note": "PyPhi 1.2 implemented IIT 3.0 and actual causation, and no "
        "version of IIT 4.0. Its documentation gives Φ = 2.3125 and 4 concepts for "
        "this example.",
        "after_title": "PyPhi 2.0: Substrate, pyphi.analyze",
        "after_code": "import pyphi\n"
        "\n"
        "substrate = pyphi.examples.iit4_2023_fig1a_substrate()   # "
        "units A, B, C\n"
        "state = (0, 1, 1)            # A off, B and C on; the first "
        "unit is the lowest bit\n"
        "\n"
        "analysis = pyphi.analyze(substrate, state)\n"
        "\n"
        "print(analysis.phi)          # φ_s, system integrated "
        "information\n"
        "print(analysis.big_phi)      # Φ, structure integrated "
        "information\n"
        "ces = analysis.ces           # the Φ-structure (a "
        "CauseEffectStructure)\n"
        "print(len(ces.distinctions), ces.relations.num_relations())\n",
        "after_note": "Prints φₛ = 0.133873, Φ = 4.365675, and 6 distinctions with "
        "45 relations, under the default IIT 4.0 (2026). The 1.2 "
        "example still computes: "
        "pyphi.analyze(pyphi.examples.basic_substrate(), (1, 0, 0), "
        'formalism="IIT_3_0").phi gives 2.312499.',
        "run": True,
    },
    {
        "id": "factored",
        "label": "Multi-valued & factored TPM",
        "before_title": "PyPhi 1.2: binary nodes, one dense TPM",
        "before_code": "import numpy as np\n"
        "import pyphi\n"
        "\n"
        "# Binary nodes only. The TPM is one array with a row for "
        "each of the\n"
        "# 2**n network states and a column for each node: P(node is "
        "ON).\n"
        "tpm = np.array([[0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0],\n"
        "                [1, 1, 0], [1, 1, 1], [1, 1, 1], [1, 1, "
        "0]])\n"
        "network = pyphi.Network(tpm)\n"
        "print(network.tpm.shape)      # (2, 2, 2, 3)\n",
        "before_note": "PyPhi 1.2 supported binary units only, and held the TPM as a "
        "single array over all 2^n states.",
        "after_title": "PyPhi 2.0: any alphabet, FactoredTPM",
        "after_code": "import numpy as np\n"
        "import pyphi\n"
        "\n"
        "# Multi-valued units: p53 (P) has three states, the two Mdm2 "
        "units have two.\n"
        "substrate = pyphi.examples.gomez_p53_mdm2_substrate()\n"
        "print(substrate.tpm.alphabet_sizes)\n"
        "analysis = pyphi.analyze(substrate, (0, 0, 1))        # state "
        "of (P, Mc, Mn)\n"
        "print(analysis.phi, analysis.big_phi)\n"
        "\n"
        "# Factored TPM: a ring of 100 units, each copying its left "
        "neighbour with\n"
        "# probability 0.9. Each unit's table is stored over its own "
        "input only.\n"
        "copy = np.array([[0.9, 0.1], [0.1, 0.9]])             # "
        "P(next state | input)\n"
        "parents = [((i - 1) % 100,) for i in range(100)]\n"
        "tpm = pyphi.FactoredTPM.from_factors([copy] * 100, parents)\n"
        "print(tpm.n_nodes, tpm.compact_factor(0).shape)\n"
        "print(tpm.row((1,) + (0,) * 99)[:3, 1])               # P(ON) "
        "of units 0, 1, 2\n",
        "after_note": "Prints (3, 2, 2); φₛ = 0.0 and Φ = 1.5 (the p53-Mdm2 network "
        "of Gómez et al. 2020 is deterministic, so φₛ = 0 under IIT "
        "4.0 (2026)); 100 (2, 2); and [0.1 0.9 0.1]. The 100-unit TPM "
        "can be built and queried, but analyzing a system needs a "
        "substrate of at most 63 units.",
        "run": True,
    },
    {
        "id": "macro",
        "label": "Intrinsic units & macro grains",
        "before_title": "PyPhi 1.2: CoarseGrain, MacroSubsystem, emergence",
        "before_code": "import pyphi\n"
        "\n"
        "network = pyphi.examples.macro_network()\n"
        "state = (0, 0, 0, 0)\n"
        "\n"
        "# Group nodes (0, 1) and (2, 3); each macro element is ON "
        "when both are ON.\n"
        "coarse_grain = pyphi.macro.CoarseGrain(\n"
        "    partition=((0, 1), (2, 3)),\n"
        "    grouping=(((0, 1), (2,)), ((0, 1), (2,))))\n"
        "macro_subsystem = pyphi.macro.MacroSubsystem(\n"
        "    network, state, coarse_grain=coarse_grain)\n"
        "print(pyphi.compute.phi(macro_subsystem))\n"
        "\n"
        "# Or search every coarse-graining for the one with maximal "
        "Φ.\n"
        "M = pyphi.macro.emergence(network, state)\n"
        "print(M.emergence, M.coarse_grain.partition)\n",
        "before_note": "The 1.2 documentation gives 0.597212 for this macro system "
        "and an emergence of 0.483323, under IIT 3.0. The 1.2 macro "
        "module was replaced in 2.0, and macro values computed with "
        "1.x do not reproduce (docs/migration/migration-2.0.md).",
        "after_title": "PyPhi 2.0: MacroUnit, intrinsic-unit criteria, grain search",
        "after_code": "import numpy as np\n"
        "import pyphi\n"
        "from pyphi.macro import MacroSystem, MacroUnit, coarse_grain, "
        "is_intrinsic_unit\n"
        "\n"
        "tpm = np.array([[0.05, 0.05], [0.05, 0.06], [0.06, 0.05], "
        "[0.95, 0.95]])\n"
        'substrate = pyphi.Substrate(tpm, node_labels=("A", "B"))\n'
        "state = (0, 0)\n"
        "# A macro unit over A and B that is ON when at least one of "
        "them is ON.\n"
        "unit = MacroUnit(constituents=(0, 1), update_grain=1,\n"
        "                 mapping=coarse_grain(2, on_counts={1, 2}))\n"
        "print(is_intrinsic_unit(substrate, unit, state).valid)\n"
        "print(MacroSystem.from_micro(substrate, (unit,), "
        "state).sia().phi)\n"
        "\n"
        "# Or search over grains for the intrinsic units and the "
        "complexes.\n"
        "result = pyphi.analyze(substrate, state, grains=True)\n"
        "print(result.maximal_complex.phi, "
        "result.maximal_complex.units[0].mapping)\n",
        "after_note": "Prints True, 0.148001, and 0.148001 (0, 1, 1, 1): the search "
        "returns the unit built by hand, against φₛ = 0.005107 for A "
        'and B as two micro units. Under formalism="IIT_4_0_2023", '
        "which the macro tutorial pins to reproduce Marshall et al. "
        "(2026), the search returns the both-ON coarse-graining with "
        "φₛ = 0.788334.",
        "run": True,
    },
    {
        "id": "matching",
        "label": "Exact matching",
        "before_title": "PyPhi 1.2",
        "before_code": "",
        "before_note": "PyPhi 1.2 had no implementation of perception or matching.",
        "after_title": "PyPhi 2.0: PerceptualSystem.exact_matching",
        "after_code": "import numpy as np\n"
        "from pyphi.matching import PerceptualSystem\n"
        "from pyphi.substrate_generator import build_substrate\n"
        "\n"
        "# w[i, j] is the weight from unit i to unit j. Units 0 and 1 "
        "are the sensory\n"
        "# interface; units 2, 3 and 4 are the system.\n"
        "w = np.zeros((5, 5))\n"
        "w[2:, 2:] = 0.4 - 0.2 * np.eye(3)       # connections among "
        "the system units\n"
        "w[0, 2] = w[1, 3] = 0.5                 # each sensory unit "
        "drives one of them\n"
        'substrate = build_substrate("sigmoid", w, determinism=2.0)\n'
        "ps = PerceptualSystem(substrate, system_indices=(2, 3, 4), "
        "sensory_indices=(0, 1))\n"
        "\n"
        "# A world in which the two sensory units usually agree.\n"
        "world = {(0, 0): 0.4, (1, 1): 0.4, (1, 0): 0.1, (0, 1): 0.1}\n"
        "result = ps.exact_matching(world, tau=2, tau_clamp=2, k=4)\n"
        "print(result.value, result.world_differentiation, "
        "result.noise_differentiation)\n",
        "after_note": "Prints matching 2.7273, the difference between the expected "
        "perceptual differentiation of sequences of 4 stimuli drawn "
        "from the world (15.0285) and from uniform noise (12.3013). "
        "The substrate is a small illustration written for this "
        "report, not one from the matching paper.",
        "run": True,
    },
    {
        "id": "campaigns",
        "label": "HPC campaigns",
        "before_title": "PyPhi 1.2: worker processes on one machine",
        "before_code": "import pyphi\n"
        "\n"
        "# One machine only: system cuts are evaluated in parallel "
        "worker processes.\n"
        "pyphi.config.PARALLEL_CUT_EVALUATION = True\n"
        "pyphi.config.NUMBER_OF_CORES = -1             # all "
        "available cores\n"
        "\n"
        "network = pyphi.examples.basic_network()\n"
        "results = {}\n"
        "for state in pyphi.utils.all_states(network.size):\n"
        "    try:\n"
        "        subsystem = pyphi.Subsystem(network, state)\n"
        "    except pyphi.exceptions.StateUnreachableError:\n"
        "        continue\n"
        "    results[state] = pyphi.compute.sia(subsystem)\n",
        "before_note": "PyPhi 1.2 had no tools for clusters: parallel evaluation "
        "used worker processes on one machine, and a sweep over a "
        "cluster had to be scripted by hand.",
        "after_title": "PyPhi 2.0: pyphi.campaign",
        "after_code": "from pyphi import campaign, examples\n"
        "\n"
        "# 1. On your machine: write a directory of self-contained "
        "HTCondor jobs.\n"
        "status = campaign.prepare(\n"
        '    {"fig1a": examples.iit4_2023_fig1a_substrate()},\n'
        '    states="all",              # every state of the three '
        "units\n"
        '    compute="sia",\n'
        '    directory="my-campaign",\n'
        "    jobs=2,                    # pack the cells into two "
        "cost-balanced tasks\n"
        ")\n"
        "print(status)\n"
        "\n"
        "# 2. On the cluster's access point, inside my-campaign/:  "
        "condor_submit pyphi.sub\n"
        "# 3. Afterwards, on any machine that has the directory:\n"
        '#      campaign.status("my-campaign")            # done, '
        "failed and pending tasks\n"
        '#      result = campaign.collect("my-campaign")  # the '
        "SweepResult of a local sweep\n",
        "after_note": "prepare prints a CampaignStatus: 2 tasks, 8 cells, 0 done, "
        "176 work units. With the two tasks run locally by `python -m "
        "pyphi.campaign run` in place of HTCondor, collect returned a "
        "SweepResult with 8 rows.",
        "run": True,
    },
    {
        "id": "mcp",
        "label": "MCP AI assistant",
        "before_title": "PyPhi 1.2",
        "before_code": "",
        "before_note": "PyPhi 1.2 had no MCP server or other interface for AI "
        "assistants.",
        "after_title": "PyPhi 2.0: pyphi-mcp (shell)",
        "after_code": "# In a new project: install PyPhi with the server, then "
        "register the server.\n"
        "uv init my-iit-project\n"
        "cd my-iit-project\n"
        'uv add "pyphi[mcp]"\n'
        "uv run pyphi-mcp install    # writes .mcp.json and a PyPhi "
        "block in AGENTS.md\n"
        "\n"
        "# Open the project with Claude Code and ask in plain "
        "language, for example:\n"
        '#   "Load the basic example and compute Φ in the state where '
        "A and B are on\n"
        '#    and C is off."\n'
        "claude\n",
        "after_note": "In the walkthrough of docs/howto/mcp-server.md the assistant "
        "answers this with the load_example and analyze tools: φₛ = "
        "0.0 and Φ = 1.857 over 3 distinctions and 2 relations. The "
        "server runs locally, in the environment where PyPhi is "
        "installed.",
        "run": False,
    },
]


# The release in eight points, for a reader with a minute. ``text`` may name
# quantities of the metrics file (see ``quantities``); ``plain`` stands in
# when one of them was not measured. A title and its text together have at
# most SUMMARY_WORDS words. check_content resolves each name in ``api``.
SUMMARY: list[dict[str, Any]] = [
    {
        "title": "Four formalisms, IIT 4.0 (2026) by default",
        "text": "IIT 4.0 (2023), IIT 3.0 and actual causation stay selectable. "
        "PyPhi implements {papers} papers; {paper_tests} of their results "
        "pass. Inconsistent settings raise an error.",
        "plain": "IIT 4.0 (2023), IIT 3.0 and actual causation stay selectable. "
        "Inconsistent settings raise an error.",
        "api": ["pyphi.iit4_2026", "pyphi.iit4_2023", "pyphi.iit3", "pyphi.actual"],
    },
    {
        "title": "Exact partition searches, no approximation",
        "text": "System analysis is {sia_live[speedup]} faster at "
        "{sia_live[units]} units and takes {sia_top[after]} at "
        "{sia_top[units]} ({old}: {sia_top[before]}, {sia_top[basis]}). The "
        "Fig. 6D cause-effect structure: {w[ces_fig6d][before]} → "
        "{w[ces_fig6d][after]}.",
        "plain": "The minimum partition of a system, and of each mechanism and "
        "purview, is found exactly.",
        "api": ["pyphi.System.sia", "pyphi.System.ces"],
    },
    {
        "title": "Intrinsic units across scales",
        "text": "`pyphi.macro` defines macro units by coarse-graining or "
        "blackboxing over units and update steps, applies the intrinsic-unit "
        "criteria, and runs a bounded search over grains for complexes "
        "(Marshall et al. 2026).",
        "api": [
            "pyphi.macro.MacroUnit",
            "pyphi.macro.is_intrinsic_unit",
            "pyphi.macro.complexes",
        ],
    },
    {
        "title": "Multi-valued units, compact TPMs",
        "text": "Units take any number of states, mixed within one substrate. "
        "`FactoredTPM` stores each unit over its inputs alone: a "
        "{w[factored_build][units]}-unit TPM builds in "
        "{w[factored_build][after]} (analysis: at most 63 units).",
        "plain": "Units take any number of states, mixed within one substrate. "
        "`FactoredTPM` stores each unit over its inputs alone (analysis: at "
        "most 63 units).",
        "api": ["pyphi.Substrate", "pyphi.FactoredTPM.from_factors"],
    },
    {
        "title": "Closed-form relations and exact matching",
        "text": "Relation counts, sums of relation φ, their moments and degree "
        "spectra come from the distinctions alone. `exact_matching` is an "
        "expectation over every stimulus sequence, with no sampling error.",
        "api": [
            "pyphi.relations.AnalyticalRelations.num_relations",
            "pyphi.relations.AnalyticalRelations.sum_phi",
            "pyphi.relations.AnalyticalRelations.sum_phi_moment",
            "pyphi.relations.AnalyticalRelations.degree_spectrum",
            "pyphi.matching.exact_matching",
        ],
    },
    {
        "title": "New research modules",
        "text": "`pyphi.estimate` infers a substrate from observed transitions "
        "as a posterior distribution. `pyphi.landscape` follows φₛ along a "
        "parameter, `pyphi.optimize` searches for substrates that maximize it, "
        "and `iit4.bounds` gives upper bounds with certificates.",
        "api": [
            "pyphi.estimate.estimate_substrate",
            "pyphi.landscape.landscape_section",
            "pyphi.optimize",
            "pyphi.formalism.iit4.bounds.system_phi_upper_bound",
        ],
    },
    {
        "title": "Immutable results with provenance",
        "text": "`pyphi.analyze`, `sweep` and `analyze_trajectory` return "
        "frozen, hashable results with `explain()` and `diff()`, typed JSON "
        "and msgpack serialization, and a `Provenance` record of versions and "
        "settings.",
        "api": [
            "pyphi.analyze",
            "pyphi.sweep",
            "pyphi.analyze_trajectory",
            "pyphi.Analysis.explain",
            "pyphi.Analysis.diff",
            "pyphi.save",
            "pyphi.provenance.Provenance",
        ],
    },
    {
        "title": "For AI assistants and clusters",
        "text": "`pyphi-mcp`, a local MCP server, counts the work before a run, "
        "bounds its memory and bundles an IIT reference. Parallel work can run "
        "on Dask, sweeps as HTCondor campaigns.",
        "api": [
            "pyphi.mcp.main",
            "pyphi.parallel.scheduler.default_scheduler",
            "pyphi.campaign.prepare",
        ],
    },
]

# Why the exact computations are fast: one card for each algorithm. ``text``
# says what the code does; ``measured`` is a line of timings from the metrics
# file, left out when a workload it names was not timed. Title, text and
# timings together have at most INSIGHT_WORDS words.
INSIGHTS: list[dict[str, Any]] = [
    {
        "title": "Per-unit factor tables",
        "text": "A partitioned probability is a product of one factor per "
        "unit, and a unit's factor depends only on which of its inputs the "
        "partition cuts. Tabulating those factors once lets array lookups "
        "evaluate every partition.",
        "measured": "{sia_live[speedup]} faster at {sia_live[units]} units",
        "api": ["pyphi.System.sia", "pyphi.System.find_mip"],
    },
    {
        "title": "Streamed search for 9 and 10 units",
        "text": "{sia_top[units]} units have {sia_top[partitions]} directed "
        "partitions. They are evaluated in blocks of 1,024 set partitions, "
        "keeping only rows whose normalized φ stays under a bound that no "
        "selected partition can exceed.",
        "plain": "The partitions are evaluated in blocks of 1,024 set "
        "partitions, keeping only rows whose normalized φ stays under a bound "
        "that no selected partition can exceed.",
        "measured": "{sia_top[units]} units in {sia_top[after]}",
        "api": ["pyphi.System.sia"],
    },
    {
        "title": "Dinkelbach bounds for large mechanisms",
        "text": "Above 10,000 partitions, φ and its normalization are sums "
        "over target units once the source partition is fixed. Dinkelbach's "
        "method bounds each source partition, and only partitions a bound "
        "admits are evaluated exactly.",
        "measured": "{w[mip_88_cause][partitions]} partitions in "
        "{w[mip_88_cause][after]}",
        "api": ["pyphi.System.find_mip"],
    },
    {
        "title": "Factor products and variable elimination",
        "text": "The forward cause repertoire is a product of one array per "
        "mechanism unit. The unconstrained forward effect repertoire sums out "
        "one mechanism unit at a time, so on a ring its arrays have a few "
        "dozen entries, not 2ⁿ.",
        "api": [
            "pyphi.core.repertoire_algebra.forward_cause_repertoire",
            "pyphi.core.repertoire_algebra.unconstrained_forward_effect_repertoire",
        ],
    },
    {
        "title": "Parent-only FactoredTPM",
        "text": "Each unit's table is stored over its inputs alone, not as an "
        "array with an axis for every unit. That removes NumPy's 64-axis "
        "limit, and a row lookup reads a smaller array.",
        "measured": "{w[factored_build][units]}-unit TPM built in "
        "{w[factored_build][after]} · row lookup {w[factored_row][speedup]} "
        "faster",
        "api": ["pyphi.FactoredTPM.from_factors", "pyphi.FactoredTPM.row"],
    },
    {
        "title": "Reachability by boolean elimination",
        "text": "A state is reachable when some previous state gives every "
        "unit its value with nonzero probability. A unit's condition involves "
        "only its inputs, so variables are eliminated one at a time over "
        "boolean tables.",
        "measured": "{w[state_reachable][units]} units: "
        "{w[state_reachable][before]} → {w[state_reachable][after]}",
        "api": ["pyphi.validate.state_reachable"],
    },
    {
        "title": "Closed-form partition counts",
        "text": "The cost estimate takes partition counts from sums over "
        "Stirling numbers and enumerates no partition. Its work limit also "
        "counts connectivity checks, so a capped estimate stops sooner.",
        "measured": "{w[estimate_analysis][units]} units: "
        "{w[estimate_analysis][before]} → {w[estimate_analysis][after]}",
        "api": ["pyphi.estimate_analysis"],
    },
    {
        "title": "Closed-form sums over relations",
        "text": "A relation's φ is the number of purview units its "
        "distinctions share times their smallest density, so sums over "
        "relations are taken unit by unit from exact integer counts, without "
        "enumeration.",
        "measured": "differentiation {w[analytical_differentiation][speedup]} "
        "· richness {w[richness][speedup]} · exact matching in "
        "{w[exact_matching][after]}",
        "api": [
            "pyphi.matching.Differentiation.analytical_differentiation",
            "pyphi.matching.Perception.richness",
            "pyphi.matching.exact_matching",
        ],
    },
    {
        "title": "Stepwise macro contraction",
        "text": "The distribution over a macro unit's sequences of micro "
        "states is contracted one micro step at a time, keeping only the "
        "states the next step reads. Systems with equal kernel fingerprints "
        "are evaluated once.",
        "measured": "{w[macro_sequences][speedup]} faster · peak memory "
        "{w[macro_sequences][memory]}",
        "api": ["pyphi.macro.MacroSystem", "pyphi.macro.complexes"],
    },
    {
        "title": "Relation faces computed on demand",
        "text": "Faces are computed only when a view reads them, and the "
        "search stops once a partial intersection of purviews is empty. The "
        "matrix view takes pairwise sums of relation φ in closed form.",
        "measured": "lattice view {w[plot_ces_lattice][speedup]} · matrix "
        "view {w[plot_ces_matrix][speedup]}",
        "api": ["pyphi.visualize.plot_ces"],
    },
    {
        "title": "Less overhead on every call",
        "text": "`Provenance.capture()` looks up the installed version once "
        "per process, and a partition sweep captures provenance only for the "
        "partitions it returns. `analyze_trajectory` analyzes each distinct "
        "state once, and `block_reducible` tests connectivity on bitmasks.",
        "measured": "provenance record {w[provenance][before]} → {w[provenance][after]}",
        "api": [
            "pyphi.provenance.Provenance.capture",
            "pyphi.analyze_trajectory",
            "pyphi.connectivity.block_reducible",
        ],
    },
]

# The sentence above the insight cards. The tolerance is the one written in
# the self-checks of pyphi.formalism.iit4 and its _mechanism_mip module.
EXACTNESS = (
    "None of these speedups comes from an approximation. The fast IIT 4.0 "
    "searches only select partitions: the minimum, its ties and the runner-up "
    "are then evaluated by the general `evaluate_partition`, and if the two "
    "disagree by more than 10⁻¹¹ PyPhi warns and runs the general search."
)
EXACTNESS_API = [
    "pyphi.formalism.queries.evaluate_partition",
    "pyphi.formalism.iit4.evaluate_partition",
]

# Numbers that SUMMARY and INSIGHTS quote from the code, by the name that
# holds each. check_content compares them with the code.
QUOTED_CONSTANTS = {
    "pyphi.formalism.iit4._system_mip._SET_PARTITIONS_PER_BLOCK": 1024,
    "pyphi.formalism.iit4._system_mip.MAX_TABULATED_UNITS": 8,
    "pyphi.formalism.iit4._system_mip.MAX_STREAMED_UNITS": 10,
    "pyphi.formalism.iit4._mechanism_mip.SEARCH_ABOVE_PARTITIONS": 10_000,
}


# ---------------------------------------------------------------------------
# The HTML page: helpers
# ---------------------------------------------------------------------------

WORKLOAD_TABS = (
    ("all", "All"),
    ("core", "Core IIT 4.0 kernels"),
    ("extensions", "Large substrates & research extensions"),
    ("overhead", "Visualization & overhead"),
)

PROVENANCE_WORDS = {
    "measured_live": "measured live on this machine, on both versions where both ran",
    "measured_extrapolated_baseline": (
        "PyPhi 2.0 measured live; the earlier version's time extrapolated from "
        "an exact count of partitions and a measured time per partition"
    ),
    "repository_metric": "counted from the git repository, or checked in the 2.0 tree",
    "reported_prior_run": "quoted from the log of an earlier full test run",
}


def esc(text: Any) -> str:
    """Escape text for HTML."""
    return html.escape(str(text), quote=True)


def inline(text: str) -> str:
    """Escape text and turn `code` spans into ``<code>`` elements."""
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", esc(text))


def code_block(source: str) -> str:
    """Render source code, with comments marked so they can be dimmed."""
    lines = []
    for line in source.rstrip("\n").split("\n"):
        match = re.search(r"(^|\s)#(\s|$)", line)
        if match:
            cut = match.start() + len(match.group(1))
            lines.append(f'{esc(line[:cut])}<span class="cm">{esc(line[cut:])}</span>')
        else:
            lines.append(esc(line))
    return "<pre><code>" + "\n".join(lines) + "</code></pre>"


def changed_words(shortstat: str) -> str:
    """Reword ``git diff --shortstat``: files changed, lines added and removed."""
    numbers = [int(n) for n in re.findall(r"\d+", shortstat)]
    if len(numbers) != 3:
        return shortstat
    files, added, removed = numbers
    return f"{files:,} files changed: {added:,} lines added, {removed:,} removed"


def plural(count: int, noun: str) -> str:
    """Return ``1 example`` or ``3 examples``."""
    return f"{count:,} {noun}" if count == 1 else f"{count:,} {noun}s"


def in_words(count: int) -> str:
    """Spell out a count below ten, as running text does: ``four``, ``12``."""
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight")
    return words[count] if 0 <= count < len(words) else f"{count:,}"


def megabytes(size: int) -> str:
    """Format a file size in megabytes (10^6 bytes)."""
    return f"{size / 1e6:.2f} MB"


def segmented(group: str, options: Any, label: str) -> str:
    """Render a group of buttons of which one is pressed."""
    buttons = "".join(
        f'<button class="btn" type="button" data-value="{esc(value)}" '
        f'aria-pressed="{"true" if index == 0 else "false"}">{esc(text)}</button>'
        for index, (value, text) in enumerate(options)
    )
    return (
        f'<div class="seg" role="group" aria-label="{esc(label)}" '
        f'data-group="{group}">{buttons}</div>'
    )


# ---------------------------------------------------------------------------
# The HTML page: sections
# ---------------------------------------------------------------------------


def hero_section(metrics: dict[str, Any], facts: dict[str, Any], title: str) -> str:
    """Render the headline, the summary and the two sets of key figures."""
    old, largest, matched = facts["baseline"], facts["largest"], facts["matched"]
    snapshots, repository = facts["snapshots"], metrics["repository"]
    first, rc, new = snapshots["v1.2.0"], snapshots["baseline"], snapshots["candidate"]
    live = facts["both_live"]
    summary = [
        f"On one core, PyPhi 2.0 computes the exact system integrated information "
        f"of a ring of {largest['units']} units, searching all "
        f"{format_count(largest['partitions'])} of its partitions, in "
        f"{format_seconds(largest['candidate']['cold'])}."
    ]
    if matched is not None:
        text = (
            f"The earlier version, {old['tag']}, needed "
            f"{format_seconds(matched['baseline']['cold'])} for {matched['units']} units"
        )
        if "baseline_extrapolated" in largest and "baseline" not in largest:
            text += (
                f", and by extrapolation about "
                f"{format_seconds(largest['baseline_extrapolated']['seconds'])} for "
                f"{largest['units']}"
            )
        summary.append(text + ".")
    summary.append(
        f"The {len(live)} other workloads timed on both versions run "
        f"{format_factor(facts['min_speedup']['speedup'])} to "
        f"{format_factor(facts['max_speedup']['speedup'])} faster, with a median of "
        f"{format_factor(facts['median_speedup'])}."
    )

    def tile(kind: str, value: str, note: str) -> str:
        return (
            f'<div class="kpi"><p class="k">{esc(kind)}</p><b>{esc(value)}</b>'
            f"<span>{esc(note)}</span></div>"
        )

    papers = metrics.get("papers")
    generation = [
        tile(
            "Commits",
            f"{repository['commits']['since_v1.2.0']:,}",
            f"since PyPhi 1.2.0 of {format_date(first['date'])}",
        ),
        tile(
            "Package source",
            f"{first['source_lines']:,} → {new['source_lines']:,} lines",
            f"{first['source_modules']} → {new['source_modules']} modules",
        ),
        tile(
            "Test functions",
            f"{first['test_functions']:,} → {new['test_functions']:,}",
            f"{first['test_files']} → {new['test_files']} test files",
        ),
        tile(
            "Strictly typed modules",
            f"{first['pyright_strict_modules']} → {new['pyright_strict_modules']}",
            "modules that pass pyright in strict mode and are held to it",
        ),
    ]
    if papers:
        verified = papers["verification"]
        registered = papers.get("formalisms", {})
        names = registered.get("formalisms", []) + registered.get(
            "actual_causation_formalisms", []
        )
        if names:
            generation.append(
                tile(
                    "Formalisms",
                    str(len(names)),
                    ", ".join(names) + f"; default {registered['default_formalism']}",
                )
            )
        generation.append(
            tile(
                "Papers implemented",
                str(len(papers["entries"])),
                f"{verified['names_resolved']} public names mapped to their "
                f"concepts; {verified['passed']:,} of {verified['test_cases']:,} "
                "cited test cases pass",
            )
        )
    tests = facts["tests"]
    overhaul = [
        tile(
            "Largest exact system analysis",
            f"{largest['units']} units in "
            f"{format_seconds(largest['candidate']['cold'])}",
            f"{old['short']}: {matched['units']} units in "
            f"{format_seconds(matched['baseline']['cold'])}"
            if matched is not None
            else "first call in a fresh process",
        ),
        tile(
            "Median speedup",
            format_factor(facts["median_speedup"]),
            f"over {len(live)} workloads timed on both versions; range "
            f"{format_factor(facts['min_speedup']['speedup'])} to "
            f"{format_factor(facts['max_speedup']['speedup'])}",
        ),
        tile(
            "Tests collected" if facts["tests_are_collected"] else "Tests passed",
            f"{tests['baseline']:,} → {tests['candidate']:,}",
            "test cases pytest collects in each tree"
            if facts["tests_are_collected"]
            else "in the last full run on record for each tree",
        ),
        tile(
            "Typing",
            f"{rc['pyright_strict_modules']} → {new['pyright_strict_modules']} "
            "strict modules",
            f"“type: ignore” comments: {rc['type_ignore_comments']} → "
            f"{new['type_ignore_comments']}",
        ),
    ]
    if "wheel" in facts:
        wheel = facts["wheel"]
        overhaul.append(
            tile(
                "Wheel",
                f"{megabytes(wheel['before'])} → {megabytes(wheel['after'])}",
                f"{abs(wheel['change']):.1%} "
                f"{'smaller' if wheel['change'] < 0 else 'larger'}, built from each "
                "commit",
            )
        )
    overhaul.append(
        tile(
            "Change",
            f"{repository['commits']['baseline_to_candidate']} commits",
            changed_words(repository["changed_since_baseline"]),
        )
    )
    toggle = segmented(
        "kpi",
        (
            ("overhaul", f"{old['tag']} → 2.0"),
            ("generation", "PyPhi 1.2 → 2.0"),
        ),
        "Which comparison the key figures show",
    )
    return f"""
<section id="top"><div class="wrap">
<p class="eyebrow">PyPhi 2.0 release report · measured {esc(facts["date"])}</p>
<h1>{esc(title)}</h1>
<p class="lede">{esc(" ".join(summary))}</p>
{toggle}
<div class="kpis on" data-view="overhaul">
<p class="view">The pre-release overhaul: {esc(old["tag"])} (main at
{esc(facts["baseline_commit"])}) against the release branch. Timings measured
on this machine.</p>{"".join(overhaul)}</div>
<div class="kpis" data-view="generation">
<p class="view">The generational leap: PyPhi 1.2.0 against the release branch,
counted from the git history. PyPhi 1.2 was not timed.</p>{"".join(generation)}</div>
</div></section>"""


def summary_items(values: dict[str, Any]) -> list[tuple[str, str]]:
    """Return the title and text of each summary bullet, numbers filled in."""
    return [
        (item["title"], fill(item["text"], values) or item.get("plain", ""))
        for item in SUMMARY
    ]


def insight_items(values: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the insight cards with their numbers filled in."""
    return [
        {
            "title": item["title"],
            "text": fill(item["text"], values) or item.get("plain", ""),
            "measured": fill(item.get("measured", ""), values),
            "api": item["api"],
        }
        for item in INSIGHTS
    ]


def text_problems(values: dict[str, Any]) -> list[str]:
    """List summary bullets and insight cards that are empty or too long."""
    problems = []
    for title, text in summary_items(values):
        words = count_words(f"{title} {text}")
        if not text or words > SUMMARY_WORDS:
            problems.append(
                f"summary bullet {title!r} has {words} words (limit {SUMMARY_WORDS})"
            )
    for item in insight_items(values):
        words = count_words(f"{item['title']} {item['text']} {item['measured']}")
        if not item["text"] or words > INSIGHT_WORDS:
            problems.append(
                f"insight {item['title']!r} has {words} words (limit {INSIGHT_WORDS})"
            )
    return problems


def summary_section(values: dict[str, Any]) -> str:
    """Render the release in eight points."""
    items = "".join(
        f"<li><b>{inline(title)}</b>{inline(text)}</li>"
        for title, text in summary_items(values)
    )
    return f"""
<section id="summary"><div class="wrap">
<h2>PyPhi 2.0 in 60 seconds</h2>
<ol class="sum">{items}</ol>
</div></section>"""


def insight_section(values: dict[str, Any]) -> str:
    """Render why the exact computations are fast: one card per algorithm."""
    cards = []
    for item in insight_items(values):
        # A long dotted name may wrap after any of its dots.
        names = ", ".join(
            f"<code>{esc(name).replace('.', '.<wbr>')}</code>" for name in item["api"]
        )
        cards.append(
            f'<article class="in"><h4>{inline(item["title"])}</h4>'
            f"<p>{inline(item['text'])}</p>"
            + (f'<p class="m">{esc(item["measured"])}</p>' if item["measured"] else "")
            + f'<p class="api">{names}</p></article>'
        )
    return (
        f'<h3 id="insights" style="margin-top:34px">Why it is so fast: '
        f"{len(cards)} exact algorithmic insights</h3>"
        f'<p class="exact">{inline(EXACTNESS)}</p>'
        f'<ol class="ins">{"".join(f"<li>{card}</li>" for card in cards)}</ol>'
    )


def scaling_section(facts: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Render the system-analysis chart; return it with its readout data."""
    series, live, old = facts["series"], facts["live"], facts["baseline"]["short"]
    last_live = max(live, key=lambda e: e["units"])
    beyond = [
        e
        for e in series
        if "baseline_extrapolated" in e and e["units"] > last_live["units"]
    ]
    width, height, left, right, top, bottom = 760, 440, 62, 16, 44, 44
    first_units, last_units = series[0]["units"], series[-1]["units"]
    times = [e["candidate"]["cold"] for e in series]
    times += [t for e in series for t in e["candidate"].get("warm", [])]
    times += [e["baseline"]["cold"] for e in live]
    times += [e["baseline_extrapolated"]["seconds_high"] for e in beyond]
    low, high = math.log10(min(times) / 2.5), math.log10(max(times) * 4)

    def x(units: float) -> float:
        span = (last_units + 0.5) - (first_units - 0.5)
        return left + (units - (first_units - 0.5)) / span * (width - left - right)

    def y(seconds: float) -> float:
        fraction = (math.log10(seconds) - low) / (high - low)
        return top + (1 - fraction) * (height - top - bottom)

    def path(points: list[tuple[float, float]]) -> str:
        return " ".join(
            f"{'M' if index == 0 else 'L'}{x(u):.1f} {y(t):.1f}"
            for index, (u, t) in enumerate(points)
        )

    parts = [
        f'<svg class="sia" viewBox="0 0 {width} {height}" role="img" '
        f'aria-labelledby="sia-title"><title id="sia-title">Wall time of one system '
        f"analysis against the number of units, for {esc(old)} and PyPhi 2.0</title>"
    ]
    start = x(last_live["units"] + 0.5)
    if beyond:
        parts.append(
            f'<rect class="band" x="{start:.1f}" y="{top}" '
            f'width="{width - right - start:.1f}" height="{height - top - bottom}"/>'
        )
    for seconds, label in TIME_TICKS:
        if low <= math.log10(seconds) <= high:
            parts.append(
                f'<line class="grid" x1="{left}" x2="{width - right}" '
                f'y1="{y(seconds):.1f}" y2="{y(seconds):.1f}"/>'
                f'<text x="{left - 8}" y="{y(seconds) + 4:.1f}" text-anchor="end">'
                f"{label}</text>"
            )
    if beyond:
        # After the grid lines, with an outline in the band's colour, so that no
        # grid line crosses the label.
        parts.append(
            f'<text class="hl hb" x="{start + 8:.1f}" y="{top + 18}">'
            f"{esc(old)} not run: extrapolated</text>"
        )
    parts.append(
        f'<text x="{left}" y="14">Partitions of the system, each one evaluated</text>'
    )
    parts.extend(
        f'<text x="{x(entry["units"]):.1f}" y="{top - 10}" text-anchor="middle">'
        f"{short_count(entry['partitions'])}</text>"
        f'<text x="{x(entry["units"]):.1f}" y="{height - bottom + 18}" '
        f'text-anchor="middle">{entry["units"]}</text>'
        for entry in series
    )
    parts.append(
        f'<text x="{(left + width - right) / 2:.1f}" y="{height - 6}" '
        f'text-anchor="middle">Units in the system</text>'
        f'<line id="xh" class="xh" x1="0" x2="0" y1="{top}" y2="{height - bottom}"/>'
    )
    if beyond:
        dashed = [(last_live["units"], last_live["baseline"]["cold"])]
        dashed += [(e["units"], e["baseline_extrapolated"]["seconds"]) for e in beyond]
        parts.append(f'<path class="bx" d="{path(dashed)}"/>')
        for entry in beyond:
            extrapolated = entry["baseline_extrapolated"]
            parts.append(
                f'<line class="bx" x1="{x(entry["units"]):.1f}" '
                f'x2="{x(entry["units"]):.1f}" '
                f'y1="{y(extrapolated["seconds_low"]):.1f}" '
                f'y2="{y(extrapolated["seconds_high"]):.1f}" stroke-dasharray="none"/>'
                f'<circle class="bo" cx="{x(entry["units"]):.1f}" '
                f'cy="{y(extrapolated["seconds"]):.1f}" r="5"/>'
            )
    measured = path([(e["units"], e["baseline"]["cold"]) for e in live])
    parts.append(f'<path class="b" d="{measured}"/>')
    parts.extend(
        f'<circle class="bd" cx="{x(e["units"]):.1f}" '
        f'cy="{y(e["baseline"]["cold"]):.1f}" r="5"/>'
        for e in live
    )
    parts.extend(
        f'<circle class="cw" cx="{x(e["units"]):.1f}" cy="{y(t):.1f}" r="2.6"/>'
        for e in series
        for t in e["candidate"].get("warm", [])
    )
    first_calls = path([(e["units"], e["candidate"]["cold"]) for e in series])
    parts.append(f'<path class="c" d="{first_calls}"/>')
    parts.extend(
        f'<circle class="cd" cx="{x(e["units"]):.1f}" '
        f'cy="{y(e["candidate"]["cold"]):.1f}" r="5.5"/>'
        for e in series
    )
    # Direct labels.
    anchor = live[-2] if len(live) > 1 else live[-1]
    parts.append(
        f'<text class="lb hl" x="{x(anchor["units"]) - 10:.1f}" '
        f'y="{y(anchor["baseline"]["cold"]) - 8:.1f}" text-anchor="end">'
        f"{esc(old)}, measured</text>"
    )
    near = series[-2]
    shaded = " hb" if beyond and near["units"] > last_live["units"] else ""
    parts.append(
        f'<text class="lc hl{shaded}" x="{x(near["units"]) + 8:.1f}" '
        f'y="{y(near["candidate"]["cold"]) + 22:.1f}">PyPhi 2.0</text>'
    )
    repeats = next((e for e in series[1:] if e["candidate"].get("warm")), None)
    if repeats is not None:
        median = statistics.median(repeats["candidate"]["warm"])
        parts.append(
            f'<text class="lc hl" style="font-weight:400" '
            f'x="{x(repeats["units"]) + 9:.1f}" y="{y(median) + 4:.1f}">'
            "repeat calls</text>"
        )
    # One hover target for each number of units.
    step = x(first_units + 1) - x(first_units)
    points = []
    for index, entry in enumerate(series):
        centre = x(entry["units"])
        parts.append(
            f'<rect class="hit" data-i="{index}" tabindex="0" '
            f'x="{centre - step / 2:.1f}" y="{top}" width="{step:.1f}" '
            f'height="{height - top - bottom}">'
            f"<title>{entry['units']} units</title></rect>"
        )
        candidate = entry["candidate"]
        point = {
            "x": round(centre, 1),
            "units": str(entry["units"]),
            "parts": f"{entry['partitions']:,}",
            "cand": format_seconds(candidate["cold"]),
            "steady": format_seconds(candidate["steady"])
            if "steady" in candidate
            else "not repeated",
            "speed": format_factor(entry["speedup"]),
            "check": "",
            "runs": replicate_note(old, entry.get("baseline", {}), candidate),
        }
        if "baseline" in entry:
            point["base"] = format_seconds(entry["baseline"]["cold"])
            point["basekind"] = "measured live"
            check = entry.get("extrapolation_check")
            if check:
                point["check"] = (
                    "Check of the extrapolation at this size: it predicts "
                    f"{format_seconds(check['predicted_seconds'])}, "
                    f"{check['predicted_over_measured']:.2f} times the measured time."
                )
        else:
            extrapolated = entry["baseline_extrapolated"]
            point["base"] = "≈ " + format_seconds(extrapolated["seconds"])
            point["basekind"] = (
                f"extrapolated; {format_seconds(extrapolated['seconds_low'])} to "
                f"{format_seconds(extrapolated['seconds_high'])} over "
                f"{len(extrapolated['per_partition_seconds_by_batch'])} batches"
            )
        points.append(point)
    parts.append("</svg>")
    shown = points[-1]
    rows = (
        ("Partitions", "parts"),
        (old, "base"),
        ("", "basekind"),
        ("PyPhi 2.0, first call", "cand"),
        ("PyPhi 2.0, repeat calls", "steady"),
        ("Speedup, first call", "speed"),
    )
    readout = (
        '<div class="readout" aria-live="polite"><h3><span data-f="units">'
        f"{shown['units']}</span> units</h3><dl>"
        + "".join(
            f'<dt>{esc(label)}</dt><dd data-f="{key}">{esc(shown[key])}</dd>'
            for label, key in rows
        )
        + f'</dl><p class="note" data-f="runs">{esc(shown["runs"])}</p>'
        f'<p class="note" data-f="check">{esc(shown["check"])}</p>'
        '<p class="note screen">Point at a column of the chart, or tab to it, to '
        "read its values.</p></div>"
    )
    return f'<div class="chart"><div>{"".join(parts)}</div>{readout}</div>', points


def replicate_note(old: str, baseline: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Say what each fresh process measured, where a run was made in several."""
    listed = [
        f"{name} {', '.join(format_seconds(value) for value in side['replicates'])}"
        for name, side in ((old, baseline), ("PyPhi 2.0", candidate))
        if len(side.get("replicates", ())) > 1
    ]
    if not listed:
        return ""
    note = f"In each fresh process: {'; '.join(listed)}. The median is the time shown."
    if baseline.get("method") == "live" and len(baseline.get("replicates", ())) < 2:
        note += f" {old} was run in one process."
    return note


RESULT_NAMES = {
    "phi": "φ",
    "sum_phi_distinctions": "the summed φ of the distinctions",
    "value": "the differentiation",
    "richness": "the richness",
}


def workload_details(workload: dict[str, Any], old: str) -> str:
    """Render what a workload's row shows when it is opened."""
    candidate, baseline = workload.get("candidate", {}), workload.get("baseline", {})
    ours, theirs = candidate.get("info", {}), baseline.get("info", {})
    statistic = (
        "the first call in a fresh process"
        if workload["statistic"] == "first_call"
        else "the steady time per call (median of repeats)"
    )
    lines = [
        f"<p><code>{esc(workload['api'])}</code> · {esc(workload['formalism'])} · "
        f"timed as {statistic}.</p>"
    ]
    method = baseline.get("method")
    notes = [note] if (note := replicate_note(old, baseline, candidate)) else []
    if method == "live":
        if workload["statistic"] == "first_call" and "steady" in candidate:
            if "steady" in baseline:
                notes.append(
                    f"On repeat calls, with caches cleared, {old} took "
                    f"{format_seconds(baseline['steady'])} and PyPhi 2.0 "
                    f"{format_seconds(candidate['steady'])}: "
                    f"{format_factor(baseline['steady'] / candidate['steady'])}."
                )
            else:
                notes.append(
                    "On repeat calls, with caches cleared, PyPhi 2.0 took "
                    f"{format_seconds(candidate['steady'])}; no repeat call was "
                    f"timed on {old}."
                )
        for key, name in RESULT_NAMES.items():
            if key in ours and key in theirs:
                notes.append(
                    f"Both versions return {name} = {ours[key]:.6g}; the two values "
                    f"differ by {abs(ours[key] - theirs[key]):.1g}."
                )
        if "peak_mib" in ours and "peak_mib" in theirs:
            notes.append(
                f"Peak traced memory: {theirs['peak_mib']:.0f} MiB on {old}, "
                f"{ours['peak_mib']:.1f} MiB on PyPhi 2.0."
            )
        if "sum_above_diagonal_drawn" in ours and "sum_above_diagonal_drawn" in theirs:
            notes.append(
                "Summed relation φ drawn above the diagonal: "
                f"{theirs['sum_above_diagonal_drawn']:.2f} on {old}, "
                f"{ours['sum_above_diagonal_drawn']:.2f} on PyPhi 2.0."
            )
        if "setup_seconds_ces" in ours and "setup_seconds_ces" in theirs:
            notes.append(
                "Computing the structure beforehand is not part of this timing; it "
                f"took {format_seconds(theirs['setup_seconds_ces'])} on {old} and "
                f"{format_seconds(ours['setup_seconds_ces'])} on PyPhi 2.0."
            )
    elif method == "exact_partition_count_x_sampled_per_partition":
        notes.append(
            f"{old} was not run to completion. Its time is the exact number of "
            f"partitions, {baseline['partitions']:,}, times the mean time per "
            f"partition over a sample ({baseline['sample']}). Over the batches of "
            f"the sample this gives {format_seconds(baseline['seconds_low'])} to "
            f"{format_seconds(baseline['seconds_high'])}. It leaves out "
            f"{baseline['excludes']}."
        )
    elif method == "stopped_at_cap":
        notes.append(
            f"{old} was stopped after {baseline['lower_bound_seconds']:.0f} s "
            "without finishing, so the speedup is a lower bound."
        )
    elif method == "unavailable":
        notes.append(baseline["note"])
        if "error" in theirs:
            notes.append(f"{old} raises: {theirs['error']}.")
    if "sequences_at_longest_window" in ours:
        digits = len(str(ours["sequences_at_longest_window"])) - 1
        notes.append(
            f"{ours['stimuli']} stimuli and windows of {ours['window_lengths'][0]} to "
            f"{ours['window_lengths'][1]} stimuli; the longest window has more than "
            f"10^{digits} sequences. Unfolding the {ours['stimuli']} triggered "
            "structures beforehand took "
            f"{format_seconds(ours['setup_seconds_unfolding_structures'])} and is "
            "not part of this timing."
        )
    if notes:
        lines.append(f"<p>{esc(' '.join(notes))}</p>")
    lines.append(f"<p><b>Why the result is exact.</b> {esc(workload['why_exact'])}</p>")
    return "".join(lines)


def workload_section(metrics: dict[str, Any], facts: dict[str, Any]) -> str:
    """Render the workload explorer: one row per workload, with its speedup."""
    old = facts["baseline"]["short"]
    workloads = metrics["workloads"]
    compared = [w for w in workloads if "speedup" in w]
    top = max(w["speedup"] for w in compared)
    top_live = facts["max_speedup"]["speedup"]
    decades = math.ceil(math.log10(top))
    order = {"core": 0, "extensions": 1, "overhead": 2}
    rows = []
    for workload in sorted(
        workloads, key=lambda w: (order[w["category"]], -w.get("speedup", 0.0))
    ):
        after = format_seconds(workload["candidate_seconds"])
        if "speedup" not in workload:
            bar = ""
            factor = '<span class="tag n">new in 2.0</span>'
            times = f"not possible → {after}"
        else:
            speedup, method = workload["speedup"], workload["baseline"].get("method")
            live = workload["provenance"] == "measured_live"
            bound = workload.get("speedup_is_lower_bound", False)
            log = max(math.log10(speedup), 0) / decades
            linear = min(speedup / top_live, 1.0)
            bar = (
                f'<i class="bar{"" if live else " x"}" '
                f'style="--log:{log:.4f};--lin:{linear:.4f}"></i>'
            )
            mark = "" if live else "≥ " if bound else "≈ "
            factor = mark + format_factor(speedup)
            before = format_seconds(workload["baseline_seconds"])
            times = f"{mark and ('> ' if bound else '≈ ')}{before} → {after}"
            if not live:
                times += (
                    '<br><span class="tag x">'
                    + (
                        f"{esc(old)} stopped early"
                        if method == "stopped_at_cap"
                        else f"{esc(old)} extrapolated"
                    )
                    + "</span>"
                )
        rows.append(
            f'<details class="wl" data-cat="{workload["category"]}"><summary>'
            f'<span class="nm"><b>{esc(workload["title"])}</b>'
            f"<span>{esc(workload['detail'])}</span></span>"
            f'<span class="track">{bar}</span><span class="fx">{factor}</span>'
            f'<span class="tm">{times}</span></summary>'
            f'<div class="more">{workload_details(workload, old)}</div></details>'
        )
    superscripts = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
    marks = range(0, decades + 1, 2)

    def edge(position: float) -> str:
        """Keep the first and the last label of an axis inside it."""
        return " f" if position == 0 else " l" if position == 1 else ""

    log_ticks = "".join(
        f'<i class="lo{edge(k / decades)}" style="left:{k / decades:.1%}">'
        + (
            "1×"
            if k == 0
            else f"{10**k:,}×"
            if k < 5
            else f"10{str(k).translate(superscripts)}×"
        )
        + "</i>"
        for k in marks
    )
    linear_ticks = "".join(
        f'<i class="li{edge(fraction)}" style="left:{fraction:.0%}">'
        + ("0" if fraction == 0 else format_factor(top_live * fraction, 2))
        + "</i>"
        for fraction in (0, 0.5, 1)
    )
    head = (
        '<div class="wlh"><span>Workload</span>'
        f'<span class="axis">{log_ticks}{linear_ticks}</span>'
        f"<span>Speedup</span><span>{esc(old)} → PyPhi 2.0</span></div>"
    )
    controls = (
        '<div class="tools">'
        + segmented("cat", WORKLOAD_TABS, "Kind of workload")
        + segmented(
            "scale",
            (("log", "Log scale"), ("lin", "Linear scale")),
            "Scale of the bars",
        )
        + "</div>"
    )
    return (
        f'{controls}<div id="wls">{head}{"".join(rows)}</div>'
        '<p class="note"><span class="screen">Open a row for the call that was '
        "timed, how its numbers were obtained and why the result is exact. </span>"
        f"Hatched bars compare with an extrapolated time for {esc(old)}"
        '<span class="screen">; on the linear scale they run off the axis</span>.</p>'
    )


def paper_section(metrics: dict[str, Any]) -> str:
    """Render one card per paper, opening to what PyPhi implements of it."""
    papers = metrics.get("papers")
    if not papers:
        return "<p>The metrics file has no list of papers.</p>"
    cards = []
    for paper in papers["entries"]:
        tests = paper["tests"]
        cases, passed = paper_cases(tests)
        # "distinct" where the paper cites a test file and a test inside it.
        kind = (
            "distinct test cases"
            if len(distinct_tests(tests)) < len(tests)
            else ("test cases")
        )
        counts = [plural(len(paper["implemented"]), "concept")]
        if paper["examples"]:
            counts.append(plural(len(paper["examples"]), "example"))
        counts.append(
            f"{passed} of {cases} {kind} pass" if cases else "no test cites it"
        )
        concepts = "".join(
            f"<tr><td>{esc(item['concept'])}</td><td>{esc(item['equations'])}</td>"
            f"<td><code>{esc(item['api'])}</code></td></tr>"
            for item in paper["implemented"]
        )
        body = [
            f"<p>{esc(paper['authors'])} ({paper['year']}). "
            f'<a href="{esc(paper["link"])}">{esc(paper["venue"])}</a>.</p>',
            f"<p>{esc(paper['role'])}</p>",
            "<table><thead><tr><th>Concept</th><th>Cited as</th><th>In PyPhi</th>"
            f"</tr></thead><tbody>{concepts}</tbody></table>",
        ]
        if paper["examples"]:
            names = ", ".join(f"<code>{esc(n)}</code>" for n in paper["examples"])
            body.append(f"<p><b>In <code>pyphi.examples</code>:</b> {names}</p>")
        if tests:
            items = "".join(
                f"<li>{esc(test['what'])} "
                f'<span class="note">({test["passed"]} of {test["cases"]} cases '
                f"pass; <code>{esc(test['node'])}</code>)</span></li>"
                for test in tests
            )
            body.append(f"<p><b>Tests of the paper's results:</b></p><ul>{items}</ul>")
        if paper["note"]:
            body.append(f'<p class="note"><b>Note.</b> {esc(paper["note"])}</p>')
        scope = (
            f'<span class="tag">{esc(paper["scope"])}</span>' if paper["scope"] else ""
        )
        cards.append(
            f'<details class="paper"><summary><b>{esc(paper["short"])}</b>'
            f"<span>{esc(paper['title'])}</span>{scope}"
            f"<span>{esc(' · '.join(counts))}</span></summary>"
            f'<div class="body">{"".join(body)}</div></details>'
        )
    return f'<div class="papers">{"".join(cards)}</div>'


def capability_text(capability: dict[str, Any], facts: dict[str, Any]) -> str:
    """Return a capability's summary, with its measured sentence when there is one."""
    summary = capability["summary"]
    measured = capability.get("measured")
    if measured == "wheel":
        if "wheel" in facts:
            wheel = facts["wheel"]
            summary += (
                f" Built from each commit, the wheel went from "
                f"{megabytes(wheel['before'])} to {megabytes(wheel['after'])}."
            )
    elif measured:
        name, sentence = measured
        workload = facts["workloads"].get(name, {})
        if workload.get("provenance") == "measured_live" and "speedup" in workload:
            summary += " " + sentence.format(
                before=format_seconds(workload["baseline_seconds"]),
                after=format_seconds(workload["candidate_seconds"]),
            )
    return summary


def capability_section(facts: dict[str, Any]) -> str:
    """Render the searchable list of what is new."""
    pills = [("all", "All"), *((name, name) for name in CAPABILITY_CATEGORIES)]
    cards = []
    for capability in CAPABILITIES:
        names = ", ".join(f"<code>{esc(name)}</code>" for name in capability["api"])
        cards.append(
            f'<article class="cap" data-cat="{esc(capability["category"])}">'
            f'<span class="tag">{esc(capability["category"])}</span>'
            f"<h3>{inline(capability['title'])}</h3>"
            f"<p>{inline(capability_text(capability, facts))}</p>"
            + (f'<p class="api">{names}</p>' if names else "")
            + "</article>"
        )
    # On paper the cards give way to their titles, one line for each category.
    titles = "".join(
        f"<p><b>{esc(category)}.</b> "
        + "; ".join(
            inline(capability["title"])
            for capability in CAPABILITIES
            if capability["category"] == category
        )
        + ".</p>"
        for category in CAPABILITY_CATEGORIES
    )
    return (
        '<div class="tools"><input id="q" type="search" placeholder="Search" '
        'aria-label="Search what is new">'
        + segmented("pill", pills, "Category")
        + f'<span class="note" id="capcount">{len(cards)} of {len(cards)}</span></div>'
        f'<div class="caps">{"".join(cards)}</div>'
        f'<div class="new print">{titles}<p class="note">On the page, each of these '
        "has a paragraph and the public names it concerns.</p></div>"
    )


def code_section(checked: dict[str, Any] | None) -> str:
    """Render the before-and-after code comparisons."""
    tabs = segmented(
        "code", [(c["id"], c["label"]) for c in CODE_COMPARISONS], "Comparison"
    )
    panels = []
    for index, comparison in enumerate(CODE_COMPARISONS):
        before = (
            code_block(comparison["before_code"])
            if comparison["before_code"].strip()
            else '<p class="none">No equivalent.</p>'
        )
        panels.append(
            f'<div class="cmp{" on" if index == 0 else ""}" '
            f'data-id="{comparison["id"]}">'
            f'<div class="side"><h3>{esc(comparison["before_title"])}</h3>{before}'
            f"<p>{inline(comparison['before_note'])}</p></div>"
            f'<div class="side new"><h3>{esc(comparison["after_title"])}</h3>'
            f"{code_block(comparison['after_code'])}"
            f"<p>{inline(comparison['after_note'])}</p></div></div>"
        )
    if checked is None:
        status = "The PyPhi 2.0 code was not run when this page was built."
    else:
        status = (
            f"When this page was built, {checked['snippets_passed']} of the "
            f"{checked['snippets']} Python examples for PyPhi 2.0 ran to completion "
            "in the release tree; the shell commands were not run."
        )
    return (
        f"{tabs}{''.join(panels)}"
        f'<p class="note">{esc(status)} The PyPhi 1.2 code follows the sources and '
        'documentation at the tag 1.2.0 and was not run.<span class="print"> This '
        f"is the comparison that was selected on the page, one of "
        f"{len(CODE_COMPARISONS)}.</span></p>"
    )


def repeatability(facts: dict[str, Any]) -> list[str]:
    """Say how far the fresh processes of one run differed, when runs repeat."""
    found = facts.get("replication")
    if not found:
        return [
            "<b>Repeatability.</b> Each run was made once, so this page cannot say "
            "how much its times vary from run to run."
        ]
    worst, old = found["worst"], facts["baseline"]["short"]
    entry = worst["entry"]
    name = entry.get("title") or f"the ring of {entry['units']} units"
    return [
        f"<b>Repeatability.</b> Each run was made in {facts['processes']} fresh "
        "processes, one round of all the runs after another, and the process with "
        "the median time is the one reported, so a time shown is always one that "
        f"was measured. The longest runs of {esc(old)}, of several minutes each, "
        f"and the sampled sweeps were made in one process. Over the "
        f"{found['runs']} runs made in several, the slowest process took a median "
        f"of {found['median'] - 1:.0%} longer than the fastest; {found['within']} "
        f"stayed within 15%, and the widest spread was "
        f"{format_factor(worst['ratio'])} ({esc(name)}, on "
        f"{esc(old) if worst['side'] == 'baseline' else 'PyPhi 2.0'}). Each "
        "workload's row lists the time of every process."
    ]


def method_section(metrics: dict[str, Any], facts: dict[str, Any]) -> str:
    """Render how the numbers were obtained."""
    method, host, trees = metrics["method"], metrics["host"], metrics["trees"]
    old, versions = facts["baseline"], metrics["versions"]
    tags: dict[str, int] = {}
    for entry in [*metrics["sia_scaling"], *metrics["workloads"]]:
        tags[entry["provenance"]] = tags.get(entry["provenance"], 0) + 1
    legend = "".join(
        f"<li><code>{tag}</code>: {esc(PROVENANCE_WORDS[tag])}"
        + (f" ({tags[tag]} timings)" if tag in tags else "")
        + "</li>"
        for tag in PROVENANCE_WORDS
    )
    checks = [
        f"{e['units']} units: {e['extrapolation_check']['predicted_over_measured']:.2f}"
        for e in metrics["sia_scaling"]
        if "extrapolation_check" in e
    ]
    edits = trees["candidate"]["uncommitted_source_files"]
    load = host.get("load_average_1_5_15_min", ["?"])[0]
    suite = facts["suite"]
    static = metrics["repository"].get("static_checks", {})
    items = [
        f"<b>Versions.</b> “{esc(old['short'])}” is PyPhi's main branch at commit "
        f"{esc(facts['baseline_commit'])} ({esc(trees['baseline']['describe'])}), "
        f"which is {old['ahead']} commits after the tag {esc(old['tag'])}. "
        f"“PyPhi 2.0” is the release branch at commit "
        f"{esc(facts['candidate_commit'])}"
        + (
            f", with uncommitted edits to {len(edits)} files of the package"
            if edits
            else ""
        )
        + f". Python {esc(versions.get('python', '?'))}, NumPy "
        f"{esc(versions.get('numpy', '?'))}.",
        f"<b>Machine.</b> {esc(host.get('cpu_model', host['machine']))}, "
        f"{host['logical_cpus']} logical CPUs, {host.get('memory_gib', '?')} GiB, "
        f"{esc(host['system'])}. It is shared: the load average was {load} when "
        "the run started.",
        "<b>Protocol.</b> Every timing is its own process, started fresh, with "
        "one thread (BLAS and OpenMP pinned to 1) and PyPhi's own parallelism "
        f"off, at niceness {method['niceness']}; "
        f"{method['concurrent_worker_processes']} such processes ran at once. "
        f"The timer is <code>{esc(method['timer'])}</code>. The first call is "
        f"{esc(method['cold'])}. A repeat call is {esc(method['warm'])}. "
        "Speedups compare first call with first call unless a row says otherwise.",
        *repeatability(facts),
        f"<b>Extrapolated times.</b> Where {esc(old['short'])} would take hours, "
        "its time is the exact number of partitions times the mean time per "
        "partition, measured on partitions drawn uniformly at random with a "
        f"recorded seed ({method['seeds']['partition_sample']}), plus the fixed "
        "cost measured at the same time. At sizes where it also ran to completion, "
        "the extrapolation divided by the measured time was: "
        + (", ".join(checks) or "not checked")
        + ". The two mechanism partition searches use a sample that is not "
        "uniform, and their baseline times are rough.",
        "<b>Tests.</b> "
        + (
            f"pytest collects {facts['tests']['candidate']:,} tests in the release "
            f"tree and {facts['tests']['baseline']:,} in {esc(old['short'])}'s. "
            if facts["tests_are_collected"]
            else ""
        )
        + "The suites were not run again for this page. In the last full runs on "
        "record, "
        + " and ".join(
            f"{suite[tree]['passed']:,} tests passed"
            + (
                f", {suite[tree]['failed']} failed and {suite[tree]['errors']} "
                "stopped with an error"
                if suite[tree]["failed"] or suite[tree]["errors"]
                else ""
            )
            + f" on {name} ({esc(suite[tree]['what'])}"
            + (
                f", {format_date(suite[tree]['date'])})"
                if "date" in suite[tree]
                else ")"
            )
            for tree, name in (
                ("candidate", "the release branch"),
                ("baseline", esc(old["short"])),
            )
        )
        + "."
        + (
            f" pyright reported {static['pyright']['errors']} errors and Ruff "
            f"{static['ruff_check']['findings']} findings on the release tree."
            if static.get("pyright", {}).get("status") == "run"
            and static.get("ruff_check", {}).get("status") == "run"
            else ""
        ),
        "<b>Not measured.</b> PyPhi 1.2 was not timed; the comparison with it "
        "uses counts from the git history only.",
        "<b>Reproduce.</b> <code>python scripts/benchmark_2_0_release.py "
        "--long-baselines --static-checks</code> writes the measurements, and "
        "<code>python scripts/build_release_showcase.py</code> draws the figure "
        'and this page from them. The data: <a href="pyphi-2.0-metrics.json">'
        "pyphi-2.0-metrics.json</a>, which also holds every raw run.",
    ]
    return (
        f'<div class="method"><ul>{"".join(f"<li>{item}</li>" for item in items)}</ul>'
        f"<h3>Provenance tags in the data</h3><ul>{legend}</ul></div>"
    )


# ---------------------------------------------------------------------------
# The HTML page: style, script and assembly
# ---------------------------------------------------------------------------

# Colours and type follow docs/_static/custom.css. The fonts are the ones the
# documentation serves from docs/_static/fonts; when this file is opened
# somewhere else the browser uses the next face in each list.
PAGE_CSS = """
@font-face{font-family:"IBM Plex Sans";font-weight:100 700;font-display:swap;
src:local("IBM Plex Sans"),url("fonts/IBMPlexSans-Variable.woff2") format("woff2")}
@font-face{font-family:"IBM Plex Serif";font-weight:600;font-display:swap;
src:local("IBM Plex Serif SemiBold"),url("fonts/IBMPlexSerif-600.woff2") format("woff2")}
:root{--ground:#fbfaf7;--raised:#f2f0ea;--text:#1d1f22;--muted:#5b6068;--rule:#d9d6ce;
--primary:#007c85;--link:#056b73;--tint:#dff1f1;--series:#0072b2;--base:#80858c;
--sans:"IBM Plex Sans",-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;
--serif:"IBM Plex Serif",Georgia,"Times New Roman",serif;
--mono:"FiraCode Nerd Font","Fira Code",ui-monospace,Menlo,Consolas,monospace}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--ground:#15171a;
--raised:#1d2024;--text:#e8e6e1;--muted:#a2a7ae;--rule:#33373d;--primary:#48a0a4;
--link:#48a0a4;--tint:#10302f;--series:#56b4e9;--base:#8f949b}}
:root[data-theme=dark]{--ground:#15171a;--raised:#1d2024;--text:#e8e6e1;
--muted:#a2a7ae;--rule:#33373d;--primary:#48a0a4;--link:#48a0a4;--tint:#10302f;
--series:#56b4e9;--base:#8f949b}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:60px}
body{margin:0;background:var(--ground);color:var(--text);font:16px/1.55 var(--sans)}
a{color:var(--link)}
code,pre{font-family:var(--mono);font-size:.84em}
code{background:var(--raised);padding:.06em .3em;border-radius:3px;
overflow-wrap:anywhere}
pre code{background:none;padding:0;font-size:1em;overflow-wrap:normal}
.wrap{max-width:1120px;margin:0 auto;padding:0 20px}
header{position:sticky;top:0;z-index:5;background:var(--ground);
border-bottom:1px solid var(--rule)}
header .wrap{display:flex;align-items:center;gap:18px;height:52px}
.brand{font-family:var(--serif);font-weight:600;font-size:1.1rem;color:var(--text);
text-decoration:none;white-space:nowrap}
nav{display:flex;gap:16px;flex:1;overflow-x:auto;font-size:.92rem;white-space:nowrap}
nav a{color:var(--muted);text-decoration:none}
nav a:hover{color:var(--primary)}
button{font:inherit;color:inherit;cursor:pointer}
.btn{border:1px solid var(--rule);background:var(--ground);border-radius:6px;
padding:5px 11px;font-size:.9rem}
.btn[aria-pressed=true]{background:var(--tint);border-color:var(--primary)}
.seg{display:inline-flex;flex-wrap:wrap;gap:6px}
section{padding:42px 0;border-bottom:1px solid var(--rule)}
h1,h2,h3,h4{font-family:var(--serif);font-weight:600;line-height:1.2;margin:0}
h1{font-size:clamp(1.8rem,4.2vw,2.7rem);max-width:21em}
h2{font-size:1.6rem;margin-bottom:6px}
h3{font-size:1.02rem}
.eyebrow{color:var(--primary);font-weight:600;font-size:.8rem;letter-spacing:.08em;
text-transform:uppercase;margin:0 0 10px}
.lede{font-size:1.12rem;max-width:46em}
.sub{color:var(--muted);max-width:52em;margin:4px 0 16px}
.note,.view{color:var(--muted);font-size:.86rem}
.view{grid-column:1/-1;margin:0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;
margin-top:14px}
.kpi{background:var(--raised);border:1px solid var(--rule);border-radius:8px;
padding:13px 16px}
.kpi b{display:block;font-family:var(--serif);font-size:1.4rem;line-height:1.25}
.kpi span{display:block;color:var(--muted);font-size:.88rem;margin-top:3px}
.kpi .k{font-size:.76rem;letter-spacing:.06em;text-transform:uppercase;
color:var(--primary);font-weight:600;margin:0 0 4px}
.tag{display:inline-block;font-size:.72rem;border:1px solid var(--rule);
border-radius:99px;padding:1px 8px;color:var(--muted);white-space:nowrap}
.tag.x{border-style:dashed}
.tag.n{border-color:var(--primary);color:var(--primary)}
.tools{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin:14px 0}
.chart{display:grid;grid-template-columns:minmax(0,1fr) 280px;gap:18px;align-items:start}
.chart>div{overflow-x:auto}
.sia{width:100%;min-width:600px;height:auto;display:block}
.sia text{font:12px var(--sans);fill:var(--muted)}
.sia .grid{stroke:var(--rule)}
.sia .band{fill:var(--base);opacity:.12}
.sia .b,.sia .bx,.sia .c{fill:none;stroke:var(--base);stroke-width:2.2}
.sia .bx{stroke-width:1.8;stroke-dasharray:5 4}
.sia .c{stroke:var(--series);stroke-width:2.6}
.sia .bd{fill:var(--base)}
.sia .bo{fill:var(--ground);stroke:var(--base);stroke-width:1.8}
.sia .cd,.sia .cw{fill:var(--series)}
.sia .cw{opacity:.5}
.sia .lb{fill:var(--base);font-weight:600}
.sia .lc{fill:var(--series);font-weight:600}
.sia .hl{paint-order:stroke;stroke:var(--ground);stroke-width:4px;stroke-linejoin:round}
.sia .hb{stroke:color-mix(in srgb,var(--base) 12%,var(--ground))}
.sia .xh{stroke:var(--text);opacity:0}
.sia .hit{fill:transparent;cursor:crosshair;outline:none}
.sia .hit:focus-visible{stroke:var(--primary);stroke-width:2}
.readout{background:var(--raised);border:1px solid var(--rule);border-radius:8px;
padding:14px 16px;font-size:.92rem}
.readout dl{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;margin:8px 0}
.readout dt{color:var(--muted)}
.readout dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.readout dd[data-f=basekind]{grid-column:1/-1;font-size:.84rem;color:var(--muted)}
.wl,.wlh{border-bottom:1px solid var(--rule)}
.wl summary,.wlh{display:grid;gap:4px 14px;align-items:center;padding:9px 4px;
grid-template-columns:minmax(190px,1.3fr) minmax(120px,1.3fr) 128px 170px}
.wl summary{list-style:none;cursor:pointer}
.wl summary::-webkit-details-marker,.paper summary::-webkit-details-marker{display:none}
.wl summary:hover .nm b,.wl[open] .nm b{color:var(--primary)}
.wlh{font-size:.76rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.nm b{font-weight:600;display:block}
.nm span{color:var(--muted);font-size:.86rem}
.track{position:relative;height:14px;border-left:1px solid var(--rule)}
.bar{position:absolute;left:0;top:3px;height:8px;border-radius:0 4px 4px 0;
background:var(--series);width:calc(var(--log)*100%)}
.lin .bar{width:calc(var(--lin)*100%)}
.bar.x{background:repeating-linear-gradient(135deg,var(--series) 0 4px,
transparent 4px 8px)}
.fx{font-weight:600;color:var(--series);text-align:right;
font-variant-numeric:tabular-nums}
.tm{color:var(--muted);font-size:.88rem;font-variant-numeric:tabular-nums}
.more{padding:2px 4px 14px;max-width:62em;font-size:.93rem}
.more p{margin:6px 0}
.axis{position:relative;height:14px;text-transform:none;letter-spacing:0}
.axis i{position:absolute;top:0;font-style:normal;transform:translateX(-50%)}
.axis .f{transform:none}
.axis .l{transform:translateX(-100%)}
.axis .li,.lin .axis .lo{display:none}
.lin .axis .li{display:inline}
.papers{display:grid;grid-template-columns:repeat(auto-fill,minmax(255px,1fr));gap:12px;
margin-top:14px}
.paper{background:var(--raised);border:1px solid var(--rule);border-radius:8px;
min-width:0}
.paper[open]{grid-column:1/-1;background:var(--ground);border-color:var(--primary)}
.paper summary{padding:13px 15px;cursor:pointer;list-style:none}
.paper summary b{font-family:var(--serif);font-size:1.04rem;display:block}
.paper summary span{display:block;color:var(--muted);font-size:.86rem;margin-top:3px}
.paper summary .tag{display:inline-block;white-space:normal}
.body{padding:0 15px 13px;font-size:.93rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{text-align:left;vertical-align:top;padding:6px 12px 6px 0;
border-top:1px solid var(--rule)}
th{color:var(--muted);font-weight:500}
td:nth-child(2){white-space:nowrap}
input{font:inherit;padding:6px 10px;border:1px solid var(--rule);border-radius:6px;
background:var(--ground);color:var(--text);min-width:220px}
.caps{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.cap{border:1px solid var(--rule);border-radius:8px;padding:13px 15px;
background:var(--raised);min-width:0}
.cap h3{margin:7px 0 0}
.cap p{margin:6px 0 0;font-size:.92rem}
.cap .api{font-size:.84rem;color:var(--muted)}
[hidden]{display:none!important}
.cmp{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:14px}
.js .cmp:not(.on),.js .kpis:not(.on){display:none}
.side{border:1px solid var(--rule);border-radius:8px;overflow:hidden;min-width:0}
.side h3{padding:9px 14px;background:var(--raised);font-family:var(--sans);
font-size:.92rem}
.side.new h3{background:var(--tint)}
pre{margin:0;padding:13px 14px;overflow-x:auto;line-height:1.5;font-size:.77rem}
.cm{color:var(--muted)}
.side p{margin:0;padding:10px 14px;border-top:1px solid var(--rule);font-size:.88rem;
color:var(--muted)}
.side .none{border:0;padding:22px 14px}
.method{font-size:.93rem;max-width:62em}
.method ul{margin:6px 0;padding-left:20px}
.method li{margin:6px 0}
.method h3{margin:18px 0 6px}
footer{padding:24px 0;color:var(--muted);font-size:.86rem}
.sum,.ins{list-style:none;margin:14px 0 0;padding:0;display:grid}
.sum{grid-template-columns:1fr 1fr;gap:0 34px;counter-reset:n}
.sum li{counter-increment:n;position:relative;padding:11px 0 11px 34px;
border-top:1px solid var(--rule);font-size:.95rem}
.sum li::before,.ins>li::before{content:counter(n);font-family:var(--serif);
font-weight:600;color:var(--primary)}
.sum li::before{position:absolute;left:2px;top:9px;font-size:1.15rem}
.sum b{display:block;font-weight:600;font-size:1rem}
.exact{border-left:3px solid var(--primary);background:var(--tint);
padding:9px 14px;margin:10px 0 0;max-width:62em;font-size:.95rem}
.ins{grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:12px;
counter-reset:n}
.ins>li{counter-increment:n;border:1px solid var(--rule);border-radius:8px;
padding:12px 15px 12px 48px;background:var(--raised);position:relative;min-width:0}
.ins>li::before{position:absolute;left:15px;top:10px;font-size:1.2rem}
.in h4{font-size:1rem}
.in p{margin:6px 0 0;font-size:.92rem}
.in .m{color:var(--series);font-weight:600;font-variant-numeric:tabular-nums}
.in .api{font-size:.84rem;color:var(--muted)}
.print{display:none}
@media screen and (max-width:860px){.chart,.cmp,.sum{grid-template-columns:1fr}
.wlh{display:none}
.wl summary{grid-template-columns:1fr auto}
.wl .track{grid-column:1/-1;grid-row:2}
.wl .tm{grid-column:1/-1}}
@media print{
@page{margin:11mm 12mm}
:root,:root[data-theme]{--ground:#fff!important;--raised:#fff!important;
--text:#111!important;--muted:#444!important;--rule:#c4c4c4!important;
--primary:#00666e!important;--link:#00555c!important;--tint:#e8f3f3!important;
--series:#0072b2!important;--base:#777!important}
*{-webkit-print-color-adjust:exact;print-color-adjust:exact}
html{scroll-behavior:auto;font-size:8.6pt}
body{font-size:1rem;line-height:1.34}
header,.seg,.tools,.screen,.caps,.sia .xh,.sia .hit{display:none!important}
.print{display:block}
span.print{display:inline}
.wrap{max-width:none;padding:0}
section{padding:8pt 0 0;border:0}
h1{font-size:2rem;max-width:none}
h2{font-size:1.5rem;margin-bottom:2pt}
h1,h2,h3,h4,.sub,.view,.wlh{break-after:avoid}
#performance{break-before:page}
.eyebrow{margin-bottom:3pt}
.lede{max-width:none;margin:4pt 0}
.sub{max-width:none;margin:2pt 0 4pt}
.js .kpis:not(.on){display:grid}
.kpis{grid-template-columns:repeat(3,1fr);gap:3pt 6pt;margin-top:5pt}
.kpi{padding:3pt 8pt}
.kpi .k{margin-bottom:1pt}
.kpi b{font-size:1.3rem}
.kpi span{margin-top:1pt}
.kpi,.ins>li,.paper,.wl,.side,.readout,.sum li,.chart,.exact,.method li,.new p{
break-inside:avoid}
.sum{margin-top:4pt;gap:0 18pt}
.sum li{padding:3pt 0 3pt 18pt}
.sum li::before{top:2pt}
.chart{grid-template-columns:minmax(0,1fr) 168pt;gap:10pt}
.chart>div{overflow:visible}
.sia{min-width:0}
.readout{padding:5pt 9pt}
.readout dl{gap:2pt 10pt;margin:4pt 0}
.wl summary,.wlh{padding:2pt;
grid-template-columns:minmax(0,3fr) minmax(0,1fr) 62pt 112pt}
.nm b,.nm span{display:inline;font-size:inherit}
.nm span::before{content:" · "}
.axis i:not(.f):not(.l){display:none}
.tag{font-size:.8rem}
.more{max-width:none}
#insights{margin-top:10pt!important}
.exact{max-width:none;padding:4pt 9pt;margin-top:4pt}
.ins{grid-template-columns:repeat(3,1fr);gap:4pt;margin-top:5pt}
.ins>li{padding:4pt 7pt 4pt 22pt}
.ins>li::before{left:7pt;top:3pt}
.in p{margin-top:2pt}
.in .api{display:none}
.papers{grid-template-columns:repeat(3,1fr);gap:4pt;margin-top:4pt}
.paper summary{padding:3pt 7pt}
.paper summary span{margin-top:1pt}
.paper[open]{border-color:var(--rule)}
.new p{margin:3pt 0 0}
.cmp{grid-template-columns:1fr;gap:5pt;margin-top:4pt}
.side h3{padding:3pt 8pt}
pre{white-space:pre-wrap;overflow:visible;padding:4pt 8pt;line-height:1.35}
.side p{padding:3pt 8pt}
.method{max-width:none;columns:2;column-gap:18pt;font-size:.92rem}
.method ul{margin:0 0 3pt;padding-left:11pt}
.method li{margin:0 0 3pt}
.method h3{margin:6pt 0 3pt}
a{color:inherit;text-decoration:none}
footer{padding:6pt 0 0}
}
"""

PAGE_JS = """
(function () {
  var d = document, root = d.documentElement;
  root.classList.add("js");
  function all(selector, within) {
    return Array.prototype.slice.call((within || d).querySelectorAll(selector));
  }
  var saved = null;
  try { saved = localStorage.getItem("pyphi-theme"); } catch (error) { saved = null; }
  if (saved === "dark" || saved === "light") { root.setAttribute("data-theme", saved); }
  d.getElementById("theme").addEventListener("click", function () {
    var dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
    var now = root.getAttribute("data-theme") || (dark ? "dark" : "light");
    var next = now === "dark" ? "light" : "dark";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("pyphi-theme", next); } catch (error) { saved = null; }
  });
  var search = d.getElementById("q"), count = d.getElementById("capcount");
  function filterCapabilities() {
    var pill = d.querySelector('[data-group="pill"] [aria-pressed="true"]');
    var category = pill ? pill.getAttribute("data-value") : "all";
    var words = search.value.toLowerCase().split(/\\s+/).filter(Boolean);
    var cards = all(".cap"), shown = 0;
    cards.forEach(function (card) {
      var text = card.textContent.toLowerCase();
      var keep = (category === "all" || card.getAttribute("data-cat") === category) &&
        words.every(function (word) { return text.indexOf(word) >= 0; });
      card.hidden = !keep;
      if (keep) { shown += 1; }
    });
    count.textContent = shown + " of " + cards.length;
  }
  search.addEventListener("input", filterCapabilities);
  function showOnly(selector, attribute, value) {
    all(selector).forEach(function (element) {
      element.classList.toggle("on", element.getAttribute(attribute) === value);
    });
  }
  var actions = {
    kpi: function (value) { showOnly(".kpis", "data-view", value); },
    code: function (value) { showOnly(".cmp", "data-id", value); },
    cat: function (value) {
      all(".wl").forEach(function (row) {
        row.hidden = value !== "all" && row.getAttribute("data-cat") !== value;
      });
    },
    scale: function (value) {
      d.getElementById("wls").classList.toggle("lin", value === "lin");
    },
    pill: filterCapabilities
  };
  all("[data-group]").forEach(function (group) {
    var buttons = all("button", group);
    buttons.forEach(function (button) {
      button.addEventListener("click", function () {
        buttons.forEach(function (other) {
          other.setAttribute("aria-pressed", other === button ? "true" : "false");
        });
        actions[group.getAttribute("data-group")](button.getAttribute("data-value"));
      });
    });
  });
  var papers = all(".paper");
  papers.forEach(function (paper) {
    paper.addEventListener("toggle", function () {
      if (paper.open) {
        papers.forEach(function (other) {
          if (other !== paper) { other.open = false; }
        });
      }
    });
  });
  var points = JSON.parse(d.getElementById("sia-data").textContent);
  var crosshair = d.getElementById("xh");
  function show(index) {
    var point = points[index];
    crosshair.setAttribute("x1", point.x);
    crosshair.setAttribute("x2", point.x);
    crosshair.style.opacity = 0.4;
    all("[data-f]").forEach(function (field) {
      field.textContent = point[field.getAttribute("data-f")];
    });
  }
  all(".sia .hit").forEach(function (target) {
    var index = Number(target.getAttribute("data-i"));
    ["mouseenter", "focus", "click"].forEach(function (name) {
      target.addEventListener(name, function () { show(index); });
    });
  });
})();
"""


def squeeze(text: str) -> str:
    """Drop indentation and blank lines from CSS or JavaScript."""
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def build_page(
    metrics: dict[str, Any],
    facts: dict[str, Any],
    title: str,
    checked: dict[str, Any] | None,
    out_dir: Path,
) -> Path:
    """Write the self-contained HTML page."""
    old = facts["baseline"]
    values = quantities(metrics, facts)
    chart, points = scaling_section(facts)
    data = json.dumps(points, ensure_ascii=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    papers = metrics.get("papers")
    paper_count = len(papers["entries"]) if papers else 0
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyPhi 2.0: release report</title>
<meta name="description" content="{esc(title)}. Measured benchmarks, the papers
PyPhi implements, what is new, and code before and after.">
<style>{squeeze(PAGE_CSS)}</style>
</head>
<body>
<header><div class="wrap">
<a class="brand" href="#top">PyPhi 2.0</a>
<nav aria-label="Sections"><a href="#summary">Summary</a>
<a href="#performance">Performance</a><a href="#insights">Why it is fast</a>
<a href="#papers">Papers</a><a href="#new">What&rsquo;s new</a>
<a href="#code">Code</a><a href="#method">Method</a></nav>
<button class="btn" id="theme" type="button">Light / dark</button>
</div></header>
<main>
{hero_section(metrics, facts, title)}{summary_section(values)}
<section id="performance"><div class="wrap">
<h2>Performance explorer</h2>
<p class="sub">Wall time of one system irreducibility analysis
(<code>System.sia()</code>) of a ring of units, each of which turns on with a
probability set by itself and its two neighbours, under the default IIT 4.0
(2026). Solid grey: {esc(old["tag"])}, measured. Dashed grey: extrapolated.
Blue: PyPhi 2.0, with its repeat calls as small dots.</p>
{chart}
<h3 style="margin-top:34px">Every workload</h3>
{workload_section(metrics, facts)}
{insight_section(values)}
</div></section>
<section id="papers"><div class="wrap">
<h2>From the papers to the code</h2>
<p class="sub">The {paper_count} papers PyPhi 2.0 implements. <span class="screen">Open
one to see which public name computes each of its concepts, the equation the
code cites for it, and the tests that hold PyPhi to the paper&rsquo;s published
numbers. </span>Every name was resolved, and every test run, in the release tree.</p>
{paper_section(metrics)}
</div></section>
<section id="new"><div class="wrap">
<h2>What&rsquo;s new in 2.0</h2>
<p class="sub">{len(CAPABILITIES)} changes since PyPhi 1.2<span class="screen">, each
with the public names it concerns</span>.</p>
{capability_section(facts)}
</div></section>
<section id="code"><div class="wrap">
<h2>PyPhi 1.2 and 2.0, side by side</h2>
{code_section(checked)}
</div></section>
<section id="method"><div class="wrap">
<h2>Methodology and provenance</h2>
{method_section(metrics, facts)}
</div></section>
</main>
<footer><div class="wrap">Generated by
<code>scripts/build_release_showcase.py</code> from measurements taken on
{esc(facts["date"])}. PyPhi implements integrated information theory; see
Albantakis et al. (2023), <a href="https://doi.org/10.1371/journal.pcbi.1011465">
PLOS Computational Biology 19(10): e1011465</a>.</div></footer>
<script type="application/json" id="sia-data">{data}</script>
<script>{squeeze(PAGE_JS)}</script>
</body>
</html>
"""
    path = out_dir / "pyphi-2.0-showcase.html"
    path.write_text(page, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

RESOLVER = """
import importlib, json, sys
MISSING = object()
def find(name):
    parts = name.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            target = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        try:
            for attribute in parts[cut:]:
                target = getattr(target, attribute)
        except AttributeError:
            return MISSING
        return target
    return MISSING
names, constants = json.loads(sys.argv[1]), json.loads(sys.argv[2])
print(json.dumps({
    "resolved": {name: find(name) is not MISSING for name in names},
    "constants": {name: repr(find(name)) for name in constants},
}))
"""

QUIET = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYPHI_WELCOME_OFF": "1",
    "PYPHI_AGENT_NOTE_OFF": "1",
}


def check_content() -> dict[str, Any] | None:
    """Resolve the public names the page mentions and run its 2.0 examples.

    Also compares the constants the text quotes with the code. Runs in this
    interpreter's environment, single-threaded, each example in its own
    process and its own empty folder. Returns ``None`` when PyPhi cannot be
    imported here.
    """
    environment = {**os.environ, **QUIET}
    listed = [*CAPABILITIES, *SUMMARY, *INSIGHTS, {"api": EXACTNESS_API}]
    names = sorted({name for entry in listed for name in entry["api"]})
    with tempfile.TemporaryDirectory() as scratch:
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                RESOLVER,
                json.dumps(names),
                json.dumps(sorted(QUOTED_CONSTANTS)),
            ],
            cwd=scratch,
            env={**environment, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            return None
        found = json.loads(probe.stdout.strip().splitlines()[-1])
        resolved = found["resolved"]
        failures = [
            f"name does not resolve: {n}" for n, ok in resolved.items() if not ok
        ]
        failures += [
            f"the text quotes {expected!r} for {name}, which is {value}"
            for name, expected in QUOTED_CONSTANTS.items()
            if (value := found["constants"][name]) != repr(expected)
        ]
        examples = [c for c in CODE_COMPARISONS if c["run"]]
        passed = 0
        for index, comparison in enumerate(examples):
            folder = Path(scratch) / f"example-{index}"
            folder.mkdir()
            run = subprocess.run(
                [sys.executable, "-c", comparison["after_code"]],
                cwd=folder,
                env={**environment, "PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
                timeout=600,
                check=False,
            )
            if run.returncode == 0:
                passed += 1
            else:
                failures.append(
                    f"example {comparison['id']} failed: {run.stderr.strip()[-400:]}"
                )
    return {
        "names": len(names),
        "names_resolved": sum(resolved.values()),
        "constants": len(QUOTED_CONSTANTS),
        "constants_matched": sum(
            found["constants"][name] == repr(expected)
            for name, expected in QUOTED_CONSTANTS.items()
        ),
        "snippets": len(examples),
        "snippets_passed": passed,
        "failures": failures,
    }


class _TagBalance(HTMLParser):
    """Record tags that are closed out of order or left open."""

    VOID = frozenset({"meta", "link", "br", "hr", "img", "input", "wbr"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.open: list[str] = []
        self.problems: list[str] = []
        self.external: list[str] = []
        self.scripts: list[str] = []
        self._script: dict[str, str | None] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag in ("script", "img", "link", "iframe"):
            source = values.get("src") or (values.get("href") if tag == "link" else None)
            if source:
                self.external.append(source)
        if tag == "script":
            self._script = values
        if tag not in self.VOID:
            self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._script = None
        if not self.open or self.open[-1] != tag:
            self.problems.append(
                f"</{tag}> closes <{self.open[-1] if self.open else ''}>"
            )
            return
        self.open.pop()

    def handle_data(self, data: str) -> None:
        if self._script is not None and self._script.get("type") is None:
            self.scripts.append(data)


def _no_constants(name: str) -> None:
    raise ValueError(f"the metrics file contains {name}")


def _has_null(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_null(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_null(v) for v in value)
    return value is None


def png_header(path: Path) -> tuple[bool, int, int, int]:
    """Read a PNG's signature, width, height and colour type."""
    header = path.read_bytes()[:33]
    width, height = (int.from_bytes(header[i : i + 4], "big") for i in (16, 20))
    return header[:8] == b"\x89PNG\r\n\x1a\n", width, height, header[25]


def validate(metrics_path: Path, out_dir: Path) -> list[tuple[str, bool, str]]:
    """Check the seven output files; return (check, passed, detail) rows."""
    from xml.etree import ElementTree

    rows: list[tuple[str, bool, str]] = []
    try:
        loaded = json.loads(metrics_path.read_text(), parse_constant=_no_constants)
        rows.append(("metrics JSON parses, no NaN or Infinity", True, ""))
        rows.append(("metrics JSON has no null", not _has_null(loaded), ""))
    except ValueError as error:
        rows.append(("metrics JSON parses, no NaN or Infinity", False, str(error)))
    for name in ("overview", "capabilities"):
        svg = out_dir / f"pyphi-2.0-{name}.svg"
        try:
            root = ElementTree.parse(svg).getroot()
            texts = sum(1 for e in root.iter() if e.tag.endswith("}text"))
            found = f"{texts} text elements"
            rows.append((f"{name} SVG is well-formed XML", True, found))
            rows.append((f"{name} SVG keeps its text as text", texts > 20, found))
        except (ElementTree.ParseError, OSError) as error:
            rows.append((f"{name} SVG is well-formed XML", False, str(error)))
        png = out_dir / f"pyphi-2.0-{name}.png"
        try:
            signed, width, height, _ = png_header(png)
            size = png.stat().st_size
            rows.append(
                (
                    f"{name} PNG is 14 x 6.2 in at 300 dpi",
                    signed and (width, height) == (4200, 1860),
                    f"{width} x {height} px, {size:,} bytes",
                )
            )
            rows.append(
                (f"{name} PNG is at most {PNG_LIMIT:,} bytes", size <= PNG_LIMIT, "")
            )
        except OSError as error:
            rows.append((f"{name} PNG is 14 x 6.2 in at 300 dpi", False, str(error)))
    card = out_dir / "pyphi-2.0-social-card.png"
    try:
        signed, width, height, colour = png_header(card)
        size = card.stat().st_size
        wide, high = CARD_PIXELS
        rows.append(
            (
                f"social card is {wide} x {high} px",
                signed and (width, height) == CARD_PIXELS,
                f"{width} x {height} px, {size:,} bytes",
            )
        )
        # Colour types 0, 2 and 3 have no opacity channel.
        rows.append(("social card has no transparency", colour in (0, 2, 3), ""))
        rows.append(
            (f"social card is at most {PNG_LIMIT:,} bytes", size <= PNG_LIMIT, "")
        )
    except OSError as error:
        rows.append(("social card exists", False, str(error)))
    page = out_dir / "pyphi-2.0-showcase.html"
    try:
        text = page.read_text(encoding="utf-8")
    except OSError as error:
        return [*rows, ("HTML page exists", False, str(error))]
    parser = _TagBalance()
    parser.feed(text)
    parser.close()
    problems = parser.problems + [f"<{tag}> left open" for tag in parser.open]
    rows.append(("HTML tags are balanced", not problems, "; ".join(problems[:3])))
    size = len(text.encode("utf-8"))
    rows.append(
        (
            f"HTML is under {HTML_LIMIT // 1000} KB",
            size < HTML_LIMIT,
            f"{size:,} bytes",
        )
    )
    outside = parser.external + re.findall(r"url\(\s*[\"']?(?:https?:)?//[^)]*\)", text)
    rows.append(("HTML loads nothing from outside", not outside, "; ".join(outside)))
    node = shutil.which("node")
    if node is None:
        rows.append(("embedded JavaScript passes node --check", False, "node not found"))
    else:
        with tempfile.TemporaryDirectory() as scratch:
            script = Path(scratch) / "page.js"
            script.write_text("\n".join(parser.scripts), encoding="utf-8")
            run = subprocess.run(
                [node, "--check", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
        rows.append(
            (
                "embedded JavaScript passes node --check",
                run.returncode == 0,
                run.stderr.strip()[-300:],
            )
        )
    return rows


def main(argv: list[str] | None = None) -> int:
    """Render the figures and the page, then check them."""
    parser = argparse.ArgumentParser(
        description="Render the PyPhi 2.0 release figures and HTML report."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=STATIC / "pyphi-2.0-metrics.json",
        help="metrics file written by scripts/benchmark_2_0_release.py",
    )
    parser.add_argument("--out-dir", type=Path, default=STATIC)
    parser.add_argument(
        "--font-dir", type=Path, help="folder with IBM Plex Sans as TrueType files"
    )
    parser.add_argument(
        "--no-check",
        action="store_true",
        help="do not resolve the names or run the examples the page shows",
    )
    args = parser.parse_args(argv)
    metrics = json.loads(args.metrics.read_text(), parse_constant=_no_constants)
    facts = derive(metrics)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    font, families = figure_style(args.font_dir)
    figure = build_figure(facts, args.out_dir, font, families)
    print(f"figure font: IBM Plex Sans {font}")
    drawn = [("overview", figure)]
    if metrics.get("papers"):
        drawn.append(
            ("capabilities", build_capabilities(metrics, facts, args.out_dir, families))
        )
    else:
        print("capabilities figure: not drawn, the metrics file lists no papers")
    card = build_card(metrics, facts, args.out_dir)
    failures: list[str] = []
    for name, made in drawn:
        print(f"{name} title: {made['title']}")
        if made["opacity_step"] > 1:
            print(
                f"{name} PNG: opacity of partly transparent pixels rounded to "
                f"multiples of {made['opacity_step']}, to fit {PNG_LIMIT:,} bytes"
            )
    for name, made in [*drawn, ("social card", card)]:
        for problem in made["problems"]:
            print(f"LAYOUT of the {name}: {problem}")
            failures.append(f"{name}: {problem}")
    failures += text_problems(quantities(metrics, facts))
    checked = None if args.no_check else check_content()
    if checked is None:
        print("content check: not run")
    else:
        print(
            f"content check: {checked['names_resolved']} of {checked['names']} "
            f"names resolve, {checked['constants_matched']} of "
            f"{checked['constants']} quoted constants match the code, "
            f"{checked['snippets_passed']} of {checked['snippets']} examples run"
        )
        failures += checked["failures"]
    page = build_page(metrics, facts, figure["title"], checked, args.out_dir)
    written = [path for _, made in drawn for path in (made["svg"], made["png"])]
    for path in (*written, card["png"], page):
        print(f"wrote {path.name}: {path.stat().st_size:,} bytes")
    for name, passed, detail in validate(args.metrics, args.out_dir):
        print(
            f"{'ok  ' if passed else 'FAIL'} {name}" + (f" ({detail})" if detail else "")
        )
        if not passed:
            failures.append(name)
    for failure in failures:
        print(f"PROBLEM: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
