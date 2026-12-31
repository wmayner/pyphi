"""Shared helpers for interactive Plotly figures: panels, layout, colors, and lines."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from pyphi._optional import go
from pyphi._optional import plotly_colors
from pyphi._optional import plotly_subplots
from pyphi.visualize.theme import Theme

_FAINT = "rgba(128, 128, 128, 0.25)"

# The options of an axis whose positions are names, such as states. Without the type,
# some templates of Plotly read names like ``"010"`` as numbers.
NAMES = {"type": "category", "showgrid": False}


def panels(
    fig: Any, *, rows: int = 1, cols: int = 1, **options: Any
) -> tuple[Any, list[dict[str, int]]]:
    """Return the figure to draw in, and where each of its panels is.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure or None
        The figure given by the caller. If None, a new figure is created.
    rows, cols : int, optional
        The numbers of panels. Default 1.
    **options : Any
        Passed to ``plotly.subplots.make_subplots`` if there are several.

    Returns
    -------
    tuple of plotly.graph_objects.Figure and list of dict
        The figure, and for each panel the arguments that make a method of the figure,
        such as ``add_trace`` or ``update_xaxes``, apply to that panel.

    Raises
    ------
    ValueError
        If ``fig`` is provided for a multi-panel layout.
    """
    if rows * cols == 1:
        return (go.Figure() if fig is None else fig), [{}]
    if fig is not None:
        raise ValueError(
            f"this plot has {rows * cols} panels, so it can't be added to fig; "
            "leave fig out, or choose the options that give one panel"
        )
    figure = plotly_subplots.make_subplots(rows=rows, cols=cols, **options)
    return figure, [
        {"row": row, "col": col}
        for row in range(1, rows + 1)
        for col in range(1, cols + 1)
    ]


def finish(
    figure: Any,
    theme: Theme,
    title: str,
    *,
    details: str = "",
    empty: str | None = None,
) -> Any:
    """Apply the theme and the title to a figure, and return it.

    ``details`` is a second, smaller line of the title, and ``empty`` the text to show in
    the middle of a figure that has nothing to draw.
    """
    font = {
        "family": theme.font_family,
        "size": theme.text_size,
        "color": theme.text_color,
    }
    if details:
        title += f'<br><span style="font-size: {theme.text_size}px">{details}</span>'
    figure.update_layout(
        plot_bgcolor=theme.background,
        paper_bgcolor=theme.background,
        font=font,
        title={"text": title, "font": {"size": theme.text_size + 2}},
        margin={"t": 70, "b": 60, "l": 60, "r": 40},
    )
    axes = {
        "automargin": True,
        # Faint lines for reading off values, on a light or a dark background.
        "gridcolor": _FAINT,
        "zerolinecolor": _FAINT,
        # 2×10⁹ and not 2B.
        "exponentformat": "power",
    }
    figure.update_xaxes(axes)
    figure.update_yaxes(axes)
    if empty is not None:
        figure.add_annotation(
            text=empty, xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False
        )
        figure.update_xaxes(visible=False)
        figure.update_yaxes(visible=False)
    return figure


def named_positions(labels: Sequence[str], most: int = 30) -> dict[str, Any]:
    """Return Plotly axis options labeling positions ``0, 1, 2, ...``.

    Using integer positions keeps items with identical labels distinct. If there are
    more than ``most`` labels, only every second, third, or sparser tick is labeled.
    Long labels are truncated.
    """
    positions = range(0, len(labels), max(1, math.ceil(len(labels) / most)))
    shown = [labels[i] for i in positions]
    return {
        "tickvals": list(positions),
        "ticktext": [x if len(x) <= 40 else f"{x[:39]}…" for x in shown],
        "showgrid": False,
        "zeroline": False,
    }


def name_rows(figure: Any, labels: Sequence[str]) -> None:
    """Name the rows of a figure, the first at the top, and fit its height to them."""
    axis = named_positions(labels, most=len(labels) or 1)
    # Ticks that cannot be seen keep the names away from the bars.
    axis |= {"ticks": "outside", "ticklen": 5, "tickcolor": "rgba(0, 0, 0, 0)"}
    figure.update_yaxes(autorange="reversed", **axis)
    figure.update_layout(height=max(300, 130 + 20 * len(labels)))


def fit_to_numbers(figure: Any, values: Sequence[float]) -> None:
    """Fit the horizontal axis to bars that have numbers at their ends.

    The automatic range leaves no room for the numbers.
    """
    low, high = min(0, *values), max(0, *values)
    width = high - low or 1
    left = low - (0.15 if low < 0 else 0.03) * width
    right = high + (0.15 if max(values) >= 0 else 0.03) * width
    figure.update_xaxes(range=[left, right])


def show_zero(figure: Any, **panel: int) -> None:
    """Let the vertical axis of a panel include 0, the value of a reducible system.

    By default the axis ends near the lowest value. If all values are equal, it reaches
    below 0, where no φ can be.
    """
    traces = figure.select_traces(**panel)
    heights = np.concatenate([np.asarray(trace.y, dtype=float) for trace in traces])
    heights = heights[np.isfinite(heights)]
    if len(heights) and (heights.min() > 0 or heights.max() < 0):
        figure.update_yaxes(rangemode="tozero", **panel)
    elif not heights.any():
        figure.update_yaxes(range=[-0.05, 1], **panel)


def sampled_colors(theme: Theme, positions: list[float]) -> list[str]:
    """Return the colors at some positions of the color scale, from 0 to 1."""
    return [str(c) for c in plotly_colors.sample_colorscale(theme.colorscale, positions)]


def series_colors(theme: Theme, n: int) -> list[str]:
    """Return a different color for each of ``n`` lines or groups of bars.

    More than four get theirs from the color scale.
    """
    named = [
        theme.effect_color,
        theme.cause_color,
        theme.accent_color,
        theme.highlight_color,
    ]
    if n <= len(named):
        return named[:n]
    # The end of most color scales is too light to see on a white background.
    return sampled_colors(theme, [0.9 * k / (n - 1) for k in range(n)])


def line(x: Any, y: Any, name: str, color: str, theme: Theme, **options: Any) -> Any:
    """Return a line through points, as a trace to add to a figure."""
    style = {
        "mode": "lines+markers",
        "line": {"color": color, "width": theme.edge_width},
        "marker": {"size": 6, "color": color},
    }
    return go.Scatter(x=x, y=y, name=name, **(style | options))


def marks(x: Any, y: Any, name: str, theme: Theme) -> Any:
    """Return crosses for points that need attention, as a trace to add to a figure.

    ``y`` is one height for all of them, or one for each.
    """
    color = theme.warning_color
    return go.Scatter(
        x=x,
        y=np.broadcast_to(y, np.shape(x)),
        mode="markers",
        name=name,
        marker={"symbol": "x", "size": 9, "color": color, "line": {"color": color}},
        hovertemplate=f"%{{x:.4g}}<br>{name}<extra></extra>",
    )
