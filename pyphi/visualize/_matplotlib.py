"""What the Matplotlib figures have in common: axes, theme, and labels of states."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from pyphi._optional import font_manager
from pyphi._optional import plt
from pyphi.visualize.theme import Theme

# The color scales of Plotly that have a similar one with another name in Matplotlib.
_SIMILAR = {"picnic": "coolwarm", "portland": "turbo"}

# Width of a digit and height of a line of text, relative to the size of the font.
_DIGIT = 0.6
_LINE = 1.2


def new_axes(ax: Any, figsize: tuple[float, float] | None, rows: int = 1) -> Any:
    """Return the axes to draw in: those of the caller, or those of a new figure.

    When ``rows > 1``, returns a vertically stacked array of axes.
    """
    if ax is not None:
        return ax
    return plt.subplots(rows, figsize=figsize, layout="constrained")[1]


def colormap(theme: Theme | None, default: str) -> str:
    """Return the name of the colormap of a theme, or ``default`` without a theme.

    As in Plotly, matching is case-insensitive, and a trailing ``_r`` reverses the
    colormap. Raises ``ValueError`` if Matplotlib has no matching colormap.
    """
    if theme is None:
        return default
    name = theme.colorscale.lower()
    scale = name.removesuffix("_r")
    wanted = _SIMILAR.get(scale, scale) + name[len(scale) :]
    for known in plt.colormaps():
        if known.lower() == wanted:
            return known
    raise ValueError(
        f"Matplotlib has no color scale {theme.colorscale!r}. Choose one that Plotly "
        "has, too, such as 'Viridis', 'Plasma', 'Blues' or 'RdBu'."
    )


def css_color(color: str) -> Any:
    """Convert a CSS-formatted theme color string into a Matplotlib color value."""
    if not color.startswith("rgb"):
        return color
    red, green, blue, *opacity = map(float, re.findall(r"[\d.]+", color))
    return (red / 255, green / 255, blue / 255, *opacity)


def finish(ax: Any, theme: Theme | None) -> tuple[Any, Any]:
    """Apply the background and text styling of ``theme`` and return figure and axes.

    When ``theme`` is None, Matplotlib's current settings remain in effect.
    """
    figure = ax.figure
    if theme is not None:
        figure.patch.set_facecolor(css_color(theme.background))
        ax.set_facecolor(css_color(theme.background))
        color = css_color(theme.text_color)
        # Matplotlib prints a message for each text whose font isn't installed.
        known = {*font_manager.get_font_names(), *font_manager.font_family_aliases}
        fonts = [name.strip(" '\"") for name in theme.font_family.split(",")]
        fonts = [name for name in fonts if name in known] or ["sans-serif"]
        color_bars = [image.colorbar.ax for image in ax.get_images() if image.colorbar]
        for axes in (ax, *color_bars):
            for text in (axes.title, axes.xaxis.label, axes.yaxis.label):
                text.set(
                    color=color,
                    fontsize=theme.text_size,
                    fontfamily=fonts,
                )
            axes.tick_params(colors=color)
            axes.spines[:].set_color(color)
    return figure, ax


def name_positions(
    axis: Any, labels: Sequence[str], fontsize: float | None = None
) -> None:
    """Label axis positions ``0, 1, 2, ...`` (for example, with state names).

    If all labels do not fit, only a regularly spaced subset (every second, third, or
    sparser tick) is shown. Labels on a horizontal axis are rotated 90 degrees if they
    exceed the axis width.
    """
    axis.set_ticks(range(len(labels)), labels=labels, fontsize=fontsize)
    if not labels:
        return
    size = axis.get_ticklabels()[0].get_fontsize()
    horizontal = axis.axis_name == "x"
    box = axis.axes.get_window_extent()
    length = (box.width if horizontal else box.height) * 72 / axis.axes.figure.dpi
    step = max(1, math.ceil(len(labels) * _LINE * size / length))
    shown = labels[::step]
    axis.set_ticks(range(0, len(labels), step), labels=shown, fontsize=fontsize)
    if horizontal:
        width = sum(len(label) + 1 for label in shown) * _DIGIT * size
        axis.set_tick_params(rotation=90 if width > length else 0)
