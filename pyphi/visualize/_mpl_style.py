"""Shared Matplotlib styling helpers for :class:`~pyphi.visualize.Theme`."""

from __future__ import annotations

from typing import Any

from pyphi.visualize.theme import Theme

# Map Plotly built-in colorscale names (title-cased) to their Matplotlib
# colormap equivalents where the casing differs.
_PLOTLY_TO_MPL_CMAP: dict[str, str] = {
    "viridis": "viridis",
    "plasma": "plasma",
    "inferno": "inferno",
    "magma": "magma",
    "cividis": "cividis",
    "greys": "Greys",
    "blues": "Blues",
    "greens": "Greens",
    "oranges": "Oranges",
    "purples": "Purples",
    "reds": "Reds",
    "rdbu": "RdBu",
    "picnic": "coolwarm",
    "portland": "turbo",
    "jet": "jet",
    "hot": "hot",
    "gray": "gray",
}


def resolve_mpl_cmap(colorscale: str) -> str:
    """Map a :attr:`Theme.colorscale` name to a Matplotlib colormap name."""
    return _PLOTLY_TO_MPL_CMAP.get(colorscale.lower(), colorscale)


def _primary_font_family(font_family: str) -> str:
    """Return the first CSS font family token from ``Theme.font_family``."""
    first = font_family.split(",", 1)[0].strip().strip("'\"")
    return first or "sans-serif"


def apply_theme_to_mpl(
    fig: Any,
    axes: Any,
    theme: Theme | None,
) -> None:
    """Apply ``theme`` background and typography to Matplotlib figure/axes.

    Does nothing when ``theme`` is ``None`` so callers without an explicit
    theme retain active Matplotlib ``rcParams``.
    """
    if theme is None:
        return
    fig.patch.set_facecolor(theme.background)
    ax_list = list(axes) if hasattr(axes, "__iter__") else [axes]
    font_name = _primary_font_family(theme.font_family)
    for ax in ax_list:
        ax.set_facecolor(theme.background)
        ax.title.set_fontsize(theme.text_size)
        ax.xaxis.label.set_fontsize(theme.text_size)
        ax.yaxis.label.set_fontsize(theme.text_size)
        # Only set font family when it resolves cleanly; keep sans-serif fallback.
        for text_obj in (ax.title, ax.xaxis.label, ax.yaxis.label):
            text_obj.set_fontfamily([font_name, "sans-serif"])
