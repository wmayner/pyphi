# pyright: strict
"""Colors, sizes and fonts of the plots."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Theme:
    """Colors, sizes and fonts, given to a plotting function as ``theme``.

    Every setting has a default, so give only those to change:

    >>> theme = Theme(colorscale="Plasma", text_size=14)

    Colors are written as in CSS. Sizes and widths are in pixels, or in points for
    Matplotlib figures.

    Parameters
    ----------
    colorscale : str, optional
        Color scale for φ and other values, by its name in Plotly. Matplotlib figures use
        the colormap of the same name. Default ``"Viridis"``.
    node_size_range : tuple of float, optional
        Sizes of the smallest and the largest marker for a distinction, cause or effect.
        Default 10 and 36.
    edge_color : str, optional
        Color of the lines between distinctions, and between mechanisms and purviews.
    edge_width : float, optional
        Width of those lines and of the lines in line charts. Default 2.
    font_family : str, optional
        Fonts, in order of preference, as in CSS. Matplotlib figures use the first.
    background : str, optional
        Color of the background.
    text_color : str, optional
        Color of titles, names and numbers.
    role_colors : tuple of tuple of str, optional
        Colors of the scatter view of :func:`~pyphi.visualize.plot_ces`, as pairs of a
        role and its color. The roles are ``"includes"``, ``"included"``, ``"extended"``
        (both) and ``"none"``.
    cause_color, effect_color : str, optional
        Color of causes, and color of effects. Figures without causes and effects use
        these two as their main colors.
    accent_color, highlight_color : str, optional
        Third and fourth color of lines and bars. If there are more, all of them get
        their colors from ``colorscale``.
    warning_color : str, optional
        Color of what needs attention, such as states that cannot be reached.
    neutral_color : str, optional
        Color of what is in the background, such as candidates that were not selected.
    face_colorscale : str, optional
        Color scale of the bars in the spectrum view.
    face_opacity : float, optional
        Opacity of relation faces drawn as triangles, from 0 to 1. Default 0.2.
    text_size : int, optional
        Font size. Default 12.
    spoke_width : float, optional
        Width of the lines that connect the diamond of a relation face to its causes and
        effects. Default 1.5.
    spoke_curvature : float, optional
        How far these lines are bent, relative to their length. The default, 0, makes
        them straight.
    spoke_color : str, optional
        Color of these lines.
    hub_size_range : tuple of float, optional
        Sizes of the smallest and the largest diamond of a relation face. Default 4 and
        22.
    relation_rgb : tuple of int, optional
        Color of relation faces, as amounts of red, green and blue from 0 to 255.
    relation_alpha_range : tuple of float, optional
        Opacity of the faces with the lowest and the highest φ_r, from 0 to 1. Default
        0.06 and 0.95.
    """

    colorscale: str = "Viridis"
    node_size_range: tuple[float, float] = (10.0, 36.0)
    edge_color: str = "rgba(60, 60, 60, 0.4)"
    edge_width: float = 2.0
    font_family: str = "Helvetica, Arial, sans-serif"
    background: str = "white"
    text_color: str = "#2a3f5f"
    role_colors: tuple[tuple[str, str], ...] = (
        ("extended", "#e6b422"),
        ("includes", "#2f6fdb"),
        ("included", "#d85a46"),
        ("none", "#b0b0b0"),
    )
    cause_color: str = "#8D3D00"
    effect_color: str = "#006146"
    accent_color: str = "#2f6fdb"
    highlight_color: str = "#e6b422"
    warning_color: str = "#d85a46"
    neutral_color: str = "#b0b0b0"
    face_colorscale: str = "Blues"
    face_opacity: float = 0.2
    text_size: int = 12
    spoke_width: float = 1.5
    spoke_curvature: float = 0.0
    spoke_color: str = "rgba(100, 100, 100, 0.45)"
    hub_size_range: tuple[float, float] = (4.0, 22.0)
    relation_rgb: tuple[int, int, int] = (35, 45, 200)
    relation_alpha_range: tuple[float, float] = (0.06, 0.95)


DEFAULT_THEME = Theme()
"""The theme of Plotly figures that are not given one.

:meta hide-value:
"""
