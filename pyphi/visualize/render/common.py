"""Functions that several of the interactive figures use."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.display.render.html import subscripts
from pyphi.visualize._labels import count
from pyphi.visualize._labels import hover_text

if TYPE_CHECKING:
    from pyphi.visualize.projection import CESProjection
    from pyphi.visualize.projection import DistinctionNode
    from pyphi.visualize.theme import Theme

CHANNEL_TITLES = {"phi": "φ_d", "sum_phi_relations": "Σφ_r"}


def check_choice(name: str, value: Any, choices: Any) -> None:
    """Raise an error if ``value`` is not one of ``choices``.

    Parameters
    ----------
    name : str
        The name of the argument, for the error message.
    value : Any
        The value given.
    choices : Collection
        The values accepted.

    Raises
    ------
    ValueError
        If ``value`` is not one of them. The message lists the values accepted.
    """
    if not isinstance(value, (str, type(None))) or value not in choices:
        expected = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"unknown {name} {value!r}; expected one of {expected}")


def normalize_degrees(degrees: Any) -> tuple[int, ...] | None:
    """Return the degrees of relation faces to draw as a tuple.

    Parameters
    ----------
    degrees : int, iterable of int, or None
        One degree, several, or None for all.

    Returns
    -------
    tuple of int or None
        The degrees, or None for all.

    Raises
    ------
    TypeError
        If ``degrees`` is anything else.
    """
    if degrees is None:
        return None
    if isinstance(degrees, (int, np.integer)) and not isinstance(degrees, bool):
        return (int(degrees),)
    items = None
    if not isinstance(degrees, (str, bool)):
        try:
            items = tuple(degrees)
        except TypeError:
            items = None
    if items is None or not all(
        isinstance(d, (int, np.integer)) and not isinstance(d, bool) for d in items
    ):
        raise TypeError(
            f"degrees must be an integer or an iterable of integers, not {degrees!r}"
        )
    return tuple(int(d) for d in items)


def normalize_show(show: Any, elements: tuple[str, ...]) -> tuple[str, ...]:
    """Return the names of the elements to draw as a tuple.

    Parameters
    ----------
    show : iterable of str
        The names.
    elements : tuple of str
        The names accepted.

    Raises
    ------
    TypeError
        If ``show`` is a single string or not an iterable.
    ValueError
        If a name is not in ``elements``.
    """
    expected = ", ".join(repr(element) for element in elements)
    if isinstance(show, str):
        raise TypeError(
            f"show must be a tuple of element names, not the string {show!r}; "
            f"for one element pass ({show!r},). Elements: {expected}"
        )
    try:
        names = tuple(show)
    except TypeError:
        raise TypeError(
            f"show must be a tuple of element names, not {show!r}. Elements: {expected}"
        ) from None
    unknown = [name for name in names if name not in elements]
    if unknown:
        raise ValueError(
            f"unknown show element(s) {sorted(map(str, unknown))!r}; "
            f"expected any of {expected}"
        )
    return names


def structure_title(projection: CESProjection, shown: int | None = None) -> str:
    """Return the numbers of distinctions and relations, as the title of a figure.

    Parameters
    ----------
    projection : CESProjection
        The structure.
    shown : int, optional
        How many relations the figure shows, if not all of them.
    """
    title = count(len(projection.nodes), "distinction")
    total = projection.num_relations
    if total:
        strongest = "" if shown is None or shown >= total else f"strongest {shown:,} of "
        title += f", {strongest}{count(total, 'relation')}"
    return title


def distinction_hover_text(projection: CESProjection, node: DistinctionNode) -> str:
    """Return the text shown when the pointer is over a distinction, as HTML.

    Parameters
    ----------
    projection : CESProjection
        The structure.
    node : DistinctionNode
        The distinction.
    """
    cause, effect = projection.endpoints[2 * node.id : 2 * node.id + 2]
    return hover_text(
        node.label,
        {
            "state of mechanism": str(node.mechanism_state),
            "φ_d": node.phi,
            "cause": f"{cause.label} (φ = {cause.phi:.4g})",
            "effect": f"{effect.label} (φ = {effect.phi:.4g})",
            "Σφ_r": node.sum_phi_relations,
        },
    )


def color_scale(
    values: Sequence[float],
    title: str,
    scale: Any,
    show: bool = True,
    all_values: Sequence[float] | None = None,
    **bar: Any,
) -> dict[str, Any]:
    """Return the options that color markers or lines by their values, from 0 up.

    Parameters
    ----------
    values : sequence of float
        The values.
    title : str
        What they are, for the color bar.
    scale : Any
        A color scale of Plotly.
    show : bool, optional
        Whether to draw the color bar. Default True.
    all_values : sequence of float, optional
        The values that the scale has to cover, if others share it.
    **bar : Any
        More options of the color bar.
    """
    finite = [
        v for v in (values if all_values is None else all_values) if math.isfinite(v)
    ]
    return {
        "color": values,
        "colorscale": scale,
        "cmin": 0,
        "cmax": max(finite, default=0) or 1,
        "showscale": show,
        "colorbar": {
            "title": {"text": subscripts(title)},
            "x": 1,
            "exponentformat": "power",
            **bar,
        },
    }


def marker_sizes(
    projection: CESProjection, theme: Theme, size_by: str | None
) -> list[float]:
    """Return the size of the marker of each distinction.

    Parameters
    ----------
    projection : CESProjection
        The structure.
    theme : Theme
        Its ``node_size_range`` is used.
    size_by : {"sum_phi_relations", "phi"} or None
        What the size shows. If None, all have the size in the middle of the range.
    """
    lo, hi = theme.node_size_range
    if size_by is None:
        return [(lo + hi) / 2] * len(projection.nodes)
    return rescale([getattr(n, size_by) for n in projection.nodes], lo, hi)


def rescale(
    values: Sequence[float],
    lo: float,
    hi: float,
    all_values: Sequence[float] | None = None,
) -> list[float]:
    """Map numbers linearly onto sizes, from ``lo`` for 0 to ``hi`` for the highest.

    An infinite number becomes ``hi``. The highest of the others is then 10% of the range
    below it.

    Parameters
    ----------
    values : sequence of float
        The numbers, none of them negative.
    lo, hi : float
        The ends of the range.
    all_values : sequence of float, optional
        Full set of values used to determine the maximum, if ``values`` is a subset.

    Examples
    --------
    >>> rescale([0.0, 1.0, 2.0], 10.0, 20.0)
    [10.0, 15.0, 20.0]
    """
    all_values = values if all_values is None else all_values
    finite = [v for v in all_values if math.isfinite(v)]
    reach = (hi - lo) * (1 if len(finite) == len(all_values) else 0.9)
    top = max(finite, default=0) or 1
    return [lo + reach * v / top if math.isfinite(v) else hi for v in values]


def spread_coincident(coords: np.ndarray, radius: float) -> np.ndarray:
    """Move points that have the same position apart, onto a small circle around it.

    Parameters
    ----------
    coords : numpy.ndarray
        The points, one per row. Only the first two coordinates are changed.
    radius : float
        The radius of the circle.

    Returns
    -------
    numpy.ndarray
        The new points.
    """
    span = float(np.max(np.abs(coords))) or 1.0
    quantum = span * 1e-6
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, p in enumerate(coords):
        groups.setdefault(tuple(np.round(p / quantum).astype(int)), []).append(i)
    out = coords.copy()
    for ids in groups.values():
        if len(ids) > 1:
            for k, i in enumerate(ids):
                angle = 2 * math.pi * k / len(ids)
                out[i, 0] += radius * math.cos(angle)
                out[i, 1] += radius * math.sin(angle)
    return out
