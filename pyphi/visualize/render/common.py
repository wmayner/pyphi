"""Functions that several of the interactive figures use."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyphi.conf import config
from pyphi.models.fmt import EMPTY_SET

CHANNEL_TITLES = {"phi": "φ", "sum_phi_relations": "Σφ_r"}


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


def unit_labels_str(unit_labels: Any, indices: tuple[int, ...]) -> str:
    """Return the labels of units as one string.

    Parameters
    ----------
    unit_labels : UnitLabels
        The labels of all units.
    indices : tuple of int
        The units. If there are none, the result is ``∅``.
    """
    if not indices:
        return EMPTY_SET
    separator = config.infrastructure.label_separator
    return separator.join(map(str, unit_labels.indices2labels(indices))) or EMPTY_SET


def purview_labels(projection: Any, node: Any) -> tuple[str, str]:
    """Return the labels of the cause purview and the effect purview of a distinction.

    Units are in upper case for ON and lower case for OFF in the state that the
    distinction specifies.

    Parameters
    ----------
    projection : CESProjection
        The structure. If it has no ``endpoints``, the case of the labels does not show
        the state.
    node : DistinctionNode
        The distinction.

    Returns
    -------
    tuple of str
        The two labels.
    """
    if len(projection.endpoints) > 2 * node.id + 1:
        return (
            projection.endpoints[2 * node.id].label,
            projection.endpoints[2 * node.id + 1].label,
        )
    return (
        unit_labels_str(projection.unit_labels, node.cause_purview),
        unit_labels_str(projection.unit_labels, node.effect_purview),
    )


def distinction_hover_text(
    projection: Any,
    node: Any,
    *,
    role: str | None = None,
) -> str:
    """Return the text shown when the pointer is over a distinction, as HTML.

    Parameters
    ----------
    projection : CESProjection
        The structure.
    node : DistinctionNode
        The distinction.
    role : str, optional
        A word to add after the label, in parentheses.
    """
    cause, effect = purview_labels(projection, node)
    header = (
        f"<b>{node.label}</b> ({role})" if role is not None else f"<b>{node.label}</b>"
    )
    mech = unit_labels_str(projection.unit_labels, node.mechanism)
    return (
        f"{header}<br>mechanism {mech} = {node.mechanism_state}"
        f"<br>cause {cause} · effect {effect}"
        f"<br>φ = {node.phi:.4g} · Σφ_r = {node.sum_phi_relations:.4g}"
    )


def rescale(values: list[float], lo: float, hi: float) -> list[float]:
    """Map numbers linearly onto the range from ``lo`` to ``hi``.

    The smallest becomes ``lo`` and the largest ``hi``. If all are equal, or if a number
    is ``NaN``, the result is the middle of the range. Infinite numbers become ``lo`` or
    ``hi``, and the finite ones then keep a distance of 10% of the range from that end.

    Parameters
    ----------
    values : list of float
        The numbers.
    lo, hi : float
        The ends of the range.

    Examples
    --------
    >>> rescale([1.0, 2.0, 3.0], 10.0, 20.0)
    [10.0, 15.0, 20.0]
    """
    if not values:
        return []
    mid = (lo + hi) / 2.0
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return [
            hi if (math.isinf(v) and v > 0) else lo if (math.isinf(v) and v < 0) else mid
            for v in values
        ]
    vmin, vmax = min(finite), max(finite)
    has_pos_inf = any(math.isinf(v) and v > 0 for v in values)
    has_neg_inf = any(math.isinf(v) and v < 0 for v in values)
    if not has_pos_inf and not has_neg_inf:
        if vmax == vmin:
            return [mid] * len(values)
        span = vmax - vmin
        return [
            mid if math.isnan(v) else lo + (v - vmin) / span * (hi - lo) for v in values
        ]
    # Reserve strict outer endpoints for ±inf so finite maxima stay below +inf.
    band_lo = lo + 0.1 * (hi - lo) if has_neg_inf else lo
    band_hi = hi - 0.1 * (hi - lo) if has_pos_inf else hi
    band_mid = (band_lo + band_hi) / 2.0
    span = vmax - vmin
    out: list[float] = []
    for v in values:
        if math.isnan(v):
            out.append(mid)
        elif math.isinf(v):
            out.append(hi if v > 0 else lo)
        elif span == 0.0:
            out.append(band_mid)
        else:
            out.append(band_lo + (v - vmin) / span * (band_hi - band_lo))
    return out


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
