"""Helpers shared by the render backends."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from pyphi.conf import config
from pyphi.models.fmt import EMPTY_SET

CHANNEL_TITLES = {"phi": "φ", "sum_phi_relations": "Σφ_r"}


def check_choice(name: str, value: Any, choices: Any) -> None:
    """Raise unless ``value`` is one of ``choices``.

    Raises
    ------
    ValueError
        Naming the argument, the value given, and the values accepted.
    """
    if not isinstance(value, (str, type(None))) or value not in choices:
        expected = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"unknown {name} {value!r}; expected one of {expected}")


def normalize_degrees(degrees: Any) -> tuple[int, ...] | None:
    """Relation-face degrees as a tuple; a single integer selects one degree.

    Raises
    ------
    TypeError
        If ``degrees`` is neither an integer nor an iterable of integers.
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
    """Element classes to draw, as a tuple of names from ``elements``.

    Raises
    ------
    TypeError
        If ``show`` is a single string (a name must be wrapped in a tuple)
        or not an iterable of names.
    ValueError
        If a name is not one of ``elements``.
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


def unit_labels_str(node_labels: Any, indices: tuple[int, ...]) -> str:
    """Format unit indices using the configured label separator (``∅`` if empty)."""
    if not indices:
        return EMPTY_SET
    separator = config.infrastructure.label_separator
    return separator.join(map(str, node_labels.indices2labels(indices))) or EMPTY_SET


def purview_labels(projection: Any, node: Any) -> tuple[str, str]:
    """The cause and effect purview labels of a distinction, for hover text.

    Taken from the projection's endpoints, which case each unit by the state
    the distinction specifies for it, so every view shows a purview the same
    way. A projection without endpoints gives the bare unit labels.
    """
    if len(projection.endpoints) > 2 * node.id + 1:
        return (
            projection.endpoints[2 * node.id].label,
            projection.endpoints[2 * node.id + 1].label,
        )
    return (
        unit_labels_str(projection.node_labels, node.cause_purview),
        unit_labels_str(projection.node_labels, node.effect_purview),
    )


def distinction_hover_text(
    projection: Any,
    node: Any,
    *,
    role: str | None = None,
) -> str:
    """Format rich HTML hover text for a distinction node."""
    cause, effect = purview_labels(projection, node)
    header = (
        f"<b>{node.label}</b> ({role})" if role is not None else f"<b>{node.label}</b>"
    )
    mech = unit_labels_str(projection.node_labels, node.mechanism)
    return (
        f"{header}<br>mechanism {mech} = {node.mechanism_state}"
        f"<br>cause {cause} · effect {effect}"
        f"<br>φ = {node.phi:.4g} · Σφ_r = {node.sum_phi_relations:.4g}"
    )


def rescale(values: list[float], lo: float, hi: float) -> list[float]:
    """Map values linearly onto ``[lo, hi]``; midpoint if they are all equal.

    Handles non-finite values safely so saturated analytical relation totals
    (``+inf``) never produce ``NaN`` marker sizes:

    - Empty input returns ``[]``.
    - All-finite input uses the exact linear map
      ``lo + (v - vmin) / (vmax - vmin) * (hi - lo)``.
    - When ``+inf`` or ``-inf`` appears alongside finite values, finite values
      span the interior band while ``-inf`` pins to ``lo``, ``+inf`` pins to
      ``hi``, and ``NaN`` maps to the midpoint ``(lo + hi) / 2``.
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
    """Spread points sharing (numerically) the same spot onto a small xy circle.

    Points whose coordinates round to the same bucket are nudged apart on a
    circle of ``radius`` in the xy-plane, leaving any further axes untouched.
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
