"""Helpers shared by the render backends."""

from __future__ import annotations

import math

import numpy as np

CHANNEL_TITLES = {"phi": "φ", "sum_phi_relations": "Σφ_r"}


def check_choice(name: str, value, choices) -> None:
    """Raise unless ``value`` is one of ``choices``.

    Raises
    ------
    ValueError
        Naming the argument, the value given, and the values accepted.
    """
    if not isinstance(value, (str, type(None))) or value not in choices:
        expected = ", ".join(repr(choice) for choice in choices)
        raise ValueError(f"unknown {name} {value!r}; expected one of {expected}")


def normalize_degrees(degrees) -> tuple[int, ...] | None:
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


def normalize_show(show, elements: tuple[str, ...]) -> tuple[str, ...]:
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


def purview_labels(projection, node) -> tuple[str, str]:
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

    def units(indices: tuple[int, ...]) -> str:
        return "".join(projection.node_labels.indices2labels(indices)) or "∅"

    return units(node.cause_purview), units(node.effect_purview)


def rescale(values: list[float], lo: float, hi: float) -> list[float]:
    """Map values linearly onto [lo, hi]; midpoint if they are all equal."""
    vmin, vmax = min(values), max(values)
    if vmax == vmin:
        return [(lo + hi) / 2.0] * len(values)
    return [lo + (v - vmin) / (vmax - vmin) * (hi - lo) for v in values]


def spread_coincident(coords: np.ndarray, radius: float) -> np.ndarray:
    """Spread points sharing (numerically) the same spot onto a small xy circle.

    Points whose coordinates round to the same bucket are nudged apart on a
    circle of ``radius`` in the xy-plane, leaving any further axes untouched.
    """
    span = float(np.max(np.abs(coords))) or 1.0
    quantum = span * 1e-6
    groups: dict[tuple, list[int]] = {}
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
