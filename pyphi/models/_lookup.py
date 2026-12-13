# pyright: strict
"""Shared mechanism-key coercion and lookup formatting for model containers.

Used by :class:`~pyphi.models.distinctions.Distinctions` (and by delegation
:class:`~pyphi.models.ces.CauseEffectStructure`) as well as
:class:`~pyphi.models.actual_causation.Account` and
:class:`~pyphi.models.actual_causation.DirectedAccount`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from typing import cast

import numpy as np


def coerce_mechanism_key(
    mechanism: Any,
    unit_labels: Any,
    *,
    container_name: str,
    empty_reason: str,
    has_items: bool,
) -> tuple[int, ...]:
    """Return ``mechanism`` (unit label, or sequence of labels/indices) as a
    sorted tuple of integer unit indices.

    Raises
    ------
    TypeError
        If ``mechanism`` is not a string or an iterable of units.
    ValueError
        If ``mechanism`` names an unknown unit or uses labels when
        ``unit_labels`` is ``None``.
    """
    units: tuple[Any, ...]
    if isinstance(mechanism, str):
        units = (mechanism,)
    elif isinstance(mechanism, (int, np.integer)) or not isinstance(mechanism, Iterable):
        raise TypeError(
            "a mechanism is a unit label or a sequence of unit labels or "
            f"indices, such as 'A', ('A', 'B') or (0, 1); got {mechanism!r}"
        )
    else:
        units = tuple(cast(Iterable[Any], mechanism))
    if unit_labels is not None:
        return tuple(unit_labels.coerce_to_indices(units))
    indices: list[int] = []
    for unit in units:
        if isinstance(unit, bool):
            if not has_items:
                raise ValueError(empty_reason)
            raise ValueError(
                f"this {container_name} has no node labels; give the "
                f"mechanism as unit indices, not {units!r}"
            )
        if isinstance(unit, int):
            indices.append(unit)
        elif isinstance(unit, np.integer):
            indices.append(int(cast(np.integer[Any], unit).item()))
        else:
            if not has_items:
                raise ValueError(empty_reason)
            raise ValueError(
                f"this {container_name} has no node labels; give the "
                f"mechanism as unit indices, not {units!r}"
            )
    return tuple(sorted(indices))


def format_missing_mechanism(
    mechanism: Any,
    unit_labels: Any,
    *,
    container_name: str,
    absent_reason: str,
    error: ValueError | None = None,
) -> str:
    """Format a clear ``KeyError`` message for a mechanism absent from a container."""
    if error is not None:
        return f"mechanism {mechanism!r} not in this {container_name}: {error}"
    shown = str(mechanism)
    if unit_labels is not None:
        shown += " (" + ", ".join(unit_labels.coerce_to_labels(mechanism)) + ")"
    return f"mechanism {shown} not in this {container_name}: {absent_reason}"
