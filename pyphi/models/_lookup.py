# pyright: strict
"""Lookup of a distinction or causal link by the units of its mechanism."""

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
    """Return the units of a mechanism, given by label or index, as sorted indices.

    Parameters
    ----------
    mechanism : str or Iterable[int or str]
        One label, or several labels or indices.
    unit_labels : UnitLabels or None
        The labels of the units, if they are known.
    container_name : str
        What to call the collection in an error message.
    empty_reason : str
        The error message to use if the collection is empty.
    has_items : bool
        Whether the collection has any members.

    Returns
    -------
    tuple[int, ...]
        The indices, in ascending order.

    Raises
    ------
    TypeError
        If ``mechanism`` is a single index, or not a collection of units.
    ValueError
        If a unit is unknown, or is given by label when there are no labels.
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
    """Return the error message for a mechanism that is not in a collection.

    Parameters
    ----------
    mechanism : Any
        The mechanism that was looked up.
    unit_labels : UnitLabels or None
        The labels of the units, if they are known.
    container_name : str
        What to call the collection.
    absent_reason : str
        Why it does not have the mechanism.
    error : ValueError, optional
        The error raised for a mechanism that could not be read, whose message is
        used instead of ``absent_reason``.

    Returns
    -------
    str
        The message.
    """
    if error is not None:
        return f"mechanism {mechanism!r} not in this {container_name}: {error}"
    shown = str(mechanism)
    if unit_labels is not None:
        shown += " (" + ", ".join(unit_labels.coerce_to_labels(mechanism)) + ")"
    return f"mechanism {shown} not in this {container_name}: {absent_reason}"
