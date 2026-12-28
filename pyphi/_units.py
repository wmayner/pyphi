# pyright: strict
"""Reading of the units, and groups of units, that users give as arguments."""

from __future__ import annotations

import operator
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

from pyphi.utils import powerset

if TYPE_CHECKING:
    from pyphi.substrate import Substrate

type _Indices = tuple[int, ...]
type _Coerce = Callable[[Any], _Indices]


def as_integer(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Return ``value`` as a Python ``int``, or raise an error if it is not an integer.

    Parameters
    ----------
    name : str
        The name of the argument, for error messages.
    value : int or numpy.integer
        The value.
    minimum : int, optional
        The smallest value allowed.

    Raises
    ------
    TypeError
        If ``value`` is not an integer. Booleans are not accepted.
    ValueError
        If ``value`` is less than ``minimum``.
    """
    if isinstance(value, (bool, np.bool_)):
        kind = type(cast(object, value)).__name__
        raise TypeError(f"{name} must be an integer (got {kind}: {value!r})")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(
            f"{name} must be an integer (got {type(value).__name__}: {value!r})"
        ) from None
    if minimum is not None and number < minimum:
        if minimum == 0:
            raise ValueError(f"{name} must be at least 0 (non-negative), got {number}")
        raise ValueError(f"{name} must be at least {minimum}, got {number}")
    return number


def in_order[T](name: str, values: Iterable[T]) -> Iterable[T]:
    """Return ``values``, after checking that they are not a set, which has no order.

    Parameters
    ----------
    name : str
        What the values are, for the error message.
    values : Iterable
        The values, for an argument in which their order matters.

    Raises
    ------
    TypeError
        If ``values`` is a set.
    """
    if isinstance(values, (set, frozenset)):
        raise TypeError(
            f"the order of the {name} matters, so give a list or tuple; got the set "
            f"{values!r}"
        )
    return values


def is_sequence(value: object) -> bool:
    """Return whether ``value`` holds several values, unlike one index or label."""
    return isinstance(value, Iterable) and not isinstance(value, str)


def not_units(value: object) -> TypeError:
    """Return the error for an argument that should give units, but does not."""
    return TypeError(
        "expected a list or tuple of unit indices or labels, such as (0, 1) or "
        f"('A', 'B'); got {value!r}"
    )


def coerce_units(substrate: Substrate, units: Any) -> _Indices:
    """Return the indices of a group of units, in ascending order.

    Parameters
    ----------
    substrate : Substrate
        The substrate that has the units.
    units : Iterable[int or str]
        The units, as indices or labels.

    Raises
    ------
    TypeError
        If ``units`` is None, a single index, a string or an iterator, which can be read
        only once. One unit is written as ``("A",)`` or ``(0,)``.
    ValueError
        If a unit is unknown or given twice.
    """
    if units is None:
        raise not_units(units)
    # Already sorted, in-range index tuples dominate the internal calls.
    if type(units) is tuple:
        raw = cast(tuple[Any, ...], units)
        if not raw:
            return cast(_Indices, raw)
        prev = -1
        size = len(substrate.unit_indices)
        for n in raw:
            if type(n) is not int or n <= prev or n >= size:
                break
            prev = n
        else:
            return cast(_Indices, raw)
    return substrate.unit_labels.coerce_to_indices(cast(Any, units))


@dataclass(frozen=True)
class NonemptySubsets:
    """All nonempty subsets of a set of units, generated as they are needed.

    Attributes
    ----------
    units : tuple[int, ...]
        The indices of the units.
    """

    units: _Indices

    def __iter__(self) -> Iterator[_Indices]:
        return powerset(self.units, nonempty=True)

    @property
    def total(self) -> int:
        """The number of subsets. It can be too large for ``len()``."""
        return 2 ** len(self.units) - 1


def unit_groups(
    coerce: _Coerce, groups: Any
) -> tuple[_Indices, ...] | NonemptySubsets | None:
    """Return the mechanisms or purviews that a user gave for a search, as indices.

    Parameters
    ----------
    coerce : callable
        Returns the indices of one group, as :func:`coerce_units` does.
    groups : Iterable, NonemptySubsets or None
        The groups. An index or label that is not in a sequence counts as a group of
        one unit. None and :class:`NonemptySubsets` are returned as they are.

    Raises
    ------
    TypeError
        If ``groups`` is an iterator, which can be read only once.
    """
    if groups is None or isinstance(groups, NonemptySubsets):
        return groups
    if isinstance(groups, Iterator):
        raise TypeError(
            "expected a list or tuple of sets of units, such as [(0,), (0, 1)]; "
            f"got {groups!r}"
        )
    return tuple(coerce(group if is_sequence(group) else (group,)) for group in groups)
