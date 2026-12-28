# pyright: strict
"""Reading of the units, and groups of units, that users give as arguments."""

from __future__ import annotations

import operator
from collections.abc import Callable
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import numpy as np

if TYPE_CHECKING:
    from pyphi.substrate import Substrate

type _Indices = tuple[int, ...]
type _Coerce = Callable[[Any], _Indices]
type Seen = dict[int, tuple[Iterator[Any], tuple[Any, ...]]]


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


def coerce_units(substrate: Substrate, nodes: Any) -> _Indices:
    """Return the indices of a group of units, in ascending order.

    Parameters
    ----------
    substrate : Substrate
        The substrate that has the units.
    nodes : Iterable[int or str]
        The units, as indices or labels.

    Raises
    ------
    TypeError
        If ``nodes`` is None, a single index or a string. One unit is written as
        ``("A",)`` or ``(0,)``.
    ValueError
        If a unit is unknown or given twice.
    """
    if nodes is None:
        raise TypeError(
            "expected a sequence of node indices or labels, such as (0, 1) "
            "or ('A', 'B'); got None"
        )
    # Already sorted, in-range index tuples dominate the internal calls.
    if type(nodes) is tuple:
        raw = cast(tuple[Any, ...], nodes)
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
    return substrate.unit_labels.coerce_to_indices(cast(Any, nodes))


def unit_pair(coerce: _Coerce, left: Any, right: Any) -> tuple[_Indices, _Indices]:
    """Return the indices of two groups of units, which may be the same iterator.

    An iterator can be read only once, so if both arguments are the same object it is
    read once and used for both.

    Parameters
    ----------
    coerce : callable
        Returns the indices of one group, as :func:`coerce_units` does.
    left, right : Iterable[int or str]
        A group of units, as indices or labels.
    """
    first = coerce(left)
    return first, first if right is left else coerce(right)


def read_once(value: Any, seen: Seen, *, nested: bool = False) -> Any:
    """Return the contents of an iterator as a tuple, and any other value as it is.

    The contents are remembered in ``seen``, so an iterator that is given for several
    arguments of one call has the same contents for each.

    Parameters
    ----------
    value : Any
        The value of the argument.
    seen : dict
        The iterators that this call has already read, with their contents.
    nested : bool, optional
        Whether the items may be iterators too, which are then read as well.
    """
    if type(value) is tuple or not isinstance(value, Iterator):
        return cast(Any, value)
    iterator = cast(Iterator[Any], value)
    # Keep a strong reference so generators cannot reuse an earlier iterator's id.
    key = id(iterator)
    if key not in seen:
        # Group iterators (e.g. itertools.groupby) can expire as soon as
        # the outer iterator advances. Read each group while it is live.
        items: tuple[Any, ...] = (
            tuple(read_once(group, seen) for group in iterator)
            if nested
            else tuple(iterator)
        )
        seen[key] = (iterator, items)
    return seen[key][1]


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
        from pyphi.utils import powerset

        return powerset(self.units, nonempty=True)

    @property
    def total(self) -> int:
        """The number of subsets. It can be too large for ``len()``."""
        return 2 ** len(self.units) - 1


def unit_groups(
    coerce: _Coerce, groups: Any, seen: Seen
) -> tuple[_Indices, ...] | NonemptySubsets | None:
    """Return the mechanisms or purviews that a user gave for a search, as indices.

    Parameters
    ----------
    coerce : callable
        Returns the indices of one group, as :func:`coerce_units` does.
    groups : Iterable, NonemptySubsets or None
        The groups. An index or label that is not in a sequence counts as a group of
        one unit. None and :class:`NonemptySubsets` are returned as they are.
    seen : dict
        The iterators that this call has already read (see :func:`read_once`).
    """
    if groups is None or isinstance(groups, NonemptySubsets):
        return groups
    from pyphi.labels import _is_sequence  # pyright: ignore[reportPrivateUsage]

    return tuple(
        coerce(read_once(group, seen) if _is_sequence(group) else (group,))
        for group in read_once(groups, seen, nested=True)
    )
