# pyright: strict
"""Shared handling of units and explicit candidates at query boundaries."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

if TYPE_CHECKING:
    from pyphi.substrate import Substrate

type _Indices = tuple[int, ...]
type _Coerce = Callable[[Any], _Indices]
type Seen = dict[int, tuple[Iterator[Any], tuple[Any, ...]]]


def coerce_units(substrate: Substrate, nodes: Any) -> _Indices:
    """Canonical indices of a required group of units, given by index or label."""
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
    """Read two unit sets, which may be the same iterator."""
    first = coerce(left)
    return first, first if right is left else coerce(right)


def read_once(value: Any, seen: Seen, *, nested: bool = False) -> Any:
    """Share iterator contents within one request, even across argument roles."""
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
    """A reusable lazy search over the nonempty subsets of canonical units."""

    units: _Indices

    def __iter__(self) -> Iterator[_Indices]:
        from pyphi.utils import powerset

        return powerset(self.units, nonempty=True)

    @property
    def total(self) -> int:
        """Number of candidates, which can exceed the limit on len()."""
        return 2 ** len(self.units) - 1


def unit_groups(
    coerce: _Coerce, groups: Any, seen: Seen
) -> tuple[_Indices, ...] | NonemptySubsets | None:
    """Read explicit AC candidates. A bare label or index denotes a singleton."""
    if groups is None or isinstance(groups, NonemptySubsets):
        return groups
    from pyphi.labels import _is_sequence  # pyright: ignore[reportPrivateUsage]

    return tuple(
        coerce(read_once(group, seen) if _is_sequence(group) else (group,))
        for group in read_once(groups, seen, nested=True)
    )
