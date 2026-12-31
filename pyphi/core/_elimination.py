# pyright: strict
"""Sums and maxima of products over many units, one unit at a time.

A product of tables over many units has too many joint states to list. If each table
depends on only a few units, the units can be eliminated sequentially: multiply the
tables that depend on a unit, sum over its states, and continue with the result as a
table over its neighbors. The maximum is found in the same way. How large the tables
become depends on the elimination order and on how densely the units are connected.

Because table entries can be very small, each table consists of two arrays: one of
values and one of binary exponents.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

type Table = tuple[NDArray[np.float64], NDArray[np.int64]]
"""Nonnegative numbers, as values and the powers of two by which they are multiplied.

The second array can also be a single scalar for the whole table (a 0-D array). This is
faster, provided no product of entries from different tables underflows or overflows a
float.
"""

type Factor = tuple[Table, tuple[int, ...]]
"""A table and the units that its axes represent."""

MAX_TABLE_ENTRIES = 2**24
"""The largest number of entries in a table (128 MiB of floats)."""

_FEW_ENTRIES = 2**18
"""With no more entries than this, searching for a better order takes longer than it
saves."""

_LOWEST = -(2**40)
"""An exponent that is below all others."""


# ---- the order of the units ----


class Order(NamedTuple):
    """An order in which to eliminate units.

    Attributes
    ----------
    units : tuple of int
        The units in order.
    entries : int
        The total number of entries across all tables.
    """

    units: tuple[int, ...]
    entries: int


def elimination_order(
    scopes: Sequence[Sequence[int]],
    sizes: Mapping[int, int],
    max_entries: int = MAX_TABLE_ENTRIES,
    keep: Collection[int] = (),
) -> Order | None:
    """Return an order that keeps every table small enough.

    Parameters
    ----------
    scopes : sequence of sequence of int
        The units that each factor depends on.
    sizes : Mapping[int, int]
        The number of states of each unit.
    max_entries : int, optional
        The largest number of entries in a table.
    keep : collection of int, optional
        Units that are not eliminated.

    Returns
    -------
    Order or None
        ``None`` if no such order was found, although one may still exist.

    Notes
    -----
    Finding the optimal order is NP-hard. Three heuristics are tried. The first selects
    the unit with the smallest resulting table, and the second selects the unit that
    connects the fewest states of previously unconnected units. The third proceeds from
    the outer ends of the network toward the kept units, which works best on a grid
    where each unit receives inputs from its four nearest neighbors. If the first
    heuristic produces only small tables, the others are skipped; otherwise, the order
    with the fewest total entries is returned.
    """
    neighbors: dict[int, set[int]] = {}
    for scope in scopes:
        for unit in scope:
            neighbors.setdefault(unit, set()).update(scope)

    orders: list[Order] = []
    for rule in ("table", "links", "distance"):
        order = _order(neighbors, sizes, max_entries, keep, rule)
        if order is not None:
            if rule == "table" and order.entries <= _FEW_ENTRIES:
                return order
            orders.append(order)
    return min(orders, key=lambda order: order.entries, default=None)


def _distances(
    neighbors: Mapping[int, set[int]], keep: Collection[int]
) -> dict[int, float]:
    """Return how far each unit is from the kept units along the network.

    The units are arranged in a linear order in which neighbors lie close together
    (Cuthill & McKee, 1969). If no units are kept, distance is measured from the first
    unit in the order.
    """

    def degree(unit: int) -> tuple[int, int]:
        return len(neighbors[unit]), unit

    row: dict[int, int] = {}
    for start in sorted(neighbors, key=degree):
        if start in row:
            continue
        found = {start}
        component = [start]
        for unit in component:  # which gets longer on the way
            new = sorted(neighbors[unit] - found, key=degree)
            found.update(new)
            component += new
        for unit in component:
            row[unit] = len(row)
    kept = [row[unit] for unit in keep if unit in row]
    middle = sum(kept) / len(kept) if kept else 0
    return {unit: abs(place - middle) for unit, place in row.items()}


def _order(
    neighbors: Mapping[int, set[int]],
    sizes: Mapping[int, int],
    max_entries: int,
    keep: Collection[int],
    rule: str,
) -> Order | None:
    """Return an order from one heuristic, if its tables are small enough."""
    left = {unit: set(scope) for unit, scope in neighbors.items()}
    distances = _distances(neighbors, keep) if rule == "distance" else {}

    def entries(unit: int) -> int:
        return math.prod(sizes[other] for other in left[unit])

    def rank(unit: int) -> tuple[float, ...]:
        """Return the priority key for eliminating a unit; smaller values come first."""
        if rule == "distance":
            return -distances[unit], unit
        if rule == "table":
            return entries(unit), unit
        # Weigh the connections that eliminating the unit makes between its neighbors.
        scope = left[unit]
        connected = sum(
            sizes[a] * sum(sizes[b] for b in scope - left[a]) for a in scope - {unit}
        )
        return connected, entries(unit), unit

    ranks = {unit: rank(unit) for unit in left if unit not in keep}
    order: list[int] = []
    total = 0
    while ranks:
        unit = min(ranks, key=ranks.__getitem__)
        size = entries(unit)
        if size > max_entries:
            return None
        total += size
        order.append(unit)
        del ranks[unit]
        scope = left.pop(unit) - {unit}
        for other in scope:
            left[other] = (left[other] | scope) - {unit}
        # The second rule also depends on how the neighbors are connected.
        changed = scope.union(*(left[u] for u in scope)) if rule == "links" else scope
        ranks.update({other: rank(other) for other in changed if other in ranks})
    return Order(tuple(order), total)


# ---- products over the units ----


def _aligned[T: np.generic](
    array: NDArray[T], axes: tuple[int, ...], scope: tuple[int, ...]
) -> NDArray[T]:
    """Return an array with one axis for each unit of a scope, in that order."""
    if not array.ndim:
        return array
    order = sorted(range(len(axes)), key=lambda axis: scope.index(axes[axis]))
    sizes = dict(zip(axes, array.shape, strict=True))
    return array.transpose(order).reshape([sizes.get(unit, 1) for unit in scope])


def _product(factors: Iterable[Factor], scope: tuple[int, ...]) -> Table:
    """Return the product of some tables as one table over a scope."""
    values, exponents = np.ones(()), np.zeros((), dtype=np.int64)
    # Multiplying the small tables first saves work.
    for table, axes in sorted(factors, key=lambda factor: factor[0][0].size):
        values = values * _aligned(table[0], axes, scope)
        exponents = exponents + _aligned(table[1], axes, scope)
    return values, exponents


def _comparable(table: Table) -> Table:
    """Write the numbers along the first axis with the same exponent.

    Those that are too small in comparison with the largest become 0.
    """
    values, exponents = table
    if not exponents.ndim:
        return table
    largest = np.where(values > 0, exponents, _LOWEST).max(axis=0)
    # ``ldexp`` is much faster with 32-bit exponents.
    shifts = np.clip(exponents - largest, -1100, 0).astype(np.int32)
    with np.errstate(under="ignore"):
        return np.ldexp(values, shifts), largest


def _normalized(values: NDArray[np.float64], exponents: NDArray[np.int64]) -> Table:
    """Return a table with values below one, unless it has a single exponent."""
    if not exponents.ndim:
        return values, exponents
    mantissas, carry = np.frexp(values)
    return mantissas, exponents + carry


def _take_out(
    unit: int, factors: list[Factor], place: Mapping[int, int]
) -> tuple[Table, tuple[int, ...]]:
    """Remove the tables that depend on a unit from a list and multiply them.

    The product has one axis per unit in the returned scope, in elimination order, so
    sums and maxima always act along the first axis and large tables share their
    trailing axes. NumPy is much faster with both.
    """
    touched = [factor for factor in factors if unit in factor[1]]
    factors[:] = [factor for factor in factors if unit not in factor[1]]
    together = {other for _, axes in touched for other in axes}
    scope = tuple(sorted(together, key=place.__getitem__))
    return _comparable(_product(touched, scope)), scope


def _log_product(numbers: Iterable[Table]) -> float:
    """Return the natural logarithm of the product of tables without axes."""
    logs: list[float] = []
    for value, exponent in numbers:
        logs.append(math.log(value) if value > 0 else -math.inf)
        logs.append(float(exponent) * math.log(2))
    return math.fsum(logs)


def _log_quotient(log_product: float, log_total: float) -> float:
    """Return the logarithm of a product divided by its sum over all states.

    If the product is zero in every state, so is the quotient.
    """
    return log_product - log_total if log_total > -math.inf else -math.inf


def log_sum(factors: Sequence[Factor], units: Sequence[int]) -> float:
    """Return the natural logarithm of a product, summed over all joint states.

    Parameters
    ----------
    factors : sequence of Factor
        The tables that are multiplied. Every unit occurs in at least one of them.
    units : sequence of int
        The units in the order in which to eliminate them.
    """
    left = list(factors)
    place = {unit: i for i, unit in enumerate(units)}
    for unit in units:
        (values, exponents), scope = _take_out(unit, left, place)
        left.append((_normalized(values.sum(axis=0), exponents), scope[1:]))
    return _log_product(number for number, _ in left)


def log_probability(
    factors: Sequence[Factor], units: Sequence[int], state: Mapping[int, int]
) -> float:
    """Return the logarithm of a product at one joint state, divided by its sum.

    It is negative infinity if the sum is zero.

    Parameters
    ----------
    factors, units
        As for :func:`log_sum`.
    state : Mapping[int, int]
        The state of each unit.
    """
    entries: list[Table] = []
    for (values, exponents), axes in factors:
        cell = tuple(state[unit] for unit in axes)
        entries.append((values[cell], exponents[cell] if exponents.ndim else exponents))
    return _log_quotient(_log_product(entries), log_sum(factors, units))


class MostProbable(NamedTuple):
    """The joint state for which a product is largest.

    Attributes
    ----------
    state : dict[int, int]
        The state of each unit.
    log_probability : float
        The natural logarithm of its probability, which is the product divided by its
        sum over all joint states. It is negative infinity if the sum is zero.
    second_log_probability : float
        The same for the second most probable state. The two can be equal.
    log_sum : float
        The natural logarithm of the sum.
    """

    state: dict[int, int]
    log_probability: float
    second_log_probability: float
    log_sum: float


def most_probable(factors: Sequence[Factor], units: Sequence[int]) -> MostProbable:
    """Return the joint state for which a product is largest.

    Parameters
    ----------
    factors, units
        As for :func:`log_sum`.
    """
    left = list(factors)
    place = {unit: i for i, unit in enumerate(units)}
    # The second largest product over the units eliminated so far, by the largest.
    ratios: list[tuple[NDArray[np.float64], tuple[int, ...]]] = []
    choices: list[tuple[tuple[int, ...], NDArray[np.intp]]] = []
    for unit in units:
        (values, exponents), scope = _take_out(unit, left, place)
        ratio = np.zeros(())
        for table, axes in ratios:
            if unit in axes:
                ratio = np.maximum(ratio, _aligned(table, axes, scope))
        largest, second = values[0], (ratio * values).max(axis=0)
        for other in values[1:]:
            second = np.maximum(second, np.minimum(largest, other))
            largest = np.maximum(largest, other)
        choices.append((scope, values.argmax(axis=0)))
        left.append((_normalized(largest, exponents), scope[1:]))
        ratios = [(table, axes) for table, axes in ratios if unit not in axes]
        ratios.append((second / np.where(largest > 0, largest, 1), scope[1:]))

    state: dict[int, int] = {}
    for (unit, *others), choice in reversed(choices):
        state[unit] = int(choice[tuple(state[other] for other in others)])
    total = log_sum(factors, units)
    first = _log_quotient(_log_product(number for number, _ in left), total)
    ratio = max(float(table) for table, _ in ratios)
    second = first + math.log(ratio) if ratio else -math.inf
    return MostProbable(state, first, second, total)
