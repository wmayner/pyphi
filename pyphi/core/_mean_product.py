# pyright: strict
"""The average of a product of probabilities over the states of their common inputs.

The unconstrained effect repertoire (Albantakis et al. 2023, Eq. 31) is such an
average: that of the product of the purview units' transition probabilities, over all
states of the mechanism. A list of all these states would double in length with each
unit. It is not needed, because each purview unit depends only on its own inputs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

type _Matrix = NDArray[np.float64]

# A product of up to this many entries is formed at once.
_SMALL_PRODUCT = 2**13

# The largest intermediate table (64 MiB of floats).
_MAX_TABLE = 2**23

# The cost of one entry of an intermediate table. The unit is one multiplication
# within a matrix product, which is much faster.
_ENTRY_COST = 16

# A cost of about 50 ms, from which it pays to compare several orders.
_HIGH_COST = _ENTRY_COST * 2**24

# A cost of several minutes, for example that of 21 units that all depend on each other.
MAX_COST = 2**42


class _Table(NamedTuple):
    """One unit's transition probabilities.

    Attributes
    ----------
    array : numpy.ndarray
        One axis per input, and a last axis for the unit's own state.
    inputs : tuple of int
        The input corresponding to each axis.
    position : int
        The unit's position in the result.
    """

    array: NDArray[np.float64]
    inputs: tuple[int, ...]
    position: int

    @property
    def states(self) -> int:
        """The unit's number of states."""
        return self.array.shape[-1]


type _Halves = tuple[Sequence[_Table], Sequence[_Table]]


def mean_product(
    tables: Sequence[tuple[NDArray[np.float64], tuple[int, ...]]],
) -> NDArray[np.float64]:
    """Return the average of the product of some units' tables over all input states.

    Parameters
    ----------
    tables : sequence of tuple
        For each unit, an array and the inputs that its axes represent. The last axis
        corresponds to the unit's own state and has no input.

    Returns
    -------
    numpy.ndarray
        One axis per unit, in the given order.

    Raises
    ------
    ValueError
        If this would take more than :data:`MAX_COST` multiplications.

    Notes
    -----
    The units are divided into two halves. Within each half, the tables are multiplied
    sequentially, and an input is averaged over as soon as no remaining table in either
    half depends on it. A matrix product then multiplies the halves and sums over the
    states of their shared inputs. If an intermediate table would be too large, some of
    these inputs are fixed to each of their states in turn.
    """
    named = [_Table(array, inputs, k) for k, (array, inputs) in enumerate(tables)]
    shape = [table.states for table in named]
    sizes = {
        p: size
        for array, inputs in tables
        for p, size in zip(inputs, array.shape, strict=False)
    }
    entries = math.prod(shape) * math.prod(sizes.values())
    if entries <= _SMALL_PRODUCT or len(tables) == 1 or not sizes:
        return _directly(named)
    halves, held, cost = _plan(named, sizes)
    if cost > MAX_COST:
        raise ValueError(
            f"unconstrained forward effect repertoire over mechanism "
            f"{tuple(sorted(sizes))} is infeasible at this size: it needs about "
            f"{cost:,} multiplications (limit {MAX_COST:,})"
        )
    order = [table.position for half in halves for table in reversed(half)]
    result = _average(halves, held).reshape([shape[k] for k in order])
    return np.ascontiguousarray(result.transpose(np.argsort(order)))


def multiplications(
    inputs: Sequence[tuple[int, ...]], states: Sequence[int], sizes: Mapping[int, int]
) -> int:
    """Return the approximate number of multiplications :func:`mean_product` requires.

    Parameters
    ----------
    inputs : sequence of tuple of int
        For each unit, the inputs in its table.
    states : sequence of int
        For each unit, its number of states.
    sizes : mapping of int to int
        The number of states of each input.
    """
    if len(inputs) < 2:
        return math.prod(states) * math.prod(sizes.values())
    # The plan doesn't depend on the probabilities.
    tables = [
        _Table(np.empty((*(0 for _ in own), k)), own, position)
        for position, (own, k) in enumerate(zip(inputs, states, strict=True))
    ]
    return _plan(tables, sizes)[2]


def _plan(
    tables: Sequence[_Table], sizes: Mapping[int, int]
) -> tuple[_Halves, list[int], int]:
    """Return the two halves, the inputs to hold fixed, and the multiplications."""
    halves = _divide(tables, sizes)
    held: list[int] = []
    left = dict(sizes)
    cost, largest = _cost(halves, left)
    while largest > _MAX_TABLE and len(held) < len(sizes):
        uses = [p for table in tables for p in table.inputs if p not in held]
        common = [p for p in _common(halves) if p not in held]
        held.append(max(common or sorted(set(uses)), key=uses.count))
        left[held[-1]] = 1
        cost, largest = _cost(halves, left)
    return halves, held, cost * math.prod(sizes[p] for p in held)


def _directly(tables: Sequence[_Table]) -> NDArray[np.float64]:
    """Multiply all tables, then average over one input at a time, in ascending order."""
    inputs = sorted({p for table in tables for p in table.inputs})
    product: Any = None
    for k, (array, own, _) in enumerate(tables):
        # Later units have no axis yet, so each product is as small as possible.
        sizes = dict(zip(own, array.shape, strict=False))
        shape = [sizes.get(p, 1) for p in inputs] + [1] * k + [array.shape[-1]]
        aligned = array.reshape(shape)
        product = aligned if product is None else product[..., None] * aligned
    for _ in inputs:
        product = product.mean(axis=0)
    return product


def _common(halves: _Halves) -> list[int]:
    """Return the inputs of both halves."""
    left, right = ({p for table in half for p in table.inputs} for half in halves)
    return sorted(left & right)


def _divide(tables: Sequence[_Table], sizes: Mapping[int, int]) -> _Halves:
    """Divide the tables into two halves, each in multiplication order.

    Each successive table is the one that introduces the fewest new inputs. If the cost
    is high, every table is tried as the starting point and the halves may differ in
    length.
    """

    def order(first: _Table) -> list[_Table]:
        chosen, inputs = [first], set(first.inputs)
        rest = [table for table in tables if table is not first]
        while rest:
            new = [len(set(table.inputs) - inputs) for table in rest]
            chosen.append(rest.pop(new.index(min(new))))
            inputs.update(chosen[-1].inputs)
        return chosen

    n = len(tables)
    least = max(1, n // 3)
    simple = order(min(tables, key=lambda table: len(table.inputs)))
    halves = simple[: n // 2], simple[n // 2 :]
    if _cost(halves, sizes)[0] < _HIGH_COST:
        return halves
    options = [
        (ordered[:cut], ordered[cut:])
        for ordered in map(order, tables)
        for cut in range(least, n - least + 1)
    ]
    return min(options, key=lambda halves: _cost(halves, sizes)[0])


def _needed(half: Sequence[_Table], common: Sequence[int]) -> list[set[int]]:
    """Return inputs that are still needed after each table in a half is multiplied."""
    needed = set(common)
    result = [needed]
    for table in reversed(half[1:]):
        needed = needed | set(table.inputs)
        result.append(needed)
    return result[::-1]


def _cost(halves: _Halves, sizes: Mapping[int, int]) -> tuple[int, int]:
    """Return the cost of a division and the number of entries in the largest table."""
    common = _common(halves)
    entries = largest = 0
    states = 1
    for half in halves:
        rows, inputs = 1, set[int]()
        for table, needed in zip(half, _needed(half, common), strict=True):
            rows *= table.states
            inputs.update(table.inputs)
            size = rows * math.prod(sizes[p] for p in inputs)
            entries += size
            largest = max(largest, size)
            inputs &= needed
        states *= rows
    return (
        _ENTRY_COST * entries + states * math.prod(sizes[p] for p in common),
        largest,
    )


def _average(halves: _Halves, held: Sequence[int]) -> _Matrix:
    """Return the average with the first half as rows and the second as columns.

    The inputs in ``held`` are fixed to each of their states in turn.
    """
    if held:
        first, *rest = held
        states = next(
            table.array.shape[table.inputs.index(first)]
            for half in halves
            for table in half
            if first in table.inputs
        )
        total: Any = 0
        for state in range(states):
            left, right = ([_hold(t, first, state) for t in half] for half in halves)
            total = total + _average((left, right), rest)
        return total / states
    common = _common(halves)
    left, right = (_multiply(half, common) for half in halves)
    # Add up partial sums instead of all rows at once, for a small rounding error.
    rows = max(64, math.isqrt(len(left)))
    total = left[:rows].T @ right[:rows]
    for k in range(rows, len(left), rows):
        total += left[k : k + rows].T @ right[k : k + rows]
    return total / len(left)


def _hold(table: _Table, unit: int, state: int) -> _Table:
    """Return a table with one of its inputs fixed to a given state."""
    if unit not in table.inputs:
        return table
    array = np.asarray(table.array.take(state, axis=table.inputs.index(unit)))
    inputs = tuple(p for p in table.inputs if p != unit)
    return _Table(array, inputs, table.position)


def _multiply(half: Sequence[_Table], common: Sequence[int]) -> _Matrix:
    """Return the product of a half's tables, averaged over its own inputs.

    The rows are the joint states of the inputs that the other half needs, in the order
    of ``common``. The columns are those of the units, with the last unit first.
    """
    sizes = {
        p: size
        for table in half
        for p, size in zip(table.inputs, table.array.shape, strict=False)
    }

    def count(inputs: Sequence[int]) -> int:
        return math.prod(sizes[p] for p in inputs)

    # With the units' states last, NumPy's innermost loop is over more and more of them.
    product = np.ones((1, 1))
    active: list[int] = []
    for (array, own, _), needed in zip(half, _needed(half, common), strict=True):
        now = [p for p in own if p not in active] + active
        order = sorted(range(len(own)), key=lambda axis: now.index(own[axis]))
        laid = array.transpose([*order, len(own)])
        laid = laid.reshape([*(sizes[p] if p in own else 1 for p in now), -1])
        laid = np.broadcast_to(laid, [*(sizes[p] for p in now), laid.shape[-1]])
        laid = laid.reshape(-1, count(active), laid.shape[-1], 1)
        product = (product[:, None, :] * laid).reshape(count(now), -1)
        for p in [p for p in now if p not in needed]:
            before = count(now[: now.index(p)])
            now.remove(p)
            product = product.reshape(before, sizes[p], -1).mean(axis=1)
            product = product.reshape(count(now), -1)
        active = now
    product = product.reshape([*(sizes[p] for p in active), -1])
    product = product.transpose([*(active.index(p) for p in common), len(active)])
    return np.ascontiguousarray(product).reshape(count(common), -1)
