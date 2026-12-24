# pyright: strict
"""Search over source blocks, letting each target take its cheapest block.

A legal partition gives each target one mask of sources. Different masks
are disjoint, so the nonempty masks are blocks of a partition of some of
the sources. Once these blocks are fixed the targets no longer interact.
Each one independently keeps a block or nothing, whichever costs least.

It therefore suffices to branch on the blocks. Take the sources in order.
The lowest undecided source is either retained by no target or belongs to
a new block of undecided sources. A state holds the undecided sources R
and the least cost v of each target over the blocks so far. The cheapest
completion costs at least the sum over targets of the smaller of v and
the least cost of any mask inside R. Subset minima give the latter for
every R at once.

This bound keeps targets from combining incompatible masks with blocks
already chosen. The bound in :mod:`pyphi.formalism.iit4._mask_mip` treats
every target separately, which is loose when targets have overlapping
inputs and each prefers a different mask.

There are at most as many block choices as partitions of s + 1 items,
independent of the number of targets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from . import _kernels
from . import _separable_mip

MAX_NODES = 1 << 26
"""Maximum partial choices, including target assignments, across restarts."""

_MAX_OPEN = 1 << 18
"""Cap the total number of waiting states, independent of the node budget."""

_PAIRS = 1 << 18
"""Partial choices priced together."""

_STATES = 4096
"""Partial choices extended together. Smaller groups are explored first."""

type _Row = tuple[int, ...]
type _Costs = NDArray[np.float64]
type _Masks = NDArray[np.intp]


@dataclass(slots=True)
class Budget:
    """Count the work of one search, including attempts to improve its ceiling."""

    visited: int = 0

    def charge(self, count: int) -> None:
        """Decline the entire collection if any choices cannot be priced."""
        self.visited += count
        if self.visited > MAX_NODES:
            raise _separable_mip.TooManyPartitions


def collect(
    costs: _Costs,
    cause: bool,
    ceiling: float,
    limit: int,
    *,
    budget: Budget | None = None,
) -> tuple[set[_Row], bool]:
    """Find the legal rows whose total cost is at most a ceiling.

    Returns
    -------
    tuple[set[tuple[int, ...]], bool]
        The rows, and whether they are all of them. The search stops once
        it holds more than ``limit`` rows.

    Raises
    ------
    TooManyPartitions
        If the search exceeds its work or storage budget.
    """
    size = costs.shape[1]
    sources = size.bit_length() - 1
    masks = np.arange(size, dtype=np.intp)
    priced = costs.copy()
    if not cause:
        priced[:, -1] = np.inf
    inside = _kernels.subset_minima(priced).T
    priced = priced.T
    lowest = masks & -masks
    found: set[_Row] = set()
    if budget is None:
        budget = Budget()
    pending = 1
    stack: list[tuple[int, _Masks, _Costs, _Masks]] = [
        (
            0,
            np.array([size - 1], dtype=np.intp),
            priced[:1].copy(),
            np.zeros((1, 0), dtype=np.intp),
        )
    ]
    while stack:
        level, rest, least, chosen = stack.pop()
        pending -= len(rest)
        if level == sources:
            for blocks in chosen:
                if not _assign(costs, cause, ceiling, limit, blocks, found, budget):
                    return found, False
            continue
        bit = 1 << level
        # A mask of zero leaves this source out of every block.
        options = np.concatenate(([0], masks[lowest == bit]))
        kept: list[tuple[_Masks, _Costs, _Masks]] = []
        absent = (rest & bit) == 0
        if absent.any():
            none = np.zeros((int(absent.sum()), 1), dtype=np.intp)
            pending += len(none)
            kept.append((rest[absent], least[absent], np.hstack((chosen[absent], none))))
            rest, least, chosen = rest[~absent], least[~absent], chosen[~absent]
        step = max(1, _PAIRS // len(options))
        for start in range(0, len(rest), step):
            part = slice(start, start + step)
            i, j = np.nonzero((options & ~rest[part, None]) == 0)
            budget.charge(len(i))
            block = options[j]
            left = rest[part][i] & ~(block | bit)
            price = priced[block]
            price[block == 0] = np.inf
            new = np.minimum(least[part][i], price)
            bound = np.minimum(new, inside[left])
            total = bound.sum(axis=1)
            # A new block must be able to serve some target. Otherwise
            # leaving its sources out reaches the same rows.
            total += np.where(block == 0, 0.0, (price - bound).min(axis=1))
            keep = total <= ceiling
            if keep.any():
                pending += int(keep.sum())
                if pending > _MAX_OPEN:
                    raise _separable_mip.TooManyPartitions
                kept.append(
                    (
                        left[keep],
                        new[keep],
                        np.column_stack((chosen[part][i[keep]], block[keep])),
                    )
                )
        if not kept:
            continue
        rest, least, chosen = (
            np.concatenate(items) for items in zip(*kept, strict=True)
        )
        order = np.argsort(np.minimum(least, inside[rest]).sum(axis=1), kind="stable")
        for start in reversed(range(0, len(order), _STATES)):
            group = order[start : start + _STATES]
            stack.append((level + 1, rest[group], least[group], chosen[group]))
    return found, True


def _assign(
    costs: _Costs,
    cause: bool,
    ceiling: float,
    limit: int,
    blocks: _Masks,
    found: set[_Row],
    budget: Budget,
) -> bool:
    """Add each row within the ceiling that uses all blocks and no others."""
    used = [int(block) for block in blocks if block]
    if len(used) > len(costs):
        return True
    options = [0, *used]
    prices = costs[:, options]
    count = len(costs)
    after = np.append(np.cumsum(prices.min(axis=1)[::-1])[::-1], 0.0).tolist()
    ranked = [sorted(zip(row, options, strict=True)) for row in prices.tolist()]
    row = [0] * count

    def descend(target: int, spent: float) -> bool:
        budget.charge(1)
        if target == count:
            kinds = set(row)
            if len(kinds - {0}) == len(used) and (
                not cause or len(kinds) > 1 or row[0] == 0
            ):
                found.add(tuple(row))
            return len(found) <= limit
        for price, block in ranked[target]:
            if spent + price + after[target + 1] > ceiling:
                break
            row[target] = block
            if not descend(target + 1, spent + price):
                return False
        return True

    return descend(0, 0.0)
