"""Exact minimum partition of a mechanism and purview with up to three targets.

*Targets* are the units at the later end of the connections between mechanism
and purview (the purview for effects, the mechanism for causes), and *sources*
those at the earlier end. :mod:`pyphi.formalism.iit4._mechanism_mip` uses this
module for 2 to 16 sources when there are too many partitions to tabulate.
Three targets are searched here only from ten sources up, and a single target
only for effects: a cause with one mechanism unit has a single partition, the
complete cut.

A partition is given by the set of sources that each target keeps, written as
a bitmask. Any two masks must be disjoint or equal, and all unused sources form
one part. The mechanism has to be split unless it is severed from the whole
purview. So for effects no mask may be full, and for causes the masks cannot
all equal the same nonempty mask. These rules give one tuple of masks per
valid partition.

At a trial value λ of normalized φ, each target contributes its own term to
φ − λK, the *reduced cost*, where K is the maximum possible φ over the
partition. Once the other masks are known, the last target can join an existing
block or keep a subset of the remaining sources. Finding the cheapest subset of
every set of sources takes O(s 2ˢ) steps for s sources. For three targets there
are at most 3ˢ + 2ˢ − 1 pairs of first masks to examine.

The two best partitions found bound the second-least normalized φ from above.
The search tightens this bound, then lists every partition at or below it, so
the list contains the minimum partition, its ties and its nearest rival.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.direction import Direction

from . import _kernels
from . import _separable_mip

MAX_SOURCES = 16
"""Largest number of sources in a subset search."""


def supports(direction: Direction, sources: int, targets: int) -> bool:
    """Whether a pair of these sizes has at least two partitions and fits the search."""
    return 2 <= sources <= MAX_SOURCES and (
        targets in (2, 3) or (targets == 1 and direction == Direction.EFFECT)
    )


# Group the disjoint pairs into batches of at most 3**8 pairs.
_BATCH_BITS = 8

type _Masks = NDArray[np.intp]
type _Costs = NDArray[np.float64]
type _PricedPrefix = tuple[float, int, int]


def _disjoint(n: int) -> tuple[_Masks, _Masks]:
    """All ordered disjoint mask pairs on n bits, including (0, 0)."""
    a = b = np.zeros(1, dtype=np.intp)
    for i in range(n):
        a = np.concatenate((a, a, a | (1 << i)))
        b = np.concatenate((b, b | (1 << i), b))
    return a, b


def _disjoint_prices(
    costs: _Costs, outside: _Costs, first: _Masks, second: _Masks
) -> _Costs:
    """Return the least cost of each pair of masks with the best third mask.

    The last target may join either block or use any remaining sources.
    """
    a, b, c = costs
    third = np.minimum(np.minimum(c[first], c[second]), outside[first | second])
    return a[first] + b[second] + third


def _prefixes(costs: _Costs, effect: bool, *, collect: bool) -> Iterator[_PricedPrefix]:
    """Yield the least completion cost and the first two masks of a triple.

    With ``collect``, every pair of masks that permits a nonpositive cost is
    kept. Otherwise only the two cheapest matter, to tighten the bound.
    """
    ceiling = 0.0 if collect else math.inf

    def select(prices: _Costs, a: _Masks, b: _Masks) -> Iterator[_PricedPrefix]:
        nonlocal ceiling
        if collect:
            rows = np.flatnonzero(prices <= 0)
            if len(rows) > _separable_mip.MAX_COLLECTED:
                raise _separable_mip.TooManyPartitions
        else:
            rows = np.argpartition(prices, 1)[:2]
            ceiling = min(ceiling, float(prices[rows[1]]))
        for row in rows:
            yield float(prices[row]), int(a[row]), int(b[row])

    size = costs.shape[1]
    # Reversing the mask order takes the complement. The last target can
    # always take any subset outside the blocks already assigned.
    outside = _kernels.subset_minima(costs[-1])[::-1]
    same = np.minimum(outside, costs[-1]) if effect else outside

    # A = B > 0. For causes C cannot join them. A = B = 0 occurs in
    # the disjoint pairs below, where C can keep any subset.
    masks = np.arange(1, size)
    prices = costs[0, 1:] + costs[1, 1:] + same[1:]
    yield from select(prices, masks, masks)

    # Group disjoint pairs by their high bits. Minimizing each target
    # separately over the low bits gives a lower bound on every completion.
    # Outside the union, leaving all low bits available is the cheapest.
    n = size.bit_length() - 1
    low = min(_BATCH_BITS, n)
    width = 1 << low
    left, right = _disjoint(low)
    x, y = _disjoint(n - low)
    lower = _disjoint_prices(
        costs.reshape(3, -1, width).min(axis=2), outside[::width], x, y
    )
    for row in np.argsort(lower):
        if lower[row] > ceiling:
            break
        first = left | (x[row] << low)
        second = right | (y[row] << low)
        prices = _disjoint_prices(costs, outside, first, second)
        yield from select(prices, first, second)


def _bounds(costs: _Costs, effect: bool) -> _Costs:
    """Return the least reduced cost for each first mask."""
    if len(costs) == 1:
        return costs[0]
    a, b = costs
    minima = _kernels.subset_minima(b)
    # Reversing the mask order takes the complement.
    return a + (np.minimum(minima[::-1], b) if effect else minima[::-1])


def _row(costs: _Costs, effect: bool, first: int, second: int = 0) -> _Costs:
    """Return the cost of each choice of the last mask, infinite if it is invalid."""
    valid = (np.arange(costs.shape[1]) & (first | second)) == 0
    price = costs[0, first]
    if len(costs) == 3:
        price = price + costs[1, second]
        if effect or first != second:
            valid[first] = valid[second] = True
    elif effect:
        valid[first] = True
    return np.where(valid, price + costs[-1], np.inf)


def _cheapest(costs: _Costs, effect: bool) -> _Masks:
    """Find two distinct partitions of least reduced cost, breaking ties arbitrarily."""
    if len(costs) == 3:
        best = heapq.nsmallest(2, _prefixes(costs, effect, collect=False))
        rows = np.array([(a, b) for _, a, b in best], dtype=np.intp)
        prices = np.stack([_row(costs, effect, a, b) for _, a, b in best])
    else:
        rows = np.argpartition(_bounds(costs, effect), 1)[:2]
        if len(costs) == 1:
            return rows[:, None]
        prices = np.stack([_row(costs, effect, int(row)) for row in rows])
    # Both cheapest cuts can be in the same row. Scan both rows.
    i, j = np.unravel_index(np.argpartition(prices.ravel(), 1)[:2], prices.shape)
    return np.column_stack((rows[i], j))


def _collect(costs: _Costs, effect: bool) -> list[tuple[int, ...]]:
    """List every partition whose reduced cost is zero or negative, up to the limit."""
    found: list[tuple[int, ...]] = []
    if len(costs) == 3:
        for _, a, b in _prefixes(costs, effect, collect=True):
            choices = np.flatnonzero(_row(costs, effect, a, b) <= 0)
            if len(found) + len(choices) > _separable_mip.MAX_COLLECTED:
                raise _separable_mip.TooManyPartitions
            found.extend((a, b, int(choice)) for choice in choices)
        return found
    rows = np.flatnonzero(_bounds(costs, effect) <= 0)
    if len(rows) > _separable_mip.MAX_COLLECTED:
        raise _separable_mip.TooManyPartitions
    if len(costs) == 1:
        return [(int(row),) for row in rows]
    for row in rows:
        first = int(row)
        seconds = np.flatnonzero(_row(costs, effect, first) <= 0)
        if len(found) + len(seconds) > _separable_mip.MAX_COLLECTED:
            raise _separable_mip.TooManyPartitions
        found.extend((first, int(second)) for second in seconds)
    return found


def _locate(
    direction: Direction, n_sources: int, masks: tuple[int, ...]
) -> tuple[tuple[object, ...], _separable_mip.PositionalPartition]:
    """Return a partition's place in the enumeration order, and its parts."""
    labels = [0] * n_sources
    for mask in masks:
        for unit in range(n_sources):
            if mask & (1 << unit):
                labels[unit] = mask
    key, blocks = combinatorics._set_partition_order(labels)
    index = {labels[block[0]]: slot for slot, block in enumerate(blocks, 1)}
    slots = tuple(index[mask] if mask else 0 for mask in masks)
    n_purview = len(masks) if direction == Direction.EFFECT else n_sources
    return _separable_mip.locate_partition(direction, n_purview, key, blocks, slots)


def _two_block_trial(costs: _Costs, direction: Direction) -> _Masks:
    """Find a low-cost partition that uses a block A, its complement or neither.

    Reversing the mask order takes the complement. For causes, all targets
    choosing A or all choosing its complement is invalid unless that choice is
    empty. At most one of the two can be strictly cheapest for every target; the
    least cost of moving one target away from it is then added.
    """
    other = np.minimum(costs[:, :1], costs[:, ::-1])
    least = np.minimum(costs, other)
    price = least.sum(axis=0)
    if direction == Direction.CAUSE:
        extra = (other - least).min(axis=0)
        price += np.maximum(extra, extra[::-1])
    first = int(price.argmin())
    blocks = np.array([0, first, costs.shape[1] - 1 - first], dtype=np.intp)
    slots = _separable_mip.optimal_slots(costs[:, blocks], direction)
    return blocks[slots][None, :]


def candidates(
    values: _kernels.MechanismFactors,
    direction: Direction,
    tolerance: float,
    *,
    cutoff_ratio: float | None = None,
) -> _separable_mip.Candidates | None:
    """Return every partition that may be the minimum partition or its nearest rival.

    Two valid partitions always bound the second-least normalized φ from above
    by the larger of their values. At that bound the two least reduced costs are
    both negative if a strictly better pair exists, so repeating this step tightens
    the bound. Stopping early only lengthens the final list.

    With a positive ``cutoff_ratio``, the search raises
    :class:`~pyphi.formalism.iit4._separable_mip.BelowCutoff` if a trial with two
    blocks of sources has a smaller normalized φ, which proves that the purview
    cannot win. Returns ``None`` if a product of probabilities may underflow or
    fewer than two partitions are found.
    """
    effect = direction == Direction.EFFECT
    offset, terms = values.log_costs()
    terms[0] += offset
    if effect:
        terms[:, -1] = np.inf
    weights = values.source_weights()
    if cutoff_ratio is not None and cutoff_ratio > 0:
        # A trial need not minimize the ratio. Only a verified legal cut
        # strictly below the conservative threshold can discard a purview.
        trial = _two_block_trial(terms - cutoff_ratio * weights, direction)
        signed = values.signed_phi(trial)
        if (
            signed is not None
            # numerics: exact — cutoff_ratio already has the tie padding removed.
            and values.signed_normalized_phi(signed, trial)[0] < cutoff_ratio
        ):
            raise _separable_mip.BelowCutoff
    costs = terms
    upper = math.inf
    for _ in range(64):
        pair = _cheapest(costs, effect)
        phi = values.signed_phi(pair)
        if phi is None:
            return None
        # numerics: exact — the larger positive-part score bounds the second minimum.
        better = max(0.0, float(values.signed_normalized_phi(phi, pair).max()))
        # numerics: exact — test progress of the bound before widening it for ties.
        if better >= upper:
            break
        upper = better
        if upper == 0:
            break
        costs = terms - upper * weights

    # Cover tolerance ties, the rounding window in nearest_rows, and
    # roundoff between log-products here and products in signed_phi.
    pad = max(4 * tolerance, 1e-12)
    threshold = upper * (1 + max(pad, 1e-9)) + pad
    found = _collect(terms - threshold * weights, effect)
    if len(found) < 2:
        return None
    located = sorted(
        ((*_locate(direction, values.n_sources, masks), masks) for masks in found),
        key=lambda item: item[0],
    )
    return _separable_mip.Candidates(
        shared=np.array([masks for _, _, masks in located], dtype=np.int64),
        partitions=tuple(partition for _, partition, _ in located),
        complete=True,
    )
