"""Exact minimum partition and margin for one or two targets.

Write A and B for the sources kept with the respective targets. Distinct
nonempty masks must be disjoint. All unused sources form one block. For
effects neither mask may be full, but A = B is allowed. For causes the
two targets form the mechanism, so A = B is forbidden unless both are
empty. These rules give one mask tuple per legal partition.

At a trial normalized score λ, each target contributes its own term to
φ − λ K, where K is the cut weight. For each A the least contribution
of a disjoint B is the minimum over subsets of the complement of A.
All those minima take O(s 2**s) work and O(2**s) space for s sources.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.direction import Direction

from . import _kernels
from . import _separable_mip

MAX_SOURCES = 16
"""Largest number of sources in a subset search."""


def supports(direction: Direction, sources: int, targets: int) -> bool:
    """Whether this pair has at least two cuts and fits the subset search."""
    return 2 <= sources <= MAX_SOURCES and (
        targets == 2 or (targets == 1 and direction == Direction.EFFECT)
    )


def _bounds(costs: NDArray[np.float64], effect: bool) -> NDArray[np.float64]:
    """Return the least reduced cost for each first mask."""
    if len(costs) == 1:
        return costs[0]
    a, b = costs
    minima = b.copy()
    width = 1
    while width < len(b):
        halves = minima.reshape(-1, 2, width)
        np.minimum(halves[:, 0], halves[:, 1], out=halves[:, 1])
        width *= 2
    # Reversing the mask order takes the complement.
    return a + (np.minimum(minima[::-1], b) if effect else minima[::-1])


def _row(costs: NDArray[np.float64], first: int, effect: bool) -> NDArray[np.float64]:
    """Return the reduced cost of every legal extension of one mask."""
    a, b = costs
    valid = (np.arange(len(b)) & first) == 0
    if effect:
        valid[first] = True
    return np.where(valid, a[first] + b, np.inf)


def _cheapest(costs: NDArray[np.float64], effect: bool) -> NDArray[np.intp]:
    """Find two distinct cuts of least reduced cost, breaking ties arbitrarily."""
    rows = np.argpartition(_bounds(costs, effect), 1)[:2]
    if len(costs) == 1:
        return rows[:, None]
    # The two cheapest cuts can share their first mask. Scan both rows.
    prices = np.stack([_row(costs, int(row), effect) for row in rows])
    i, j = np.unravel_index(np.argpartition(prices.ravel(), 1)[:2], prices.shape)
    return np.column_stack((rows[i], j))


def _collect(costs: NDArray[np.float64], effect: bool) -> list[tuple[int, ...]]:
    """Enumerate all cuts at or below the threshold, subject to the usual cap."""
    rows = np.flatnonzero(_bounds(costs, effect) <= 0)
    if len(rows) > _separable_mip.MAX_COLLECTED:
        raise _separable_mip.TooManyPartitions
    if len(costs) == 1:
        return [(int(row),) for row in rows]
    found: list[tuple[int, ...]] = []
    for row in rows:
        first = int(row)
        seconds = np.flatnonzero(_row(costs, first, effect) <= 0)
        if len(found) + len(seconds) > _separable_mip.MAX_COLLECTED:
            raise _separable_mip.TooManyPartitions
        found.extend((first, int(second)) for second in seconds)
    return found


def _locate(
    direction: Direction, n_sources: int, masks: tuple[int, ...]
) -> tuple[tuple[object, ...], _separable_mip.PositionalPartition]:
    """Recover the source blocks and their slots in the ordinary sweep."""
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


def candidates(
    values: _kernels.MechanismFactors, direction: Direction, tolerance: float
) -> _separable_mip.Candidates | None:
    """Bracket the second normalized score and keep all possible winners and rivals.

    Two feasible cuts always bound the second score above by the larger
    of their scores. At that bound the two least reduced costs are both
    negative if a strictly better pair exists. Repeating this step tightens
    the bound. Early termination only widens the final enumeration.
    """
    effect = direction == Direction.EFFECT
    terms = -values.selectivity * np.log2(values.factors)
    terms[0] += values.selectivity * math.log2(values.probability)
    if effect:
        terms[:, -1] = np.inf
    weights = values.source_weights()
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
