"""Exact minimum partition of a mechanism and purview with up to ten sources.

The number of partitions of a mechanism and purview grows too fast to
tabulate: six units over six have 1,444,149, eight over eight have
2,540,606,805. This module finds the same minimum partition, the same ties
and the same partition margin as an evaluation of all of them, by using the
structure of the quantity being minimized.
:mod:`pyphi.formalism.iit4._mechanism_mip` uses it when there are too many
partitions to tabulate, at most :data:`MAX_SOURCES` sources and at most
:data:`MAX_TARGETS` targets.

Call the units at the earlier end of the connections between mechanism and
purview the *sources* and those at the later end the *targets* (mechanism to
purview for effects, purview to mechanism for causes). By Albantakis et al.
(2023), Eq. 39, the partitioned probability is a product of one factor per
target, and a target's factor depends only on the set A of sources in its
part. So integrated information before the positive-part operator (Eqs. 41
and 44) is a sum over targets,

.. math::
    φ(θ) = c + \\sum_t a_t(A_t), \\qquad
    a_t(A) = π \\log_2 \\frac{f_t(U)}{f_t(A)}, \\qquad
    c = π \\log_2 \\frac{p}{\\prod_t f_t(U)},

where π is the selectivity, p the unpartitioned probability, U the set of
all sources and :math:`f_t` the factor of target t. The denominator in Eq. 43
is also a sum over targets, :math:`\\sum_t b(A_t)`, where b(A) is the
weight of the sources outside A (their number, if they are binary).

Fix a set partition of the sources. A partition of mechanism and purview
with those source parts assigns every target either to one of the blocks or
to no source at all, and φ and its maximum are sums of one term per target.
Minimizing a ratio of two such sums reduces, by Dinkelbach's method [1]_, to
minimizing :math:`\\sum_t [a_t(A_t) - λ b(A_t)]` for a sequence of values of
λ, which takes one minimum per target. That gives a lower bound on the
normalized φ of every partition built on each set partition of the sources,
for all set partitions at once.

The search uses the bounds only to discard: it enumerates, exactly, every
partition whose normalized φ lies below a threshold, visiting only the set
partitions whose bound admits one. The partitions found are then evaluated
from the factor tables exactly as they would be if all were tabulated, in the
order of :func:`pyphi.partition.all_joint_partitions`, so ties break as they do
in the general search.

References
----------
.. [1] Dinkelbach W. (1967). On nonlinear fractional programming.
   Management Science.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.cache.policy import _FunctoolsCacheAdapter
from pyphi.cache.registry import register as _register_cache
from pyphi.direction import Direction
from pyphi.partition import _k_partition_key

from . import _kernels

MAX_SOURCES = 10
"""Largest number of sources in the separable search.

Ten sources have 115,975 set partitions, each of which gets one bound
per Dinkelbach step.
"""

MAX_TARGETS = 16
"""Largest number of targets. Each adds one row to the factor table."""

_BATCH_ROWS = 4096
"""Maximum number of set partitions gathered together.

At ten sources and sixteen targets the largest batch of terms takes 5.5 MiB.
"""

MAX_COLLECTED = 4096
"""Largest number of partitions gathered below one threshold.

A search that would gather more raises :exc:`TooManyPartitions`. That happens
when thousands of partitions tie, as they do over a reducible pair when every
partition is to be evaluated.
"""

_WINDOW = 1e-9
"""Relative amount by which each threshold exceeds the value it brackets.

Bounds are sums of logarithms and exact values are logarithms of products;
the two agree to about 10⁻¹⁴, so a threshold this much wider never excludes
a partition that exact evaluation would include."""

PositionalPartition = tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
"""A partition as ``(mechanism part, purview part)`` pairs, in the order of
:func:`pyphi.partition.all_joint_partitions`. A unit is given by its position in
the mechanism or purview.
"""


type StopReview = Callable[[NDArray[np.float64], NDArray[np.integer]], None]
"""Recomputes signed φ in place, given each row's masks of retained sources."""


class TooManyPartitions(Exception):
    """Raised when a search finds too many partitions or exceeds its work limit."""


class BelowCutoff(Exception):
    """Raised when a valid partition has normalized φ strictly below a cutoff.

    The φ of the purview is then known to be too small to matter, and its minimum
    partition is not needed.
    """


# ---- set partitions ----


@dataclass(frozen=True)
class _SetPartitions:
    """The set partitions of n units, in the order PyPhi generates them.

    Attributes
    ----------
    blocks : tuple
        Per set partition, its blocks as generated.
    masks : numpy.ndarray
        Shape ``(partitions, n + 1)``. Column 0 is the empty set, followed
        by the blocks as bitmasks and padded with the sentinel ``2**n``.
    n_blocks : numpy.ndarray
        The number of blocks of each set partition.
    binary_weights : numpy.ndarray
        The number of binary sources outside each mask, zero for padding.
    two_masks : numpy.ndarray
        The three choices for every two-block set partition.
    """

    blocks: tuple[tuple[tuple[int, ...], ...], ...]
    masks: NDArray[np.intp]
    n_blocks: NDArray[np.intp]
    binary_weights: NDArray[np.float64]
    two_masks: NDArray[np.intp]


@functools.lru_cache(maxsize=16)
def _set_partitions(n: int) -> _SetPartitions:
    # Only 2**n distinct blocks occur across all Bell(n) partitions.
    pool: dict[tuple[int, ...], tuple[int, ...]] = {}

    def intern(block: tuple[int, ...]) -> tuple[int, ...]:
        return pool.setdefault(block, block)

    blocks = tuple(
        tuple(intern(tuple(block)) for block in partition)
        for partition in combinatorics.set_partitions(tuple(range(n)))
    )
    bitmask = {block: sum(1 << unit for unit in block) for block in pool}
    sentinel = 1 << n
    masks = np.full((len(blocks), n + 1), sentinel, dtype=np.intp)
    masks[:, 0] = 0
    for row, partition in enumerate(blocks):
        for column, block in enumerate(partition, start=1):
            masks[row, column] = bitmask[block]
    n_blocks = np.fromiter(map(len, blocks), dtype=np.intp, count=len(blocks))
    two_masks = np.ascontiguousarray(masks[n_blocks == 2, :3])
    weights = np.append(_kernels.binary_source_weights(n), 0.0)
    for arr in (masks, n_blocks, two_masks, weights):
        arr.setflags(write=False)
    return _SetPartitions(
        blocks=blocks,
        masks=masks,
        n_blocks=n_blocks,
        binary_weights=weights,
        two_masks=two_masks,
    )


_register_cache(
    _FunctoolsCacheAdapter("kernel.separable_set_partitions", _set_partitions)
)


@functools.lru_cache(maxsize=128)
def last_partition(n_mechanism: int, n_purview: int) -> PositionalPartition:
    """Return the last partition in :func:`pyphi.partition.all_joint_partitions`.

    At most one part of the mechanism can lack a purview. In the last partition
    as many mechanism units as this allows, counting backwards, are parts of their
    own, and the remaining units join the last part.

    The purview has as many parts as possible. The last division of the purview
    into k parts starts with k single units and puts all later units in the first
    part. These parts are arranged in descending order, followed by the empty ones.
    """
    if n_mechanism == 1:
        return (((0,), ()), ((), tuple(range(n_purview))))

    k = min(n_mechanism, n_purview + 1)
    first = n_mechanism - k
    mechanism: list[tuple[int, ...]] = [(i,) for i in range(first, n_mechanism - 1)]
    mechanism.extend([(*range(first), n_mechanism - 1), ()])
    r = min(n_purview, k + 1)
    purview: list[tuple[int, ...]] = [(i,) for i in range(r - 1, 0, -1)]
    purview.append((0, *range(r, n_purview)))
    purview.extend([()] * (k + 1 - r))
    return tuple(zip(mechanism, purview, strict=True))


# ---- the search ----


@dataclass(frozen=True)
class Candidates:
    """Partitions found by a search, in enumeration order.

    Attributes
    ----------
    shared : numpy.ndarray
        Shape ``(rows, targets)``: per partition and target, the sources in
        the target's part, as a bitmask.
    partitions : tuple[PositionalPartition, ...]
        The partitions.
    complete : bool
        ``False`` if the enumeration would stop before its last partition, at
        the first over which φ is zero or negative. The candidates then end
        with that partition.
    signed_phi : numpy.ndarray, optional
        φ before the positive-part operator, if it was already computed to
        decide where to stop.
    """

    shared: NDArray[np.int64]
    partitions: tuple[PositionalPartition, ...]
    complete: bool
    signed_phi: NDArray[np.float64] | None = None


def locate_partition(
    direction: Direction,
    n_purview: int,
    source_key: int | tuple[int, ...],
    source_blocks: tuple[tuple[int, ...], ...],
    slots: tuple[int, ...],
) -> tuple[tuple[object, ...], PositionalPartition]:
    """Return a partition's place in the enumeration order, and its parts.

    :func:`pyphi.partition.all_joint_partitions` loops over the set
    partitions of the mechanism; then over the number k of purview
    parts; then over the partitions of the purview into k parts; then
    over the distinct arrangements of those parts and the empty parts
    against the mechanism parts, in lexicographic order. The key
    returned orders partitions the same way.
    """
    mechanism_row: int | tuple[int, ...]
    if direction == Direction.EFFECT:
        mechanism_row = source_key
        mechanism_blocks = source_blocks
        members: dict[int, list[int]] = {}
        for target, slot in enumerate(slots):
            members.setdefault(slot, []).append(target)
        purview_parts = [
            tuple(members.get(column, ())) for column in range(1, len(source_blocks) + 1)
        ]
        purview_parts.append(tuple(members.get(0, ())))
    else:
        # Equal slots group mechanism units. Slot zero has no purview.
        mechanism_row, mechanism_blocks = combinatorics._set_partition_order(slots)
        purview_parts = []
        for block in mechanism_blocks:
            slot = slots[block[0]]
            purview_parts.append(source_blocks[slot - 1] if slot else ())
        # At most one purview block belongs to the empty mechanism.
        used = set(slots)
        unused = (b for i, b in enumerate(source_blocks, 1) if i not in used)
        purview_parts.append(next(unused, ()))
    arrangement = tuple(purview_parts)
    nonempty = tuple(sorted(part for part in arrangement if part))
    key = (
        mechanism_row,
        len(nonempty),
        _k_partition_key(nonempty, n_purview),
        arrangement,
    )
    return key, tuple(zip((*mechanism_blocks, ()), arrangement, strict=True))


def _independent_slots(
    terms: NDArray[np.float64], direction: Direction
) -> tuple[NDArray[np.intp], bool]:
    """Return each target's cheapest slot, and whether one of them must change.

    For causes the targets cannot all keep the same nonempty block.
    """
    slots = terms.argmin(axis=1)
    unsplit = (
        direction == Direction.CAUSE
        and int(slots[0]) != 0
        and bool(np.all(slots == slots[0]))
    )
    return slots, unsplit


def _change_costs(
    terms: NDArray[np.float64], slots: NDArray[np.intp]
) -> NDArray[np.float64]:
    """Extra cost of each single-target change, excluding the chosen slots."""
    rows = np.arange(len(slots))
    extra = terms - terms[rows, slots, None]
    extra[rows, slots] = np.inf
    return extra


def optimal_slots(terms: NDArray[np.float64], direction: Direction) -> NDArray[np.intp]:
    """Return the valid assignment of least reduced cost for fixed source blocks.

    A cause assignment that keeps all targets on one nonempty block leaves the
    mechanism whole, so at least one target must change. The slots chosen first are
    excluded before the cheapest change is found, because equal costs can have
    different numbers of severed connections.
    """
    slots, unsplit = _independent_slots(terms, direction)
    if unsplit:
        if len(slots) == 1:
            slots[0] = 0
        else:
            extra = _change_costs(terms, slots)
            target, slot = divmod(int(extra.argmin()), terms.shape[1])
            slots[target] = slot
    return slots


class Search:
    """Search the partitions of one mechanism and purview.

    Parameters
    ----------
    values : MechanismFactors
        The factors, selectivity and probability of the pair. Every factor
        must be positive.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    n_mechanism, n_purview : int
        The sizes of the mechanism and the purview.
    tolerance : float
        Allowance for rounding when partitions that may be minimal are
        collected.
    roundoff : float, optional
        Largest difference expected between φ computed from the tables and φ
        computed in the order of the general search.

    Notes
    -----
    A partition is held as a pair ``(row, slots)``: the row of a set
    partition of the sources, and for each target the column of
    ``_SetPartitions.masks`` it is assigned to, column 0 meaning no source.

    Not every such pair is a partition that
    :func:`pyphi.partition.all_joint_partitions` yields. It yields each
    induced set of severed connections once: blocks of sources with no
    target are all severed from everything, so it keeps at most one. And it
    requires the mechanism to be split unless the purview is severed from it
    entirely, which rules out, for effects, any target assigned to a block
    that is the whole mechanism, and for causes, every target assigned to
    one and the same block. :meth:`_is_valid` applies these rules; the
    bounds ignore the first, which only loosens them.
    """

    def __init__(
        self,
        values: _kernels.MechanismFactors,
        direction: Direction,
        n_mechanism: int,
        n_purview: int,
        tolerance: float,
        *,
        roundoff: float = _kernels._ROUNDING,
    ) -> None:
        self.values = values
        self.direction = direction
        self.n_mechanism = n_mechanism
        self.n_purview = n_purview
        # Widen candidate collection to allow for rounding in the log
        # sums. Refine ambiguous comparisons from the input probabilities.
        self.roundoff = max(roundoff, _kernels._ROUNDING)
        self._padding = 4 * max(tolerance, self.roundoff)
        self.n_targets = values.n_targets
        self.sources = _set_partitions(values.n_sources)

        self.offset, costs = values.log_costs()
        n_sub = 1 << values.n_sources
        neg_logs = np.empty((self.n_targets, n_sub + 1), dtype=np.float64)
        neg_logs[:, :-1] = costs
        neg_logs[:, -1] = np.inf
        # An unsplit mechanism is legal only in the complete cut. With a
        # single receiver, even its second-cheapest block can be nonempty.
        if direction == Direction.EFFECT:
            neg_logs[:, n_sub - 1] = np.inf
        elif self.n_targets == 1:
            neg_logs[:, 1:] = np.inf
        self._neg_logs = neg_logs
        self._source_weights = (
            self.sources.binary_weights
            if values.source_sizes is None
            else np.append(values.source_weights(), 0.0)
        )
        self._cert_ratio: float = math.inf
        self._cert_bounds: NDArray[np.float64] | None = None
        self.total_weight = float(self._source_weights[0]) * self.n_targets
        # Normalized φ of the partition that severs every connection.
        self.complete_ratio = (
            self.offset + float(neg_logs[:, 0].sum())
        ) / self.total_weight
        self.floor = 0.0

    # -- bounds --

    def _reduced(self, ratio: float) -> NDArray[np.float64]:
        """Compute φ − ratio · (maximum possible φ) terms once per target and mask."""
        return self._neg_logs - ratio * self._source_weights

    @staticmethod
    def _terms(
        costs: NDArray[np.float64], masks: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Gather one batch in (partition, target, choice) order."""
        # Gather all targets of a block together. Moving the choice axis last
        # keeps the targets contiguous for the sum of the per-target minima.
        return np.take(costs.T, masks.T, axis=0).transpose(1, 2, 0)

    def _block_bounds(self, costs: NDArray[np.float64]) -> NDArray[np.float64]:
        """Bound every source partition containing a given block.

        For each block A, a target either keeps A or keeps some subset
        of its complement. Allow independent choices of those subsets.
        For causes at least one target must choose outside A if A is
        nonempty. When A is empty that extra cost is zero.

        A single subset calculation covers all blocks, including the
        many occurrences of a small block across different partitions.
        """
        same = costs[:, :-1]
        other = _kernels.subset_minima(same)[:, ::-1]
        least = np.minimum(same, other)
        bound = least.sum(axis=0)
        if self.direction == Direction.CAUSE:
            bound += (other - least).min(axis=0)
        # Widen for both reductions, including cancellation. The empty
        # mask is always finite. Padding at the end never excludes a row.
        scale = max(abs(float(least.min())), abs(float(other.max())))
        bound -= 1e-11 * max(1.0, abs(self.offset), self.n_targets * scale)
        return np.append(bound, -np.inf)

    def _row_bounds(
        self, costs: NDArray[np.float64], masks: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Refine only rows whose blocks allow a nonpositive reduced cost."""
        if self.values.n_sources >= 8 and masks is self.sources.masks:
            # Every row admits the empty choice in the relaxation.
            if costs[:, 0].sum() <= -self.offset:
                return self._batch_bounds(costs, masks)
            by_block = self._block_bounds(costs)
            # Skip the scan if only the single full-block row could fail.
            if by_block[1:-2].max() <= -self.offset:
                return self._batch_bounds(costs, masks)
            bounds = by_block[masks[:, 1]]
            for column in masks[:, 2:].T:
                np.maximum(bounds, by_block[column], out=bounds)
            active = np.flatnonzero(bounds <= -self.offset)
            if len(active) * 2 < len(masks):
                bounds[active] = self._batch_bounds(costs, masks[active])
                return bounds
        return self._batch_bounds(costs, masks)

    def _batch_bounds(
        self, costs: NDArray[np.float64], masks: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Keep one bound per row and only one batch of terms at a time."""
        if len(masks) <= _BATCH_ROWS:
            return self._bounds(self._terms(costs, masks))
        bounds = np.empty(len(masks), dtype=np.float64)
        for start in range(0, len(masks), _BATCH_ROWS):
            batch = slice(start, start + _BATCH_ROWS)
            bounds[batch] = self._bounds(self._terms(costs, masks[batch]))
        return bounds

    def _bounds(self, reduced: NDArray[np.float64]) -> NDArray[np.float64]:
        """Least sum of one term per target, for every set partition.

        A lower bound on the sum over each valid partition. For causes the
        assignments of every target to one and the same block are left out:
        when each target's least term falls on the same block, the least sum
        over the other assignments moves one target to its second choice.
        """
        least = reduced.min(axis=2)
        total = least.sum(axis=1)
        if self.direction == Direction.CAUSE:
            # A common minimizer must also minimize the first target. If
            # another slot ties it at any target, the extra cost is zero.
            first = reduced[:, 0, :].argmin(axis=1)
            rows = np.arange(len(first))
            same = (reduced[rows, :, first] == least).all(axis=1)
            bad = np.flatnonzero(same & (first != 0))
            if bad.size:
                # Gather into a copy with a contiguous row of targets per block.
                alternatives = np.take(reduced.transpose(2, 0, 1), bad, axis=1)
                alternatives[first[bad], np.arange(len(bad))] = np.inf
                extra = alternatives.min(axis=0) - least[bad]
                total[bad] += extra.min(axis=1)
        return total

    def _dinkelbach_step(
        self,
        masks: NDArray[np.intp],
        ratio: float,
        targets: NDArray[np.intp],
    ) -> tuple[float | None, NDArray[np.float64]]:
        """Run one Dinkelbach iteration over the given masks at ``ratio``.

        Returns ``(improved_ratio, bounds)``. ``improved_ratio`` is ``None`` if
        no partition among these rows has a smaller ratio.
        """
        costs = self._reduced(ratio)
        bounds = self._row_bounds(costs, masks)
        row = int(bounds.argmin())
        if not self.offset + float(bounds[row]) < 0:
            return None, bounds
        slots = optimal_slots(costs[:, masks[row]], self.direction)
        selected = masks[row, slots]
        numerator = self.offset + float(self._neg_logs[targets, selected].sum())
        denominator = float(self._source_weights[selected].sum())
        improved = numerator / denominator
        if not improved < ratio:
            return None, bounds
        return improved, bounds

    def minimum_ratio(self, *, cutoff: float | None = None) -> float | None:
        """Return the least normalized φ before the positive-part operator.

        Dinkelbach's method on the bounds: for the current ratio λ, find the
        assignment that minimizes φ − λ · (maximum possible φ) and move λ to
        that assignment's own ratio, until no assignment lies below λ. The
        result is a lower bound on the normalized φ of every partition,
        attained by one of them. ``None`` if the iteration does not settle.

        The iteration starts with the partitions of the sources into two blocks
        and then considers all of them. It stops as soon as a valid partition
        has a ratio below ``cutoff``.
        """
        ratio = self.complete_ratio
        if cutoff is not None and ratio < cutoff:
            return ratio
        targets = np.arange(self.n_targets, dtype=np.intp)

        # Phase 1: exact 2-block Dinkelbach warm-start (valid upper bound on λ*).
        two_masks = self.sources.two_masks
        if len(two_masks):
            for _ in range(16):
                improved, _ = self._dinkelbach_step(two_masks, ratio, targets)
                if improved is None:
                    break
                ratio = improved
                if cutoff is not None and ratio < cutoff:
                    return ratio

        # Phase 2: full set-partition Dinkelbach from the warm-started ratio.
        for _ in range(64):
            improved, bounds = self._dinkelbach_step(self.sources.masks, ratio, targets)
            if improved is None:
                self._cert_ratio = ratio
                self._cert_bounds = bounds
                return ratio
            ratio = improved
            if cutoff is not None and ratio < cutoff:
                return ratio
        return None

    # -- enumeration below a threshold --

    def _is_valid(self, row: int, slots: tuple[int, ...]) -> bool:
        used = set(slots)
        used.discard(0)
        if int(self.sources.n_blocks[row]) - len(used) > 1:
            return False
        if self.direction == Direction.CAUSE:
            return not (len(used) == 1 and 0 not in slots)
        return True

    def collect(
        self, ratio: float, slack: float = 0.0
    ) -> list[tuple[int, tuple[int, ...]]]:
        """Return every partition with φ − ratio · (maximum possible φ) ≤ slack.

        With ``slack`` zero these are the partitions whose normalized φ,
        before the positive-part operator, is at most ``ratio``; with
        ``ratio`` zero, those whose φ is at most ``slack``.

        Raises
        ------
        TooManyPartitions
            If there are more than :data:`MAX_COLLECTED`.
        """
        limit = slack - self.offset
        found: list[tuple[int, tuple[int, ...]]] = []
        if self._cert_bounds is not None and ratio >= self._cert_ratio:
            # bound(r) >= bound(r_cert) - (r - r_cert) * total_weight for all rows.
            shift = (ratio - self._cert_ratio) * self.total_weight * (
                1.0 + 1e-9
            ) + 1e-12 * (1.0 + abs(limit) + abs(self.offset))
            active = np.flatnonzero(self._cert_bounds <= limit + shift)
        else:
            active = np.arange(len(self.sources.masks))
        costs = self._reduced(ratio)
        for start in range(0, len(active), _BATCH_ROWS):
            rows = active[start : start + _BATCH_ROWS]
            reduced = self._terms(costs, self.sources.masks[rows])
            possible = np.flatnonzero(self._bounds(reduced) <= limit)
            if len(possible) > 1:
                counts = self.sources.n_blocks[rows[possible]]
                possible = possible[self._can_assign(reduced[possible], counts, limit)]
            for pos in possible:
                self._descend(int(rows[pos]), reduced[pos], limit, found)
        return found

    @staticmethod
    def _can_assign(
        terms: NDArray[np.float64], n_blocks: NDArray[np.intp], limit: float
    ) -> NDArray[np.bool_]:
        """Reject rows where at least two blocks must go unused.

        For each block try giving it one target, letting every other target
        take its cheapest slot. The prefix and suffix sums follow the same
        order as the test in ``_descend``. Any assignment that passes there
        must pass here, since no assignment can lower the prefix sum.
        A block needs a possible target even if another block needs the
        same one. Column zero is the empty set and padding costs infinity.
        """
        least = terms.min(axis=2)
        before = np.zeros_like(least)
        after = np.zeros_like(least)
        before[:, 1:] = least[:, :-1].cumsum(axis=1)
        after[:, :-1] = least[:, :0:-1].cumsum(axis=1)[:, ::-1]
        cost = before[:, :, None] + terms[:, :, 1:]
        cost += after[:, :, None]
        usable = (cost <= limit).any(axis=1)
        return usable.sum(axis=1) + 1 >= n_blocks

    def _descend(
        self,
        row: int,
        terms: NDArray[np.float64],
        limit: float,
        found: list[tuple[int, tuple[int, ...]]],
    ) -> None:
        """Enumerate the valid assignments of one set partition under a limit.

        Depth-first over the targets, each trying its choices from the least
        term upward and stopping as soon as the sum so far plus the least
        terms of the remaining targets exceeds the limit.
        """
        n_targets = self.n_targets
        order = np.argsort(terms, axis=1)
        ascending = np.take_along_axis(terms, order, axis=1)
        remaining = np.concatenate([np.cumsum(ascending[::-1, 0])[::-1], [0.0]])
        choices = [
            list(zip(ascending[t].tolist(), order[t].tolist(), strict=True))
            for t in range(n_targets)
        ]
        rest = remaining.tolist()
        slots = [0] * n_targets

        def descend(target: int, total: float) -> None:
            if target == n_targets:
                assignment = tuple(slots)
                if self._is_valid(row, assignment):
                    if len(found) >= MAX_COLLECTED:
                        raise TooManyPartitions
                    found.append((row, assignment))
                return
            after = rest[target + 1]
            for term, slot in choices[target]:
                if total + term + after > limit:
                    break
                slots[target] = slot
                descend(target + 1, total + term)

        descend(0, 0.0)

    def _collect_rivals(self, threshold: float) -> list[tuple[int, tuple[int, ...]]]:
        """Collect the partitions up to a threshold, allowing for rounding."""
        found = self.collect(threshold)
        if len(found) >= 2 and self.roundoff > _kernels._ROUNDING:
            # Any two rows bound the second score. A large mean can move
            # a row past the probe boundary when evaluated in part order.
            return self.collect(threshold + 2 * self.roundoff)
        return found

    # -- PyPhi's order --

    def _locate(
        self, row: int, slots: tuple[int, ...]
    ) -> tuple[tuple[object, ...], PositionalPartition]:
        """Return the place and parts of the partition given by a row and slots."""
        return locate_partition(
            self.direction, self.n_purview, row, self.sources.blocks[row], slots
        )

    def _ordered(
        self, found: list[tuple[int, tuple[int, ...]]], *, complete: bool
    ) -> Candidates:
        # A pending purview can hold this search until a winner is chosen.
        # The runner-up search computes fresh bounds at its own threshold.
        self._cert_bounds = None
        located = sorted(
            (
                (*self._locate(row, slots), self.sources.masks[row, list(slots)])
                for row, slots in found
            ),
            key=lambda item: item[0],
        )
        return Candidates(
            shared=np.array(
                [shared for _, _, shared in located], dtype=np.int64
            ).reshape(len(located), self.n_targets),
            partitions=tuple(partition for _, partition, _ in located),
            complete=complete,
        )

    # -- what a sweep would select from --

    def candidates(
        self,
        *,
        shortcircuit: bool,
        cutoff_ratio: float | None = None,
        review_stop: StopReview | None = None,
    ) -> Candidates | None:
        """Return the partitions that can be, or tie with, the minimum partition.

        Parameters
        ----------
        shortcircuit : bool
            Whether to stop at the first nonpositive signed φ.
        cutoff_ratio : float, optional
            When given, raise :class:`BelowCutoff` as soon as a valid partition
            has normalized φ strictly below ``cutoff_ratio``.
        review_stop : callable, optional
            Recomputes φ over the partitions that might stop the search, where
            rounding could change its sign.

        Returns
        -------
        Candidates or None
            Every partition that could tie for the least normalized φ. If the
            general search would stop early, only partitions up to and
            including the one that stops it. ``None`` if the search cannot
            decide.

        Raises
        ------
        TooManyPartitions
            If more partitions qualify than the search gathers.
        BelowCutoff
            If ``cutoff_ratio`` is given and a valid partition lies strictly
            below it.
        """
        least = self.minimum_ratio(cutoff=cutoff_ratio)
        if least is None:
            return None
        if cutoff_ratio is not None and least < cutoff_ratio:
            raise BelowCutoff
        if shortcircuit and least <= self._padding:
            # Recover all rows whose sign could be affected by roundoff.
            # Multiplying by the maximum capacity bounds their raw loss.
            reach = self._padding * self.total_weight
            near_zero = self._ordered(self.collect(0.0, reach), complete=False)
            if len(near_zero.partitions):
                phi = self.values.signed_phi(near_zero.shared)
                if phi is None:
                    return None
                if review_stop is not None:
                    review_stop(phi, near_zero.shared)
                stop = _kernels.first_reducible(np.maximum(phi, 0.0))
                # A sweep that stops at the last partition is complete, and
                # is handled as one below.
                if stop is not None and near_zero.partitions[stop] != last_partition(
                    self.n_mechanism, self.n_purview
                ):
                    return Candidates(
                        shared=near_zero.shared[: stop + 1],
                        partitions=near_zero.partitions[: stop + 1],
                        complete=False,
                        signed_phi=phi[: stop + 1],
                    )
        self.floor = max(least, 0.0)
        threshold = self.floor * (1 + _WINDOW) + self._padding
        found = self._collect_rivals(threshold)
        if not found:
            return None
        return self._ordered(found, complete=True)

    def _next_step_hint(self, lower: float) -> float:
        """Choose how far above ``lower`` to look for the second-best normalized φ.

        In exact arithmetic a positive lower bound on every rival's
        reduced cost, divided by the largest maximum possible φ, bounds its gap
        above ``lower`` from below. The search looks twice that far, checks
        the whole interval and narrows it if it holds too many partitions.
        """
        costs = self._reduced(lower)
        bounds = self._row_bounds(costs, self.sources.masks)
        self._cert_ratio = lower
        self._cert_bounds = bounds
        best_row = int(bounds.argmin())
        terms = costs[:, self.sources.masks[best_row]]
        slots, unsplit = _independent_slots(terms, self.direction)
        # If the cheapest change is compulsory, any rival needs some
        # other change from the independent minima. It may change a
        # different target instead of paying for both changes.
        extra = _change_costs(terms, slots)
        rank = int(unsplit)
        change = np.partition(extra.ravel(), rank)[rank]
        rival = float(terms.min(axis=1).sum() + change)
        if len(bounds) >= 2:
            rival = min(rival, float(np.partition(bounds, 1)[1]))
        gap = self.offset + rival
        if not (math.isfinite(gap) and gap > 0.0):
            return 0.0
        return 2.0 * gap / self.total_weight

    def beyond(self) -> Candidates | None:
        """Return the partitions up to the second least normalized φ.

        For use when :meth:`candidates` found a single partition: the
        threshold rises from the least normalized φ in growing steps until
        it admits a second partition, so the result holds every partition up
        to that threshold, and among them the one nearest above the minimum
        partition.

        Returns
        -------
        Candidates or None
            The partitions, or ``None`` if no threshold admits between two
            and :data:`MAX_COLLECTED` of them.
        """
        lower = self.floor * (1 + _WINDOW) + self._padding
        step = max(
            max(self.floor, self.complete_ratio, 1e-9) * 1e-6,
            self._next_step_hint(lower),
        )
        upper = None
        for _ in range(200):
            threshold = lower + step if upper is None else (lower + upper) / 2
            if not math.isfinite(threshold):
                return None
            try:
                found = self._collect_rivals(threshold)
            except TooManyPartitions:
                # Too wide: look between the last threshold that admitted
                # only the minimum partition and this one.
                upper = threshold
                continue
            if len(found) >= 2:
                return self._ordered(found, complete=True)
            lower = threshold
            if upper is None:
                step *= 4
        return None
