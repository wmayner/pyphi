"""Exact search for the minimum partition of a large mechanism and purview.

The number of partitions of a mechanism and purview grows too fast to
tabulate: six units over six have 1,444,149, eight over eight have
2,540,606,805. This module finds the same minimum partition, the same ties
and the same partition margin as a sweep over all of them, from the
structure of the quantity being minimized.

Call the units at the earlier end of the connections between mechanism and
purview the *sources* and those at the later end the *targets* (mechanism to
purview for effects, purview to mechanism for causes). By Albantakis et al.
(2023), Eq. 39, the partitioned probability is a product of one factor per
target, and a target's factor depends only on the set A of sources in its
part. So integrated information before the positive-part operator (Eqs. 41
and 44) is a sum over targets,

.. math::
    φ(θ) = c + \\sum_t a_t(A_t), \\qquad
    a_t(A) = -π \\log_2 f_t(A), \\qquad c = π \\log_2 p,

with π the selectivity, p the unpartitioned probability and
:math:`f_t` the factor of target t. The maximum possible φ, by which Eq. 43
normalizes, is a sum over targets as well: :math:`\\sum_t b(A_t)`, with
b(A) the weight of the sources outside A.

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
from the factor tables exactly as the tabulated search evaluates its rows,
and ordered as :func:`pyphi.partition.all_joint_partitions` yields them, so
ties break as they do in a sweep.

References
----------
.. [1] Dinkelbach W. (1967). On nonlinear fractional programming.
   Management Science.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from more_itertools import distinct_permutations
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.direction import Direction
from pyphi.partition import k_partitions

from . import _kernels

MAX_UNITS = 9
"""Largest mechanism or purview that is searched.

Nine units have 21,147 set partitions, each of which gets one bound per
Dinkelbach step."""

MAX_COLLECTED = 4096
"""Largest number of partitions gathered below one threshold.

A search that would gather more is abandoned in favour of the general one.
That happens when thousands of partitions tie, as they do over a reducible
pair when every partition is to be evaluated."""

_WINDOW = 1e-9
"""Relative amount by which each threshold exceeds the value it brackets.

Bounds are sums of logarithms and exact values are logarithms of products;
the two agree to about 10⁻¹⁴, so a threshold this much wider never excludes
a partition that exact evaluation would include."""

PositionalPartition = tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
"""A partition as ``(mechanism part, purview part)`` pairs, in the order of
:func:`pyphi.partition.all_joint_partitions`, units named by position."""


class TooManyPartitions(Exception):
    """More partitions lie below a threshold than the search gathers."""


class BelowCutoff(Exception):
    """An exact valid partition already puts normalized φ strictly below cutoff."""


# ---- set partitions ----


@dataclass(frozen=True)
class _SetPartitions:
    """The set partitions of n units, in the order PyPhi generates them.

    Attributes
    ----------
    blocks : tuple
        Per set partition, its blocks as generated.
    masks : numpy.ndarray
        Shape ``(partitions, n + 1)``. Column 0 is the empty set; columns 1
        onward are the blocks as bitmasks, in the order generated.
    present : numpy.ndarray
        Which entries of ``masks`` exist.
    n_blocks : numpy.ndarray
        The number of blocks of each set partition.
    index : dict
        The position of each set partition, keyed by its set of blocks.
    masks_cause, masks_effect : numpy.ndarray
        Direction-specific gather indices into a ``(targets, 2**n + 1)`` table
        whose final sentinel column holds ``+inf`` for disallowed slots.
    binary_weights_cause, binary_weights_effect : numpy.ndarray
        Cached ``(partitions, 1, n + 1)`` binary source-weight denominators
        broadcastable across any number of targets.
    two_masks : numpy.ndarray
        Shape ``(2**(n - 1) - 1, 3)`` bitmasks of every 2-block set partition
        (identical for cause and effect).
    two_binary_weights : numpy.ndarray
        Cached ``(2**(n - 1) - 1, 1, 3)`` binary denominators for 2-block rows.
    """

    blocks: tuple[tuple[tuple[int, ...], ...], ...]
    masks: NDArray[np.int64]
    present: NDArray[np.bool_]
    n_blocks: NDArray[np.int64]
    index: dict[frozenset[frozenset[int]], int]
    masks_cause: NDArray[np.intp]
    masks_effect: NDArray[np.intp]
    binary_weights_cause: NDArray[np.float64]
    binary_weights_effect: NDArray[np.float64]
    two_masks: NDArray[np.intp]
    two_binary_weights: NDArray[np.float64]


@functools.lru_cache(maxsize=16)
def _set_partitions(n: int) -> _SetPartitions:
    blocks = tuple(
        tuple(tuple(block) for block in partition)
        for partition in combinatorics.set_partitions(tuple(range(n)))
    )
    masks = np.zeros((len(blocks), n + 1), dtype=np.int64)
    present = np.zeros((len(blocks), n + 1), dtype=bool)
    present[:, 0] = True
    for row, partition in enumerate(blocks):
        for column, block in enumerate(partition, start=1):
            masks[row, column] = sum(1 << unit for unit in block)
            present[row, column] = True
    n_blocks = present.sum(axis=1) - 1
    sentinel = 1 << n
    present_eff = present.copy()
    # For effects, a block that is the whole mechanism takes no purview unit.
    present_eff[n_blocks == 1, 1] = False
    masks_cause = np.where(present, masks, sentinel).astype(np.intp)
    masks_effect = np.where(present_eff, masks, sentinel).astype(np.intp)

    # Precompute binary source weights (n - popcount(mask)) once per n.
    bit_counts = np.zeros(sentinel, dtype=np.int64)
    for bit in range(n):
        bit_counts += (np.arange(sentinel) >> bit) & 1
    weights = (n - bit_counts).astype(np.float64)
    binary_weights_cause = np.where(present, weights[masks], 0.0)[:, None, :]
    binary_weights_effect = np.where(present_eff, weights[masks], 0.0)[:, None, :]
    two_rows = np.flatnonzero(n_blocks == 2)
    two_masks = (
        np.ascontiguousarray(masks[two_rows, :3], dtype=np.intp)
        if len(two_rows)
        else np.empty((0, 3), dtype=np.intp)
    )
    two_binary_weights = (
        np.ascontiguousarray(binary_weights_cause[two_rows, :, :3])
        if len(two_rows)
        else np.empty((0, 1, 3), dtype=np.float64)
    )
    for arr in (
        masks,
        present,
        n_blocks,
        masks_cause,
        masks_effect,
        binary_weights_cause,
        binary_weights_effect,
        two_masks,
        two_binary_weights,
    ):
        arr.setflags(write=False)
    return _SetPartitions(
        blocks=blocks,
        masks=masks,
        present=present,
        n_blocks=n_blocks,
        index={
            frozenset(frozenset(block) for block in partition): row
            for row, partition in enumerate(blocks)
        },
        masks_cause=masks_cause,
        masks_effect=masks_effect,
        binary_weights_cause=binary_weights_cause,
        binary_weights_effect=binary_weights_effect,
        two_masks=two_masks,
        two_binary_weights=two_binary_weights,
    )


@functools.lru_cache(maxsize=128)
def _k_partition_index(n: int, k: int) -> dict[frozenset[frozenset[int]], int]:
    """Position of each partition of n units into k parts, as PyPhi yields them."""
    return {
        frozenset(frozenset(part) for part in partition): index
        for index, partition in enumerate(k_partitions(tuple(range(n)), k))
    }


@functools.lru_cache(maxsize=128)
def last_partition(n_mechanism: int, n_purview: int) -> PositionalPartition:
    """Return the last partition that PyPhi yields for a pair of these sizes.

    A sweep that stops at this partition has evaluated every partition.

    Notes
    -----
    Runs the loops of :func:`pyphi.partition.all_joint_partitions` backward
    and returns the first partition that passes its two filters: the
    mechanism is split unless the purview is severed from it entirely, and
    at most one mechanism part has an empty purview part.
    """
    mechanism = tuple(range(n_mechanism))
    purview = tuple(range(n_purview))
    for blocks in reversed(_set_partitions(n_mechanism).blocks):
        slots = (*blocks, ())
        for k in range(min(n_purview, len(slots)), 0, -1):
            for purview_partition in reversed(list(k_partitions(purview, k))):
                parts = [tuple(part) for part in purview_partition]
                parts.extend([()] * (len(slots) - k))
                # Arrangements in descending order: ascending in the
                # negated rank of each part.
                by_rank = sorted(set(parts))
                descending = distinct_permutations(
                    -by_rank.index(part) for part in parts
                )
                for arrangement in descending:
                    candidate = tuple(
                        zip(slots, (by_rank[-rank] for rank in arrangement), strict=True)
                    )
                    whole = candidate[0][0] == mechanism and candidate[0][1]
                    alone = sum(1 for m, z in candidate if m and not z)
                    if not whole and alone <= 1:
                        return candidate
    msg = "a mechanism and purview always have a partition"
    raise AssertionError(msg)


# ---- the search ----


@dataclass(frozen=True)
class Candidates:
    """Partitions found by a search, in PyPhi's enumeration order.

    Attributes
    ----------
    shared : numpy.ndarray
        Shape ``(rows, targets)``: per partition and target, the sources in
        the target's part, as a bitmask.
    partitions : tuple[PositionalPartition, ...]
        The partitions.
    complete : bool
        Whether the candidates stand for a sweep of every partition. False
        when they are the partitions a sweep would have evaluated before
        stopping at the first with φ = 0, the last being that one.
    """

    shared: NDArray[np.int64]
    partitions: tuple[PositionalPartition, ...]
    complete: bool


class Search:
    """The search over the partitions of one mechanism and purview.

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
        The tolerance within which two values of φ are equal.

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
    ) -> None:
        self.values = values
        self.direction = direction
        self.n_mechanism = n_mechanism
        self.n_purview = n_purview
        self.tolerance = tolerance
        self.n_targets = values.n_targets
        self.sources = _set_partitions(values.n_sources)

        self.offset = values.selectivity * math.log2(values.probability)
        n_sub = 1 << values.n_sources
        neg_logs = np.empty((self.n_targets, n_sub + 1), dtype=np.float64)
        neg_logs[:, :-1] = -values.selectivity * np.log2(values.factors)
        neg_logs[:, -1] = np.inf
        self._neg_logs = neg_logs
        self._source_weights: NDArray[np.float64] | None = (
            None if values.source_sizes is None else values.source_weights()
        )
        self._full_numerator: NDArray[np.float64] | None = None
        self._full_denominator: NDArray[np.float64] | None = None
        self._cert_ratio: float = math.inf
        self._cert_bounds: NDArray[np.float64] | None = None
        if self._source_weights is None:
            self.total_weight = float(values.n_sources * self.n_targets)
        else:
            self.total_weight = float(self._source_weights[0]) * self.n_targets
        # Normalized φ of the partition that severs every connection.
        self.complete_ratio = (
            self.offset + float(neg_logs[:, 0].sum())
        ) / self.total_weight
        self.floor = 0.0

    def _ensure_full(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lazily build the full ``(B, T, C)`` numerator and denominator arrays."""
        if self._full_numerator is None or self._full_denominator is None:
            idx_masks = (
                self.sources.masks_effect
                if self.direction == Direction.EFFECT
                else self.sources.masks_cause
            )
            self._full_numerator = np.ascontiguousarray(
                self._neg_logs[:, idx_masks].transpose(1, 0, 2)
            )
            if self._source_weights is None:
                self._full_denominator = (
                    self.sources.binary_weights_effect
                    if self.direction == Direction.EFFECT
                    else self.sources.binary_weights_cause
                )
            else:
                n_sub = 1 << self.values.n_sources
                present_dir = idx_masks != n_sub
                self._full_denominator = np.where(
                    present_dir, self._source_weights[self.sources.masks], 0.0
                )[:, None, :]
        return self._full_numerator, self._full_denominator

    # -- bounds --

    def _reduced(self, ratio: float) -> NDArray[np.float64]:
        """Each target's term of φ − ratio · (maximum possible φ), per choice."""
        num, den = self._ensure_full()
        return num - ratio * den

    def _bounds(self, reduced: NDArray[np.float64]) -> NDArray[np.float64]:
        """Least sum of one term per target, for every set partition.

        A lower bound on the sum over each valid partition. For causes the
        assignments of every target to one and the same block are left out:
        when each target's least term falls on the same block, the least sum
        over the other assignments moves one target to its second choice.
        """
        if self.direction == Direction.EFFECT:
            return reduced.min(axis=2).sum(axis=1)
        choice = reduced.argmin(axis=2)
        n_rows, n_targets, n_cols = reduced.shape
        flat_idx = np.arange(n_rows * n_targets, dtype=np.intp) * n_cols + choice.ravel()
        least = reduced.ravel()[flat_idx].reshape(n_rows, n_targets)
        total = least.sum(axis=1)
        same_block = (choice == choice[:, :1]).all(axis=1) & (choice[:, 0] != 0)
        if same_block.any():
            bad = np.flatnonzero(same_block)
            if n_cols == 3:
                c = choice[bad, 0]
                alt = np.minimum(reduced[bad, :, 0], reduced[bad, :, 3 - c])
                total[bad] += (alt - least[bad]).min(axis=1)
            else:
                two_least = np.partition(reduced[bad], 1, axis=2)[:, :, :2]
                total[bad] += (two_least[:, :, 1] - two_least[:, :, 0]).min(axis=1)
        return total

    def _least_assignment(self, reduced: NDArray[np.float64], row: int) -> list[int]:
        """The assignment that attains the bound of one set partition."""
        terms = reduced[row]
        slots = [int(slot) for slot in terms.argmin(axis=1)]
        if (
            self.direction == Direction.CAUSE
            and slots[0] != 0
            and all(slot == slots[0] for slot in slots)
        ):
            order = np.argsort(terms, axis=1)
            detour = terms[np.arange(self.n_targets), order[:, 1]] - terms.min(axis=1)
            target = int(detour.argmin())
            slots[target] = int(order[target, 1])
        return slots

    def _dinkelbach_step(
        self,
        num: NDArray[np.float64],
        den: NDArray[np.float64],
        ratio: float,
        targets: NDArray[np.intp],
    ) -> tuple[float | None, NDArray[np.float64]]:
        """Run one Dinkelbach iteration on ``(num, den)`` at ``ratio``.

        Returns ``(improved_ratio, bounds)``, with ``improved_ratio is None``
        when ``ratio`` already certifies optimality over these rows.
        """
        reduced = num - ratio * den
        bounds = self._bounds(reduced)
        row = int(bounds.argmin())
        if not self.offset + float(bounds[row]) < 0:
            return None, bounds
        slots = self._least_assignment(reduced, row)
        numerator = self.offset + float(num[row, targets, slots].sum())
        denominator = float(den[row, 0, slots].sum())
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

        Warm-starts over the 2-block set partitions (3 columns, ``2**(S-1)-1``
        rows) before constructing the full set-partition tensor, and stops as
        soon as a valid partition certifies ``ratio < cutoff``.
        """
        ratio = self.complete_ratio
        if cutoff is not None and ratio < cutoff:
            return ratio
        targets = np.arange(self.n_targets, dtype=np.intp)

        # Phase 1: exact 2-block Dinkelbach warm-start (valid upper bound on λ*).
        two_masks = self.sources.two_masks
        if len(two_masks):
            num2 = np.ascontiguousarray(self._neg_logs[:, two_masks].transpose(1, 0, 2))
            den2 = (
                self.sources.two_binary_weights
                if self._source_weights is None
                else self._source_weights[two_masks][:, None, :]
            )
            for _ in range(16):
                improved, _ = self._dinkelbach_step(num2, den2, ratio, targets)
                if improved is None:
                    break
                ratio = improved
                if cutoff is not None and ratio < cutoff:
                    return ratio

        # Phase 2: full set-partition Dinkelbach from the warm-started ratio.
        num, den = self._ensure_full()
        for _ in range(64):
            improved, bounds = self._dinkelbach_step(num, den, ratio, targets)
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
        num, den = self._ensure_full()
        limit = slack - self.offset
        found: list[tuple[int, tuple[int, ...]]] = []
        if self._cert_bounds is not None and ratio >= self._cert_ratio:
            # bound(r) >= bound(r_cert) - (r - r_cert) * total_weight for all rows.
            shift = (ratio - self._cert_ratio) * self.total_weight * (
                1.0 + 1e-9
            ) + 1e-12 * (1.0 + abs(limit) + abs(self.offset))
            active = np.flatnonzero(self._cert_bounds <= limit + shift)
            if not len(active):
                return found
            reduced = num[active] - ratio * den[active]
            for pos in np.flatnonzero(self._bounds(reduced) <= limit):
                self._descend(int(active[pos]), reduced[pos], limit, found)
            return found
        reduced = num - ratio * den
        for row in np.flatnonzero(self._bounds(reduced) <= limit):
            self._descend(int(row), reduced[row], limit, found)
        return found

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

    # -- PyPhi's order --

    def _locate(
        self, row: int, slots: tuple[int, ...]
    ) -> tuple[tuple[object, ...], PositionalPartition]:
        """Return a partition's place in PyPhi's enumeration, and its parts.

        :func:`pyphi.partition.all_joint_partitions` loops over the set
        partitions of the mechanism; then over the number k of purview
        parts; then over the partitions of the purview into k parts; then
        over the distinct arrangements of those parts and the empty parts
        against the mechanism parts, in lexicographic order. The key
        returned orders partitions the same way.
        """
        source_blocks = self.sources.blocks[row]
        members: dict[int, list[int]] = {}
        for target, slot in enumerate(slots):
            members.setdefault(slot, []).append(target)
        if self.direction == Direction.EFFECT:
            mechanism_row = row
            mechanism_blocks = source_blocks
            purview_parts = [
                tuple(members.get(column, ()))
                for column in range(1, len(source_blocks) + 1)
            ]
            purview_parts.append(tuple(members.get(0, ())))
        else:
            # Mechanism units that share a purview block form a mechanism
            # part; those assigned to no purview unit form one more; a
            # purview block no mechanism unit is assigned to goes to the
            # empty mechanism part.
            purview_of = {
                frozenset(units): source_blocks[slot - 1] if slot else ()
                for slot, units in members.items()
            }
            mechanism = _set_partitions(self.n_mechanism)
            mechanism_row = mechanism.index[frozenset(purview_of)]
            mechanism_blocks = mechanism.blocks[mechanism_row]
            purview_parts = [purview_of[frozenset(block)] for block in mechanism_blocks]
            unused = [
                block
                for column, block in enumerate(source_blocks, start=1)
                if column not in members
            ]
            purview_parts.append(unused[0] if unused else ())
        arrangement = tuple(purview_parts)
        nonempty = frozenset(frozenset(part) for part in arrangement if part)
        key = (
            mechanism_row,
            len(nonempty),
            _k_partition_index(self.n_purview, len(nonempty))[nonempty],
            arrangement,
        )
        return key, tuple(zip((*mechanism_blocks, ()), arrangement, strict=True))

    def _ordered(
        self, found: list[tuple[int, tuple[int, ...]]], *, complete: bool
    ) -> Candidates:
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
        self, *, shortcircuit: bool, cutoff_ratio: float | None = None
    ) -> Candidates | None:
        """Return the partitions that can be, or tie with, the minimum partition.

        Parameters
        ----------
        shortcircuit : bool
            Whether a sweep stops at the first partition with φ = 0.
        cutoff_ratio : float, optional
            When given, abort and raise :class:`BelowCutoff` as soon as a valid
            partition certifies normalized φ strictly below ``cutoff_ratio``.

        Returns
        -------
        Candidates or None
            If a sweep would stop early: every partition, up to and
            including the first with φ = 0, whose φ is small enough to tie
            with it. Otherwise: every partition whose normalized φ is within
            tolerance of the least. In both cases a partition left out
            cannot tie with the minimum partition on normalized φ. ``None``
            if the search cannot decide.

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
        if shortcircuit and least <= 4 * self.tolerance:
            # A partition whose normalized φ ties with zero has φ at most the
            # tolerance times its maximum possible φ, up to rounding.
            reach = 4 * self.tolerance * self.total_weight
            near_zero = self._ordered(self.collect(0.0, reach), complete=False)
            if len(near_zero.partitions):
                phi = self.values.signed_phi(near_zero.shared)
                if phi is None:
                    return None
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
                    )
        self.floor = max(least, 0.0)
        threshold = self.floor * (1 + _WINDOW) + 4 * self.tolerance
        found = self.collect(threshold)
        if not found:
            return None
        return self._ordered(found, complete=True)

    def _next_step_hint(self, lower: float) -> float:
        """Estimate the gap from ``lower`` to the second-best normalized φ.

        Computes the least reduced cost ``φ - lower * K`` across every
        assignment other than the unique optimum at ``lower`` (both other set
        partitions and single-target detours inside the winning set partition),
        then divides by ``total_weight`` — a sound lower bound on the gap.
        """
        reduced = self._reduced(lower)
        bounds = self._bounds(reduced)
        best_row = int(bounds.argmin())
        if len(bounds) >= 2:
            two = np.partition(bounds, 1)[:2]
            other_row_gap = self.offset + float(two[1])
        else:
            other_row_gap = math.inf
        terms = reduced[best_row]
        if terms.shape[1] >= 2:
            two_t = np.partition(terms, 1, axis=1)[:, :2]
            detour = float((two_t[:, 1] - two_t[:, 0]).min())
            same_row_gap = self.offset + float(bounds[best_row]) + detour
        else:
            same_row_gap = math.inf
        gap = min(other_row_gap, same_row_gap)
        if not (math.isfinite(gap) and gap > 0.0):
            return 0.0
        # Dividing by total_weight is a certified lower bound on the ratio gap;
        # probing at 2x crosses the dead zone in one shot while falling back to
        # binary search if TooManyPartitions is raised.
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
        lower = self.floor * (1 + _WINDOW) + 4 * self.tolerance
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
                found = self.collect(threshold)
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
