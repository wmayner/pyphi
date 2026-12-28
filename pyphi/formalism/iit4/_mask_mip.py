# pyright: strict
"""Exact minimum partition of a large mechanism and purview of binary units.

:mod:`pyphi.formalism.iit4._mechanism_mip` uses this module for binary pairs
with 11 to 16 sources and 4 to 16 targets, whose sources have too many set
partitions for :mod:`pyphi.formalism.iit4._separable_mip`. *Sources* are the
units at the earlier end of the connections (the mechanism for effects, the
purview for causes) and *targets* those at the later end.

For a fixed state each target keeps one set of sources, written as a bitmask
and possibly empty. Different masks must be disjoint. On the effect side no
mask can be full. On the cause side the targets cannot all keep the same
nonempty mask. These conditions suffice: the targets with the same mask form a
part with those sources, and all unused sources form a single remaining part.

The normalized φ of any two valid partitions bounds the second-least value from
above. This bound times the number of severed connections is subtracted from
each target's contribution to φ. The total is then at most zero for every
partition at or below the bound, up to an allowance for ties and rounding.
Letting each target take its cheapest mask independently bounds the total from
below, and the difference is the budget for departing from those masks. The
search lists all compatible choices within that budget and puts them in the
order of :func:`pyphi.partition.all_joint_partitions`. The bounds only discard
partitions; the usual product and tie rules evaluate the rest.

If there are too many choices, the search first tests whether a whole family of
partitions has φ = 0 (:mod:`pyphi.formalism.iit4._product_bounds`), then
branches on blocks of sources (:mod:`pyphi.formalism.iit4._block_mip`), and
finally compares the partitions after removing what their costs have in common
(:func:`pyphi.formalism.iit4._product_bounds.centered_costs`). If its limits are
still exceeded it raises
:exc:`~pyphi.formalism.iit4._separable_mip.TooManyPartitions`, and
:mod:`pyphi.formalism.iit4._lagrangian_mip` takes over. The worst case is still
exhaustive.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from itertools import combinations
from itertools import islice

import numpy as np
from numpy.typing import NDArray

from pyphi.direction import Direction
from pyphi.partition import _joint_assignments  # pyright: ignore[reportPrivateUsage]

from . import _block_mip
from . import _few_targets_mip
from . import _kernels
from . import _partition_scores
from . import _product_bounds
from . import _separable_mip

_MAX_VISITS = 65_536
_MAX_PREFIX_PAIRS = 4_194_304
_CAUSE_PROBE_ROWS = 64
type _Row = tuple[int, ...]
type _Costs = NDArray[np.float64]
type _Masks = NDArray[np.intp]
type _Batch = tuple[
    NDArray[np.int64], tuple[_separable_mip.PositionalPartition, ...], bool
]


def supports(sources: int, targets: int) -> bool:
    """Whether a pair has 11 to 16 sources and 4 to 16 targets."""
    return (
        _separable_mip.MAX_SOURCES < sources <= _few_targets_mip.MAX_SOURCES
        and 4 <= targets <= _separable_mip.MAX_TARGETS
    )


def _compatible(row: _Row, cause: bool) -> bool:
    """Whether masks that are not full are equal or disjoint and split the mechanism."""
    used = set(row)
    if cause and len(used) == 1 and 0 not in used:
        return False
    occupied = 0
    for mask in used:
        if occupied & mask:
            return False
        occupied |= mask
    return True


def _choices(
    costs: _Costs, ceiling: float, masks: _Masks | None = None
) -> Iterator[_Row]:
    """List equal or disjoint masks whose total cost is at most ``ceiling``."""
    least = costs.min(axis=1)
    budget = ceiling - math.fsum(least)
    if budget < 0:
        return
    choices: list[list[tuple[float, int]]] = []
    size = 0
    for row, value in zip(costs, least, strict=True):
        extra = row - value
        active = np.flatnonzero(extra <= budget)
        if not len(active):
            return
        size += len(active)
        if size > _MAX_VISITS:
            raise _separable_mip.TooManyPartitions
        active = active[np.argsort(extra[active], kind="stable")]
        indices = active if masks is None else masks[active]
        choices.append(list(zip(extra[active].tolist(), indices.tolist(), strict=True)))

    # Fix the most constrained targets first. A choice must be a block
    # already used, the empty mask, or disjoint from every used block.
    order = sorted(range(len(choices)), key=lambda t: len(choices[t]))
    result = [0] * len(choices)
    visited = 0
    used: set[int] = set()

    def descend(level: int, left: float, occupied: int) -> Iterator[_Row]:
        nonlocal visited
        if level == len(order):
            yield tuple(result)
            return
        target = order[level]
        for delta, mask in choices[target]:
            if delta > left:
                break
            visited += 1
            if visited > _MAX_VISITS:
                raise _separable_mip.TooManyPartitions
            result[target] = mask
            if not mask or mask in used:
                yield from descend(level + 1, left - delta, occupied)
            elif not mask & occupied:
                used.add(mask)
                yield from descend(level + 1, left - delta, occupied | mask)
                used.remove(mask)

    yield from descend(0, budget, 0)


def _prefix(terms: _Costs, ceiling: float, cause: bool) -> Iterator[_Row]:
    """List early partitions whose φ may be small enough to stop the search.

    The complete cut comes first in the enumeration, followed by the partitions
    that divide the mechanism into unit 0 and all remaining units. For effects each
    target keeps one of these two blocks or neither. For causes the two blocks keep
    disjoint sets of purview units.
    """
    count, size = terms.shape
    yield (0,) * count
    if not cause:
        masks = np.array([0, 1, size - 2], dtype=np.intp)
        yield from _choices(terms[:, masks], ceiling, masks)
        return
    first = terms[0]
    rest = terms[1:].sum(axis=0)
    bound = first + _kernels.subset_minima(rest)[::-1]
    allowed = np.flatnonzero(bound <= ceiling)
    if len(allowed) * size > _MAX_PREFIX_PAIRS:
        raise _separable_mip.TooManyPartitions
    idx = np.arange(size, dtype=np.intp)
    for a in allowed.tolist():
        for b in np.flatnonzero(((idx & a) == 0) & (first[a] + rest <= ceiling)):
            yield (a,) + (int(b),) * (count - 1)


def _short_cause_prefix(terms: _Costs, ceiling: float) -> Iterator[_Row]:
    """List the early partitions of :func:`_prefix` with at most two purview blocks.

    For the first division of the mechanism, ``_joint_assignments`` visits these
    before any partition with three purview blocks. Either one mechanism block
    keeps nothing, or the two keep complementary sets. All three cases take linear
    time in the number of masks. The caller restores the order.
    """
    count, size = terms.shape
    first = terms[0]
    rest = terms[1:].sum(axis=0)
    for b in np.flatnonzero(first[0] + rest <= ceiling):
        yield (0,) + (int(b),) * (count - 1)
    for a in np.flatnonzero(first[1:] + rest[0] <= ceiling) + 1:
        yield (int(a),) + (0,) * (count - 1)
    complementary = first + rest[::-1]
    for a in np.flatnonzero(complementary[1:-1] <= ceiling) + 1:
        yield (int(a),) + (size - 1 - int(a),) * (count - 1)


def _first_cause_rows(sources: int, targets: int) -> Iterator[_Row]:
    """Yield the complete cut and the first partitions after it, for a cause."""
    yield (0,) * targets
    assignments = _joint_assignments(tuple(range(sources)), 2)
    for a, b, _ in islice(assignments, _CAUSE_PROBE_ROWS - 1):
        left = sum(1 << i for i in a)
        right = sum(1 << i for i in b)
        yield (left,) + (right,) * (targets - 1)


def _neighbors(row: _Row, costs: _Costs, cause: bool) -> Iterator[_Row]:
    """Try the cheapest compatible change at each target."""
    masks = np.arange(costs.shape[1], dtype=np.intp)
    for target, chosen in enumerate(row):
        rest = set(row[:target] + row[target + 1 :])
        # Distinct masks are disjoint, so their sum is their union.
        cand = np.where(masks & sum(rest), np.inf, costs[target])
        for mask in rest:
            cand[mask] = costs[target, mask]
        cand[chosen] = np.inf
        if cause and len(rest) == 1:
            only = next(iter(rest))
            if only:
                cand[only] = np.inf
        best = int(cand.argmin())
        if math.isfinite(cand[best]):
            yield (*row[:target], best, *row[target + 1 :])


def _block_changes(row: _Row, full: int, cause: bool) -> Iterator[_Row]:
    """Try dropping a source across its block or merging two whole blocks."""
    used = set(row) - {0}
    occupied = sum(used)
    for bit in range(full.bit_length()):
        if occupied & (1 << bit):
            yield tuple(mask & ~(1 << bit) for mask in row)
    for a, b in combinations(used, 2):
        merged = a | b
        if merged == full and not cause:
            continue
        trial = tuple(merged if mask in (a, b) else mask for mask in row)
        if not cause or len(set(trial)) > 1:
            yield trial


def _trials(terms: _Costs, weights: _Costs, direction: Direction) -> _Masks:
    """Find some valid partitions with low normalized φ.

    They bound the second-least value. A loose bound only lengthens the later list.
    """
    count, size = terms.shape
    cause = direction == Direction.CAUSE
    empty = (0,) * count
    rows: set[_Row] = {empty, (1, *empty[1:])}
    if cause:
        # A full mask forces every other mask to be full or empty.
        for target in range(count):
            rows.add(tuple(0 if i == target else size - 1 for i in range(count)))
        detach = set(np.argsort(terms[:, 0] - terms[:, -1])[:2].tolist())
        rows.add(tuple(0 if i in detach else size - 1 for i in range(count)))

    # A few steps of the ratio iteration without compatibility constraints
    # often find compatible masks. No convergence assumption is needed.
    ratio = max(0.0, math.fsum(terms[:, 0]) / (count * weights[0]))
    proper = terms[:, :-1]
    targets = np.arange(count, dtype=np.intp)
    guess: tuple[_Row, _Costs] | None = None
    for _ in range(12):
        reduced = proper - ratio * weights[:-1]
        best = reduced.argmin(axis=1)
        row = tuple(best.tolist())
        if _compatible(row, cause):
            rows.add(row)
            guess = row, reduced
        new = max(0.0, math.fsum(proper[targets, best]) / math.fsum(weights[best]))
        if new >= ratio or new == 0:
            break
        ratio = new
    if guess is not None:
        rows.update(_neighbors(guess[0], guess[1], cause))
        rows.update(_block_changes(guess[0], size - 1, cause))
    else:
        costs = terms - ratio * weights
        if not cause:
            costs[:, -1] = np.inf
        trial = _few_targets_mip._two_block_trial(  # pyright: ignore[reportPrivateUsage]
            costs, direction
        )
        first_trial = tuple(trial[0].tolist())
        rows.add(first_trial)
        rows.update(_block_changes(first_trial, size - 1, cause))
    return np.array(sorted(rows), dtype=np.intp)


def _bounded(rows: Iterator[_Row]) -> set[_Row]:
    """Collect distinct rows, up to the limit."""
    found: set[_Row] = set()
    for row in rows:
        found.add(row)
        if len(found) > _separable_mip.MAX_COLLECTED:
            raise _separable_mip.TooManyPartitions
    return found


def _proper(costs: _Costs, pad: float) -> _Costs:
    """Exclude masks that no partition within the budget can use.

    If a target keeps A, every other mask equals A or is a subset of its
    complement. The cheapest such masks, ignoring conflicts among the other
    targets, bound the total cost from below. Excluding the masks whose bound is
    too high can avoid a large traversal, even when many of them look competitive
    on their own.
    """
    proper = costs.copy()
    proper[:, -1] = np.inf
    compatible = np.minimum(proper, _kernels.subset_minima(proper)[:, ::-1])
    total = compatible.sum(axis=0)
    proper[(proper - compatible) + total > 2 * pad] = np.inf
    return proper[:, :-1]


def _collect(costs: _Costs, cause: bool, pad: float) -> set[_Row]:
    """List every partition at or below the bound.

    A cause in which one target keeps the whole purview is listed separately, since
    every other target then keeps all of it or none.
    """
    found = _bounded(
        row
        for row in _choices(_proper(costs, pad), pad)
        if not cause or len(set(row)) > 1 or row[0] == 0
    )
    if cause:
        masks = np.array([0, costs.shape[1] - 1], dtype=np.intp)
        found.update(
            _bounded(
                row
                for row in _choices(costs[:, masks], pad, masks)
                if len(set(row)) == 2
            )
        )
    if len(found) > _separable_mip.MAX_COLLECTED:
        raise _separable_mip.TooManyPartitions
    return found


class CertifiedZero(Exception):
    """Raised when a family of partitions is proved to have φ = 0.

    Its ``certificate`` replaces the list of partitions.
    """

    def __init__(self, certificate: _product_bounds.ZeroTieCertificate) -> None:
        super().__init__(certificate)
        self.certificate = certificate


def _collect_blocks(
    values: _kernels.MechanismFactors,
    terms: _Costs,
    weights: _Costs,
    upper: float,
    cause: bool,
    pad: float,
) -> set[_Row]:
    """List every partition at or below the bound, by blocks of sources.

    If the list reaches its limit, the partitions found may lower the bound on the
    second-least normalized φ, and the search starts again from it. If they do not,
    too many partitions nearly tie, and the search gives up.
    """
    limit = _separable_mip.MAX_COLLECTED
    budget = _block_mip.Budget()
    while True:
        threshold = upper * (1 + max(pad, 1e-9)) + pad
        found, complete = _block_mip.collect(
            terms - threshold * weights, cause, pad, limit, budget=budget
        )
        if complete:
            return found
        rows = np.array(sorted(found), dtype=np.intp)
        phi = values.signed_phi(rows)
        if phi is None:
            raise _separable_mip.TooManyPartitions
        norm = values.signed_normalized_phi(phi, rows)
        second = max(0.0, float(np.partition(norm, 1)[1]))
        if second >= upper * (1 - 1e-9):
            raise _separable_mip.TooManyPartitions
        upper = second


def _locate(rows: set[_Row], direction: Direction, sources: int, prefix: bool) -> _Batch:
    """Build the partitions of some rows, in the order of all joint partitions."""
    ranked = sorted(
        (
            (
                *_few_targets_mip._locate(  # pyright: ignore[reportPrivateUsage]
                    direction, sources, row
                ),
                row,
            )
            for row in rows
        ),
        key=lambda item: item[0],
    )
    return (
        np.array([row for _, _, row in ranked], dtype=np.int64),
        tuple(part for _, part, _ in ranked),
        prefix,
    )


def batches(
    values: _kernels.MechanismFactors,
    direction: Direction,
    tolerance: float,
    shortcircuit: bool,
    cutoff_ratio: float | None,
    *,
    prefix_only: bool,
    replay: _partition_scores.Replay | None = None,
    strategy: tuple[str, ...] = ("NORMALIZED_PHI", "NEGATIVE_PHI"),
) -> Iterator[_Batch]:
    """Yield the partitions that may be selected, in enumeration order.

    Each batch holds the rows of masks, their partitions, and whether they cover
    only the start of the enumeration. Such a prefix is enough only if the search
    stops within it. Otherwise the next batch is needed, even if the prefix holds
    the best partition found so far. Unless ``prefix_only`` is set, the last batch
    holds every partition that could be the minimum partition or its nearest rival.
    Nothing is yielded if a source is not binary or a value is outside the range
    that this search supports.

    The caller checks that every factor is positive and that no product of them can
    underflow.

    Raises
    ------
    TooManyPartitions
        If too many partitions nearly tie.
    BelowCutoff
        If a valid partition has normalized φ below ``cutoff_ratio``.
    CertifiedZero
        If a family of partitions is proved to have φ = 0.
    """
    if (
        values.source_sizes is not None
        or values.selectivity > 1
        or values.probability > 1
        or np.any(values.factors > 1)
        or tolerance >= 0.01
    ):
        return
    cause = direction == Direction.CAUSE
    offset, terms = values.log_costs()
    terms[0] += offset
    if not np.all(np.isfinite(terms)):
        return
    pad = max(
        1e-12,
        4 * tolerance,
        128 * math.ulp(1.0) * (1 + math.fsum(np.max(np.abs(terms), axis=1))),
    )
    if shortcircuit:
        # A stopping row has raw φ at most tolerance and at least one cut.
        # All earlier normalized ties fit below twice tolerance. Convert
        # to a raw ceiling with the largest possible denominator.
        ceiling = (3 * tolerance + pad) * values.n_sources * values.n_targets
        prefixes = [_prefix(terms, ceiling, cause)]
        if cause:
            prefixes.append(_short_cause_prefix(terms, ceiling))
        for rows in prefixes:
            try:
                first = _bounded(rows)
            except _separable_mip.TooManyPartitions:
                continue
            if first:
                # A very early stop can spare reconstruction of thousands
                # of partitions for each tied state. If the probe does not
                # stop, include its rows again so earlier ties are retained.
                if cause and len(first) > _CAUSE_PROBE_ROWS:
                    opening = first.intersection(
                        _first_cause_rows(values.n_sources, values.n_targets)
                    )
                    if opening:
                        yield _locate(opening, direction, values.n_sources, True)
                yield _locate(first, direction, values.n_sources, True)
            break
    if prefix_only:
        return

    weights = values.source_weights()
    trials = _trials(terms, weights, direction)
    phi = values.signed_phi(trials)
    if phi is None:
        return
    norm = values.signed_normalized_phi(phi, trials)
    if cutoff_ratio is not None and norm.min() < cutoff_ratio:
        # A legal trial suffices for the padded purview cutoff.
        raise _separable_mip.BelowCutoff
    upper = max(0.0, float(np.partition(norm, 1)[1]))
    threshold = upper * (1 + max(pad, 1e-9)) + pad
    found: set[_Row]
    try:
        try:
            found = _collect(terms - threshold * weights, cause, pad)
        except _separable_mip.TooManyPartitions:
            # A crowded family of zeros can be exponentially larger than
            # the collector. Prove it before expanding the source blocks.
            if replay is not None and replay.pair is not None:
                cert = _product_bounds.certify_zero_tie_family(
                    values,
                    direction,
                    *replay.pair,
                    strategy,
                    shortcircuit=shortcircuit,
                    counts=replay.laws[0].binary_counts,
                )
                if cert is not None:
                    raise CertifiedZero(cert) from None
            found = _collect_blocks(values, terms, weights, upper, cause, pad)
    except _separable_mip.TooManyPartitions:
        if strategy[:2] != ("NORMALIZED_PHI", "NEGATIVE_PHI"):
            raise
        counts = (
            _product_bounds.factor_counts(values)
            if replay is None
            else replay.laws[0].binary_counts
        )
        centered = _product_bounds._centered_costs_and_tie_width(counts)  # pyright: ignore[reportPrivateUsage]
        if centered is None:
            raise
        terms, tie_width = centered
        if not np.any(terms):
            # Every normalized loss ties. The complete cut uniquely
            # maximizes raw φ. One other legal cut proves a zero margin.
            empty = (0,) * values.n_targets
            found = {empty, (1, *empty[1:])}
        else:
            trials = _trials(terms, weights, direction)
            costs = np.sum(terms[np.arange(values.n_targets), trials], axis=1)
            ratios = costs / weights[trials].sum(axis=1)
            first = float(ratios.min())
            second = float(np.partition(ratios, 1)[1])
            # Cover both the second trial score and the full relative tie
            # band above the best trial score in rescaled units.
            limit = max(second, first + 1.5 * tie_width)
            found = _collect(terms - limit * weights, cause, 1e-10)
    if len(found) >= 2:
        yield _locate(found, direction, values.n_sources, False)
