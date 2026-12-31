"""Exact search for the minimum partition of a mechanism or a system.

The number of partitions grows faster than exponentially: six units have about
eight thousand directed set partitions, ten have 40 million, and fourteen have
420 billion. This module finds the partitions with the least normalized φ, all of
them if several tie, and the runner-up, without evaluating the others.

*A partition is a choice of the inputs that each unit keeps.* φ over a partition and
its maximum possible value are sums over the units at the later end of the
connections, the targets: :math:`φ = \\sum_i a_i(A_i)` and :math:`\\sum_i b(A_i)`,
where :math:`A_i` is the set of sources from which target i keeps its connection
(:mod:`~pyphi.formalism.iit4._phi_terms`). The minimum partition minimizes the ratio of
the two sums. Systems and mechanisms differ only in which choices
:math:`(A_1, A_2, …)` are partitions, and in how many directions count: φ of a system
partition is the lesser of the values for its cause and its effect.

*Everything below a threshold.* A partition's normalized φ is at most r exactly
if :math:`\\sum_i [a_i(A_i) - r b(A_i)] \\le 0`. This is a sum of independent
prices, one for each target and set of kept sources, and all partitions with a
sum of at most zero can be listed by following only the choices that can still
lead to one (:class:`MechanismPartitions` and :class:`SystemPartitions`).

*The search.* Simple families of partitions, such as those with two parts, are
evaluated completely. The least value found bounds the minimum, and the next
larger one bounds the runner-up. Then every partition up to the second value is
listed, and the threshold falls whenever a better partition turns up. The
minimum, its ties, and the runner-up are read off that list.

*Many ties.* If every connection makes the same difference, almost all partitions tie.
Among partitions that tie, φ is the largest where its maximum is. If too many tie to
list them all, these are listed without the others, by a threshold slightly above r
together with a limit slightly below zero for the sum of the prices.

*Rounding.* The sums decide only which partitions are listed, and the threshold
is raised by more than the sums can be off. Values that could tie, and values near
zero, are computed from exact fractions.

*Reducible cases.* A partition over which φ is zero or negative shows that the
mechanism or system is reducible, and the search can end there. If it should not, two
of them are enough to know that the next partition is no better, and the others are not
listed.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from pyphi.formalism._ranking import WEAK_TOLERANCE
from pyphi.formalism._ranking import tie_width

from ._phi_terms import UNIT_ROUNDOFF
from ._phi_terms import PartitionPhi
from ._phi_terms import PhiTerms

MAX_LISTED = 1 << 16
"""If more partitions than this tie, a search lists only those with the largest φ."""

MAX_NEAR = 1 << 12
"""Number of partitions after which a list is started again if its threshold fell."""

_BATCH_ENTRIES = 1 << 20
"""Number of table entries that one batch of partial choices may read."""

_STATES_PER_GROUP = 4096
"""Number of partial choices that are extended together."""

_MAX_GROWN = 1 << 16
"""Number of partial choices after which some are completed before others are made."""


# ---- sets of units as bitmasks ----


def _subset_minima(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the least entry over the subsets of each set, along the last axis."""
    out = values.copy()
    for bit in range(out.shape[-1].bit_length() - 1):
        pairs = out.reshape(-1, 2, 1 << bit)
        np.minimum(pairs[:, 1], pairs[:, 0], out=pairs[:, 1])
    return out


def _superset_minima(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the least entry over the supersets of each set, along the last axis."""
    return _subset_minima(values[..., ::-1])[..., ::-1]


def _subsets(
    sets: NDArray[np.intp], entries: int = _BATCH_ENTRIES
) -> Iterator[tuple[NDArray[np.intp], NDArray[np.intp]]]:
    """Yield every subset of each set, as positions in ``sets`` and subsets.

    A batch has about ``entries`` subsets, or those of a single larger set.
    """
    sizes = np.bitwise_count(sets)
    for size in np.unique(sizes).tolist():
        members = np.flatnonzero(sizes == size)
        step = max(1, entries >> size)
        for start in range(0, len(members), step):
            index = members[start : start + step]
            left = sets[index]
            found = np.zeros((1, len(index)), dtype=np.intp)
            for _ in range(size):
                bit = left & -left
                left = left ^ bit
                found = np.concatenate([found, found | bit])
            yield np.tile(index, len(found)), found.ravel()


def _renumbered(sets: NDArray[np.intp], size: int) -> NDArray[np.intp]:
    """Return the subsets of sets of ``size`` units, one column for each set.

    Row x holds the subset with the units whose bits are set in x when the units of
    the set are numbered from zero.
    """
    table = np.zeros((1, len(sets)), dtype=np.intp)
    for _ in range(size):
        bit = sets & -sets
        sets = sets ^ bit
        table = np.concatenate([table, table | bit])
    return table


def _cheapest_divisions(
    price: NDArray[np.float64], entries: int = 1 << 18
) -> NDArray[np.float64]:
    """Return the least total price of dividing each set of units into parts.

    Parameters
    ----------
    price : numpy.ndarray
        The price of a part for each set of units. Further axes hold independent
        problems.
    entries : int, optional
        Approximate number of table entries summed together.

    Notes
    -----
    The lowest unit of a set belongs to some part, and the rest is divided in the
    cheapest way. This takes on the order of 3ⁿ operations for n units.
    """
    sets = np.arange(len(price))
    sizes = np.bitwise_count(sets)
    best = np.zeros_like(price)
    columns = max(1, price[0].size)
    for size in range(1, int(sizes[-1]) + 1):
        members = sets[sizes == size]
        step = max(1, (entries >> (size - 1)) // columns)
        for start in range(0, len(members), step):
            whole = members[start : start + step]
            part = (whole & -whole)[None]
            left = whole ^ part[0]
            for _ in range(size - 1):
                bit = left & -left
                left = left ^ bit
                part = np.concatenate([part, part | bit])
            total = price.take(part, axis=0)
            total += best.take(whole ^ part, axis=0)
            best[whole] = total.min(axis=0)
    return best


def _in_groups(
    order: NDArray[np.intp], columns: Sequence[NDArray]
) -> Iterator[tuple[NDArray, ...]]:
    """Yield these partial choices in groups, in this order."""
    for start in range(0, len(order), _STATES_PER_GROUP):
        rows = order[start : start + _STATES_PER_GROUP]
        yield tuple(column[rows] for column in columns)


def _grouped(grown: list[tuple[NDArray, ...]]) -> Iterator[tuple[NDArray, ...]]:
    """Yield partial choices in groups, finished ones first, and then the cheapest.

    Parameters
    ----------
    grown : list[tuple[numpy.ndarray, ...]]
        For some choices each, the least price of completing them, the units that are
        left, and further columns. The list is emptied, to save memory.

    Yields
    ------
    tuple[numpy.ndarray, ...]
        All columns but the first.
    """
    price, *columns = (np.concatenate(x) for x in zip(*grown, strict=True))
    grown.clear()
    finished = columns[0] == 0
    for these in (np.flatnonzero(finished), np.flatnonzero(~finished)):
        order = these[np.argsort(price[these], kind="stable")]
        yield from _in_groups(order, columns)


# ---- what the search lists ----


class Threshold:
    """The normalized φ up to which partitions are listed.

    Parameters
    ----------
    value : float
        The threshold. It may be lowered while partitions are listed.
    weight : numpy.ndarray
        For each set of kept sources, what a target adds to the maximum possible φ.
    strict : bool, optional
        Whether to list only partitions that are below the threshold by more than
        rounding can explain.
    distance : float, optional
        How far below the threshold φ itself has to be. A partition is listed if φ
        plus this distance is at most the threshold times the maximum possible φ.
    """

    def __init__(
        self,
        value: float,
        weight: NDArray[np.float64],
        *,
        strict: bool = False,
        distance: float = 0.0,
    ) -> None:
        self.value = value
        self.weight = weight
        self.strict = strict
        self.distance = distance

    def prices(self, terms: PhiTerms) -> tuple[NDArray[np.float64], float]:
        """Return what each target adds to φ minus the threshold times its maximum.

        Returns
        -------
        tuple[numpy.ndarray, float]
            The prices, in the form of ``terms.table``, and the largest sum that a
            partition to be listed can have. Without a distance, it is zero but for
            rounding.
        """
        price = terms.table - self.value * self.weight
        n = len(price)
        slack = 2 * terms.rounding
        slack += 4 * n * n * UNIT_ROUNDOFF * max(0.0, -float(price.min()))
        return price, (-slack if self.strict else slack) - self.distance


class Partitions(Protocol):
    """A set of partitions, each given by the sources that every target keeps.

    Attributes
    ----------
    n_targets : int
        The number of targets.
    finest : numpy.ndarray
        The partition that severs the most connections.
    """

    n_targets: int
    finest: NDArray[np.intp]

    def simple(self, terms: PhiTerms, threshold: Threshold) -> NDArray[np.intp]:
        """Return the best partitions of some simple families."""
        ...

    def below(self, terms: PhiTerms, threshold: Threshold) -> Iterator[NDArray[np.intp]]:
        """Yield every partition up to the threshold, in batches.

        A few partitions above it may be among them.
        """
        ...


# ---- partitions of a mechanism and a purview ----


class MechanismPartitions:
    """The partitions of a mechanism and a purview into parts.

    Targets in the same part keep the same sources, and targets in different parts
    keep disjoint sets of sources. So a row of kept sets is a partition if any two
    different nonempty sets in it are disjoint and it severs the mechanism or
    splits it (:func:`pyphi.partition.all_joint_partitions`). For effects, this
    means that no target keeps every source. For causes, it means that the targets
    do not all keep the same nonempty set.

    Parameters
    ----------
    n_targets, n_sources : int
        The number of targets and of sources.
    cause : bool
        Whether the targets are the units of the mechanism.
    """

    def __init__(self, n_targets: int, n_sources: int, *, cause: bool) -> None:
        self.n_targets = n_targets
        self.n_sources = n_sources
        self.cause = cause
        self.full = (1 << n_sources) - 1
        self.finest = np.zeros(n_targets, dtype=np.intp)

    def _splits_mechanism(self, rows: NDArray[np.intp]) -> NDArray[np.bool_]:
        """Return which rows sever the mechanism or split it."""
        if self.cause:
            return (rows[:, 0] == 0) | (rows != rows[:, :1]).any(axis=1)
        return (rows != self.full).all(axis=1)

    def _prices(
        self, terms: PhiTerms, threshold: Threshold
    ) -> tuple[NDArray[np.float64], float]:
        price, slack = threshold.prices(terms)
        if not self.cause:
            price[:, -1] = np.inf
        return price, slack

    def simple(
        self, terms: PhiTerms, threshold: Threshold, count: int = 16
    ) -> NDArray[np.intp]:
        """Return the best partitions with two sets of sources, and with single ones.

        For every division of the sources into two sets, each target keeps the
        cheaper set, or nothing. The ``count`` best of these are returned, with
        variations of the first and the best partition in which each target keeps at
        most one source.
        """
        price, _ = self._prices(terms, threshold)
        # A column for each division into a set without the last source, and the rest.
        half = (self.full + 1) // 2
        one, other, none = price[:, :half], price[:, : half - 1 : -1], price[:, :1]
        # The cheapest choice without one of the sets.
        but_one, but_other = np.minimum(other, none), np.minimum(one, none)
        least = np.minimum(one, but_one)
        total = least.sum(axis=0)
        if self.cause:
            # The targets can't all keep the same set, so one may have to change.
            total += (but_one - least).min(axis=0) + (but_other - least).min(axis=0)
        # The division into none and every source comes last. It offers fewer choices.
        first = np.arange(1, half + 1)
        first[-1] = 0
        first = first[total[first].argsort(kind="stable")[:count]]
        kept = np.zeros((3, len(first)), dtype=np.intp)
        kept[1], kept[2] = first, self.full - first
        options = price.take(kept, axis=1)  # targets, sets, divisions
        order = options.argsort(axis=1, kind="stable")[:, :2]
        rows, second = kept[order, np.arange(len(first))].transpose(1, 2, 0)
        if self.cause:
            options.sort(axis=1)
            target = (options[:, 1] - options[:, 0]).argmin(axis=0)
            unsplit = np.flatnonzero(~self._splits_mechanism(rows))
            rows[unsplit, target[unsplit]] = second[unsplit, target[unsplit]]
        # The best row with one target changed nearly always gives a second value.
        near = rows[:1].repeat(self.n_targets, axis=0)
        np.fill_diagonal(near, second[0])
        single = np.array([0, *(1 << i for i in range(self.n_sources))])
        alone = single[price[:, single].argmin(axis=1)][None]
        rows = np.concatenate([rows, near, alone])
        return rows[self._splits_mechanism(rows)]

    def below(self, terms: PhiTerms, threshold: Threshold) -> Iterator[NDArray[np.intp]]:
        """Yield every partition up to the threshold, in batches.

        Notes
        -----
        The sources are divided into blocks, one block at a time. The lowest source
        left goes into a block with some of the others, or no target keeps it. A
        target will keep one of the blocks chosen so far, a subset of the sources
        left, or nothing, and the least price among these bounds what it adds. A
        choice is followed only while the bounds allow a partition up to the
        threshold.
        """
        price, slack = self._prices(terms, threshold)
        of_block, of_rest = price.T, _subset_minima(price).T
        blocks = np.zeros((1, self.n_sources), dtype=np.intp)
        stack: list[tuple[NDArray, ...]] = [
            (np.array([self.full]), of_block[:1], blocks)
        ]
        entries = max(_STATES_PER_GROUP, _BATCH_ENTRIES // self.n_targets)
        rest: NDArray[np.intp]
        while stack:
            rest, least, blocks = stack.pop()
            if rest[0] == 0:
                yield from self._assigned(price, blocks, slack)
                continue
            lowest = rest & -rest
            grown = []
            for parent, others in _subsets(rest ^ lowest, entries):
                # Without the lowest source, the others wait for the next step.
                unkept = parent[others == 0]
                block = np.append(others | lowest[parent], np.zeros_like(unkept))
                state = np.append(parent, unkept)
                left = rest[state] & ~(block | lowest[state])
                new = of_block.take(block, axis=0)
                new[block == 0] = np.inf
                cheapest = np.minimum(least.take(state, axis=0), new)
                bound = np.minimum(cheapest, of_rest.take(left, axis=0))
                total = bound.sum(axis=1)
                go = np.flatnonzero(total <= slack)
                # Some target has to keep a block that is chosen.
                extra = np.zeros(len(go))
                used = block[go] != 0
                extra[used] = (new[go[used]] - bound[go[used]]).min(axis=1)
                total = total[go] + extra
                go, total = go[total <= slack], total[total <= slack]
                if len(go):
                    chosen = blocks[state[go]]
                    column = np.bitwise_count(lowest[state[go]] - 1)
                    chosen[np.arange(len(go)), column] = block[go]
                    grown.append((total, left[go], cheapest[go], chosen))
            if grown:
                # The first group comes last, so that it is taken first.
                stack.extend(reversed(list(_grouped(grown))))

    def _assigned(
        self, price: NDArray[np.float64], blocks: NDArray[np.intp], slack: float
    ) -> Iterator[NDArray[np.intp]]:
        """Yield every way for the targets to keep these blocks, or nothing."""
        options = np.column_stack([np.zeros(len(blocks), dtype=np.intp), blocks])
        prices = price[:, options]  # targets, states, options
        prices[:, :, 1:][:, blocks == 0] = np.inf
        after = np.zeros((self.n_targets + 1, len(blocks)))
        after[:-1] = prices.min(axis=2)[::-1].cumsum(axis=0)[::-1]
        rows = np.zeros((len(blocks), 0), dtype=np.intp)
        stack: list[tuple[NDArray, ...]] = [
            (np.arange(len(blocks)), np.zeros(len(blocks)), rows)
        ]
        while stack:
            state, spent, rows = stack.pop()
            i = rows.shape[1]
            if i == self.n_targets:
                # A block that no target keeps would give the same row as without it.
                kept = blocks[state]
                used = (rows[:, :, None] == kept[:, None, :]).any(axis=1) | (kept == 0)
                yield rows[used.all(axis=1) & self._splits_mechanism(rows)]
                continue
            total = spent[:, None] + prices[i, state]
            row, column = np.nonzero(total + after[i + 1, state][:, None] <= slack)
            rows = np.column_stack([rows[row], options[state[row], column]])
            state, spent = state[row], total[row, column]
            if len(rows) > _STATES_PER_GROUP:
                order = np.argsort(spent + after[i + 1, state], kind="stable")
                groups = _in_groups(order, (state, spent, rows))
                stack.extend(reversed(list(groups)))
            else:
                stack.append((state, spent, rows))


# ---- directed partitions of a system ----


class SystemPartitions:
    """The directed set partitions of a system.

    Each part loses its inputs from the other parts, its outputs to them, or both
    (:func:`pyphi.partition.directed_set_partitions`). Let C be the union of the
    parts that keep their outputs. A unit whose part P keeps its inputs keeps those
    from P and C, and every other unit keeps only those from its own part.

    Parameters
    ----------
    n_units : int
        The number of units.
    include_total : bool, optional
        Whether the partition that severs every connection, within units too, is one
        of them.
    """

    def __init__(self, n_units: int, *, include_total: bool = False) -> None:
        self.n_targets = n_units
        self.include_total = include_total
        self.full = (1 << n_units) - 1
        self.sets = np.arange(self.full + 1)
        self.unit = 1 << np.arange(n_units)
        self.finest = np.zeros_like(self.unit) if include_total else self.unit
        # The partitions that sever everything between units except for one pair of
        # units, in one direction, in the other, and in both.
        one, other = np.triu_indices(n_units, 1)
        both, pair = self.unit[one] | self.unit[other], np.arange(len(one))
        spares = np.tile(self.unit, (3, len(both), 1))
        spares[0, pair, one] = spares[1, pair, other] = both
        spares[2, pair, one] = spares[2, pair, other] = both
        # Two units that keep each other are the whole system if there are no others.
        self._almost_finest = np.concatenate(spares[: 3 if n_units > 2 else 2])

    def simple(
        self, terms: PhiTerms, threshold: Threshold, count: int = 16
    ) -> NDArray[np.intp]:
        """Return the best partitions with two parts, and with single units as parts.

        The ``count`` best are returned of the partitions that sever two parts one
        way, of those that sever them both ways, and of those in which each unit is a
        part and keeps its inputs from a set of units or loses all but its own. If the
        partition that severs every connection between units is the minimum, the
        runner-up often spares one connection or one pair of units, so all of these are
        returned too.
        """
        table, weight = terms.table, threshold.weight
        part, full = self.sets[1:-1], self.full
        phi = np.zeros(full + 1)  # of a part that keeps only itself
        most = np.bitwise_count(self.sets) * weight
        unit_phi, unit_most = np.zeros(full + 1), np.zeros(full + 1)
        for i, unit in enumerate(self.unit):
            inside = (self.sets & unit) != 0
            phi += np.where(inside, table[i], 0.0)
            kept = np.where(inside, unit, self.sets | unit)
            unit_phi += table[i, kept]
            unit_most += weight[kept]
        rows = []
        if self.include_total:
            rows.append(np.zeros((1, self.n_targets), dtype=np.intp))
        if len(part):
            other = full ^ part
            one_way = phi[part] / most[part]
            both_ways = (phi[part] + phi[other]) / (most[part] + most[other])
            families = (one_way, np.full_like(part, full)), (both_ways, other)
            for values, rest in families:
                top = np.argsort(values, kind="stable")[:count]
                inside = (part[top, None] & self.unit) != 0
                rows.append(np.where(inside, part[top, None], rest[top, None]))
            top = 1 + np.argsort(unit_phi[1:] / unit_most[1:], kind="stable")[:count]
            inside = (top[:, None] & self.unit) != 0
            rows.append(np.where(inside, self.unit, top[:, None] | self.unit))
            rows.append(self._almost_finest)
        return np.concatenate(rows)

    def below(self, terms: PhiTerms, threshold: Threshold) -> Iterator[NDArray[np.intp]]:
        """Yield every partition up to the threshold, in batches.

        Notes
        -----
        For a given C, the cheapest division of the units in C into parts and that of
        the other units are independent, and both are found exactly. Where they are
        cheap enough together, the parts are chosen sequentially, and a choice is
        followed only if it can be completed cheaply enough. If C is the whole
        system or no part keeps its inputs, all parts are cut off from each other.
        These partitions are listed once, with C as the whole system.

        Large sets C come first. They take the least time, and the threshold may fall
        before the small ones are reached.
        """
        n = self.n_targets
        size = np.bitwise_count(self.sets)
        used = threshold.value
        price, slack, own, inner, least = self._bounds(terms, threshold)
        for k in range(n, 0, -1):
            if threshold.value < 0.99 * used:
                used = threshold.value
                price, slack, own, inner, least = self._bounds(terms, threshold)
            if k == n:
                if self.include_total and price[:, 0].sum() <= slack:
                    yield np.zeros((1, n), dtype=np.intp)
                yield from self._cut_off(own, inner, slack)
                continue
            cores = np.flatnonzero((size == k) & (least <= slack))
            step = max(1, min(256, (1 << 22) >> max(k, n - k)))
            for start in range(0, len(cores), step):
                core = cores[start : start + step]
                yield from self._around(core, k, price, own, inner, slack)

    def _bounds(
        self, terms: PhiTerms, threshold: Threshold
    ) -> tuple[NDArray, float, NDArray, NDArray, NDArray]:
        """Return prices, slack, and three tables over the sets of units.

        The tables hold the price of the set as a part that keeps only itself, that
        of its cheapest division into such parts, and the least price of a partition
        in which the set is C.
        """
        price, slack = threshold.prices(terms)
        own, outer = np.zeros(self.full + 1), np.zeros(self.full + 1)
        for i, unit in enumerate(self.unit):
            inside = (self.sets & unit) != 0
            own += np.where(inside, price[i], 0.0)
            # A unit outside C keeps only units outside C, or all of C and more.
            alone = _subset_minima(np.where(inside, price[i], np.inf))
            joined = _superset_minima(price[i])[self.sets | unit]
            outer += np.where(
                inside, 0.0, np.minimum(alone[self.full ^ self.sets], joined)
            )
        own[self.full] = np.inf  # The whole system is no part of a partition.
        inner = _cheapest_divisions(own)
        return price, slack, own, inner, inner + outer

    def _cut_off(
        self, own: NDArray, inner: NDArray, slack: float
    ) -> Iterator[NDArray[np.intp]]:
        """Yield every partition whose parts are all cut off from each other."""
        if inner[self.full] > slack:
            return
        sets = self.sets[:, None]
        start = (
            np.zeros(1, dtype=np.intp),
            np.zeros(1),
            np.zeros((1, self.n_targets), dtype=np.intp),
        )
        for _, _, rows in self._divided(
            start, sets, [(own[:, None], sets)], inner[:, None], np.zeros(1), slack
        ):
            yield rows

    def _around(
        self,
        core: NDArray[np.intp],
        size: int,
        price: NDArray,
        own: NDArray,
        inner: NDArray,
        slack: float,
    ) -> Iterator[NDArray[np.intp]]:
        """Yield every partition with one of these sets C, all of the same size.

        Partitions in which no part keeps its inputs are left out.
        """
        n = self.n_targets
        outside = _renumbered(self.full ^ core, n - size)
        alone, joined = own[outside], np.zeros((len(outside), len(core)))
        numbers = np.arange(len(outside))
        for j in range(n - size):
            sets = numbers[(numbers >> j) & 1 == 1]
            unit = np.bitwise_count(outside[1 << j] - 1)
            joined[sets] += price[unit, outside[sets] | core]
        best = _cheapest_divisions(np.minimum(alone, joined))
        # Some part keeps its inputs, and the rest is divided in the cheapest way.
        least = (joined[1:] + best[-2::-1]).min(axis=0)
        go = np.flatnonzero(inner[core] + least <= slack)
        inside = _renumbered(core, size)
        start = (go, np.zeros(len(go)), np.zeros((len(go), n), dtype=np.intp))
        kinds = [(alone, outside), (joined, outside | core)]
        for part in self._divided(
            start, inside, [(own[inside], inside)], inner[inside], least, slack
        ):
            for state, _, rows in self._divided(
                part, outside, kinds, best, np.zeros(len(core)), slack
            ):
                kept = core[state][:, None]
                keeps_inputs = ((rows & kept) != 0) & ((kept & self.unit) == 0)
                yield rows[keeps_inputs.any(axis=1)]

    def _divided(
        self,
        start: tuple[NDArray[np.intp], NDArray, NDArray[np.intp]],
        sets: NDArray[np.intp],
        kinds: Sequence[tuple[NDArray, NDArray[np.intp]]],
        best: NDArray,
        after: NDArray,
        slack: float,
    ) -> Iterator[tuple[NDArray[np.intp], NDArray, NDArray[np.intp]]]:
        """Add to each row every division of a set into parts, in batches.

        Parameters
        ----------
        start : tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            For each row, the column of the tables below that belongs to it, the
            price so far, and the row.
        sets : numpy.ndarray
            The sets of units in question, numbered as by :func:`_renumbered`.
        kinds : Sequence[tuple[numpy.ndarray, numpy.ndarray]]
            For each kind of part, its price and what its units keep.
        best : numpy.ndarray
            The price of the cheapest division of each set.
        after : numpy.ndarray
            The least price of what will be added later.
        slack : float
            The largest total price to be followed.

        Yields
        ------
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
            Extended rows, in the form of ``start``.
        """

        def extended(
            rest: NDArray[np.intp],
            column: NDArray[np.intp],
            spent: NDArray,
            rows: NDArray[np.intp],
        ) -> Iterator[tuple[NDArray, ...]]:
            """Choose the part to which the lowest unit that is left belongs."""
            lowest = rest & -rest
            grown: list[tuple[NDArray, ...]] = []
            n_grown = 0
            for state, others in _subsets(rest ^ lowest, _MAX_GROWN):
                part = others | lowest[state]
                left, where = rest[state] ^ part, column[state]
                for price, keep in kinds:
                    total = spent[state] + price[part, where]
                    least = total + best[left, where] + after[where]
                    go = np.flatnonzero(least <= slack)
                    units, kept = sets[part[go], where[go]], keep[part[go], where[go]]
                    inside = (units[:, None] & self.unit) != 0
                    new = np.where(inside, kept[:, None], rows[state[go]])
                    grown.append((least[go], left[go], where[go], total[go], new))
                    n_grown += len(go)
                if n_grown > _MAX_GROWN:
                    n_grown = 0
                    yield from _grouped(grown)
            if grown:
                yield from _grouped(grown)

        column, spent, rows = start
        if not len(column):
            return
        # Each iterator continues a group of the one before it. A group is completed
        # before the next one is made, so few rows are in memory at a time. A function
        # that calls itself would keep the tables until the garbage collector runs.
        rest = np.full(len(column), len(sets) - 1)
        stack: list[Iterator[tuple[NDArray, ...]]] = [
            iter([(rest, column, spent, rows)])
        ]
        while stack:
            group = next(stack[-1], None)
            if group is None:
                stack.pop()
                continue
            rest, column, spent, rows = group
            if rest[0] == 0:
                yield column, spent, rows
            else:
                stack.append(extended(rest, column, spent, rows))


# ---- the search ----


class _StopError(Exception):
    """Raised with the partitions that settle the result."""


class _Evaluator:
    """Computes normalized φ, and keeps the least values with a partition for each.

    A value that could be the least one so far, or tie with it, is computed from exact
    fractions. Without a floor, so is every value that could be zero.

    Attributes
    ----------
    least : float
        The least value so far.
    following : float or None
        The least value so far that is positive and does not tie with ``least``.
    """

    def __init__(
        self, partitions: Partitions, values: PartitionPhi, floor: float | None
    ) -> None:
        self.values = values
        self.floor = floor
        self.least = math.inf
        self.following: float | None = None
        self._seen = np.zeros(0)
        self._rows = np.zeros((0, partitions.n_targets), dtype=np.intp)

    def __call__(self, rows: NDArray[np.intp]) -> NDArray[np.float64]:
        """Return the normalized φ of each partition.

        Raises
        ------
        _StopError
            If one of them does not exceed the floor. Without a floor, if φ is not
            positive over two of the partitions so far.
        """
        values, floor = self.values, self.floor
        phi, most = values.phi(rows), values.maximum(rows)
        normalized = phi / most
        k = int(normalized.argmin())
        # If the floor is zero, the sign of φ matters and has to be certain.
        certain = floor or phi[k] < -values.rounding
        if floor is not None and normalized[k] <= floor and certain:
            raise _StopError(rows[[k]])
        least = min(self.least, float(normalized[k]))
        rounding = values.rounding * (1 / most + 1 / most[k])
        near = normalized <= least + rounding + self.tie_width(least)
        if floor is None:
            # Two partitions over which φ isn't positive end the search.
            near |= phi <= values.rounding
        near &= phi >= -values.rounding
        if near.any():
            normalized[near] = values.exact_phi(rows[near]) / most[near]
        k = int(normalized.argmin())
        if floor is not None and normalized[k] <= floor:
            raise _StopError(rows[[k]])
        self._record(rows, normalized)
        return normalized

    def _record(self, rows: NDArray[np.intp], normalized: NDArray[np.float64]) -> None:
        """Update the least values."""
        if self.following is not None:
            keep = normalized <= self.following
            rows, normalized = rows[keep], normalized[keep]
        rows = np.concatenate([self._rows, rows])
        seen = np.concatenate([self._seen, normalized])
        if not len(seen):
            return
        reducible = rows[seen <= 0]
        if len(reducible) > 1 and len(both := np.unique(reducible, axis=0)[:2]) > 1:
            raise _StopError(both)
        self._seen, first = np.unique(seen, return_index=True)
        self._rows = rows[first]
        self.least = float(self._seen[0])
        least = max(self.least, 0.0)
        above = np.searchsorted(self._seen, least + self.tie_width(least), "right")
        if above < len(self._seen):
            self.following = float(self._seen[above])
            self._seen, self._rows = self._seen[: above + 1], self._rows[: above + 1]

    def tie_width(self, value: float) -> float:
        """Return how much larger a value that ties with this one can be."""
        return tie_width(value, self.values.storage_error)

    @property
    def least_row(self) -> NDArray[np.intp]:
        """A partition whose normalized φ is ``least``, as an array of one row."""
        return self._rows[:1]

    @property
    def next_row(self) -> NDArray[np.intp]:
        """A partition whose normalized φ is ``following``, as an array of one row."""
        return self._rows[-1:]


def minimum_partitions(
    partitions: Partitions,
    values: PartitionPhi,
    *,
    floor: float | None = 0.0,
    lowest: bool = False,
    finest: bool = False,
    smallest: bool = False,
    limit: int = MAX_LISTED,
) -> tuple[NDArray[np.intp], bool]:
    """List every partition that ties with the least normalized φ, and the runner-up.

    Parameters
    ----------
    partitions : Partitions
        The partitions to search.
    values : PartitionPhi
        Computes φ over them.
    floor : float, optional
        The search ends when it finds a partition whose normalized φ is not larger. By
        default, it ends at a partition over which φ is zero or negative. With
        ``None``, it ends when it has found two of these.
    lowest : bool, optional
        Whether to look for the lowest φ, up to rounding, if φ is negative and there
        is no floor.
    finest : bool, optional
        Whether the search can end without the others if the partition that severs the
        most connections ties with the minimum. φ is the largest over this one.
    smallest : bool, optional
        Whether to list the partitions with the smallest φ if too many tie to list them
        all. By default, those with the largest φ are listed.
    limit : int, optional
        How many partitions can tie before the list is shortened in this way. If more
        than these have the same φ too, the list ends there.

    Returns
    -------
    rows : numpy.ndarray
        One row for each partition: the sources that each target keeps, as bitmasks.
        Partitions other than the ties and one runner-up can be among them.
    complete : bool
        Whether every partition that ties is listed, and the runner-up if there is any.

    Notes
    -----
    If the list is not complete, it contains:

    - With a floor, the partition that ended the search.
    - Without a floor, two partitions over which φ is not positive. The first has the
      lowest φ if ``lowest`` is set.
    - If ``finest`` is set or too many partitions tie, two or more of these. Those with
      the largest φ are among them, or with the smallest. The minimum is then the least
      value that was found, if no other is lower by more than rounding can explain. If
      it is unique, and many others differ from it by hardly more than what ties, the
      list has the minimum and one of these.
    """
    try:
        return _up_to_runner_up(
            partitions, values, floor, finest=finest, smallest=smallest, limit=limit
        ), True
    except _StopError as stop:
        (rows,) = stop.args
    # If φ isn't positive over one of them, it isn't over any. A sum of floats can be
    # slightly larger than zero although φ is zero.
    if lowest and floor is None and values.exact_phi(rows[:1])[0] <= 0:
        row = _lowest(partitions, values, rows[0])
        rows = np.stack([row, rows[0] if (rows[0] != row).any() else rows[1]])
    return rows, False


def _simple(
    partitions: Partitions, values: PartitionPhi, threshold: Threshold
) -> NDArray[np.intp]:
    """Return the best partitions of some simple families in each direction."""
    return np.concatenate(
        [partitions.simple(terms, threshold) for terms in values.directions]
    )


def _improve(
    partitions: Partitions, evaluate: _Evaluator
) -> tuple[NDArray[np.intp], NDArray[np.float64]]:
    """Evaluate the simple partitions until the least value does not fall further.

    Returns the last of them, with the normalized φ of each.
    """
    values = evaluate.values
    while True:
        before = evaluate.least
        threshold = Threshold(before if before < math.inf else 0.0, values.weight)
        rows = _simple(partitions, values, threshold)
        normalized = evaluate(rows)
        if evaluate.least >= before:
            return rows, normalized


def _up_to_runner_up(
    partitions: Partitions,
    values: PartitionPhi,
    floor: float | None,
    *,
    finest: bool,
    smallest: bool,
    limit: int,
) -> NDArray[np.intp]:
    """List every partition that ties with the least normalized φ, and the runner-up."""
    evaluate = _Evaluator(partitions, values, floor)
    simple = _improve(partitions, evaluate)
    if finest:
        _end_with_finest(partitions, evaluate, *simple)
    # No value is higher than the largest φ over the least positive maximum.
    top = max(float(terms.table.max()) for terms in values.directions)
    top *= partitions.n_targets / float(values.weight[values.weight > 0].min())
    least = max(evaluate.least, 0.0)
    width = 1e-3 * (least or values.selectivity)
    start = evaluate.following or least + width
    # The value of a runner-up with which too many others tie to list them.
    crowded: float | None = None
    while True:
        rows, normalized, reached, finished = _listed(partitions, evaluate, start, limit)
        least, following = max(evaluate.least, 0.0), evaluate.following
        if finished:
            if following is not None:
                if following > reached:
                    rows = np.unique(np.concatenate([rows, evaluate.next_row]), axis=0)
                return rows
            if reached >= top:
                return rows
            width = 8 * max(reached - least, width)
            start = least + width
        elif reached < start * (1 - 1e-9):
            start = reached
        elif (
            following is not None
            and following != crowded
            and following - _clear_of_ties(values, following)
            > least + evaluate.tie_width(least)
        ):
            # Too many tie as the runner-up. One of them is known, and is enough.
            start = following - _clear_of_ties(values, following)
            crowded = following
        else:
            before = evaluate.least
            if not smallest:
                _end_with_finest(partitions, evaluate, rows, normalized)
            # Every search that fails lowers the least value.
            while not _none_below(partitions, evaluate, evaluate.least):
                pass
            if evaluate.least == before:
                tied = rows[normalized <= before + evaluate.tie_width(before)]
                known = np.concatenate([evaluate.least_row, tied])
                _end_with_some_ties(partitions, evaluate, known, smallest, limit)
            # A lower value turned up, with which others may not tie.
            start, crowded = evaluate.following or evaluate.least, None


def _clear_of_ties(values: PartitionPhi, value: float) -> float:
    """Return how far below a value the threshold has to be to leave out its ties."""
    threshold = Threshold(value, values.weight)
    slack = max(threshold.prices(terms)[1] for terms in values.directions)
    return 3 * slack / float(values.weight[values.weight > 0].min())


def _below(
    partitions: Partitions, values: PartitionPhi, threshold: Threshold
) -> Iterator[NDArray[np.intp]]:
    """Yield every partition up to the threshold in some direction, in batches."""
    for terms in values.directions:
        for rows in partitions.below(terms, threshold):
            if len(rows):
                yield rows


def _none_below(partitions: Partitions, evaluate: _Evaluator, value: float) -> bool:
    """Whether no normalized φ is below a value by more than rounding can explain.

    The value is at most the least one so far. The search ends if it finds a lower one
    than that, which ``evaluate`` then has as the least.
    """
    values, least = evaluate.values, evaluate.least
    threshold = Threshold(value, values.weight, strict=True)
    for rows in _below(partitions, values, threshold):
        evaluate(rows)
        if evaluate.least < least:
            return False
    return True


def _end_with_finest(
    partitions: Partitions,
    evaluate: _Evaluator,
    rows: NDArray[np.intp],
    normalized: NDArray[np.float64],
) -> None:
    """End the search if the partition that severs the most connections wins a tie.

    It has the largest φ of all that tie. This looks for one of ``rows`` that ties too,
    and makes sure that no normalized φ is too low to tie with that of the finest.
    """
    finest = partitions.finest[None]
    width = evaluate.tie_width(evaluate.least)
    most = evaluate.least + width
    others = (normalized <= most) & (rows != finest).any(axis=1)
    if evaluate.least <= 0 or not others.any():
        return
    (value,) = evaluate(finest)
    if value <= most and _none_below(partitions, evaluate, value - width):
        raise _StopError(np.concatenate([finest, rows[others][:1]]))


def _end_with_some_ties(
    partitions: Partitions,
    evaluate: _Evaluator,
    ties: NDArray[np.intp],
    smallest: bool,
    limit: int,
) -> None:
    """End the search with the partitions over which φ is the largest of all that tie.

    This returns only if it finds a lower normalized φ.

    Parameters
    ----------
    partitions : Partitions
        The partitions to search.
    evaluate : _Evaluator
        Holds the least normalized φ.
    ties : numpy.ndarray
        Some of the partitions that tie with the least. One of them is added to the
        result, showing that the minimum is not unique.
    smallest : bool
        Whether to look for the smallest φ instead.
    limit : int
        How many partitions to list before the list ends.

    Notes
    -----
    Partitions with the same normalized φ differ in φ as in its maximum possible value
    b. Let r be the least normalized φ and m the largest maximum found so far. For a
    small ε > 0, the partitions with :math:`φ + εm \\le (r + ε) b` are those that tie and
    have :math:`b \\ge m`, and few others. They are listed until none has a larger b.
    With −ε instead of ε, those that tie and have :math:`b \\le m` are listed.
    """
    values, least = evaluate.values, evaluate.least
    width = evaluate.tie_width(least)
    most = least + width
    sign = -1 if smallest else 1
    greatest = float(values.maximum(partitions.finest[None])[0])
    # ε is large enough to tell the maxima apart in spite of rounding, and of the small
    # differences between values that tie.
    epsilon = _clear_of_ties(values, most) + 2 * width * greatest
    threshold = Threshold(most + sign * epsilon, values.weight)
    rows = _simple(partitions, values, threshold)
    ties = np.concatenate([ties, rows[evaluate(rows) <= most]])
    maxima = sign * values.maximum(ties)
    other, best = ties[[maxima.argmin()]], float(maxima.max())

    def tied(maximum: float) -> Iterator[NDArray[np.intp]]:
        """Yield the partitions that tie and have this maximum or a better one."""
        threshold.distance = epsilon * maximum
        for rows in _below(partitions, values, threshold):
            tie = evaluate(rows) <= most
            tie &= sign * values.maximum(rows) >= maximum
            if tie.any():
                yield rows[tie]

    # φ can tie although the maxima differ by this much.
    close = 2 * WEAK_TOLERANCE * greatest
    while (rows := next(tied(best + close), None)) is not None:
        best = float((sign * values.maximum(rows)).max())
    found, n_found = [other], 0
    for rows in tied(best - close):
        found.append(rows)
        n_found += len(rows)
        # The same partitions can be listed for each direction.
        if n_found > limit * len(values.directions):
            break
    if evaluate.least < least:
        return
    rows = np.unique(np.concatenate(found), axis=0)
    if len(rows) == 1:
        # The others are too close to the minimum to tell them apart here, but don't tie.
        rows = np.concatenate([rows, evaluate.next_row])
    raise _StopError(rows)


def _listed(
    partitions: Partitions, evaluate: _Evaluator, start: float, limit: int
) -> tuple[NDArray[np.intp], NDArray[np.float64], float, bool]:
    """List the partitions up to a threshold, which falls with the runner-up's value.

    Returns
    -------
    rows : numpy.ndarray
        The partitions.
    normalized : numpy.ndarray
        The normalized φ of each.
    reached : float
        The final threshold.
    finished : bool
        Whether they are all partitions up to there. It is false if there are too
        many, or if the threshold fell so far that it is better to start again.
    """
    values = evaluate.values
    threshold = Threshold(start, values.weight)
    found: list[tuple[NDArray[np.intp], NDArray[np.float64]]] = []
    finished = True
    for terms in values.directions:
        n_listed = 0
        for rows in partitions.below(terms, threshold):
            if not len(rows):
                continue
            found.append((rows, evaluate(rows)))
            if evaluate.following is not None:
                threshold.value = min(threshold.value, evaluate.following)
            n_listed += len(rows)
            lowered = threshold.value < 0.99 * start
            if n_listed > limit or (n_listed > MAX_NEAR and lowered):
                finished = False
                break
        if not finished:
            break
    rows = np.concatenate([rows for rows, _ in found])
    normalized = np.concatenate([values for _, values in found])
    if len(values.directions) > 1:
        rows, first = np.unique(rows, axis=0, return_index=True)
        normalized = normalized[first]
    reached = threshold.value
    allowance = 2 * values.rounding + evaluate.tie_width(reached)
    keep = normalized <= reached + allowance
    return rows[keep], normalized[keep], reached, finished


def _lowest(
    partitions: Partitions, values: PartitionPhi, row: NDArray[np.intp]
) -> NDArray[np.intp]:
    """Return a partition with the lowest φ relative to its maximum, up to rounding.

    Lower and lower values are followed from a partition over which φ is not positive,
    until none is lower by more than rounding can explain.
    """
    value = float(values.phi(row[None])[0] / values.maximum(row[None])[0])

    def lower() -> Iterator[tuple[NDArray[np.intp], PhiTerms, float]]:
        threshold = Threshold(min(value, 0.0), values.weight, strict=True)
        for terms in values.directions:
            _, slack = threshold.prices(terms)
            yield partitions.simple(terms, threshold), terms, slack
            for rows in partitions.below(terms, threshold):
                yield rows, terms, slack

    improved = True
    while improved:
        improved = False
        for rows, terms, slack in lower():
            if not len(rows):
                continue
            normalized = terms.phi(rows) / values.maximum(rows)
            k = int(normalized.argmin())
            if normalized[k] < value + slack:
                row, value, improved = rows[k], float(normalized[k]), True
                break
    return row


__all__ = [
    "MechanismPartitions",
    "Partitions",
    "SystemPartitions",
    "Threshold",
    "minimum_partitions",
]
