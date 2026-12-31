"""φ over any partition as a sum of one term per unit, and its exact value.

Call the units at the earlier end of the connections *sources* and those at the
later end *targets*: from mechanism to purview for effects, and from purview to
mechanism for causes. In a system every unit is both. The partitioned probability
is a product of one factor per target, and a target's factor depends only on the
set of sources :math:`A_i` from which target i keeps its connection (Albantakis et
al. 2023, Eqs. 16-21 and 39). So φ over a partition θ, before negative values are
set to zero, is a sum over the targets:

.. math::
    φ(θ) = \\sum_i a_i(A_i), \\qquad
    a_i(A) = π \\log_2 \\frac{f_i(U)}{f_i(A)},

where π is the selectivity, U is the set of all sources, and :math:`f_i` is the
factor of target i. The maximum possible φ, by which it is normalized (Eqs. 23
and 43), is a sum over the targets too, :math:`\\sum_i b(A_i)`, where b(A) is the
number of sources outside A if they are binary.

The terms are tabulated for every target and every set of sources. Their sum has a
known rounding error. Where that error could matter, φ is computed again from exact
fractions: a stored probability is an integer divided by a power of two, so means,
products, and ratios of probabilities are fractions too. φ is zero if the fraction is
one, or so close to one that only the storage of the probabilities can make the
difference (:func:`negligible_change`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from collections.abc import Collection
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi import utils
from pyphi.cache import cache
from pyphi.direction import Direction
from pyphi.formalism._ranking import storage_error

UNIT_ROUNDOFF = 2.0**-53
"""Largest relative error of one floating-point operation."""

EXACT_BELOW = 1e-6
"""φ below this, times the selectivity, is computed from exact fractions."""

MAX_NEGLIGIBLE = 1e-13
"""A partition that changes the logarithm of the probability by more always counts."""

_MANY_ROWS = 100
"""Partition count above which methods with higher startup cost pay off."""


type ExactRatio = Callable[[int, int], tuple[int, int]]
"""Computes exactly by what factor a target's probability changes.

The arguments are the number of the target and the sources from which it keeps its
connection, as a bitmask. The ratio of the two integers is that of the unpartitioned to
the partitioned probability.
"""


def _certain(target: int, kept: int) -> tuple[int, int]:  # noqa: ARG001
    """Return the exact ratio of a probability to itself, for every target."""
    return 1, 1


class TargetFactors:
    """The probability of each target's state, by the sources that it keeps.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview, ascending. For the whole system, both are its
        units.
    state : tuple[int, ...]
        The specified state of the purview.

    Notes
    -----
    Every input that a target does not keep is averaged over, whether or not it is one
    of the sources.
    """

    def __init__(
        self,
        system: Any,
        direction: Direction,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        state: tuple[int, ...],
    ) -> None:
        current = utils.state_of(mechanism, system.state)
        sources, targets = direction.order(mechanism, purview)
        given, own = direction.order(current, state)
        self._tables = system._unit_tables(direction)
        self._sources = tuple(zip(sources, given, strict=True))
        self._targets = tuple(zip(targets, own, strict=True))

    @property
    def roundings(self) -> int:
        """The largest number of rounded operations behind an entry of :meth:`table`."""
        return self._tables.roundings

    def table(self) -> NDArray[np.float64]:
        """Return the probabilities, rounded, for every set of sources.

        Returns
        -------
        numpy.ndarray
            Shape ``(targets, 2**sources)``. Entry ``[i, kept]`` is the probability of
            target i's state when it keeps its connections from the sources in the
            bitmask ``kept``. The product of one entry per target is the partitioned
            probability of Albantakis et al. (2023), Eqs. 17, 18, and 39.
        """
        given = dict(self._sources)
        table = np.empty((len(self._targets), *(2,) * len(given)))
        for row, (unit, state) in zip(table, self._targets, strict=True):
            cells, inputs = self._tables.subsets(unit, state, given)
            # A source that is not an input makes no difference. The last axis stands for
            # the least significant bit.
            row[...] = cells.reshape([2 if s in inputs else 1 for s in reversed(given)])
        return table.reshape(len(table), -1)

    def table_over_inputs(
        self, target: int
    ) -> tuple[NDArray[np.float64], tuple[int, ...]]:
        """Return the probability of one target's state for every set of its inputs.

        This is its row of :meth:`table` without the sources that do not affect it.

        Returns
        -------
        table : numpy.ndarray
            Entry ``kept`` is the probability if the target keeps the inputs in the
            bitmask ``kept``.
        inputs : tuple[int, ...]
            The inputs, in the order of the bits, by their number among the sources.
        """
        unit, state = self._targets[target]
        cells, inputs = self._tables.subsets(unit, state, dict(self._sources))
        numbers = {source: i for i, (source, _) in enumerate(self._sources)}
        return cells, tuple(numbers[source] for source in inputs)

    def smallest(self) -> float:
        """Return the smallest entry of :meth:`table`, without computing all of it."""
        given = dict(self._sources)
        return min(
            float(self._tables.subsets(unit, state, given)[0].min())
            for unit, state in self._targets
        )

    def storage_error(self, selectivity: float) -> float:
        """Return how much storing the probabilities can change normalized φ."""
        return storage_error(selectivity, self.smallest())

    def ratio(self, target: int, kept: int) -> tuple[int, int]:
        """Return the exact ratio of the entries for all sources and for ``kept``.

        This is an :data:`ExactRatio`.
        """
        unit, state = self._targets[target]
        whole = self._tables.fraction(unit, state, dict(self._sources))
        left = [pair for i, pair in enumerate(self._sources) if kept >> i & 1]
        part = self._tables.fraction(unit, state, dict(left))
        return whole[0] * part[1], whole[1] * part[0]


def log2_ratio(numerator: int, denominator: int) -> float:
    """Return the binary logarithm of a ratio of integers, correct to the last digits."""
    change = numerator - denominator
    if 2 * abs(change) < denominator:
        return math.log1p(change / denominator) / math.log(2)
    if abs(numerator.bit_length() - denominator.bit_length()) < 1000:
        return math.log2(numerator / denominator)
    # The quotient could be out of range.
    return math.log2(numerator) - math.log2(denominator)


def information_lost(
    factors: NDArray[np.float64], exact_ratio: ExactRatio
) -> NDArray[np.float64]:
    """Return how much less probable each target's state becomes if connections are cut.

    Parameters
    ----------
    factors : numpy.ndarray
        Shape ``(targets, sets)``. Entry ``[i, kept]`` is the probability of target i's
        state when it keeps its connections from ``kept``, and the last entry of a row is
        the one with all connections. All of them are positive, but they can be too small
        for a float.
    exact_ratio : ExactRatio
        Computes the ratio of a target's factors without rounding.

    Returns
    -------
    numpy.ndarray
        The binary logarithm of the ratio of the last entry in the row to each entry.
    """
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        bits = np.log2(factors[:, -1:] / factors)
    # Floats below the smallest normal one have fewer digits.
    small = factors.min(axis=1) < numerics.SMALLEST_NORMAL
    for target in np.flatnonzero(small).tolist():
        ratios = (exact_ratio(target, kept) for kept in range(factors.shape[1]))
        bits[target] = [log2_ratio(*ratio) for ratio in ratios]
    return bits


def negligible_change(smallest: float) -> float:
    """Return up to which change of the logarithm of the probability φ is zero.

    Most probabilities are rounded when stored, so a partition that makes no difference
    in theory can still change the probability slightly. The limit is the largest
    change attributable to storage rounding. It is at most :data:`MAX_NEGLIGIBLE`,
    because the probability of a very improbable state can also be stored exactly.

    Parameters
    ----------
    smallest : float
        The smallest probability of a target's state.
    """
    return min(storage_error(1.0, smallest), MAX_NEGLIGIBLE)


def rounding_error(
    largest: NDArray[np.float64], selectivity: float, n_roundings: int, smallest: float
) -> float:
    """Return how far a sum of one term per target can be from exact φ.

    Parameters
    ----------
    largest : numpy.ndarray
        For each target, the largest absolute value of :func:`information_lost`.
    selectivity : float
        The selectivity π, which scales every term.
    n_roundings : int
        The largest number of rounded operations by which a probability was averaged.
    smallest : float
        The smallest probability of a target's state.
    """
    # A ratio has the roundings of two averages and of the division. The logarithm, the
    # product and the sum are off by a few times the last digit of their values.
    n = len(largest)
    ratios = n * (2 * n_roundings + 2) / math.log(2)
    sums = (n + 8) * float(largest.sum())
    rounding = UNIT_ROUNDOFF * (ratios + sums)
    # Exact φ is zero up to the negligible change.
    return selectivity * (rounding + negligible_change(smallest))


def _phi_of_change(bits: float, selectivity: float) -> float:
    """Return φ if a partition changes the logarithm of the probability by ``bits``.

    If φ is closer to zero than the smallest normal float, it is replaced by that float
    with the same sign, so that dividing it by a number of connections does not make it
    zero.
    """
    size = max(selectivity * abs(bits), numerics.SMALLEST_NORMAL)
    return math.copysign(size, bits)


def exact_phi(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
    selectivity: float,
    severed: Collection[tuple[int, int]],
) -> float:
    """Return φ over one partition, before a negative value is set to zero.

    Parameters
    ----------
    system, direction, mechanism, purview, state
        As for :class:`TargetFactors`.
    selectivity : float
        The probability of ``state`` in the cause or effect repertoire. If it is zero,
        so is φ.
    severed : collection of tuple[int, int]
        The connections that the partition severs, each as its source and its target.
    """
    if not selectivity:
        return 0.0
    factors = TargetFactors(system, direction, mechanism, purview, state)
    sources, targets = direction.order(mechanism, purview)
    intact = cut = 1
    for number, target in enumerate(targets):
        kept = sum(
            1 << i for i, source in enumerate(sources) if (source, target) not in severed
        )
        numerator, denominator = factors.ratio(number, kept)
        intact *= numerator
        cut *= denominator
    bits = log2_ratio(intact, cut)
    # The limit takes longer to find than φ, so it is found only if it can matter.
    change = abs(bits)
    if change <= MAX_NEGLIGIBLE and change <= negligible_change(factors.smallest()):
        return 0.0
    return _phi_of_change(bits, selectivity)


def _distinct_rows(
    rows: NDArray[np.integer], bound: int
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return where each distinct row is first, and which of them each row equals.

    The entries must be nonnegative and less than ``bound``.
    """
    # Read each row as the digits of one integer. If the next digit could be too much
    # for it, number the distinct integers first.
    codes, largest = np.zeros(len(rows), dtype=np.int64), 1
    for column in rows.T:
        if largest * bound >= 2**62:
            codes, largest = np.unique(codes, return_inverse=True)[1], len(rows)
        codes, largest = codes * bound + column, largest * bound
    _, first, which = np.unique(codes, return_index=True, return_inverse=True)
    return first, which


class PhiTerms:
    """φ in one direction, as a sum of one term per target.

    Parameters
    ----------
    table : numpy.ndarray
        Shape ``(targets, 2**sources)``. Entry ``[i, kept]`` is the term of target i
        when it keeps its connections from the sources in the bitmask ``kept``.
    selectivity : float
        The selectivity π, which scales every term.
    rounding : float
        How far :meth:`phi` can be from :meth:`exact_phi`.
    exact_ratio : ExactRatio
        Computes the ratio of the unpartitioned to the partitioned probability of a
        target without rounding.
    smallest : float, optional
        The smallest probability of a target's state in the terms.
    """

    def __init__(
        self,
        table: NDArray[np.float64],
        selectivity: float,
        rounding: float,
        exact_ratio: ExactRatio,
        smallest: float = 1.0,
    ) -> None:
        self.table = table
        self.selectivity = selectivity
        self.rounding = rounding
        self.storage_error = storage_error(selectivity, smallest)
        self._negligible = negligible_change(smallest)
        self._exact_ratio = exact_ratio
        # Many partitions multiply the same ratios. So each ratio, in lowest terms, gets
        # a number, from one on, and φ is computed once for each product of ratios.
        self._ratios = [(1, 1)]
        self._number_of_ratio = {(1, 1): 1}
        self._numbers = np.zeros(table.shape, dtype=np.int32)

    @classmethod
    def from_factors(
        cls,
        factors: NDArray[np.float64],
        selectivity: float,
        n_roundings: int,
        exact_ratio: ExactRatio,
    ) -> PhiTerms:
        """Return the terms that belong to the targets' factors.

        Parameters
        ----------
        factors, exact_ratio
            As for :func:`information_lost`, with the sets of sources as bitmasks.
        selectivity : float
            The selectivity π.
        n_roundings : int
            The largest number of rounded operations by which a factor was averaged.
        """
        bits = information_lost(factors, exact_ratio)
        largest = np.abs(bits).max(axis=1)
        smallest = float(factors.min())
        rounding = rounding_error(largest, selectivity, n_roundings, smallest)
        return cls(selectivity * bits, selectivity, rounding, exact_ratio, smallest)

    @classmethod
    def zero(cls, n_targets: int, n_sets: int) -> PhiTerms:
        """Return terms of zero, for a state that is impossible.

        Parameters
        ----------
        n_targets, n_sets : int
            The number of targets and of sets of sources.
        """
        return cls(np.zeros((n_targets, n_sets)), 0.0, 0.0, _certain)

    def phi(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each partition, before negative values are set to zero."""
        if len(rows) < _MANY_ROWS:
            return self.table[np.arange(len(self.table)), rows].sum(axis=1)
        phi = np.zeros(len(rows))
        for terms, kept in zip(self.table, rows.T, strict=True):
            phi += terms.take(kept)
        return phi

    def exact_phi(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each partition, correct to the last digits.

        It is zero if the partition leaves the probability unchanged, apart from how the
        probabilities are stored.
        """
        targets = np.arange(len(self.table))
        numbers = self._numbers[targets, rows]
        if not numbers.all():
            row, target = np.nonzero(numbers == 0)
            kept = rows[row, target].tolist()
            for place in set(zip(target.tolist(), kept, strict=True)):
                self._numbers[place] = self._number(*place)
            numbers = self._numbers[targets, rows]
        # The order of the ratios doesn't matter.
        numbers.sort(axis=1)
        if len(rows) < _MANY_ROWS:
            products = list(map(tuple, numbers.tolist()))
            phi = {product: self._phi_of_product(product) for product in set(products)}
            return np.array([phi[product] for product in products])
        first, products = _distinct_rows(numbers, len(self._ratios) + 1)
        phi = [self._phi_of_product(product) for product in numbers[first].tolist()]
        return np.array(phi, dtype=float)[products]

    def _number(self, target: int, kept: int) -> int:
        """Return the number of the exact ratio of a target's factors."""
        intact, cut = self._exact_ratio(target, kept)
        divisor = math.gcd(intact, cut)
        ratio = intact // divisor, cut // divisor
        number = self._number_of_ratio.get(ratio)
        if number is None:
            self._ratios.append(ratio)
            self._number_of_ratio[ratio] = number = len(self._ratios)
        return number

    def _phi_of_product(self, numbers: Sequence[int]) -> float:
        """Return φ if the probability changes by the product of these ratios."""
        intact = math.prod([self._ratios[number - 1][0] for number in numbers])
        cut = math.prod([self._ratios[number - 1][1] for number in numbers])
        bits = log2_ratio(intact, cut)
        if abs(bits) <= self._negligible:
            return 0.0
        return _phi_of_change(bits, self.selectivity)

    @property
    def uncertain_below(self) -> float:
        """The φ below which :meth:`phi` is not accurate enough."""
        return max(self.rounding, EXACT_BELOW * self.selectivity)


def phi_terms(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
    selectivity: float,
) -> PhiTerms:
    """Return the terms of φ in one direction, for one specified state.

    Parameters
    ----------
    system, direction, mechanism, purview, state
        As for :class:`TargetFactors`.
    selectivity : float
        The probability of ``state`` in the cause or effect repertoire.
    """
    if not selectivity:
        # An impossible state makes φ zero over every partition.
        sources, targets = direction.order(mechanism, purview)
        return PhiTerms.zero(len(targets), 2 ** len(sources))
    factors = TargetFactors(system, direction, mechanism, purview, state)
    return PhiTerms.from_factors(
        factors.table(), selectivity, factors.roundings, factors.ratio
    )


@cache(maxsize=64)
def severed_weight(alphabet_sizes: tuple[int, ...]) -> NDArray[np.float64]:
    """Return what a target adds to the maximum possible φ for each set it keeps.

    This is the sum of log₂ of the number of states over the sources that it loses
    (Albantakis et al. 2023, Eqs. 23 and 43), which for binary sources is their number.

    Parameters
    ----------
    alphabet_sizes : tuple[int, ...]
        The number of states of each source.
    """
    weight = np.zeros(1)
    for size in alphabet_sizes:
        weight = np.concatenate([weight + math.log2(size), weight])
    weight.setflags(write=False)
    return weight


class PartitionPhi:
    """φ and normalized φ over partitions, the least of one or two directions.

    φ of a mechanism has one direction. φ of a system is the lesser of the values for
    its cause and its effect.

    Parameters
    ----------
    directions : Sequence[PhiTerms]
        φ in each direction that counts.
    weight : numpy.ndarray
        For each set of kept sources, what a target adds to the maximum possible φ.
    """

    def __init__(
        self, directions: Sequence[PhiTerms], weight: NDArray[np.float64]
    ) -> None:
        self.directions = tuple(directions)
        self.weight = weight
        self.selectivity = max(terms.selectivity for terms in self.directions)
        self.rounding = max(terms.rounding for terms in self.directions)
        self.storage_error = max(terms.storage_error for terms in self.directions)

    def phi(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each partition, before negative values are set to zero.

        Parameters
        ----------
        rows : numpy.ndarray
            One row for each partition: the sources that each target keeps, as
            bitmasks.
        """
        values = self.directions[0].phi(rows)
        for terms in self.directions[1:]:
            np.minimum(values, terms.phi(rows), out=values)
        return values

    def maximum(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return the maximum possible φ over each partition."""
        return self.weight[rows].sum(axis=1)

    def exact_phi(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each partition, correct to the last digits."""
        values = self.directions[0].exact_phi(rows)
        for terms in self.directions[1:]:
            np.minimum(values, terms.exact_phi(rows), out=values)
        return values

    def by_direction(
        self, rows: NDArray[np.integer], *, exact: bool
    ) -> NDArray[np.float64]:
        """Return φ in each direction, one row for each, over each partition.

        ``exact`` is whether to compute it as :meth:`exact_phi` does.
        """
        return np.array(
            [
                terms.exact_phi(rows) if exact else terms.phi(rows)
                for terms in self.directions
            ]
        )

    @property
    def uncertain_below(self) -> float:
        """The φ below which :meth:`phi` is not accurate enough."""
        return max(terms.uncertain_below for terms in self.directions)


__all__ = [
    "EXACT_BELOW",
    "MAX_NEGLIGIBLE",
    "UNIT_ROUNDOFF",
    "ExactRatio",
    "PartitionPhi",
    "PhiTerms",
    "TargetFactors",
    "exact_phi",
    "information_lost",
    "log2_ratio",
    "negligible_change",
    "phi_terms",
    "rounding_error",
    "severed_weight",
]
