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

where π is the selectivity, U is the set of all sources and :math:`f_i` is the
factor of target i. The maximum possible φ, by which it is normalized (Eqs. 23
and 43), is a sum over the targets too, :math:`\\sum_i b(A_i)`, where b(A) is the
number of sources outside A if they are binary.

The terms are tabulated for every target and every set of sources. Their sum has a
known rounding error. Where that error could matter, φ is computed again from exact
fractions: a stored probability is an integer divided by a power of two, so means,
products and ratios of probabilities are fractions too. φ is zero only if the
fraction is one.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

UNIT_ROUNDOFF = 2.0**-53
"""Largest relative error of one floating-point operation."""

EXACT_BELOW = 1e-6
"""φ below this, times the selectivity, is computed from exact fractions."""


class ExactRatio(Protocol):
    """Computes exactly by what factor a target's probability changes."""

    def __call__(self, target: int, kept: int) -> tuple[int, int]:
        """Return the ratio of the unpartitioned to the partitioned probability.

        Parameters
        ----------
        target : int
            The number of the target.
        kept : int
            The sources from which it keeps its connection, as a bitmask.

        Returns
        -------
        tuple[int, int]
            Two integers whose ratio is that of the probabilities.
        """
        ...


def _certain(target: int, kept: int) -> tuple[int, int]:  # noqa: ARG001
    """Return the exact ratio of a probability to itself, for every target."""
    return 1, 1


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
        How far a sum of one term per target can be off.
    exact_ratio : ExactRatio
        Computes the ratio of the unpartitioned to the partitioned probability of a
        target without rounding.
    """

    def __init__(
        self,
        table: NDArray[np.float64],
        selectivity: float,
        rounding: float,
        exact_ratio: ExactRatio,
    ) -> None:
        self.table = table
        self.selectivity = selectivity
        self.rounding = rounding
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
        factors : numpy.ndarray
            Shape ``(targets, 2**sources)``. Entry ``[i, kept]`` is the probability
            of target i's state when it keeps its connections from ``kept``. All of
            them must be positive.
        selectivity : float
            The selectivity π.
        n_roundings : int
            The largest number of rounded operations by which a factor was averaged.
        exact_ratio : ExactRatio
            Computes the ratio of a target's factors without rounding.
        """
        table = selectivity * np.log2(factors[:, -1:] / factors)
        # A ratio has the roundings of two averages and of the division. The logarithm,
        # the product and the sum are off by a few times the last digit of their values.
        n = len(factors)
        ratios = selectivity * n * (2 * n_roundings + 2) / math.log(2)
        sums = (n + 8) * float(np.abs(table).max(axis=1).sum())
        return cls(table, selectivity, UNIT_ROUNDOFF * (ratios + sums), exact_ratio)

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
        return self.table[np.arange(len(self.table)), rows].sum(axis=1)

    def exact_phi(self, rows: NDArray[np.integer]) -> NDArray[np.float64]:
        """Return φ over each partition, correct to the last digits.

        It is zero only if the partition leaves the probability unchanged.
        """
        targets = np.arange(len(self.table))
        numbers = self._numbers[targets, rows]
        if not numbers.all():
            for target in targets[(numbers == 0).any(axis=0)].tolist():
                kept = rows[numbers[:, target] == 0, target]
                for mask in np.unique(kept).tolist():
                    self._numbers[target, mask] = self._number(target, mask)
            numbers = self._numbers[targets, rows]
        # The order of the ratios doesn't matter.
        numbers.sort(axis=1)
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

    def _phi_of_product(self, numbers: list[int]) -> float:
        """Return φ if the probability changes by the product of these ratios."""
        intact = math.prod([self._ratios[number - 1][0] for number in numbers])
        cut = math.prod([self._ratios[number - 1][1] for number in numbers])
        change = intact - cut
        if not change:
            return 0.0
        if 2 * abs(change) < cut:
            bits = math.log1p(change / cut) / math.log(2)
        elif abs(intact.bit_length() - cut.bit_length()) < 1000:
            bits = math.log2(intact / cut)
        else:
            # The quotient could be out of range.
            bits = math.log2(intact) - math.log2(cut)
        # A φ that is too small for a float must not become zero.
        return self.selectivity * bits or math.copysign(math.ulp(0.0), change)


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

    @property
    def uncertain_below(self) -> float:
        """The φ below which :meth:`phi` isn't accurate enough."""
        return max(self.rounding, EXACT_BELOW * self.selectivity)


__all__ = ["EXACT_BELOW", "UNIT_ROUNDOFF", "ExactRatio", "PartitionPhi", "PhiTerms"]
