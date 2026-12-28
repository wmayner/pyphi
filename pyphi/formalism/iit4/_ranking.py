"""The minimum partition among partitions with known φ, its ties and its margin.

The minimum partition is the one with the least normalized φ (Albantakis et al.
2023, Eqs. 24 and 44). If several partitions tie, the rules in the configuration
(``mip_tie_resolution`` and ``sia_tie_resolution``) are applied one after the other.

*When two values tie.* φ is a real number, and it is computed from transition
probabilities that are stored as floats. Two partitions with the same φ in theory can
then have slightly different values. For example, 0.3 and 1 - 0.7 are stored
differently. So two values tie if they differ by no more than the storage of the
probabilities can explain (:func:`ties`). Zero ties only with zero: a partition that
changes nothing shows that a mechanism or system is reducible, and one that changes
very little doesn't.

*How exactly the values are known.* The tabulated φ of a partition has a rounding
error that can be larger than what separates a tie from a small difference. Partitions
whose tabulated values are that close are therefore computed from exact fractions
(:meth:`~pyphi.formalism.iit4._phi_terms.PartitionPhi.exact_phi`) before they are
compared.

*What is returned.* :class:`MinimumPartition` has φ over the minimum partition of a
mechanism or a system. Its ties, its margin and the runner-up are worked out from the
ranking when they are asked for. If φ is zero over some partition, the mechanism or
system is reducible. Any such partition shows it, and only one is returned.
"""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from collections.abc import Sequence
from typing import Any
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ._phi_terms import PartitionPhi

RELATIVE_TOLERANCE = 1e-14
"""Relative difference up to which two values tie."""

STORAGE_TOLERANCE = 5e-16
"""Difference up to which two values tie, as a multiple of the selectivity.

Storing a probability changes its logarithm by about this much. The effect on a small
φ is much larger in relative terms, so the limit is :data:`WEAK_TOLERANCE` there.
"""

WEAK_TOLERANCE = 1e-6
"""Largest relative difference that :data:`STORAGE_TOLERANCE` may allow."""

PARTITION_RULES = frozenset(
    {
        "NORMALIZED_PHI",
        "NEGATIVE_NORMALIZED_PHI",
        "SIGNED_NORMALIZED_PHI",
        "PHI",
        "NEGATIVE_PHI",
        "PARTITION_LEX",
    }
)
"""The rules for ties that :meth:`Ranking.minimum` applies."""


def prefers_largest_phi(rules: Sequence[str]) -> bool:
    """Whether the largest φ decides among partitions that tie in normalized φ."""
    further = [rule for rule in rules if not rule.endswith("NORMALIZED_PHI")]
    return further[:1] == ["NEGATIVE_PHI"] and "NEGATIVE_NORMALIZED_PHI" not in rules


def tie_width(least: float, selectivity: float) -> float:
    """Return the difference up to which a value ties with the least one."""
    size = abs(least)
    storage = min(STORAGE_TOLERANCE * selectivity, WEAK_TOLERANCE * size)
    return max(RELATIVE_TOLERANCE * size, storage)


def ties[T: (float, NDArray[np.float64])](
    values: T, least: float, selectivity: float
) -> Any:
    """Return whether values tie with the least one.

    Parameters
    ----------
    values : float or numpy.ndarray
        The values of φ or normalized φ to compare.
    least : float
        The least value.
    selectivity : float
        The selectivity, by which φ is scaled.

    Returns
    -------
    bool or numpy.ndarray
        For each value, whether it has the same sign as ``least`` and exceeds it by at
        most :func:`tie_width`. Zero ties only with zero.
    """
    if not (least and math.isfinite(least)):
        return values == least
    return (np.sign(values) == np.sign(least)) & (
        values - least <= tie_width(least, selectivity)
    )


class Ranking:
    """Partitions ranked by φ.

    Parameters
    ----------
    values : PartitionPhi
        Computes φ over partitions.
    rows : numpy.ndarray
        One row for each partition: the sources that each target keeps, as bitmasks.
    maximum : numpy.ndarray, optional
        The maximum possible φ over each partition, if it is known already.

    Attributes
    ----------
    phi : numpy.ndarray
        φ over each partition, before negative values are set to zero.
    normalized_phi : numpy.ndarray
        ``phi`` divided by the maximum possible φ over the partition.
    """

    def __init__(
        self,
        values: PartitionPhi,
        rows: NDArray[np.integer],
        maximum: NDArray[np.float64] | None = None,
    ) -> None:
        self.rows = rows
        self.phi = values.phi(rows)
        self._maximum = values.maximum(rows) if maximum is None else maximum
        self.normalized_phi = self.phi / self._maximum
        self._values = values
        self._exact = np.zeros(len(rows), dtype=bool)

    @classmethod
    def of_table(
        cls,
        values: PartitionPhi,
        rows: NDArray[np.integer],
        maximum: NDArray[np.float64] | None = None,
        *,
        stop: bool,
    ) -> Ranking:
        """Rank every partition of a table.

        If ``stop`` is true and φ is zero or negative over some partition, only the
        first such partition is ranked. The other parameters are those of the class.
        """
        ranking = cls(values, rows, maximum)
        first = ranking.first_reducible() if stop else None
        # If it is the last partition, all the others have been looked at.
        if first is None or first + 1 == len(rows):
            return ranking
        return cls(values, rows[[first]])

    def _refine(self, rows: NDArray[np.intp], *, signed: bool = True) -> None:
        """Compute φ of some partitions from exact fractions.

        If ``signed`` is false, negative values count as zero, so the partitions where φ
        is certainly negative are left out.
        """
        wanted = ~self._exact[rows]
        if not signed:
            wanted &= self.phi[rows] >= -self._values.rounding
        rows = rows[wanted]
        if len(rows):
            self._exact[rows] = True
            self.phi[rows] = self._values.exact_phi(self.rows[rows])
            self.normalized_phi[rows] = self.phi[rows] / self._maximum[rows]

    def _scores(self, rule: str) -> NDArray[np.float64]:
        """Return the values that a rule for ties makes as small as possible."""
        scores = self.normalized_phi if "NORMALIZED" in rule else self.phi
        if rule != "SIGNED_NORMALIZED_PHI":
            scores = np.maximum(scores, 0.0)
        return -scores if rule.startswith("NEGATIVE") else scores

    def _near(self, scores: NDArray[np.float64], value: float) -> NDArray[np.bool_]:
        """Return which scores could tie with a value, or be below it."""
        width = 2 * self._values.rounding + tie_width(value, self._values.selectivity)
        return scores <= value + width

    def _least(self, rule: str, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return the partitions with the least score, all of them if several tie."""
        scores = self._scores(rule)[rows]
        close = rows[self._near(scores, float(scores.min()))]
        if len(close) == 1:
            return close
        self._refine(close, signed=rule == "SIGNED_NORMALIZED_PHI")
        scores = self._scores(rule)[close]
        return close[ties(scores, float(scores.min()), self._values.selectivity)]

    def first_reducible(self) -> int | None:
        """Return the first partition over which φ is zero or negative, if any."""
        rounding = self._values.rounding
        for row in np.flatnonzero(self.phi <= rounding).tolist():
            if self.phi[row] >= -rounding:
                self._refine(np.array([row]))
            if self.phi[row] <= 0:
                return row
        return None

    def minimum(
        self,
        rules: Sequence[str],
        lex_keys: Callable[[NDArray[np.intp]], Sequence[Any]],
    ) -> NDArray[np.intp]:
        """Return the minimum partitions, in the order of :attr:`rows`.

        Parameters
        ----------
        rules : Sequence[str]
            The rules for ties, of those in :data:`PARTITION_RULES`. Each is applied to
            the partitions that tie under the ones before.
        lex_keys : Callable[[numpy.ndarray], Sequence]
            Returns the keys by which ``PARTITION_LEX`` orders partitions.
        """
        rows = np.arange(len(self.phi))
        for rule in rules:
            if len(rows) == 1:
                break
            if rule == "PARTITION_LEX":
                keys = lex_keys(rows)
                least = min(keys)
                rows = rows[[key == least for key in keys]]
            else:
                rows = self._least(rule, rows)
        if abs(self.phi[rows[0]]) <= self._values.uncertain_below:
            self._refine(rows[:1])
            if self.phi[rows[0]] > 0:
                self._refine(rows)
        return rows

    def margin(self, winner: int) -> float | None:
        """Return how much more normalized φ the closest other partition has.

        It is zero if another partition ties, and ``None`` if there is no other.
        """
        if len(self.phi) == 1:
            return None
        gap = self._gaps("NORMALIZED_PHI", winner)
        gap[winner] = np.inf
        return max(0.0, float(gap.min()))

    def runner_up(
        self,
        winner: int,
        rule: str,
        lex_key: Callable[[int], Any],
    ) -> tuple[int, float] | None:
        """Return the partition that comes next after the minimum, and its distance.

        Parameters
        ----------
        winner : int
            The minimum partition.
        rule : str
            The rule by which partitions are ranked. Partitions that tie with the
            minimum are left out.
        lex_key : Callable[[int], Any]
            Orders partitions that tie as the next.
        """
        gaps = self._gaps(rule, winner)
        above = np.flatnonzero(gaps > 0)
        if not len(above):
            return None
        following = self._least(rule, above).tolist()
        row = min(following, key=lex_key) if len(following) > 1 else following[0]
        return row, float(self._gaps(rule, winner)[row])

    def _gaps(self, rule: str, winner: int) -> NDArray[np.float64]:
        """Return how much each score exceeds the winner's, zero if they tie."""
        value = float(self._scores(rule)[winner])
        near = np.flatnonzero(self._near(self._scores(rule), value))
        self._refine(near, signed=rule == "SIGNED_NORMALIZED_PHI")
        scores = self._scores(rule)
        value, least = float(scores[winner]), float(scores.min())
        # The winner may exceed the least score within the width of a tie.
        tied = ties(value, least, self._values.selectivity)
        reference = least if tied else value
        gaps = scores - value
        gaps[ties(scores, reference, self._values.selectivity)] = 0.0
        return gaps


class Partitioned(Protocol):
    """What is partitioned: a mechanism and its purview, or a system."""

    def parts(self, kept: Sequence[int]) -> tuple[Any, Any]:
        """Return a partition's place in the enumeration, and its parts.

        ``kept`` holds the sources that each target keeps, as bitmasks.
        """
        ...

    def partition(self, parts: Any) -> Any:
        """Return the partition with the given parts."""
        ...

    def canonical_key(self) -> Callable[[Any], Any]:
        """Return the key by which ``PARTITION_LEX`` orders partitions."""
        ...


class MinimumPartition:
    """The minimum partition of a mechanism or a system, with φ over it.

    Parameters
    ----------
    of : Partitioned
        What is partitioned.
    ranking : Ranking
        The partitions that were found.
    rules : Sequence[str]
        The rules for ties, as for :meth:`Ranking.minimum`.

    Attributes
    ----------
    signed_phi : float
        φ over the partition, before a negative value is set to zero.
    signed_normalized_phi : float
        ``signed_phi`` divided by the maximum possible φ over the partition.
    """

    def __init__(self, of: Partitioned, ranking: Ranking, rules: Sequence[str]) -> None:
        self.of = of
        self._ranking = ranking

        def lex_keys(rows: NDArray[np.intp]) -> list[Any]:
            key = of.canonical_key()
            return [key(self._partition(row)) for row in rows.tolist()]

        self._rows = ranking.minimum(rules, lex_keys)
        self.signed_phi = float(ranking.phi[self._rows[0]])
        self.signed_normalized_phi = float(ranking.normalized_phi[self._rows[0]])

    def _partition(self, row: int) -> Any:
        """Return the partition in one row of the ranking."""
        _, parts = self.of.parts(self._ranking.rows[row].tolist())
        return self.of.partition(parts)

    @property
    def phi(self) -> float:
        """φ over the partition."""
        return max(0.0, self.signed_phi)

    @property
    def normalized_phi(self) -> float:
        """Normalized φ over the partition."""
        return max(0.0, self.signed_normalized_phi)

    @functools.cached_property
    def ties(self) -> tuple[tuple[Any, float], ...]:
        """The partitions that tie, with φ over each, in the order of the enumeration.

        There is only one if φ is zero.
        """
        rows = self._rows if self.signed_phi > 0 else self._rows[:1]
        found = sorted(
            (
                *self.of.parts(self._ranking.rows[row].tolist()),
                float(self._ranking.phi[row]),
            )
            for row in rows
        )
        return tuple((self.of.partition(parts), phi) for _, parts, phi in found)

    @property
    def partition(self) -> Any:
        """The minimum partition, the first if several tie."""
        return self.ties[0][0]

    @property
    def margin(self) -> float | None:
        """How much more normalized φ the closest other partition has.

        ``None`` if there is no other partition, or if the search ended when it found
        one over which φ is zero.
        """
        return self._ranking.margin(int(self._rows[0]))

    def runner_up(self, rule: str) -> tuple[Any, float, float, float] | None:
        """Return the partition that comes next after the minimum and its ties.

        Parameters
        ----------
        rule : str
            The rule by which the partitions are ranked. If only some of them were
            found, it has to be the first rule for ties.

        Returns
        -------
        tuple or None
            The partition, φ and normalized φ over it, and how much larger its value
            under the rule is. ``None`` if no other partition was found.
        """
        ranking = self._ranking
        found = ranking.runner_up(
            int(self._rows[0]), rule, lambda row: self._partition(row).lex_key()
        )
        if found is None:
            return None
        row, gap = found
        phi, normalized = float(ranking.phi[row]), float(ranking.normalized_phi[row])
        return self._partition(row), max(0.0, phi), max(0.0, normalized), gap

    def evaluated(self, evaluate: Callable[[Any], Any]) -> tuple[Any, ...] | None:
        """Evaluate the partition and its ties in full, and check φ.

        Parameters
        ----------
        evaluate : Callable
            Returns the analysis of a partition. Its ``signed_phi`` is compared.

        Returns
        -------
        tuple or None
            The analyses, in the order of :attr:`ties`. ``None``, with a
            ``RuntimeWarning``, if φ differs from the value found from the tables.
        """
        analyses = []
        for partition, expected in self.ties:
            analysis = evaluate(partition)
            phi = float(analysis.signed_phi)
            # numerics: exact — a check of the tables at a fixed tolerance.
            if not math.isclose(phi, expected, rel_tol=1e-11, abs_tol=1e-11):
                warnings.warn(
                    f"The factor tables give integrated information {expected!r} over "
                    f"{partition}, but evaluating the partition gives {phi!r}. "
                    "Searching partitions one at a time instead; please report this.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return None
            analyses.append(analysis)
        return tuple(analyses)


__all__ = [
    "PARTITION_RULES",
    "RELATIVE_TOLERANCE",
    "STORAGE_TOLERANCE",
    "WEAK_TOLERANCE",
    "MinimumPartition",
    "Partitioned",
    "Ranking",
    "prefers_largest_phi",
    "tie_width",
    "ties",
]
