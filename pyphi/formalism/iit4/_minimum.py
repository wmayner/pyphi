"""The minimum partition of a mechanism or system, from tables of φ.

The tables give φ over many partitions at once (:mod:`._phi_terms`), with a rounding
error that can be larger than what separates a tie from a small difference. If values
are that close, φ is computed from exact fractions before they are compared.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from pyphi import utils
from pyphi.formalism._ranking import Criterion
from pyphi.formalism._ranking import Ranking
from pyphi.formalism._ranking import tie_width

from . import _phi_terms
from ._phi_terms import PartitionPhi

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
"""The rules for ties that :class:`MinimumPartition` applies."""


def deciding_rule(rules: Sequence[str]) -> str | None:
    """Return the first rule that can choose among partitions with equal normalized φ.

    With ``"NEGATIVE_PHI"``, it is one with the largest φ, and with ``"PHI"`` one with
    the smallest.
    """
    # If normalized φ is positive, partitions that tie in one of these tie in all three.
    normalized = {"NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_NORMALIZED_PHI"}
    return next((rule for rule in rules if rule not in normalized), None)


class Partitioned(Protocol):
    """What is partitioned: a mechanism and its purview, or a system.

    A partition is given by the sources that each target keeps, as bitmasks.
    """

    def place(self, kept: Sequence[int]) -> Any:
        """Return a key that orders partitions as the enumeration does."""
        ...

    def partition(self, kept: Sequence[int]) -> Any:
        """Return the partition."""
        ...


class MinimumPartition(Ranking):
    """The minimum partition of a mechanism or a system, with φ over it.

    Parameters
    ----------
    of : Partitioned
        What is partitioned.
    values : PartitionPhi
        Computes φ over partitions.
    rows : numpy.ndarray
        One row for each partition that was found: the sources that each target keeps,
        as bitmasks.
    criterion : Criterion
        How the partitions are compared, by rules of :data:`PARTITION_RULES`.
    maximum : numpy.ndarray, optional
        The maximum possible φ over each partition, if it is known already.
    """

    def __init__(
        self,
        of: Partitioned,
        values: PartitionPhi,
        rows: NDArray[np.integer],
        criterion: Criterion,
        maximum: NDArray[np.float64] | None = None,
    ) -> None:
        super().__init__(criterion)
        self.of = of
        self._values = values
        self._rows = rows
        # φ before negative values are set to zero.
        self._phi = values.phi(rows)
        self._maximum = values.maximum(rows) if maximum is None else maximum
        self._normalized = self._phi / self._maximum
        self._exact = np.zeros(len(rows), dtype=bool)

    @classmethod
    def of_table(
        cls,
        of: Partitioned,
        values: PartitionPhi,
        rows: NDArray[np.integer],
        criterion: Criterion,
        maximum: NDArray[np.float64] | None = None,
        *,
        stop: bool,
    ) -> MinimumPartition:
        """Compare all the partitions of a table.

        If ``stop`` is true and φ is zero over some partition, the result has only the
        first such partition. The other parameters are those of the class.
        """
        found = cls(of, values, rows, criterion, maximum)
        if stop:
            for row in np.flatnonzero(found._phi <= values.rounding).tolist():
                if found._is_reducible(row):
                    return cls(of, values, rows[[row]], criterion)
        return found

    def _refine(self, rows: NDArray[np.intp]) -> None:
        """Compute φ over some partitions from exact fractions."""
        rows = rows[~self._exact[rows]]
        if len(rows):
            self._exact[rows] = True
            self._phi[rows] = self._values.exact_phi(self._rows[rows])
            self._normalized[rows] = self._phi[rows] / self._maximum[rows]

    # ---- what Ranking needs ----

    def __len__(self) -> int:
        return len(self._rows)

    def _partition(self, row: int) -> Any:
        return self.of.partition(self._rows[row].tolist())

    def _is_reducible(self, row: int) -> bool:
        if abs(self._phi[row]) <= self._values.uncertain_below:
            self._refine(np.array([row]))
        return bool(self._phi[row] <= 0)

    def _scores(self, rule: str) -> NDArray[np.float64]:
        scores = self._normalized if "NORMALIZED" in rule else self._phi
        if rule != "SIGNED_NORMALIZED_PHI":
            scores = np.maximum(scores, 0.0)
        return -scores if rule.startswith("NEGATIVE") else scores

    def _contenders(self, rule: str, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        scores = self._scores(rule)[rows]
        least = float(scores.min())
        width = 2 * self._values.rounding + tie_width(least, self._values.storage_error)
        rows = rows[scores <= least + width]
        if len(rows) > 1:
            uncertain = rows
            if rule != "SIGNED_NORMALIZED_PHI":
                # φ is zero, whatever the exact value is.
                uncertain = rows[self._phi[rows] >= -self._values.rounding]
            self._refine(uncertain)
        return rows

    @functools.cached_property
    def minimum(self) -> NDArray[np.intp]:
        """The minimum partitions, in the order of the enumeration."""
        rows = super().minimum
        if len(rows) == 1:
            return rows
        places = {row: self.of.place(self._rows[row].tolist()) for row in rows.tolist()}
        return np.array(sorted(places, key=lambda row: places[row]))

    # ---- the result ----

    @property
    def signed_phi(self) -> float:
        """φ over the minimum partition, before a negative value is set to zero."""
        return float(self._phi[self.minimum[0]])

    @property
    def signed_normalized_phi(self) -> float:
        """``signed_phi`` divided by the maximum possible φ over the partition."""
        return float(self._normalized[self.minimum[0]])

    @property
    def phi(self) -> float:
        """φ over the minimum partition."""
        return utils.positive_part(self.signed_phi)

    @property
    def normalized_phi(self) -> float:
        """Normalized φ over the minimum partition."""
        return utils.positive_part(self.signed_normalized_phi)

    @property
    def partition(self) -> Any:
        """The minimum partition, the first if several tie."""
        return self._partition(self.minimum[0])

    @functools.cached_property
    def ties(self) -> tuple[tuple[Any, tuple[float, ...]], ...]:
        """The minimum partitions, each with its φ in every direction.

        These are the values before negative ones are set to zero.
        """
        rows = self._rows[self.minimum]
        exact_all = bool(self._exact[self.minimum].all())
        phi = self._values.by_direction(rows, exact=exact_all)
        # If φ is far below zero in one direction, it can still be zero in the other.
        # numerics: exact — a negative φ is no zero, however small it is.
        if not exact_all and self.signed_phi < 0:
            for i, terms in enumerate(self._values.directions):
                bound = max(terms.rounding, _phi_terms.EXACT_BELOW * terms.selectivity)
                # numerics: exact — refine float φ within the rounding bound of zero.
                near = np.abs(phi[i]) <= bound
                if near.any():
                    phi[i, near] = terms.exact_phi(rows[near])
        return tuple(
            (self.of.partition(kept), tuple(values))
            for kept, values in zip(rows.tolist(), phi.T.tolist(), strict=True)
        )


__all__ = [
    "PARTITION_RULES",
    "MinimumPartition",
    "Partitioned",
    "deciding_rule",
]
