"""The minimum partition among partitions with known φ, its margin and the runner-up.

The minimum partition is the one with the least normalized φ (Albantakis et al.
2023, Eqs. 24 and 44). If several partitions tie, the rules in the configuration
(``mip_tie_resolution`` and ``sia_tie_resolution``) are applied one after the other.

*When two values tie.* φ is a real number, but it is computed from transition
probabilities that are stored as floats. Partitions with the same φ in theory can then
have slightly different values. For example, 0.3 and 1 - 0.7 are stored differently. So
in IIT 4.0 two values tie if they differ by no more than the storage of the
probabilities can explain (:func:`ties`). Zero ties only with zero: a partition that
changes nothing shows that a mechanism or system is reducible, and one that changes very
little doesn't. In IIT 3.0, values tie up to ``config.numerics.precision``.

*What is reported.* All the minimum partitions are reported, with their margin, which is
how far the closest other partition is, and the runner-up, which is the closest one that
doesn't tie. If φ is zero over some partition, the mechanism or system is reducible. Any
such partition shows it, so only one is reported, and there is no runner-up. By default
the search ends there. Then there is no margin either, even if this partition is the last
one, because the order of the partitions depends on how the units are numbered.
"""

from __future__ import annotations

import functools
import math
from abc import ABC
from abc import abstractmethod
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from operator import methodcaller
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi import resolve_ties
from pyphi.automorphism import canonical_partition_key_fn
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.models.explanation import RunnerUp

RELATIVE_TOLERANCE = 1e-14
"""Relative difference up to which two values tie."""

STORAGE_TOLERANCE = 5e-16
"""Difference up to which two values tie, for a selectivity and probabilities near one.

:func:`storage_error` gives it for others.
"""

WEAK_TOLERANCE = 1e-6
"""Largest relative difference that is put down to the storage of the probabilities."""

type Rule = str | Callable[[Any], float]
"""The name of a strategy in :mod:`pyphi.resolve_ties`, or a function of an analysis. A
function returns a kind of φ that has no name there."""


# ---- how partitions are compared ----


def storage_error(selectivity: float, smallest: float) -> float:
    """Return how much storing the probabilities can change normalized φ.

    A probability near one is stored with an error of about 1e-16. The probability p of
    the opposite state is the difference from one, so its error is as large, and that of
    its logarithm is about 1e-16 / p.

    Parameters
    ----------
    selectivity : float
        The selectivity, by which φ is scaled.
    smallest : float
        The smallest probability of a unit's state from which φ is computed.
    """
    return STORAGE_TOLERANCE * selectivity / max(smallest, numerics.SMALLEST_NORMAL)


def tie_width(least: float, error: float) -> float:
    """Return the difference up to which a value ties with the least one.

    ``error`` is the :func:`storage_error`. Relative to a small φ it is large, so there
    the limit is :data:`WEAK_TOLERANCE`.
    """
    size = abs(least)
    return max(RELATIVE_TOLERANCE * size, min(error, WEAK_TOLERANCE * size))


def ties(values: NDArray[np.float64], least: float, error: float) -> NDArray[np.bool_]:
    """Return which values tie with the least one in IIT 4.0.

    Parameters
    ----------
    values : numpy.ndarray
        The values of φ or normalized φ to compare.
    least : float
        The least value.
    error : float
        How much storing the probabilities can change them (:func:`storage_error`).

    Returns
    -------
    numpy.ndarray
        For each value, whether it exceeds ``least`` by at most :func:`tie_width`. This
        is less than the size of ``least``, so zero ties only with zero, and values with
        different signs never tie.
    """
    if math.isinf(least):
        return values == least
    return values - least <= tie_width(least, error)


@dataclass(frozen=True)
class Criterion:
    """How the partitions of a search are compared.

    Attributes
    ----------
    rules : tuple of Rule
        The first makes the main choice. Each of the others decides between the
        partitions that tie under the rules before it.
    tied : Callable
        A function of an array of values of φ and the least one, which returns the
        values that tie with it.
    lex_key : Callable, optional
        A function of a partition that returns its place in the order used by
        ``PARTITION_LEX``. By default, this is the partition's own order, which depends
        on how the units are numbered.
    margin_rule : Rule or None
        The kind of φ in which the margin is measured, if there is one.
    """

    rules: tuple[Rule, ...]
    tied: Callable[[NDArray[np.float64], float], NDArray[np.bool_]]
    lex_key: Callable[[Any], Any] = methodcaller("lex_key")
    margin_rule: Rule | None = "NORMALIZED_PHI"


def _criterion(
    strategy: str | Sequence[str], error: float | None, **partitioned: Any
) -> Criterion:
    """Return a criterion with configured rules.

    ``partitioned`` says what is partitioned, for
    :func:`~pyphi.automorphism.canonical_partition_key_fn`.
    """
    rules = resolve_ties.rules(strategy)
    return Criterion(
        rules,
        numerics.eq_mask if error is None else functools.partial(ties, error=error),
        # Its order doesn't depend on how the units are numbered.
        canonical_partition_key_fn(**partitioned)
        if "PARTITION_LEX" in rules
        else Criterion.lex_key,
    )


def mechanism_criterion(
    system: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: Any = None,
    error: float | None = None,
) -> Criterion:
    """Return how the partitions of a mechanism and a purview are compared.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview.
    state : tuple[int, ...], optional
        The specified state of the purview, in IIT 4.0.
    error : float, optional
        How much storing the probabilities can change normalized φ, in IIT 4.0.
    """
    return _criterion(
        config.formalism.iit.mip_tie_resolution,
        error,
        system=system,
        mechanism=mechanism,
        purview=purview,
        specified_state=state,
    )


def system_criterion(
    system: Any,
    states: Mapping[Direction, tuple[int, ...]] | None = None,
    error: float | None = None,
) -> Criterion:
    """Return how the partitions of a system are compared.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    states : Mapping[Direction, tuple[int, ...]], optional
        The specified cause state, effect state or both, in IIT 4.0.
    error : float, optional
        How much storing the probabilities can change normalized φ, in IIT 4.0.
    """
    states = states or {}
    return _criterion(
        config.formalism.iit.sia_tie_resolution,
        error,
        system=system,
        state_pair=(states.get(Direction.CAUSE), states.get(Direction.EFFECT)),
    )


# ---- partitions in order ----


def _compares_phi(rule: Rule) -> bool:
    """Whether a rule compares some kind of φ, and not something else."""
    return not isinstance(rule, str) or rule in resolve_ties.PHI_STRATEGIES


def _prefers_large(rule: Rule) -> bool:
    """Whether a rule prefers large values."""
    return isinstance(rule, str) and rule.startswith("NEGATIVE_")


class Ranking(ABC):
    """Partitions that are compared by φ. They are numbered from 0.

    Parameters
    ----------
    criterion : Criterion
        How they are compared.
    complete : bool, optional
        Whether every partition that could affect the margin or the runner-up is
        included. It is false if φ is zero and the search could end there.
    """

    def __init__(self, criterion: Criterion, *, complete: bool = True) -> None:
        self.criterion = criterion
        self.complete = complete
        self._known: dict[Rule, NDArray[np.intp]] = {}

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of partitions."""

    @abstractmethod
    def _partition(self, row: int) -> Any:
        """Return one of the partitions."""

    @abstractmethod
    def _scores(self, rule: Rule) -> NDArray[np.float64]:
        """Return the values that a rule about φ makes as small as possible."""

    def _keys(self, rule: Rule, rows: NDArray[np.intp]) -> list[Any]:
        """Return the values that any other rule makes as small as possible."""
        assert rule == "PARTITION_LEX"
        return [self.criterion.lex_key(self._partition(row)) for row in rows.tolist()]

    def _is_reducible(self, row: int) -> bool:
        """Whether φ over one of the partitions is zero."""
        return bool(self.criterion.tied(self._scores("PHI")[[row]], 0.0)[0])

    def _contenders(self, rule: Rule, rows: NDArray[np.intp]) -> NDArray[np.intp]:  # noqa: ARG002
        """Return those of some partitions that could have the least score.

        If there are several, their scores must be exact from then on.
        """
        return rows

    def _least(self, rule: Rule, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return which of some partitions tie for the least value of a rule."""
        if not _compares_phi(rule):
            keys = self._keys(rule, rows)
            tied = resolve_ties._tied_with_extremum(rows.tolist(), keys, min(keys))
            return np.array(tied, dtype=np.intp)
        rows = self._contenders(rule, rows)
        scores = self._scores(rule)[rows]
        return rows[self.criterion.tied(scores, float(scores.min()))]

    def least(self, rule: Rule) -> NDArray[np.intp]:
        """Return which partitions tie for the least value of a rule."""
        if rule not in self._known:
            self._known[rule] = self._least(rule, np.arange(len(self)))
        return self._known[rule]

    def _next_least(self, rule: Rule) -> NDArray[np.intp]:
        """Return which partitions tie for the least value apart from :meth:`least`."""
        others = np.ones(len(self), dtype=bool)
        others[self.least(rule)] = False
        rows = np.flatnonzero(others)
        return self._least(rule, rows) if len(rows) else rows

    def _decide(self, rows: NDArray[np.intp]) -> NDArray[np.intp]:
        """Return which partitions the other rules prefer if some tie by the first."""
        for rule in self.criterion.rules[1:]:
            if len(rows) == 1:
                break
            rows = self._least(rule, rows)
        return rows

    @functools.cached_property
    def minimum(self) -> NDArray[np.intp]:
        """The minimum partitions. There is only one if φ is zero."""
        rows = self._decide(self.least(self.criterion.rules[0]))
        return rows[:1] if self._is_reducible(rows[0]) else rows

    @property
    def margin(self) -> float | None:
        """How much larger normalized φ is over the closest other partition.

        It is zero if another partition ties. ``None`` if there is no other, or if the
        search ended before all of them were compared.
        """
        rule = self.criterion.margin_rule
        if rule is None or not self.complete or len(self) == 1:
            return None
        winner = self.minimum[0]
        # Another partition can have less if the first rule compares something else.
        if self.least(rule).tolist() != [winner]:
            return 0.0
        scores = self._scores(rule)
        return float(np.delete(scores, winner).min() - scores[winner])

    @property
    def runner_up(self) -> RunnerUp | None:
        """The closest partition by the first rule that doesn't tie.

        If several tie for this place, the other rules decide between them, and then a
        fixed order of partitions. ``None`` if φ is zero, if there is no such partition,
        or if the search ended before all partitions were compared.
        """
        rule, winner = self.criterion.rules[0], self.minimum[0]
        if not (self.complete and _compares_phi(rule)) or self._is_reducible(winner):
            return None
        rows = self._next_least(rule)
        if not len(rows):
            return None
        rows = self._decide(rows)
        row = min(rows.tolist(), key=lambda row: self._partition(row).lex_key())
        scores, phi = self._scores(rule), self._scores("PHI")
        normalized = None
        if isinstance(rule, str) and "NORMALIZED" in rule:
            normalized = float(self._scores("NORMALIZED_PHI")[row])
        return RunnerUp(
            self._partition(row),
            phi=float(phi[row]),
            normalized_phi=normalized,
            gap=float(scores[row] - scores[winner]),
        )


class Evaluated(Ranking):
    """Partitions that were evaluated one at a time.

    Parameters
    ----------
    analyses : Sequence
        The analysis for each partition, in the order of the partitions.
    criterion, complete
        As for :class:`Ranking`.
    """

    def __init__(
        self, analyses: Sequence[Any], criterion: Criterion, *, complete: bool = True
    ) -> None:
        super().__init__(criterion, complete=complete)
        self.analyses = analyses

    def __len__(self) -> int:
        return len(self.analyses)

    def _partition(self, row: int) -> Any:
        return self.analyses[row].partition

    def _scores(self, rule: Rule) -> NDArray[np.float64]:
        if isinstance(rule, str):
            rule = resolve_ties.phi_object_tie_resolution_strategies[rule]
        return np.array([rule(analysis) for analysis in self.analyses], dtype=float)

    def _keys(self, rule: Rule, rows: NDArray[np.intp]) -> list[Any]:
        if rule == "PARTITION_LEX":
            return super()._keys(rule, rows)
        assert isinstance(rule, str)
        key = resolve_ties.phi_object_tie_resolution_strategies[rule]
        return [key(self.analyses[row]) for row in rows.tolist()]

    def _values(self, rule: Rule, rows: NDArray[np.intp]) -> list[Any]:
        """Return what a rule compares for some of the partitions."""
        if _compares_phi(rule):
            return self._scores(rule)[rows].tolist()
        return self._keys(rule, rows)

    @property
    def ties(self) -> tuple[Any, ...]:
        """The analyses of the minimum partitions."""
        return tuple(self.analyses[row] for row in self.minimum)

    def needed(self) -> list[int]:
        """Return the partitions that can affect the result when more are added.

        A search can forget the others. What ties with the least value of all the
        partitions also ties with the least value of these, so nothing is lost.
        """
        if not self.analyses:
            return []
        first, margin = self.criterion.rules[0], self.criterion.margin_rule
        # If the least φ is zero, it stays zero, and there is no runner-up.
        final = self._is_reducible(self.least(first)[0]) and not _prefers_large(first)
        rows = np.arange(len(self))
        for rule in self.criterion.rules:
            rows = self._least(rule, rows)
            if len(rows) == 1:
                break
            values = self._values(rule, rows)
            # Any of these can be reported or be the runner-up. If φ is zero, one of them
            # is enough, unless the rule can prefer one of them to another later.
            if not final or any(value != values[0] for value in values):
                break
        else:
            rows = rows[:1]
        needed = set(rows.tolist())
        if _compares_phi(first) and not final:
            needed.update(self._next_least(first).tolist())
        if margin is not None:
            needed.update(np.argsort(self._scores(margin), kind="stable")[:2].tolist())
        return sorted(needed)


__all__ = [
    "RELATIVE_TOLERANCE",
    "STORAGE_TOLERANCE",
    "WEAK_TOLERANCE",
    "Criterion",
    "Evaluated",
    "Ranking",
    "Rule",
    "mechanism_criterion",
    "storage_error",
    "system_criterion",
    "tie_width",
    "ties",
]
