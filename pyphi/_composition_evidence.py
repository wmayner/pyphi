"""Compact evidence from the Composition appeal for mechanism readings."""

import math
from dataclasses import dataclass
from typing import Literal

type Reading = tuple[tuple[int, ...], tuple[int, ...] | None]
type Pair = tuple[Reading, Reading]


@dataclass(frozen=True)
class ReadingOptions:
    """Congruent alternatives for one mechanism, grouped by score contribution.

    Each pair gives the cause and effect as (purview, specified state).
    Members of a group can be interchanged without changing the objective.
    """

    mechanism: tuple[int, ...]
    groups: tuple[tuple[Pair, ...], ...]


@dataclass(frozen=True)
class CompositionEvidence:
    """Outcome of maximizing Φ across tied mechanism readings.

    ``selected`` indexes one group per variable mechanism in ``options``.
    The first pair of each selected group is the displayed representative.
    ``maximizers`` lists joint choices of groups, preserving dependencies
    between mechanisms. Every combination *within* those groups is tied.
    For a bounded search the list need not be exhaustive. An uncertified
    search has a feasible choice and no proven maximizers.

    A differing unit profile proves intrinsic differences. An absent
    witness conveys no assertion of isomorphism.

    ``search_nodes`` and ``search_work`` count branches and budget units of
    the bounded solver. For a feasible fallback, ``gap_upper_bound`` bounds
    the possible improvement in the analytical relation sum on these same
    readings. Missing evidence is distinct from a zero gap.
    """

    options: tuple[ReadingOptions, ...]
    selected: tuple[int, ...]
    maximizers: tuple[tuple[int, ...], ...]
    complete: bool
    distinct_witness: tuple[Pair, ...] | None = None
    search_nodes: int | None = None
    search_work: int | None = None
    gap_upper_bound: float | None = None

    def __post_init__(self) -> None:
        """Reject ambiguous or incomplete group indices at the wire boundary."""
        if any(x is not None and x < 0 for x in (self.search_nodes, self.search_work)):
            raise ValueError("negative Composition search count")
        if self.gap_upper_bound is not None and (
            not math.isfinite(self.gap_upper_bound) or self.gap_upper_bound < 0
        ):
            raise ValueError("invalid Composition gap bound")
        if any(not row.groups or not all(row.groups) for row in self.options):
            raise ValueError("empty group of mechanism readings")
        if len({row.mechanism for row in self.options}) != len(self.options):
            raise ValueError("duplicate mechanism in Composition evidence")
        for choice in (self.selected, *self.maximizers):
            if len(choice) != len(self.options) or any(
                not 0 <= index < len(row.groups)
                for row, index in zip(self.options, choice, strict=True)
            ):
                raise ValueError("invalid choice of mechanism readings")
        if (self.complete or self.maximizers) and self.selected not in self.maximizers:
            raise ValueError("selected reading is absent from the certified maxima")
        if self.distinct_witness is not None and not any(
            len(self.distinct_witness) == len(self.options)
            and all(
                pair in row.groups[index]
                for row, index, pair in zip(
                    self.options, choice, self.distinct_witness, strict=True
                )
            )
            for choice in self.maximizers
        ):
            raise ValueError("distinct witness must be a maximizing combination")

    @property
    def status(
        self,
    ) -> Literal["uncertified", "indeterminate", "tied", "unknown", "unique"]:
        """What is known at the end of the Composition appeal."""
        if not self.maximizers:
            return "uncertified"
        if self.distinct_witness is not None:
            return "indeterminate"
        if len(self.maximizers) > 1 or any(
            len(row.groups[i]) > 1
            for row, i in zip(self.options, self.selected, strict=True)
        ):
            return "tied"
        return "unique" if self.complete else "unknown"


type StatePair = tuple[tuple[int, ...] | None, tuple[int, ...] | None]


@dataclass(frozen=True)
class StateTieEvidence:
    """A system-state tie that survived Integration.

    Each entry of ``alternatives`` is an ordered cause/effect state pair.
    ``maximizers`` contains only the states that also maximized Φ. An empty
    tuple means Composition was inapplicable. The status describes the
    result of the cascade before any choice of a displayed representative.
    """

    alternatives: tuple[StatePair, ...]
    maximizers: tuple[StatePair, ...]
    status: Literal["resolved", "extrinsic", "nonunique", "inapplicable"]
    selected: StatePair | None

    def __post_init__(self) -> None:
        """Validate the recorded survivors of successive decisions."""
        alternatives = set(self.alternatives)
        if len(alternatives) < 2 or not alternatives.issuperset(self.maximizers):
            raise ValueError("invalid specified-state candidates")
        if self.status == "nonunique":
            if self.selected is not None or len(self.maximizers) < 2:
                raise ValueError("a nonunique system state cannot select a winner")
            return
        if self.selected not in (self.maximizers or self.alternatives):
            raise ValueError("selected system state did not survive the tie cascade")
        expected = (
            "inapplicable"
            if not self.maximizers
            else "resolved"
            if len(self.maximizers) == 1
            else "extrinsic"
        )
        if self.status != expected:
            raise ValueError("state tie status disagrees with the recorded winners")
