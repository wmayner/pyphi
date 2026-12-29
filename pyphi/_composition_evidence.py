"""Records of the ties that were resolved by comparing Φ.

:class:`CompositionEvidence` describes the choice among tied causes and effects of
mechanisms, and is found in ``ces.distinctions.composition``.
:class:`StateTieEvidence` describes the choice among tied specified states of a
system, and is found in ``sia.state_tie``. See :doc:`/howto/tie-breaking`.
"""

import math
from dataclasses import dataclass
from typing import Literal

type Reading = tuple[tuple[int, ...], tuple[int, ...] | None]
type Pair = tuple[Reading, Reading]


@dataclass(frozen=True)
class ReadingOptions:
    """The tied causes and effects of one mechanism.

    Each possible pair of a cause and an effect is a *reading* of the mechanism. It has
    the form ``((cause_purview, cause_state), (effect_purview, effect_state))``, with
    the unit indices of each purview and the state that the mechanism specifies.

    Attributes
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    groups : tuple[tuple[Pair, ...], ...]
        The readings. Those in the same group contribute equally to Φ, whatever the
        readings of the other mechanisms are.
    """

    mechanism: tuple[int, ...]
    groups: tuple[tuple[Pair, ...], ...]


@dataclass(frozen=True)
class CompositionEvidence:
    """Which readings of the mechanisms with ties give the largest Φ.

    A *reading* of a mechanism is one of its tied causes together with one of its tied
    effects. The relations of a distinction depend on the other distinctions, so the
    choice is made for all mechanisms together.
    :attr:`CauseEffectStructure.reading_status
    <pyphi.models.ces.CauseEffectStructure.reading_status>` summarizes the outcome.

    Attributes
    ----------
    options : tuple[ReadingOptions, ...]
        The readings of each mechanism that has more than one.
    selected : tuple[int, ...]
        The combination that the structure shows: for each of ``options``, the index
        of a group. The first reading of the group is the one shown.
    maximizers : tuple[tuple[int, ...], ...]
        The combinations that give the largest Φ, in the same form. Empty if none is
        proved to.
    complete : bool
        Whether ``maximizers`` lists all of them.
    distinct_witness : tuple[Pair, ...] or None
        One reading for each of ``options`` that also give the largest Φ, but in a
        structure that differs by more than the names of units and states. None if
        none was found. This does not prove that there is none, because only a few
        combinations are examined.
    search_nodes : int or None
        How many steps the search took. Each looks at many combinations together. None
        if every combination was compared.
    search_work : int or None
        How much of its budget of operations the search used.
    gap_upper_bound : float or None
        The most by which another combination could increase Φ, if the search
        stopped before it was certain.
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
        """Raise a ``ValueError`` if the fields contradict each other."""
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
        """How certain the choice of readings is.

        :attr:`CauseEffectStructure.reading_status
        <pyphi.models.ces.CauseEffectStructure.reading_status>` explains the values.
        """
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
    """How a tie in φₛ among specified states of a system was resolved.

    Attributes
    ----------
    alternatives : tuple[StatePair, ...]
        The pairs of a cause state and an effect state that tie for the largest φₛ.
    maximizers : tuple[StatePair, ...]
        Those of them that give the largest Φ. Empty if Φ was not compared.
    status : str
        What the comparison of Φ showed:

        - ``"resolved"``: one pair gives the largest Φ.
        - ``"extrinsic"``: several do, and their structures differ only in the
          names of the units and of their states.
        - ``"nonunique"``: several do, and their structures differ in other ways.
          The system then does not specify one definite state, and φₛ is set to 0 if it
          was positive.
        - ``"inapplicable"``: Φ was not compared, for example because φₛ is 0 and no
          structure was computed.
    selected : StatePair or None
        The pair that was chosen. None if the status is ``"nonunique"``.
    """

    alternatives: tuple[StatePair, ...]
    maximizers: tuple[StatePair, ...]
    status: Literal["resolved", "extrinsic", "nonunique", "inapplicable"]
    selected: StatePair | None

    def __post_init__(self) -> None:
        """Raise a ``ValueError`` if the fields contradict each other."""
        alternatives = set(self.alternatives)
        if len(alternatives) < 2 or not alternatives.issuperset(self.maximizers):
            raise ValueError("invalid specified-state candidates")
        if self.status == "nonunique":
            if self.selected is not None or len(self.maximizers) < 2:
                raise ValueError("a nonunique system state cannot select a winner")
            return
        if self.selected not in (self.maximizers or self.alternatives):
            raise ValueError("the selected system state is not one of those that tie")
        expected = (
            "inapplicable"
            if not self.maximizers
            else "resolved"
            if len(self.maximizers) == 1
            else "extrinsic"
        )
        if self.status != expected:
            raise ValueError("state tie status disagrees with the recorded winners")
