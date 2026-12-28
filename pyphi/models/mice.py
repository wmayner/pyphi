# models/mice.py
"""The cause and the effect that a mechanism specifies.

A mechanism's *maximally irreducible cause* is the purview over which its
cause has the greatest φ, in the state that the mechanism specifies for it.
The *maximally irreducible effect* is defined in the same way.
:class:`MaximallyIrreducibleCause` and :class:`MaximallyIrreducibleEffect`
hold these; together they make up a
:class:`~pyphi.models.distinction.Distinction`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from dataclasses import field
from dataclasses import fields
from typing import Self

from pyphi.direction import Direction
from pyphi.display import Row
from pyphi.display import tone_of
from pyphi.display.mixin import FULL
from pyphi.exceptions import WrongDirectionError
from pyphi.models.explanation import Finding

from .frozen import set_fields
from .ria import RepertoireIrreducibilityAnalysis


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class MaximallyIrreducibleCauseOrEffect(RepertoireIrreducibilityAnalysis):
    """The cause or the effect that a mechanism specifies.

    This is the base class of :class:`MaximallyIrreducibleCause` and
    :class:`MaximallyIrreducibleEffect`. ``distinction.cause`` and
    ``distinction.effect`` hold one of each, and
    :meth:`System.mic() <pyphi.system.System.mic>` and
    :meth:`System.mie() <pyphi.system.System.mie>` compute one by itself.

    It is the :class:`analysis <pyphi.models.ria.RepertoireIrreducibilityAnalysis>` of
    the mechanism over the purview with the greatest φ, and has all the attributes
    listed there, such as ``phi`` and ``purview``. It adds how that purview was
    chosen: the purviews that tied (:attr:`purview_ties`) and the margin.

    Attributes
    ----------
    purview_margin : float or None
        How far the nearest competing purview was from being chosen instead: the
        difference between φ here and the largest φ of any other candidate. If it is
        small, a slight change in the transition probabilities could change the
        purview, and with it the relations, while φ hardly changes.

        It is 0 when another candidate has the same φ, even if a further rule then
        decided between them, as under IIT 3.0, which prefers the larger purview.
        ``None`` when there was no other candidate, or when
        ``config.formalism.iit.mip_search`` is ``"UPPER_BOUND"``.

        By default, a purview with a unit that has no connection with the mechanism
        is not a candidate, because φ is at least as large without this unit. Its φ
        can still be larger than that of the nearest competing candidate.
        :meth:`System.find_mip() <pyphi.system.System.find_mip>` computes φ for any
        purview.

    Notes
    -----
    A cause or effect is true in a boolean test when its φ > 0. ``<``, ``>`` and
    ``max()`` compare φ. Two of them are equal when their analyses are; ties and
    margins are not compared.
    """

    purview_margin: float | None = field(default=None, compare=False)
    _purview_ties: tuple[MaximallyIrreducibleCauseOrEffect, ...] | None = field(
        default=None, init=False, compare=False
    )

    @classmethod
    def from_analysis(
        cls,
        analysis: RepertoireIrreducibilityAnalysis,
        purview_ties: Iterable[RepertoireIrreducibilityAnalysis] = (),
        purview_margin: float | None = None,
    ) -> Self:
        """Return the cause or effect that the analysis of the chosen purview gives.

        Parameters
        ----------
        analysis : RepertoireIrreducibilityAnalysis
            The analysis of the mechanism over the chosen purview.
        purview_ties : Iterable[RepertoireIrreducibilityAnalysis], optional
            The analyses of all purviews that tie, including the chosen one. By
            default there is no tie.
        purview_margin : float, optional
            The ``purview_margin``.

        Returns
        -------
        MaximallyIrreducibleCauseOrEffect
            The cause or effect. The analyses that tie with it in state, partition
            or purview become causes or effects too, with the same margin.

        Raises
        ------
        WrongDirectionError
            If this is called for a cause and the analysis is of an effect, or the
            other way around.
        """
        names = [f.name for f in fields(RepertoireIrreducibilityAnalysis) if f.init]
        purviews = tuple(purview_ties)
        # Tied analyses refer to each other, through tuples that they share.
        groups = {id(purviews): purviews}
        converted = {}
        remaining = [analysis, *purviews]
        while remaining:
            ria = remaining.pop()
            if id(ria) in converted:
                continue
            values = {name: getattr(ria, name) for name in names}
            converted[id(ria)] = ria, cls(**values, purview_margin=purview_margin)
            for ties in (ria._state_ties, ria._partition_ties):
                if ties is not None and id(ties) not in groups:
                    groups[id(ties)] = ties
                    remaining.extend(ties)
        shared = {
            key: tuple(converted[id(ria)][1] for ria in ties)
            for key, ties in groups.items()
        }
        for ria, result in converted.values():
            set_fields(
                result,
                _state_ties=shared.get(id(ria._state_ties)),
                _partition_ties=shared.get(id(ria._partition_ties)),
                _purview_ties=shared[id(purviews)] if len(purviews) > 1 else None,
            )
        return converted[id(analysis)][1]

    @property
    def mip(self):
        """The minimum partition of the mechanism and purview.

        It is the partition that makes the least difference to what the
        mechanism specifies about the purview. The same as ``partition``.
        """
        return self.partition

    @property
    def purview_ties(self) -> tuple[MaximallyIrreducibleCauseOrEffect, ...]:
        """This cause or effect, and one for each other purview that ties with its own.

        These are the purviews that remain tied after every rule in
        ``config.formalism.iit.purview_tie_resolution``. A purview with the same
        φ that one of the rules excluded is not listed, although it makes
        ``purview_margin`` 0.
        """
        return (self,) if self._purview_ties is None else self._purview_ties

    @property
    def num_purview_ties(self) -> int:
        """How many other purviews tie with the one shown."""
        return 0 if self._purview_ties is None else len(self._purview_ties) - 1

    def _margins(self) -> list[Finding]:
        purview = Finding(
            kind="purview_margin",
            label="Purview selection margin (φ)",
            value=self.purview_margin,
            tone=tone_of(self.direction),
        )
        return [*super()._margins(), purview]

    def _ties_rows(self, verbosity: int) -> tuple[Row, ...]:
        rows = [
            *super()._ties_rows(verbosity),
            Row("Purview ties", self.num_purview_ties),
        ]
        if verbosity >= FULL and self.purview_margin is not None:
            rows.append(Row("Purview margin", self.purview_margin))
        return tuple(rows)

    def _pandas_record(self):
        return {**super()._pandas_record(), "purview_margin": self.purview_margin}


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class MaximallyIrreducibleCause(MaximallyIrreducibleCauseOrEffect):
    """The maximally irreducible cause (MIC) that a mechanism specifies.

    It is the cause purview with the greatest φ, in the state that the mechanism
    specifies for it. ``distinction.cause`` holds one, and
    :meth:`System.mic() <pyphi.system.System.mic>` computes one by itself. Its
    attributes are those of :class:`MaximallyIrreducibleCauseOrEffect`.

    Raises
    ------
    WrongDirectionError
        If ``direction`` is not ``Direction.CAUSE``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.direction != Direction.CAUSE:
            raise WrongDirectionError(
                "a maximally irreducible cause must have the direction CAUSE"
            )


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class MaximallyIrreducibleEffect(MaximallyIrreducibleCauseOrEffect):
    """The maximally irreducible effect (MIE) that a mechanism specifies.

    It is the effect purview with the greatest φ, in the state that the
    mechanism specifies for it. ``distinction.effect`` holds one, and
    :meth:`System.mie() <pyphi.system.System.mie>` computes one by itself. Its
    attributes are those of :class:`MaximallyIrreducibleCauseOrEffect`.

    Raises
    ------
    WrongDirectionError
        If ``direction`` is not ``Direction.EFFECT``.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.direction != Direction.EFFECT:
            raise WrongDirectionError(
                "a maximally irreducible effect must have the direction EFFECT"
            )
