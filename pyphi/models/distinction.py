# models/distinction.py
"""A distinction: the cause and effect that a mechanism specifies.

IIT 3.0 calls the same object a *concept*.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi import validate
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.mixin import FULL
from pyphi.display.numbers import format_value
from pyphi.serializable import Serializable

from . import cmp
from . import fmt
from .diff import ResultDiff
from .diff import _diff_common
from .explanation import Explanation
from .explanation import binding_direction_finding
from .explanation import reason_rows
from .mice import MaximallyIrreducibleCause
from .mice import MaximallyIrreducibleCauseOrEffect
from .mice import MaximallyIrreducibleEffect
from .pandas import ToDictMixin
from .pandas import ToPandasMixin


@dataclass(frozen=True, eq=False, repr=False)
class Distinction(
    Displayable,
    cmp.EqualByFields,
    cmp.OrderableByPhi,
    ToDictMixin,
    ToPandasMixin,
    Serializable,
):
    """A distinction: a mechanism with its maximally irreducible cause and effect.

    Iterating over a cause-effect structure gives its distinctions, and
    ``ces["A", "B"]`` is the one specified by the mechanism AB.
    :meth:`System.distinction() <pyphi.system.System.distinction>` computes one
    by itself.

    :attr:`phi` is φ_d, the smaller of the φ of the cause and the φ of the
    effect. ``cause`` and ``effect`` hold the purviews, the states
    specified for them and the minimum partitions; ``distinction[direction]``
    selects one of them by :class:`~pyphi.direction.Direction`. Use
    :meth:`explain` for what determined φ_d and :meth:`diff` to compare two
    distinctions.

    Attributes
    ----------
    mechanism : tuple[int, ...]
        The indices of the units in the mechanism.
    cause : MaximallyIrreducibleCause
        The cause purview, in its specified state, with the greatest φ.
    effect : MaximallyIrreducibleEffect
        The effect purview, in its specified state, with the greatest φ.

    Notes
    -----
    A distinction is true in a boolean test when φ_d > 0. ``<``, ``>`` and
    ``max()`` compare φ_d. Two distinctions are equal when their causes are equal
    and their effects are equal. Distinctions are immutable.
    """

    mechanism: tuple[int, ...]
    cause: MaximallyIrreducibleCause
    effect: MaximallyIrreducibleEffect

    _dict_properties = ("phi", "mechanism_state", "mechanism_label")

    @property
    def effectively_tied(self) -> bool:
        """Whether a purview, state or partition was chosen from a tie.

        True if, for the cause or the effect, some alternative scores the same as
        the one chosen, at the precision of the analysis. The distinction could
        then equally well have been another one.
        """
        return self.cause.effectively_tied or self.effect.effectively_tied

    def _describe(self, verbosity: int) -> Description:
        name = type(self).__name__

        def section(label: str, mice: MaximallyIrreducibleCauseOrEffect) -> Section:
            rows = [
                Row("Purview", mice.purview_label),
                Row("φ", mice.phi),
                *reason_rows("φ", mice.phi, mice.reasons),
            ]
            # IIT 3.0 specifies no state.
            if mice.specified_state is not None:
                rows.append(Row("Specified state", mice.specified_state.state))
            if verbosity >= FULL:
                margins = {
                    "Purview margin": mice.purview_margin,
                    "State margin": mice.state_margin,
                }
                rows += [Row(k, v) for k, v in margins.items() if v is not None]
            return Section(label=label, tone=tone_of(mice.direction), rows=tuple(rows))

        mechanism = Row("Mechanism", self.mechanism_label)
        return Description(
            title=name,
            sections=(
                Section(rows=(mechanism, Row("φ_d", self.phi))),
                section("Cause", self.cause),
                section("Effect", self.effect),
            ),
            compact=f"{name}({self.mechanism_label}, φ_d={format_value(self.phi)})",
        )

    @cached_property
    # ``OrderableByPhi`` declares ``phi`` as an attribute.
    def phi(self) -> float:  # pyright: ignore[reportIncompatibleVariableOverride]
        """φ_d, the integrated information of the distinction.

        The smaller of the φ of its cause and the φ of its effect.
        """
        # numerics: exact — φ is the minimum of the MIC and MIE φ.
        return min(self.cause.phi, self.effect.phi)

    def explain(self) -> Explanation:
        """Explain which of the cause and the effect limits φ_d, and why.

        Returns
        -------
        Explanation
            The direction with the smaller φ, followed by the findings of
            :meth:`explain` for that cause or effect.
        """
        precision = self.cause.precision
        binding = (
            self.cause
            if numerics.le(
                float(self.cause.phi), float(self.effect.phi), precision=precision
            )
            else self.effect
        )
        findings = [
            binding_direction_finding(
                self.cause.phi, self.effect.phi, precision=precision
            ),
            *binding.explain().findings,
        ]
        return Explanation(
            subject=f"φ = {format_value(self.phi)}",
            level="mechanism",
            findings=tuple(findings),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this distinction with another and return what changed.

        Parameters
        ----------
        other : Distinction
            The distinction to compare with, such as that of the same mechanism
            under another setting.

        Returns
        -------
        ResultDiff
            The change in φ_d from this distinction to ``other``
            (``delta_phi``), whether the minimum partition of the cause or of the
            effect changed (``mip_changed``), and in ``changes`` whether the
            purview of each changed or, if not, its specified state or its
            repertoire. It lists no differences in settings, because a
            distinction does not record its own.

        Raises
        ------
        TypeError
            If ``other`` is not a distinction.
        """
        if not isinstance(other, Distinction):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        cause = self.cause.diff(other.cause)
        effect = self.effect.diff(other.effect)
        common["mip_changed"] = cause.mip_changed or effect.mip_changed
        return ResultDiff(
            subject=f"Δφ = {format_value(common['delta_phi'])}",
            level="mechanism",
            changes=cause.changes + effect.changes,
            **common,
        )

    def mice(self, direction):
        """Return the cause or the effect.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.

        Returns
        -------
        MaximallyIrreducibleCause or MaximallyIrreducibleEffect
            ``distinction.cause`` or ``distinction.effect``.

        Raises
        ------
        ValueError
            If ``direction`` is not a cause or effect direction.
        """
        if validate._coerce_direction(direction) is Direction.CAUSE:
            return self.cause
        return self.effect

    __iter__ = None  # non-iterable: supports Direction lookup via __getitem__

    def __getitem__(self, direction: Direction) -> Any:
        """Return the cause or the effect, for ``distinction[direction]``."""
        if direction is Direction.CAUSE:
            return self.cause
        if direction is Direction.EFFECT:
            return self.effect
        raise KeyError(f"Invalid direction: {direction!r}")

    @property
    def cause_purview(self):
        """The cause purview, as unit indices."""
        return self.cause.purview

    @property
    def effect_purview(self):
        """The effect purview, as unit indices."""
        return self.effect.purview

    @property
    def cause_purview_label(self):
        """The labels of the cause purview, showing the state specified for each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`.
        """
        return self.cause.purview_label

    @property
    def effect_purview_label(self):
        """The labels of the effect purview, showing the state specified for each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`.
        """
        return self.effect.purview_label

    @cached_property
    def purview_union(self):
        """The units, in their specified states, in the cause or the effect."""
        return self.cause.purview_units | self.effect.purview_units

    @cached_property
    def purview_intersection(self):
        """The units that the cause and the effect share, in the same specified state."""
        return self.cause.purview_units & self.effect.purview_units

    @property
    def cause_repertoire(self):
        """The unpartitioned cause probabilities, as in ``cause.repertoire``."""
        return self.cause.repertoire

    @property
    def effect_repertoire(self):
        """The unpartitioned effect probabilities, as in ``effect.repertoire``."""
        return self.effect.repertoire

    @property
    def mechanism_state(self):
        """The current state of each unit in the mechanism."""
        if self.cause.mechanism_state != self.effect.mechanism_state:
            raise ValueError("Inconsistent cause and effect mechanism states!")
        return self.cause.mechanism_state

    @cached_property
    def mechanism_label(self):
        """The labels of the mechanism, showing the current state of each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`.
        """
        return fmt.fmt_units(self.mechanism, self.unit_labels, self.mechanism_state)

    def purview(self, direction):
        """Return the cause purview or the effect purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.

        Returns
        -------
        tuple[int, ...]
            The indices of the units in the purview.

        Raises
        ------
        ValueError
            If ``direction`` is not a cause or effect direction.
        """
        return self.mice(direction).purview

    @property
    def unit_labels(self):
        """The labels of the units, as a :class:`~pyphi.labels.UnitLabels`."""
        if self.cause.unit_labels != self.effect.unit_labels:
            raise ValueError("the cause and the effect have different unit labels")
        return self.cause.unit_labels

    @cached_property
    def _hash(self) -> int:
        return super().__hash__()

    def __hash__(self) -> int:
        return self._hash

    def __bool__(self):
        """A distinction is ``True`` if φ > 0."""
        return bool(self.cause) and bool(self.effect)

    def eq_repertoires(self, other):
        """Return whether two distinctions have equal cause and effect repertoires.

        Only the probabilities are compared. The mechanisms and purviews may
        differ.

        Parameters
        ----------
        other : Distinction
            The distinction to compare with.

        Returns
        -------
        bool
            True if both repertoires are equal.
        """
        return all(
            np.array_equal(self.mice(d).repertoire, other.mice(d).repertoire)  # pyright: ignore[reportArgumentType]
            for d in Direction.both()
        )

    def emd_eq(self, other):
        """Return whether two distinctions are equal for the IIT 3.0 distance.

        The earth mover's distance between two cause-effect structures moves φ
        between the distinctions that they do not have in common.

        Parameters
        ----------
        other : Distinction
            The distinction to compare with.

        Returns
        -------
        bool
            True if the mechanism, φ and both repertoires are exactly equal,
            without a numerical tolerance.
        """
        return (
            # Structural identity for EMD grouping: bitwise-equal φ alongside
            # identical mechanism and repertoires, not a magnitude selection.
            # numerics: exact — structural identity, not a selection.
            self.phi == other.phi
            and self.mechanism == other.mechanism
            and self.eq_repertoires(other)
        )

    def _pandas_record(self):
        # Structured data for analysis: node sets as plain label tuples and
        # every state as its own column. Display formatting (state casing) is
        # the card's job, not the DataFrame's.
        labels = self.unit_labels

        def units(indices):
            return tuple(indices if labels is None else labels.coerce_to_labels(indices))

        def state(mice):
            specified = mice.specified_state
            return None if specified is None else tuple(specified.state)

        return {
            "phi": self.phi,
            "mechanism": units(self.mechanism),
            "mechanism_state": self.mechanism_state,
            "cause_purview": units(self.cause_purview),
            "cause_state": state(self.cause),
            "effect_purview": units(self.effect_purview),
            "effect_state": state(self.effect),
        }
