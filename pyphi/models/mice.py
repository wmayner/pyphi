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

from itertools import chain
from typing import TYPE_CHECKING

import numpy as np

from pyphi import connectivity
from pyphi import numerics
from pyphi.direction import Direction
from pyphi.display import LOW
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.mixin import FULL
from pyphi.display.numbers import format_value
from pyphi.exceptions import WrongDirectionError
from pyphi.models import fmt
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.serializable import Serializable

from .pandas import ToDictFromExplicitAttrsMixin
from .pandas import ToPandasMixin
from .ria import _ria_dict_attrs

if TYPE_CHECKING:
    from .distinction import Distinction

from . import cmp
from ._lazy_ties import MappedMiceTieSequence
from ._lazy_ties import PartitionTieSequence


class MaximallyIrreducibleCauseOrEffect(
    Displayable,
    cmp.Orderable,
    ToDictFromExplicitAttrsMixin,
    ToPandasMixin,
    Serializable,
):
    """The cause or the effect that a mechanism specifies.

    This is the base class of :class:`MaximallyIrreducibleCause` and
    :class:`MaximallyIrreducibleEffect`. ``distinction.cause`` and
    ``distinction.effect`` hold one of each, and
    :meth:`System.mic() <pyphi.system.System.mic>` and
    :meth:`System.mie() <pyphi.system.System.mie>` compute one by itself.

    Its properties are those of the analysis (:attr:`ria`) of the purview that
    was chosen. It adds the purviews that tied for the choice
    (:attr:`purview_ties`) and the margin by which the purview was chosen
    (:attr:`purview_margin`).

    Attributes
    ----------
    parent : Distinction
        The distinction that this is the cause or the effect of. It is set only
        for the ``cause`` and ``effect`` of a distinction.

    Notes
    -----
    A cause or effect is true in a boolean test when its φ > 0. ``<``, ``>`` and
    ``max()`` compare φ.
    """

    parent: Distinction  # Set by Distinction.__init__

    def __init__(self, ria):
        self._ria = ria
        self._state_ties = None
        self._partition_ties = None
        self._purview_ties = None
        self._purview_margin = None

    def _owned_copy(self, margin):
        """Copy this cause or effect with its ties, sharing the analyses behind them.

        A group of ties may contain its owner, share members with other groups
        and form cycles. Each resolved distinction needs its own parent links and
        margins.
        """
        root = type(self)(self._ria)
        copies = {id(self): root}
        groups = {}
        pending = [self]

        def copy_of(peer):
            if id(peer) not in copies:
                copies[id(peer)] = type(peer)(peer._ria)
                pending.append(peer)
            return copies[id(peer)]

        while pending:
            original = pending.pop()
            owner = copies[id(original)]
            owner._purview_margin = original._purview_margin
            for field in ("_state_ties", "_partition_ties", "_purview_ties"):
                group = getattr(original, field)
                if group is None:
                    continue
                if id(group) not in groups:
                    if isinstance(group, MappedMiceTieSequence):
                        groups[id(group)] = MappedMiceTieSequence(
                            copy_of(group.owner), group.owner.ria.partition_ties
                        )
                    else:
                        peers = [copy_of(peer) for peer in group]
                        groups[id(group)] = (
                            peers if isinstance(group, list) else tuple(peers)
                        )
                setattr(owner, field, groups[id(group)])
        if root._purview_margin is None:
            root._purview_margin = margin
        return root

    @property
    def phi(self):
        """φ, the integrated information of this cause or effect.

        How much the mechanism's minimum partition reduces what the mechanism
        specifies about the purview.
        """
        return self._ria.phi

    @property
    def signed_phi(self):
        """φ before negative values are set to 0.

        See :attr:`RepertoireIrreducibilityAnalysis.signed_phi
        <pyphi.models.ria.RepertoireIrreducibilityAnalysis.signed_phi>`.
        """
        return self._ria.signed_phi

    @property
    def normalized_phi(self):
        """φ divided by the capacity of the connections that the partition cuts.

        See :attr:`RepertoireIrreducibilityAnalysis.normalized_phi
        <pyphi.models.ria.RepertoireIrreducibilityAnalysis.normalized_phi>`.
        """
        return self._ria.normalized_phi

    @property
    def signed_normalized_phi(self):
        """Normalized φ before negative values are set to 0, or ``None`` if unknown."""
        return self._ria.signed_normalized_phi

    @property
    def direction(self):
        """``Direction.CAUSE`` or ``Direction.EFFECT``."""
        return self._ria.direction

    @property
    def mechanism(self):
        """The mechanism, as unit indices."""
        return self._ria.mechanism

    @property
    def mechanism_label(self):
        """The labels of the mechanism, showing the current state of each unit."""
        return self._ria.mechanism_label

    @property
    def mechanism_state(self):
        """The current state of each unit in the mechanism."""
        return self._ria.mechanism_state

    @property
    def purview(self):
        """The purview with the greatest φ, as unit indices."""
        return self._ria.purview

    @property
    def purview_label(self):
        """The labels of the purview, showing the state specified for each unit."""
        return self.ria.purview_label

    @property
    def purview_units(self):
        """The units of the purview in their specified states.

        A frozen set of :class:`~pyphi.models.state_specification.UnitState`.
        """
        return self.ria.purview_units

    @property
    def current_state(self):
        """The current state of each unit in the purview.

        It can differ from the state that the mechanism specifies for them,
        which is ``specified_state.state``.
        """
        return self._ria.current_state

    @property
    def mip(self):
        """The minimum partition of the mechanism and purview.

        It is the partition that makes the least difference to what the
        mechanism specifies about the purview. The same as :attr:`partition`.
        """
        return self._ria.partition

    @property
    def repertoire(self):
        """The unpartitioned probabilities that φ is computed from.

        See :attr:`RepertoireIrreducibilityAnalysis.repertoire
        <pyphi.models.ria.RepertoireIrreducibilityAnalysis.repertoire>`.
        """
        return self._ria.repertoire

    @property
    def partitioned_repertoire(self):
        """The same probabilities as :attr:`repertoire`, under the minimum partition."""
        return self._ria.partitioned_repertoire

    @property
    def selectivity(self):
        """The probability of the specified state, given the mechanism's state."""
        return self._ria.selectivity

    @property
    def specified_state(self):
        """The purview state that the mechanism specifies.

        A :class:`~pyphi.models.state_specification.StateSpecification`. The
        state itself is ``specified_state.state``, and the states that tie with
        it are in ``specified_state.ties``. ``None`` under IIT 3.0, which
        specifies no states.
        """
        return self._ria.specified_state

    @property
    def ria(self):
        """The analysis of the mechanism over the chosen purview."""
        return self._ria

    @property
    def unit_labels(self):
        """The labels of the units, as a :class:`~pyphi.labels.UnitLabels`."""
        return self.ria.unit_labels

    @property
    def partition(self):
        """The minimum partition of the mechanism and purview."""
        return self.ria.partition

    @property
    def reasons(self):
        """Why φ is 0 without a full search, or ``None``.

        One or more :class:`~pyphi.models.explanation.NullResultReason`.
        """
        return self.ria.reasons

    @property
    def purview_margin(self):
        """How far the nearest competing purview was from being chosen instead.

        The difference between φ here and the largest φ of any other purview. If
        it is small, a slight change in the transition probabilities could change
        the purview, and with it the relations, while φ hardly changes.

        It is 0 when another purview has the same φ, even if a further rule then
        decided between them, as under IIT 3.0, which prefers the larger purview.
        ``None`` when there was no other purview, or when
        ``config.formalism.iit.mip_search`` is ``"UPPER_BOUND"``. The margin is
        ignored when comparing objects for equality.

        Purviews with a unit that has no connection with the mechanism are not
        compared. If the substrate was given a connectivity matrix, the margin can
        therefore be too large, or ``None`` although there was another purview.
        """
        return self._purview_margin

    @purview_margin.setter
    def purview_margin(self, value):
        self._purview_margin = None if value is None else float(value)

    @property
    def partition_margin(self):
        """How far the nearest competing partition was from being chosen instead.

        See :attr:`RepertoireIrreducibilityAnalysis.partition_margin
        <pyphi.models.ria.RepertoireIrreducibilityAnalysis.partition_margin>`.
        """
        return self.ria.partition_margin

    @property
    def state_margin(self):
        """How far the nearest competing state was from being specified instead.

        See :attr:`StateSpecification.state_margin
        <pyphi.models.state_specification.StateSpecification.state_margin>`.
        """
        return self.ria.state_margin

    @property
    def effectively_tied(self):
        """Whether the purview, state or partition was chosen from a tie.

        True if some alternative scores the same as the one chosen, at the
        precision of the analysis.
        """
        return (
            self.purview_margin is not None
            and numerics.eq(
                float(self.purview_margin), 0.0, precision=self.ria.precision
            )
        ) or self.ria.effectively_tied

    def explain(self):
        """Explain what determined φ.

        Returns
        -------
        Explanation
            The purview, minimum partition and margins, or why the result is
            null.
        """
        explanation = self.ria.explain()
        if self.purview_margin is None:
            return explanation
        return Explanation(
            subject=explanation.subject,
            level=explanation.level,
            findings=(
                *explanation.findings,
                Finding(
                    kind="purview_margin",
                    label="Purview selection margin (φ)",
                    value=self.purview_margin,
                    tone=tone_of(self.direction),
                ),
            ),
        )

    def diff(self, other):
        """Compare this cause or effect with another and return what changed.

        Parameters
        ----------
        other : MaximallyIrreducibleCauseOrEffect or RepertoireIrreducibilityAnalysis
            The cause or effect to compare with.

        Returns
        -------
        ResultDiff
            The change in φ from this object to ``other`` (``delta_phi``), and
            whether the purview and the minimum partition changed.

        Raises
        ------
        TypeError
            If ``other`` is neither of these types.
        """
        other_ria = other.ria if hasattr(other, "ria") else other
        return self.ria.diff(other_ria)

    def _partition_owner(self):
        """Return the object that holds the group of tied partitions."""
        group = self._partition_ties
        if group is None and isinstance(self.ria._partition_ties, PartitionTieSequence):
            group = self.partition_ties
        return group.owner if isinstance(group, MappedMiceTieSequence) else self

    @property
    def state_ties(self):
        """This cause or effect, and one for each other state that ties with its own.

        They have the same purview. States tie when the mechanism specifies them
        equally strongly and with the same φ.
        """
        owner = self._partition_owner()
        if owner is not self:
            return owner.state_ties
        if self._state_ties is None:
            self._state_ties = (
                self,
                *tuple(
                    type(self)(tie) for tie in self.ria.state_ties if tie is not self.ria
                ),
            )
        return self._state_ties

    def set_state_ties(self, ties):
        """Record the tied states on this object and on those tied with it.

        Parameters
        ----------
        ties : Iterable[MaximallyIrreducibleCauseOrEffect]
            The whole group, including this object.
        """
        ties = tuple(ties)
        self._state_ties = ties
        if isinstance(self._partition_ties, MappedMiceTieSequence):
            self._partition_ties.owner._state_ties = ties
            targets = filter(None, [self.purview_ties])
        elif isinstance(self.ria._partition_ties, PartitionTieSequence):
            targets = filter(None, [self.purview_ties])
        else:
            targets = filter(None, [self.partition_ties, self.purview_ties])
        for tie in chain.from_iterable(targets):
            tie._state_ties = ties

    @property
    def num_state_ties(self):
        """How many other states tie with the one shown."""
        return self.ria.num_state_ties

    @property
    def partition_ties(self):
        """This cause or effect, and one for each other partition that ties with its own.

        See :attr:`RepertoireIrreducibilityAnalysis.partition_ties
        <pyphi.models.ria.RepertoireIrreducibilityAnalysis.partition_ties>`.
        """
        if self._partition_ties is None:
            ria_ties = self.ria.partition_ties
            if isinstance(ria_ties, PartitionTieSequence):
                owner = self
                if self.ria is not ria_ties.winner:
                    owner = type(self)(ria_ties.winner)
                    owner._state_ties = self._state_ties
                    owner._purview_ties = self._purview_ties
                    owner._purview_margin = self._purview_margin
                self._partition_ties = owner._partition_ties = MappedMiceTieSequence(
                    owner, ria_ties
                )
            else:
                self._partition_ties = (
                    self,
                    *tuple(type(self)(tie) for tie in ria_ties if tie is not self.ria),
                )
        return self._partition_ties

    def set_partition_ties(self, ties):
        """Record the tied partitions on this object and on those tied with it.

        Parameters
        ----------
        ties : Iterable[MaximallyIrreducibleCauseOrEffect]
            The whole group, including this object.
        """
        if not isinstance(ties, MappedMiceTieSequence):
            ties = tuple(ties)
        self._partition_ties = ties
        # Update partition ties on other tied objects
        for tie in chain.from_iterable(
            filter(None, [self.state_ties, self.purview_ties])
        ):
            tie._partition_ties = ties

    @property
    def num_partition_ties(self):
        """How many other partitions tie with the one shown."""
        return self.ria.num_partition_ties

    @property
    def purview_ties(self):
        """This cause or effect, and one for each other purview that ties with its own.

        These are the purviews that remain tied after every rule in
        ``config.formalism.iit.purview_tie_resolution``. A purview with the same
        φ that one of the rules excluded is not listed, although it makes
        :attr:`purview_margin` 0. ``None`` if ties were not recorded.
        """
        return self._partition_owner()._purview_ties

    def set_purview_ties(self, ties):
        """Record the tied purviews on this object and on those tied with it.

        Parameters
        ----------
        ties : Iterable[MaximallyIrreducibleCauseOrEffect]
            The whole group, including this object.
        """
        ties = ties if isinstance(ties, list) else tuple(ties)
        self._purview_ties = ties
        # Update purview ties on other tied objects without materializing lazy sets.
        if isinstance(self._partition_ties, MappedMiceTieSequence):
            self._partition_ties.owner._purview_ties = ties
            targets = self.state_ties
        elif isinstance(self.ria._partition_ties, PartitionTieSequence):
            targets = self.state_ties
        else:
            targets = chain(self.state_ties, self.partition_ties)
        for tie in targets:
            tie._purview_ties = ties

    @property
    def num_purview_ties(self):
        """How many other purviews tie with the one shown.

        NaN if ties were not recorded.
        """
        ties = self.purview_ties
        return np.nan if ties is None else len(ties) - 1

    def flip(self):
        """Return the effect of the same distinction for a cause, or the reverse.

        Only the ``cause`` and ``effect`` of a distinction know the other one.
        """
        return self.parent.mice(self.direction.flip())

    def is_congruent(self, specified_state):
        """Return whether the specified state agrees with another specified state.

        Parameters
        ----------
        specified_state : StateSpecification
            A specified state in the same direction, such as
            ``sia.system_state.cause`` for a cause.

        Returns
        -------
        bool
            True if the two have the same direction and give the same state to
            every unit that they share.
        """
        return self.ria.is_congruent(specified_state)

    def _describe(self, verbosity: int) -> Description:
        direction_label = (
            self.direction.name.title() if self.direction is not None else ""
        )
        title = f"MaximallyIrreducible{direction_label}"
        compact = f"{title}({fmt.SMALL_PHI}={format_value(self.phi)})"
        if verbosity == LOW:
            return Description(title=title, compact=compact)
        # Inherit the RIA's sections, adding the purview-ties count (and, at
        # FULL verbosity, the purview-selection margin) to its "Ties" section.
        extra_rows = [Row("Purview ties", self.num_purview_ties)]
        if verbosity >= FULL and self.purview_margin is not None:
            extra_rows.append(Row("Purview margin", self.purview_margin))
        sections = []
        injected = False
        for sec in self.ria._describe(verbosity).sections:
            if sec.label == "Ties":
                sections.append(
                    Section(label="Ties", rows=(*sec.rows, *extra_rows), body=sec.body)
                )
                injected = True
            else:
                sections.append(sec)
        if not injected:
            sections.append(Section(label="Ties", rows=tuple(extra_rows)))
        return Description(title=title, sections=tuple(sections), compact=compact)

    def order_by(self):
        """Return the value that comparison operators use, which is φ."""
        return self.ria.order_by()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MaximallyIrreducibleCauseOrEffect):
            return NotImplemented
        return self.ria == other.ria

    def __hash__(self):
        return hash(self._ria)

    def __bool__(self) -> bool:
        """A MICE is ``True`` if φ > 0."""
        return bool(self.ria)

    _dict_attrs = _ria_dict_attrs

    def to_dict(self):
        """Return the main properties of the cause or effect as a dictionary.

        Returns
        -------
        dict[str, Any]
            Property names and values, with ``"is_mice"`` set to True to
            distinguish it from the analysis of an arbitrary purview.
        """
        dct = super().to_dict()
        dct["is_mice"] = True
        return dct

    def _pandas_record(self):
        record = self.ria._pandas_record()
        record["purview_margin"] = (
            None if self.purview_margin is None else float(self.purview_margin)
        )
        record["effectively_tied"] = self.effectively_tied
        return record

    def _relevant_connections(self, system):
        """Return a matrix of the connections between the mechanism and the purview.

        For a cause they run from the purview to the mechanism, and for an
        effect from the mechanism to the purview.

        Parameters
        ----------
        system : System
            The system that the cause or effect belongs to.

        Returns
        -------
        np.ndarray
            An N × N matrix, where N is the size of the substrate. Entry
            ``[i, j]`` is 1 if unit ``i`` is at the start and unit ``j`` at the
            end of such a connection, and 0 otherwise.
        """
        _from, to = self.direction.order(self.mechanism, self.purview)
        return connectivity.relevant_connections(system.substrate.size, _from, to)

    def damaged_by_cut(self, system):
        """Return whether the partition applied to a system affects this result.

        Parameters
        ----------
        system : System
            A system to which a partition has been applied.

        Returns
        -------
        bool
            True if ``system.partition`` cuts connections within the mechanism
            or between the mechanism and the purview.
        """
        _from, to = self.direction.order(self.mechanism, self.purview)
        return system.partition.splits_mechanism(
            self.mechanism
        ) or system.partition.cuts_connections(_from, to)

    def __getstate__(self):
        dct = self.__dict__.copy()
        dct["parent"] = None
        return dct


class MaximallyIrreducibleCause(MaximallyIrreducibleCauseOrEffect):
    """The maximally irreducible cause (MIC) that a mechanism specifies.

    It is the cause purview with the greatest φ, in the state that the mechanism
    specifies for it. ``distinction.cause`` holds one, and
    :meth:`System.mic() <pyphi.system.System.mic>` computes one by itself.

    Parameters
    ----------
    ria : RepertoireIrreducibilityAnalysis
        The analysis of the mechanism over that purview, in the cause direction.

    Raises
    ------
    WrongDirectionError
        If ``ria`` is in the effect direction.
    """

    def __init__(self, ria):
        if ria.direction != Direction.CAUSE:
            raise WrongDirectionError(
                "A MIC must be initialized with a RIA in the cause direction."
            )
        super().__init__(ria)

    def order_by(self):
        """Return the value that comparison operators use, which is φ."""
        return self.ria.order_by()

    @property
    def direction(self):
        """``Direction.CAUSE``."""
        return self._ria.direction


class MaximallyIrreducibleEffect(MaximallyIrreducibleCauseOrEffect):
    """The maximally irreducible effect (MIE) that a mechanism specifies.

    It is the effect purview with the greatest φ, in the state that the
    mechanism specifies for it. ``distinction.effect`` holds one, and
    :meth:`System.mie() <pyphi.system.System.mie>` computes one by itself.

    Parameters
    ----------
    ria : RepertoireIrreducibilityAnalysis
        The analysis of the mechanism over that purview, in the effect
        direction.

    Raises
    ------
    WrongDirectionError
        If ``ria`` is in the cause direction.
    """

    def __init__(self, ria):
        if ria.direction != Direction.EFFECT:
            raise WrongDirectionError(
                "A MIE must be initialized with a RIA in the effect direction."
            )
        super().__init__(ria)

    @property
    def direction(self):
        """``Direction.EFFECT``."""
        return self._ria.direction
