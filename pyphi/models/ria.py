# models/ria.py
"""The irreducibility of a mechanism over a purview.

:class:`RepertoireIrreducibilityAnalysis` holds the φ of one mechanism over
one purview, as a cause or as an effect, together with the minimum partition
and the probabilities that φ is computed from.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi import utils
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import Table
from pyphi.display import tone_of
from pyphi.display.mixin import FULL
from pyphi.display.mixin import HIGH
from pyphi.display.mixin import LOW
from pyphi.display.numbers import format_value
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import reason_rows
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import _cut_grid
from pyphi.models.partitions import concise_partition
from pyphi.serializable import Serializable

from . import cmp
from . import fmt
from .diff import ResultDiff
from .diff import _diff_common
from .diff import _purview_changes
from .frozen import set_fields
from .pandas import ToDictMixin
from .pandas import ToPandasMixin
from .state_specification import StateSpecification
from .state_specification import UnitState

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels


def _repertoire_table(
    repertoire: NDArray, partitioned: NDArray | None, mark_states: list
) -> Table:
    """Return a table of a repertoire, with one row for each purview state.

    The columns are the probabilities before and, if ``partitioned`` has the
    same shape, after the partition. The states in ``mark_states`` are marked
    with ``*``.
    """
    r = repertoire.squeeze()
    p = partitioned.squeeze() if partitioned is not None else None
    paired = p is not None and p.shape == r.shape
    headers = ("state", "Pr", "Pr (cut)") if paired else ("state", "Pr")
    marks = set(mark_states or [])
    rows = []
    for state in utils.all_states(r.shape):
        label = str(state)
        if state in marks:
            label += " *"
        cells: list[Any] = [label, float(r[state])]
        if paired:
            # ``paired`` is true only when ``p`` is not None.
            cells.append(float(p[state]))  # pyright: ignore[reportOptionalSubscript]
        rows.append(tuple(cells))
    return Table(headers=headers, rows=tuple(rows), grid=True)


def _read_only(array: NDArray[np.float64] | None) -> NDArray[np.float64] | None:
    """Return an array with the same values that can't be changed."""
    if array is None or not array.flags.writeable:
        return array
    return utils.np_immutable(array.copy())


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class RepertoireIrreducibilityAnalysis(
    Displayable,
    cmp.EqualByFields,
    cmp.OrderableByPhi,
    ToDictMixin,
    ToPandasMixin,
    Serializable,
):
    """The irreducibility of a mechanism over one purview, in one direction.

    :meth:`System.find_mip() <pyphi.system.System.find_mip>` returns one for any
    mechanism and purview. ``distinction.cause`` and ``distinction.effect`` are the
    analyses over the purviews that were chosen for a mechanism. ``sia.cause`` and
    ``sia.effect`` are the same analysis for a system as a whole: its mechanism and
    purview are all of the system's units, and its partition is the system's minimum
    partition.

    Attributes
    ----------
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism, as unit indices.
    purview : tuple[int, ...]
        The purview, as unit indices.
    partition : JointPartition or EdgeCut
        The partition that φ is measured over. This is normally the minimum
        partition, the one that makes the least difference: a
        :class:`~pyphi.models.partitions.JointPartition` of the mechanism and
        purview, or the system partition for ``sia.cause`` and ``sia.effect``.
    phi : float
        φ, the integrated information of the mechanism over the purview: how much
        the partition reduces what the mechanism specifies about the purview.
        Under IIT 4.0 it is the selectivity times the logarithm (base 2) of the
        ratio between the probabilities in ``repertoire`` and
        ``partitioned_repertoire``, or 0 if that is negative (Albantakis et al.
        2023, Eqs. 41 and 44). Under IIT 3.0 it is the distance between the two
        repertoires.
    signed_phi : float
        φ before negative values are set to 0. It is negative when the partition
        raises the probability that φ is based on instead of lowering it.
    normalized_phi : float or None
        φ divided by the capacity of the connections that the partition cuts.
        Partitions are compared by this value to find the minimum partition.
        Between binary units, the capacity is the number of connections cut.
        Under IIT 3.0, which does not normalize, this equals φ. ``None`` if it is
        undefined or was not recorded.
    signed_normalized_phi : float or None
        Normalized φ before negative values are set to 0.
    mechanism_state : tuple[int, ...] or None
        The current state of each unit in the mechanism.
    current_state : tuple[int, ...] or None
        The current state of each unit in the purview. It can differ from the
        state that the mechanism specifies for them, which is
        ``specified_state.state``.
    specified_state : StateSpecification or None
        The purview state that the mechanism picks out most strongly and
        selectively, the one with the greatest intrinsic specification
        (Albantakis et al. 2023, Eq. 36, where it is called intrinsic
        information). The states that tie with it are in
        ``specified_state.ties``. ``None`` under IIT 3.0, which specifies no
        states.
    selectivity : float or None
        The probability of the specified state, given the mechanism's state. It is
        one of the two factors of φ under IIT 4.0, and is lower when the
        probability is spread over many states (Albantakis et al. 2023). ``None``
        under IIT 3.0.
    repertoire : numpy.ndarray or None
        The unpartitioned probabilities that φ is computed from. Under IIT 4.0
        this is one probability, in an array without dimensions. For an effect, it
        is the probability of the specified state given the mechanism's state. For
        a cause, it is the probability of the mechanism's state given the specified
        state. Under IIT 3.0 it is the whole cause or effect repertoire, which
        :meth:`System.cause_repertoire() <pyphi.system.System.cause_repertoire>`
        and :meth:`System.effect_repertoire()
        <pyphi.system.System.effect_repertoire>` return under any version.
    partitioned_repertoire : numpy.ndarray or None
        The same probabilities as ``repertoire``, with the partition applied. Each
        part of the mechanism then acts only on its own part of the purview.
        ``None`` for a null result.
    reasons : Sequence[NullResultReason] or None
        Why φ is 0 without a full search.
    partition_margin : float or None
        How far the nearest competing partition was from being chosen instead: the
        difference between its normalized φ and that of ``partition``. It is 0 if
        they are equal, even if a further rule then decided between them;
        :attr:`partition_ties` lists only the partitions that remain tied.
        ``None`` when there was no other partition, or when they were not all
        compared. The search stops at the first partition that leaves φ at 0
        unless ``config.formalism.iit.shortcircuit_sia`` is off.
    precision : int
        The number of decimal places to which φ and the margins are compared.
    unit_labels : UnitLabels or None
        The labels of the units.

    Notes
    -----
    An analysis is true in a boolean test when φ > 0. ``<``, ``>`` and ``max()``
    compare φ. Two analyses are equal when they agree in direction, mechanism and
    its current state, purview, specified state, φ and repertoire. The partition is
    not compared, because several partitions can tie.
    """

    direction: Direction
    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    partition: JointPartition | EdgeCut = field(compare=False)
    signed_phi: float = field(compare=False)
    signed_normalized_phi: float | None = field(default=None, compare=False)
    phi: float = field(init=False, hash=False)
    normalized_phi: float | None = field(init=False, compare=False)
    mechanism_state: tuple[int, ...] | None = None
    current_state: tuple[int, ...] | None = field(default=None, compare=False)
    specified_state: StateSpecification | None = None
    selectivity: float | None = field(default=None, compare=False)
    repertoire: NDArray[np.float64] | None = field(default=None, hash=False)
    partitioned_repertoire: NDArray[np.float64] | None = field(
        default=None, compare=False
    )
    reasons: Sequence[NullResultReason] | None = field(default=None, compare=False)
    partition_margin: float | None = field(default=None, compare=False)
    precision: int = field(
        default_factory=lambda: config.numerics.precision, compare=False
    )
    unit_labels: UnitLabels | None = field(default=None, compare=False)
    _state_ties: tuple[Self, ...] | None = field(default=None, init=False, compare=False)
    _partition_ties: tuple[Self, ...] | None = field(
        default=None, init=False, compare=False
    )

    _dict_properties = ("mechanism_label", "purview_label")

    def __post_init__(self) -> None:
        signed, normalized = self.signed_phi, self.signed_normalized_phi
        # A search creates one analysis per partition, and this is faster than
        # setting each attribute.
        vars(self).update(
            phi=utils.positive_part(signed),
            signed_phi=float(signed),
            normalized_phi=(
                None if normalized is None else utils.positive_part(normalized)
            ),
            signed_normalized_phi=None if normalized is None else float(normalized),
            repertoire=_read_only(self.repertoire),
            partitioned_repertoire=_read_only(self.partitioned_repertoire),
        )

    @property
    def mechanism_label(self):
        """The labels of the mechanism, showing the current state of each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`.
        """
        return fmt.fmt_units(self.mechanism, self.unit_labels, self.mechanism_state)

    @property
    def purview_label(self):
        """The labels of the purview, showing the state specified for each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`. If no state is
        specified, as under IIT 3.0, the labels are shown as they are.
        """
        state = None if self.specified_state is None else self.specified_state.state
        return fmt.fmt_units(self.purview, self.unit_labels, state)

    @property
    def state_margin(self) -> float | None:
        """How far the nearest competing state was from being specified instead.

        See :attr:`StateSpecification.state_margin
        <pyphi.models.state_specification.StateSpecification.state_margin>`.
        """
        if self.specified_state is None:
            return None
        return self.specified_state.state_margin

    @property
    def effectively_tied(self) -> bool:
        """Whether anything here was chosen from a tie.

        True if another partition or another specified state scores the same as the
        one chosen, at the precision of the analysis. For a maximally irreducible
        cause or effect, also if another purview does.
        """
        return any(
            margin.value is not None
            and numerics.eq(margin.value, 0.0, precision=self.precision)
            for margin in self._margins()
        )

    def _margins(self) -> list[Finding]:
        """Return the margin of each choice behind this analysis, or ``None`` for it."""
        return [
            Finding(
                kind="partition_margin",
                label="MIP selection margin (normalized φ)",
                value=self.partition_margin,
            ),
            Finding(
                kind="state_margin",
                label="Specified-state margin (i_spec)",
                value=self.state_margin,
                tone=tone_of(self.direction),
            ),
        ]

    def _findings(self) -> tuple[Finding, ...]:
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in (self.reasons or [])
        ]
        if self.purview:
            findings.append(
                Finding(kind="purview", label="Purview", value=self.purview_label)
            )
        if self.partition is not None:
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="MIP",
                    value=concise_partition(self.partition),
                )
            )
        margins = [margin for margin in self._margins() if margin.value is not None]
        if margins:
            tied = Finding(
                kind="effectively_tied",
                label="Selection effectively tied",
                value=self.effectively_tied,
            )
            findings += [*margins, tied]
        return tuple(findings)

    def explain(self) -> Explanation:
        """Explain what determined φ.

        Returns
        -------
        Explanation
            The purview, partition and margins, or why the result is null.
        """
        return Explanation(
            subject=f"φ = {format_value(self.phi)}",
            level="mechanism",
            findings=self._findings(),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this analysis with another and return what changed.

        Parameters
        ----------
        other : RepertoireIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The change in φ from this analysis to ``other`` (``delta_phi``),
            whether the partition changed (``mip_changed``), and in ``changes``
            whether the purview changed or, if not, its specified state or its
            repertoire. It lists no differences in settings, because this object
            does not record its own.

        Raises
        ------
        TypeError
            If ``other`` is not an analysis of the same kind.
        """
        if not isinstance(other, RepertoireIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"Δφ = {format_value(common['delta_phi'])}",
            level="mechanism",
            changes=_purview_changes(self, other),
            **common,
        )

    @functools.cached_property
    def purview_units(self):
        """The units of the purview in their specified states.

        A frozen set of :class:`~pyphi.models.state_specification.UnitState`.
        """
        assert self.unit_labels is not None
        assert self.specified_state is not None
        return frozenset(
            (
                UnitState(index, state, label=self.unit_labels.index2label(index))
                for index, state in zip(
                    self.specified_state.purview,
                    self.specified_state.state,
                    strict=False,
                )
            )
        )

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
        assert self.specified_state is not None
        return self.specified_state.is_congruent(specified_state)

    @property
    def state_ties(self) -> tuple[Self, ...]:
        """This analysis, and one for each other state that ties with its own.

        States tie when the mechanism specifies them equally strongly and with
        the same φ.
        """
        return (self,) if self._state_ties is None else self._state_ties

    def set_state_ties(self, ties):
        """Record the tied states on this analysis and on those tied with it.

        Parameters
        ----------
        ties : Iterable[RepertoireIrreducibilityAnalysis]
            The whole group, including this analysis.
        """
        ties = tuple(ties)
        for tie in self.partition_ties:
            set_fields(tie, _state_ties=None if ties == (tie,) else ties)

    @property
    def partition_ties(self):
        """This analysis, and one for each other partition that ties with its own.

        These are the partitions that remain tied after every rule in
        ``config.formalism.iit.mip_tie_resolution``. If φ is 0, this analysis is
        the only one: a single partition that makes no difference shows that the
        mechanism is reducible, so others like it are not recorded.
        """
        return (self,) if self._partition_ties is None else self._partition_ties

    def set_partition_ties(self, ties, margin=None):
        """Record the tied partitions and the margin of the choice among partitions.

        They are also recorded on the analyses of tied states.

        Parameters
        ----------
        ties : Iterable[RepertoireIrreducibilityAnalysis]
            The whole group, including this analysis.
        margin : float, optional
            The ``partition_margin``.
        """
        ties = tuple(ties)
        margin = None if margin is None else float(margin)
        for tie in self.state_ties:
            set_fields(
                tie,
                _partition_ties=None if ties == (tie,) else ties,
                partition_margin=margin,
            )

    @property
    def ties(self):
        """An iterator over the analyses that tie in state or in partition.

        It includes this one and gives each of them once.
        """
        # Analyses that differ only in the partition are equal.
        seen = set()
        for ria in chain(self.state_ties, self.partition_ties):
            key = (ria, ria.partition)
            if key not in seen:
                seen.add(key)
                yield ria

    @property
    def num_state_ties(self):
        """How many other states tie with the one shown."""
        return 0 if self._state_ties is None else len(self._state_ties) - 1

    @property
    def num_partition_ties(self):
        """How many other partitions tie with the one shown."""
        return 0 if self._partition_ties is None else len(self._partition_ties) - 1

    def __bool__(self):
        """A RepertoireIrreducibilityAnalysis is ``True`` if it has φ > 0."""
        if self.selectivity is not None:
            return numerics.strictly_positive(self.phi)
        return numerics.is_positive(self.phi, precision=self.precision)

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        side = "" if self.direction is None else f"{self.direction.name.lower()} "
        compact = (
            f"{cls}(mechanism={self.mechanism_label}, "
            f"{side}purview={self.purview_label}, "
            f"{fmt.SMALL_PHI}={format_value(self.phi)})"
        )
        if verbosity == LOW:
            return Description(title=cls, compact=compact)

        summary: list[Row] = [
            Row(fmt.SMALL_PHI, self.phi),
            Row(f"Normalized {fmt.SMALL_PHI}", self.normalized_phi),
            *reason_rows(fmt.SMALL_PHI, self.phi, self.reasons),
            Row(
                "Direction",
                self.direction.name if self.direction is not None else None,
                tone=tone_of(self.direction),
            ),
            Row("Mechanism", self.mechanism_label),
            Row("Purview", self.purview_label),
        ]
        if self.specified_state is not None:
            ss = self.specified_state
            summary.append(Row("Specified state", ss.state))
            summary.append(Row("Intrinsic specification", ss.intrinsic_specification))
            if verbosity >= FULL and ss.state_margin is not None:
                summary.append(Row("State margin", ss.state_margin))
        if self.selectivity is not None:
            summary.append(Row("Selectivity", self.selectivity))
        sections = [Section(rows=tuple(summary))]

        # Section order: Repertoire, MIP, Ties.
        if verbosity >= HIGH and self.repertoire is not None:
            sections.append(self._repertoire_section())

        # MIP: the concise partition headline, plus its cut grid at FULL.
        mip_rows = [Row("Partition", concise_partition(self.partition))]
        if verbosity >= FULL and self.partition_margin is not None:
            mip_rows.append(Row("Selection margin", self.partition_margin))
        mip_body = (
            (_cut_grid(self.partition),)
            if verbosity >= FULL
            and self.partition
            and self.partition.num_connections_cut()
            else ()
        )
        sections.append(Section(label="MIP", rows=tuple(mip_rows), body=mip_body))

        ties_rows = self._ties_rows(verbosity)
        if verbosity >= FULL and any(m.value is not None for m in self._margins()):
            ties_rows.append(Row("Effectively tied", self.effectively_tied))
        if ties_rows:
            sections.append(Section(label="Ties", rows=tuple(ties_rows)))

        return Description(title=cls, sections=tuple(sections), compact=compact)

    def _ties_rows(self, verbosity: int) -> list[Row]:  # noqa: ARG002
        counts = {
            "State ties": self.num_state_ties,
            "Partition ties": self.num_partition_ties,
        }
        # A 0 would not mean that nothing ties: a rule may have decided, and if φ is
        # 0, other partitions and purviews with φ = 0 are not recorded.
        return [Row(label, count) for label, count in counts.items() if count]

    def _repertoire_section(self) -> Section:
        repertoire = self.repertoire
        assert repertoire is not None  # guarded by the caller
        mark_states = (
            [s.state for s in self.specified_state.ties]
            if self.specified_state is not None
            else []
        )
        if repertoire.size == 1:
            rows = [Row("Forward probability", repertoire.item())]
            if self.partitioned_repertoire is not None:
                rows.append(
                    Row(
                        "Partitioned forward probability",
                        self.partitioned_repertoire.item(),
                    )
                )
            return Section(label="Repertoire", rows=tuple(rows))
        table = _repertoire_table(repertoire, self.partitioned_repertoire, mark_states)
        return Section(label="Repertoire", body=(table,))

    def _pandas_record(self):
        labels = self.unit_labels
        spec = self.specified_state

        def labelled(nodes):
            if labels is None:
                return tuple(nodes)
            return tuple(labels.coerce_to_labels(nodes))

        return {
            "phi": float(self.phi),
            "direction": str(self.direction),
            "mechanism": labelled(self.mechanism),
            "purview": labelled(self.purview),
            "mechanism_state": (
                None if self.mechanism_state is None else tuple(self.mechanism_state)
            ),
            "current_state": (
                None if self.current_state is None else tuple(self.current_state)
            ),
            "specified_state": (
                None if spec is None else tuple(int(x) for x in spec.state)
            ),
            "intrinsic_specification": (
                None if spec is None else float(spec.intrinsic_specification)
            ),
            "partition_margin": (
                None if self.partition_margin is None else float(self.partition_margin)
            ),
            "state_margin": (
                None if self.state_margin is None else float(self.state_margin)
            ),
            "effectively_tied": self.effectively_tied,
        }


def _null_ria(
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: NDArray[np.float64] | None = None,
    phi: float = 0.0,
    **kwargs: Any,
) -> RepertoireIrreducibilityAnalysis:
    """Return an analysis with φ = 0 and an empty partition."""
    return RepertoireIrreducibilityAnalysis(
        direction=direction,
        mechanism=mechanism,
        purview=purview,
        partition=JointPartition(),
        signed_phi=phi,
        signed_normalized_phi=phi,
        repertoire=repertoire,
        **kwargs,
    )
