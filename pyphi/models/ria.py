# models/ria.py
"""Mechanism-level repertoire irreducibility analysis (RIA).

A :class:`RepertoireIrreducibilityAnalysis` records the result of testing a
mechanism's irreducibility against a single partition in one temporal
direction. It carries both the canonical ``|·|+``-clamped ``phi`` (Eqs.
19-20) and the raw ``signed_phi`` for diagnostic use.

:class:`~pyphi.models.explanation.NullResultReason` enumerates reasons the
analysis returned a trivial null result. ``_null_ria`` is the convenience
constructor used when short-circuiting.
"""

from __future__ import annotations

import functools
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from more_itertools import unique_everseen
from numpy.typing import ArrayLike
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
from pyphi.measures.distribution import DistanceResult
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import _display_value
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import _cut_grid
from pyphi.models.partitions import concise_partition
from pyphi.serializable import Serializable

from . import cmp
from . import fmt
from ._lazy_ties import PartitionTieSequence
from .diff import Change
from .diff import ResultDiff
from .diff import _diff_common
from .pandas import ToDictFromExplicitAttrsMixin
from .pandas import ToPandasMixin
from .state_specification import StateSpecification
from .state_specification import UnitState
from .state_specification import normalization_factor

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels


_ria_dict_attrs = [
    "phi",
    "direction",
    "mechanism",
    "mechanism_label",
    "mechanism_state",
    "purview",
    "purview_label",
    "current_state",
    "partition",
    "repertoire",
    "partitioned_repertoire",
    "specified_state",
    "unit_labels",
]


def _repertoire_table(
    repertoire: NDArray, partitioned: NDArray | None, mark_states: list
) -> Table:
    """Distribution grid for a repertoire: rows = purview states, columns = ``Pr``
    (and ``Pr (cut)`` when a partitioned repertoire of matching shape is given).

    Tied specified states are marked with ``*``.
    """
    r = repertoire.squeeze()
    p = partitioned.squeeze() if partitioned is not None else None
    paired = p is not None and p.shape == r.shape
    headers = ("state", "Pr", "Pr (cut)") if paired else ("state", "Pr")
    marks = set(mark_states or [])
    rows = []
    for state in utils.all_states(r.shape):
        label = "(" + ",".join(map(str, state)) + ")"
        if state in marks:
            label += " *"
        cells: list[Any] = [label, float(r[state])]
        if paired:
            # ``paired`` is true only when ``p`` is not None.
            cells.append(float(p[state]))  # pyright: ignore[reportOptionalSubscript]
        rows.append(tuple(cells))
    return Table(headers=headers, rows=tuple(rows), grid=True)


class RepertoireIrreducibilityAnalysis(
    Displayable,
    cmp.OrderableByPhi,
    ToDictFromExplicitAttrsMixin,
    ToPandasMixin,
    Serializable,
):
    """An analysis of the irreducibility (φ) of a mechanism over a purview,
    for a given partition, in one temporal direction.

    These can be compared with the built-in Python comparison operators (``<``,
    ``>``, etc.). Comparison is by φ value (:meth:`order_by`).
    """

    _phi: float
    _signed_phi: float | DistanceResult
    _direction: Direction
    _mechanism: tuple[int, ...]
    _purview: tuple[int, ...]
    _partition: JointPartition
    _mechanism_state: tuple[int, ...] | None
    _current_state: tuple[int, ...] | None
    _repertoire: NDArray[np.float64] | None
    _partitioned_repertoire: NDArray[np.float64] | None
    _specified_state: StateSpecification | None
    _partition_ties: (
        tuple[RepertoireIrreducibilityAnalysis, ...] | PartitionTieSequence | None
    )
    _state_ties: tuple[RepertoireIrreducibilityAnalysis, ...] | None
    _selectivity: float | None
    _reasons: list[NullResultReason] | None
    _normalized_phi: float | None
    _signed_normalized_phi: float | None
    _unit_labels: UnitLabels | None
    _partition_margin: float | None

    def __init__(
        self,
        phi: float,
        direction: Direction,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        partition: JointPartition,
        repertoire: ArrayLike | None,
        partitioned_repertoire: ArrayLike | None,
        specified_state: StateSpecification | None = None,
        mechanism_state: tuple[int, ...] | None = None,
        current_state: tuple[int, ...] | None = None,
        unit_labels: UnitLabels | None = None,
        selectivity: float | None = None,
        reasons: list[NullResultReason] | None = None,
        signed_phi: float | DistanceResult | None = None,
        partition_margin: float | None = None,
        signed_normalized_phi: float | None = None,
        *,
        precision: int | None = None,
        _derive_normalization: bool = True,
    ) -> None:
        # ``signed_phi`` is the raw integration value, possibly negative
        # under preventative-cause semantics. ``phi`` exposes the ``|·|+``
        # clamp (Eqs. 19-20). Construction accepts the signed value as
        # ``phi``; if ``signed_phi`` is not supplied explicitly it is
        # snapshotted from ``phi`` before the clamp is applied.
        if signed_phi is None:
            signed_phi = phi
        clamped_phi = utils.positive_part(signed_phi)
        if isinstance(phi, DistanceResult):
            self._phi = type(phi)(clamped_phi, **phi._public_aux_data())
        else:
            self._phi = float(clamped_phi)
        if isinstance(signed_phi, DistanceResult):
            self._signed_phi = signed_phi
        else:
            self._signed_phi = float(signed_phi)
        self.precision = config.numerics.precision if precision is None else precision
        self._direction = direction
        self._mechanism = mechanism
        self._purview = purview
        self._partition = partition
        self._mechanism_state = mechanism_state
        self._current_state = current_state

        def _repertoire(repertoire: ArrayLike | None) -> NDArray[np.float64] | None:
            if repertoire is None:
                return None
            return np.array(repertoire)

        self._repertoire = _repertoire(repertoire)
        self._partitioned_repertoire = _repertoire(partitioned_repertoire)
        self._specified_state = specified_state
        self._partition_ties = None
        self._state_ties = None
        self._selectivity = selectivity
        self._reasons = reasons
        self._partition_margin = (
            None if partition_margin is None else float(partition_margin)
        )

        # A new computation can derive a binary normalization from its
        # configuration. Reconstructing or relabeling an older result must
        # leave the value unknown if the rule was never recorded.
        if signed_normalized_phi is not None:
            self._signed_normalized_phi = float(signed_normalized_phi)
            self._normalized_phi = float(utils.positive_part(signed_normalized_phi))
        else:
            norm = (
                normalization_factor(self._partition) if _derive_normalization else None
            )
            if norm is None:
                self._normalized_phi = None
                self._signed_normalized_phi = None
            else:
                # Compute the signed normalized phi (raw) first, then derive
                # the clamped canonical value.
                if isinstance(signed_phi, DistanceResult):
                    signed_norm = float(signed_phi) * norm
                else:
                    signed_norm = signed_phi * norm
                self._signed_normalized_phi = float(signed_norm)
                self._normalized_phi = float(utils.positive_part(signed_norm))

        # Optional labels - only used to generate nice labeled reprs
        self._unit_labels = unit_labels

    @property
    # ``OrderableByPhi`` declares ``phi`` as an attribute; here a property.
    def phi(self) -> float:  # pyright: ignore[reportIncompatibleVariableOverride]
        """float: Canonical φ value (``|·|+`` clamped).

        This is ``positive_part(signed_phi)`` — the integrated information
        value with the ``|·|+`` positive-part operator applied. That operator
        is defined in Albantakis et al. (2023), Eqs. 19-20, where it sets
        negative integrated-information values to zero. Always non-negative.
        For the raw value before clamping (which may be negative under
        preventative-cause semantics), see ``signed_phi``.
        """
        return self._phi

    @property
    def signed_phi(self) -> float | DistanceResult:
        """The raw φ before the ``|·|+`` clamp.

        When negative, flags preventative-cause structure that the
        clamped ``phi`` hides. Surfaced for diagnostic inspection of
        substrates with preventative mechanisms.
        """
        return self._signed_phi

    @property
    def normalized_phi(self):
        """float or None: Canonical normalized φ (``|·|+`` clamped).

        Absent when normalization is undefined or an older result recorded
        neither the value nor the normalization rule.
        """
        return self._normalized_phi

    @property
    def signed_normalized_phi(self):
        """float or None: Raw normalized φ before the ``|·|+`` clamp, if known."""
        return self._signed_normalized_phi

    @property
    def direction(self):
        """Direction: CAUSE or EFFECT."""
        return self._direction

    @property
    def mechanism(self):
        """tuple[int]: The mechanism that was analyzed."""
        return self._mechanism

    @property
    def mechanism_label(self):
        """tuple[str]: The labels of the mechanism nodes."""
        assert self.unit_labels is not None
        return self.unit_labels.label_string(
            self.mechanism,
            # ``mechanism_state`` is optional; a label needs it set.
            self.mechanism_state,  # pyright: ignore[reportArgumentType]
        )

    @property
    def mechanism_state(self):
        """tuple[int]: The current state of the mechanism."""
        return self._mechanism_state

    @property
    def purview(self):
        """tuple[int]: The purview over which the mechanism was analyzed."""
        return self._purview

    @property
    def purview_label(self):
        """str: The purview node labels, cased by the specified state (see
        :meth:`pyphi.labels.UnitLabels.label_string`). Uncased when the
        analysis specifies no state: null analyses, and IIT 3.0, which has
        no specified states."""
        assert self.unit_labels is not None
        if self.specified_state is None:
            return fmt.fmt_units(self.purview, unit_labels=self.unit_labels)
        return self.unit_labels.label_string(self.purview, self.specified_state.state)

    @property
    def current_state(self):
        """tuple[int]: The current state of the purview units. The state the
        mechanism specifies over them is ``specified_state.state``."""
        return self._current_state

    @property
    def partition(self):
        """JointPartition: The partition of the mechanism-purview pair that was
        analyzed.
        """
        return self._partition

    @property
    def repertoire(self):
        """np.ndarray: The repertoire of the mechanism over the purview."""
        return self._repertoire

    @property
    def partitioned_repertoire(self):
        """np.ndarray: The partitioned repertoire of the mechanism over the
        purview. This is the product of the repertoires of each part of the
        partition.
        """
        return self._partitioned_repertoire

    @property
    def selectivity(self):
        """float: The selectivity factor."""
        return self._selectivity

    @property
    def reasons(self):
        """Reasons why the computation short-circuited."""
        return self._reasons

    @property
    def partition_margin(self) -> float | None:
        """The gap in (clamped) normalized φ between this MIP and the best
        competing mechanism partition.

        Zero when a competitor's normalized φ is at or below the
        selected value. :attr:`partition_ties` lists the partitions
        remaining after every tie breaker. A positive margin can
        trigger :attr:`effectively_tied` for sensitivity analysis.
        ``None`` when there is no competitor or the sweep stops early.
        Set ``shortcircuit_sia=False`` to disable the early stop. Excluded
        from equality and hashing.
        """
        return self._partition_margin

    @partition_margin.setter
    def partition_margin(self, value: float | None) -> None:
        self._partition_margin = None if value is None else float(value)

    @property
    def state_margin(self) -> float | None:
        """The intrinsic-information gap between the specified purview state
        and the best competing state
        (:attr:`~pyphi.models.state_specification.StateSpecification.state_margin`).
        """
        if self.specified_state is None:
            return None
        return self.specified_state.state_margin

    @property
    def effectively_tied(self) -> bool:
        """Whether the partition or specified-state selection is within
        ``config.numerics.precision`` of a tie."""
        return any(
            margin is not None
            and numerics.eq(float(margin), 0.0, precision=self.precision)
            for margin in (self.partition_margin, self.state_margin)
        )

    def _findings(self) -> tuple[Finding, ...]:
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in (self.reasons or [])
        ]
        if self.purview:
            findings.append(Finding(kind="purview", label="Purview", value=self.purview))
        if self.partition is not None:
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="MIP",
                    value=concise_partition(self.partition),
                )
            )
        if self.partition_margin is not None:
            findings.append(
                Finding(
                    kind="partition_margin",
                    label="MIP selection margin (normalized φ)",
                    value=self.partition_margin,
                )
            )
        if self.state_margin is not None:
            findings.append(
                Finding(
                    kind="state_margin",
                    label="Specified-state margin (i_spec)",
                    value=self.state_margin,
                    tone=tone_of(self.direction),
                )
            )
        if self.partition_margin is not None or self.state_margin is not None:
            findings.append(
                Finding(
                    kind="effectively_tied",
                    label="Selection effectively tied",
                    value=self.effectively_tied,
                )
            )
        return tuple(findings)

    def explain(self) -> Explanation:
        """A typed account of why this φ value came out as it did."""
        return Explanation(
            subject=f"φ = {format_value(self.phi)}",
            level="mechanism",
            findings=self._findings(),
        )

    def diff(self, other) -> ResultDiff:
        """Structured delta from this analysis to ``other`` (``a.diff(b)``).

        A mechanism-level result carries no :class:`ConfigSnapshot`, so
        ``config_diff`` is always empty.
        """
        if not isinstance(other, RepertoireIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        changes = []
        if self.purview != other.purview:
            changes.append(
                Change("purview_changed", self.mechanism, self.purview, other.purview)
            )
        return ResultDiff(
            subject=f"Δφ = {format_value(common['delta_phi'])}",
            level="mechanism",
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            changes=tuple(changes),
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
        )

    @property
    def specified_state(self):
        """The state with the maximal absolute intrinsic difference between
        the unpartitioned and partitioned repertoires among all ties."""
        return self._specified_state

    @functools.cached_property
    def purview_units(self):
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
        """Whether the state specified by this RIA is congruent to the given one."""
        assert self.specified_state is not None
        return self.specified_state.is_congruent(specified_state)

    @property
    def state_ties(self) -> tuple[RepertoireIrreducibilityAnalysis, ...]:
        if (
            isinstance(self._partition_ties, PartitionTieSequence)
            and self is not self._partition_ties.winner
        ):
            return self._partition_ties.winner.state_ties
        return (self,) if self._state_ties is None else self._state_ties

    def set_state_ties(self, ties):
        ties = tuple(ties)
        self._state_ties = None if (len(ties) == 1 and ties[0] is self) else ties
        # Update tie references in partition ties without materializing lazy sets.
        if isinstance(self._partition_ties, PartitionTieSequence):
            winner = self._partition_ties.winner
            winner._state_ties = None if (len(ties) == 1 and ties[0] is winner) else ties
        elif self._partition_ties is not None:
            for tie in self._partition_ties:
                tie._state_ties = None if (len(ties) == 1 and ties[0] is tie) else ties

    @property
    def partition_ties(self):
        """The RIAs of the mechanism partitions that the
        ``mip_tie_resolution`` cascade leaves tied, this one among them.

        For certified exact-zero symbolic families (such as flat or decoupled
        tables with millions or billions of co-optimal partitions), this
        returns a compact, canonically ordered, lazily iterable ``Sequence``
        exposing exact arbitrary-precision cardinality via ``.size`` and
        random access/slicing without materializing all ties.
        """
        return (self,) if self._partition_ties is None else self._partition_ties

    def set_partition_ties(self, ties):
        if isinstance(ties, PartitionTieSequence):
            self._partition_ties = ties
        else:
            ties = tuple(ties)
            self._partition_ties = None if (len(ties) == 1 and ties[0] is self) else ties
        # Update tie references in state ties
        if self._state_ties is not None:
            for tie in self._state_ties:
                if isinstance(ties, PartitionTieSequence):
                    tie._partition_ties = ties
                else:
                    tie._partition_ties = (
                        None if (len(ties) == 1 and ties[0] is tie) else ties
                    )

    @property
    def ties(self):
        # RIA equality deliberately ignores the partition, so deduplication
        # must key on (RIA, partition) or co-optimal MIPs with distinct
        # partitions would collapse to one tie.
        if isinstance(self._partition_ties, PartitionTieSequence):
            # The symbolic stream is already unique. Only the finite state
            # group can overlap it, so never retain the emitted partition peers.
            states = dict.fromkeys((ria, ria.partition) for ria in self.state_ties)
            return chain(
                (ria for ria, _ in states),
                (
                    ria
                    for ria in self._partition_ties
                    if (ria, ria.partition) not in states
                ),
            )
        return unique_everseen(
            chain.from_iterable([self.state_ties, self.partition_ties]),
            key=lambda ria: (ria, ria.partition),
        )

    @property
    def num_state_ties(self):
        if (
            isinstance(self._partition_ties, PartitionTieSequence)
            and self is not self._partition_ties.winner
        ):
            return self._partition_ties.winner.num_state_ties
        return 0 if self._state_ties is None else len(self._state_ties) - 1

    @property
    def num_partition_ties(self):
        if self._partition_ties is None:
            return 0
        if isinstance(self._partition_ties, PartitionTieSequence):
            return self._partition_ties.size - 1
        return len(self._partition_ties) - 1

    @property
    def unit_labels(self):
        """UnitLabels for this system."""
        return self._unit_labels

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        # The partition and partitioned repertoire are not considered.
        if not isinstance(other, RepertoireIrreducibilityAnalysis):
            return NotImplemented
        if self.direction != other.direction:
            return False
        if self.mechanism != other.mechanism:
            return False
        if self.purview != other.purview:
            return False
        if self.specified_state != other.specified_state:
            return False
        if not numerics.eq(self.phi, other.phi):
            return False
        return cmp.numpy_aware_eq(self.repertoire, other.repertoire)

    def __bool__(self):
        """A RepertoireIrreducibilityAnalysis is ``True`` if it has φ > 0."""
        if self.selectivity is not None:
            return numerics.strictly_positive(self.phi)
        return numerics.is_positive(self.phi, precision=self.precision)

    def __hash__(self) -> int:
        # specified_state must be in __hash__ (not just __eq__): RIA.ties uses
        # unique_everseen (set-backed) to distinguish state-ties that share
        # (direction, mechanism, purview) but differ in specified_state.
        return hash(
            (
                self.direction,
                self.mechanism,
                self.purview,
                self.specified_state,
            )
        )

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        compact = f"{cls}({fmt.SMALL_PHI}={format_value(self.phi)})"
        if verbosity == LOW:
            return Description(title=cls, compact=compact)

        mech = fmt.fmt_mechanism(self.mechanism, self.unit_labels)
        purv = fmt.fmt_mechanism(self.purview, self.unit_labels)
        summary: list[Row] = [
            Row(fmt.SMALL_PHI, self.phi),
            Row(f"Normalized {fmt.SMALL_PHI}", self.normalized_phi),
            Row(
                "Direction",
                self.direction.name if self.direction is not None else None,
                tone=tone_of(self.direction),
            ),
            Row("Mechanism", mech),
            Row("Purview", purv),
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
        partition_str = concise_partition(self.partition) if self.partition else "empty"
        mip_rows = [Row("Partition", partition_str)]
        if self.reasons is not None:
            mip_rows.append(Row("Reasons", ", ".join(map(_display_value, self.reasons))))
        if verbosity >= FULL:
            if self.partition_margin is not None:
                mip_rows.append(Row("Selection margin", self.partition_margin))
            if self.partition_margin is not None or self.state_margin is not None:
                mip_rows.append(Row("Effectively tied", self.effectively_tied))
        mip_body = (
            (_cut_grid(self.partition),)
            if verbosity >= FULL
            and self.partition
            and self.partition.num_connections_cut()
            else ()
        )
        sections.append(Section(label="MIP", rows=tuple(mip_rows), body=mip_body))

        sections.append(self._ties_section())

        return Description(title=cls, sections=tuple(sections), compact=compact)

    def _ties_section(self) -> Section:
        return Section(
            label="Ties",
            rows=(
                Row("State ties", self.num_state_ties),
                Row("Partition ties", self.num_partition_ties),
            ),
        )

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

    _dict_attrs = _ria_dict_attrs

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
    repertoire: ArrayLike | None = None,
    phi: float = 0.0,
    **kwargs: Any,
) -> RepertoireIrreducibilityAnalysis:
    """The irreducibility analysis for a reducible mechanism."""
    return RepertoireIrreducibilityAnalysis(
        direction=direction,
        mechanism=mechanism,
        purview=purview,
        partition=JointPartition(),
        repertoire=repertoire,
        partitioned_repertoire=None,
        phi=phi,
        **kwargs,
    )
