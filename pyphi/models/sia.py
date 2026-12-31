# models/sia.py
"""The analysis of a system, which gives its integrated information.

- :class:`SystemIrreducibilityAnalysis` has φₛ and the minimum partition under IIT 4.0.
  :class:`NullSystemIrreducibilityAnalysis` is the analysis of a system for which φₛ
  follows from something else than a partition, for example that no state leads to its
  current state.
- :class:`IIT3SystemIrreducibilityAnalysis` has the Φ of IIT 3.0, to reproduce published
  results (see :doc:`/howto/earlier-versions`).
"""

from __future__ import annotations

from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any
from typing import Self

from pyphi import numerics
from pyphi import utils
from pyphi._composition_evidence import StateTieEvidence
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.display import FULL
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.numbers import format_value
from pyphi.measures.distribution import resolve_system_measure
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.serializable import Serializable
from pyphi.utils import missing_attribute

from . import cmp
from . import fmt
from .diff import ResultDiff
from .diff import _diff_common
from .diff import _distinction_changes
from .diff import _system_state_changes
from .distinctions import Distinctions
from .distinctions import ResolvedDistinctions
from .explanation import Explanation
from .explanation import Finding
from .explanation import binding_direction_finding
from .explanation import phi_for_display
from .explanation import reason_rows
from .explanation import requirement_binding_finding
from .pandas import ToPandasMixin
from .pandas import plain_record
from .pandas import unit_names
from .partitions import NullCut
from .partitions import SystemPartition
from .partitions import _cut_grid
from .partitions import concise_partition
from .quality import system_quality
from .ria import RepertoireIrreducibilityAnalysis
from .state_specification import SystemStateSpecification

if TYPE_CHECKING:
    from pyphi.conf.snapshot import ConfigSnapshot
    from pyphi.labels import UnitLabels
    from pyphi.system import System

    from .explanation import NullResultReason
    from .explanation import RunnerUp

_DEFER_PROVENANCE: ContextVar[bool] = ContextVar(
    "pyphi_iit4_defer_provenance", default=False
)
"""Whether a :class:`SystemIrreducibilityAnalysis` under construction leaves
its ``config`` and ``provenance`` unset, to be filled in by
:func:`_attach_provenance` if it is kept."""


# The search writes the fields of an analysis that it is still assembling
# through this, since assignment on an instance is refused.
_set = object.__setattr__


def _intrinsic_differentiation_eq(a: dict | None, b: dict | None) -> bool:
    """Whether two ``intrinsic_differentiation`` mappings are equal within the
    tolerance: both ``None``, or the same directions with equal values.
    """
    if a is None or b is None:
        return a is b
    if set(a.keys()) != set(b.keys()):
        return False
    return all(numerics.eq(a[k], b[k]) for k in a)


@dataclass(frozen=True, repr=False)
class SystemIrreducibilityAnalysis(
    HasProvenance, Displayable, cmp.OrderableByPhi, ToPandasMixin, Serializable
):
    """The system integrated information φₛ of a system, and how it was found.

    :func:`sia` returns it. ``bool(sia)`` is whether φₛ is positive,
    ``sia[Direction.CAUSE]`` is ``sia.cause``, and :meth:`explain` lists what
    determines φₛ. An analysis is immutable: use :func:`dataclasses.replace` to
    derive a changed copy.

    Attributes
    ----------
    phi : float
        φₛ, the system integrated information, never negative. NaN if it was not
        computed.
    partition : DirectedSetPartition or other system partition
        The minimum partition (MIP).
    normalized_phi : float
        φₛ divided by the maximum possible φ over the partition.
    cause : RepertoireIrreducibilityAnalysis or None
        The analysis of the cause side over the partition. Its ``phi`` is φ_c,
        the integrated cause information. ``None`` in a null analysis, or if
        only the effect direction was requested.
    effect : RepertoireIrreducibilityAnalysis or None
        The same for the effect side, with φ_e, the integrated effect
        information.
    system_state : SystemStateSpecification or None
        The cause and effect states that the system specifies.
    current_state : tuple[int, ...]
        The current state of the system's units.
    unit_indices : tuple[int, ...]
        The units of the system.
    unit_labels : UnitLabels
        The labels of the system's units.
    intrinsic_differentiation : dict[Direction, float] or None
        The intrinsic differentiation of the specified state in each direction
        (Mayner et al. 2026, Eqs. 4 and 6). ``None`` in a null analysis.
    reasons : list[NullResultReason] or None
        In a null analysis, why φₛ is zero or was not computed.
    runner_up : RunnerUp or None
        The partition with the next larger normalized φ after the minimum
        partition, or the next larger φ if ``sia_tie_resolution`` compares φ
        first. Partitions with the same value as the minimum partition are passed
        over. If several tie for the next place, the other rules in
        ``sia_tie_resolution`` choose one. ``None`` when there is none, or when the
        search did not compare all the partitions.
    partition_margin : float or None
        How much larger the normalized φ of the best other partition is, before
        the intrinsic-information requirement. Zero when another partition has
        the same or a smaller value. ``None`` when there is no other partition,
        or when the search did not compare them all.
    signed_phi : float
        φₛ before negative values are set to zero (the ``|·|₊`` of Albantakis et
        al. 2023, Eqs. 19-20). A negative value means that the severed
        connections make the transition to or from the specified state less
        probable.
    signed_normalized_phi : float
        ``normalized_phi`` before negative values are set to zero.
    config : ConfigSnapshot
        The configuration in effect.
    provenance : Provenance
        When and with which software versions the analysis was computed.
    system_fingerprint : str or None
        A hash of the system's dynamics, units, state and background, used to
        check that a precomputed analysis belongs to the system it is given for.
    search_domain : str or None
        ``"configured"`` when both directions and all the partitions of the
        scheme in ``config`` were searched. Otherwise the restrictions, separated
        by commas: ``"cause"`` or ``"effect"`` for a single direction,
        ``"custom_partitions"``, and ``"fixed_state"`` when the specified state
        was given.
    mip_search : str or None
        How the minimum partition was found: ``"EXACT"``, or ``"UPPER_BOUND"`` for
        the faster search, which can miss it. ``None`` in a null analysis.
    state_tie : StateTieEvidence or None
        How a tie in φₛ among tied specified states was resolved, if there was
        one.
    specified_state_certified : bool or None
        Whether it is certain that the specified states are the only ones with the
        greatest intrinsic specification. ``None`` if all states were compared.
    partition_score : float or None
        Normalized φ over the partition before the intrinsic-information
        requirement.
    pre_specificity_phi : float or None
        The φₛ of a system whose specified state is not unique, which makes
        ``phi`` zero.

    Notes
    -----
    By default the exact search stops at the first partition over which φ is zero
    or negative, since that proves that φₛ = 0 for the specified state
    (``shortcircuit_sia``). ``signed_phi`` is then the value over that partition,
    which can depend on the order of the units. With ``shortcircuit_sia=False``,
    the analysis has the partition with the lowest signed normalized φ, and
    ``signed_phi`` does not depend on the order of the units. See
    :ref:`tie-early-stop`.

    The constructor takes signed values as ``phi`` and ``normalized_phi``. It
    keeps them as ``signed_phi`` and ``signed_normalized_phi``, and sets ``phi``
    and ``normalized_phi`` to their positive parts.

    Two analyses are equal when they agree in the units and their state, the
    specified states, φₛ, the intrinsic differentiation, the partition, and the
    analyses of cause and effect over it. If φₛ is 0 in both, the partitions and what
    was computed over them are not compared, because any partition over which φ is 0
    shows that a system is reducible.

    Examples
    --------
    φₛ is the smaller of φ_c and φ_e, and here it is below ii(s):

    >>> import pyphi
    >>> substrate = pyphi.examples.iit4_2023_fig1a_substrate()
    >>> sia = pyphi.System(substrate, (0, 1, 1)).sia()
    >>> round(float(sia.phi), 2)
    0.13
    >>> round(float(sia.cause.phi), 2), round(float(sia.effect.phi), 2)
    (0.13, 0.16)
    >>> round(sia.intrinsic_information, 2)
    0.72
    """

    _formalism_family = "IIT_4_0"

    phi: float
    partition: SystemPartition
    normalized_phi: float = 0
    cause: RepertoireIrreducibilityAnalysis | None = None
    effect: RepertoireIrreducibilityAnalysis | None = None
    system_state: SystemStateSpecification | None = None
    current_state: tuple[int, ...] | None = None
    unit_indices: tuple[int, ...] | None = None
    unit_labels: UnitLabels | None = None
    intrinsic_differentiation: dict | None = None
    reasons: list | None = None
    runner_up: Any = None
    partition_margin: float | None = None
    signed_phi: float | None = None
    signed_normalized_phi: float | None = None
    config: ConfigSnapshot | None = field(
        default_factory=lambda: None if _DEFER_PROVENANCE.get() else config.snapshot()
    )
    provenance: Provenance | None = field(
        default_factory=lambda: None if _DEFER_PROVENANCE.get() else Provenance.capture()
    )
    system_fingerprint: str | None = None
    search_domain: str | None = None
    mip_search: str | None = None
    state_tie: StateTieEvidence | None = None
    specified_state_certified: bool | None = None
    """Whether the specified state of a very large system is proved to be the
    unique state of greatest intrinsic specification.

    It is recorded for systems with more than 2²⁰ states, whose states are not
    compared one by one. ``False`` means that states tie, or that another state may
    be the right one. ``None`` means that all states were compared.
    """
    partition_score: float | None = None
    """Normalized φ over the partition, before the intrinsic-information requirement.

    For the reported specified states, the score of any valid partition is an
    upper bound on the smallest score, even when the search was not exhaustive
    (``mip_search="UPPER_BOUND"``). The same is not true of ``phi`` and
    ``normalized_phi``, which can be lower than at the true minimum partition.
    ``None`` for a null analysis.
    """
    pre_specificity_phi: float | None = None
    """The φₛ of a system whose specified state is not unique.

    It is set when tied specified states have the same positive φₛ and the same
    Φ, but structures that are not isomorphic. That violates the information
    postulate, so ``phi`` is 0 and ``reasons`` holds
    ``NullResultReason.NONUNIQUE_SYSTEM_STATE``. This field keeps the common φₛ of
    the tied states, which distinguishes such a system from one with no
    integrated information. ``None`` otherwise.
    """

    def __post_init__(self):
        signed_phi = self.phi if self.signed_phi is None else self.signed_phi
        signed_normalized_phi = (
            self.normalized_phi
            if self.signed_normalized_phi is None
            else self.signed_normalized_phi
        )
        _set(self, "signed_phi", float(signed_phi))
        _set(self, "signed_normalized_phi", float(signed_normalized_phi))
        # A negative value counts as zero (Albantakis et al. 2023, Eqs. 19 and 20).
        _set(self, "phi", float(utils.positive_part(signed_phi)))
        _set(self, "normalized_phi", float(utils.positive_part(signed_normalized_phi)))
        # ``intrinsic_differentiation`` stays None when not computed (e.g. on
        # null SIAs), so ``intrinsic_information`` reports None rather than a
        # fabricated zero.

    def order_by(self):
        """Return φₛ, the value by which analyses are ordered."""
        return self.phi

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        return utils.missing_attribute(self, name, {"cut": "partition"})

    @property
    def ties(self):
        """The analyses that tie with this one, itself included.

        Their partitions tie on every criterion of ``sia_tie_resolution``. The last
        criterion of the default, ``"PARTITION_LEX"``, separates any two partitions
        that sever different connections, so other partitions with the same φ are
        then not listed. If φₛ is 0, they are never listed, because one partition
        that makes no difference shows that the system is reducible.
        ``partition_margin`` is zero if there are any.

        When several states tie for the greatest intrinsic specification, these are
        the analyses of all the states that have the same φₛ. If these states give
        different structures, the system doesn't specify a unique state, and its φₛ is
        0. This analysis then isn't one of them.
        """
        try:
            ties = self._ties
        except AttributeError:
            return [self]
        return ties if ties else [self]

    def set_ties(self, ties):
        """Record the analyses that tie with this one.

        Parameters
        ----------
        ties : tuple of SystemIrreducibilityAnalysis
            The tied analyses, including this one.
        """
        if len(ties) == 1 and ties[0] is self:
            _set(self, "_ties", ())
        else:
            _set(self, "_ties", ties)

    @property
    def state_margins(self) -> dict[Direction, float | None]:
        """How far each specified state is ahead of the best competing state.

        The difference in intrinsic specification, for each direction. ``None`` for
        a direction with no specified state or no competing state.
        """
        margins: dict[Direction, float | None] = {}
        for direction in Direction.both():
            spec = (
                self.system_state[direction] if self.system_state is not None else None
            )
            margins[direction] = spec.state_margin if spec is not None else None
        return margins

    @property
    def tied_selections(self) -> tuple[str, ...]:
        """Which of the partition, cause state and effect state selections are tied.

        A subset of ``("partition", "cause_state", "effect_state")``. A selection is
        tied when its margin (``partition_margin`` or :attr:`state_margins`) is zero
        at the precision of this analysis. A missing margin does not count as a tie,
        so an empty tuple can also mean that a selection was not compared with any
        other.

        The partition counts as tied when another has the same normalized φ, even if
        a later criterion chose between them, such as the larger φ. :attr:`ties` then
        does not list the other one.
        """
        precision = _recorded_precision(self)
        margins = self.state_margins
        named = {
            "partition": self.partition_margin,
            "cause_state": margins[Direction.CAUSE],
            "effect_state": margins[Direction.EFFECT],
        }
        return tuple(
            name
            for name, margin in named.items()
            if margin is not None
            and numerics.is_zero(float(margin), precision=precision)
        )

    def _tied_label(self, label: str) -> str:
        # Without a partition margin (a single partition, or a sweep that
        # stopped at a zero-φ partition), only the state selections were
        # checked for ties.
        if self.partition_margin is None:
            return f"{label} (states only)"
        return label

    @property
    def effectively_tied(self) -> bool:
        """Whether any selection is tied at the precision of this analysis.

        :attr:`tied_selections` names them.
        """
        return bool(self.tied_selections)

    @property
    def intrinsic_information(self) -> float | None:
        """ii(s), the intrinsic information of the system's specified state.

        The smallest, over the directions evaluated, of the intrinsic specification
        and the intrinsic differentiation of the specified state, with negative
        values set to zero (Mayner et al. 2026, Eq. 13). It does not depend on the
        partition. Under the 2026 formalism φₛ cannot exceed it; under the 2023
        formalism it can. ``None`` in a null analysis.
        """
        if self.system_state is None or not self.intrinsic_differentiation:
            return None
        terms = []
        for direction, differentiation in self.intrinsic_differentiation.items():
            spec = self.system_state[direction]
            if spec is not None:
                terms.append(float(utils.positive_part(spec.intrinsic_specification)))
            terms.append(float(utils.positive_part(differentiation)))
        return min(terms)

    @property
    def intrinsic_specification(self) -> dict[Direction, float | None]:
        """The intrinsic specification of the specified state, in each direction.

        See Mayner et al. (2026), Eqs. 7 and 9. ``None`` for a direction with no
        specified state.
        """
        out: dict[Direction, float | None] = {}
        for direction in Direction.both():
            spec = (
                self.system_state[direction] if self.system_state is not None else None
            )
            out[direction] = (
                float(spec.intrinsic_specification) if spec is not None else None
            )
        return out

    @property
    def integrated_fraction(self) -> float | None:
        """φₛ / ii(s), the fraction of the intrinsic information that is integrated.

        Between 0 and 1 under the 2026 formalism. Under the 2023 formalism, which has
        no intrinsic-information requirement, it can exceed 1. ``None`` when ii(s) is
        unavailable or zero.
        """
        ii = self.intrinsic_information
        if ii is None or not numerics.strictly_positive(ii):
            return None
        return float(self.phi) / ii

    def resolve_system_state(self) -> None:
        """Set ``system_state`` to the states at which each direction was evaluated.

        These are the specified states held by ``cause`` and ``effect``. Distinctions
        are tested for congruence with ``system_state``.
        """
        if self.system_state is None:
            return
        new_cause = self.system_state.cause
        new_effect = self.system_state.effect
        if self.cause is not None and self.cause.specified_state is not None:
            new_cause = self.cause.specified_state
        if self.effect is not None and self.effect.specified_state is not None:
            new_effect = self.effect.specified_state
        if (
            new_cause is not self.system_state.cause
            or new_effect is not self.system_state.effect
        ):
            _set(
                self,
                "system_state",
                replace(self.system_state, cause=new_cause, effect=new_effect),
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SystemIrreducibilityAnalysis):
            return NotImplemented
        if not (
            self.unit_indices == other.unit_indices
            and self.current_state == other.current_state
            and self.system_state == other.system_state
            and numerics.same(self.phi, other.phi)
            and numerics.same(self.normalized_phi, other.normalized_phi)
            and _intrinsic_differentiation_eq(
                self.intrinsic_differentiation, other.intrinsic_differentiation
            )
        ):
            return False
        # If φₛ is 0, the search stops at the first partition that shows it. Which one
        # comes first depends on the order of the units.
        return not (self or other) or (
            self.partition == other.partition
            and self.cause == other.cause
            and self.effect == other.effect
            and numerics.same(self.signed_phi, other.signed_phi)
            and numerics.same(self.signed_normalized_phi, other.signed_normalized_phi)
        )

    def __bool__(self):
        """Whether φₛ is greater than zero."""
        return numerics.strictly_positive(self.phi)

    __iter__ = None  # non-iterable: supports Direction lookup via __getitem__

    def __getitem__(self, direction: Direction) -> Any:
        """Return ``cause`` or ``effect``, the analysis of the given direction."""
        if direction is Direction.CAUSE:
            return self.cause
        if direction is Direction.EFFECT:
            return self.effect
        raise KeyError(f"Invalid direction: {direction!r}")

    def __hash__(self) -> int:
        return hash((self.unit_indices, self.current_state, self.system_state))

    def _system_label(self) -> str | None:
        if self.unit_indices is None:
            return None
        return fmt.fmt_units(self.unit_indices, self.unit_labels)

    def _binding(self, cause_phi: float | None, effect_phi: float | None) -> str | None:
        """Name the smallest of φ_c, φ_e and, if the requirement applies, ii(s).

        That term determines φₛ. Terms that are equal within the tolerance are joined
        by ``"+"``, so terms that are equal by symmetry always give the same text.
        ``None`` if no partition was evaluated.
        """
        if cause_phi is None or effect_phi is None:
            return None
        terms = {"cause": cause_phi, "effect": effect_phi}
        if self._applies_requirement() and self.intrinsic_information is not None:
            terms["intrinsic_information"] = self.intrinsic_information
        smallest = min(terms.values())
        precision = _recorded_precision(self)
        return "+".join(
            name
            for name, value in terms.items()
            if numerics.eq(value, smallest, precision=precision)
        )

    def _pandas_record(self):
        partition = self.partition
        record = plain_record(
            phi=self.phi,
            normalized_phi=self.normalized_phi,
            signed_phi=self.signed_phi,
            signed_normalized_phi=self.signed_normalized_phi,
            pre_specificity_phi=self.pre_specificity_phi,
            is_irreducible=bool(self),
            intrinsic_information=self.intrinsic_information,
            integrated_fraction=self.integrated_fraction,
            subset=unit_names(self.unit_indices, self.unit_labels),
            current_state=self.current_state,
            partition=None if partition is None else concise_partition(partition),
            partition_margin=self.partition_margin,
            effectively_tied=self.effectively_tied,
        )
        differentiation = self.intrinsic_differentiation or {}
        for direction in Direction.both():
            side = self[direction]
            phi = None if side is None else side.signed_phi
            state = None if self.system_state is None else self.system_state[direction]
            values = plain_record(
                phi=side.phi if side is not None and phi is None else phi,
                state=None if state is None else state.state,
                state_margin=self.state_margins[direction],
                intrinsic_specification=self.intrinsic_specification[direction],
                intrinsic_differentiation=differentiation.get(direction),
            )
            name = direction.name.lower()
            record |= {f"{name}_{column}": value for column, value in values.items()}
        record["binding"] = self._binding(record["cause_phi"], record["effect_phi"])
        return {**record, **system_quality(self)}

    def _describe(self, verbosity: int) -> Description:
        # An analysis without a partition has a subclass of its own.
        cls = SystemIrreducibilityAnalysis.__name__
        top_rows = [
            Row("φ_s", phi_for_display(self.phi)),
            Row("Normalized φ_s", phi_for_display(self.normalized_phi)),
            *reason_rows("φ_s", self.phi, self.reasons),
            *self._requirement_rows(),
            Row("System", self._system_label()),
            Row("Current state", self.current_state),
        ]
        if self.pre_specificity_phi is not None:
            top_rows.insert(1, Row("Pre-specificity φ_s", self.pre_specificity_phi))
        sections = [Section(rows=tuple(top_rows))]
        for direction in Direction.both():
            state = None if self.system_state is None else self.system_state[direction]
            if state is None:
                continue
            rows = [
                Row("Specified state", state.state),
                Row("Intrinsic specification", state.intrinsic_specification),
            ]
            side = self[direction]
            if side is not None:
                symbol = "φ_c" if direction is Direction.CAUSE else "φ_e"
                rows.insert(0, Row(symbol, side.phi))
            if self.intrinsic_differentiation:
                differentiation = self.intrinsic_differentiation[direction]
                rows.append(Row("Intrinsic differentiation", differentiation))
            if verbosity >= FULL and state.state_margin is not None:
                rows.append(Row("State margin", state.state_margin))
            label, tone = direction.name.capitalize(), tone_of(direction)
            sections.append(Section(label=label, tone=tone, rows=tuple(rows)))
        mip_rows = self._search_rows()
        mip_body: tuple[Any, ...] = ()
        if self.partition is not None:
            mip_rows.append(Row("Partition", concise_partition(self.partition)))
            if self.partition.num_connections_cut():
                mip_body = (_cut_grid(self.partition),)
        # ``ties`` leaves out partitions that a rule decided between, so a count of 0
        # would not mean that no other partition ties. If the state isn't unique, they
        # are the analyses of the tied states, and this one has no partition.
        tied_partitions = len({tie.partition for tie in self.ties}) - 1
        if tied_partitions and any(tie is self for tie in self.ties):
            mip_rows.append(Row("Tied MIPs", tied_partitions))
        if self.state_tie is not None:
            tied_states = len(self.state_tie.alternatives) - 1
            mip_rows.append(Row("Tied specified states", tied_states))
        if verbosity >= FULL:
            if self.partition_margin is not None:
                mip_rows.append(Row("Selection margin", self.partition_margin))
            if self.partition_margin is not None or any(
                margin is not None for margin in self.state_margins.values()
            ):
                mip_rows.append(
                    Row(self._tied_label("Effectively tied"), self.effectively_tied)
                )
        sections.append(Section(label="MIP", rows=tuple(mip_rows), body=mip_body))
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(φ_s={format_value(phi_for_display(self.phi))})",
        )

    def _findings(self) -> tuple[Finding, ...]:
        findings: list[Finding] = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in self.reasons or []
        ]
        if self.pre_specificity_phi is not None:
            findings.append(
                Finding(
                    kind="pre_specificity_phi",
                    label="Pre-specificity φ_s (tied states)",
                    value=self.pre_specificity_phi,
                )
            )
        state_margins = self.state_margins
        reports_margin = self.partition_margin is not None or any(
            margin is not None for margin in state_margins.values()
        )
        # The MIP is named whenever the runner-up gap, a selection margin or
        # the tie flag is reported, since each describes its selection, even
        # when φₛ is 0.
        if self.partition is not None and (
            bool(self) or self.runner_up is not None or reports_margin
        ):
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="MIP",
                    value=concise_partition(self.partition),
                    detail=(("connections cut", self.partition.num_connections_cut()),),
                )
            )
        if self.runner_up is not None:
            # Partitions that tie with the minimum partition are not runners-up.
            after_tie = "partition" in self.tied_selections
            findings.append(
                Finding(
                    kind="runner_up",
                    label="Runner-up partition" + " (after the tie)" * after_tie,
                    value=concise_partition(self.runner_up.partition),
                )
            )
            # The gap is measured at selection, in the quantity that ranked
            # the partitions (normalized φ under the default strategy) and
            # before the intrinsic-information requirement applies.
            if self.runner_up.gap is not None:
                gap_label = (
                    "normalized φ-gap to runner-up"
                    if self.runner_up.normalized_phi is not None
                    else "φ-gap to runner-up"
                )
                findings.append(
                    Finding(kind="gap", label=gap_label, value=self.runner_up.gap)
                )
        if self.partition_margin is not None:
            findings.append(
                Finding(
                    kind="partition_margin",
                    label="MIP selection margin (normalized φ)",
                    value=self.partition_margin,
                )
            )
        for direction in Direction.both():
            margin = state_margins[direction]
            if margin is not None:
                tone = "cause" if direction == Direction.CAUSE else "effect"
                findings.append(
                    Finding(
                        kind="state_margin",
                        label=f"Specified-{tone}-state margin (i_spec)",
                        value=margin,
                        tone=tone,
                    )
                )
        if reports_margin:
            tied = self.tied_selections
            findings.append(
                Finding(
                    kind="effectively_tied",
                    label=self._tied_label("Selection effectively tied"),
                    value=bool(tied),
                    detail=(("tied_selections", tied),),
                )
            )
        findings += self._search_findings()
        direction_finding = self._binding_direction()
        if direction_finding is not None:
            findings.append(direction_finding)
        requirement_finding = self._requirement_binding()
        if requirement_finding is not None:
            findings.append(requirement_finding)
        return tuple(findings)

    def _search_findings(self) -> list[Finding]:
        """Return what a search that was not exhaustive leaves open."""
        if self.mip_search != "UPPER_BOUND":
            return []
        certainty = {
            True: "the specified state is certain, the partition isn't",
            False: "neither the specified state nor the partition is certain",
            None: "the partition isn't certain",
        }[self.specified_state_certified]
        findings = [Finding("mip_search", "Search", f"UPPER_BOUND ({certainty})")]
        if self.partition_score is not None:
            label = "Normalized φ before the ii(s) requirement"
            findings.append(Finding("partition_score", label, self.partition_score))
        return findings

    def _search_rows(self) -> list[Row]:
        """Return the rows of a card about a search that was not exhaustive."""
        return [Row(found.label, found.value) for found in self._search_findings()]

    def _applies_requirement(self) -> bool:
        """Whether the configuration of this result applies the intrinsic-information
        requirement (Mayner et al. 2026, Eq. 23).
        """
        if self.config is None:
            return False
        try:
            measure = resolve_system_measure(
                self.config.formalism.iit.system_phi_measure
            )
        except (AttributeError, KeyError, ValueError):
            return False
        return bool(getattr(measure, "applies_intrinsic_information_requirement", False))

    def _requirement_binding(self) -> Finding | None:
        """Return the finding that ii(s) determined φₛ, or ``None`` if it did not."""
        if not self._applies_requirement():
            return None
        return requirement_binding_finding(
            self.phi,
            self.intrinsic_information,
            self.intrinsic_specification,
            self.intrinsic_differentiation or {},
            precision=_recorded_precision(self),
        )

    def _requirement_rows(self) -> list[Row]:
        """Return the rows of a card about ii(s), if φₛ depends on it.

        It does where the intrinsic-information requirement applies (Mayner et al.
        2026, Eq. 23). IIT 4.0 as published in 2023 does not have it.
        """
        if self.intrinsic_information is None or not self._applies_requirement():
            return []
        rows = [Row("ii(s)", self.intrinsic_information)]
        binding = self._requirement_binding()
        if binding is not None:
            rows.append(Row("Requirement binds", binding.value))
            # The partition on the card makes a difference, so it isn't the reason.
            irreducible = self.cause and self.effect
            if "differentiation" in dict(binding.detail) and irreducible and not self:
                rows += reason_rows("φ_s", self.phi, ["no repertoire of alternatives"])
        return rows

    def explain(self) -> Explanation:
        """Return an account of what determines φₛ.

        Returns
        -------
        Explanation
            The findings that apply: why the analysis is null, the minimum partition
            and how close the next one is, the selections that are tied, whether φ_c
            or φ_e is smaller, and whether the intrinsic-information requirement
            sets φₛ.
        """
        return Explanation(
            subject=f"φ_s = {format_value(phi_for_display(self.phi))}",
            level="system",
            findings=self._findings(),
        )

    def _binding_direction(self) -> Finding | None:
        if self.cause is None or self.effect is None:
            return None
        return binding_direction_finding(
            self.cause.phi, self.effect.phi, precision=_recorded_precision(self)
        )

    def _binding_direction_changed(self, other) -> bool | None:
        """Whether the direction with the smaller φ differs between two analyses, or
        ``None`` if either lacks a cause or an effect.
        """
        a = self._binding_direction()
        b = other._binding_direction()
        if a is None or b is None:
            return None
        return a.value != b.value

    def diff(self, other) -> ResultDiff:
        """Return what changes from this analysis to another.

        Parameters
        ----------
        other : SystemIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The φₛ of ``other`` minus this one, whether the minimum partition and the
            direction with the smaller φ differ, whether the system specifies another
            cause or effect state, and which settings differ.

        Raises
        ------
        TypeError
            If ``other`` is not an IIT 4.0 system analysis.
        """
        if not isinstance(other, SystemIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"Δφ_s = {format_value(common['delta_phi'])}",
            level="system",
            binding_direction_changed=self._binding_direction_changed(other),
            changes=_system_state_changes(self, other),
            **common,
        )


class NullSystemIrreducibilityAnalysis(SystemIrreducibilityAnalysis):
    """An analysis in which φₛ is zero and there is no minimum partition.

    ``reasons`` says why: for example, the system is not strongly connected, it
    specifies no cause or no effect, or its tied specified states give different
    structures. ``partition`` is a :class:`~pyphi.models.partitions.NullCut`, and
    ``cause`` and ``effect`` are ``None``. If φₛ was not computed, it is NaN.
    """

    def __init__(self, unit_indices=None, unit_labels=None, phi: float = 0, **kwargs):
        # NullCut requires indices, use empty tuple if not provided
        indices = unit_indices if unit_indices is not None else ()
        super().__init__(
            phi=phi,
            normalized_phi=phi,
            partition=NullCut(indices, unit_labels),
            cause=None,
            effect=None,
            unit_indices=unit_indices,
            unit_labels=unit_labels,
            **kwargs,
        )


def _attach_provenance(analysis: SystemIrreducibilityAnalysis) -> None:
    """Record the configuration and environment on an analysis that lacks them.

    Capturing them costs as much as evaluating a small partition, so a search
    evaluates each candidate partition without them and attaches them only to
    the analyses it keeps: the minimum partition and its ties.
    """
    if analysis.config is None:
        _set(analysis, "config", config.snapshot())
    if analysis.provenance is None:
        _set(analysis, "provenance", Provenance.capture())


# PyPhi 1.x attributes of the IIT 3.0 result that 2.0 renamed.
_RENAMED_ATTRIBUTES = {
    "cut": "partition",
    "ces": "distinctions",
    "partitioned_ces": "partitioned_distinctions",
}


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class IIT3SystemIrreducibilityAnalysis(
    HasProvenance,
    Displayable,
    cmp.EqualByFields,
    cmp.OrderableByPhi,
    ToPandasMixin,
    Serializable,
):
    """The irreducibility of a system under IIT 3.0, with its Φ.

    ``pyphi.analyze(substrate, state, formalism="IIT_3_0").sia`` returns one. In
    IIT 3.0, Φ is the distance between the cause-effect structures of the system
    before and after its minimum information partition, the partition that makes
    the least difference.

    Use :meth:`explain` for what determined Φ, :meth:`diff` to compare two
    analyses, ``to_pandas()`` for a table and ``save()`` to write one to a file.

    Attributes
    ----------
    phi : float
        Φ, the system-level quantity of IIT 3.0. NaN if it was not computed.
    distinctions : Distinctions or None
        The distinctions of the unpartitioned system. ``None`` if Φ was found to be
        0 before they were computed.
    partitioned_distinctions : Distinctions
        The distinctions of the system under the minimum information partition. Empty
        if no partition was evaluated.
    partition : DirectedBipartition or NullCut
        The minimum information partition. A ``NullCut`` if no partition was
        evaluated.
    unit_indices : tuple[int, ...]
        The indices of the system's units.
    unit_labels : UnitLabels
        The labels of the system's units.
    current_state : tuple[int, ...]
        The state of each unit in ``unit_indices``.
    reasons : list[NullResultReason]
        Why Φ is 0 without a full search, or unknown. Empty if the search was made.
    runner_up : RunnerUp or None
        The partition with the next larger Φ. ``None`` if there was no other or
        the search stopped at a partition with Φ = 0.
    config : ConfigSnapshot or None
        The settings used for the analysis.
    provenance : Provenance or None
        The versions, time and duration of the computation.
    system_fingerprint : str or None
        Identifies the system that was analyzed. PyPhi uses it to refuse an
        analysis that belongs to another system.
    search_domain : str or None
        ``"configured"`` for an analysis computed by PyPhi, and ``None`` if this
        was not recorded.

    Notes
    -----
    An analysis is true in a boolean test when Φ > 0. ``<``, ``>`` and ``max()``
    compare Φ exactly, then the partitions in a fixed order. Where PyPhi itself
    selects among analyses, it treats values of Φ that are equal at the
    configured precision as tied. Two analyses are equal when they agree in the
    units and their state, the partition, the distinctions before and after it, and Φ.
    """

    _formalism_family = "IIT_3_0"

    phi: float = field(hash=False)
    distinctions: Distinctions | None = None
    partitioned_distinctions: Distinctions = field(default_factory=ResolvedDistinctions)
    partition: SystemPartition
    unit_indices: tuple[int, ...]
    unit_labels: UnitLabels | None = field(default=None, compare=False)
    current_state: tuple[int, ...]
    reasons: list[NullResultReason] = field(default_factory=list, compare=False)
    runner_up: RunnerUp | None = field(default=None, compare=False)
    config: ConfigSnapshot | None = field(
        default_factory=lambda: config.snapshot(), compare=False
    )
    provenance: Provenance | None = field(
        default_factory=Provenance.capture, compare=False
    )
    system_fingerprint: str | None = field(default=None, compare=False)
    search_domain: str | None = field(default=None, compare=False)
    _ties: tuple[Self, ...] = field(default=(), init=False, compare=False)

    def _system_label(self) -> str:
        return fmt.fmt_units(self.unit_indices, self.unit_labels)

    def _pandas_record(self):
        return plain_record(
            phi=self.phi,
            is_irreducible=bool(self),
            subset=unit_names(self.unit_indices, self.unit_labels),
            current_state=self.current_state,
            partition=concise_partition(self.partition),
            **system_quality(self),
        )

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        cls = type(self).__name__
        sections = [
            Section(
                rows=(
                    Row("Φ", phi_for_display(self.phi)),
                    *reason_rows("Φ", self.phi, self.reasons),
                    Row("System", self._system_label()),
                    Row("Current state", self.current_state),
                )
            )
        ]
        mip_rows = (Row("Partition", concise_partition(self.partition)),)
        mip_body = (
            (_cut_grid(self.partition),) if self.partition.num_connections_cut() else ()
        )
        sections.append(Section(label="MIP", rows=mip_rows, body=mip_body))
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(Φ={format_value(phi_for_display(self.phi))})",
        )

    def _findings(self) -> tuple[Finding, ...]:
        findings = [
            Finding(kind="null_result", label="Null result", value=reason)
            for reason in self.reasons
        ]
        # The MIP is named whenever the runner-up gap is reported, since the
        # gap is measured from it, even when Φ is 0.
        if self or self.runner_up is not None:
            findings.append(
                Finding(
                    kind="winning_partition",
                    label="MIP",
                    value=concise_partition(self.partition),
                )
            )
        if self.runner_up is not None:
            findings.append(
                Finding(
                    kind="runner_up",
                    label="Runner-up partition",
                    value=concise_partition(self.runner_up.partition),
                )
            )
            findings.append(
                Finding(
                    kind="gap",
                    label="Φ-gap to runner-up",
                    value=float(self.runner_up.phi) - float(self.phi),
                )
            )
        return tuple(findings)

    def explain(self) -> Explanation:
        """Explain what determined Φ.

        Returns
        -------
        Explanation
            The minimum information partition and the runner-up, or why the
            result is null.
        """
        return Explanation(
            subject=f"Φ = {format_value(phi_for_display(self.phi))}",
            level="system",
            findings=self._findings(),
        )

    def diff(self, other) -> ResultDiff:
        """Compare this analysis with another and return what changed.

        Parameters
        ----------
        other : IIT3SystemIrreducibilityAnalysis
            The analysis to compare with.

        Returns
        -------
        ResultDiff
            The change in Φ from this analysis to ``other`` (``delta_phi``),
            whether the partition changed, the distinctions gained, lost or
            changed, and the settings that differ.

        Raises
        ------
        TypeError
            If ``other`` was not computed under IIT 3.0.
        """
        if not isinstance(other, IIT3SystemIrreducibilityAnalysis):
            raise TypeError(
                f"cannot diff {type(self).__name__} against {type(other).__name__}"
            )
        common = _diff_common(self, other)
        return ResultDiff(
            subject=f"ΔΦ = {format_value(common['delta_phi'])}",
            level="system",
            changes=()
            if self.distinctions is None or other.distinctions is None
            else tuple(_distinction_changes(self.distinctions, other.distinctions)),
            delta_phi_label="ΔΦ",
            **common,
        )

    def __bool__(self):
        """Return whether Φ is positive at the precision of this analysis.

        A Φ that is zero within tolerance or negative is false. A negative Φ
        arises only from a system-level measure that is a signed difference
        (``ces_measure="SUM_SMALL_PHI"``), where it means that the minimum
        information partition does not lower the summed φ, so the system is
        reducible.
        """
        return numerics.is_positive(self.phi, precision=_recorded_precision(self))

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        return missing_attribute(self, name, _RENAMED_ATTRIBUTES)

    def order_by(self) -> tuple[Any, bytes]:
        """Return the values that comparison operators use.

        Returns
        -------
        tuple[float, bytes]
            Φ, then a key that puts partitions in a fixed order.
        """
        return (self.phi, self.partition.lex_key())

    @property
    def ties(self) -> tuple[Self, ...]:
        """The analyses of all partitions with the same Φ, including this one.

        They are in the order in which the partitions were evaluated. If Φ is 0, only
        this analysis is listed, because one partition that makes no difference shows
        that the system is reducible.
        """
        return self._ties or (self,)

    def set_ties(self, ties: Sequence[Self]) -> None:
        """Record the analyses that tie with this one.

        Parameters
        ----------
        ties : Sequence[IIT3SystemIrreducibilityAnalysis]
            The whole group, including this analysis.
        """
        object.__setattr__(self, "_ties", tuple(ties) if len(ties) > 1 else ())


def _null_sia(
    system: System, phi: float = 0.0, reasons: Sequence[NullResultReason] = ()
) -> IIT3SystemIrreducibilityAnalysis:
    """Return an analysis without a minimum partition, by default with Φ = 0.

    ``reasons`` says why the system is reducible, or why Φ is unknown.
    """
    return IIT3SystemIrreducibilityAnalysis(
        phi=phi,
        partition=system.partition,
        unit_indices=system.unit_indices,
        unit_labels=system.unit_labels,
        current_state=system.proper_state,
        reasons=list(reasons),
    )
