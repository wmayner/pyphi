# formalism/iit4/__init__.py
"""IIT 4.0 analysis of a system: specified states, φₛ and cause-effect structure.

Most users call :func:`pyphi.analyze`, or :meth:`~pyphi.system.System.sia` and
:meth:`~pyphi.system.System.ces`, which select the measures of the active
formalism and call the functions here:

- :func:`system_intrinsic_specification` finds the cause and effect states that
  a system specifies.
- :func:`sia` finds the minimum partition of a system and its system integrated
  information φₛ.
- :func:`ces` computes the cause-effect structure: the system's distinctions and
  the relations among them.

The computation follows Albantakis et al. (2023). Under the ``IIT_4_0_2026``
formalism it also applies the intrinsic-information requirement of Mayner et al.
(2026). :mod:`pyphi.formalism.iit4.formalism` defines the two formalisms, and
:mod:`pyphi.formalism.iit4.bounds` has upper bounds on each quantity.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np

from pyphi import _work
from pyphi import automorphism
from pyphi import combinatorics
from pyphi import conf
from pyphi import connectivity
from pyphi import measures
from pyphi import numerics
from pyphi import utils
from pyphi import validate
from pyphi._composition_evidence import StatePair
from pyphi._composition_evidence import StateTieEvidence
from pyphi.automorphism import _StructureForm
from pyphi.automorphism import canonical_state_pair
from pyphi.combinatorics import comparable_scores
from pyphi.condensation import composition_score
from pyphi.conf import config
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.display import FULL
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.numbers import format_value
from pyphi.formalism import _distinctions
from pyphi.formalism._partition_search import search_partitions
from pyphi.formalism._ranking import WEAK_TOLERANCE
from pyphi.formalism._ranking import Ranking
from pyphi.formalism._ranking import storage_error
from pyphi.formalism._ranking import system_criterion
from pyphi.formalism._reuse import check_relations
from pyphi.formalism._reuse import prepare_system_state
from pyphi.formalism._reuse import record_search
from pyphi.formalism._zero_phi import reason_for_zero_phi
from pyphi.formalism.base import FORMALISM_REGISTRY
from pyphi.formalism.iit4 import bounds
from pyphi.labels import UnitLabels
from pyphi.measures.distribution import DistanceResult
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models import cmp
from pyphi.models import fmt
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import ResultDiff
from pyphi.models.diff import _diff_common
from pyphi.models.diff import _system_state_changes
from pyphi.models.distinctions import Distinctions
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.distinctions import _congruent_readings
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import binding_direction_finding
from pyphi.models.explanation import phi_for_display
from pyphi.models.explanation import reason_rows
from pyphi.models.explanation import requirement_binding_finding
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import plain_record
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import SystemPartition
from pyphi.models.partitions import _cut_grid
from pyphi.models.partitions import concise_partition
from pyphi.models.quality import system_quality
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.provenance import stamp_wall_time
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relations
from pyphi.relations import relations as compute_relations
from pyphi.scope import _normalize_scope
from pyphi.serializable import Serializable
from pyphi.system import System

from . import _escalation
from . import _large_systems
from . import _system_mip
from . import _tables
from . import _upper_bound_mip

_DEFER_PROVENANCE: ContextVar[bool] = ContextVar(
    "pyphi_iit4_defer_provenance", default=False
)
"""Whether a :class:`SystemIrreducibilityAnalysis` under construction leaves
its ``config`` and ``provenance`` unset, to be filled in by
:func:`_attach_provenance` if it is kept."""

##############################################################################
# Information
##############################################################################


_BOTH_DIRECTIONS = Direction.both()

MAX_ENUMERATED_PARTITIONS = 10**12
"""To compare more partitions than this one after the other would take years."""

MAX_RECORDED_STATE_PAIRS = 2**16
"""If more pairs of a cause state and an effect state than this tie in a system that is
found to be reducible without a search, they are not listed in ``state_tie``."""


def _resolve_directions(directions: Iterable[Direction] | None) -> tuple[Direction, ...]:
    """Return ``directions`` as a tuple, both directions by default.

    Raises ``ValueError`` if ``directions`` is empty or has duplicates.
    """
    # The general search passes the same pair through every partition.
    if directions is None or directions is _BOTH_DIRECTIONS:
        return _BOTH_DIRECTIONS
    selected = tuple(validate._coerce_direction(d) for d in directions)
    if not selected:
        raise ValueError("directions must include at least one of CAUSE and EFFECT")
    if len(set(selected)) != len(selected):
        raise ValueError("directions must not contain duplicates")
    return _BOTH_DIRECTIONS if selected == _BOTH_DIRECTIONS else selected


def system_intrinsic_specification(
    system: System,
    *,
    specification_measure: (
        DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
    ),
    directions: Iterable[Direction] | None = None,
) -> SystemStateSpecification:
    """Return the cause and effect states that a system specifies.

    In each direction the specified state is the one with the greatest intrinsic
    specification, given the current state of the system (Albantakis et al. 2023,
    Eq. 12; Mayner et al. 2026, Eq. 12).

    Parameters
    ----------
    system : System
        The system in its current state.
    specification_measure : callable
        The measure of intrinsic specification, as returned by
        :func:`~pyphi.measures.distribution.resolve_mechanism_measure`. It is not
        read from the configuration.
    directions : Iterable[Direction], optional
        The directions to evaluate. Defaults to both.

    Returns
    -------
    SystemStateSpecification
        The specified cause and effect states. When several states tie, the
        entry for that direction is one of them, and its ``ties`` holds them
        all. :func:`sia` evaluates every pair of tied states and selects among
        them (Albantakis et al. 2023, S1 Text).

    Raises
    ------
    ValueError
        If ``directions`` is empty or has duplicates, or if the system has too
        many states to compare one by one and is too densely connected for an
        exact search by variable elimination.
    """
    return _specify_states(
        system,
        specification_measure=specification_measure,
        directions=_resolve_directions(directions),
        accept_uncertain=False,
    )[0]


def _specify_states(
    system: System,
    *,
    specification_measure: Any,
    directions: tuple[Direction, ...],
    accept_uncertain: bool,
) -> tuple[SystemStateSpecification, bool | None]:
    """Return the cause and effect states that a system specifies.

    The second value says whether they are certain. It is ``None`` if all states were
    compared. ``accept_uncertain`` is whether to return the best states that were found
    if that isn't possible and it isn't certain that they are the right ones.
    """
    found = _large_systems.specified_states(
        system, specification_measure=specification_measure, directions=directions
    )
    too_large = _large_systems.too_large(system.substrate, system.unit_indices)
    if found is not None and (found.certain or (too_large and accept_uncertain)):
        return found
    if too_large:
        raise ValueError(
            f"the states specified by these {len(system)} units can't be found. There "
            "are too many states to compare them all, and the units are too densely "
            "connected, or the states too similar in probability, to do without that. "
            "The distinctions can be computed anyway, whether or not they are part of "
            "the structure, with pyphi.analyze(..., compute='all_distinctions') or "
            "System.all_distinctions()"
        )
    ii = {
        direction: system.intrinsic_specification(
            direction,
            mechanism=system.unit_indices,
            purview=system.unit_indices,
            specification_measure=specification_measure,
        )
        for direction in directions
    }
    state = SystemStateSpecification(
        cause=ii.get(Direction.CAUSE), effect=ii.get(Direction.EFFECT)
    )
    return state, None


def diagnostic_system_state(
    system: System,
    *,
    specification_measure: (
        DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
    ),
) -> SystemStateSpecification:
    """Return one specified state for a system whose analysis records none.

    A system that is not strongly connected, for example, has a null analysis
    without a specified state. Its distinctions are then tested for congruence
    with this state.

    Parameters
    ----------
    system : System
        The system in its current state.
    specification_measure : callable
        The measure of intrinsic specification.

    Returns
    -------
    SystemStateSpecification
        The cause and effect states of greatest intrinsic specification, with one
        state in each direction. When states tie,
        :func:`~pyphi.automorphism.canonical_state_pair` chooses the cause, then
        the effect given that cause. The choice does not depend on the order of
        the units, within the limits stated there. The states that tie with each are
        in ``cause.ties`` and ``effect.ties``.
    """
    return _canonical_system_state(
        system,
        system_intrinsic_specification(
            system, specification_measure=specification_measure
        ),
    )


def _canonical_system_state(
    system: System, system_state: SystemStateSpecification
) -> SystemStateSpecification:
    """Choose one of the tied states in each direction, independently of unit order.

    The states keep their ties. If the system is too large for this choice, or if no
    states tie, ``system_state`` is returned.
    """
    causes, effects = (
        {spec.state: spec for spec in _spec_candidates(system_state[direction])}
        for direction in Direction.both()
    )
    if max(len(causes), len(effects)) < 2 or _large_systems.too_large(
        system.substrate, system.unit_indices
    ):
        return system_state
    cause, _ = canonical_state_pair(system, [(c, None) for c in causes or (None,)])
    _, effect = canonical_state_pair(system, [(cause, e) for e in effects or (None,)])
    return SystemStateSpecification(
        cause=causes[cause] if cause else None,
        effect=effects[effect] if effect else None,
    )


def _state_tie_at_zero(
    system_state: SystemStateSpecification | None,
) -> StateTieEvidence | None:
    """Return the record of a tie between specified states if φₛ is 0 for all of them.

    ``None`` if no states tie, or more than :data:`MAX_RECORDED_STATE_PAIRS` pairs do.
    """
    if system_state is None:
        return None
    cause, effect = system_state.cause, system_state.effect
    causes = [tie.state for tie in _spec_candidates(cause)] or [None]
    effects = [tie.state for tie in _spec_candidates(effect)] or [None]
    if not 1 < len(causes) * len(effects) <= MAX_RECORDED_STATE_PAIRS:
        return None
    return StateTieEvidence(
        alternatives=tuple(itertools.product(causes, effects)),
        maximizers=(),
        status="inapplicable",
        selected=(cause.state if cause else None, effect.state if effect else None),
    )


##############################################################################
# Integration
##############################################################################


def _intrinsic_differentiation_eq(a: dict | None, b: dict | None) -> bool:
    """Whether two ``intrinsic_differentiation`` mappings are equal within the
    tolerance: both ``None``, or the same directions with equal values.
    """
    if a is None or b is None:
        return a is b
    if set(a.keys()) != set(b.keys()):
        return False
    return all(numerics.eq(a[k], b[k]) for k in a)


# The search writes the fields of an analysis that it is still assembling
# through this, since assignment on an instance is refused.
_set = object.__setattr__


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
        over. ``None`` when there is none, or when the search did not compare all
        the partitions.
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

    phi: float | DistanceResult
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
    signed_phi: float | DistanceResult | None = None
    signed_normalized_phi: float | DistanceResult | None = None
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
        # Snapshot the raw signed values *before* clamping.
        signed_phi = self.phi if self.signed_phi is None else self.signed_phi
        signed_normalized_phi = (
            self.normalized_phi
            if self.signed_normalized_phi is None
            else self.signed_normalized_phi
        )
        # Eqs 19-20: clamp negative integration to zero via ``|·|+``.
        clamped_phi = utils.positive_part(signed_phi)
        clamped_normalized = utils.positive_part(signed_normalized_phi)
        if not isinstance(self.phi, DistanceResult):
            _set(self, "phi", float(clamped_phi))
        else:
            # Clamp the numeric component while preserving the
            # DistanceResult's metadata.
            _set(
                self,
                "phi",
                type(self.phi)(clamped_phi, **self.phi._public_aux_data()),
            )
        if not isinstance(self.normalized_phi, DistanceResult):
            _set(self, "normalized_phi", float(clamped_normalized))
        else:
            _set(
                self,
                "normalized_phi",
                type(self.normalized_phi)(
                    clamped_normalized, **self.normalized_phi._public_aux_data()
                ),
            )
        if not isinstance(signed_phi, DistanceResult):
            signed_phi = float(signed_phi)
        if not isinstance(signed_normalized_phi, DistanceResult):
            signed_normalized_phi = float(signed_normalized_phi)
        _set(self, "signed_phi", signed_phi)
        _set(self, "signed_normalized_phi", signed_normalized_phi)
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
            subset=self.unit_indices,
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


def _alphabet_sizes_unless_binary(system: System) -> tuple[int, ...] | None:
    """Return the number of states of each unit of the substrate, or ``None`` when
    every unit is binary.

    This is the ``alphabet_sizes`` argument of :func:`normalization_factor`.
    ``None`` counts severed connections; the numbers of states, indexed by unit,
    weight each severed connection by log₂ of the number of states of its source
    unit.
    """
    sizes = system.substrate.tpm.alphabet_sizes
    if all(size == 2 for size in sizes):
        return None
    return tuple(int(size) for size in sizes)


def normalization_factor(
    partition: SystemPartition,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> float:
    """Return the factor that normalizes φ over a system partition.

    Partitions are compared on φ times this factor, because a partition that
    severs more connections can lose more.

    Parameters
    ----------
    partition : DirectedBipartition, EdgeCut, or NullCut
        The system partition.
    alphabet_sizes : tuple[int, ...], optional
        The number of states of each unit, indexed by unit index. When
        omitted, every unit is taken to be binary.

    Returns
    -------
    float
        One over the maximum possible φ over the partition (Albantakis et al.
        2023, Eq. 23). Over binary units the maximum is the number of severed
        connections (Marshall et al. 2023, Theorem 1). In general it is the sum
        over severed connections a→b of log₂ of the number of states of the
        source unit a. ``1.0`` for a partition that severs nothing.

    See Also
    --------
    pyphi.models.partitions.EdgeCut.max_possible_phi
    """
    if alphabet_sizes is not None:
        maximum = partition.max_possible_phi(alphabet_sizes)
        return float(1 / maximum) if maximum else 1.0
    if hasattr(partition, "normalization_factor"):
        return partition.normalization_factor()  # pyright: ignore[reportAttributeAccessIssue]
    # For EdgeCut, we need to check hasattr before accessing attributes
    if hasattr(partition, "from_units") and hasattr(partition, "to_units"):
        return 1 / (len(partition.from_units) * len(partition.to_units))  # pyright: ignore[reportAttributeAccessIssue]
    # Default fallback
    return 1.0


def integration_value(
    direction: Direction,
    system: System,
    partition: SystemPartition,
    system_state: SystemStateSpecification,
    *,
    system_measure: CompositeMeasure,
    cut_system: System | None = None,
    signed_phi: float | None = None,
) -> RepertoireIrreducibilityAnalysis:
    """Return φ_c or φ_e, the integrated cause or effect information over a partition.

    It compares the partitioned system with the intact one (Albantakis et al.
    2023, Eqs. 19 and 20): for a cause, on the probability of the current state
    given the specified cause state, and for an effect, on the probability of the
    specified effect state given the current state.

    Parameters
    ----------
    direction : Direction
        ``Direction.CAUSE`` for φ_c, ``Direction.EFFECT`` for φ_e.
    system : System
        The system in its current state.
    partition : DirectedBipartition or other system partition
        The partition to evaluate.
    system_state : SystemStateSpecification
        The specified states. Only ``system_state[direction]`` is used; its ties
        are not evaluated.
    system_measure : callable
        The measure that compares the two probabilities.
    cut_system : System, optional
        ``system`` with ``partition`` applied. Pass it to avoid building it once
        for each direction.
    signed_phi : float, optional
        φ_c or φ_e, before a negative value is set to zero, if a search has computed
        it.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        Its ``phi`` is φ_c or φ_e.
    """
    from pyphi.formalism._queries import evaluate_partition

    if cut_system is None:
        cut_system = system.apply_partition(partition)
    units = system.unit_indices
    specified = system_state.require(direction)
    if satisfies_composite_measure(system_measure):
        partitioned_repertoire = ra.forward_probability(
            cut_system, direction, units, units, specified.state
        )
    else:
        partitioned_repertoire = cut_system.repertoire(direction, units, units)
    return evaluate_partition(
        system,
        direction,
        units,
        units,
        partition,
        partitioned_repertoire=partitioned_repertoire,
        mechanism_measure=system_measure,
        state=specified,
        system_partition=True,
        signed_phi=signed_phi,
    )


def intrinsic_differentiation_value(
    direction: Direction,
    system: System,
    specified_state: tuple[int, ...],
) -> float:
    """Return the intrinsic differentiation of a system's specified state.

    This is −log₂ of the probability of the specified state s′ given the current
    state s (Mayner et al. 2026, Eq. 4 for effects and Eq. 6 for causes). The
    cause probability is the posterior p←_c(s′ | s) of Eq. 11.

    Parameters
    ----------
    direction : Direction
        The direction to evaluate.
    system : System
        The system in its current state.
    specified_state : tuple[int, ...]
        The state s′ that the system specifies in that direction, which is
        generally not its current state.

    Returns
    -------
    float
        The intrinsic differentiation, in ibits.
    """
    selectivity = _large_systems.selectivity(system, direction, tuple(specified_state))
    return float(measures.distribution.intrinsic_differentiation(selectivity, ()))


def evaluate_partition(
    partition: SystemPartition,
    system: System,
    system_state: SystemStateSpecification,
    *,
    system_measure: CompositeMeasure,
    directions: Iterable[Direction] | None = None,
    intrinsic_differentiation: dict | None = None,
    signed_phi: Mapping[Direction, float] | None = None,
    capture_provenance: bool = True,
) -> SystemIrreducibilityAnalysis:
    """Return the analysis of a system over one given partition.

    Its ``phi`` is the smaller of φ_c and φ_e over the partition (Albantakis et
    al. 2023, Eq. 21). The intrinsic-information requirement is not applied:
    :func:`sia` applies it to the minimum partition once that is known.

    Parameters
    ----------
    partition : DirectedBipartition or other system partition
        The partition to evaluate.
    system : System
        The system in its current state.
    system_state : SystemStateSpecification
        The specified states.
    system_measure : callable
        The system φ measure. If it has a ``partition_measure``, that is used to
        compare the intact and the partitioned system.
    directions : Iterable[Direction], optional
        The directions to evaluate. Defaults to both.
    intrinsic_differentiation : dict[Direction, float], optional
        The intrinsic differentiation of the specified states. It does not depend
        on the partition, so pass it when evaluating many partitions. Computed
        when omitted.
    signed_phi : Mapping[Direction, float], optional
        φ in each direction, before negative values are set to zero, if a search has
        computed it.
    capture_provenance : bool, optional
        Whether to record the configuration and environment on the result. A
        search records them only on the analyses it keeps.

    Returns
    -------
    SystemIrreducibilityAnalysis
        The analysis over ``partition``, whether or not it is the minimum
        partition.
    """
    directions = _resolve_directions(directions)

    # Eqs. 19-20: partition integration uses the composite measure's
    # ``partition_measure`` (GID for II; self for GID). The intrinsic-
    # information requirement (Eq. 23) is applied separately below.
    partition_distance: CompositeMeasure = (
        system_measure.partition_measure or system_measure
    )

    # The induced cut depends only on the partition, not the direction, so
    # build the cut System once and reuse it across directions.
    cut_system = system.apply_partition(partition)
    integration = {
        direction: integration_value(
            direction,
            system,
            partition,
            system_state,
            system_measure=partition_distance,
            cut_system=cut_system,
            signed_phi=None if signed_phi is None else signed_phi[direction],
        )
        for direction in directions
    }

    if intrinsic_differentiation is None:
        intrinsic_differentiation = {
            direction: intrinsic_differentiation_value(
                direction, system, system_state.require(direction).state
            )
            for direction in directions
        }

    # Take the min over directions on the *signed* phi so the resulting
    # SIA's ``signed_phi`` metadata captures the raw preventative-cause
    # value when present. The canonical (clamped) ``phi`` is derived in
    # ``SystemIrreducibilityAnalysis.__post_init__`` via the |·|+ operator.
    # ``min`` and ``positive_part`` commute, so the clamped result is the
    # same as taking the min of clamped values.
    # numerics: exact — φ_s is defined as the minimum over directions.
    phi = min(integration[direction].signed_phi for direction in directions)

    # The Eq. 23 intrinsic-information requirement is deliberately NOT
    # applied here. Per the 2026 paper (Eqs. 21-23: the formalism "is the
    # same as the IIT 4.0 definition of φ_s ... until Equation (23)"), the
    # minimum partition is selected on the normalized φ without
    # the requirement, exactly as in IIT 4.0, and φ_s = min{φ_c, φ_e, ii(s)}
    # is applied in ``sia`` to each SIA as soon as its MIP is chosen (see
    # ``_apply_ii_cap``). ``intrinsic_differentiation`` and the system-state
    # ``intrinsic_information`` are carried on the SIA so the requirement
    # can be applied there. Applying it per partition would let it shift
    # which partition is the MIP — which can make the reported φ_s *exceed*
    # the 2023 value, contradicting the formalism.

    norm = normalization_factor(partition, _alphabet_sizes_unless_binary(system))
    normalized_phi = phi * norm

    token = _DEFER_PROVENANCE.set(not capture_provenance)
    try:
        return SystemIrreducibilityAnalysis(
            phi=phi,
            normalized_phi=normalized_phi,
            partition_score=float(utils.positive_part(normalized_phi)),
            cause=integration.get(Direction.CAUSE),
            effect=integration.get(Direction.EFFECT),
            partition=partition,
            system_state=system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            intrinsic_differentiation=intrinsic_differentiation,
        )
    finally:
        _DEFER_PROVENANCE.reset(token)


def _exceeds_chance(system: Any, state: StateSpecification) -> bool:
    """Return whether a system makes a specified state more probable than by chance.

    The probability is a product with one factor for each unit, and the one by chance is
    an average of such products. Most factors, such as 0.1, are rounded when they are
    stored, so equal probabilities can come out slightly different, and more so if one of
    the factors is small. A difference that this can explain doesn't count.
    """
    if not numerics.strictly_positive(state.intrinsic_specification):
        return False
    probability, by_chance = (
        float(values[state.state] if values.ndim else values)
        for values in map(np.squeeze, (state.repertoire, state.unconstrained_repertoire))
    )
    tables = system._unit_tables(state.direction)
    factors = (
        zip(system.unit_indices, system.proper_state, strict=True)
        if state.direction == Direction.CAUSE
        else zip(state.purview, state.state, strict=True)
    )
    smallest = min(tables.smallest(unit, value) for unit, value in factors)
    error = len(state.purview) * storage_error(1.0, smallest)
    # Smaller numbers have too few digits to be compared.
    return by_chance < numerics.SMALLEST_NORMAL or not math.isclose(
        probability, by_chance, rel_tol=min(error, WEAK_TOLERANCE)
    )


def _has_no_cause_or_effect(
    system: Any, system_state: SystemStateSpecification
) -> list[NullResultReason]:
    """Return the reasons, if any, that a system specifies no cause or effect.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    system_state : SystemStateSpecification
        The specified cause and effect states, each with its ties.

    Returns
    -------
    list[NullResultReason]
        ``NO_CAUSE`` and/or ``NO_EFFECT`` for each direction in which no
        specified state is more probable than by chance; empty when both
        directions specify something.

    Notes
    -----
    A system without a cause or an effect has no causal power (Albantakis et al.
    2023, after Eq. 13). Its φₛ is 0, even if every partition would change the
    probability of a tied state.

    All the tied states are tested. If any of them is more probable than by chance,
    the partition search must run, however small its intrinsic specification is.
    """
    reasons = []
    for direction, reason in zip(
        Direction.both(),
        [NullResultReason.NO_CAUSE, NullResultReason.NO_EFFECT],
        strict=True,
    ):
        candidates = _spec_candidates(system_state[direction])
        if candidates and not any(_exceeds_chance(system, x) for x in candidates):
            reasons.append(reason)
    return reasons


def _cap_one(
    sia: SystemIrreducibilityAnalysis,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> None:
    """Apply the intrinsic-information requirement to one analysis, in place.

    The minimum of Eq. 23 (Mayner et al. 2026) is taken with ``signed_phi``, so a
    negative value is kept there. ``phi`` and the normalized values are then
    derived from it. Applying the requirement twice changes nothing.
    ``alphabet_sizes`` is the argument of :func:`normalization_factor`.
    """
    ii = sia.intrinsic_information
    if ii is None:
        return
    # __post_init__ guarantees signed_phi is set (defaulting to phi) for any
    # constructed SIA, so it is non-None by the time the requirement is applied.
    assert sia.signed_phi is not None
    # numerics: exact — Eq. 23 defines φ_s as a minimum, not a tie decision.
    capped_signed = min(float(sia.signed_phi), ii)
    norm = normalization_factor(sia.partition, alphabet_sizes)
    capped_norm = capped_signed * norm if norm is not None else capped_signed
    _set(sia, "signed_phi", float(capped_signed))
    _set(sia, "phi", float(utils.positive_part(capped_signed)))
    _set(sia, "signed_normalized_phi", float(capped_norm))
    _set(sia, "normalized_phi", float(utils.positive_part(capped_norm)))
    # ``runner_up`` and ``partition_margin`` keep their selection values: the
    # MIP is chosen before the requirement applies.


def _apply_ii_cap(
    sia: SystemIrreducibilityAnalysis,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> SystemIrreducibilityAnalysis:
    """Apply the intrinsic-information requirement to an analysis and its ties.

    Sets φₛ = min{φ_c, φ_e, ii(s)} (Mayner et al. 2026, Eq. 23). "Cap" in the names
    of these functions means this requirement. It is applied after the minimum
    partition is chosen, because the choice uses normalized φ without the
    requirement (Eqs. 21-22 of the same paper), as in the 2023 formalism. For given
    specified states ii(s) does not depend on the partition. Each tied analysis
    uses the ii(s) of its own states, so that ties are compared on their φₛ.
    Changes and returns ``sia``. ``alphabet_sizes`` is the argument of
    :func:`normalization_factor`.
    """
    members = {id(sia): sia}
    for tied in sia.ties or ():
        members.setdefault(id(tied), tied)
    for member in members.values():
        _cap_one(member, alphabet_sizes)
    return sia


type _SpecificationMeasure = (
    DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
)


def _evaluation_context(
    system: System,
    specification_measure: _SpecificationMeasure,
    *,
    system_measure: CompositeMeasure | None = None,
    partition_scheme: str | None = None,
) -> AbstractContextManager[Any]:
    """Return the configuration context in which to run one analysis.

    The measures and partition scheme given as arguments become the configured
    ones, so a result records the settings it was computed with, whether the
    function was called directly or through a formalism. Raises
    ``ConfigurationError`` under IIT 3.0, and ``ValueError`` if a measure is not the
    one registered under its name.
    """
    iit = config.formalism.iit
    if iit.version == "IIT_3_0":
        raise conf.ConfigurationError(
            "IIT 4.0 analysis requires an active IIT 4.0 formalism. "
            "Select a version with config.override(**pyphi.iit4_2026)."
        )
    # A snapshot stores names. A different callable with the same name
    # would produce a result the snapshot cannot reproduce.
    if config.infrastructure.validate_config:
        for argument, measure, resolve in (
            ("system_measure", system_measure, resolve_system_measure),
            ("specification_measure", specification_measure, resolve_mechanism_measure),
        ):
            if measure is None:
                continue
            name = getattr(measure, "name", None)
            if not isinstance(name, str) or resolve(name) is not measure:
                raise ValueError(
                    f"{argument} must be the registered measure for {name!r}. "
                    f"Use {resolve.__name__}() to retrieve it."
                )
    # Preserve a selected alias when both names identify the same measure.
    spec = specification_measure.name
    if iit.specification_measure == "INTRINSIC_SPECIFICATION" and (
        resolve_mechanism_measure(iit.specification_measure) is specification_measure
    ):
        spec = iit.specification_measure
    return system._analysis_context(
        system_measure=system_measure.name if system_measure is not None else None,
        specification_measure=spec,
        partition_scheme=partition_scheme,
    )


def sia(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: (
        DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
    ),
    directions: Iterable[Direction] | None = None,
    partition_scheme: str | None = None,
    partitions: Iterable | None = None,
    system_state: SystemStateSpecification | None = None,
    **kwargs,
) -> SystemIrreducibilityAnalysis:
    """Compute φₛ, the system integrated information, and the minimum partition.

    :meth:`pyphi.system.System.sia` calls this with the measures of the active
    formalism.

    Parameters
    ----------
    system : System
        The system in its current state.
    system_measure : callable
        The system φ measure, as returned by
        :func:`~pyphi.measures.distribution.resolve_system_measure`. With
        ``"INTRINSIC_INFORMATION"`` the intrinsic-information requirement is
        applied.
    specification_measure : callable
        The measure of intrinsic specification that selects the specified states,
        as returned by
        :func:`~pyphi.measures.distribution.resolve_mechanism_measure`.
    directions : Iterable[Direction], optional
        The directions to evaluate. Defaults to both.
    partition_scheme : str, optional
        The system partition scheme. Defaults to
        ``config.formalism.iit.system_partition_scheme``.
    partitions : Iterable, optional
        The partitions to evaluate, in place of those of the scheme. They are
        evaluated one at a time. None is evaluated if φₛ is 0 for another reason,
        such as that the system isn't strongly connected.
    system_state : SystemStateSpecification, optional
        The specified states. By default they are computed. The units and states
        given are checked, but not that they are the ones the system specifies.
    **kwargs
        Options of :func:`~pyphi.parallel.map_reduce` for evaluating partitions,
        such as ``parallel`` and ``progress``.

    Returns
    -------
    SystemIrreducibilityAnalysis
        The analysis over the minimum partition, or a
        :class:`NullSystemIrreducibilityAnalysis` whose ``reasons`` say why φₛ is
        zero.

    Raises
    ------
    TypeError
        If an option is unknown, or ``system_state`` has the wrong type.
    ~pyphi.exceptions.ConfigurationError
        If the active formalism is IIT 3.0.
    ValueError
        If a measure is not the one registered under its name, ``directions`` is
        empty or has duplicates, or ``system_state`` does not fit the system.

    Notes
    -----
    The minimum partition is the one with the smallest normalized φ, before the
    intrinsic-information requirement (Mayner et al. 2026, Eqs. 21-22). The
    requirement φₛ = min{φ_c, φ_e, ii(s)} is applied to that partition (Eq. 23).

    When several states tie for the greatest intrinsic specification, each pair of
    a cause state and an effect state has its own minimum partition. The pair with
    the largest φₛ is selected, then the one whose cause-effect structure has the
    largest Φ (Albantakis et al. 2023, S1 Text). If structures with equal Φ are not
    isomorphic, the system does not specify a unique state and the analysis is
    null.
    """
    conf.reject_unknown_kwargs("sia", kwargs)
    with _evaluation_context(
        system,
        specification_measure,
        system_measure=system_measure,
        partition_scheme=partition_scheme,
    ):
        return _sia(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            directions=directions,
            partition_scheme=partition_scheme,
            partitions=partitions,
            system_state=system_state,
            **kwargs,
        )


def _sia(system: System, **kwargs) -> SystemIrreducibilityAnalysis:
    """Run :func:`_search_sia` and record on the result how the search was restricted."""

    restrictions = []
    directions = _resolve_directions(kwargs.get("directions"))
    kwargs["directions"] = directions
    if len(directions) == 1:
        restrictions.append(directions[0].name.lower())
    if kwargs.get("partitions") is not None:
        restrictions.append("custom_partitions")
    elif kwargs.get("partition_scheme") not in (
        None,
        config.formalism.iit.system_partition_scheme,
    ):
        restrictions.append(f"scheme={kwargs['partition_scheme']}")
    if kwargs.get("system_state") is not None:
        restrictions.append("fixed_state")
    result = _search_sia(system, **kwargs)
    return record_search(system, result, ",".join(restrictions) or "configured")


def _search_sia(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: _SpecificationMeasure,
    directions: tuple[Direction, ...],
    partition_scheme: str | None = None,
    partitions: Iterable | None = None,
    system_state: SystemStateSpecification | None = None,
    **kwargs,
) -> SystemIrreducibilityAnalysis:
    """Find the minimum partition of a system with the method that applies.

    If φₛ is zero whatever the partitions, this returns a null analysis. Otherwise it
    finds the minimum partition for each pair of tied specified states
    (:func:`_find_mip`) and applies the intrinsic-information requirement to it. Then
    :func:`_resolve_pair_sias` selects a pair.

    The minimum partition is the one with the least normalized φ, without the
    requirement (Mayner et al. 2026, Eqs. 21-22). Everything after that uses φₛ, which
    is the value under the requirement (Eq. 23). Each pair has its own ii(s).
    """
    if partition_scheme is None:
        partition_scheme = config.formalism.iit.system_partition_scheme
    if system_state is not None:
        system_state = prepare_system_state(system, system_state, directions)

    certain: bool | None = None

    def null_sia(reasons: list[NullResultReason]) -> NullSystemIrreducibilityAnalysis:
        return NullSystemIrreducibilityAnalysis(
            system_state=system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            reasons=reasons,
            specified_state_certified=certain,
            state_tie=_state_tie_at_zero(system_state),
        )

    reason = reason_for_zero_phi(system.cm, system.unit_indices)
    if reason is not None:
        return null_sia([reason])

    applies_requirement = getattr(
        system_measure, "applies_intrinsic_information_requirement", False
    )

    def finish(found: SystemIrreducibilityAnalysis) -> SystemIrreducibilityAnalysis:
        if config.infrastructure.clear_system_caches_after_computing_sia:
            system.clear_caches()
        if config.infrastructure.validate_phi_bounds:
            _check_system_phi_bounds(
                system, found, requirement_applied=applies_requirement
            )
        return found

    upper_bound = partitions is None and _upper_bound_mip.applies(
        len(system), partition_scheme, system_measure
    )
    if system_state is None:
        system_state, certain = _specify_states(
            system,
            specification_measure=specification_measure,
            directions=directions,
            accept_uncertain=upper_bound,
        )
    no_power = _has_no_cause_or_effect(system, system_state)
    if no_power:
        system_state = _canonical_system_state(system, system_state)
        return null_sia(no_power)

    # A direction that isn't evaluated has no specified state.
    pairs = [
        (cause, effect)
        for cause in _spec_candidates(system_state.cause) or (None,)
        for effect in _spec_candidates(system_state.effect) or (None,)
    ]
    if partitions is not None and len(pairs) > 1:
        partitions = tuple(partitions)
    if len(pairs) > 1:
        _work.charge("specified-state pairs", len(pairs))
    find_mip = partial(
        _find_mip,
        system,
        system_measure=system_measure,
        directions=directions,
        partition_scheme=partition_scheme,
        partitions=partitions,
        upper_bound=upper_bound,
        no_partitions=null_sia([NullResultReason.NO_VALID_PARTITIONS]),
        parallel_kwargs=conf.parallel_kwargs(
            dict(config.infrastructure.parallel_partition_evaluation), **kwargs
        ),
    )

    def analyze(state: SystemStateSpecification) -> SystemIrreducibilityAnalysis:
        found = find_mip(state)
        _set(found, "specified_state_certified", certain)
        if applies_requirement:
            _apply_ii_cap(found, _alphabet_sizes_unless_binary(system))
        return found

    if len(pairs) == 1:
        return finish(analyze(system_state))
    per_pair_sias = {
        tuple(None if spec is None else spec.state for spec in pair): analyze(
            _build_untied_system_state(*pair)
        )
        for pair in pairs
    }
    return finish(_resolve_pair_sias(system, per_pair_sias, system_state))


def _check_system_phi_bounds(
    system: System,
    mip_sia: SystemIrreducibilityAnalysis,
    *,
    requirement_applied: bool,
) -> None:
    """Check φₛ against each certified upper bound that applies to it.

    Parameters
    ----------
    system : System
        The analyzed system.
    mip_sia : SystemIrreducibilityAnalysis
        The analysis of the selected partition.
    requirement_applied : bool
        Whether φₛ was computed under the intrinsic-information
        requirement (Mayner et al. 2026, Eq. 23).

    Raises
    ------
    BoundViolationError
        If φₛ exceeds an upper bound that is certified for this system and
        configuration.

    Notes
    -----
    Three bounds are checked, each only where its assumptions hold.

    - The maximum possible φ over the selected partition (Marshall et al. 2023,
      Theorem 1). It holds for every partition, including the total cut and the
      single partition of a one-unit system.
    - The size-based bound n(n − 1) (Zaeemzadeh & Tononi 2024, Table 2). It assumes
      that no self-connection is severed, so it is skipped when the selected
      partition severs one.
    - Under the requirement, with the cause direction evaluated, the bound on
      ii(s) of
      :func:`~pyphi.formalism.iit4.bounds.intrinsic_information_upper_bound`,
      which follows from the cause side alone.
    """

    label = f"SIA phi_s (units={tuple(system.unit_indices)})"
    partition = mip_sia.partition
    if partition is None:
        # A null analysis: φ_s is zero and no partition was selected.
        return
    n_units = len(system.unit_indices)
    bounds.check_phi_bound(
        mip_sia.phi,
        lambda: bounds.system_partition_phi_upper_bound(partition),
        system=system,
        label=label,
    )
    severs_self_connection = any(a == b for a, b in partition.removed_edges())
    if n_units >= 2 and not severs_self_connection:
        bounds.check_phi_bound(
            mip_sia.phi,
            lambda: bounds.system_phi_upper_bound(n_units),
            system=system,
            label=label,
        )
    if requirement_applied and mip_sia.cause is not None:
        bounds.check_phi_bound(
            mip_sia.phi,
            lambda: bounds.intrinsic_information_upper_bound(n_units),
            system=system,
            label=label,
        )


def _resolve_pair_sias(
    system: System,
    per_pair_sias: dict,
    system_state: SystemStateSpecification,
) -> SystemIrreducibilityAnalysis:
    """Select one pair of tied specified states and return its analysis.

    ``per_pair_sias`` maps each ``(cause_state, effect_state)`` to the analysis of
    its minimum partition. The pair with the largest φₛ is selected (Albantakis et
    al. 2023, S1 Text). If several pairs have the same positive φₛ,
    :func:`_escalate_state_tie_to_composition` compares the Φ of their structures.
    If that leaves a tie between isomorphic structures, or if φₛ is zero, one pair is
    chosen independently of the order of the units. A tie between structures that
    are not isomorphic gives a null analysis with one of these states, chosen in the
    same way. The result records the tied states, also in this case, and its ``ties``
    become the analyses of all the tied pairs, each with its tied partitions.
    """
    # numerics: exact — zero does not tie with a positive φₛ, however small.
    positive = [key for key, sia in per_pair_sias.items() if sia.phi > 0]
    candidates = positive or list(per_pair_sias)
    # numerics: exact — ties are measured from the largest value itself.
    best = max(float(per_pair_sias[key].phi) for key in candidates)
    tied_keys: list = [
        key for key in candidates if numerics.eq(float(per_pair_sias[key].phi), best)
    ]
    alternatives: tuple[StatePair, ...] = tuple(tied_keys)
    chosen_key = tied_keys[0] if len(tied_keys) == 1 else None
    information_violation = False
    winners: list = []
    if chosen_key is None:
        # S1: readings tied at φ_s escalate to Composition (Φ) — but only
        # among readings that exist. When every tied reading has φ_s = 0
        # the system is not a complex under any of them; nothing remains
        # for Φ to adjudicate, and the choice below is presentational.
        # A single-direction analysis has no cause-effect structure, so Φ
        # is undefined and the tie falls through to the canonical
        # representative.
        composition = (
            numerics.strictly_positive(float(per_pair_sias[tied_keys[0]].phi))
            and system_state.cause is not None
            and system_state.effect is not None
        )
        # What follows needs the structures, or the TPM of the whole substrate.
        whole = len(system) == system.substrate.tpm.n_units
        if (composition or whole) and _large_systems.too_large(
            system.substrate, system.unit_indices
        ):
            raise ValueError(
                f"choosing between tied specified states of these {len(system)} units "
                "is infeasible, because there are too many states"
            )
        if composition:
            winners, violation = _escalate_state_tie_to_composition(
                system, per_pair_sias, tied_keys
            )
            if violation:
                # Φ-tied readings with genuinely distinct structures: the
                # system does not comply with the information postulate
                # and does not qualify as a complex (S1).
                information_violation = True
            elif len(winners) == 1:
                chosen_key = winners[0]
            else:
                # Extrinsic Φ tie (intrinsically identical structures):
                # any representative is legitimate; fall through to the
                # canonical tie-break over the Φ-maximal subset.
                tied_keys = winners
    ties = tuple(tie for key in alternatives for tie in per_pair_sias[key].ties)
    for tie in ties:
        _restore_tie_metadata(
            tie,
            original_cause=system_state.cause,
            original_effect=system_state.effect,
        )
        tie.set_ties(ties)
    if information_violation:
        # numerics: exact — symmetric summary across the Φ-maximal tied readings.
        tied_phi = max(float(per_pair_sias[key].phi) for key in winners)
        shown = per_pair_sias[canonical_state_pair(system, winners)]
        null = NullSystemIrreducibilityAnalysis(
            system_state=shown.system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            reasons=[NullResultReason.NONUNIQUE_SYSTEM_STATE],
            pre_specificity_phi=tied_phi,
            state_tie=StateTieEvidence(alternatives, tuple(winners), "nonunique", None),
        )
        null.set_ties(ties)
        return null
    if chosen_key is None:
        # The canonical tie-break makes the reported state, and the structure
        # built on it, invariant under relabeling of the units.
        chosen_key = canonical_state_pair(system, tied_keys)
    mip_sia = per_pair_sias[chosen_key]
    if len(alternatives) > 1:
        status = (
            "inapplicable"
            if not winners
            else "resolved"
            if len(winners) == 1
            else "extrinsic"
        )
        _set(
            mip_sia,
            "state_tie",
            StateTieEvidence(alternatives, tuple(winners), status, chosen_key),
        )
    return mip_sia


def _escalate_state_tie_to_composition(
    system: System,
    per_pair_sias: dict,
    tied_keys: list,
) -> tuple[list, bool]:
    """Compare specified states that tie at a positive φₛ on the Φ of their structures.

    The state whose cause-effect structure has the largest Φ is selected (Albantakis
    et al. 2023, S1 Text). If several have the largest Φ, the tie is acceptable when
    their structures are isomorphic, that is, identical up to a relabeling of the
    units and of the states of each unit. Otherwise the system violates the
    information postulate and does not qualify as a complex.

    The distinctions are computed once. Each state has its own congruent causes and
    effects, among which its structure is chosen. If those of two states differ only in
    names, so do the structures, and only one of them is computed. This is so for states
    that are mirror images of each other. They can have several structures with the same
    Φ, and then the ones chosen for each need not be mirror images.

    Returns ``(winners, violation)``: the members of ``tied_keys`` with the largest Φ,
    and whether their structures are not all isomorphic.
    """
    distinctions = _escalation.distinctions(system)
    groups: defaultdict[_StructureForm, list] = defaultdict(list)
    for key in tied_keys:
        readings = _congruent_readings(distinctions, per_pair_sias[key].system_state)
        form = _StructureForm(
            [mice for _, causes, effects in readings for mice in (*causes, *effects)],
            system.unit_indices,
            system.proper_state,
        )
        groups[form].append(key)

    structures = []
    for key, *_ in groups.values():
        sia = per_pair_sias[key]
        resolved = distinctions.resolve_congruence(sia.system_state)
        structures.append(
            CauseEffectStructure(
                sia=sia,
                distinctions=resolved,
                relations=AnalyticalRelations(resolved),
            )
        )
    big_phis = comparable_scores(map(composition_score, structures))
    best = max(big_phis)
    # numerics: tolerant — Φ-tier membership is a selection.
    largest = [numerics.eq(big_phi, best) for big_phi in big_phis]
    winners = set().union(*itertools.compress(groups.values(), largest))
    first, *others = itertools.compress(structures, largest)
    extrinsic = all(
        automorphism.are_structures_isomorphic(first, other) for other in others
    )
    return [key for key in tied_keys if key in winners], not extrinsic


def _spec_candidates(state_spec: StateSpecification | None) -> tuple:
    """Return the tied states of a specification, itself included, or an empty tuple
    for ``None``.
    """
    if state_spec is None:
        return ()
    return state_spec.ties if state_spec.ties else (state_spec,)


def _build_untied_system_state(
    cause: StateSpecification | None,
    effect: StateSpecification | None,
) -> SystemStateSpecification:
    """Return a system state with the given cause and effect and no ties, so that a
    search evaluates this pair only.
    """
    cause_untied = replace(cause, _ties=()) if cause is not None else None
    effect_untied = replace(effect, _ties=()) if effect is not None else None
    return SystemStateSpecification(
        cause=cause_untied,
        effect=effect_untied,
    )


def _restore_tie_metadata(
    sia_result: SystemIrreducibilityAnalysis,
    *,
    original_cause: StateSpecification | None,
    original_effect: StateSpecification | None,
) -> None:
    """Record all the tied specified states on the ``system_state`` of an analysis.

    Each pair of tied states is searched without its ties. The selected cause and
    effect states are kept, and their ``ties`` become those of ``original_cause`` and
    ``original_effect``.
    """
    if sia_result.system_state is None:
        return
    chosen_cause = sia_result.system_state.cause
    chosen_effect = sia_result.system_state.effect
    new_cause = chosen_cause
    new_effect = chosen_effect
    if chosen_cause is not None and original_cause is not None and original_cause.ties:
        new_cause = replace(chosen_cause, _ties=original_cause.ties)
    if (
        chosen_effect is not None
        and original_effect is not None
        and original_effect.ties
    ):
        new_effect = replace(chosen_effect, _ties=original_effect.ties)
    _set(
        sia_result,
        "system_state",
        replace(sia_result.system_state, cause=new_cause, effect=new_effect),
    )


def _find_mip(
    system: System,
    system_state: SystemStateSpecification,
    *,
    system_measure: CompositeMeasure,
    directions: tuple[Direction, ...],
    partition_scheme: str,
    partitions: Iterable | None,
    upper_bound: bool,
    no_partitions: SystemIrreducibilityAnalysis,
    parallel_kwargs: dict[str, Any],
) -> SystemIrreducibilityAnalysis:
    """Find the minimum partition of a system for one pair of specified states.

    There are three methods:

    1. With ``mip_search="UPPER_BOUND"``, the search of
       :mod:`~pyphi.formalism.iit4._upper_bound_mip`, which is not exhaustive.
    2. The exact search of :mod:`~pyphi.formalism.iit4._system_mip`, if it applies.
    3. Otherwise, or if too many partitions tie for that search, every partition is
       evaluated.

    Parameters
    ----------
    system, system_state, system_measure, directions
        As for :func:`evaluate_partition`.
    partition_scheme : str
        The partition scheme.
    partitions : Iterable or None
        The partitions to evaluate, in place of those of the scheme.
    upper_bound : bool
        Whether to use the first method.
    no_partitions : SystemIrreducibilityAnalysis
        The result if there is no partition.
    parallel_kwargs : dict
        Options of :func:`~pyphi.parallel.map_reduce` for evaluating partitions.
    """
    states = {
        direction: tuple(system_state.require(direction).state)
        for direction in directions
    }
    evaluate = partial(
        evaluate_partition,
        system=system,
        system_state=system_state,
        system_measure=system_measure,
        directions=directions,
        intrinsic_differentiation={
            direction: intrinsic_differentiation_value(direction, system, state)
            for direction, state in states.items()
        },
        # Only the analyses that are kept record the configuration and environment.
        capture_provenance=False,
    )
    if upper_bound:
        found = evaluate(_upper_bound_mip.find_system_mip(system, states))
        _set(found, "mip_search", "UPPER_BOUND")
        _attach_provenance(found)
        return found
    solver = _system_mip.solver(len(system), partition_scheme, system_measure)
    if partitions is None and solver != "enumerated":
        minimum = _system_mip.minimum_partition(system, states)
        if minimum is not None:
            ties = tuple(
                evaluate(partition, signed_phi=dict(zip(states, phi, strict=True)))
                for partition, phi in minimum.ties
            )
            return _with_ties(ties, minimum)

    keep = total = None
    if isinstance(partitions, Sequence):
        total = len(partitions)
    elif partitions is None:
        scheme = system_partition_types[partition_scheme]
        partitions = system_partitions(
            system.unit_indices,
            unit_labels=system.unit_labels,
            partition_scheme=partition_scheme,
        )
        if scheme is directed_set_partitions:
            total = combinatorics.directed_set_partition_count(
                len(system),
                include_total=bool(config.formalism.iit.system_partition_include_total),
            )
        else:
            # Every directed set partition disconnects the system. Others may not.
            keep = partial(_disconnects, system)
    if total is not None:
        if total > MAX_ENUMERATED_PARTITIONS:
            raise ValueError(
                f"comparing all {total:.1e} partitions of these {len(system)} units is "
                "infeasible. The exact search ends at "
                f"{_system_mip.MAX_UNITS} units. With mip_search='UPPER_BOUND', PyPhi "
                "looks at some of the partitions only, and may miss the minimum "
                "partition"
            )
        _work.charge("system partitions", total)
    error = None
    if _tables.compares_by_gid(system_measure):
        error = _system_mip.storage_error(system, states)
    evaluated = search_partitions(
        "system",
        evaluate,
        partitions,
        criterion=system_criterion(system, states, error),
        keep=keep,
        total=total,
        shortcircuit_func=(
            utils.is_falsy if config.formalism.iit.shortcircuit_sia else None
        ),
        desc="Evaluating partitions",
        **parallel_kwargs,
    )
    return _with_ties(evaluated.ties, evaluated) if len(evaluated) else no_partitions


def _disconnects(system: System, partition: Any) -> bool:
    """Return whether a partition disconnects a system (Albantakis et al. 2023, Eqs.
    14-16). The only partition of a single unit does.
    """
    return len(system) == 1 or not connectivity.is_strong(
        system.apply_partition(partition).cm, system.unit_indices
    )


def _with_ties(
    ties: tuple[SystemIrreducibilityAnalysis, ...], partitions: Ranking
) -> SystemIrreducibilityAnalysis:
    """Complete the analyses of the minimum partitions of an exact search.

    ``partitions`` has the margin and the runner-up. The first analysis is returned.
    """
    margin, runner_up = partitions.margin, partitions.runner_up
    for tie in ties:
        _set(tie, "mip_search", "EXACT")
        _set(tie, "partition_margin", margin)
        _set(tie, "runner_up", runner_up)
        _attach_provenance(tie)
        tie.resolve_system_state()
        tie.set_ties(ties)
    return ties[0]


##############################################################################
# Composition
##############################################################################


class NullCauseEffectStructure(CauseEffectStructure):
    """A cause-effect structure with no distinctions and no relations."""

    def __init__(self, **kwargs):
        if "sia" not in kwargs:
            kwargs["sia"] = NullSystemIrreducibilityAnalysis()
        kwargs.setdefault("distinctions", ResolvedDistinctions([]))
        kwargs.setdefault("relations", ConcreteRelations([]))
        super().__init__(**kwargs)


def congruent_distinctions(
    system: System,
    *,
    specification_measure: (
        DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
    ),
    **kwargs: Any,
) -> Distinctions:
    """Return the distinctions congruent with the system's specified state.

    No system partition is evaluated: the specified state is the one of greatest
    intrinsic specification (Mayner et al. 2026, Eq. 12).
    :meth:`pyphi.system.System.distinctions` calls this.

    Parameters
    ----------
    system : System
        The system in its current state.
    specification_measure : callable
        The measure of intrinsic specification, as returned by
        :func:`~pyphi.measures.distribution.resolve_mechanism_measure`.
    **kwargs
        Options for computing the distinctions, such as ``scope`` and
        ``parallel``.

    Returns
    -------
    ResolvedDistinctions
        When the specified state is unique in both directions. These are exactly
        the distinctions of :func:`ces`, since the partition search cannot change
        a unique specified state.
    UnresolvedDistinctions
        When specified states tie. Which of them is selected depends on φₛ, and so
        on the partition search (Albantakis et al. 2023, S1 Text). All the
        distinctions are then returned, congruent or not. Their number and Σφ_d are
        upper bounds on those of the cause-effect structure.
    """
    with _evaluation_context(system, specification_measure):
        system_state = system_intrinsic_specification(
            system, specification_measure=specification_measure
        )
        distinctions = _distinctions.compute_distinctions(system, **kwargs)
        return resolve_intrinsic_congruence(distinctions, system_state)


def resolve_intrinsic_congruence(
    distinctions: Distinctions, system_state: SystemStateSpecification
) -> Distinctions:
    """Filter distinctions for congruence if the specified state is unique.

    Parameters
    ----------
    distinctions : Distinctions
        The distinctions of a system.
    system_state : SystemStateSpecification
        The states the system specifies, with their ties.

    Returns
    -------
    Distinctions
        The congruent distinctions, or ``distinctions`` unchanged if the cause or
        the effect state is tied, since only the partition search can select one.
    """
    tied = (
        len(_spec_candidates(system_state.cause)) > 1
        or len(_spec_candidates(system_state.effect)) > 1
    )
    if tied:
        return distinctions
    return distinctions.resolve_congruence(system_state)


def ces(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: (
        DistributionMeasure | StatefulDistributionMeasure | CompositeMeasure
    ),
    sia: SystemIrreducibilityAnalysis | None = None,
    distinctions: Distinctions | None = None,
    relations: Relations | None = None,
    scope: Any | None = None,
    sia_kwargs: dict | None = None,
    ces_kwargs: dict | None = None,
    relations_kwargs: dict | None = None,
) -> CauseEffectStructure:
    """Compute the cause-effect structure of a system: its distinctions and relations.

    The structure holds the distinctions congruent with the system's specified
    state and the relations among them (Albantakis et al. 2023, Eq. 57). For a
    complex it is the Φ-structure (Eq. 58). :meth:`pyphi.system.System.ces` calls
    this with the measures of the active formalism.

    Parameters
    ----------
    system : System
        The system in its current state.
    system_measure, specification_measure : callable
        The measures for the system analysis, as for :func:`sia`.
    sia : SystemIrreducibilityAnalysis, optional
        The analysis of the system, if already computed. It must cover both
        directions.
    distinctions : Distinctions, optional
        The distinctions of the system, if already computed.
    relations : Relations, optional
        The relations, if already computed. Analytical relations must be those of
        the congruent distinctions. Concrete relations can be only some of the
        relations among them.
    scope : CESScope, optional
        Which mechanisms and purviews to evaluate. Defaults to all. Cannot be
        combined with ``distinctions``.
    sia_kwargs : dict, optional
        Options for :func:`sia`, if it is called.
    ces_kwargs : dict, optional
        Options for computing the distinctions, if they are not given.
    relations_kwargs : dict, optional
        Options for :func:`pyphi.relations.relations`, if it is called.

    Returns
    -------
    CauseEffectStructure
        The structure. Its ``big_phi`` is Φ, and its ``sia.phi`` is φₛ.

    Raises
    ------
    TypeError
        If a precomputed input has the wrong type.
    ValueError
        If ``distinctions`` and ``scope`` are both given, if ``sia_kwargs`` asks for
        one direction only, or if a precomputed input does not belong to this system
        or to the active settings.
    ~pyphi.exceptions.ConfigurationError
        If the active formalism is IIT 3.0.
    ~pyphi.exceptions.UnresolvedCompositionError
        If tied distinctions leave too many combinations to find the one with the
        largest Φ exactly, and
        ``config.infrastructure.allow_greedy_composition`` is off.

    Notes
    -----
    If the analysis of the system records no specified state, as when the system is
    not strongly connected, the distinctions are tested for congruence with
    :func:`diagnostic_system_state`.
    """
    with _evaluation_context(
        system,
        specification_measure,
        system_measure=system_measure,
        partition_scheme=(sia_kwargs or {}).get("partition_scheme")
        if sia is None
        else None,
    ):
        return _ces(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            precomputed_sia=sia,
            distinctions=distinctions,
            relations=relations,
            scope=scope,
            sia_kwargs=sia_kwargs or {},
            ces_kwargs=dict(ces_kwargs or {}),
            relations_kwargs=relations_kwargs or {},
        )


def _ces(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: _SpecificationMeasure,
    precomputed_sia: SystemIrreducibilityAnalysis | None,
    distinctions: Distinctions | None,
    relations: Relations | None,
    scope: Any,
    sia_kwargs: dict,
    ces_kwargs: dict,
    relations_kwargs: dict,
) -> CauseEffectStructure:
    import time

    start = time.perf_counter()

    resolved_scope: Any = None
    if scope is not None:
        resolved_scope = _normalize_scope(scope, system.substrate.unit_labels)
        if distinctions is not None:
            raise ValueError("cannot pass both distinctions and scope")

    system._check_precomputed(sia=precomputed_sia, distinctions=distinctions)
    analysis = precomputed_sia
    if analysis is None:
        if sia_kwargs.get("directions") is not None:
            directions = _resolve_directions(sia_kwargs["directions"])
            if len(directions) != 2:
                raise ValueError(
                    "a cause-effect structure requires both cause and effect"
                )
            sia_kwargs = {**sia_kwargs, "directions": directions}

        # A registered version of IIT can define this analysis in its own way.
        formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
        with _escalation.capture(system) as captured:
            analysis = formalism.evaluate_system(
                system,
                system_measure=system_measure,
                specification_measure=specification_measure,
                **sia_kwargs,
            )
        if (
            captured
            and distinctions is None
            and resolved_scope is None
            and not ces_kwargs
        ):
            distinctions = captured[0]

    # Compute distinctions if not provided
    if distinctions is None:
        if resolved_scope is not None:
            ces_kwargs["scope"] = resolved_scope
        distinctions = _distinctions.compute_distinctions(system, **ces_kwargs)
    resolution_state = analysis.system_state
    if resolution_state is None:
        # The analysis found that φₛ is 0, for example because the system is not
        # strongly connected, before it looked for the specified states. The structure
        # needs one of each, and Φ can depend on the choice if several tie.
        resolution_state = diagnostic_system_state(
            system, specification_measure=specification_measure
        )
        analysis = copy.copy(analysis)
        _set(analysis, "state_tie", _state_tie_at_zero(resolution_state))
    resolved_distinctions = distinctions.resolve_congruence(resolution_state)

    # Compute relations if not provided
    if relations is None:
        relations = compute_relations(resolved_distinctions, **relations_kwargs)
    else:
        check_relations(resolved_distinctions, relations)

    result = CauseEffectStructure(
        sia=analysis,
        distinctions=resolved_distinctions,
        relations=relations,
        scope=resolved_scope,
    )

    if config.infrastructure.validate_phi_bounds:
        n = len(system.unit_indices)
        bounds.check_phi_bound(
            result.sum_phi_distinctions,
            lambda: bounds.sum_phi_distinctions_upper_bound(n),
            system=system,
            label="sum phi_distinctions",
        )
        bounds.check_phi_bound(
            result.sum_phi_relations,
            lambda: bounds.sum_phi_relations_upper_bound(n, bound="GENERAL"),
            system=system,
            label="sum phi_relations",
        )
        bounds.check_phi_bound(
            result.big_phi,
            lambda: bounds.big_phi_upper_bound(n, bound="GENERAL"),
            system=system,
            label="big_phi",
        )

    return stamp_wall_time(result, time.perf_counter() - start)
