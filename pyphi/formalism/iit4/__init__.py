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
from dataclasses import replace
from functools import partial
from typing import Any

import numpy as np

from pyphi import _symmetry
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
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.exceptions import UnresolvedCompositionError
from pyphi.formalism import _distinctions
from pyphi.formalism._partition_search import search_partitions
from pyphi.formalism._ranking import WEAK_TOLERANCE
from pyphi.formalism._ranking import Ranking
from pyphi.formalism._ranking import storage_error
from pyphi.formalism._ranking import system_criterion
from pyphi.formalism._reuse import prepare_system_state
from pyphi.formalism._reuse import record_search
from pyphi.formalism._zero_phi import reason_for_zero_phi
from pyphi.formalism.base import FORMALISM_REGISTRY
from pyphi.formalism.iit4 import bounds
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinctions import Distinctions
from pyphi.models.distinctions import _congruent_readings
from pyphi.models.explanation import NullResultReason
from pyphi.models.partitions import SystemPartition
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.models.sia import _DEFER_PROVENANCE
from pyphi.models.sia import NullSystemIrreducibilityAnalysis
from pyphi.models.sia import SystemIrreducibilityAnalysis
from pyphi.models.sia import _attach_provenance
from pyphi.models.sia import _set
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.partition import directed_set_partitions
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.provenance import stamp_wall_time
from pyphi.relabel import relabel_sia
from pyphi.relations import AnalyticalRelations
from pyphi.relations import relations as compute_relations
from pyphi.scope import _normalize_scope
from pyphi.system import System

from . import _escalation
from . import _large_systems
from . import _system_mip
from . import _tables
from . import _upper_bound_mip

##############################################################################
# Information
##############################################################################


_BOTH_DIRECTIONS = Direction.both()

MAX_ENUMERATED_PARTITIONS = 10**12
"""To compare more partitions than this one after the other would take years."""

MAX_RECORDED_STATE_PAIRS = 2**16
"""If more pairs of a cause state and an effect state than this tie in a system that is
found to be reducible without a search, they are not listed in ``state_tie``, and
:func:`ces` does not compare their Φ."""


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
    specification_measure: DistributionMeasure | CompositeMeasure,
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


def _state_tie(
    alternatives: Iterable[StatePair],
    maximizers: Iterable[StatePair],
    selected: StatePair | None,
) -> StateTieEvidence:
    """Return the record of a tie between specified states.

    ``maximizers`` is empty if Φ was not compared, and ``selected`` is ``None`` if the
    structures with the largest Φ are not isomorphic.
    """
    maximizers = tuple(maximizers)
    if selected is None:
        status = "nonunique"
    elif not maximizers:
        status = "inapplicable"
    else:
        status = "resolved" if len(maximizers) == 1 else "extrinsic"
    return StateTieEvidence(tuple(alternatives), maximizers, status, selected)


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
    return _state_tie(itertools.product(causes, effects), (), _states(cause, effect))


##############################################################################
# Integration
##############################################################################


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
    partitioned_repertoire = ra.forward_probability(
        cut_system, direction, units, units, specified.state
    )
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

    alphabet_sizes = system.substrate.tpm.alphabet_sizes
    normalized_phi = phi * partition.normalization_factor(alphabet_sizes)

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


def _cap_one(sia: SystemIrreducibilityAnalysis, alphabet_sizes: tuple[int, ...]) -> None:
    """Apply the intrinsic-information requirement to one analysis, in place.

    The minimum of Eq. 23 (Mayner et al. 2026) is taken with ``signed_phi``, so a
    negative value is kept there. ``phi`` and the normalized values are then
    derived from it. Applying the requirement twice changes nothing.
    """
    ii = sia.intrinsic_information
    if ii is None:
        return
    # __post_init__ guarantees signed_phi is set (defaulting to phi) for any
    # constructed SIA, so it is non-None by the time the requirement is applied.
    assert sia.signed_phi is not None
    # numerics: exact — Eq. 23 defines φ_s as a minimum, not a tie decision.
    capped_signed = min(float(sia.signed_phi), ii)
    capped_norm = capped_signed * sia.partition.normalization_factor(alphabet_sizes)
    _set(sia, "signed_phi", float(capped_signed))
    _set(sia, "phi", float(utils.positive_part(capped_signed)))
    _set(sia, "signed_normalized_phi", float(capped_norm))
    _set(sia, "normalized_phi", float(utils.positive_part(capped_norm)))
    # ``runner_up`` and ``partition_margin`` keep their selection values: the
    # MIP is chosen before the requirement applies.


def _apply_ii_cap(
    sia: SystemIrreducibilityAnalysis, alphabet_sizes: tuple[int, ...]
) -> SystemIrreducibilityAnalysis:
    """Apply the intrinsic-information requirement to an analysis and its ties.

    Sets φₛ = min{φ_c, φ_e, ii(s)} (Mayner et al. 2026, Eq. 23). "Cap" in the names
    of these functions means this requirement. It is applied after the minimum
    partition is chosen, because the choice uses normalized φ without the
    requirement (Eqs. 21-22 of the same paper), as in the 2023 formalism. For given
    specified states ii(s) does not depend on the partition. Each tied analysis
    uses the ii(s) of its own states, so that ties are compared on their φₛ.
    Changes and returns ``sia``. ``alphabet_sizes`` is the number of states of each unit
    of the substrate.
    """
    members = {id(sia): sia}
    for tied in sia.ties or ():
        members.setdefault(id(tied), tied)
    for member in members.values():
        _cap_one(member, alphabet_sizes)
    return sia


type _SpecificationMeasure = DistributionMeasure | CompositeMeasure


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
    specification_measure: DistributionMeasure | CompositeMeasure,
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
        evaluated one at a time, also if the system isn't strongly connected, but not
        if it specifies no cause or no effect, because φₛ is then 0.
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
    # Partitions that are given are evaluated whatever the connections are.
    if partitions is not None and reason is NullResultReason.NO_STRONG_CONNECTIVITY:
        reason = None
    if reason is not None:
        return null_sia([reason])

    applies_requirement = getattr(
        system_measure, "applies_intrinsic_information_requirement", False
    )

    def finish(found: SystemIrreducibilityAnalysis) -> SystemIrreducibilityAnalysis:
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
    by_states: dict[StatePair, Any] = {_states(*pair): pair for pair in pairs}
    # Of the pairs that automorphisms turn into each other, only one is analyzed.
    symmetries = ()
    if len(pairs) > 1:
        if partitions is None:
            symmetries = _symmetry.of_system(system)
        else:
            partitions = tuple(partitions)
    orbits = _symmetry.orbits(by_states, symmetries, _assigned_states)
    representatives = [key for key in by_states if orbits[key].representative == key]
    if len(representatives) > 1:
        _work.charge("specified-state pairs", len(representatives))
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
            _apply_ii_cap(found, system.substrate.tpm.alphabet_sizes)
        return found

    if len(pairs) == 1:
        return finish(analyze(system_state))
    analyses = {
        key: analyze(_build_untied_system_state(*by_states[key]))
        for key in representatives
    }
    return finish(
        _resolve_pair_sias(
            system, analyses, system_state, {key: orbits[key] for key in by_states}
        )
    )


def _states(
    cause: StateSpecification | None, effect: StateSpecification | None
) -> StatePair:
    """Return the state of a specified cause and that of a specified effect."""
    return cause.state if cause else None, effect.state if effect else None


def _assigned_states(pair: StatePair, assignment: _symmetry.Assignment) -> StatePair:
    """Return the pair of states into which an automorphism turns a pair."""
    cause, effect = (
        None if state is None else _symmetry.assigned_state(state, assignment)
        for state in pair
    )
    return cause, effect


def _members(
    representatives: Iterable[StatePair],
    orbits: dict[StatePair, _symmetry.Orbit[StatePair]],
) -> tuple[StatePair, ...]:
    """Return every pair that is in the orbit of one of ``representatives``."""
    among = set(representatives)
    return tuple(pair for pair in orbits if orbits[pair].representative in among)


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
    analyses: dict[StatePair, SystemIrreducibilityAnalysis],
    system_state: SystemStateSpecification,
    orbits: dict[StatePair, _symmetry.Orbit[StatePair]],
) -> SystemIrreducibilityAnalysis:
    """Select one pair of tied specified states and return its analysis.

    ``orbits`` has every pair ``(cause_state, effect_state)`` with its orbit, and
    ``analyses`` has the analysis of the minimum partition for the first pair of each
    orbit. The pair with the largest φₛ is selected (Albantakis et al. 2023, S1 Text). If
    several pairs have the same positive φₛ,
    :func:`_escalate_state_tie_to_composition` compares the Φ of their structures. If
    that leaves a tie between isomorphic structures, or if φₛ is zero, one pair is chosen
    independently of the order of the units. This is always the first of an orbit. A tie
    between structures that are not isomorphic gives a null analysis with one of these
    states, chosen in the same way. The result records the tied states, also in this
    case, and its ``ties`` become the analyses of all the tied pairs, each with its tied
    partitions.
    """
    # numerics: exact — zero does not tie with a positive φₛ, however small.
    positive = [key for key, sia in analyses.items() if sia.phi > 0]
    candidates = positive or list(analyses)
    # numerics: exact — ties are measured from the largest value itself.
    best = max(float(analyses[key].phi) for key in candidates)
    tied_keys = [
        key for key in candidates if numerics.eq(float(analyses[key].phi), best)
    ]
    alternatives = _members(tied_keys, orbits)
    information_violation = False
    winners: list = []
    # S1: readings tied at φ_s escalate to Composition (Φ). When every
    # tied reading has φ_s = 0, the system is not a complex under any of
    # them. Φ then matters only for its structure, so ``ces`` compares it,
    # and the choice below is presentational. A single-direction analysis
    # has no cause-effect structure, so Φ is undefined and the tie falls
    # through to the canonical representative.
    if len(alternatives) > 1 and (
        numerics.strictly_positive(float(analyses[tied_keys[0]].phi))
        and system_state.cause is not None
        and system_state.effect is not None
    ):
        winners = tied_keys
    if len(tied_keys) > 1:
        # What follows needs the structures, or the TPM of the whole substrate.
        whole = len(system) == system.substrate.tpm.n_units
        if (winners or whole) and _large_systems.too_large(
            system.substrate, system.unit_indices
        ):
            raise ValueError(
                f"choosing between tied specified states of these {len(system)} units "
                "is infeasible, because there are too many states"
            )
        if winners:
            # If the structures with the largest Φ are not isomorphic, the system does
            # not comply with the information postulate and does not qualify as a
            # complex (S1). Otherwise any of them is legitimate.
            winners, information_violation = _escalate_state_tie_to_composition(
                system, {key: analyses[key].system_state for key in tied_keys}
            )
            tied_keys = winners
    # The canonical tie-break makes the reported state, and the structure
    # built on it, invariant under relabeling of the units.
    chosen_key = canonical_state_pair(system, tied_keys)
    chosen = analyses[chosen_key]

    ties = []
    for key in alternatives:
        orbit = orbits[key]
        found = analyses[orbit.representative]
        assignment = orbit.assignment(key)
        if assignment is not None:
            found = relabel_sia(found, assignment, system.unit_labels)
        ties.extend(found.ties)
    ties = tuple(ties)
    for tie in ties:
        _restore_tie_metadata(
            tie,
            original_cause=system_state.cause,
            original_effect=system_state.effect,
        )
        tie.set_ties(ties)
    maximizers = _members(winners, orbits)
    if information_violation:
        null = NullSystemIrreducibilityAnalysis(
            system_state=chosen.system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            reasons=[NullResultReason.NONUNIQUE_SYSTEM_STATE],
            # numerics: exact — symmetric summary across the Φ-maximal tied readings.
            pre_specificity_phi=max(float(analyses[key].phi) for key in winners),
            state_tie=_state_tie(alternatives, maximizers, None),
        )
        null.set_ties(ties)
        return null
    if len(alternatives) > 1:
        if not maximizers:
            # It stands for all of the states, while each of ``ties`` is for one of them.
            chosen = copy.copy(chosen)
        _set(chosen, "state_tie", _state_tie(alternatives, maximizers, chosen_key))
    return chosen


def _escalate_state_tie_to_composition(
    system: System,
    states: dict[StatePair, Any],
    distinctions: Distinctions | None = None,
) -> tuple[list[StatePair], bool]:
    """Compare specified states that tie in φₛ on the Φ of their structures.

    The state whose cause-effect structure has the largest Φ is selected (Albantakis
    et al. 2023, S1 Text). If several have the largest Φ, the tie is acceptable when
    their structures are isomorphic, that is, identical up to a relabeling of the
    units and of the states of each unit. Otherwise the system violates the
    information postulate and does not qualify as a complex.

    The distinctions are computed once, unless they are given. Each state has its own
    congruent causes and effects, among which its structure is chosen. If those of two
    states differ only in names, so do the structures, and at most one of them is
    computed. This is so for states that are mirror images of each other. They can have
    several structures with the same Φ, and then the ones chosen for each need not be
    mirror images.

    Returns ``(winners, violation)``: the keys of ``states`` with the largest Φ, and
    whether their structures are not all isomorphic.
    """
    if distinctions is None:
        distinctions = _escalation.distinctions(system)
    # States that differ only in units that no cause or effect contains have the same
    # congruent causes and effects.
    contained = {
        (mice.direction, unit)
        for mice in distinctions.flat
        for tie in mice.purview_ties
        for unit in tie.purview
    }
    places = itertools.product(Direction.both(), system.unit_indices)
    matters = [place in contained for place in places]
    same: defaultdict[tuple[int, ...], list[StatePair]] = defaultdict(list)
    for key in states:
        unit_states = itertools.chain(*filter(None, key))
        same[tuple(itertools.compress(unit_states, matters))].append(key)
    groups: defaultdict[_StructureForm, list[StatePair]] = defaultdict(list)
    for keys in same.values():
        readings = _congruent_readings(distinctions, states[keys[0]])
        form = _StructureForm(
            [mice for _, causes, effects in readings for mice in (*causes, *effects)],
            system.unit_indices,
            system.proper_state,
        )
        groups[form] += keys
    if len(groups) == 1:
        return list(states), False

    structures = []
    for key, *_ in groups.values():
        resolved = distinctions.resolve_congruence(states[key], system.proper_state)
        structures.append(
            CauseEffectStructure(
                sia=NullSystemIrreducibilityAnalysis(
                    system_state=states[key],
                    current_state=system.proper_state,
                    unit_indices=system.unit_indices,
                ),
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
    return [key for key in states if key in winners], not extrinsic


def _choose_state_at_zero(
    system: System, analysis: Any, distinctions: Distinctions
) -> SystemIrreducibilityAnalysis:
    """Choose one of the tied states for which φₛ is 0, and return its analysis.

    The system is not a complex, whichever of these states it specifies, so :func:`sia`
    leaves the choice open. As for states with a positive φₛ, it is the one whose
    structure has the largest Φ (Albantakis et al. 2023, S1 Text). If several have the
    largest Φ, one of them is chosen independently of the order of the units, and
    ``state_tie`` says whether their structures are isomorphic.

    ``distinctions`` can be a part of those of the system, if the mechanisms or purviews
    are limited. If they were already filtered for one of the states, it is this one, and
    Φ is not compared. Neither is it if the largest Φ cannot be found for certain and
    ``config.infrastructure.allow_greedy_composition`` is on.
    """
    states = {
        _states(cause, effect): SystemStateSpecification(cause, effect)
        for cause in _spec_candidates(analysis.system_state.cause)
        for effect in _spec_candidates(analysis.system_state.effect)
    }
    shown = analysis.state_tie.selected
    if distinctions.resolution_state is not None:
        _, cause, effect = zip(*distinctions.resolution_state, strict=True)
        if (cause, effect) in states:
            shown = cause, effect
        tie = _state_tie(states, (), shown)
    elif not len(distinctions):
        # The structure of every state is empty.
        tie = _state_tie(states, states, shown)
    else:
        # Automorphisms turn a state into one with the same Φ if none of the
        # distinctions are missing.
        complete = distinctions.scope is None and distinctions.system_fingerprint
        symmetries = _symmetry.of_system(system) if complete else ()
        orbits = _symmetry.orbits(states, symmetries, _assigned_states)
        orbits = {pair: orbits[pair] for pair in states}
        first = {p: s for p, s in states.items() if orbits[p].representative == p}
        try:
            winners, violation = _escalate_state_tie_to_composition(
                system, first, distinctions
            )
        except UnresolvedCompositionError:
            if config.infrastructure.allow_greedy_composition:
                return analysis
            raise
        maximizers = _members(winners, orbits)
        if shown not in maximizers:
            shown = canonical_state_pair(system, winners)
        tie = _state_tie(states, maximizers, None if violation else shown)

    # φₛ was computed for each state, or it is 0 for a reason that they share.
    analyzed = (
        sia
        for sia in analysis.ties
        if _states(sia.system_state.cause, sia.system_state.effect) == shown
    )
    found = copy.copy(next(analyzed, analysis))
    _set(found, "system_state", states[shown])
    _set(found, "state_tie", tie)
    return found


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
    3. Otherwise, every partition is evaluated.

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
    if total is not None and total > MAX_ENUMERATED_PARTITIONS:
        raise ValueError(
            f"comparing all {total:.1e} partitions of these {len(system)} units is "
            f"infeasible. The exact search ends at {_system_mip.MAX_UNITS} units. With "
            "mip_search='UPPER_BOUND', PyPhi looks at some of the partitions only, and "
            "may miss the minimum partition"
        )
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


def congruent_distinctions(
    system: System,
    *,
    specification_measure: DistributionMeasure | CompositeMeasure,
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
        return resolve_intrinsic_congruence(
            distinctions, system_state, system.proper_state
        )


def resolve_intrinsic_congruence(
    distinctions: Distinctions,
    system_state: SystemStateSpecification,
    current_state: tuple[int, ...],
) -> Distinctions:
    """Filter distinctions for congruence if the specified state is unique.

    Parameters
    ----------
    distinctions : Distinctions
        The distinctions of a system.
    system_state : SystemStateSpecification
        The states the system specifies, with their ties.
    current_state : tuple[int, ...]
        The current state of the system's units.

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
    return distinctions.resolve_congruence(system_state, current_state)


def ces(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: DistributionMeasure | CompositeMeasure,
    sia: SystemIrreducibilityAnalysis | None = None,
    distinctions: Distinctions | None = None,
    scope: Any | None = None,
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
    scope : CESScope, optional
        Which mechanisms and purviews to evaluate. Defaults to all. Cannot be
        combined with ``distinctions``.

    Returns
    -------
    CauseEffectStructure
        The structure. Its ``big_phi`` is Φ, and its ``sia.phi`` is φₛ.

    Raises
    ------
    TypeError
        If a precomputed input has the wrong type.
    ValueError
        If ``distinctions`` and ``scope`` are both given, or if a precomputed input does
        not belong to this system or to the active settings.
    ~pyphi.exceptions.ConfigurationError
        If the active formalism is IIT 3.0.
    ~pyphi.exceptions.UnresolvedCompositionError
        If tied distinctions leave too many combinations to find the one with the
        largest Φ exactly, and
        ``config.infrastructure.allow_greedy_composition`` is off.

    Notes
    -----
    If several specified states tie in φₛ, the structure is that of the state with the
    largest Φ, also if φₛ is 0 (Albantakis et al. 2023, S1 Text). Its ``sia`` is the
    analysis for this state, and ``sia.state_tie`` describes the tie. With a ``scope``,
    Φ is compared among the mechanisms and purviews that are evaluated. If you pass
    ``distinctions`` that were already filtered for one of the states, or if φₛ is 0 and
    more than 65,536 pairs of a cause state and an effect state tie, Φ is not compared.
    """
    with _evaluation_context(
        system, specification_measure, system_measure=system_measure
    ):
        return _ces(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            precomputed_sia=sia,
            distinctions=distinctions,
            scope=scope,
        )


def _ces(
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: _SpecificationMeasure,
    precomputed_sia: SystemIrreducibilityAnalysis | None,
    distinctions: Distinctions | None,
    scope: Any,
) -> CauseEffectStructure:
    import time

    start = time.perf_counter()

    resolved_scope: Any = None
    if scope is not None:
        resolved_scope = _normalize_scope(scope, system.substrate.unit_labels)
        if distinctions is not None:
            raise ValueError("cannot pass both distinctions and scope")

    system._check_precomputed(sia=precomputed_sia, distinctions=distinctions)
    analysis: Any = precomputed_sia
    if analysis is None:
        # A registered version of IIT can define this analysis in its own way.
        formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
        with _escalation.capture(system) as captured:
            analysis = formalism.evaluate_system(
                system,
                system_measure=system_measure,
                specification_measure=specification_measure,
            )
        if captured and distinctions is None and resolved_scope is None:
            distinctions = captured[0]

    # Compute distinctions if not provided
    if distinctions is None:
        distinctions = _distinctions.compute_distinctions(system, scope=resolved_scope)
    if analysis.system_state is None:
        # The analysis found that φₛ is 0, for example because the system is not
        # strongly connected, before it looked for the specified states.
        analysis = copy.copy(analysis)
        state = _canonical_system_state(
            system,
            system_intrinsic_specification(
                system, specification_measure=specification_measure
            ),
        )
        _set(analysis, "system_state", state)
        _set(analysis, "state_tie", _state_tie_at_zero(state))
    tie = analysis.state_tie
    if tie is not None and tie.status == "inapplicable":
        analysis = _choose_state_at_zero(system, analysis, distinctions)
    resolved_distinctions = distinctions.resolve_congruence(
        analysis.system_state, system.proper_state
    )

    result = CauseEffectStructure(
        sia=analysis,
        distinctions=resolved_distinctions,
        relations=compute_relations(resolved_distinctions),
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
