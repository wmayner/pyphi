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

import math
import warnings
from collections.abc import Iterable
from collections.abc import Sequence
from contextlib import AbstractContextManager
from contextvars import ContextVar
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from typing import Any

from pyphi import conf
from pyphi import connectivity
from pyphi import measures
from pyphi import numerics
from pyphi import resolve_ties
from pyphi import utils
from pyphi import validate
from pyphi._composition_evidence import StatePair
from pyphi._composition_evidence import StateTieEvidence
from pyphi._selection import ReplaySpec
from pyphi._selection import StrideSummaryFold
from pyphi._selection import iit4_system_partition_fold
from pyphi.automorphism import canonical_state_pair
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf.snapshot import ConfigSnapshot
from pyphi.core import repertoire_algebra as repertoire
from pyphi.direction import Direction
from pyphi.display import FULL
from pyphi.display import PROVENANCE
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.formalism import _distinctions
from pyphi.formalism._reuse import check_relations
from pyphi.formalism._reuse import prepare_system_state
from pyphi.formalism.queries import _never_shortcircuit
from pyphi.labels import UnitLabels
from pyphi.measures.distribution import DistanceResult
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.distribution import resolve_system_measure
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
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
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import RunnerUp
from pyphi.models.explanation import binding_direction_finding
from pyphi.models.explanation import phi_for_display
from pyphi.models.explanation import reasons_section
from pyphi.models.explanation import requirement_binding_finding
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.models.explanation import sia_runner_up_key
from pyphi.models.explanation import sia_runner_up_strategy
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import _cut_grid
from pyphi.models.partitions import concise_partition
from pyphi.models.ria import RepertoireIrreducibilityAnalysis
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification
from pyphi.parallel import false as _false
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.partition import system_partition_types
from pyphi.partition import system_partitions
from pyphi.provenance import HasProvenance
from pyphi.provenance import Provenance
from pyphi.provenance import _recorded_precision
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relations
from pyphi.relations import relations as compute_relations
from pyphi.serializable import Serializable
from pyphi.system import System

from . import _partition_scores
from . import _system_mip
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


def _requires_factored_specification(n_units: int, n_states: int) -> bool:
    """Whether a system has too many units or states for dense repertoires."""
    return (
        n_units > repertoire._MAX_REPERTOIRE_SUBSTRATE_SIZE
        or n_states > repertoire._MAX_FORWARD_ARRAY_ENTRIES
    )


_BOTH_DIRECTIONS = Direction.both()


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
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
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
    directions = _resolve_directions(directions)
    alphabet_sizes = system.substrate.factored_tpm.alphabet_sizes
    n_states = math.prod(int(alphabet_sizes[u]) for u in system.unit_indices)
    if _requires_factored_specification(len(system.unit_indices), n_states):
        factored = _upper_bound_mip.factored_system_intrinsic_specification(
            system,
            specification_measure=specification_measure,
            directions=directions,
        )
        if factored is not None and factored[1]:
            return factored[0]
        raise ValueError(
            f"exact system-level specified state over {len(system.unit_indices)} "
            f"units ({n_states:,} states) is infeasible: it exceeds dense and "
            "bounded-treewidth elimination limits; pass congruent=False to "
            "pyphi.analyze(..., compute='distinctions', scope=..., congruent=False) "
            "or System(substrate, state).distinctions(scope=..., congruent=False) "
            "for unfiltered exact distinctions"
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
    return SystemStateSpecification(
        cause=ii.get(Direction.CAUSE),
        effect=ii.get(Direction.EFFECT),
    )


def diagnostic_system_state(
    system: System,
    *,
    specification_measure: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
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
        the units, within the limits stated there.
    """
    resolution_state = system_intrinsic_specification(
        system, specification_measure=specification_measure
    )
    causes = {c.state: c for c in _spec_candidates(resolution_state.cause)}
    effects = {e.state: e for e in _spec_candidates(resolution_state.effect)}
    if len(causes) > 1 or len(effects) > 1:
        cause, _ = canonical_state_pair(system, [(c, None) for c in causes])
        _, effect = canonical_state_pair(system, [(cause, e) for e in effects])
        resolution_state = _build_untied_system_state(causes[cause], effects[effect])
    return resolution_state


##############################################################################
# Integration
##############################################################################


def _optional_float(x: Any) -> float | None:
    """``float(x)``, passing ``None`` through."""
    return float(x) if x is not None else None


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
        The labels of the units.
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
    state_tie : StateTieEvidence or None
        How a tie in φₛ among tied specified states was resolved, if there was
        one.
    specified_state_certified : bool or None
        Whether the specified state of a very large system is proved to be the
        unique maximum.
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
    which can depend on the order of the units. Set ``shortcircuit_sia=False`` to
    compare all the partitions. The analysis then has the one with the lowest
    signed normalized φ, and ``signed_phi`` does not depend on the order of the
    units. See :ref:`tie-early-stop`.

    The constructor takes signed values as ``phi`` and ``normalized_phi``. It
    keeps them as ``signed_phi`` and ``signed_normalized_phi``, and sets ``phi``
    and ``normalized_phi`` to their positive parts.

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
    partition: DirectedBipartition | DirectedBipartition | NullCut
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
    state_tie: StateTieEvidence | None = None
    specified_state_certified: bool | None = None
    """Whether the specified state of a very large system is proved to be the
    unique state of greatest intrinsic specification.

    It is recorded when the states are too many to compare one by one and are
    searched by variable elimination. ``False`` means that states tie or that the
    search reached its limit first. ``None`` means that nothing was recorded, as
    for a search that compares every state and for results saved without this
    field.
    """
    partition_score: float | None = None
    """Normalized φ over the partition, before the intrinsic-information requirement.

    For the reported specified states, the score of any valid partition is an
    upper bound on the smallest score, even when the search was not exhaustive
    (``mip_search="UPPER_BOUND"``). The same is not true of ``phi`` and
    ``normalized_phi``, which can be lower than at the true minimum partition.
    ``None`` for a null analysis and for results saved without this field.
    """
    pre_specificity_phi: float | None = None
    """The φₛ of a system whose specified state is not unique.

    It is set when tied specified states have the same positive φₛ and the same
    Φ, but structures that are not isomorphic. That violates the information
    postulate, so ``phi`` is 0 and ``reasons`` holds
    ``NullResultReason.NONUNIQUE_SYSTEM_STATE``. This field keeps the common φₛ of
    the tied states, which distinguishes such a system from one with no
    integrated information. ``None`` otherwise, and for results saved without
    this field.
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
        instead the analyses of those states that have the same φₛ.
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

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        if not isinstance(other, SystemIrreducibilityAnalysis):
            return NotImplemented
        if self.partition != other.partition:
            return False
        if self.cause != other.cause:
            return False
        if self.effect != other.effect:
            return False
        if self.system_state != other.system_state:
            return False
        if self.current_state != other.current_state:
            return False
        if self.unit_indices != other.unit_indices:
            return False
        if not numerics.same(self.phi, other.phi):
            return False
        if not numerics.same(self.normalized_phi, other.normalized_phi):
            return False
        if not numerics.same(self.signed_phi, other.signed_phi):
            return False
        if not numerics.same(self.signed_normalized_phi, other.signed_normalized_phi):
            return False
        return _intrinsic_differentiation_eq(
            self.intrinsic_differentiation, other.intrinsic_differentiation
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
        return hash(
            (
                self.partition,
                self.system_state,
                self.current_state,
                self.unit_indices,
            )
        )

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
        from pyphi.models.quality import system_quality

        record = {
            "phi": float(self.phi),
            "normalized_phi": float(self.normalized_phi),
            "signed_phi": _optional_float(self.signed_phi),
            "signed_normalized_phi": _optional_float(self.signed_normalized_phi),
            "pre_specificity_phi": _optional_float(self.pre_specificity_phi),
            "is_irreducible": bool(self),
            "intrinsic_information": _optional_float(self.intrinsic_information),
            "integrated_fraction": _optional_float(self.integrated_fraction),
            "subset": None
            if self.unit_indices is None
            else tuple(int(i) for i in self.unit_indices),
            "current_state": self.current_state,
            "partition": concise_partition(self.partition)
            if self.partition is not None
            else None,
            "partition_margin": _optional_float(self.partition_margin),
            "effectively_tied": self.effectively_tied,
        }
        for direction in Direction.both():
            side = self[direction]
            state = None if self.system_state is None else self.system_state[direction]
            name = direction.name.lower()
            record |= {
                f"{name}_phi": None
                if side is None
                else float(side.phi if side.signed_phi is None else side.signed_phi),
                f"{name}_state": None
                if state is None
                else tuple(int(x) for x in state.state),
                f"{name}_state_margin": _optional_float(self.state_margins[direction]),
                f"{name}_intrinsic_specification": self.intrinsic_specification[
                    direction
                ],
                f"{name}_intrinsic_differentiation": _optional_float(
                    (self.intrinsic_differentiation or {}).get(direction)
                ),
            }
        record["binding"] = self._binding(record["cause_phi"], record["effect_phi"])
        return {**record, **system_quality(self)}

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        idiff = self.intrinsic_differentiation
        state = self.system_state
        top_rows = [
            Row("φ_s", phi_for_display(self.phi)),
            Row("Normalized φ_s", phi_for_display(self.normalized_phi)),
            Row("System", self._system_label()),
            Row("Current state", self.current_state),
        ]
        if self.pre_specificity_phi is not None:
            top_rows.insert(1, Row("Pre-specificity φ_s", self.pre_specificity_phi))
        sections = [Section(rows=tuple(top_rows))]
        if state is not None and state.cause is not None:
            cause_rows = [
                Row("Specified state", state.cause.state),
                Row("Intrinsic specification", state.cause.intrinsic_specification),
                Row(
                    "Intrinsic differentiation",
                    idiff[Direction.CAUSE] if idiff else None,
                ),
            ]
            if verbosity >= FULL and state.cause.state_margin is not None:
                cause_rows.append(Row("State margin", state.cause.state_margin))
            sections.append(Section(label="Cause", tone="cause", rows=tuple(cause_rows)))
        if state is not None and state.effect is not None:
            effect_rows = [
                Row("Specified state", state.effect.state),
                Row("Intrinsic specification", state.effect.intrinsic_specification),
                Row(
                    "Intrinsic differentiation",
                    idiff[Direction.EFFECT] if idiff else None,
                ),
            ]
            if verbosity >= FULL and state.effect.state_margin is not None:
                effect_rows.append(Row("State margin", state.effect.state_margin))
            sections.append(
                Section(label="Effect", tone="effect", rows=tuple(effect_rows))
            )
        mip_rows = []
        mip_body: tuple[Any, ...] = ()
        if self._is_upper_bound_search():
            mip_rows.append(Row("Search", self._upper_bound_search_label()))
            if self.partition_score is not None:
                mip_rows.append(
                    Row(
                        "Normalized φ before the ii(s) requirement",
                        self.partition_score,
                    )
                )
        if self.partition is not None:
            mip_rows.append(Row("Partition", concise_partition(self.partition)))
            if self.partition.num_connections_cut():
                mip_body = (_cut_grid(self.partition),)
        # A tie can share the MIP's partition and differ only in a specified
        # state, so partitions and states are counted separately.
        tied_partitions: list[Any] = []
        for tie in self.ties:
            if not any(tie.partition == p for p in tied_partitions):
                tied_partitions.append(tie.partition)
        mip_rows.append(Row("Tied MIPs", len(tied_partitions) - 1))
        tied_states = sum(tie.partition == self.partition for tie in self.ties) - 1
        if tied_states:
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
        if self.reasons:
            sections.append(reasons_section(self.reasons))
        if verbosity >= PROVENANCE and self.provenance is not None:
            from pyphi.display.provenance import provenance_section

            sections.append(provenance_section(self.provenance))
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
        if self._is_upper_bound_search():
            findings.append(
                Finding(
                    kind="mip_search",
                    label="MIP search",
                    value=self._upper_bound_search_finding(),
                )
            )
        direction_finding = self._binding_direction()
        if direction_finding is not None:
            findings.append(direction_finding)
        if self._applies_requirement():
            finding = requirement_binding_finding(
                self.phi,
                self.intrinsic_information,
                self.intrinsic_specification,
                self.intrinsic_differentiation or {},
                precision=_recorded_precision(self),
            )
            if finding is not None:
                findings.append(finding)
        return tuple(findings)

    def _is_upper_bound_search(self) -> bool:
        """Whether ``mip_search="UPPER_BOUND"`` was in effect, so that the partition
        search was not exhaustive.
        """
        return (
            self.config is not None
            and self.config.formalism.iit.mip_search == "UPPER_BOUND"
        )

    def _upper_bound_search_label(self) -> str:
        cert = self.specified_state_certified
        if cert is True:
            return "UPPER_BOUND (heuristic MIP; certified exact s*)"
        if cert is False:
            return "UPPER_BOUND (heuristic MIP & s*)"
        return "UPPER_BOUND (heuristic)"

    def _upper_bound_search_finding(self) -> str:
        if self.partition_score is None:
            return self._upper_bound_search_label()
        state = {
            True: "factored s* certified exact",
            False: "heuristic specified state s*",
            None: "no factored certificate recorded",
        }[self.specified_state_certified]
        values = "φₛ and normalized φₛ" if self._applies_requirement() else "φₛ"
        return (
            f"UPPER_BOUND ({state}). For the reported s*, the smallest normalized φ "
            "of any partition, before the ii(s) requirement, is at most "
            f"{self.partition_score:.8g}. The exact {values} can be larger or smaller "
            "than reported."
        )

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
            delta_phi=common["delta_phi"],
            mip_changed=common["mip_changed"],
            binding_direction_changed=self._binding_direction_changed(other),
            changes=_system_state_changes(self, other),
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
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
        from pyphi.models import NullCut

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
    sizes = system.substrate.factored_tpm.alphabet_sizes
    if all(size == 2 for size in sizes):
        return None
    return tuple(int(size) for size in sizes)


def normalization_factor(
    partition: DirectedBipartition | EdgeCut | NullCut,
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


def _integration_value_for_state(
    direction: Direction,
    system: System,
    cut_system: System,
    partition: DirectedBipartition,
    specified: StateSpecification,
    repertoire_distance: (
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
) -> RepertoireIrreducibilityAnalysis:
    """Return φ_c or φ_e over a partition for one specified state."""
    mechanism = purview = system.unit_indices
    if satisfies_composite_measure(repertoire_distance):
        if (
            len(system.substrate.factored_tpm.alphabet_sizes)
            > repertoire._MAX_REPERTOIRE_SUBSTRATE_SIZE
        ):
            partitioned_repertoire = repertoire.forward_probability(
                cut_system,
                direction,
                mechanism,
                purview,
                specified.state,
            )
        else:
            partitioned_repertoire = cut_system.forward_repertoire(
                direction,
                mechanism,
                purview,
                specified.state,
            ).squeeze()[specified.state]
    else:
        partitioned_repertoire = cut_system.repertoire(
            direction, system.unit_indices, system.unit_indices
        )
    from pyphi.formalism.queries import evaluate_partition

    return evaluate_partition(
        system,
        direction,
        system.unit_indices,
        system.unit_indices,
        partition,
        partitioned_repertoire=partitioned_repertoire,
        mechanism_measure=repertoire_distance,
        state=specified,
        system_partition=True,
    )


def integration_value(
    direction: Direction,
    system: System,
    partition: DirectedBipartition,
    system_state: SystemStateSpecification,
    *,
    system_measure: CompositeMeasure,
    cut_system: System | None = None,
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

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        Its ``phi`` is φ_c or φ_e.
    """
    if cut_system is None:
        cut_system = system.apply_partition(partition)
    specified = system_state.require(direction)
    return _integration_value_for_state(
        direction,
        system,
        cut_system,
        partition,
        specified,
        system_measure,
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
    mechanism = purview = system.unit_indices

    if (
        len(system.substrate.factored_tpm.alphabet_sizes)
        > repertoire._MAX_REPERTOIRE_SUBSTRATE_SIZE
    ):
        if direction == Direction.CAUSE:
            unpartitioned_repertoire = repertoire.compact_cause_repertoire_bundle(
                system, mechanism, purview
            )[1]
        else:
            unpartitioned_repertoire = repertoire.compact_effect_repertoire(
                system, mechanism, purview
            )
    else:
        unpartitioned_repertoire = repertoire.forward_repertoire(
            system,
            direction,
            mechanism,
            purview,
        )
        if direction == Direction.CAUSE:
            # Eq. 11 uses the posterior even when the forward product
            # cannot be represented at its original scale.
            total = unpartitioned_repertoire.sum()
            unpartitioned_repertoire = (
                unpartitioned_repertoire / total
                if total >= repertoire._SMALLEST_NORMAL * unpartitioned_repertoire.size
                else repertoire.cause_repertoire(system, mechanism, purview)
            )

    return measures.distribution.intrinsic_differentiation(
        unpartitioned_repertoire,
        state=tuple(specified_state),
    )


def evaluate_partition(
    partition: DirectedBipartition,
    system: System,
    system_state: SystemStateSpecification,
    *,
    system_measure: CompositeMeasure,
    directions: Iterable[Direction] | None = None,
    intrinsic_differentiation: dict | None = None,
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


def _has_no_cause_or_effect(system_state):
    """Return the reasons, if any, that a system specifies no cause or effect.

    Parameters
    ----------
    system_state : SystemStateSpecification
        The specified cause and effect states, each with its ties.

    Returns
    -------
    list[NullResultReason]
        ``NO_CAUSE`` and/or ``NO_EFFECT`` for each direction in which no
        specified state has positive intrinsic specification; empty when
        both directions specify something.

    Notes
    -----
    All the tied states are tested. If any of them has positive intrinsic
    specification, even below the comparison tolerance, the partition search must
    run.
    """
    reasons = []
    for direction, reason in zip(
        Direction.both(),
        [NullResultReason.NO_CAUSE, NullResultReason.NO_EFFECT],
        strict=True,
    ):
        candidates = _spec_candidates(system_state[direction])
        if candidates and not any(
            numerics.strictly_positive(candidate.intrinsic_specification)
            for candidate in candidates
        ):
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


def _degenerate_sia_reason(system: System) -> NullResultReason | None:
    """Return why φₛ is zero whatever the partitions, or ``None`` if they must be
    searched.
    """
    if not system:
        return NullResultReason.NO_SYSTEM
    if not connectivity.is_strong(system.cm, system.unit_indices):
        return NullResultReason.NO_STRONG_CONNECTIVITY
    # Single macro elements have nontrivial bipartitions over their micro elements.
    if len(system.partition_indices) == 1:
        if not system.cm[system.unit_indices][system.unit_indices]:
            return NullResultReason.MONAD_WITH_NO_SELFLOOP
        if not config.formalism.iit.single_micro_units_with_selfloops_have_phi:
            return NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI
    return None


def _try_factored_upper_bound_sia(
    system: System,
    *,
    scheme_partitions: bool,
    partition_scheme: str,
    system_measure: CompositeMeasure,
    specification_measure: Any,
    directions: tuple[Direction, ...],
    system_state: SystemStateSpecification | None,
) -> SystemIrreducibilityAnalysis | None:
    """Analyze a system with too many states to enumerate, or return ``None``.

    Applies with ``mip_search="UPPER_BOUND"``, the partitions of the scheme and no
    given specified state. The specified state is found by variable elimination and
    the partition by a search that is not exhaustive (see
    :mod:`~pyphi.formalism.iit4._upper_bound_mip`).
    """
    if (
        config.formalism.iit.mip_search != "UPPER_BOUND"
        or not scheme_partitions
        or system_state is not None
    ):
        return None
    sizes = system.substrate.factored_tpm.alphabet_sizes
    n_states = math.prod(int(sizes[u]) for u in system.unit_indices)
    if n_states <= _upper_bound_mip.DENSE_STATE_LIMIT:
        return None
    if not _upper_bound_mip.factored_sia_applicable(
        system, partition_scheme, system_measure, specification_measure, directions
    ):
        return None
    apply_cap = getattr(
        system_measure, "applies_intrinsic_information_requirement", False
    )
    result = _upper_bound_mip.factored_sia(
        system,
        system_measure=system_measure,
        specification_measure=specification_measure,
        directions=directions,
    )
    if result is not None:
        if apply_cap and not isinstance(result, NullSystemIrreducibilityAnalysis):
            result = _apply_ii_cap(result, _alphabet_sizes_unless_binary(system))
        if config.infrastructure.clear_system_caches_after_computing_sia:
            system.clear_caches()
        if config.infrastructure.validate_phi_bounds:
            _check_system_phi_bounds(system, result, requirement_applied=apply_cap)
    return result


def _make_fast_mip_finder(
    system: System,
    *,
    scheme_partitions: bool,
    partition_scheme: str,
    system_measure: CompositeMeasure,
    directions: tuple[Direction, ...],
):
    """Return a function that finds the minimum partition for one pair of specified
    states without evaluating every partition, or ``None`` if no such method applies.

    With ``mip_search="UPPER_BOUND"`` it is the search of
    :mod:`~pyphi.formalism.iit4._upper_bound_mip`, which is not exhaustive.
    Otherwise it is the exact search of :mod:`~pyphi.formalism.iit4._system_mip`.
    The function returns ``None`` when it cannot give an answer.
    """
    if not scheme_partitions:
        return None
    if config.formalism.iit.mip_search == "UPPER_BOUND":
        if not _upper_bound_mip.system_applicable(
            system, partition_scheme, system_measure, directions
        ):
            return None

        def _upper_bound(
            pair_state: SystemStateSpecification,
        ) -> SystemIrreducibilityAnalysis | None:
            specified_states = {
                d: tuple(spec.state)
                for d in directions
                if (spec := pair_state[d]) is not None
            }
            if not specified_states:
                return None
            winner_part: Any = _upper_bound_mip.find_system_mip(system, specified_states)
            return evaluate_partition(
                winner_part,
                system,
                pair_state,
                system_measure=system_measure,
                directions=directions,
                capture_provenance=True,
            )

        return _upper_bound

    if not _system_mip.applicable(system, partition_scheme, system_measure, directions):
        return None

    def _from_tables(
        pair_state: SystemStateSpecification,
    ) -> SystemIrreducibilityAnalysis | None:
        return _find_mip_from_tables(
            system=system,
            system_state=pair_state,
            system_measure=system_measure,
            directions=directions,
        )

    return _from_tables


type _SpecificationMeasure = (
    DistributionMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | CompositeMeasure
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
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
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
        evaluated one at a time.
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
    ~pyphi.conf.ConfigurationError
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
    from pyphi.formalism._reuse import record_search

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


def _search_sia(  # noqa: C901
    system: System,
    *,
    system_measure: CompositeMeasure,
    specification_measure: _SpecificationMeasure,
    directions: Iterable[Direction] | None = None,
    partition_scheme: str | None = None,
    partitions: Iterable | None = None,
    system_state: SystemStateSpecification | None = None,
    **kwargs,
) -> SystemIrreducibilityAnalysis:
    """Find the minimum partition of a system with the method that applies.

    In order:

    1. If φₛ is zero whatever the partitions, a null analysis.
    2. With ``mip_search="UPPER_BOUND"`` and too many states to enumerate, the
       methods of :mod:`~pyphi.formalism.iit4._upper_bound_mip`.
    3. Otherwise, for each pair of tied specified states, the search returned by
       :func:`_make_fast_mip_finder`. If there is none, or it gives no answer, every
       partition is evaluated (:func:`_find_mip_for_fixed_state`).

    The intrinsic-information requirement is applied to the minimum partition of
    each pair, and :func:`_resolve_pair_sias` then selects a pair.
    """
    partition_scheme = fallback(
        partition_scheme, config.formalism.iit.system_partition_scheme
    )
    assert partition_scheme is not None, "system_partition_scheme config must be set"

    directions = _resolve_directions(directions)
    if system_state is not None:
        system_state = prepare_system_state(system, system_state, directions)

    # Check for degenerate cases
    # =========================================================================
    # Phi is necessarily zero if the system is:
    #   - not strongly connected;
    #   - empty;
    #   - an elementary micro mechanism (i.e. no nontrivial bipartitions).
    # So in those cases we immediately return a null SIA.
    def _null_sia(**kwargs):
        return NullSystemIrreducibilityAnalysis(
            system_state=system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            **kwargs,
        )

    degenerate_reason = _degenerate_sia_reason(system)
    if degenerate_reason is not None:
        return _null_sia(reasons=[degenerate_reason])
    # =========================================================================

    scheme_partitions = partitions is None
    factored_result = _try_factored_upper_bound_sia(
        system,
        scheme_partitions=scheme_partitions,
        partition_scheme=partition_scheme,
        system_measure=system_measure,
        specification_measure=specification_measure,
        directions=directions,
        system_state=system_state,
    )
    if factored_result is not None:
        return factored_result

    # A supplied state still needs the sparse cut evaluator. Keep it in the
    # ordinary per-pair cascade below so ties and the Eq. 23 cap apply.
    factored_replay = False
    if (
        system_state is not None
        and scheme_partitions
        and config.formalism.iit.mip_search == "UPPER_BOUND"
    ):
        sizes = system.substrate.factored_tpm.alphabet_sizes
        n_states = math.prod(int(sizes[u]) for u in system.unit_indices)
        factored_replay = (
            n_states > _upper_bound_mip.DENSE_STATE_LIMIT
            and _upper_bound_mip.system_applicable(
                system, partition_scheme, system_measure, directions
            )
        )
    if (
        not factored_replay
        and len(system.unit_indices) > repertoire._MAX_REPERTOIRE_SUBSTRATE_SIZE
    ):
        repertoire._raise_repertoire_ndim_error(len(system.unit_indices))

    partition_filter = None
    partition_total: int | None = None
    if partitions is None and not factored_replay:
        # Edge-cut schemes can yield cuts that leave the system strongly
        # connected; Eqs. 14-16 require the MIP search to consider only
        # disconnecting partitions.
        if getattr(
            system_partition_types[partition_scheme],
            "may_yield_non_disconnecting_cuts",
            False,
        ):

            def is_disconnecting_partition(partition):
                # Special case for length 1 systems so complete partition is included
                return (
                    not connectivity.is_strong(
                        system.apply_partition(partition).proper_cm
                    )
                ) or len(system) == 1

            partition_filter = is_disconnecting_partition
        elif (
            partition_scheme == "DIRECTED_SET_PARTITION"
            and system_partition_types[partition_scheme]
            is _system_mip.directed_set_partitions
        ):
            partition_total = _system_mip._directed_set_partition_count(
                len(system),
                bool(config.formalism.iit.system_partition_include_total),
            )
    elif isinstance(partitions, Sequence):
        partition_total = len(partitions)

    if system_state is None:
        system_state = system_intrinsic_specification(
            system,
            specification_measure=specification_measure,
            directions=directions,
        )

    if config.formalism.iit.shortcircuit_sia:
        shortcircuit_reasons = _has_no_cause_or_effect(system_state)
        if shortcircuit_reasons:
            return _null_sia(reasons=shortcircuit_reasons)

    default_sia = _null_sia(reasons=[NullResultReason.NO_VALID_PARTITIONS])
    parallel_kwargs = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_partition_evaluation), **kwargs
    )

    # A direction with no specified state (not requested, or null) contributes
    # a single ``None`` candidate so the cascade's Cartesian product ranges
    # over the other direction's ties alone.
    cause_specs = _spec_candidates(system_state.cause) or (None,)
    effect_specs = _spec_candidates(system_state.effect) or (None,)
    multiple_state_pairs = len(cause_specs) > 1 or len(effect_specs) > 1

    # Per Albantakis et al. 2023 S1: when cause/effect specified states
    # tie at maximal intrinsic specification, the canonical winner is the
    # joint ``(cause_spec, effect_spec)`` pair whose system phi
    # ``φ_s = min(φ_c, φ_e)`` is greatest. Scheme partitions are streamed
    # lazily per state pair without materializing them; a caller-supplied
    # one-shot iterator is materialized only if multiple state pairs need to
    # replay it.
    fast_finder = _make_fast_mip_finder(
        system,
        scheme_partitions=scheme_partitions,
        partition_scheme=partition_scheme,
        system_measure=system_measure,
        directions=directions,
    )
    # Construct the first lazy scheme partition generator upfront (zero cuts
    # evaluated until iterated) so callers and tests observing scheme dispatch
    # see it without ever materializing the sequence.
    initial_scheme_stream: Iterable | None = (
        system_partitions(
            system.unit_indices,
            unit_labels=system.unit_labels,
            partition_scheme=partition_scheme,
            filter_func=partition_filter,
        )
        if scheme_partitions
        else None
    )
    supplied_partitions: Any = partitions

    def _iter_fallback_partitions() -> Iterable:
        nonlocal initial_scheme_stream, supplied_partitions, partition_total
        if scheme_partitions:
            if initial_scheme_stream is not None:
                stream = initial_scheme_stream
                initial_scheme_stream = None
                return stream
            return system_partitions(
                system.unit_indices,
                unit_labels=system.unit_labels,
                partition_scheme=partition_scheme,
                filter_func=partition_filter,
            )
        if multiple_state_pairs and not isinstance(supplied_partitions, Sequence):
            supplied_partitions = tuple(supplied_partitions)
            partition_total = len(supplied_partitions)
        return supplied_partitions

    def find_mip(pair_state: SystemStateSpecification) -> SystemIrreducibilityAnalysis:
        if factored_replay:
            return _upper_bound_mip.factored_mip_at_state(system, pair_state, directions)
        if fast_finder is not None:
            found = fast_finder(pair_state)
            if found is not None:
                return found
        _system_mip.charge_general_fallback(len(system))
        return _find_mip_for_fixed_state(
            system=system,
            system_state=pair_state,
            partitions=_iter_fallback_partitions(),
            system_measure=system_measure,
            directions=directions,
            parallel_kwargs=parallel_kwargs,
            default_sia=default_sia,
            total_partitions=partition_total,
        )

    # Eq. 23 (2026): the requirement is applied to each SIA as soon as its
    # MIP is chosen — the MIP itself is selected on normalized φ without
    # the requirement (Eqs. 21-22), but everything downstream (the
    # per-state cascade, the tie set, the reported φ_s) sees the value
    # under the requirement, since that is φ_s by definition. Each tied
    # specified-state pair carries its own ii(s) (i_diff depends on the
    # specified state).
    apply_cap = getattr(
        system_measure, "applies_intrinsic_information_requirement", False
    )

    if len(cause_specs) <= 1 and len(effect_specs) <= 1:
        mip_sia = find_mip(system_state)
        if apply_cap:
            mip_sia = _apply_ii_cap(mip_sia, _alphabet_sizes_unless_binary(system))
    else:
        from pyphi import _work

        _work.charge("specified-state pairs", len(cause_specs) * len(effect_specs))
        per_pair_sias: dict[tuple, SystemIrreducibilityAnalysis] = {}
        for c in cause_specs:
            for e in effect_specs:
                forced_state = _build_untied_system_state(c, e)
                key = (
                    c.state if c is not None else None,
                    e.state if e is not None else None,
                )
                pair_sia = find_mip(forced_state)
                if apply_cap:
                    pair_sia = _apply_ii_cap(
                        pair_sia, _alphabet_sizes_unless_binary(system)
                    )
                per_pair_sias[key] = pair_sia

        mip_sia = _resolve_pair_sias(system, per_pair_sias, system_state)

    if config.infrastructure.clear_system_caches_after_computing_sia:
        system.clear_caches()

    if config.infrastructure.validate_phi_bounds:
        _check_system_phi_bounds(system, mip_sia, requirement_applied=apply_cap)

    return mip_sia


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
    from pyphi.formalism.iit4 import bounds

    label = f"SIA phi_s (nodes={tuple(system.unit_indices)})"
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
    are not isomorphic gives a null analysis. The result records the tied states,
    and its ``ties`` become the analyses of the tied pairs, in place of any tied
    partitions. A single search and a campaign that divides the partitions both use
    this function, so they select the same pair.
    """
    # Apply the per-state max-min cascade at the Integration level.
    # The Composition step of the cascade requires a ``big_phi`` value
    # on each per-pair SIA (CES Φ), which the SIA does not carry; the
    # Integration budget keeps that key out of the resolver's read
    # path.
    ctx = resolve_ties.ResolutionContext(max_escalation_level="Integration")
    outcome = resolve_ties.resolve_state_tie(per_pair_sias, context=ctx)
    chosen_key = outcome.resolved
    # If φₛ alone decides, nothing is tied. The outcome then lists every pair
    # that was compared.
    tied_keys: list = [] if chosen_key is not None else list(outcome.tied_set)
    alternatives: tuple[StatePair, ...] = tuple(tied_keys)
    information_violation = False
    winners: list = []
    if chosen_key is None:
        assert tied_keys, "cascade outcome has neither winner nor ties"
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
        # A sparse replay can finish at Integration. The next steps still
        # require the full structure or a canonicalized joint TPM.
        if composition or len(system.unit_indices) == system.substrate.tpm.n_units:
            sizes = system.substrate.factored_tpm.alphabet_sizes
            n_states = math.prod(int(sizes[u]) for u in system.unit_indices)
            if _requires_factored_specification(len(system.unit_indices), n_states):
                raise ValueError(
                    "resolving tied specified states beyond system integration "
                    "is infeasible above the dense repertoire limit"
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
    if information_violation:
        # numerics: exact — symmetric summary across the Φ-maximal tied readings.
        tied_phi = max(float(per_pair_sias[key].phi) for key in winners)
        return NullSystemIrreducibilityAnalysis(
            system_state=system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            reasons=[NullResultReason.NONUNIQUE_SYSTEM_STATE],
            pre_specificity_phi=tied_phi,
            state_tie=StateTieEvidence(alternatives, tuple(winners), "nonunique", None),
        )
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

    _restore_tie_metadata(
        mip_sia,
        original_cause=system_state.cause,
        original_effect=system_state.effect,
    )
    # Only readings genuinely tied with the winner at φ_s are ties; the
    # other evaluated specified-state readings lost the cascade outright.
    # numerics: tolerant — same equality the cascade's argmax uses.
    mip_sia.set_ties(
        tuple(
            pair_sia
            for pair_sia in per_pair_sias.values()
            if bool(pair_sia) == bool(mip_sia)
            and numerics.eq(float(pair_sia.phi), float(mip_sia.phi))
        )
    )
    return mip_sia


def sia_stride_search(
    system: System,
    partitions: Iterable,
    directions: Iterable[Direction] | None = None,
    *,
    return_candidates: bool = False,
    stride_summary_spec: dict[str, Any] | None = None,
) -> tuple[str, Any]:
    """Find the minimum partition of a system within one share of its partitions.

    A campaign divides the partitions of a system into shares. Each task calls this
    function on one share, and :func:`merge_pair_minima` combines the results. The
    intrinsic-information requirement is not applied here, because the minimum
    partition is chosen without it (Mayner et al. 2026, Eqs. 21-22) and is only
    known after the merge.

    Parameters
    ----------
    system : System
        The system in its current state.
    partitions : Iterable
        The partitions in this share.
    directions : Iterable[Direction], optional
        The directions to evaluate. Defaults to both.
    return_candidates : bool, optional
        Also return the analysis of every partition evaluated.
    stride_summary_spec : dict, optional
        The position of this share among all the partitions. When given, a summary
        of the search, which the merge needs to find ties and margins across
        shares, is also returned.

    Returns
    -------
    tuple[str, Any]
        ``("short_circuit", sia)`` when φₛ is zero without evaluating a partition.
        Otherwise ``("pairs", entries)``, with one entry for each pair of tied
        specified states: ``((cause_state, effect_state), sia)``, followed by the
        candidates or the summary if requested. Every share has the same pairs,
        since they do not depend on the partitions.
    """
    iit = config.formalism.iit
    system_measure = resolve_system_measure(iit.system_phi_measure)
    specification_measure = resolve_mechanism_measure(iit.specification_measure)

    system_state = None

    def _null(**kwargs: Any) -> NullSystemIrreducibilityAnalysis:
        return NullSystemIrreducibilityAnalysis(
            system_state=system_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            **kwargs,
        )

    # Degenerate-case guards, mirroring :func:`sia`.
    if not system:
        return ("short_circuit", _null(reasons=[NullResultReason.NO_SYSTEM]))
    if not connectivity.is_strong(system.cm, system.unit_indices):
        return (
            "short_circuit",
            _null(reasons=[NullResultReason.NO_STRONG_CONNECTIVITY]),
        )
    if len(system.partition_indices) == 1:
        if not system.cm[system.unit_indices][system.unit_indices]:
            return (
                "short_circuit",
                _null(reasons=[NullResultReason.MONAD_WITH_NO_SELFLOOP]),
            )
        if not config.formalism.iit.single_micro_units_with_selfloops_have_phi:
            return (
                "short_circuit",
                _null(
                    reasons=[NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI]
                ),
            )
    directions = _resolve_directions(directions)
    system_state = system_intrinsic_specification(
        system,
        specification_measure=specification_measure,
        directions=directions,
    )
    if config.formalism.iit.shortcircuit_sia:
        shortcircuit_reasons = _has_no_cause_or_effect(system_state)
        if shortcircuit_reasons:
            return ("short_circuit", _null(reasons=shortcircuit_reasons))
    default_sia = _null(reasons=[NullResultReason.NO_VALID_PARTITIONS])
    parallel_kwargs = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_partition_evaluation)
    )
    if not isinstance(partitions, Sequence):
        partitions = list(partitions)
    pairs = []
    for c in _spec_candidates(system_state.cause) or (None,):
        for e in _spec_candidates(system_state.effect) or (None,):
            key = (
                c.state if c is not None else None,
                e.state if e is not None else None,
            )
            pair_stride_spec = None
            if stride_summary_spec is not None:
                pair_stride_spec = {
                    **stride_summary_spec,
                    "pair_key": (
                        None if key[0] is None else tuple(int(x) for x in key[0]),
                        None if key[1] is None else tuple(int(x) for x in key[1]),
                    ),
                }
            found = _find_mip_for_fixed_state(
                system=system,
                system_state=_build_untied_system_state(c, e),
                partitions=partitions,
                system_measure=system_measure,
                directions=directions,
                parallel_kwargs=parallel_kwargs,
                default_sia=default_sia,
                return_candidates=return_candidates,
                stride_summary_spec=pair_stride_spec,
            )
            if return_candidates or pair_stride_spec is not None:
                pair_sia, extra = found
                pairs.append((key, pair_sia, extra))
            else:
                pairs.append((key, found))
    return ("pairs", pairs)


def merge_pair_minima(
    system: System, merged_pairs: dict
) -> SystemIrreducibilityAnalysis:
    """Combine the minimum partitions found by the shares of a campaign.

    It applies the intrinsic-information requirement, if the active system measure
    has one, and selects among tied specified states, as :func:`sia` does.

    Parameters
    ----------
    system : System
        The system that was analyzed.
    merged_pairs : dict
        For each ``(cause_state, effect_state)`` pair of tied specified states, the
        analysis of its minimum partition over all the shares.

    Returns
    -------
    SystemIrreducibilityAnalysis
        The analysis of the system.
    """
    iit = config.formalism.iit
    system_measure = resolve_system_measure(iit.system_phi_measure)
    specification_measure = resolve_mechanism_measure(iit.specification_measure)
    apply_cap = getattr(
        system_measure, "applies_intrinsic_information_requirement", False
    )
    if apply_cap:
        alphabet_sizes = _alphabet_sizes_unless_binary(system)
        merged_pairs = {
            key: _apply_ii_cap(pair_sia, alphabet_sizes)
            for key, pair_sia in merged_pairs.items()
        }
    if len(merged_pairs) == 1:
        mip_sia = next(iter(merged_pairs.values()))
    else:
        system_state = system_intrinsic_specification(
            system, specification_measure=specification_measure
        )
        mip_sia = _resolve_pair_sias(system, merged_pairs, system_state)
    if config.infrastructure.validate_phi_bounds:
        _check_system_phi_bounds(system, mip_sia, requirement_applied=apply_cap)
    return mip_sia


def mechanism_state_pins(
    system: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple:
    """Return the states that a mechanism specifies over a purview, with ties.

    :func:`pyphi.formalism.queries.find_mip` finds a minimum partition for each of
    these states and selects the largest φ. They do not depend on the partitions, so
    every share of a campaign uses the same states.

    Parameters
    ----------
    system : System
        The system in its current state.
    direction : Direction
        The direction to evaluate.
    mechanism, purview : tuple[int, ...]
        The mechanism and the purview.

    Returns
    -------
    tuple[StateSpecification, ...]
        The states of greatest intrinsic specification.
    """
    specification_measure = resolve_mechanism_measure(
        config.formalism.iit.specification_measure
    )
    return system.intrinsic_specification(
        direction,
        mechanism,
        purview,
        specification_measure=specification_measure,
    ).ties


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

    The distinctions are computed once. For each state, the congruent ones are
    selected and their relations are summed in closed form.

    Returns ``(winners, violation)``: the members of ``tied_keys`` with the largest Φ,
    and whether their structures are not all isomorphic.
    """
    from pyphi import automorphism
    from pyphi.relations import AnalyticalRelations

    from . import _escalation

    unresolved_distinctions = _escalation.distinctions(system)
    structures: dict = {}
    from pyphi.combinatorics import comparable_scores
    from pyphi.condensation import composition_score

    scores = []
    for key in tied_keys:
        pair_sia = per_pair_sias[key]
        resolved = unresolved_distinctions.resolve_congruence(pair_sia.system_state)
        structure = CauseEffectStructure(
            sia=pair_sia,
            distinctions=resolved,
            relations=AnalyticalRelations(resolved),
        )
        structures[key] = structure
        scores.append(composition_score(structure))
    big_phis = dict(zip(tied_keys, comparable_scores(scores), strict=True))
    best = max(big_phis.values())
    # numerics: tolerant — Φ-tier membership is a selection.
    winners = [key for key in tied_keys if numerics.eq(big_phis[key], best)]
    if len(winners) == 1:
        return winners, False
    first = structures[winners[0]]
    extrinsic = all(
        automorphism.are_structures_isomorphic(first, structures[key])
        for key in winners[1:]
    )
    return winners, not extrinsic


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


def _find_mip_for_fixed_state(
    *,
    system: System,
    system_state: SystemStateSpecification,
    partitions: Iterable,
    system_measure: CompositeMeasure,
    directions: tuple[Direction, ...],
    parallel_kwargs: dict,
    default_sia: SystemIrreducibilityAnalysis,
    return_candidates: bool = False,
    total_partitions: int | None = None,
    stride_summary_spec: dict[str, Any] | None = None,
) -> Any:
    """Find the minimum partition for one pair of specified states by evaluating
    partitions one at a time.

    The candidates are compared as they are evaluated, so memory depends on the
    number of tied partitions and not on the number of partitions. The search stops
    at the first partition with zero φ when ``shortcircuit_sia`` is set. The result
    records its ties, runner-up and margin. With ``return_candidates`` or
    ``stride_summary_spec``, the evaluated analyses or a summary are also returned.
    """
    # ``intrinsic_differentiation`` depends only on (direction, system, the
    # direction's specified state), not the partition, so compute it once here
    # and pass it to every partition rather than rebuilding it in each
    # ``evaluate_partition`` call.
    precomputed_intrinsic_differentiation = {
        direction: intrinsic_differentiation_value(
            direction, system, system_state.require(direction).state
        )
        for direction in directions
    }
    eval_map_kwargs = {
        "system": system,
        "system_state": system_state,
        "system_measure": system_measure,
        "directions": directions,
        "intrinsic_differentiation": precomputed_intrinsic_differentiation,
        # Only the analyses that are kept record the configuration and
        # environment; see ``_attach_provenance``.
        "capture_provenance": False,
    }
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    measure = getattr(system_measure, "partition_measure", None) or system_measure
    replay_spec = (
        ReplaySpec(
            system=system,
            states={d: tuple(system_state.require(d).state) for d in directions},
        )
        if measure is generalized_intrinsic_difference
        else None
    )
    replay = replay_spec.build() if replay_spec is not None else None

    strategy = config.formalism.iit.sia_tie_resolution
    strategy_names = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    lex_key = None
    if "PARTITION_LEX" in strategy_names:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(
            system,
            state_pair=(
                None if system_state.cause is None else tuple(system_state.cause.state),
                None
                if system_state.effect is None
                else tuple(system_state.effect.state),
            ),
        )

    if return_candidates:
        if not isinstance(partitions, (list, tuple)):
            partitions = list(partitions)
        sias = map_reduce(
            evaluate_partition,
            partitions,
            map_kwargs=eval_map_kwargs,
            shortcircuit_func=(utils.is_falsy if shortcircuit else _never_shortcircuit),
            desc="Evaluating partitions",
            **parallel_kwargs,
        )
        candidates = list(sias) if sias is not None else []
        if not candidates:
            candidates = [default_sia]
        ties = tuple(
            resolve_ties.sias(candidates, partition_replay=replay, lex_key=lex_key)
        )
        mip_sia = ties[0]
        complete_sweep = len(candidates) == len(partitions)
        if complete_sweep:
            runner_up_key, key_is_normalized = sia_runner_up_key(
                config.formalism.iit.sia_tie_resolution
            )
            _set(
                mip_sia,
                "runner_up",
                _partition_scores.runner_up(
                    mip_sia, candidates, config.formalism.iit.sia_tie_resolution, replay
                )
                if replay
                else runner_up_from_candidates(
                    candidates,
                    runner_up_key(mip_sia),
                    key=runner_up_key,
                    normalized=key_is_normalized,
                ),
            )
        others = [candidate for candidate in candidates if candidate is not mip_sia]
        if others and complete_sweep:
            w = float(mip_sia.normalized_phi)
            # numerics: exact — reported margin, not a selection.
            min_other = min(float(c.normalized_phi) for c in others)
            gap = (
                0.0
                if _partition_scores.float_ties_minimum(min_other, w)
                else min_other - w
            )
            _set(
                mip_sia,
                "partition_margin",
                replay.margin(mip_sia, others) if replay else max(0.0, gap),
            )
        for tied_mip in ties:
            _attach_provenance(tied_mip)
            tied_mip.resolve_system_state()
            tied_mip.set_ties(ties)
        return mip_sia, candidates

    total = total_partitions
    if total is None and isinstance(partitions, Sequence):
        total = len(partitions)

    inner_fold = iit4_system_partition_fold(
        strategy=config.formalism.iit.sia_tie_resolution,
        replay=replay,
        replay_spec=replay_spec,
        default=default_sia,
        lex_key=lex_key,
    )
    fold_kwargs = {k: v for k, v in parallel_kwargs.items() if k != "ordered"}
    if stride_summary_spec is not None:
        stride_fold = StrideSummaryFold(
            inner_fold,
            global_indices=stride_summary_spec["indices"],
            stride=stride_summary_spec["stride"],
            partition_count=stride_summary_spec["partition_count"],
            strategy=config.formalism.iit.sia_tie_resolution,
            scheme=stride_summary_spec["scheme"],
            shortcircuit=shortcircuit,
            iit4=True,
            system_level=True,
            pair_key=stride_summary_spec.get("pair_key"),
        )
        selection, summary = map_fold(
            evaluate_partition,
            partitions,
            folder=stride_fold,
            map_kwargs=eval_map_kwargs,
            ordered=True,
            total=total,
            shortcircuit_func=utils.is_falsy if shortcircuit else _false,
            desc="Evaluating partitions",
            **fold_kwargs,
        )
    else:
        selection = map_fold(
            evaluate_partition,
            partitions,
            folder=inner_fold,
            map_kwargs=eval_map_kwargs,
            ordered=True,
            total=total,
            shortcircuit_func=utils.is_falsy if shortcircuit else _false,
            desc="Evaluating partitions",
            **fold_kwargs,
        )
        summary = None

    ties = selection.ties
    mip_sia = ties[0]
    if selection.complete and selection.evaluated > 0:
        _set(mip_sia, "runner_up", selection.runner_up)
    if selection.margin is not None:
        _set(mip_sia, "partition_margin", selection.margin)
    for tied_mip in ties:
        _attach_provenance(tied_mip)
        tied_mip.resolve_system_state()
        tied_mip.set_ties(ties)
    if stride_summary_spec is not None:
        return mip_sia, summary
    return mip_sia


def _find_mip_from_tables(
    *,
    system: System,
    system_state: SystemStateSpecification,
    system_measure: CompositeMeasure,
    directions: tuple[Direction, ...],
) -> SystemIrreducibilityAnalysis | None:
    """Find the minimum partition for one pair of specified states by the exact search
    of :mod:`~pyphi.formalism.iit4._system_mip`.

    That search selects the partitions. Each selected partition is then evaluated
    by :func:`evaluate_partition`, so the analysis and its ties hold the values that
    evaluating every partition would give.

    Returns
    -------
    SystemIrreducibilityAnalysis or None
        The analysis of the minimum partition. ``None`` if the search gives no
        answer, or if its φ over a selected partition differs from that of
        :func:`evaluate_partition`, which gives a warning. The caller then
        evaluates every partition.
    """
    selection = _system_mip.find_minimum_partition(
        system,
        {
            direction: tuple(system_state.require(direction).state)
            for direction in directions
        },
    )
    if selection is None:
        return None
    intrinsic_differentiation = {
        direction: intrinsic_differentiation_value(
            direction, system, system_state.require(direction).state
        )
        for direction in directions
    }
    evaluated: dict[int, SystemIrreducibilityAnalysis] = {}

    def evaluate(partition: Any) -> SystemIrreducibilityAnalysis:
        if id(partition) not in evaluated:
            evaluated[id(partition)] = evaluate_partition(
                partition,
                system,
                system_state,
                system_measure=system_measure,
                directions=directions,
                intrinsic_differentiation=intrinsic_differentiation,
                capture_provenance=False,
            )
        return evaluated[id(partition)]

    # If φₛ is zero, the partitions after the first are not evaluated.
    ties = tuple(resolve_ties.one_if_reducible(map(evaluate, selection.ties)))
    for tied, expected in zip(ties, selection.signed_phi, strict=False):
        assert tied.signed_phi is not None
        # numerics: exact — self-check of the tables at a fixed tolerance.
        if not math.isclose(
            float(tied.signed_phi), expected, rel_tol=1e-11, abs_tol=1e-11
        ):
            warnings.warn(
                "The factor tables give integrated information "
                f"{expected!r} over {tied.partition}, but evaluating the "
                f"partition gives {float(tied.signed_phi)!r}. Searching "
                "partitions one at a time instead; please report this.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None
    mip_sia = ties[0]
    if selection.complete:
        replay = selection.replay or _partition_scores.Replay(
            system, {d: tuple(system_state.require(d).state) for d in directions}
        )
        runner_up_key, key_is_normalized = sia_runner_up_key(
            config.formalism.iit.sia_tie_resolution
        )
        if selection.runner_up is not None:
            runner_up = evaluate(selection.runner_up)
            # Reuse the precomputed exact gap when the runner-up key is the
            # uncapped normalized score (under the 2026 cap, raw phi can be
            # capped independently of the GID replay).
            if key_is_normalized and selection.runner_up_gap is not None:
                gap = selection.runner_up_gap
            else:
                gap = replay.gap(
                    mip_sia,
                    runner_up,
                    sia_runner_up_strategy(config.formalism.iit.sia_tie_resolution),
                    float(runner_up_key(mip_sia)),
                    float(runner_up_key(runner_up)),
                )
            _set(
                mip_sia,
                "runner_up",
                RunnerUp(
                    partition=runner_up.partition,
                    phi=runner_up.phi,
                    normalized_phi=(
                        runner_up.normalized_phi if key_is_normalized else None
                    ),
                    gap=gap,
                ),
            )
        if selection.zero_margin:
            _set(mip_sia, "partition_margin", 0.0)
        elif selection.nearest:
            margin = replay.margin(mip_sia, (evaluate(p) for p in selection.nearest))
            _set(mip_sia, "partition_margin", margin)
    for tied_mip in ties:
        _attach_provenance(tied_mip)
        tied_mip.resolve_system_state()
        tied_mip.set_ties(ties)
    return mip_sia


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
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
    ),
    **kwargs: Any,
) -> Distinctions:
    """Return the distinctions congruent with the system's specified state.

    No system partition is evaluated: the specified state is the one of greatest
    intrinsic specification (Mayner et al. 2026, Eq. 12).
    :meth:`pyphi.system.System.distinctions` calls this with ``congruent=True``.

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
        DistributionMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | CompositeMeasure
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
    ~pyphi.conf.ConfigurationError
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

    from pyphi.provenance import stamp_wall_time

    start = time.perf_counter()

    resolved_scope: Any = None
    if scope is not None:
        from pyphi.scope import _normalize_scope

        resolved_scope = _normalize_scope(scope, system.unit_labels)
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
        # The structure has already checked the system and its measures.
        # Only explicit SIA options need the public argument checks.
        search = sia if sia_kwargs else _sia
        from . import _escalation

        with _escalation.capture(system) as captured:
            analysis = search(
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
    # Resolve tied specified states against a SIA system_state. When the
    # SIA is null (degenerate substrate, e.g., not strongly connected)
    # we still want a usable bag of distinctions for diagnostics, so
    # fall back to the system's intrinsic-information state.
    if analysis.system_state is not None:
        resolution_state = analysis.system_state
    else:
        # No partition search has chosen among the tied states. Use the same
        # diagnostic choice as campaign collection without a SIA.
        resolution_state = diagnostic_system_state(
            system, specification_measure=specification_measure
        )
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
        from pyphi.formalism.iit4 import bounds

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
