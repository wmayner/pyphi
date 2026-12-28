# formalism/iit4/__init__.py
"""IIT 4.0 system-level analysis: SIA, distinctions, relations, Φ-structure.

Implements the algorithms from Albantakis et al. (2023), plus the
intrinsic-information requirement added by Mayner et al. (2026) and applied
under the ``IIT_4_0_2026`` formalism. Concrete formalism classes wrapping
these algorithms live in :mod:`pyphi.formalism.iit4.formalism`.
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
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import ResultDiff
from pyphi.models.diff import _diff_common
from pyphi.models.distinctions import Distinctions
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.models.explanation import Explanation
from pyphi.models.explanation import Finding
from pyphi.models.explanation import NullResultReason
from pyphi.models.explanation import RunnerUp
from pyphi.models.explanation import binding_direction_finding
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
    """Whether dense repertoires exceed the rank or state-space limit."""
    return (
        n_units > repertoire._MAX_REPERTOIRE_SUBSTRATE_SIZE
        or n_states > repertoire._MAX_FORWARD_ARRAY_ENTRIES
    )


_BOTH_DIRECTIONS = Direction.both()


def _resolve_directions(directions: Iterable[Direction] | None) -> tuple[Direction, ...]:
    """Keep one ordered selection across state specification and partition search."""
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
    """Return the cause/effect states specified by the system.

    Parameters
    ----------
    system : System
        The system in its current state.
    specification_measure : callable
        The measure of intrinsic specification, passed explicitly by the
        active formalism (not read from the configuration).
    directions : Iterable[Direction], optional
        The directions to evaluate. Defaults to both.

    Returns
    -------
    SystemStateSpecification
        The specified cause and effect states. When several states tie at
        the maximal intrinsic specification, each direction's entry is one
        of them and carries the whole tied family as ``ties``; :func:`sia`
        evaluates every tied (cause, effect) pair and selects among them
        (Albantakis et al. 2023, S1 Text).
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
    """Return the congruence state used when a SIA has no ``system_state``.

    Tied specified states are chosen with
    :func:`~pyphi.automorphism.canonical_state_pair`: the cause first, then
    the effect given that cause. The choice does not depend on unit order
    within the 5,040-relabeling cap, and when the fallback invariants still
    distinguish the remaining candidates.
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


def _optional_eq(
    a: float | DistanceResult | None,
    b: float | DistanceResult | None,
) -> bool:
    """Tolerance-equal comparison that handles ``None`` operands."""
    if a is None or b is None:
        return a is b
    return numerics.eq(a, b)


def _optional_float(x: Any) -> float | None:
    """``float(x)``, passing ``None`` through."""
    return float(x) if x is not None else None


def _intrinsic_differentiation_eq(a: dict | None, b: dict | None) -> bool:
    """Tolerance-aware equality for ``intrinsic_differentiation`` dicts.

    Returns True when both are ``None``, or when both have the same
    direction keys and each per-direction value is tolerance-equal.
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
    """System-level integrated information.

    An analysis is immutable: assigning to or deleting one of its attributes
    raises :class:`dataclasses.FrozenInstanceError`. Use
    :func:`dataclasses.replace` to derive a changed copy.

    ``phi`` is the non-negative integrated-information value defined by
    Eqs. 19-20 (the ``|·|+`` operator applied to the raw integration).
    ``signed_phi`` is the raw value before clamping; when negative, it
    indicates preventative causation that the clamp hides. Construction
    accepts the signed value as ``phi`` and ``__post_init__`` writes the
    clamped value to ``phi`` while preserving the raw value on
    ``signed_phi``. ``normalized_phi`` and ``signed_normalized_phi``
    follow the same pattern.

    ``partition_margin`` measures the gap to the best competing partition
    in clamped normalized φ before the intrinsic-information requirement.
    The margin is zero if the competitor scores as low as or lower than
    the selected partition. It is ``None`` when there is no competitor or
    the sweep stops early.

    Notes
    -----
    With ``shortcircuit_sia=True`` (the default), the exact search can stop
    at the first nonpositive signed loss. For a fixed specified state
    this proves a zero minimum. The signed loss of the witness can
    depend on the order of the units.

    Set ``shortcircuit_sia=False`` to disable the early stop. The exact
    search then resolves ties over the full set of candidate partitions.
    Even there, cuts of different weights can tie exactly on negative
    signed normalized φ. Unit order can then determine which value of
    ``signed_phi`` is reported. See :doc:`/howto/tie-breaking`.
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
    """Whether the factored search certified a unique specified state.

    False indicates an unresolved tie or an exhausted search budget. None
    indicates no recorded certificate, including dense searches and results
    saved before the certificate was recorded.
    """
    partition_score: float | None = None
    """Normalized partition φ before applying the intrinsic information cap.

    For a fixed cause and effect state, any legal cut supplies an upper
    bound on the minimum of this score. The reported φₛ and normalized φₛ
    can both be lower than their values at the true minimum partition.
    None for a null analysis or an older result with no recorded score.
    """
    pre_specificity_phi: float | None = None
    """Common φₛ of the tied specified states when state non-uniqueness
    nullifies the analysis (``NullResultReason.NONUNIQUE_SYSTEM_STATE``).

    When multiple specified-state readings tie at the same positive φₛ and
    structure integrated information Φ with non-isomorphic Φ-structures, the
    information postulate is violated and :attr:`phi` is ``0.0``; this field
    preserves that tied φₛ so callers can distinguish specificity failure from
    zero integration. ``None`` when state selection succeeded, when no positive
    tied φₛ existed, or for older results without this field.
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
        return self.phi

    def __getattr__(self, name: str) -> Any:
        # Called only when normal attribute lookup fails.
        message = f"{type(self).__name__!r} object has no attribute {name!r}"
        if name == "cut":
            message += ". PyPhi 2.0 renamed it `partition`"
        raise AttributeError(message)

    @property
    def ties(self):
        try:
            ties = self._ties
        except AttributeError:
            return [self]
        return ties if ties else [self]

    def set_ties(self, ties):
        if len(ties) == 1 and ties[0] is self:
            _set(self, "_ties", ())
        else:
            _set(self, "_ties", ties)

    @property
    def state_margins(self) -> dict[Direction, float | None]:
        """Per-direction intrinsic-specification gap between the specified
        system state and the best competing state
        (:attr:`StateSpecification.state_margin`)."""
        margins: dict[Direction, float | None] = {}
        for direction in Direction.both():
            spec = (
                self.system_state[direction] if self.system_state is not None else None
            )
            margins[direction] = spec.state_margin if spec is not None else None
        return margins

    @property
    def tied_selections(self) -> tuple[str, ...]:
        """Selections with a zero margin at the precision of this analysis.

        The result is a subset of ``("partition", "cause_state", "effect_state")``.

        A missing margin does not count as a tie. An empty tuple can
        therefore mean that some selections were never checked. See the
        per-direction :attr:`StateSpecification.state_margin` on
        ``system_state`` and :attr:`partition_margin`.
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
        """Whether :attr:`tied_selections` is nonempty at the recorded precision."""
        return bool(self.tied_selections)

    @property
    def intrinsic_information(self) -> float | None:
        """The system intrinsic information ii(s) (Mayner et al. 2026, Eq. 13).

        The minimum over directions of min(i_spec, i_diff), where i_spec
        is the intrinsic specification of the specified state and i_diff its
        intrinsic differentiation, each rectified by ``|·|⁺``.
        Partition-independent given the specified states. φₛ = min{φ_c, φ_e,
        ii(s)}, so φₛ ≤ ii(s); a result computed under IIT 4.0 as published
        in 2023, which lacks this requirement, can exceed it. ``None`` when no
        system state is available or the intrinsic differentiation was not
        computed (e.g. on null SIAs).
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
        """Per-direction intrinsic specification of the specified system
        state (Mayner et al. 2026, Eqs. 7 and 9).

        Parallel in shape to :attr:`intrinsic_differentiation`; together
        the two give ``ii(s) = min over directions of min(i_spec, i_diff)``
        (2026, Eq. 13), exposed as :attr:`intrinsic_information`. An entry
        is ``None`` when that direction's state was not specified (null
        analyses).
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
        """The integrated fraction φₛ / ii(s) of the system intrinsic information.

        Lies in [0, 1], since φₛ = min{φ_c, φ_e, ii(s)}; for a result
        computed under IIT 4.0 as published in 2023, which lacks this
        requirement, it may exceed 1.
        ``None`` when ii(s) is unavailable or zero (no finite ratio is
        defined).
        """
        ii = self.intrinsic_information
        if ii is None or not numerics.strictly_positive(ii):
            return None
        return float(self.phi) / ii

    def resolve_system_state(self) -> None:
        """Update system_state to reflect the specified states resolved by the MIP.

        When the system has tied specified states, the MIP resolves the tie by
        selecting the state most vulnerable to the winning partition. This
        back-propagates that resolution into system_state so that downstream
        consumers (e.g., congruence filtering in ces) see the correct
        specified states.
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
        if not numerics.eq(self.phi, other.phi):
            return False
        if not numerics.eq(self.normalized_phi, other.normalized_phi):
            return False
        if not _optional_eq(self.signed_phi, other.signed_phi):
            return False
        if not _optional_eq(self.signed_normalized_phi, other.signed_normalized_phi):
            return False
        return _intrinsic_differentiation_eq(
            self.intrinsic_differentiation, other.intrinsic_differentiation
        )

    def __bool__(self):
        """Whether the selected system has strictly positive φₛ."""
        return numerics.strictly_positive(self.phi)

    __iter__ = None  # non-iterable: supports Direction lookup via __getitem__

    def __getitem__(self, direction: Direction) -> Any:
        """Return the cause or effect repertoire analysis for ``direction``."""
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
        from pyphi.display.description import system_label

        return system_label(self)

    def _pandas_record(self):
        from pyphi.models.quality import system_quality

        return {
            **system_quality(self),
            "phi": float(self.phi),
            "pre_specificity_phi": _optional_float(self.pre_specificity_phi),
            "normalized_phi": float(self.normalized_phi),
            "intrinsic_information": _optional_float(self.intrinsic_information),
            "integrated_fraction": _optional_float(self.integrated_fraction),
            "cause_intrinsic_specification": self.intrinsic_specification[
                Direction.CAUSE
            ],
            "effect_intrinsic_specification": self.intrinsic_specification[
                Direction.EFFECT
            ],
            "cause_intrinsic_differentiation": _optional_float(
                (self.intrinsic_differentiation or {}).get(Direction.CAUSE)
            ),
            "effect_intrinsic_differentiation": _optional_float(
                (self.intrinsic_differentiation or {}).get(Direction.EFFECT)
            ),
            "subset": None
            if self.unit_indices is None
            else tuple(int(i) for i in self.unit_indices),
            "current_state": self.current_state,
            "partition": concise_partition(self.partition)
            if self.partition is not None
            else None,
            "partition_margin": _optional_float(self.partition_margin),
            "cause_state_margin": _optional_float(self.state_margins[Direction.CAUSE]),
            "effect_state_margin": _optional_float(self.state_margins[Direction.EFFECT]),
            "effectively_tied": self.effectively_tied,
        }

    def _describe(self, verbosity: int) -> Description:
        cls = type(self).__name__
        idiff = self.intrinsic_differentiation
        state = self.system_state
        top_rows = [
            Row("φ_s", self.phi),
            Row("Normalized φ_s", self.normalized_phi),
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
                mip_rows.append(Row("Pre-cap partition score", self.partition_score))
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
            reasons = ", ".join(getattr(r, "description", str(r)) for r in self.reasons)
            sections.append(Section(label="Reasons", rows=(Row("", reasons),)))
        if verbosity >= PROVENANCE and self.provenance is not None:
            from pyphi.display.provenance import provenance_section

            sections.append(provenance_section(self.provenance))
        return Description(
            title=cls,
            sections=tuple(sections),
            compact=f"{cls}(φ_s={format_value(self.phi)})",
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
            findings.append(
                Finding(
                    kind="runner_up",
                    label="Runner-up partition",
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
        """Whether this result was computed with heuristic upper-bound MIP search."""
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
        return (
            f"UPPER_BOUND ({state}). For the reported s*, the pre-cap partition "
            f"score {self.partition_score:.8g} bounds the minimum score from above. "
            "This guarantee does not extend to φₛ or capped normalized φₛ."
        )

    def _applies_requirement(self) -> bool:
        """Whether the result's own configuration applies the
        intrinsic-information requirement (Mayner et al. 2026, Eq. 23)."""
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
        """A typed account of why this φ_s value came out as it did."""
        return Explanation(
            subject=f"φ_s = {format_value(self.phi)}",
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
        """Whether the binding direction (the lower-φ side) flipped between the
        two analyses; ``None`` when either lacks both a cause and an effect."""
        a = self._binding_direction()
        b = other._binding_direction()
        if a is None or b is None:
            return None
        return a.value != b.value

    def diff(self, other) -> ResultDiff:
        """Structured delta from this SIA to ``other`` (``a.diff(b)``)."""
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
            changes=(),
            config_diff=common["config_diff"],
            substrate_note=common["substrate_note"],
        )


def _attach_provenance(analysis: SystemIrreducibilityAnalysis) -> None:
    """Record the configuration and environment on an analysis that lacks them.

    Every analysis that a search returns carries both, including the tied
    partitions reachable through its ``ties``. The search evaluates each
    candidate partition without them and attaches them only to the
    analyses it keeps, since capturing them costs as much as evaluating a
    small partition.
    """
    if analysis.config is None:
        _set(analysis, "config", config.snapshot())
    if analysis.provenance is None:
        _set(analysis, "provenance", Provenance.capture())


class NullSystemIrreducibilityAnalysis(SystemIrreducibilityAnalysis):
    def __init__(self, unit_indices=None, unit_labels=None, **kwargs):
        from pyphi.models import NullCut

        # NullCut requires indices, use empty tuple if not provided
        indices = unit_indices if unit_indices is not None else ()
        super().__init__(
            phi=0,
            partition=NullCut(indices, unit_labels),
            cause=None,
            effect=None,
            unit_indices=unit_indices,
            unit_labels=unit_labels,
            **kwargs,
        )


def _alphabet_sizes_unless_binary(system: System) -> tuple[int, ...] | None:
    """Return the alphabet sizes of the substrate's units, or ``None`` when
    every unit is binary.

    ``None`` selects the binary normalization, which counts severed
    connections; a tuple (indexed by unit index) selects the general one,
    which weights each severed connection by log₂ of its source unit's
    alphabet size.
    """
    sizes = system.substrate.factored_tpm.alphabet_sizes
    if all(size == 2 for size in sizes):
        return None
    return tuple(int(size) for size in sizes)


def normalization_factor(
    partition: DirectedBipartition | EdgeCut | NullCut,
    alphabet_sizes: tuple[int, ...] | None = None,
) -> float:
    """Return the factor by which φ over a system partition is normalized.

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
        One over the maximum possible φ over the partition (Albantakis et
        al. 2023, Eq. 23): the sum over severed connections a→b of log₂ of
        the number of states of the source unit a, which over binary units
        is the number of severed connections (Marshall et al. 2023,
        Theorem 1). ``1.0`` for a partition that severs nothing.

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
    """Compute the integration value for a single specified state."""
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
    """Compute the integration value for a partition along a direction.

    Evaluates against the spec stored at ``system_state[direction]``;
    tied specified states are handled at the orchestration layer (see
    :func:`sia`) by enumerating them and calling this function per
    candidate. ``system_measure`` is a Protocol-typed composite measure
    passed explicitly by the caller (no config fallback).

    The induced ``cut_system`` depends only on the partition, not the
    direction, so a caller evaluating both directions may build it once
    and pass it in to avoid rebuilding it per direction.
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
    """Intrinsic differentiation i_diff(s, s′) for the Eq. 23 requirement.

    The forward repertoire is evaluated at the *specified* state s′
    (Mayner et al. 2026, Eqs. 4 and 6, with s′ per Eq. 12) — not at the
    current state. On the cause side the forward array holds the
    likelihoods p_c(s | s̄), which Eq. 11 normalizes into the posterior
    p←_c(s̄ | s) before the surprisal is taken; on the effect side the
    forward repertoire is already the conditional distribution p_e(s̄ | s).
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
    """Evaluate a system-level partition and return the resulting SIA.

    ``system_measure`` is a Protocol-typed composite measure used at the
    system level; passed explicitly by the caller (no config fallback).
    Partition integration uses ``system_measure.partition_measure`` if
    set (otherwise ``system_measure`` itself), and the intrinsic-information
    requirement (Mayner et al. 2026, Eq. 23) is applied by
    :func:`sia` after selecting the minimum partition.

    ``intrinsic_differentiation`` depends only on ``(direction, system)``,
    not the partition; a caller evaluating many partitions of the same
    system may compute it once and pass it in to avoid rebuilding it per
    partition.

    With ``capture_provenance=False`` the returned analysis has no
    ``config`` or ``provenance``; a search that evaluates many partitions
    attaches them to the analyses it keeps (:func:`_attach_provenance`).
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
        The specified cause and effect states, each with its tied family.

    Returns
    -------
    list[NullResultReason]
        ``NO_CAUSE`` and/or ``NO_EFFECT`` for each direction in which no
        specified state has positive intrinsic specification; empty when
        both directions specify something.

    Notes
    -----
    Test the whole family of tied specifications. If any member has
    positive intrinsic specification, even below the configured
    comparison tolerance, the partition search must run.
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
    """Apply the Eq. 23 requirement to a single SIA's φ values, in place.

    The minimum is taken on the raw ``signed_phi`` (so preventative-cause
    metadata is preserved) and the |·|+-clamped, normalized values are
    re-derived. Idempotent: re-applying with the same ii(s) is a no-op.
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
    """Apply the intrinsic-information requirement (Mayner et al. 2026, Eq. 23).

    The MIP is selected on the normalized integrated information without
    the requirement, exactly as in IIT 4.0 (Eqs. 21-22); this applies
    ``φ_s = min{φ_c, φ_e, ii(s)}`` once per SIA after its MIP is chosen,
    where ``ii(s) = min_d min(i_spec_d, i_diff_d)`` is partition-independent
    given the (cause, effect) specified-state pair. The requirement is
    applied to ``sia`` **and every member of its tie set**, each with its
    own ii(s), so tied SIAs stay mutually comparable — φ_s is the quantity
    under the requirement by definition. Mutates and returns ``sia``.
    ``alphabet_sizes`` is the argument of :func:`normalization_factor`
    (``None`` for a system of binary units).
    """
    members = {id(sia): sia}
    for tied in sia.ties or ():
        members.setdefault(id(tied), tied)
    for member in members.values():
        _cap_one(member, alphabet_sizes)
    return sia


def _degenerate_sia_reason(system: System) -> NullResultReason | None:
    """Return the null-result reason for a trivially reducible system, or ``None``."""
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
    """Use factored ``s*`` + upper-bound MIP when state space exceeds the dense limit."""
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
    """Return a fast single-state MIP finder (upper-bound or exact tables), or None."""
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
    """Keep direct calls and registry dispatch under the same settings."""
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
    """Find the minimum partition of a system.

    ``system_measure`` and ``specification_measure`` are Protocol-typed
    measure callables passed explicitly by the active formalism (no
    config fallback). ``system_measure`` drives system-level partition
    integration (and the ``ii(s)`` intrinsic-information requirement, if
    ``INTRINSIC_INFORMATION``); ``specification_measure`` drives the
    intrinsic-information computation of the system state. Other keyword
    arguments must be options of the partition evaluation's
    :func:`~pyphi.parallel.map_reduce` (``parallel``, ``progress``, ...);
    any other name raises ``TypeError``.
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
    """Record the effective competitor domain without consuming iterators twice."""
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
    """Check φ_s against each certified ceiling that applies to it.

    Parameters
    ----------
    system : System
        The analysed system.
    mip_sia : SystemIrreducibilityAnalysis
        The analysis of the selected partition.
    requirement_applied : bool
        Whether φ_s was computed under the intrinsic-information
        requirement (Mayner et al. 2026, Eq. 23).

    Raises
    ------
    BoundViolationError
        If φ_s exceeds a ceiling that is certified for this system and
        configuration.

    Notes
    -----
    Three ceilings are checked, each only where its assumptions hold.

    - The maximum possible φ over the selected partition itself (Marshall
      et al. 2023, Theorem 1). It holds for every partition, including the
      total cut and the single partition of a one-unit system.
    - The size-based ceiling n(n − 1) (Zaeemzadeh & Tononi 2024, Table 2),
      which assumes that no self-connection is severed and is therefore
      skipped when the selected partition severs one.
    - Under the requirement, with the cause direction evaluated, the
      ceiling on ii(s) of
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
    """Select the winning (cause, effect) specified-state pair per S1.

    ``per_pair_sias`` maps ``(cause_state, effect_state)`` keys to each
    pair's MIP-searched SIA. Applies the per-state max-min cascade at the
    Integration level, escalates φ_s ties to Composition, applies the
    canonical tie-break, and attaches the tie metadata. Shared by the
    in-process SIA search and the sharded-campaign merge, so both resolve
    state pairs identically.
    """
    # Apply the per-state max-min cascade at the Integration level.
    # The Composition step of the cascade requires a ``big_phi`` value
    # on each per-pair SIA (CES Φ), which the SIA does not carry; the
    # Integration budget keeps that key out of the resolver's read
    # path.
    ctx = resolve_ties.ResolutionContext(max_escalation_level="Integration")
    outcome = resolve_ties.resolve_state_tie(per_pair_sias, context=ctx)
    chosen_key = outcome.resolved
    tied_keys: list = list(outcome.tied_set or ())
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
    """One campaign stride's SIA search: every (cause, effect) specified-state
    pair's MIP over ``partitions``, without the intrinsic-information
    requirement.

    Returns ``("short_circuit", sia)`` when the search never consults the
    partitions (monad conventions, missing cause or effect under the
    short-circuit option), else ``("pairs", [(key, pair_sia), ...])`` with
    one local minimum per pair, keyed by ``(cause_state, effect_state)``.
    The pair enumeration is partition-independent, so every stride reports
    the same pair set. MIP selection compares normalized φ without the
    requirement (Eqs. 21-22), so strides must not apply it;
    :func:`merge_pair_minima` applies it once the cross-stride MIP per pair
    is chosen, exactly as the in-process search does once its own MIP is
    chosen.
    """
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.iit4.formalism import _resolve_system_measures

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    system_measure, specification_measure = _resolve_system_measures(
        formalism, None, None
    )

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
    """Finish a sharded SIA from the per-pair cross-stride minima.

    The merge-side counterpart of the in-process search tail: applies the
    intrinsic-information requirement (when the active system measure
    applies it) to each pair's globally minimal SIA, then runs the
    pair-selection cascade via :func:`_resolve_pair_sias`. A single-pair
    cell returns its minimum, with the requirement applied, directly,
    matching the in-process single-pair fast path.
    """
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.iit4.formalism import _resolve_system_measures

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    system_measure, specification_measure = _resolve_system_measures(
        formalism, None, None
    )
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
    """The specified-state pins a mechanism MIP search maximizes over.

    Partition-independent, so campaign shards enumerate the identical pin
    set the unsharded :func:`pyphi.formalism.queries.find_mip` uses.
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
    """Composition escalation for specified-state readings tied at φ_s > 0.

    Per Albantakis et al. (2023) S1, states tied at φ_s "need to be resolved
    in order to determine the system\'s cause-effect structure": the reading
    that maximizes the structure integrated information Φ is selected. The
    mechanism sweep is computed once and shared; each tied reading pays only
    its congruence resolution plus the closed-form relation sum.

    A Φ tie among readings whose structures are "actually identical from the
    intrinsic perspective" (isomorphic up to unit relabeling) is extrinsic
    and not a violation of the information postulate; a Φ tie among genuinely
    distinct structures is a violation, and the system does not qualify as a
    complex.

    Returns ``(winners, violation)``: ``winners`` is the Φ-maximal subset of
    ``tied_keys`` (a single key when Φ resolves the tie; the extrinsically
    tied subset otherwise), and ``violation`` is True for the strict
    non-isomorphic Φ tie.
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
    """Return the tied set of state specs, or ``(state_spec,)`` if untied.

    Empty tuple when ``state_spec`` is ``None`` (degenerate / null state).
    """
    if state_spec is None:
        return ()
    return state_spec.ties if state_spec.ties else (state_spec,)


def _build_untied_system_state(
    cause: StateSpecification | None,
    effect: StateSpecification | None,
) -> SystemStateSpecification:
    """Build a ``SystemStateSpecification`` whose ``cause`` and ``effect``
    fields are the given specs with empty ``ties``. Used by the
    system-state cascade to force a single (cause, effect) pair through
    one MIP search.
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
    """Set ``sia_result.system_state.cause.ties`` and ``.effect.ties`` to
    the tied sets from ``original_cause`` / ``original_effect`` while
    keeping the chosen state values. Surfaces the full tied set to
    downstream consumers that inspect ``sia.system_state.cause.ties``.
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
    """Find the MIP for a given (fixed) system state.

    Streams candidate partitions through a bounded-memory selection fold so
    peak memory depends on the surviving tie set rather than the full
    partition space, while preserving exact selection, ties, runner-up,
    partition margin, and short-circuit semantics.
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
    """Find the MIP for a given (fixed) system state from factor tables.

    The counterpart of :func:`_find_mip_for_fixed_state` for systems that
    :func:`pyphi.formalism.iit4._system_mip.applicable` accepts. The table
    search decides which partitions are selected; each selected partition
    is then evaluated by :func:`evaluate_partition`, so the returned
    analysis and its ties hold the same values as the general search
    returns.

    Returns
    -------
    SystemIrreducibilityAnalysis or None
        The analysis of the minimum partition, or ``None`` if the tables
        and :func:`evaluate_partition` disagree about a selected partition,
        in which case the caller runs the general search.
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

    ties = tuple(evaluate(partition) for partition in selection.ties)
    for tied, expected in zip(ties, selection.signed_phi, strict=True):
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
    """Return the system's distinctions without the system-partition search.

    The specified state used for congruence filtering is the state of
    maximal intrinsic specification (Mayner et al. 2026, Eq. 12), found
    without a system irreducibility analysis, so no system partition is
    evaluated.

    Returns
    -------
    ResolvedDistinctions
        When neither direction's specified state ties. These are exactly
        the distinctions of the system's :func:`ces`: a :func:`sia` over an
        untied specified state evaluates every partition against that same
        state and leaves it unchanged, so the cause-effect structure
        filters congruence against it too.
    UnresolvedDistinctions
        When either direction's specified state ties. The tie is broken by
        the φₛ cascade over the tied (cause, effect) pairs (Albantakis et
        al. 2023, S1 Text), which needs the partition search, so which
        distinctions are congruent is not determined here. Their number and
        Σφ_d are upper bounds on the cause-effect structure's.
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
    """Filter by intrinsic specification only when both directions are untied."""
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
    """Analyze the irreducible cause-effect structure of a system (Eq. 58).

    ``system_measure`` and ``specification_measure`` are Protocol-typed
    measure callables passed explicitly by the active formalism (no
    config fallback). Pass ``scope`` (a :class:`~pyphi.scope.CESScope`)
    to compute a scoped subset of mechanisms and purviews. Supplied
    analytical relations must summarize the resolved distinctions.
    Concrete relations may cover a subset and must refer only to members
    of that collection.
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
