# pyright: strict
"""Concrete IIT 4.0 formalism classes.

Two variants are registered:

- ``IIT_4_0_2023``: Albantakis et al. 2023. Default measure
  ``GENERALIZED_INTRINSIC_DIFFERENCE``.
- ``IIT_4_0_2026``: Mayner, Marshall, Tononi 2026. Default measure
  ``INTRINSIC_INFORMATION`` and the intrinsic-information requirement:
  φₛ = min(φ_c, φ_e, ii(s)) with ``ii(s) = min(i_diff, i_spec)``.

Both delegate to the algorithms in :mod:`pyphi.formalism.iit4` (the
``__init__`` module that holds ``sia``, ``ces``,
``system_intrinsic_specification``).
"""

from __future__ import annotations

from dataclasses import dataclass
from sys import float_info
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import cast

from pyphi.conf import ConfigurationError
from pyphi.conf import config
from pyphi.formalism.base import check_measure_compatible
from pyphi.formalism.base import check_specification_measure_compatible
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.parallel import map_reduce

from . import _alphabet_sizes_unless_binary  # pyright: ignore[reportPrivateUsage]
from . import _mechanism_mip
from . import ces as _ces  # pyright: ignore[reportUnknownVariableType]
from . import sia as _sia  # pyright: ignore[reportUnknownVariableType]

# The measures that give φ of a mechanism over a purview under IIT 4.0.
_MECHANISM_MEASURES: frozenset[str] = frozenset({"GENERALIZED_INTRINSIC_DIFFERENCE"})
# The measures that give φₛ under IIT 4.0.
_SYSTEM_MEASURES: frozenset[str] = frozenset(
    {"GENERALIZED_INTRINSIC_DIFFERENCE", "INTRINSIC_INFORMATION"}
)


def _evaluate_partition_iit4(
    system: Any,
    direction: Any,
    mechanism: Any,
    purview: Any,
    partition: Any,
    *,
    mechanism_measure: Any,
    repertoire: Any = None,
    partitioned_repertoire: Any = None,
    system_partition: bool = False,
    **kwargs: Any,
) -> Any:
    """IIT 4.0 mechanism-partition integration.

    State-aware: takes a forward repertoire, a partitioned forward repertoire,
    and a scalar selectivity, then calls a GID-style measure.

    ``mechanism_measure`` is a Protocol-typed mechanism-level measure callable
    (StateAwareMeasure, StatefulDistributionMeasure, or CompositeMeasure)
    resolved at the formalism-class boundary; compatibility is the
    caller's responsibility (``IIT4_2023Formalism`` and
    ``IIT4_2026Formalism`` validate before calling this helper).

    Over units that are not all binary, the normalized φ of the returned
    analysis is φ divided by the partition's maximum possible φ (see
    :func:`_normalize_by_maximum_possible_phi`).
    """
    from pyphi.core import repertoire_algebra as ra
    from pyphi.models import RepertoireIrreducibilityAnalysis
    from pyphi.utils import state_of

    # The kernel directly: units here are already sorted index tuples, so
    # the System methods' coercion would only cost time in this inner loop.
    if repertoire is None:
        repertoire = (
            ra.compact_repertoire(system, direction, mechanism, purview)
            if len(system.substrate.factored_tpm.alphabet_sizes)
            > ra.MAX_REPERTOIRE_SUBSTRATE_SIZE
            else ra.repertoire(system, direction, mechanism, purview)
        )

    assert not isinstance(repertoire, (int, float)), "GID requires full repertoire"

    specified_state = kwargs["state"].state
    selectivity = float(repertoire.squeeze()[specified_state])
    forward = (
        ra.forward_probability if system_partition else ra.checked_forward_probability
    )
    forward_pr = forward(system, direction, mechanism, purview, specified_state)
    if partitioned_repertoire is None:
        # The specified state has already been checked or computed.
        partitioned_pr = ra.partitioned_repertoire(
            system,
            direction,
            partition,
            mechanism_measure=mechanism_measure,
            state=specified_state,
        )
    else:
        partitioned_pr = partitioned_repertoire

    if (
        system_partition
        and mechanism_measure is generalized_intrinsic_difference
        and (forward_pr < float_info.min or partitioned_pr < float_info.min)
    ):
        from . import _kernels

        phi: Any = selectivity * _kernels.system_log_ratio(
            system, direction, specified_state, partition
        )
    else:
        phi = mechanism_measure(
            forward_repertoire=forward_pr,
            partitioned_forward_repertoire=partitioned_pr,
            selectivity_repertoire=selectivity,
        )

    alphabet_sizes = _alphabet_sizes_unless_binary(system)
    signed_normalized_phi = (
        _signed_normalized_phi_by_maximum_possible_phi(
            phi, partition, direction, alphabet_sizes
        )
        if alphabet_sizes is not None
        else None
    )

    return RepertoireIrreducibilityAnalysis(
        phi=phi,
        direction=direction,
        mechanism=mechanism,
        purview=purview,
        partition=partition,
        repertoire=forward_pr,
        partitioned_repertoire=partitioned_pr,
        mechanism_state=state_of(mechanism, system.state),
        current_state=state_of(purview, system.state),
        specified_state=kwargs.get("state"),
        node_labels=system.node_labels,
        selectivity=selectivity,
        signed_normalized_phi=signed_normalized_phi,
    )


def _signed_normalized_phi_by_maximum_possible_phi(
    signed_phi: Any,
    partition: Any,
    direction: Any,
    alphabet_sizes: tuple[int, ...],
) -> float | None:
    """Compute signed normalized φ for a partition over non-binary units.

    Parameters
    ----------
    signed_phi : float or DistanceResult
        The raw (unclamped) φ of the partition.
    partition : JointPartition or None
        The mechanism partition being evaluated.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    alphabet_sizes : tuple[int, ...]
        The number of states of each unit, indexed by unit index.

    Returns
    -------
    float or None
        ``signed_phi / max_possible_phi``, or ``None`` when the default
        constructor normalization should be used (``partition is None`` or
        ``distinction_phi_normalization != "NUM_CONNECTIONS_CUT"``).

    Notes
    -----
    The minimum partition is the one with the least φ relative to the
    maximum φ the partition could have over all TPMs (Albantakis et al.
    2023, Eq. 43, and Eq. 23 for systems). Over binary units that maximum is
    the number of connections the partition severs, which is what the
    analysis divides by when it is built. A severed connection whose earlier
    unit has k states can carry log₂ k bits, so in general the maximum is the
    partition's
    :meth:`~pyphi.models.partitions.JointPartition.max_possible_phi`, the sum
    of log₂ k over the severed connections: for an effect the earlier unit
    is the mechanism unit, for a cause the purview unit.
    """
    if config.formalism.iit.distinction_phi_normalization != "NUM_CONNECTIONS_CUT":
        return None
    if partition is None:
        return None
    maximum = partition.max_possible_phi(alphabet_sizes, direction)
    return float(signed_phi) / maximum if maximum else float(signed_phi)


def _check_explicit_specification_measure(
    formalism: Any, specification_measure: Any
) -> None:
    """Check an explicitly passed specification measure by its registered name.

    Callers like ``System.sia`` resolve the configured specification measure
    themselves and pass the resolved object, so the config-fallback check
    above never sees it; checking the object's ``name`` closes that path.
    Unregistered custom callables carry no ``name`` and are the caller's
    responsibility.
    """
    name = getattr(specification_measure, "name", None)
    if name is not None:
        check_specification_measure_compatible(formalism, name)


def _resolve_system_measures(
    formalism: Any,
    system_measure: CompositeMeasure | None,
    specification_measure: CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | DistributionMeasure
    | None,
) -> tuple[
    CompositeMeasure,
    CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | DistributionMeasure,
]:
    """Resolve system-level measure kwargs from config when omitted; check compatibility.

    Shared by ``evaluate_system`` and ``build_ces`` across both
    IIT4 variants. When ``system_measure`` is provided, only its name is
    checked against the formalism's ``compatible_measures``; when omitted,
    the configured name is checked and then resolved.
    """
    from pyphi.measures.distribution import resolve_mechanism_measure
    from pyphi.measures.distribution import resolve_system_measure

    if system_measure is None:
        check_measure_compatible(formalism, config.formalism.iit.system_phi_measure)
        system_measure = resolve_system_measure(config.formalism.iit.system_phi_measure)
    else:
        check_measure_compatible(formalism, system_measure.name)
    if specification_measure is None:
        check_specification_measure_compatible(
            formalism, config.formalism.iit.specification_measure
        )
        specification_measure = resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        )
    else:
        _check_explicit_specification_measure(formalism, specification_measure)
    return system_measure, specification_measure


def _check_mechanism_measure(formalism: Any, name: str) -> None:
    """Raise ``ConfigurationError`` if ``name`` is a measure that the
    formalism defines for a system but not for a mechanism.

    Parameters
    ----------
    formalism
        The active IIT 4.0 formalism.
    name : str
        The registered name of the mechanism measure.

    Raises
    ------
    ConfigurationError
        If ``name`` is in the formalism's ``compatible_measures`` but not in
        its ``compatible_mechanism_measures``.

    Notes
    -----
    φ of a mechanism over a purview is the difference that a partition makes
    to the probability of the specified state (Albantakis et al. 2023, Eqs.
    41 and 44). ``"INTRINSIC_INFORMATION"`` also takes the minimum with the
    intrinsic differentiation, which defines φₛ of a system (Mayner et al.
    2026, Eq. 23) and has no counterpart for a mechanism.

    A name outside ``compatible_measures`` is left to
    :func:`~pyphi.formalism.base.check_measure_compatible`. The check
    respects the ``validate_config=False`` opt-out, so a deliberately
    unsupported combination can still be studied.
    """
    compatible = formalism.compatible_mechanism_measures
    if name in compatible or name not in formalism.compatible_measures:
        return
    if not config.infrastructure.validate_config:
        return
    from pyphi.conf.constraints import measure_role_error

    raise ConfigurationError(
        measure_role_error("mechanism_phi_measure", name, formalism.name, compatible)
    )


def _resolve_mechanism_measure(
    formalism: Any,
    mechanism_measure: CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | None,
) -> CompositeMeasure | StateAwareMeasure | StatefulDistributionMeasure:
    """Resolve the IIT4 mechanism-level measure kwarg from config when omitted.

    ``check_measure_compatible`` and :func:`_check_mechanism_measure`
    guarantee the configured name is in this formalism's
    ``compatible_mechanism_measures`` (GID), which is not a
    ``DistributionMeasure`` — the ``cast`` narrows the broader resolver
    return type to match the mechanism-method kwarg union accepted by
    IIT 4.0.

    An explicit measure is not checked here, because system partitions are
    evaluated through the same entry point with the system measure's
    partition measure; :func:`_resolve_mip_measures` checks the explicit
    measure of a mechanism MIP search by its registered name.
    """
    from pyphi.measures.distribution import resolve_mechanism_measure

    if mechanism_measure is None:
        check_measure_compatible(formalism, config.formalism.iit.mechanism_phi_measure)
        _check_mechanism_measure(formalism, config.formalism.iit.mechanism_phi_measure)
        mechanism_measure = cast(
            "CompositeMeasure | StateAwareMeasure | StatefulDistributionMeasure",
            resolve_mechanism_measure(config.formalism.iit.mechanism_phi_measure),
        )
    return mechanism_measure


def _resolve_mip_measures(
    formalism: Any,
    mechanism_measure: CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | None,
    specification_measure: CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | DistributionMeasure
    | None,
) -> tuple[
    CompositeMeasure | StateAwareMeasure | StatefulDistributionMeasure,
    CompositeMeasure
    | StateAwareMeasure
    | StatefulDistributionMeasure
    | DistributionMeasure,
]:
    """Resolve mechanism-MIP measure kwargs from config when omitted.

    Used by ``_find_mechanism_mip`` on both IIT4 variants:
    ``mechanism_measure`` drives per-partition phi; ``specification_measure``
    drives the intrinsic-information search over candidate purview states.
    """
    from pyphi.measures.distribution import resolve_mechanism_measure

    # Callers such as ``System.find_mip`` resolve the configured mechanism
    # measure themselves and pass the object, so the configured name is not
    # seen by ``_resolve_mechanism_measure``; check the object's name.
    explicit_name = getattr(mechanism_measure, "name", None)
    if explicit_name is not None:
        _check_mechanism_measure(formalism, explicit_name)
    mechanism_measure = _resolve_mechanism_measure(formalism, mechanism_measure)
    if specification_measure is None:
        check_specification_measure_compatible(
            formalism, config.formalism.iit.specification_measure
        )
        specification_measure = resolve_mechanism_measure(
            config.formalism.iit.specification_measure
        )
    else:
        _check_explicit_specification_measure(formalism, specification_measure)
    return mechanism_measure, specification_measure


def _find_mip_single_state_from_tables(
    system: Any, specified_state: Any, **kwargs: Any
) -> Any:
    """Find the minimum partition for one specified state from factor tables.

    Takes the keyword arguments of
    :func:`pyphi.formalism.queries._find_mip_single_state`, which searches
    the partitions one at a time when the tables cannot decide.
    """
    mip = _mechanism_mip.find_mip(
        system,
        specified_state,
        kwargs["direction"],
        kwargs["mechanism"],
        kwargs["purview"],
        kwargs["repertoire"],
        kwargs["mechanism_measure"],
    )
    if mip is None:
        from pyphi.formalism.queries import (
            _find_mip_single_state,  # pyright: ignore[reportPrivateUsage]
        )

        mip = _find_mip_single_state(system, specified_state, **kwargs)
    return mip


def _find_mip_iit4(
    system: Any,
    direction: Any,
    mechanism: Any,
    purview: Any,
    *,
    mechanism_measure: Any,
    specification_measure: Any,
    repertoire: Any,
    partitions: Any,
    state: Any,
    parallel_kwargs: Any,
    **kwargs: Any,  # noqa: ARG001
) -> Any:
    """IIT 4.0 mechanism MIP: maximize over candidate specified states,
    minimize over partitions per state.

    ``mechanism_measure`` and ``specification_measure`` are Protocol-typed
    measure callables provided by the active formalism.
    ``specification_measure`` drives the intrinsic-specification search
    over candidate purview states; ``mechanism_measure`` drives the
    per-partition phi.
    """
    from pyphi import resolve_ties

    if state is None:
        specified_states = system.intrinsic_specification(
            direction,
            mechanism,
            purview,
            specification_measure=specification_measure,
        ).ties
    else:
        specified_states = [state]

    from functools import partial

    from pyphi.formalism.queries import (
        _find_mip_single_state,  # pyright: ignore[reportPrivateUsage]
    )

    # The scheme's own partitions over a pair that the factor tables cover
    # are searched from the tables; any other search evaluates one partition
    # at a time. The choice is made here, before the map, so that it holds
    # for states dispatched to workers.
    find_single_state: Any = _find_mip_single_state
    if partitions is None and _mechanism_mip.applicable(
        system, direction, mechanism, purview, mechanism_measure
    ):
        find_single_state = _find_mip_single_state_from_tables

    # Specified-state ties are resolved positionally downstream, so
    # results must arrive in input order, not completion order.
    state_parallel_kwargs: dict[str, Any] = {**parallel_kwargs, "ordered": True}
    mips = map_reduce(
        partial(find_single_state, system),
        specified_states,
        map_kwargs={
            "direction": direction,
            "mechanism": mechanism,
            "purview": purview,
            "repertoire": repertoire,
            "partitions": partitions,
            "parallel_kwargs": parallel_kwargs,
            "mechanism_measure": mechanism_measure,
        },
        desc="Finding MIP for each specified state",
        **state_parallel_kwargs,
    )

    ties = tuple(resolve_ties.states(mips))
    for tie in ties:
        tie.set_state_ties(ties)
    return ties[0]


@dataclass(frozen=True)
class IIT4_2023Formalism:
    """IIT 4.0 (Albantakis et al. 2023) — GID-based integration at all scopes."""

    name: ClassVar[str] = "IIT_4_0_2023"
    exact: ClassVar[Literal[True]] = True
    uses_system_phi_measure: ClassVar[bool] = True
    # Every measure name the formalism accepts in some role; the two sets
    # below say in which. ``INTRINSIC_INFORMATION`` is a system measure only:
    # its minimum with the intrinsic differentiation is the requirement on
    # φₛ (Mayner et al. 2026, Eq. 23), which is not defined for a mechanism.
    compatible_measures: ClassVar[frozenset[str]] = (
        _MECHANISM_MEASURES | _SYSTEM_MEASURES
    )
    compatible_mechanism_measures: ClassVar[frozenset[str]] = _MECHANISM_MEASURES
    compatible_system_measures: ClassVar[frozenset[str]] = _SYSTEM_MEASURES
    # IIT 4.0's Φ is the sum of φ over distinctions and relations.
    compatible_ces_measures: ClassVar[frozenset[str]] = frozenset({"SUM_SMALL_PHI"})
    # The mechanism and system MIP searches maximize over specified-state
    # candidates (pins / pairs); campaign shards enumerate them per stride.
    has_state_pins: ClassVar[bool] = True
    partition_scheme: ClassVar[str | None] = "JOINT_PARTITION_ALL"
    compatible_system_partition_schemes: ClassVar[frozenset[str] | None] = None
    compatible_mechanism_partition_schemes: ClassVar[frozenset[str] | None] = None
    compatible_sia_tie_strategies: ClassVar[frozenset[str] | None] = None
    # INTRINSIC_SPECIFICATION is GID registered under its specification-role
    # name; all three drive a well-defined specified-state search.
    compatible_specification_measures: ClassVar[frozenset[str] | None] = frozenset(
        {
            "GENERALIZED_INTRINSIC_DIFFERENCE",
            "INTRINSIC_SPECIFICATION",
            "INTRINSIC_INFORMATION",
        }
    )
    compatible_background_conditioning: ClassVar[frozenset[str] | None] = None
    applies_intrinsic_information_requirement: ClassVar[bool] = False

    def evaluate_mechanism(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        **kwargs: Any,
    ) -> Any:
        """Public mechanism-level evaluation. Calls back through
        ``queries.find_mip`` to preserve the short-circuit logic
        (empty purview, unreachable state) the public dispatcher owns."""
        from pyphi.formalism.queries import find_mip

        return find_mip(system, direction, mechanism, purview, **kwargs)

    def _find_mechanism_mip(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        *,
        mechanism_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Internal mechanism-MIP search. Called by ``queries.find_mip``
        after its short-circuit checks; contains the IIT 4.0 logic
        (maximize over specified states, minimize over partitions).

        Explicit ``mechanism_measure``/``specification_measure`` override the
        config-driven fallback; when omitted, they resolve from
        ``config.formalism.iit.mechanism_phi_measure`` /
        ``specification_measure`` respectively.
        """
        mechanism_measure, specification_measure = _resolve_mip_measures(
            self, mechanism_measure, specification_measure
        )
        return _find_mip_iit4(
            system,
            direction,
            mechanism,
            purview,
            mechanism_measure=mechanism_measure,
            specification_measure=specification_measure,
            **kwargs,
        )

    def evaluate_mechanism_partition(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        partition: Any,
        *,
        mechanism_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """IIT 4.0 mechanism-partition integration: forward repertoires +
        scalar selectivity feed a GID-style measure.

        Explicit ``mechanism_measure`` overrides the config-driven fallback.
        """
        mechanism_measure = _resolve_mechanism_measure(self, mechanism_measure)
        return _evaluate_partition_iit4(
            system,
            direction,
            mechanism,
            purview,
            partition,
            mechanism_measure=mechanism_measure,
            **kwargs,
        )

    def evaluate_system(
        self,
        system: Any,
        *,
        system_measure: CompositeMeasure | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate to :func:`pyphi.formalism.iit4.sia`.

        Explicit ``system_measure``/``specification_measure`` override the
        config-driven fallback. When omitted, they resolve from
        ``config.formalism.iit.system_phi_measure`` /
        ``specification_measure`` — user config is authoritative.
        """
        system_measure, specification_measure = _resolve_system_measures(
            self, system_measure, specification_measure
        )
        return _sia(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            **kwargs,
        )

    def build_ces(
        self,
        system: Any,
        *,
        system_measure: CompositeMeasure | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate to :func:`pyphi.formalism.iit4.ces`.

        Explicit ``system_measure``/``specification_measure`` override the
        config-driven fallback.
        """
        system_measure, specification_measure = _resolve_system_measures(
            self, system_measure, specification_measure
        )
        return _ces(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            **kwargs,
        )


@dataclass(frozen=True)
class IIT4_2026Formalism:
    """IIT 4.0 (Mayner, Marshall, Tononi 2026) — intrinsic-information requirement.

    Mechanism phi uses GID per Albantakis et al. (2023), Eqs. 41 and 44.
    System phi uses ``INTRINSIC_INFORMATION``, which applies the
    intrinsic-information requirement of Eq. 23 with ``ii(s) = min(i_diff,
    i_spec)``. The requirement is the one difference from
    :class:`IIT4_2023Formalism`.
    Scope-explicit overrides ensure each level uses the right measure.
    """

    name: ClassVar[str] = "IIT_4_0_2026"
    exact: ClassVar[Literal[True]] = True
    uses_system_phi_measure: ClassVar[bool] = True
    # Every measure name the formalism accepts in some role; the two sets
    # below say in which. ``INTRINSIC_INFORMATION`` is a system measure only:
    # its minimum with the intrinsic differentiation is the requirement on
    # φₛ (Mayner et al. 2026, Eq. 23), which is not defined for a mechanism.
    compatible_measures: ClassVar[frozenset[str]] = (
        _MECHANISM_MEASURES | _SYSTEM_MEASURES
    )
    compatible_mechanism_measures: ClassVar[frozenset[str]] = _MECHANISM_MEASURES
    compatible_system_measures: ClassVar[frozenset[str]] = _SYSTEM_MEASURES
    # IIT 4.0's Φ is the sum of φ over distinctions and relations.
    compatible_ces_measures: ClassVar[frozenset[str]] = frozenset({"SUM_SMALL_PHI"})
    # The mechanism and system MIP searches maximize over specified-state
    # candidates (pins / pairs); campaign shards enumerate them per stride.
    has_state_pins: ClassVar[bool] = True
    partition_scheme: ClassVar[str | None] = "JOINT_PARTITION_ALL"
    compatible_system_partition_schemes: ClassVar[frozenset[str] | None] = None
    compatible_mechanism_partition_schemes: ClassVar[frozenset[str] | None] = None
    compatible_sia_tie_strategies: ClassVar[frozenset[str] | None] = None
    # INTRINSIC_SPECIFICATION is GID registered under its specification-role
    # name; all three drive a well-defined specified-state search.
    compatible_specification_measures: ClassVar[frozenset[str] | None] = frozenset(
        {
            "GENERALIZED_INTRINSIC_DIFFERENCE",
            "INTRINSIC_SPECIFICATION",
            "INTRINSIC_INFORMATION",
        }
    )
    compatible_background_conditioning: ClassVar[frozenset[str] | None] = None
    # This formalism is defined by the intrinsic-information requirement
    # (Eq. 23): its system measure must apply it.
    applies_intrinsic_information_requirement: ClassVar[bool] = True

    def evaluate_mechanism(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        **kwargs: Any,
    ) -> Any:
        from pyphi.formalism.queries import find_mip

        return find_mip(system, direction, mechanism, purview, **kwargs)

    def _find_mechanism_mip(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        *,
        mechanism_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Mechanism-level MIP search.

        Explicit ``mechanism_measure``/``specification_measure`` override the
        config-driven fallback.
        """
        mechanism_measure, specification_measure = _resolve_mip_measures(
            self, mechanism_measure, specification_measure
        )
        return _find_mip_iit4(
            system,
            direction,
            mechanism,
            purview,
            mechanism_measure=mechanism_measure,
            specification_measure=specification_measure,
            **kwargs,
        )

    def evaluate_mechanism_partition(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        partition: Any,
        *,
        mechanism_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Mechanism-partition integration, computed as in
        :class:`IIT4_2023Formalism`; the two differ only at the system level,
        where this formalism applies the intrinsic-information requirement.

        Explicit ``mechanism_measure`` overrides the config-driven fallback.
        """
        mechanism_measure = _resolve_mechanism_measure(self, mechanism_measure)
        return _evaluate_partition_iit4(
            system,
            direction,
            mechanism,
            purview,
            partition,
            mechanism_measure=mechanism_measure,
            **kwargs,
        )

    def evaluate_system(
        self,
        system: Any,
        *,
        system_measure: CompositeMeasure | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate to :func:`pyphi.formalism.iit4.sia`.

        Explicit ``system_measure``/``specification_measure`` override the
        config-driven fallback. When omitted, ``system_measure`` resolves
        from ``config.formalism.iit.system_phi_measure`` (user config is
        authoritative). The intrinsic-information requirement (Eq. 23) is
        applied when the resolved measure's ``name`` is
        ``"INTRINSIC_INFORMATION"``.
        """
        system_measure, specification_measure = _resolve_system_measures(
            self, system_measure, specification_measure
        )
        return _sia(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            **kwargs,
        )

    def build_ces(
        self,
        system: Any,
        *,
        system_measure: CompositeMeasure | None = None,
        specification_measure: CompositeMeasure
        | StateAwareMeasure
        | StatefulDistributionMeasure
        | DistributionMeasure
        | None = None,
        **kwargs: Any,
    ) -> Any:
        """Delegate to :func:`pyphi.formalism.iit4.ces`.

        Explicit ``system_measure``/``specification_measure`` override the
        config-driven fallback.
        """
        system_measure, specification_measure = _resolve_system_measures(
            self, system_measure, specification_measure
        )
        return _ces(
            system,
            system_measure=system_measure,
            specification_measure=specification_measure,
            **kwargs,
        )
