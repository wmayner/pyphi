# pyright: strict
"""The two versions of IIT 4.0, published in 2023 and 2026.

- :class:`IIT4_2023Formalism` (``"IIT_4_0_2023"``) is the theory of Albantakis et
  al. (2023), in which φₛ = min(φ_c, φ_e).
- :class:`IIT4_2026Formalism` (``"IIT_4_0_2026"``), the default, is the revision
  of Mayner et al. (2026). It adds the intrinsic-information requirement:
  φₛ = min(φ_c, φ_e, ii(s)).

Distinctions and relations have the same φ under both. To select a version, use
``pyphi.config.override(**pyphi.iit4_2023)`` or the ``formalism`` argument of
:func:`pyphi.analyze`. The computations are in :mod:`pyphi.formalism.iit4`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from sys import float_info
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import cast

from pyphi._selection import state_selection_fold
from pyphi.combinatorics import joint_partition_count
from pyphi.conf import ConfigurationError
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism.base import check_measure_compatible
from pyphi.formalism.base import check_specification_measure_compatible
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import DistributionMeasure
from pyphi.measures.protocols import StateAwareMeasure
from pyphi.measures.protocols import StatefulDistributionMeasure
from pyphi.parallel import map_fold
from pyphi.warnings import MechanismFallbackWarning

from . import _alphabet_sizes_unless_binary  # pyright: ignore[reportPrivateUsage]
from . import _kernels
from . import _mask_mip
from . import _mechanism_mip
from . import _partition_scores as scores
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
    """Return φ over one partition for one specified state, in one direction.

    This is the integrated information of a mechanism over a purview (Albantakis et
    al. 2023, Eqs. 41 and 44), or with ``system_partition`` that of a system (Eqs. 19
    and 20). The measure compares one forward probability in the intact and in the
    partitioned system, and weights the comparison by the selectivity. When φ is so
    close to zero that rounding could decide its sign, it is computed again from the
    probabilities of the single units.

    The callers check that ``mechanism_measure`` belongs to the formalism. Over units
    that are not all binary, the normalized φ of the returned analysis is φ divided
    by the partition's maximum possible φ (see
    :func:`_signed_normalized_phi_by_maximum_possible_phi`).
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
        phi: Any = selectivity * _kernels.system_log_ratio(
            system, direction, specified_state, partition
        )
    else:
        phi = mechanism_measure(
            forward_repertoire=forward_pr,
            partitioned_forward_repertoire=partitioned_pr,
            selectivity_repertoire=selectivity,
        )

    if (
        mechanism_measure is generalized_intrinsic_difference
        # numerics: exact — screen for recomputation, never classify a tie.
        and abs(float(phi)) <= max(scores.GUARD, scores.REPORT_GUARD * selectivity)
        and selectivity
        and (system_partition or partitioned_repertoire is None)
        and hasattr(partition, "removed_edges")
    ):
        tables = _kernels.factor_tables(system)
        if not tables.exact_products:
            removed = partition.removed_edges()
            cause = direction == Direction.CAUSE
            sources, targets = (purview, mechanism) if cause else (mechanism, purview)
            inputs_map = tables.cause_inputs if cause else tables.effect_inputs
            reverse = cause and not system_partition
            active_severed = False
            for target in targets:
                inputs = inputs_map[target]
                for source in sources:
                    if source in inputs:
                        edge = (target, source) if reverse else (source, target)
                        if edge in removed:
                            active_severed = True
                            break
                if active_severed:
                    break
            if not active_severed:
                phi = 0.0
            else:
                law = scores.DirectionLaw(
                    system, direction, mechanism, purview, specified_state, selectivity
                )
                phi = law.loss(removed, reverse=reverse).raw_value()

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
        unit_labels=system.unit_labels,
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
    unit has k states contributes log₂ k, so in general the maximum is the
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

    Explicit measures bypass the configured fallback. Mechanism-level
    queries also support custom callables without a registered name.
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
    """Return the measures for a system analysis, by default the configured ones.

    Raises ``MeasureNotCompatibleError`` if the formalism does not accept one of
    them. A measure passed as an argument is checked by its registered name.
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
    """Return the measure of a mechanism's φ, by default the configured one.

    The configured measure must be one of the formalism's
    ``compatible_mechanism_measures``. A measure passed as an argument is not checked
    here, because system partitions are evaluated through the same entry point with
    the system measure's partition measure. :func:`_resolve_mip_measures` checks the
    measure passed for a mechanism's partition search.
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
    """Return the measures for a mechanism's partition search, by default the
    configured ones.

    ``mechanism_measure`` gives φ over each partition, and ``specification_measure``
    selects the specified states. Both are checked against the formalism.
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
    system: Any, specified_state: Any, *, shared_selection: Any = None, **kwargs: Any
) -> Any:
    """Find a mechanism's minimum partition for one specified state by the exact search
    of :mod:`~pyphi.formalism.iit4._mechanism_mip`.

    If that search gives no answer, evaluates every partition with
    :func:`pyphi.formalism.queries._find_mip_single_state`, whose keyword arguments
    this function takes. A ``MechanismFallbackWarning`` says so when the numbers of
    units are within the limits of the exact search.
    """
    mip = _mechanism_mip.find_mip(
        system,
        specified_state,
        kwargs["direction"],
        kwargs["mechanism"],
        kwargs["purview"],
        kwargs["repertoire"],
        kwargs["mechanism_measure"],
        selection=shared_selection,
    )
    if mip is None:
        from pyphi.formalism.queries import (
            _find_mip_single_state,  # pyright: ignore[reportPrivateUsage]
        )

        # Only this handoff starts the scalar search. Earlier mask probes
        # can still be resolved by another exact path or a pruning bound.
        mechanism, purview = kwargs["mechanism"], kwargs["purview"]
        direction = kwargs["direction"]
        sources, targets = direction.order(mechanism, purview)
        if config.formalism.iit.mip_search == "EXACT" and _mask_mip.supports(
            len(sources), len(targets)
        ):
            count = joint_partition_count(len(mechanism), len(purview))
            warnings.warn(
                f"The exact mechanism search could not certify a "
                f"{direction.name.lower()} MIP for {len(sources)} sources and "
                f"{len(targets)} targets. Falling back to enumeration of up to "
                f"{count:,} joint partitions for this specified state.",
                MechanismFallbackWarning,
                stacklevel=2,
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
    """Find the minimum partition of a mechanism over a purview.

    ``specification_measure`` selects the specified states and ``mechanism_measure``
    gives φ over each partition. When several states tie for the greatest intrinsic
    specification, each has its own minimum partition, and the state with the
    largest φ is selected (Albantakis et al. 2023, S1 Text). If ``state`` is given,
    only that state is evaluated.

    The partitions of the scheme are searched with
    :mod:`~pyphi.formalism.iit4._mechanism_mip` when it applies. Otherwise, and when
    ``partitions`` are given, every partition is evaluated.
    """
    if state is None:
        specified_states = system.intrinsic_specification(
            direction,
            mechanism,
            purview,
            specification_measure=specification_measure,
        ).ties
    else:
        specified_states = [state]

    if partitions is not None and len(specified_states) > 1:
        partitions = tuple(partitions)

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
        if len(specified_states) > 1:
            shared = _mechanism_mip.shared_zero_selection(
                system, direction, mechanism, purview, specified_states, repertoire
            )
            if shared is not None:
                find_single_state = partial(find_single_state, shared_selection=shared)

    # Specified-state ties are resolved positionally downstream, so
    # results must arrive in input order, not completion order.
    state_parallel_kwargs: dict[str, Any] = {**parallel_kwargs, "ordered": True}
    strategy = config.formalism.iit.state_tie_resolution
    assert strategy is not None, "STATE_TIE_RESOLUTION config must be set"
    selection = map_fold(
        partial(find_single_state, system),
        specified_states,
        folder=state_selection_fold(
            strategy=strategy,
            positive_beats_zero=config.formalism.iit.version != "IIT_3_0",
        ),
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

    ties = selection.ties
    for tie in ties:
        tie.set_state_ties(ties)
    return ties[0]


class _IIT4Formalism:
    """The computations and settings that the two versions of IIT 4.0 share."""

    name: ClassVar[str]
    applies_intrinsic_information_requirement: ClassVar[bool]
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

    def evaluate_mechanism(
        self,
        system: Any,
        direction: Any,
        mechanism: Any,
        purview: Any,
        **kwargs: Any,
    ) -> Any:
        """Find the minimum partition of a mechanism over a purview.

        The same as :func:`pyphi.formalism.queries.find_mip`, which also handles an empty
        purview and an unreachable state.

        Parameters
        ----------
        system : System
            The system in its current state.
        direction : Direction
            The direction to evaluate.
        mechanism, purview : tuple[int, ...]
            The mechanism and the purview.
        **kwargs
            Options of ``find_mip``.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis over the minimum partition.
        """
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
        """Find the minimum partition of a mechanism over a nonempty purview.

        :func:`pyphi.formalism.queries.find_mip` calls this once it has excluded the
        cases that need no search. See :func:`_find_mip_iit4`. The measures default to
        ``config.formalism.iit.mechanism_phi_measure`` and
        ``config.formalism.iit.specification_measure``.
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
        """Return φ of a mechanism over a purview for one given partition.

        See Albantakis et al. (2023), Eqs. 41 and 44.

        Parameters
        ----------
        system : System
            The system in its current state.
        direction : Direction
            The direction to evaluate.
        mechanism, purview : tuple[int, ...]
            The mechanism and the purview.
        partition : JointPartition
            The partition to evaluate.
        mechanism_measure : callable, optional
            The measure of φ. Defaults to
            ``config.formalism.iit.mechanism_phi_measure``.
        **kwargs
            ``state``, the specified state of the purview, which is required, and
            optionally the ``repertoire`` and ``partitioned_repertoire`` if already
            computed.

        Returns
        -------
        RepertoireIrreducibilityAnalysis
            The analysis over ``partition``, whether or not it is the minimum
            partition.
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
        """Compute φₛ, the system integrated information, and the minimum partition.

        Parameters
        ----------
        system : System
            The system in its current state.
        system_measure : callable, optional
            The system φ measure. Defaults to
            ``config.formalism.iit.system_phi_measure``.
        specification_measure : callable, optional
            The measure of intrinsic specification. Defaults to
            ``config.formalism.iit.specification_measure``.
        **kwargs
            Other options of :func:`pyphi.formalism.iit4.sia`.

        Returns
        -------
        SystemIrreducibilityAnalysis
            The analysis over the minimum partition.

        Raises
        ------
        MeasureNotCompatibleError
            If this version of IIT does not define one of the measures.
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
        """Compute the cause-effect structure of a system.

        Parameters
        ----------
        system : System
            The system in its current state.
        system_measure : callable, optional
            The system φ measure. Defaults to
            ``config.formalism.iit.system_phi_measure``.
        specification_measure : callable, optional
            The measure of intrinsic specification. Defaults to
            ``config.formalism.iit.specification_measure``.
        **kwargs
            Other options of :func:`pyphi.formalism.iit4.ces`.

        Returns
        -------
        CauseEffectStructure
            The system's distinctions and relations.

        Raises
        ------
        MeasureNotCompatibleError
            If this version of IIT does not define one of the measures.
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
class IIT4_2023Formalism(_IIT4Formalism):
    """IIT 4.0 as published in 2023, with φₛ = min(φ_c, φ_e).

    See Albantakis et al. (2023), Eq. 21. Use it to reproduce results computed with
    that version.
    """

    name: ClassVar[str] = "IIT_4_0_2023"
    applies_intrinsic_information_requirement: ClassVar[bool] = False


@dataclass(frozen=True)
class IIT4_2026Formalism(_IIT4Formalism):
    """IIT 4.0 as revised in 2026, with the intrinsic-information requirement.

    φₛ = min(φ_c, φ_e, ii(s)) (Mayner et al. 2026, Eq. 23), where ii(s) is the
    smallest of the intrinsic specification and the intrinsic differentiation of the
    specified cause and effect states (Eq. 13). The requirement is the only
    difference from :class:`IIT4_2023Formalism`. It applies to systems: the φ of a
    mechanism is that of Albantakis et al. (2023), Eqs. 41 and 44.
    """

    name: ClassVar[str] = "IIT_4_0_2026"
    applies_intrinsic_information_requirement: ClassVar[bool] = True
