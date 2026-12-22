# pyright: strict
# formalism/iit3/__init__.py
"""IIT 3.0 (Oizumi et al. 2014) algorithms.

Distribution-distance-based phi computation. Partition scheme:
``JOINT_BIPARTITION``. Compatible measures: ``EMD``, ``L1``, ``KLD``,
``ENTROPY_DIFFERENCE``, ``PSQ2``, ``MP2Q``, ``AID`` (absolute intrinsic
difference), ``ID`` (intrinsic difference).

The dispatch class :class:`IIT3Formalism` lives in :mod:`.formalism` and
calls back into this module's ``sia`` / ``ces`` / etc. for the actual
computation.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from more_itertools import collapse

from pyphi import conf
from pyphi import connectivity
from pyphi import numerics
from pyphi import utils
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.measures.ces import ces_distance
from pyphi.models import DirectedBipartition
from pyphi.models import Distinction
from pyphi.models import Distinctions
from pyphi.models import IIT3SystemIrreducibilityAnalysis
from pyphi.models import NullResultReason
from pyphi.models import ResolvedDistinctions
from pyphi.models import UnresolvedDistinctions
from pyphi.models import _null_sia  # pyright: ignore[reportPrivateUsage]
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.explanation import runner_up_from_candidates
from pyphi.parallel import map_reduce
from pyphi.partition import system_partition_types
from pyphi.relations import NullRelations
from pyphi.types import Mechanism
from pyphi.types import Purview

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels
    from pyphi.system import System

# Create a logger for this module.
log = logging.getLogger(__name__)


def _mech_cost(mechanism: Mechanism) -> int:
    return 1 << len(mechanism)


def _item_cost(item: tuple[Mechanism, Any, Any]) -> int:
    return 1 << len(item[0])


def _abs_phi(candidate: IIT3SystemIrreducibilityAnalysis) -> float:
    return abs(float(candidate.phi))


def _check_active_version(system: System) -> None:
    """Check the active version and the system's own background convention.

    Mechanism-level work dispatches through the *active* formalism, so
    calling these functions under another version would silently mix
    formalisms.
    """
    from pyphi.conf._field_routing import ConfigurationError
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.base import check_background_conditioning_compatible

    version = config.formalism.iit.version
    if version != "IIT_3_0":
        raise ConfigurationError(
            f"pyphi.formalism.iit3 functions dispatch mechanism-level work "
            f"through the active formalism, which is {version!r}; pin "
            f"IIT 3.0 first, e.g. with "
            f"pyphi.config.override(**pyphi.conf.presets.iit3)"
        )
    check_background_conditioning_compatible(
        FORMALISM_REGISTRY[version],
        system._resolved_background_conditioning(),  # pyright: ignore[reportPrivateUsage]
    )
    system._recheck_state()  # pyright: ignore[reportPrivateUsage]


def concept(
    system: System,
    mechanism: Mechanism,
    purviews: Iterable[Purview] | None = None,
    cause_purviews: Iterable[Purview] | None = None,
    effect_purviews: Iterable[Purview] | None = None,
    **kwargs: Any,
) -> Distinction:
    """Return the IIT 3.0 concept specified by a mechanism.

    A concept pairs the mechanism's maximally irreducible cause (its MIC) with
    its maximally irreducible effect (its MIE). The empty mechanism specifies
    the null concept.

    Parameters
    ----------
    system : System
        The system the mechanism belongs to.
    mechanism : tuple[int]
        The mechanism for which to determine the concept.
    purviews : tuple[tuple[int]], optional
        A list of purviews to consider.
    cause_purviews : tuple[tuple[int]], optional
        A list of cause purviews to consider, overriding ``purviews``.
    effect_purviews : tuple[tuple[int]], optional
        A list of effect purviews to consider, overriding ``purviews``.
    **kwargs : Any
        Passed to :func:`pyphi.formalism.queries.distinction`. ``parallel``,
        ``progress`` and the other keys of
        ``config.infrastructure.parallel_purview_evaluation`` override that
        option for the evaluation of the candidate purviews. Keywords that
        are not options of :func:`~pyphi.parallel.map_reduce` are ignored.

    Returns
    -------
    Distinction
        The concept of the given mechanism.
    """
    from pyphi.formalism.queries import distinction

    return distinction(
        system,
        mechanism,
        purviews=purviews,
        cause_purviews=cause_purviews,
        effect_purviews=effect_purviews,
        **kwargs,
    )


def _compute_distinctions(
    system: System,
    mechanisms: Iterable[Mechanism] | None = None,
    purviews: Iterable[Purview] | None = None,
    cause_purviews: Iterable[Purview] | None = None,
    effect_purviews: Iterable[Purview] | None = None,
    directions: Iterable[Direction] | None = None,
    only_positive_phi: bool = True,
    scope: Any | None = None,
    **kwargs: Any,
) -> Distinctions:
    """Compute the bag of distinctions for a system, restricted by the
    given mechanism / purview / direction filters or a :class:`CESScope`.

    Distinctions are computed over the mechanisms via
    :func:`pyphi.parallel.map_reduce`, so the ``parallel`` keyword and the
    other keys of ``config.infrastructure.parallel_distinction_evaluation``
    govern the work.

    Parameters
    ----------
    system : System
        The system for which to determine the
        :class:`~pyphi.models.distinctions.Distinctions`.
    mechanisms : tuple[tuple[int]], optional
        Restrict possible mechanisms to those in this list. If ``None``, the
        non-empty powerset of system nodes is used.
    purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    cause_purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    effect_purviews : tuple[tuple[int]], optional
        Same as in :func:`pyphi.formalism.iit3.concept`.
    directions : Iterable[Direction], optional
        Restrict possible directions to these.
    only_positive_phi : bool
        Whether to only return distinctions with positive φ (default
        ``True``).
    scope : CESScope, optional
        Declarative mechanism and purview scope. Cannot be combined with
        explicit ``mechanisms``, ``purviews``, ``cause_purviews``, or
        ``effect_purviews``.
    parallel : bool, optional
        Whether to compute distinctions in parallel. If given, overrides
        :data:`config.infrastructure.parallel_distinction_evaluation`.

    Returns
    -------
    Distinctions
        An :class:`~pyphi.models.UnresolvedDistinctions` over the surviving
        distinctions. It is unresolved because the active formalism's MICE search
        may return tied specified states; IIT 3.0 callers route through
        ``ces_distance``, which accepts the base distinctions unchanged.
    """
    # Reuse the same filters for mechanism enumeration and every worker.
    directions = Direction.both() if directions is None else tuple(directions)
    if kwargs:
        conf.reject_unknown_kwargs("distinctions", kwargs)
    purview_scope: Any = None
    total = None
    if scope is not None:
        from pyphi.scope import enumerate_scoped_mechanisms
        from pyphi.scope import resolve_scope

        scope = resolve_scope(scope, system.unit_labels)
        if any(
            arg is not None
            for arg in (mechanisms, purviews, cause_purviews, effect_purviews)
        ):
            raise ValueError(
                "scope cannot be combined with explicit mechanisms, purviews, "
                "cause_purviews, or effect_purviews"
            )
        mechanisms = enumerate_scoped_mechanisms(
            system,
            scope,
            directions=directions,
            only_positive_phi=only_positive_phi,
        )
        total = len(mechanisms)
        if not scope.purviews_unconstrained:
            purview_scope = scope
    elif mechanisms is None:
        mechanisms = list(utils.powerset(system.unit_indices, nonempty=True))
        total = len(mechanisms)
    else:
        with contextlib.suppress(TypeError):
            # ``mechanisms`` may be a generator; the TypeError is suppressed.
            total = len(mechanisms)  # pyright: ignore[reportArgumentType]

    if purviews is not None or cause_purviews is not None or effect_purviews is not None:
        from pyphi.formalism.queries import (
            _directional_purviews,  # pyright: ignore[reportPrivateUsage]
        )

        cause_purviews, effect_purviews = _directional_purviews(
            system, purviews, cause_purviews, effect_purviews
        )

    def compute_concept(mechanism: Mechanism, **kw: Any) -> Any:
        p_scope = kw.pop("purview_scope", None)
        if p_scope is not None:
            for direction, key in (
                (Direction.CAUSE, "cause_purviews"),
                (Direction.EFFECT, "effect_purviews"),
            ):
                if direction not in directions:
                    continue
                axis = p_scope.purview_axis(direction, mechanism)
                if axis.unconstrained:
                    continue
                candidates = axis._potential_purviews(system, direction, mechanism)
                if only_positive_phi and not candidates:
                    return None
                kw[key] = candidates
        return concept(system, mechanism, **kw, progress=False)

    reduce_func = _only_positive_phi if only_positive_phi else _any_phi
    parallel_kwargs: dict[str, Any] = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_distinction_evaluation), **kwargs
    )
    concepts: Any = map_reduce(
        compute_concept,
        mechanisms,
        map_kwargs={
            "cause_purviews": cause_purviews,
            "effect_purviews": effect_purviews,
            "purview_scope": purview_scope,
        },
        reduce_func=reduce_func,
        desc="Computing distinctions",
        total=total,
        # Larger mechanisms span larger cause/effect repertoires; a cheap
        # directional proxy for per-mechanism cost.
        size_func=_mech_cost,
        **parallel_kwargs,
    )
    # ``find_mice`` may return tied specified states under the active
    # formalism (IIT 4.0 in particular), so the conservative answer is
    # ``UnresolvedDistinctions``. Callers in IIT 4.0 phi_structure
    # immediately call ``resolve_congruence``; IIT 3.0 callers route
    # through ``ces_distance`` which accepts the base ``Distinctions``.
    return UnresolvedDistinctions(concepts, scope=scope, config=config.snapshot())


def ces(
    system: System,
    *,
    sia: IIT3SystemIrreducibilityAnalysis | None = None,
    distinctions: Distinctions | None = None,
    scope: Any | None = None,
    sia_kwargs: dict[str, Any] | None = None,
    distinctions_kwargs: dict[str, Any] | None = None,
) -> CauseEffectStructure:
    """Compute the cause-effect structure of a system under IIT 3.0.

    Returns a :class:`CauseEffectStructure` wrapping the SIA, the resolved
    distinctions, and an empty :class:`NullRelations` (IIT 3.0 does not
    define relations between distinctions).

    Pass ``sia=`` or ``distinctions=`` to reuse pre-computed values, or
    ``scope=`` (a :class:`~pyphi.scope.CESScope`) to compute a scoped
    subset of mechanisms and purviews.
    """
    import time

    from pyphi.provenance import stamp_wall_time

    _check_active_version(system)
    start = time.perf_counter()
    sia_kwargs_dict: dict[str, Any] = dict(sia_kwargs or {})
    distinctions_kwargs_dict: dict[str, Any] = dict(distinctions_kwargs or {})

    resolved_scope: Any = None
    if scope is not None:
        from pyphi.scope import _normalize_scope  # pyright: ignore[reportPrivateUsage]

        resolved_scope = _normalize_scope(scope, system.unit_labels)
        if distinctions is not None:
            raise ValueError("cannot pass both distinctions and scope")

    system._check_precomputed(  # pyright: ignore[reportPrivateUsage]
        sia=sia, distinctions=distinctions
    )
    if sia is None:
        sia = _sia(system, **sia_kwargs_dict)
    if distinctions is None:
        cached = sia.distinctions
        if (
            cached is not None
            and not distinctions_kwargs_dict
            and resolved_scope is None
        ):
            distinctions = cached
        else:
            if resolved_scope is not None:
                distinctions_kwargs_dict["scope"] = resolved_scope
            distinctions = _compute_distinctions(system, **distinctions_kwargs_dict)

    if not isinstance(distinctions, ResolvedDistinctions):
        distinctions = ResolvedDistinctions(distinctions)

    result = CauseEffectStructure(
        sia=sia,
        distinctions=distinctions,
        relations=NullRelations(),
        scope=resolved_scope,
    )
    return stamp_wall_time(result, time.perf_counter() - start)


def _only_positive_phi(concepts: Iterable[Any]) -> list[Distinction]:
    return list(filter(None, cast(Iterable[Distinction | None], collapse(concepts))))


def _any_phi(concepts: Iterable[Any]) -> list[Distinction]:
    return list(cast(Iterable[Distinction], collapse(concepts)))


def conceptual_info(system: System, **kwargs: Any) -> float:
    """Return the conceptual information for a :class:`~pyphi.system.System`.

    This is the distance from the system's
    :class:`~pyphi.models.distinctions.Distinctions` to the null concept.
    """
    _check_active_version(system)
    ci = ces_distance(
        _compute_distinctions(system, **kwargs), ResolvedDistinctions(()), system=system
    )
    return round(ci, config.numerics.precision)


def _compute_partitioned_concept(
    item: tuple[Mechanism, Any, Any], *, system: System
) -> Distinction:
    """Compute one mechanism's distinction on a partitioned system, reusing
    any direction unaffected by the cut."""
    mechanism, reused_cause, reused_effect = item
    if reused_cause is not None and reused_effect is not None:
        return Distinction(mechanism=mechanism, cause=reused_cause, effect=reused_effect)
    if reused_cause is not None:
        effect = system.find_mice(Direction.EFFECT, mechanism, progress=False)
        return Distinction(mechanism=mechanism, cause=reused_cause, effect=effect)
    if reused_effect is not None:
        cause = system.find_mice(Direction.CAUSE, mechanism, progress=False)
        return Distinction(mechanism=mechanism, cause=cause, effect=reused_effect)
    return concept(system, mechanism, progress=False)


def _compute_partitioned_distinctions(
    partitioned_system: System,
    mechanisms: Iterable[Mechanism],
    unpartitioned_ces: Distinctions,
    cut_matrix: Any,
    **kwargs: Any,
) -> Distinctions:
    """Compute a partitioned system's distinctions, reusing any unpartitioned
    MIC (when no edge entering the mechanism is cut) or MIE (when no edge
    leaving the mechanism is cut)."""
    uncut_by_mech: dict[Mechanism, Distinction] = {
        d.mechanism: d for d in cast(Iterable[Distinction], unpartitioned_ces)
    }
    items: list[tuple[Mechanism, Any, Any]] = []
    for m in mechanisms:
        d = uncut_by_mech.get(m)
        reused_cause: Any = (
            d.cause
            if d is not None and d.cause is not None and not cut_matrix[:, m].any()
            else None
        )
        reused_effect: Any = (
            d.effect
            if d is not None and d.effect is not None and not cut_matrix[m, :].any()
            else None
        )
        items.append((m, reused_cause, reused_effect))
    parallel_kwargs: dict[str, Any] = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_distinction_evaluation), **kwargs
    )
    concepts: Any = map_reduce(
        _compute_partitioned_concept,
        items,
        map_kwargs={"system": partitioned_system},
        reduce_func=_only_positive_phi,
        desc="Computing distinctions",
        total=len(items),
        size_func=_item_cost,
        **parallel_kwargs,
    )
    return UnresolvedDistinctions(concepts, config=config.snapshot())


def evaluate_partition(
    partition: DirectedBipartition,
    unpartitioned_system: System,
    unpartitioned_ces: Distinctions,
    **kwargs: Any,
) -> IIT3SystemIrreducibilityAnalysis:
    """Compute the system irreducibility for a given partition.

    The partition is applied to the system, the partitioned system's
    distinctions are computed, and φ is the CES distance
    (:func:`pyphi.measures.ces.ces_distance`) between the unpartitioned and
    partitioned distinctions.

    Parameters
    ----------
    partition : DirectedBipartition
        The partition to evaluate.
    unpartitioned_system : System
        The system without a partition applied.
    unpartitioned_ces : Distinctions
        The cause-effect structure of the unpartitioned system.
    **kwargs : Any
        Passed to ``_compute_distinctions``, which computes the partitioned
        system's distinctions, with ``progress`` defaulting to ``False``.
        These include ``purviews``, ``cause_purviews`` and
        ``effect_purviews``, which restrict the purviews as in
        :func:`concept`, and ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_distinction_evaluation``, which
        override that option for the evaluation of the mechanisms. A keyword
        that is neither a parameter of ``_compute_distinctions`` nor an
        option of :func:`~pyphi.parallel.map_reduce` is ignored.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        The Φ analysis for that partition.
    """
    log.debug("Evaluating %s...", partition)

    partitioned_system = unpartitioned_system.apply_partition(partition)

    unpart_mechs = unpartitioned_ces.mechanisms
    if config.formalism.iit.assume_partitions_cannot_create_new_concepts:
        mechanisms: list[Mechanism] = list(unpart_mechs)
    else:
        # Mechanisms can only produce concepts if they were concepts in the
        # original system, or the partition splits the mechanism. Sort
        # deterministically by (order, indices) so partitioned distinctions
        # do not depend on PYTHONHASHSEED.
        part_mechs = cast(Iterable[Mechanism], partitioned_system.partitioned_mechanisms)
        mechanisms = sorted(
            set(unpart_mechs) | set(part_mechs),
            key=lambda m: (len(m), m),
        )

    kwargs = {"progress": False, **kwargs}
    can_reuse_directions = (
        kwargs.get("only_positive_phi", True)
        and kwargs.get("purviews") is None
        and kwargs.get("cause_purviews") is None
        and kwargs.get("effect_purviews") is None
        and kwargs.get("directions") is None
    )
    if can_reuse_directions:
        cut_matrix = partition.cut_matrix(unpartitioned_system.substrate.size)
        partitioned_ces = _compute_partitioned_distinctions(
            partitioned_system,
            mechanisms,
            unpartitioned_ces,
            cut_matrix,
            **kwargs,
        )
    else:
        partitioned_ces = _compute_distinctions(partitioned_system, mechanisms, **kwargs)

    log.debug("Finished evaluating %s.", partition)

    phi_ = ces_distance(unpartitioned_ces, partitioned_ces, system=unpartitioned_system)

    return IIT3SystemIrreducibilityAnalysis(
        phi=phi_,
        partitioned_distinctions=partitioned_ces,
        partition=partitioned_system.partition,
        unit_indices=unpartitioned_system.unit_indices,
        unit_labels=unpartitioned_system.substrate.unit_labels,
        current_state=unpartitioned_system.proper_state,
    )


def sia_partitions(
    nodes: tuple[int, ...], unit_labels: UnitLabels | None = None
) -> list[DirectedBipartition]:
    """Return all Φ cuts for the given nodes.

    The scheme is chosen by the
    :const:`config.formalism.iit.system_partition_scheme` option, which for IIT
    3.0 must be one of the schemes in
    :attr:`IIT3Formalism.compatible_system_partition_schemes`
    (``DIRECTED_BIPARTITION`` or ``DIRECTED_BIPARTITION_CUT_ONE``); any other
    value raises :class:`ValueError`.

    Parameters
    ----------
    nodes : tuple[int]
        The node indices to partition.
    unit_labels : UnitLabels, optional
        Enables printing the partition with labels.

    Returns
    -------
    list[DirectedBipartition]
        All unidirectional partitions.

    Raises
    ------
    ValueError
        If the configured system partition scheme is not compatible with IIT
        3.0.
    """
    scheme = config.formalism.iit.system_partition_scheme
    from pyphi.formalism.iit3.formalism import IIT3Formalism

    valid = IIT3Formalism.compatible_system_partition_schemes
    if valid is not None and scheme not in valid:
        raise ValueError(
            "IIT 3.0 calculations must use one of the following system "
            f"partition schemes: {sorted(valid)}; got {scheme}"
        )
    scheme_fn: Any = system_partition_types[config.formalism.iit.system_partition_scheme]
    return list(scheme_fn(nodes, unit_labels=unit_labels))


def _ces(system: System, **kwargs: Any) -> Distinctions:
    """Compute the unpartitioned :class:`~pyphi.models.distinctions.Distinctions`
    using the partition-evaluation parallel settings.
    """
    kwargs = {**dict(config.infrastructure.parallel_partition_evaluation), **kwargs}
    return _compute_distinctions(system, **kwargs)


def _has_zero_phi(analysis: IIT3SystemIrreducibilityAnalysis) -> bool:
    """Return whether a partition's Φ is zero up to the configured precision."""
    return numerics.eq(analysis.phi, 0)


def _sia_map_reduce(
    cuts: Iterable[DirectedBipartition],
    system: System,
    unpartitioned_ces: Distinctions,
    **kwargs: Any,
) -> IIT3SystemIrreducibilityAnalysis:
    """Evaluate the partitions and select the minimum information partition.

    The minimum information partition is the partition of smallest |Φ|;
    partitions tied at that magnitude are resolved by
    ``config.formalism.iit.sia_tie_resolution``
    (:func:`pyphi.resolve_ties.iit3_sias`).

    Parameters
    ----------
    cuts : Iterable[DirectedBipartition]
        The candidate system partitions.
    system : System
        The unpartitioned system.
    unpartitioned_ces : Distinctions
        The distinctions of the unpartitioned system.
    **kwargs
        Options of :func:`~pyphi.parallel.map_reduce`.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        The analysis of the minimum information partition, carrying the
        partitions tied with it and, when every partition was evaluated, the
        runner-up.

    Notes
    -----
    The sweep stops at the first partition whose Φ is zero: no partition has
    a smaller |Φ|, so the remaining ones cannot change the result. It does
    not stop at a negative Φ (possible only with
    ``ces_measure="SUM_SMALL_PHI"``), because a later partition can have a
    smaller magnitude; stopping there would make the selected partition
    depend on the order of evaluation.
    """
    from pyphi import resolve_ties

    kwargs = {**dict(config.infrastructure.parallel_partition_evaluation), **kwargs}
    null = _null_sia(system, reasons=[NullResultReason.NO_VALID_PARTITIONS])
    cut_list = list(cuts)
    candidates: Any = map_reduce(
        evaluate_partition,
        cut_list,
        map_kwargs={
            "unpartitioned_system": system,
            "unpartitioned_ces": unpartitioned_ces,
        },
        shortcircuit_func=_has_zero_phi,
        desc="Evaluating cuts",
        **kwargs,
    )
    if not candidates:
        return null
    ties = tuple(resolve_ties.iit3_sias(candidates, default=null))
    if not ties:
        return null
    winner: IIT3SystemIrreducibilityAnalysis = ties[0]
    # A short-circuited sweep evaluated only a prefix of the cuts, so its
    # next-best candidate is not the runner-up over all of them.
    if len(candidates) == len(cut_list):
        winner.runner_up = runner_up_from_candidates(
            candidates,
            abs(float(winner.phi)),
            key=_abs_phi,
        )
    # Capture the peers tied at the minimal |Φ| before any lex-based
    # tiebreaker collapses the set to a single winner. Skip the redundant pass
    # when the active strategy is already ``"NONE"``.
    strategy = config.formalism.iit.sia_tie_resolution
    phi_ties = (
        ties
        if strategy == "NONE"
        else tuple(resolve_ties.iit3_sias(candidates, strategy="NONE", default=null))
    )
    winner.set_ties(list(phi_ties) if len(phi_ties) > 1 else [winner])
    return winner


def _sia(system: System, **kwargs: Any) -> IIT3SystemIrreducibilityAnalysis:
    """Return the minimal information partition of a system.

    Φ is necessarily zero, and a null analysis is returned immediately, when the
    system is empty, is not strongly connected, or is a single micro element
    with no self-loop (or with a self-loop but
    ``config.formalism.iit.single_micro_units_with_selfloops_have_phi`` unset).
    Otherwise the unpartitioned distinctions are computed once, every system
    partition is evaluated, and the partition of minimum φ is selected.

    Parameters
    ----------
    system : System
        The candidate set of nodes.
    **kwargs
        Options of the partition evaluation's
        :func:`~pyphi.parallel.map_reduce` (``parallel``, ``progress``, ...).
        Any other name raises ``TypeError``.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        A nested structure containing all the data from the intermediate
        calculations. The top level contains the basic irreducibility
        information for the given system.
    """
    conf.reject_unknown_kwargs("sia", kwargs)
    _check_active_version(system)

    log.info("Calculating big-phi data for %s...", system)

    # Check for degenerate cases
    # =========================================================================
    # Phi is necessarily zero if the system is:
    #   - not strongly connected;
    #   - empty;
    #   - an elementary micro mechanism (i.e. no nontrivial bipartitions).
    # So in those cases we immediately return a null SIA.
    if not system:
        log.info("System %s is empty; returning null SIA immediately.", system)
        return _null_sia(system, reasons=[NullResultReason.NO_SYSTEM])

    if not connectivity.is_strong(system.cm, system.unit_indices):
        log.info(
            "%s is not strongly connected; returning null SIA immediately.",
            system,
        )
        return _null_sia(system, reasons=[NullResultReason.NO_STRONG_CONNECTIVITY])

    # Handle elementary micro mechanism cases.
    # Single macro element systems have nontrivial bipartitions because their
    #   bipartitions are over their micro elements.
    if len(system.partition_indices) == 1:
        unit = system.unit_indices[0]
        # If the unit lacks a self-loop, phi is trivially zero.
        if not system.cm[unit, unit]:
            log.info(
                "Single micro unit %s without self-loop cannot have "
                "phi; returning null SIA immediately.",
                system,
            )
            return _null_sia(system, reasons=[NullResultReason.MONAD_WITH_NO_SELFLOOP])
        # Even if the unit has a self-loop, we may still define phi to be zero.
        if not config.formalism.iit.single_micro_units_with_selfloops_have_phi:
            log.info(
                "Single micro unit %s with self-loop cannot have "
                "phi; returning null SIA immediately.",
                system,
            )
            return _null_sia(
                system,
                reasons=[NullResultReason.MONAD_WITH_SELFLOOP_DEFINED_TO_BE_ZERO_PHI],
            )
    # =========================================================================

    log.debug("Finding unpartitioned Distinctions...")
    unpartitioned_ces = _ces(system, progress=kwargs.get("progress"))

    if not unpartitioned_ces:
        log.info("Empty unpartitioned Distinctions; returning null SIA immediately.")
        # Short-circuit if there are no concepts in the unpartitioned CES.
        return _null_sia(system, reasons=[NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE])

    log.debug("Found unpartitioned Distinctions.")

    # TODO: move this into sia_bipartitions?
    # Only True if SINGLE_MICRO_NODES...=True, no?
    if len(system.partition_indices) == 1:
        cuts = [
            DirectedBipartition(
                Direction.EFFECT,
                system.partition_indices,
                system.partition_indices,
                system.partition_unit_labels,
            )
        ]
    else:
        cuts = sia_partitions(system.partition_indices, system.partition_unit_labels)

    result = _sia_map_reduce(cuts, system, unpartitioned_ces, **kwargs)

    # Attach the unpartitioned distinctions already computed above so that
    # ``ces`` can reuse them rather than recomputing. They are a property of
    # the system and state, not of the partition, so every phi-tied peer
    # shares the same CES; attaching it across the tie set keeps the
    # alternatives comparable under ``__eq__`` (which compares distinctions).
    for peer in result.ties:
        peer.distinctions = unpartitioned_ces

    if config.infrastructure.clear_system_caches_after_computing_sia:
        log.debug("Clearing system caches.")
        system.clear_caches()

    log.info("Finished calculating big-phi data for %s.", system)

    return result


sia = _sia


def phi(system: System) -> float:
    """Return the Φ value of a system."""
    return sia(system).phi
