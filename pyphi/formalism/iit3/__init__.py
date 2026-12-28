# pyright: strict
# formalism/iit3/__init__.py
"""IIT 3.0, the version of the theory of Oizumi et al. (2014).

To analyze a system under this version, call :func:`pyphi.analyze` with
``formalism="IIT_3_0"``. The functions here compute the steps of that analysis.
Before you call them, select the version and its settings with
``pyphi.config.override(**pyphi.iit3)``.

A mechanism specifies a *concept* if its cause and effect are both irreducible
(φ > 0). The concepts of a system are its cause-effect structure; IIT 3.0 has no
relations. Φ is the distance between this structure before and after the minimum
information partition of the system, the partition that makes the least
difference.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from pyphi import conf
from pyphi import connectivity
from pyphi import numerics
from pyphi._selection import iit3_system_partition_fold
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.formalism._distinctions import compute_distinctions as _compute_distinctions
from pyphi.formalism.queries import distinction
from pyphi.measures.ces import _ground_distance  # pyright: ignore[reportPrivateUsage]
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
from pyphi.parallel import FilterFold
from pyphi.parallel import map_fold
from pyphi.partition import system_partition_types
from pyphi.relations import NullRelations
from pyphi.types import Mechanism
from pyphi.types import Purview

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels
    from pyphi.system import System

# Create a logger for this module.
log = logging.getLogger(__name__)


def _item_cost(item: tuple[Mechanism, Any, Any]) -> int:
    return 1 << len(item[0])


def _check_active_version(system: System) -> None:
    """Raise an error if IIT 3.0 is not selected or the system does not fit it.

    The analyses of mechanisms follow the version in the configuration, so with
    another one selected the results would mix two versions of IIT. The system must
    condition on its background units as IIT 3.0 does.
    """
    from pyphi.conf._field_routing import ConfigurationError
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.base import check_background_conditioning_compatible

    version = config.formalism.iit.version
    if version != "IIT_3_0":
        raise ConfigurationError(
            f"The functions of pyphi.formalism.iit3 need the settings of IIT 3.0, but "
            f"the selected version is {version!r}. Call them inside "
            f"`with pyphi.config.override(**pyphi.iit3):`."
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
    """Return the concept that a mechanism specifies.

    It consists of the mechanism's maximally irreducible cause and its maximally
    irreducible effect, and its φ is the smaller of theirs. The mechanism does not
    specify a concept if this is 0. The object returned is then false in a condition
    such as ``if concept:``.

    Parameters
    ----------
    system : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for the cause and for the effect. By default, all
        those in the system.
    cause_purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for the cause, in place of ``purviews``.
    effect_purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider for the effect, in place of ``purviews``.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_purview_evaluation`` override that
        option. Other names are ignored.

    Returns
    -------
    Distinction
        The concept.

    Raises
    ------
    ConfigurationError
        If IIT 3.0 is not the selected version.
    """
    _check_active_version(system)
    return distinction(
        system,
        mechanism,
        purviews=purviews,
        cause_purviews=cause_purviews,
        effect_purviews=effect_purviews,
        **kwargs,
    )


def ces(
    system: System,
    *,
    sia: IIT3SystemIrreducibilityAnalysis | None = None,
    distinctions: Distinctions | None = None,
    scope: Any | None = None,
    sia_kwargs: dict[str, Any] | None = None,
    distinctions_kwargs: dict[str, Any] | None = None,
) -> CauseEffectStructure:
    """Return the cause-effect structure of a system.

    It contains the system's concepts and the analysis that gives its Φ.

    Parameters
    ----------
    system : System
        The system.
    sia : IIT3SystemIrreducibilityAnalysis, optional
        The analysis of the system, if already computed.
    distinctions : Distinctions, optional
        The concepts of the system, if already computed.
    scope : CESScope, optional
        The mechanisms and purviews to consider. All of them by default. This
        limits the concepts in the result; Φ is still that of the system.
    sia_kwargs : dict, optional
        Arguments for :func:`sia`.
    distinctions_kwargs : dict, optional
        Options for computing the concepts, such as ``mechanisms`` or ``parallel``.

    Returns
    -------
    CauseEffectStructure
        The structure. It has no relations.

    Raises
    ------
    ConfigurationError
        If IIT 3.0 is not the selected version.
    ValueError
        If both ``distinctions`` and ``scope`` are given, or ``sia`` or
        ``distinctions`` belongs to another system or other settings.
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


def conceptual_info(system: System, **kwargs: Any) -> float:
    """Return the conceptual information of a system.

    This is the distance between its concepts and a structure without concepts,
    as measured by ``config.formalism.iit.ces_measure``.

    Parameters
    ----------
    system : System
        The system.
    **kwargs
        Options for computing the concepts, such as ``mechanisms`` or ``parallel``.

    Raises
    ------
    ConfigurationError
        If IIT 3.0 is not the selected version.
    """
    _check_active_version(system)
    return ces_distance(
        _compute_distinctions(system, **kwargs), ResolvedDistinctions(()), system=system
    )


def _compute_partitioned_concept(
    item: tuple[Mechanism, Any, Any], *, system: System
) -> Distinction:
    """Return the concept of one mechanism in a partitioned system.

    The cause or effect is reused from the intact system where it is given.
    """
    mechanism, reused_cause, reused_effect = item
    if reused_cause is not None and reused_effect is not None:
        return Distinction(mechanism=mechanism, cause=reused_cause, effect=reused_effect)
    if reused_cause is not None:
        effect = system.find_mice(Direction.EFFECT, mechanism, progress=False)
        return Distinction(mechanism=mechanism, cause=reused_cause, effect=effect)
    if reused_effect is not None:
        cause = system.find_mice(Direction.CAUSE, mechanism, progress=False)
        return Distinction(mechanism=mechanism, cause=cause, effect=reused_effect)
    return distinction(system, mechanism, progress=False)


def _compute_partitioned_distinctions(
    partitioned_system: System,
    mechanisms: Iterable[Mechanism],
    unpartitioned_ces: Distinctions,
    cut_matrix: Any,
    **kwargs: Any,
) -> Distinctions:
    """Return the concepts of a partitioned system.

    A mechanism's cause is the same as in the intact system if the partition severs
    no input to the mechanism, and its effect is the same if it severs no output.
    """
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
    concepts: Any = map_fold(
        _compute_partitioned_concept,
        items,
        folder=FilterFold(bool),
        map_kwargs={"system": partitioned_system},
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
    """Return the irreducibility analysis of a system for one partition.

    Its ``phi`` is the distance between the concepts of the system before and after
    the partition, as measured by ``config.formalism.iit.ces_measure``. :func:`sia`
    finds the partition that makes the least difference.

    Parameters
    ----------
    partition : DirectedBipartition
        The partition.
    unpartitioned_system : System
        The system before the partition.
    unpartitioned_ces : Distinctions
        Its concepts.
    **kwargs
        Options for computing the concepts of the partitioned system, such as
        ``purviews`` (see :func:`concept`) or ``parallel``.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        The analysis for this partition.

    Raises
    ------
    ConfigurationError
        If IIT 3.0 is not the selected version.
    """
    _check_active_version(unpartitioned_system)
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
    """Return the partitions of a system that are evaluated to find its Φ.

    Each severs the connections from one part of the units to the others, in one
    direction. ``config.formalism.iit.system_partition_scheme`` determines which
    are included.

    Parameters
    ----------
    nodes : tuple[int, ...]
        The unit indices of the system.
    unit_labels : UnitLabels, optional
        Labels for displaying the partitions.

    Returns
    -------
    list[DirectedBipartition]
        The partitions.

    Raises
    ------
    ValueError
        If the option is neither ``"DIRECTED_BIPARTITION"`` nor
        ``"DIRECTED_BIPARTITION_CUT_ONE"``.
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


def _has_zero_phi(analysis: IIT3SystemIrreducibilityAnalysis) -> bool:
    """Return whether Φ is 0 up to rounding error for a partition."""
    return numerics.eq(analysis.phi, 0)


def _sia_map_reduce(
    cuts: Iterable[DirectedBipartition],
    system: System,
    unpartitioned_ces: Distinctions,
    **kwargs: Any,
) -> IIT3SystemIrreducibilityAnalysis:
    """Return the analysis for the minimum information partition of a system.

    This is the partition whose Φ is closest to 0.
    ``config.formalism.iit.sia_tie_resolution`` determines what happens if several
    tie (:func:`pyphi.resolve_ties.iit3_sias`).

    Parameters
    ----------
    cuts : Iterable[DirectedBipartition]
        The partitions to evaluate.
    system : System
        The system before any partition.
    unpartitioned_ces : Distinctions
        Its concepts.
    **kwargs
        Options of :func:`~pyphi.parallel.map_reduce`, which take the place of
        those in ``config.infrastructure.parallel_partition_evaluation``.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        The analysis. It records the partitions that tie and, if all of them were
        evaluated, the partition with the next larger Φ.

    Notes
    -----
    The search stops at the first partition with Φ = 0, because no other can be
    closer to 0. It does not stop at a negative Φ, which is possible with
    ``ces_measure="SUM_SMALL_PHI"``.
    """
    options = conf.parallel_kwargs(
        config.infrastructure.parallel_partition_evaluation, **kwargs
    )
    options.pop("ordered", None)
    # The concepts are computed again for every partition, so one partition is
    # enough work for a process, and a few of them are worth distributing.
    options["chunksize"] = 1
    options["sequential_threshold"] = min(options["sequential_threshold"], 8)
    null = _null_sia(system, reasons=[NullResultReason.NO_VALID_PARTITIONS])
    total = len(cuts) if isinstance(cuts, Sequence) else None
    strategy = config.formalism.iit.sia_tie_resolution
    strategy_names = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    lex_key = None
    if "PARTITION_LEX" in strategy_names:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(system)
    fold = iit3_system_partition_fold(
        strategy=strategy,
        default=null,
        lex_key=lex_key,
    )
    selection = map_fold(
        evaluate_partition,
        cuts,
        folder=fold,
        map_kwargs={
            "unpartitioned_system": system,
            "unpartitioned_ces": unpartitioned_ces,
            "parallel": kwargs.get("parallel"),
        },
        ordered=True,
        total=total,
        shortcircuit_func=_has_zero_phi,
        desc="Evaluating cuts",
        **options,
    )
    if selection.evaluated == 0 or not selection.ties:
        return null
    winner: IIT3SystemIrreducibilityAnalysis = selection.ties[0]
    # A short-circuited sweep evaluated only a prefix of the cuts, so its
    # next-best candidate is not the runner-up over all of them.
    if selection.complete:
        winner.runner_up = selection.runner_up
    phi_ties = selection.phi_ties
    winner.set_ties(list(phi_ties) if len(phi_ties) > 1 else [winner])
    return winner


def _sia(system: System, **kwargs: Any) -> IIT3SystemIrreducibilityAnalysis:
    """Return the irreducibility analysis of a system, with its Φ.

    Φ is the distance between the concepts of the system before and after its minimum
    information partition, as measured by ``config.formalism.iit.ces_measure``.

    Parameters
    ----------
    system : System
        The system.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_partition_evaluation`` override that
        option.

    Returns
    -------
    IIT3SystemIrreducibilityAnalysis
        The analysis for the minimum information partition. Its ``distinctions``
        are the concepts of the system.

    Raises
    ------
    ConfigurationError
        If IIT 3.0 is not the selected version.
    TypeError
        If any other option is given.

    Notes
    -----
    Φ is 0, and no partition is evaluated, if the system is empty, is not strongly
    connected or has no concepts. The same holds for a single unit that has no
    connection to itself. If it has one, Φ is also defined as 0 unless
    ``config.formalism.iit.single_micro_units_with_selfloops_have_phi`` is True. The
    ``reasons`` of the analysis say which of these applies.
    """
    from pyphi.formalism._reuse import record_search

    return record_search(system, _search_sia(system, **kwargs))


def _search_sia(system: System, **kwargs: Any) -> IIT3SystemIrreducibilityAnalysis:
    """Return what :func:`sia` returns, without the record of the system it describes."""
    conf.reject_unknown_kwargs("sia", kwargs)
    _check_active_version(system)
    if config.formalism.iit.ces_measure == "EMD":
        # Raise an error now, not after the concepts have been computed.
        _ground_distance()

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
    unpartitioned_ces = _compute_distinctions(
        system, parallel=kwargs.get("parallel"), progress=kwargs.get("progress")
    )

    if not unpartitioned_ces:
        log.info("Empty unpartitioned Distinctions; returning null SIA immediately.")
        # Short-circuit if there are no concepts in the unpartitioned CES.
        return _null_sia(system, reasons=[NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE])

    log.debug("Found unpartitioned Distinctions.")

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
    """Return the Φ of a system.

    Use :func:`sia` for the partition and the concepts that it is computed from.

    Parameters
    ----------
    system : System
        The system.
    """
    return sia(system).phi
