"""φ, causes, effects and distinctions, as each version of IIT defines them.

``config.formalism.iit.version`` selects the version. The methods of
:class:`~pyphi.system.System` call these functions, which take measures as objects and
not by name. Where a parameter has the type ``Any``, units can be given as indices or
labels in any order. Otherwise they are indices in ascending order.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple

import numpy as np

from pyphi import conf
from pyphi import resolve_ties
from pyphi import utils
from pyphi import validate
from pyphi._units import unit_groups
from pyphi.conf import config
from pyphi.conf.constraints import incompatibility
from pyphi.core import repertoire_algebra as ra
from pyphi.cost import partition_sweep_count
from pyphi.direction import Direction
from pyphi.exceptions import MeasureNotCompatibleError
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models import Distinction
from pyphi.models import JointPartition
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.models import fmt
from pyphi.models.explanation import NullResultReason
from pyphi.models.partitions import concise_partition
from pyphi.models.state_specification import StateSpecification
from pyphi.parallel import _workers
from pyphi.parallel import map_reduce
from pyphi.partition import mechanism_partitions
from pyphi.provenance import stamp_wall_time
from pyphi.types import Mechanism
from pyphi.types import Purview

from ._partition_search import search_partitions
from ._ranking import mechanism_criterion
from .base import FORMALISM_REGISTRY
from .iit4._phi_terms import TargetFactors

if TYPE_CHECKING:
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis
    from pyphi.system import System

type PurviewAnalyses = tuple[Sequence[Any], Sequence[float]]

_RESULT_TYPES: dict[Direction, type[MaximallyIrreducibleCauseOrEffect]] = {
    Direction.CAUSE: MaximallyIrreducibleCause,
    Direction.EFFECT: MaximallyIrreducibleEffect,
}


# ---- one partition ----


def check_state(
    system: System, direction: Direction, purview: Purview, state: Any
) -> None:
    """Raise an error if ``state`` does not specify a state of this cause or effect."""
    if not isinstance(state, StateSpecification):
        raise TypeError(
            "IIT 4.0 needs `state` to be a specified state, a StateSpecification such "
            f"as the `specified_state` of a result; got {type(state).__name__}"
        )
    if (state.direction, tuple(state.purview)) != (direction, purview):
        labels = system.substrate.unit_labels
        raise ValueError(
            f"`state` is a state of the {state.direction} purview "
            f"{fmt.fmt_units(state.purview, labels)}, not of the {direction} purview "
            f"{fmt.fmt_units(purview, labels)}"
        )
    validate._coerce_state(state.state, system.substrate.state_space, purview)


def reject_specified_states(**options: Any) -> None:
    """Raise an error if an option is given that is only for specified states."""
    for option, value in options.items():
        if value is not None:
            raise ValueError(f"IIT 3.0 has no specified states, and so no `{option}`")


def check_partition(
    system: System, mechanism: Mechanism, purview: Purview, partition: Any
) -> Any:
    """Return ``partition``, or raise an error if it does not divide these units."""
    if (
        isinstance(partition, JointPartition)
        and tuple(sorted(partition.mechanism)) == mechanism
        and partition.purview == purview
    ):
        return partition
    labels = system.substrate.unit_labels
    raise ValueError(
        f"{concise_partition(partition)} is not a partition of mechanism "
        f"{fmt.fmt_units(mechanism, labels)} and purview "
        f"{fmt.fmt_units(purview, labels)}"
    )


def check_measure(argument: str, measure: Any, option: str) -> None:
    """Raise an error if the version of IIT does not accept a measure given to a call.

    ``option`` is the setting that the measure replaces. A function without a ``name``
    is not a registered measure, and is not checked.
    """
    name = getattr(measure, "name", None)
    if name is None or not config.infrastructure.validate_config:
        return
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    message = incompatibility(formalism, option, name, f"{argument}={name!r}")
    if message is not None:
        raise MeasureNotCompatibleError(message)


def evaluate_partition(
    system: System,
    direction: Direction,
    mechanism: Mechanism,
    purview: Purview,
    partition: Any,
    **options: Any,
) -> RepertoireIrreducibilityAnalysis:
    """Return the irreducibility analysis of a mechanism for one partition.

    ``options`` are those of ``evaluate_mechanism_partition`` of the version of IIT.
    Searches call this for every partition, so nothing is checked here. The version is
    looked up by its name because a search can run in other processes.
    """
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_mechanism_partition(
        system, direction, mechanism, purview, partition, **options
    )


# ---- one purview ----


def null_analysis(
    system: System,
    direction: Direction,
    mechanism: Mechanism,
    purview: Purview = (),
    *,
    reason: NullResultReason | None = None,
    specified_state: StateSpecification | None = None,
) -> RepertoireIrreducibilityAnalysis:
    """Return an analysis with φ = 0 for which no partition was evaluated."""
    return _null_ria(
        direction,
        mechanism,
        purview,
        specified_state=specified_state,
        unit_labels=system.unit_labels,
        mechanism_state=utils.state_of(mechanism, system.state),
        reasons=None if reason is None else (reason,),
    )


def find_mip_by_enumeration(
    system: System,
    specified_state: StateSpecification | None,
    *,
    direction: Direction,
    mechanism: Mechanism,
    purview: Purview,
    repertoire: Any,
    partitions: Any,
    mechanism_measure: Any,
    parallel_kwargs: Mapping[str, Any],
) -> RepertoireIrreducibilityAnalysis:
    """Find the minimum partition of a mechanism by evaluating all of them.

    Under IIT 4.0 this is done for one specified state of the purview. IIT 3.0 has no
    specified states.

    Analyses are kept only while they can affect the result, so memory does not grow with
    the number of partitions. If ``shortcircuit_sia`` is on, the search stops at a
    partition with φ = 0, and the partitions after it are not even constructed.
    """
    total = None
    if partitions is None:
        partitions = mechanism_partitions(mechanism, purview, system.unit_labels)
        total = partition_sweep_count(len(mechanism), len(purview))
    else:
        if isinstance(partitions, Sequence):
            total = len(partitions)
        partitions = map(
            partial(check_partition, system, mechanism, purview), partitions
        )
    options = {"repertoire": repertoire, "mechanism_measure": mechanism_measure}
    state = error = None
    if specified_state is not None:
        options["state"] = specified_state
        state = specified_state.state
        if mechanism_measure is generalized_intrinsic_difference:
            factors = TargetFactors(system, direction, mechanism, purview, state)
            error = factors.storage_error(float(repertoire.squeeze()[state]))
    found = search_partitions(
        "mechanism",
        partial(evaluate_partition, system, direction, mechanism, purview),
        partitions,
        criterion=mechanism_criterion(system, mechanism, purview, state, error),
        map_kwargs=options,
        total=total,
        shortcircuit_func=(
            utils.is_falsy if config.formalism.iit.shortcircuit_sia else None
        ),
        desc="Evaluating mechanism partitions",
        **parallel_kwargs,
    )
    if not len(found):
        return null_analysis(
            system,
            direction,
            mechanism,
            purview,
            reason=NullResultReason.NO_PARTITIONS,
            specified_state=specified_state,
        )
    ties, margin = found.ties, found.margin
    for tie in ties:
        tie.set_partition_ties(ties, margin)
    return ties[0]


def find_mip(
    system: System,
    direction: Direction,
    mechanism: Any,
    purview: Any,
    *,
    partitions: Iterable[Any] | None = None,
    state: StateSpecification | None = None,
    mechanism_measure: Any = None,
    specification_measure: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
    chunksize: int | None = None,
    sequential_threshold: int | None = None,
) -> RepertoireIrreducibilityAnalysis:
    """Return the irreducibility analysis of a mechanism over a purview.

    See :meth:`System.find_mip() <pyphi.system.System.find_mip>`. φ is 0 if the mechanism
    or the purview is empty, or if no state of a cause purview can lead to the state of
    the mechanism.
    """
    mechanism, purview = system._coerce_pair(mechanism, purview)
    formalism: Any = FORMALISM_REGISTRY[config.formalism.iit.version]
    specification = {"state": state, "specification_measure": specification_measure}
    if config.formalism.iit.version == "IIT_3_0":
        reject_specified_states(**specification)
        specification = {}
    elif state is not None:
        check_state(system, direction, purview, state)
    check_measure("mechanism_measure", mechanism_measure, "mechanism_phi_measure")
    check_measure(
        "specification_measure", specification_measure, "specification_measure"
    )

    null = partial(
        null_analysis, system, direction, mechanism, purview, specified_state=state
    )
    if not purview:
        return null(reason=NullResultReason.EMPTY_PURVIEW)
    if not mechanism:
        return null(reason=NullResultReason.NO_PARTITIONS)
    repertoire = ra.repertoire(system, direction, mechanism, purview)
    if direction == Direction.CAUSE and np.all(repertoire == 0):
        return null(reason=NullResultReason.UNREACHABLE_STATE)
    return formalism._find_mechanism_mip(
        system,
        direction,
        mechanism,
        purview,
        repertoire=repertoire,
        partitions=partitions,
        mechanism_measure=mechanism_measure,
        parallel_kwargs=conf.parallel_kwargs(
            config.infrastructure.parallel_mechanism_partition_evaluation,
            parallel=parallel,
            progress=progress,
            chunksize=chunksize,
            sequential_threshold=sequential_threshold,
        ),
        **specification,
    )


# ---- all purviews ----


class _Candidates(NamedTuple):
    """The purviews to evaluate for the cause or effect of a mechanism."""

    purviews: tuple[Purview, ...]
    skipped_zeros: bool
    """Whether some were left out because the transition probabilities make φ zero."""
    reason: NullResultReason
    """Why φ is zero if there are none."""


def _candidate_purviews(
    system: System,
    direction: Direction,
    mechanism: Mechanism,
    purviews: Iterable[Purview] | None = None,
) -> _Candidates:
    """Return the purviews to evaluate, among all those of the system or those given.

    Those that the connections rule out are left out (see
    :func:`~pyphi.core.repertoire_algebra.potential_purviews`). If the version of IIT
    allows it, so are those over which the transition probabilities make φ zero in
    every state.
    """
    from pyphi.formalism.iit4 import _dependence

    if _dependence.applies(system):
        candidates, skipped_zeros = _dependence.candidate_purviews(
            system, direction, mechanism, purviews
        )
    else:
        candidates = ra.potential_purviews(system, direction, mechanism, purviews)
        skipped_zeros = False
    if not mechanism or (purviews is not None and not any(purviews)):
        reason = NullResultReason.NO_PURVIEWS
    elif skipped_zeros:
        reason = NullResultReason.TPM_REDUCIBLE
    else:
        reason = NullResultReason.CONNECTIVITY_REDUCIBLE
    return _Candidates(candidates, skipped_zeros, reason)


def _purview_cost(purview: Purview) -> int:
    """Estimate the work for a purview by its number of states, for binary units."""
    return 1 << len(purview)


def _part_count(total: int, options: Mapping[str, Any]) -> int:
    """Return into how many parts to divide a search over ``total`` purviews.

    There is one for each parallel worker, because a search over many purviews can leave
    more of them out. ``chunksize`` is the largest number of purviews in a part.
    """
    if (
        not options["parallel"]
        or _workers.in_worker.get()
        or total < options["sequential_threshold"]
    ):
        return 1
    workers = _workers.connect(None)
    if workers is None:
        return 1
    return min(max(workers.count, math.ceil(total / options["chunksize"])), total)


def search_purviews(
    system: System,
    direction: Direction,
    mechanism: Mechanism,
    purviews: Iterable[Purview] | _Candidates,
    **parallel_kwargs: Any,
) -> PurviewAnalyses:
    """Evaluate purviews for the cause or effect of a mechanism, without choosing one.

    Returns
    -------
    analyses : Sequence
        The analyses over the purviews that could be chosen, also if there are more
        purviews to choose from than these.
    left_out : Sequence[float]
        The largest φ over the others, if the purview margin can depend on it.
    """
    from pyphi.formalism.iit4 import _purview_search

    if not isinstance(purviews, _Candidates):
        purviews = _candidate_purviews(system, direction, mechanism, purviews)
    candidates = purviews.purviews
    if not candidates:
        return (), ()
    options = conf.parallel_kwargs(
        config.infrastructure.parallel_purview_evaluation, **parallel_kwargs
    )
    if _purview_search.applies():
        search = partial(_purview_search.find_mice, system, direction, mechanism)
        count = _part_count(len(candidates), options)
        if count == 1:
            return search(candidates, show_progress=options["progress"])
        found = map_reduce(
            search,
            [candidates[i::count] for i in range(count)],
            progress=options["progress"],
            desc="Searching parts of the purviews",
        )
        analyses, left_out = zip(*found, strict=True)
        return tuple(chain(*analyses)), tuple(chain(*left_out))
    # Evaluating every purview in full takes longer, so fewer are worth dividing.
    options["sequential_threshold"] = min(options["sequential_threshold"], 64)
    analyses = map_reduce(
        partial(find_mip, system, direction, mechanism),
        candidates,
        desc="Evaluating purviews",
        size_func=_purview_cost,
        **options,
    )
    return tuple(analyses), ()


def find_mice(
    system: System,
    direction: Direction,
    mechanism: Any,
    purviews: Any = None,
    *,
    parts: Iterable[PurviewAnalyses] | None = None,
    **parallel_kwargs: Any,
) -> MaximallyIrreducibleCauseOrEffect:
    """Return the maximally irreducible cause or effect of a mechanism.

    See :meth:`System.find_mice() <pyphi.system.System.find_mice>`. This is the cause or
    effect over the purview with the largest φ. If purviews tie,
    ``purview_tie_resolution`` determines which one is selected. If φ is 0 over every
    purview, only one is reported.

    If the search was divided, ``parts`` has what :func:`search_purviews` returned for
    each part of the purviews. They are then not evaluated again.
    """
    mechanism = system._coerce_units(mechanism)
    if not isinstance(purviews, _Candidates):
        purviews = unit_groups(system._coerce_units, purviews)
        purviews = _candidate_purviews(system, direction, mechanism, purviews)
    result_type = _RESULT_TYPES[direction]
    if not purviews.purviews:
        return result_type.from_analysis(
            null_analysis(system, direction, mechanism, reason=purviews.reason)
        )
    if parts is None:
        found = search_purviews(
            system, direction, mechanism, purviews, **parallel_kwargs
        )
        parts = [found]
    analyses = []
    others = [0.0] if purviews.skipped_zeros else []
    for some, left_out in parts:
        analyses.extend(some)
        others.extend(left_out)
    # The candidate purviews have this order, too. The first of several that tie is used.
    analyses.sort(key=lambda analysis: (len(analysis.purview), analysis.purview))
    ties = resolve_ties.purviews(analyses)
    others.extend(float(other.phi) for other in analyses if other is not ties[0])
    # numerics: exact — a distance. The rules for ties can choose a smaller φ.
    margin = max(0.0, float(ties[0].phi) - max(others)) if others else None
    best = result_type.from_analysis(ties[0], ties, margin)
    if config.infrastructure.validate_phi_bounds and best.purview:
        _check_bounds(best, system)
    return best


def _check_bounds(result: MaximallyIrreducibleCauseOrEffect, system: System) -> None:
    """Check the φ of a cause or effect against its upper bounds."""
    from pyphi.formalism.iit4 import bounds

    mechanism, purview = result.mechanism, result.purview
    for name, bound in (
        ("phi", partial(bounds.distinction_phi_upper_bound, mechanism, purview)),
        ("MIP phi", partial(bounds.partition_phi_upper_bound, result.partition)),
    ):
        bounds.check_phi_bound(
            result.phi,
            bound,
            system=system,
            label=f"MICE {name} ({result.direction.name}, mechanism={mechanism}, "
            f"purview={purview})",
        )


# ---- distinctions ----


def directional_purviews(
    system: System, purviews: Any, cause_purviews: Any, effect_purviews: Any
) -> tuple[Any, Any]:
    """Return the indices of the purviews to consider for causes and for effects."""
    cause, effect = (
        unit_groups(system._coerce_units, purviews if given is None else given)
        for given in (cause_purviews, effect_purviews)
    )
    return cause, effect


def distinction(
    system: System,
    mechanism: Any,
    *,
    purviews: Any = None,
    cause_purviews: Any = None,
    effect_purviews: Any = None,
    parallel: bool | None = None,
    progress: bool | None = None,
    chunksize: int | None = None,
    sequential_threshold: int | None = None,
) -> Distinction:
    """Return the distinction that a mechanism specifies.

    See :meth:`System.distinction() <pyphi.system.System.distinction>`.

    φ_d is 0 if the φ of the cause or that of the effect is 0. If
    ``shortcircuit_distinctions`` is on, the effect is therefore not computed when the
    cause has φ = 0, and the cause is not computed when the mechanism has no candidate
    for its effect purview. The part that is left out has the reason
    ``OTHER_DIRECTION_REDUCIBLE``.
    """
    mechanism = system._coerce_units(mechanism)
    if not mechanism:
        return ra.null_distinction(system)
    causes, effects = directional_purviews(
        system, purviews, cause_purviews, effect_purviews
    )
    effects = _candidate_purviews(system, Direction.EFFECT, mechanism, effects)

    def find(direction: Direction, purviews: Any) -> Any:
        return find_mice(
            system,
            direction,
            mechanism,
            purviews=purviews,
            parallel=parallel,
            progress=progress,
            chunksize=chunksize,
            sequential_threshold=sequential_threshold,
        )

    def left_out(direction: Direction) -> Any:
        reason = NullResultReason.OTHER_DIRECTION_REDUCIBLE
        null = null_analysis(system, direction, mechanism, reason=reason)
        return _RESULT_TYPES[direction].from_analysis(null)

    shortcircuit = config.formalism.iit.shortcircuit_distinctions
    if shortcircuit and not effects.purviews:
        cause = left_out(Direction.CAUSE)
    else:
        cause = find(Direction.CAUSE, causes)
        if shortcircuit and not cause:
            return Distinction(mechanism, cause, left_out(Direction.EFFECT))
    effect = find(Direction.EFFECT, effects)
    return Distinction(mechanism, cause, effect)


# ---- the system ----


def sia(system: System, **options: Any) -> Any:
    """Return the irreducibility analysis of a system, and record how long it took.

    ``options`` are those of ``evaluate_system`` of the version of IIT.
    """
    if system.is_partitioned:
        raise ValueError(
            "the system integrated information compares a system with each of its "
            "partitions, so it isn't defined for a system that is already partitioned; "
            "`system.apply_partition(None)` restores its connections"
        )
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    start = time.perf_counter()
    result = formalism.evaluate_system(system, **options)
    return stamp_wall_time(result, time.perf_counter() - start)
