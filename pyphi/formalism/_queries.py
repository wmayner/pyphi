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
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models import Distinction
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.models.explanation import NullResultReason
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
from .base import MeasureNotCompatibleError

if TYPE_CHECKING:
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis
    from pyphi.system import System

_RESULT_TYPES: dict[Direction, type[MaximallyIrreducibleCauseOrEffect]] = {
    Direction.CAUSE: MaximallyIrreducibleCause,
    Direction.EFFECT: MaximallyIrreducibleEffect,
}


# ---- one partition ----


def check_state(system: System, purview: Purview, state: Any) -> None:
    """Raise an error if ``state`` does not give a possible state of ``purview``."""
    if not isinstance(state, StateSpecification):
        raise TypeError(
            "IIT 4.0 needs `state` to be a specified state, a StateSpecification such "
            f"as the `specified_state` of a result; got {type(state).__name__}"
        )
    validate._coerce_state(state.state, system.substrate.state_space, purview)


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
    elif isinstance(partitions, Sequence):
        total = len(partitions)
    state = selectivity = None
    if specified_state is not None:
        state = specified_state.state
        if mechanism_measure is generalized_intrinsic_difference:
            selectivity = float(repertoire.squeeze()[state])
    found = search_partitions(
        "mechanism",
        partial(evaluate_partition, system, direction, mechanism, purview),
        partitions,
        criterion=mechanism_criterion(system, mechanism, purview, state, selectivity),
        map_kwargs={
            "repertoire": repertoire,
            "state": specified_state,
            "mechanism_measure": mechanism_measure,
        },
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
        for option, value in specification.items():
            if value is not None:
                raise ValueError(
                    f"IIT 3.0 has no specified states, and so no `{option}`"
                )
        specification = {}
    elif state is not None:
        check_state(system, purview, state)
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


def best_purviews(
    candidates: Iterable[Any], left_out: Iterable[float] = ()
) -> tuple[tuple[Any, ...], float | None]:
    """Choose the purview of the cause or effect of a mechanism.

    Parameters
    ----------
    candidates : Iterable
        The analysis over each purview, in the order of the purviews.
    left_out : Iterable[float], optional
        φ over other purviews, for which there is no analysis.

    Returns
    -------
    ties : tuple
        The best analyses, beginning with the one to use. There are several if they tie.
    margin : float or None
        How much larger its φ is than that over the closest other purview. ``None`` if
        there is no other.
    """
    candidates = tuple(candidates)
    ties = resolve_ties.purviews(candidates)
    others = [*left_out]
    others += [float(other.phi) for other in candidates if other is not ties[0]]
    # numerics: exact — a distance. The rules for ties can choose a smaller φ.
    margin = max(0.0, float(ties[0].phi) - max(others)) if others else None
    return ties, margin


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


def find_mice(
    system: System,
    direction: Direction,
    mechanism: Any,
    purviews: Any = None,
    *,
    parallel: bool | None = None,
    progress: bool | None = None,
    chunksize: int | None = None,
    sequential_threshold: int | None = None,
) -> MaximallyIrreducibleCauseOrEffect:
    """Return the maximally irreducible cause or effect of a mechanism.

    See :meth:`System.find_mice() <pyphi.system.System.find_mice>`. This is the cause or
    effect over the purview with the largest φ. If purviews tie,
    ``purview_tie_resolution`` determines which one is selected. If φ is 0 over every
    purview, only one is reported.
    """
    from pyphi.formalism.iit4 import _purview_search

    mechanism = system._coerce_units(mechanism)
    if not isinstance(purviews, _Candidates):
        purviews = unit_groups(system._coerce_units, purviews)
        purviews = _candidate_purviews(system, direction, mechanism, purviews)
    candidates, skipped_zeros, reason = purviews
    result_type = _RESULT_TYPES[direction]
    if not candidates:
        return result_type.from_analysis(
            null_analysis(system, direction, mechanism, reason=reason)
        )

    options = conf.parallel_kwargs(
        config.infrastructure.parallel_purview_evaluation,
        parallel=parallel,
        progress=progress,
        chunksize=chunksize,
        sequential_threshold=sequential_threshold,
    )
    left_out = (0.0,) if skipped_zeros else ()
    if _purview_search.applies():
        count = _part_count(len(candidates), options)
        if count > 1:
            parts = [
                purviews._replace(purviews=candidates[i::count]) for i in range(count)
            ]
            found = map_reduce(
                partial(find_mice, system, direction, mechanism, progress=False),
                parts,
                progress=options["progress"],
                desc="Searching parts of the purviews",
            )
            return combine_mice(found, candidates)
        ties, margin = _purview_search.find_mice(
            system,
            direction,
            mechanism,
            candidates,
            left_out=left_out,
            show_progress=options["progress"],
        )
    else:
        analyses = map_reduce(
            partial(find_mip, system, direction, mechanism),
            candidates,
            desc="Evaluating purviews",
            size_func=_purview_cost,
            **options,
        )
        ties, margin = best_purviews(analyses, left_out)
    best = result_type.from_analysis(ties[0], ties, margin)
    if config.infrastructure.validate_phi_bounds and best.purview:
        _check_bounds(best, system)
    return best


def combine_mice(
    found: Sequence[MaximallyIrreducibleCauseOrEffect], purviews: Sequence[Purview]
) -> MaximallyIrreducibleCauseOrEffect:
    """Return the best cause or effect from searches over parts of the purviews.

    ``found`` has the result of :func:`find_mice` for each part of ``purviews``. The
    result is that of one search over all of them, except that the margin can differ by
    rounding. If purviews still tie, the first one in ``purviews`` is selected.
    """
    order = {purview: index for index, purview in enumerate(purviews)}
    candidates = sorted(
        (tie for best in found for tie in best.purview_ties),
        # If φ is certain to be 0 over a whole part, its result has no purview.
        key=lambda tie: order.get(tie.purview, len(order)),
    )
    # φ over the closest other purview of each part.
    left_out = [
        float(best.phi) - best.purview_margin
        for best in found
        if best.purview_margin is not None
    ]
    ties, margin = best_purviews(candidates, left_out)
    return type(ties[0]).from_analysis(ties[0], ties, margin)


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
