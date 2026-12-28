"""Formalism queries — operations whose math depends on the active formalism.

These are free functions taking a ``System`` as the first argument.
The kernel (``pyphi.core.repertoire_algebra``) holds pure repertoire math;
this module holds the operations whose definition is *formalism-policy*
(each version of IIT defines the MIP, MICE, and SIA differently).

The dispatch path is::

    queries.X(cs, ...)
        → FORMALISM_REGISTRY[config.formalism.iit.version].evaluate_X(cs, ...)
        → concrete formalism's algorithm

The kernel never imports this module.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import conf as _conf
from pyphi import numerics
from pyphi import resolve_ties
from pyphi import utils as _utils
from pyphi import validate as _validate
from pyphi._selection import ReplaySpec
from pyphi._selection import StrideSummaryFold
from pyphi._selection import mechanism_partition_fold
from pyphi._selection import purview_selection_fold
from pyphi._units import Seen as _Seen
from pyphi._units import read_once
from pyphi._units import unit_pair
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.core import repertoire_algebra as _ra
from pyphi.direction import Direction
from pyphi.models import Distinction
from pyphi.models import MaximallyIrreducibleCause
from pyphi.models import MaximallyIrreducibleEffect
from pyphi.models import _null_ria
from pyphi.models.explanation import NullResultReason
from pyphi.models.state_specification import StateSpecification
from pyphi.parallel import false as _false
from pyphi.parallel import map_fold
from pyphi.partition import mechanism_partitions

from .base import FORMALISM_REGISTRY

if TYPE_CHECKING:
    from pyphi.system import System
    from pyphi.types import Mechanism
    from pyphi.types import Purview
    from pyphi.types import UnitIndices


def _never_shortcircuit(_result: Any) -> bool:
    """Predicate that never short-circuits a partition sweep.

    Distinct from :func:`pyphi.parallel.false`: backends collect results in
    completion order when no predicate is set, while an installed predicate
    preserves enumeration order, which MIP tie resolution requires.
    """
    return False


# ---- mechanism partition evaluation ----


def _check_state(cs: System, purview: Purview, state: Any) -> None:
    """Check the supplied positions against the actual target units."""
    if not isinstance(state, StateSpecification):
        raise TypeError(
            f"state must be a StateSpecification, got {type(state).__name__}"
        )
    sizes = cs.substrate.factored_tpm.alphabet_sizes
    _validate.unit_states(state.state, sizes, purview)


def evaluate_partition(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    partition: Any,
    repertoire: Any = None,
    partitioned_repertoire: Any = None,
    partitioned_repertoire_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Evaluate a mechanism partition's φ.

    Dispatches to the active formalism's ``evaluate_mechanism_partition``.
    The caller is expected to thread ``mechanism_measure`` (and any other
    measure kwargs) through ``**kwargs``; the active formalism's method
    forwards them to its internal helper.
    """
    if kwargs.get("state") is not None and config.formalism.iit.version != "IIT_3_0":
        _check_state(cs, purview, kwargs["state"])
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism.evaluate_mechanism_partition(
        cs,
        direction,
        mechanism,
        purview,
        partition,
        repertoire=repertoire,
        partitioned_repertoire=partitioned_repertoire,
        partitioned_repertoire_kwargs=partitioned_repertoire_kwargs,
        **kwargs,
    )


def _partition_replay(cs: System, candidates: list[Any], measure: Any = None) -> Any:
    """Return the likelihoods for an IIT 4.0 partition sweep."""
    if not candidates or config.formalism.iit.version == "IIT_3_0":
        return None
    from pyphi.formalism.iit4._partition_scores import Replay
    from pyphi.measures.distribution import generalized_intrinsic_difference

    if measure is not None and measure is not generalized_intrinsic_difference:
        return None

    first = candidates[0]
    if first.specified_state is None:
        return None
    return Replay(
        cs,
        {first.direction: tuple(first.specified_state.state)},
        pair=(first.mechanism, first.purview),
        selectivity=first.selectivity,
    )


def _partition_total(
    known: int | None, mechanism: tuple[int, ...], purview: tuple[int, ...]
) -> int:
    """The number of partitions a complete sweep would evaluate.

    ``known`` is the length of a caller-supplied partition list; ``None`` means
    the partitions came from the active scheme, whose count depends only on the
    mechanism and purview sizes and is memoized, so a lazily consumed sweep can
    still tell a complete pass from one the short-circuit truncated.
    """
    if known is not None:
        return known
    from pyphi.cost import partition_sweep_count

    return partition_sweep_count(len(mechanism), len(purview))


def _eval_mechanism_partition(
    partition: Any,
    *,
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    state: Any,
    eval_kwargs: dict[str, Any],
) -> Any:
    """Top-level picklable evaluator for mechanism-partition sweeps."""
    return evaluate_partition(
        cs,
        direction,
        mechanism,
        purview,
        partition,
        repertoire=repertoire,
        state=state,
        **eval_kwargs,
    )


def _mechanism_replay_spec(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    specified_state: Any,
    repertoire: Any,
    measure: Any = None,
) -> ReplaySpec | None:
    """Build a picklable IIT 4.0 likelihood-replay spec for one pin, if applicable."""
    if config.formalism.iit.version == "IIT_3_0" or specified_state is None:
        return None
    from pyphi.measures.distribution import generalized_intrinsic_difference

    if measure is not None and measure is not generalized_intrinsic_difference:
        return None
    if repertoire is None or isinstance(repertoire, (int, float)):
        return None
    state_tuple = tuple(specified_state.state)
    selectivity = float(np.asarray(repertoire).squeeze()[state_tuple])
    return ReplaySpec(
        system=cs,
        states={direction: state_tuple},
        pair=(mechanism, purview),
        selectivity=selectivity,
    )


def _find_mip_single_state(
    cs: System,
    specified_state: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    repertoire: Any,
    partitions: Any,
    parallel_kwargs: dict[str, Any],
    **kwargs: Any,
) -> Any:
    """Find the MIP for a single specified-state pin.

    Streams candidate mechanism partitions through a bounded-memory
    selection fold so peak memory depends on the surviving tie set rather
    than the total number of partitions evaluated, while preserving exact
    selection, ties, partition margins, and short-circuit semantics.
    """
    # The sweep below stops at the first reducible partition, so the scheme's
    # partitions are consumed lazily and their construction stops with it. A
    # caller-supplied set is preserved lazily unless it is already a Sequence.
    if partitions is None:
        partitions = mechanism_partitions(mechanism, purview, cs.unit_labels)
        total: int | None = _partition_total(None, mechanism, purview)
    elif isinstance(partitions, Sequence):
        total = len(partitions)
    else:
        total = None

    null_ria = _null_ria(
        direction,
        mechanism,
        purview,
        phi=0,
        specified_state=specified_state,
        unit_labels=cs.unit_labels,
        mechanism_state=_utils.state_of(mechanism, cs.state),
    )
    replay_spec = _mechanism_replay_spec(
        cs,
        direction,
        mechanism,
        purview,
        specified_state,
        repertoire,
        kwargs.get("mechanism_measure"),
    )
    replay = replay_spec.build() if replay_spec is not None else None
    strategy = config.formalism.iit.mip_tie_resolution
    strategy_names = (strategy,) if isinstance(strategy, str) else tuple(strategy)
    lex_key = None
    if "PARTITION_LEX" in strategy_names:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(
            cs,
            mechanism=mechanism,
            purview=purview,
            specified_state=specified_state,
        )
    fold = mechanism_partition_fold(
        strategy=strategy,
        exact_partition=config.formalism.iit.version != "IIT_3_0",
        replay=replay,
        replay_spec=replay_spec,
        default=null_ria,
        lex_key=lex_key,
    )
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    fold_kwargs = {k: v for k, v in parallel_kwargs.items() if k != "ordered"}
    selection = map_fold(
        _eval_mechanism_partition,
        partitions,
        folder=fold,
        map_kwargs={
            "cs": cs,
            "direction": direction,
            "mechanism": mechanism,
            "purview": purview,
            "repertoire": repertoire,
            "state": specified_state,
            "eval_kwargs": kwargs,
        },
        ordered=True,
        total=total,
        shortcircuit_func=_utils.is_falsy if shortcircuit else _false,
        desc="Evaluating mechanism partitions",
        **fold_kwargs,
    )
    ties = selection.ties
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    if selection.margin is not None:
        winner.partition_margin = selection.margin
    return winner


def _sorted_units(nodes: Any) -> UnitIndices:
    """Fallback for query providers without substrate label handling."""
    return tuple(sorted(nodes))


def _units(cs: Any, nodes: Any, seen: _Seen | None = None) -> UnitIndices:
    """``nodes`` as sorted node indices of ``cs``, given in any order and,
    for a System, as indices or labels."""
    if seen is not None:
        nodes = read_once(nodes, seen)
    return getattr(cs, "_coerce_units", _sorted_units)(nodes)


def _unit_pair(cs: Any, mechanism: Any, purview: Any) -> tuple[Mechanism, Purview]:
    """Coerce both arguments, consuming a shared iterator just once."""
    return unit_pair(getattr(cs, "_coerce_units", _sorted_units), mechanism, purview)


def _mechanism_and_purviews(
    cs: Any, mechanism: Any, purviews: Any
) -> tuple[Mechanism, Any]:
    """Read a mechanism and any candidates with one shared iterator cache."""
    if purviews is None:
        return _units(cs, mechanism), None
    seen: _Seen = {}
    units = _units(cs, mechanism, seen)
    return units, [_units(cs, p, seen) for p in purviews]


_CUSTOM_MIP_OPTIONS = (
    "partitions",
    "state",
    "mechanism_measure",
    "specification_measure",
)
"""Keywords that change what a partition search evaluates."""


def _candidate_purviews(
    cs: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Any,
    options: Iterable[str] = (),
) -> tuple[tuple[tuple[int, ...], ...], bool]:
    """Return the purviews to search, and whether certain zeros were left out.

    Connectivity rules out some purviews. Where the active formalism allows
    it, those over which the transition probabilities make φ zero in every
    specified state are left out as well.
    """
    if config.formalism.iit.version != "IIT_3_0" and not any(
        option in _CUSTOM_MIP_OPTIONS for option in options
    ):
        from pyphi.formalism.iit4 import _dependence

        if direction in (Direction.CAUSE, Direction.EFFECT) and _dependence.applies(cs):
            return _dependence.candidate_purviews(cs, direction, mechanism, purviews)
    return _ra.potential_purviews(cs, direction, mechanism, purviews), False


def _null_mice_reason(
    cs: Any, mechanism: tuple[int, ...], purviews: Any, skipped_zeros: bool
) -> NullResultReason:
    """Why a MICE search found nothing to evaluate.

    An empty mechanism, or an explicit list that names no purview of this
    system, is :attr:`NullResultReason.NO_PURVIEWS`. If the transition
    probabilities ruled out a purview that connectivity allows, it is
    :attr:`NullResultReason.TPM_REDUCIBLE`. Every other empty result is the
    connectivity shortcut: no unit is linked to the mechanism in this
    direction, or every linked purview is block-reducible. In the last two
    cases φ is 0 and no repertoire is computed.
    """
    if skipped_zeros:
        return NullResultReason.TPM_REDUCIBLE
    if not mechanism:
        return NullResultReason.NO_PURVIEWS
    if purviews is not None and not _utils.explicit_subsets(cs.unit_indices, purviews):
        return NullResultReason.NO_PURVIEWS
    return NullResultReason.CONNECTIVITY_REDUCIBLE


def _directional_purviews(
    cs: Any,
    purviews: Any,
    cause_purviews: Any,
    effect_purviews: Any,
    *,
    seen: _Seen | None = None,
) -> tuple[Any, Any]:
    """Resolve shared iterables once, including candidates in both lists."""
    cause = purviews if cause_purviews is None else cause_purviews
    effect = purviews if effect_purviews is None else effect_purviews
    if seen is None:
        seen = {}
    causes = None if cause is None else [_units(cs, p, seen) for p in cause]
    if effect is cause:
        return causes, causes
    effects = None if effect is None else [_units(cs, p, seen) for p in effect]
    return causes, effects


# ---- mechanism MIP search ----


def find_mip(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    partitions: Any | None = None,
    state: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Return the minimum partition for a mechanism over a purview.

    The mechanism and purview may be given in any order and, for a
    :class:`~pyphi.system.System`, as labels; the result is that of the
    sorted indices. The same holds for the other mechanism queries here.
    """
    mechanism, purview = _unit_pair(cs, mechanism, purview)
    if state is not None:
        if config.formalism.iit.version == "IIT_3_0":
            raise ValueError("passing `state` is not supported with IIT 3.0")
        _check_state(cs, purview, state)

    def null_mip(**kw: Any) -> Any:  # noqa: ARG001
        return _null_ria(
            direction,
            mechanism,
            purview,
            specified_state=state,
            unit_labels=cs.unit_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
        )

    if not purview:
        return null_mip(reasons=(NullResultReason.EMPTY_PURVIEW,))

    if (
        len(cs.substrate.factored_tpm.alphabet_sizes)
        > _ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
        and config.formalism.iit.version != "IIT_3_0"
    ):
        if direction == Direction.CAUSE:
            _, rep, _ = _ra.compact_cause_repertoire_bundle(cs, mechanism, purview)
        elif direction == Direction.EFFECT:
            rep = _ra.compact_effect_repertoire(cs, mechanism, purview)
        else:
            _validate.direction(direction)
            raise AssertionError("unreachable")
    else:
        rep = _ra.repertoire(cs, direction, mechanism, purview)

    if direction == Direction.CAUSE and np.all(rep == 0):
        return null_mip(reasons=(NullResultReason.UNREACHABLE_STATE,))

    parallel_kwargs = _conf.parallel_kwargs(
        dict(config.infrastructure.parallel_mechanism_partition_evaluation),
        **kwargs,
    )
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    return formalism._find_mechanism_mip(  # pyright: ignore[reportAttributeAccessIssue]
        cs,
        direction,
        mechanism,
        purview,
        repertoire=rep,
        partitions=partitions,
        state=state,
        parallel_kwargs=parallel_kwargs,
        **kwargs,
    )


def cause_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    return find_mip(cs, Direction.CAUSE, mechanism, purview, **kwargs)


def effect_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    return find_mip(cs, Direction.EFFECT, mechanism, purview, **kwargs)


def phi_cause_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> float:
    mip = cause_mip(cs, mechanism, purview, **kwargs)
    return mip.phi if mip else 0


def phi_effect_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> float:
    mip = effect_mip(cs, mechanism, purview, **kwargs)
    return mip.phi if mip else 0


def phi(
    cs: System,
    mechanism: Iterable[int | str],
    purview: Iterable[int | str],
    **kwargs: Any,
) -> float:
    """Return the φ of a mechanism over a purview: the minimum of the cause
    and effect MIP φ values. The effect MIP is not evaluated when the cause
    MIP's φ is already 0, since φ values are non-negative."""
    # Both directions must see the same inputs, including one-shot iterators.
    mechanism, purview = _unit_pair(cs, mechanism, purview)
    if purview and (partitions := kwargs.get("partitions")) is not None:
        kwargs["partitions"] = tuple(partitions)
    cause_phi = phi_cause_mip(cs, mechanism, purview, **kwargs)
    if numerics.is_nonpositive(float(cause_phi)):
        return cause_phi
    return min(cause_phi, phi_effect_mip(cs, mechanism, purview, **kwargs))


# ---- MICE / MIE search ----


def _eval_purview_mice(
    purview: tuple[int, ...],
    *,
    system: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    mice_class: type[Any],
) -> Any:
    """Evaluate one candidate purview and wrap its MIP in ``mice_class``."""
    return mice_class(find_mip(system, direction, mechanism, purview))


def _purview_cost(purview: tuple[int, ...]) -> int:
    """Cheap per-purview work proxy (repertoire state count ``2**|purview|``)."""
    return 1 << len(purview)


def find_mice(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Return the maximally irreducible cause or effect for a mechanism.

    The result is a :class:`~pyphi.models.MaximallyIrreducibleCause` or
    :class:`~pyphi.models.MaximallyIrreducibleEffect`.

    Over the given ``direction``, searches the candidate purviews for the one
    whose φ (irreducibility) is maximal, resolving ties via
    :mod:`pyphi.resolve_ties`. When connectivity leaves no irreducible
    purview, the returned MICE has φ = 0, an empty purview, and reason
    :attr:`~pyphi.models.explanation.NullResultReason.CONNECTIVITY_REDUCIBLE`.
    Under the IIT 4.0 presets, the search skips purviews that the
    transition probabilities prove reducible in every state. Skipped
    purviews count as zero rivals for exact margins and are absent
    from ties at zero. If none remain, the reason is
    :attr:`~pyphi.models.explanation.NullResultReason.TPM_REDUCIBLE`.
    When ``config.infrastructure.validate_phi_bounds``
    is set and a purview is found, the winning φ is checked against the
    distinction and partition upper bounds. The bounds are certified for
    binary units under IIT 4.0 with the generalized intrinsic difference;
    outside that domain the check is skipped.
    """
    mechanism, purviews = _mechanism_and_purviews(cs, mechanism, purviews)
    purviews_list, skipped_zeros = _candidate_purviews(
        cs, direction, mechanism, purviews, kwargs
    )

    if direction == Direction.CAUSE:
        mice_class = MaximallyIrreducibleCause
    elif direction == Direction.EFFECT:
        mice_class = MaximallyIrreducibleEffect
    else:
        _validate.direction(direction)
        mice_class = MaximallyIrreducibleCause  # unreachable

    if purviews_list:
        null_reason = NullResultReason.NO_PURVIEWS
    else:
        null_reason = _null_mice_reason(cs, mechanism, purviews, skipped_zeros)
    no_purviews = mice_class(
        _null_ria(
            direction,
            mechanism,
            (),
            reasons=(null_reason,),
            unit_labels=cs.unit_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
        )
    )

    if not purviews_list:
        return no_purviews

    parallel_kwargs = _conf.parallel_kwargs(
        dict(config.infrastructure.parallel_purview_evaluation),
        **kwargs,
    )

    from pyphi.parallel import _in_worker
    from pyphi.parallel import get_num_processes

    will_parallelize = (
        bool(parallel_kwargs.get("parallel", False))
        and not _in_worker.get()
        and len(purviews_list) >= parallel_kwargs.get("sequential_threshold", 1)
        and get_num_processes() > 1
    )

    winner = None
    if not any(key in kwargs for key in _CUSTOM_MIP_OPTIONS) and (
        not will_parallelize
        or len(cs.substrate.factored_tpm.alphabet_sizes)
        > _ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
    ):
        from pyphi.formalism.iit4 import _mechanism_mip

        winner = _mechanism_mip.find_mice_from_tables(
            cs,
            direction,
            mechanism,
            purviews_list,
            mice_class=mice_class,
            no_purviews=no_purviews,
            show_progress=bool(
                fallback(
                    parallel_kwargs.get("progress"),
                    config.infrastructure.progress_bars,
                )
            ),
            skipped_zeros=skipped_zeros,
        )

    if winner is None:
        strategy = config.formalism.iit.purview_tie_resolution
        assert strategy is not None, "purview_tie_resolution config must be set"
        selection = map_fold(
            _eval_purview_mice,
            purviews_list,
            folder=purview_selection_fold(
                strategy=strategy,
                default=no_purviews,
                positive_beats_zero=config.formalism.iit.version != "IIT_3_0",
                sort_by_index=True,
            ),
            map_kwargs={
                "system": cs,
                "direction": direction,
                "mechanism": mechanism,
                "mice_class": mice_class,
            },
            total=len(purviews_list),
            desc="Evaluating purviews",
            # Cost ~ repertoire state space over the purview (2**|purview|);
            # heterogeneous across purviews, cheap and exact.
            size_func=_purview_cost,
            **parallel_kwargs,
        )
        ties = selection.ties
        for tie in ties:
            tie.set_purview_ties(ties)
        winner = ties[0]
        if _reports_purview_margin():
            if selection.margin is not None:
                winner.purview_margin = selection.margin
            elif skipped_zeros:
                # numerics: exact — the only rivals have φ = 0.
                winner.purview_margin = max(0.0, float(winner.phi))
    _validate_mice_bounds(winner, cs, direction, mechanism)
    return winner


def mic(cs: System, mechanism: tuple[int, ...], **kwargs: Any) -> Any:
    return find_mice(cs, Direction.CAUSE, mechanism, **kwargs)


def mie(cs: System, mechanism: tuple[int, ...], **kwargs: Any) -> Any:
    return find_mice(cs, Direction.EFFECT, mechanism, **kwargs)


def phi_max(cs: System, mechanism: Iterable[int | str]) -> float:
    mechanism = _units(cs, mechanism)
    # numerics: exact — φ is the minimum of the MIC and MIE φ.
    return min(mic(cs, mechanism).phi, mie(cs, mechanism).phi)


# ---- distinctions ----
#
# IIT 4.0 paper terminology: the irreducible mechanism with cause-effect
# power is a *distinction*. The IIT 3.0 *concept*, which has the same
# mathematical role under that formalism, lives in :mod:`pyphi.formalism.iit3`
# along with the rest of IIT 3.0's algorithms.


def distinction(
    cs: System,
    mechanism: tuple[int, ...],
    purviews: Any | None = None,
    cause_purviews: Any | None = None,
    effect_purviews: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Return the distinction specified by a mechanism.

    A distinction pairs the mechanism's maximally irreducible cause (its
    MIC) with its maximally irreducible effect (its MIE). The empty
    mechanism specifies the null distinction.

    Parameters
    ----------
    cs : System
        The system the mechanism belongs to.
    mechanism : tuple[int]
        The mechanism for which to determine the distinction.
    purviews : tuple[tuple[int]], optional
        A list of purviews to consider in both directions.
    cause_purviews : tuple[tuple[int]], optional
        A list of cause purviews to consider, overriding ``purviews``.
    effect_purviews : tuple[tuple[int]], optional
        A list of effect purviews to consider, overriding ``purviews``.
    **kwargs : Any
        Passed to :func:`find_mice` for each direction evaluated. ``parallel``,
        ``progress`` and the other keys of
        ``config.infrastructure.parallel_purview_evaluation`` override that
        option for the evaluation of the candidate purviews. Keywords that
        are not options of :func:`~pyphi.parallel.map_reduce` are ignored.

    Returns
    -------
    Distinction
        The distinction specified by the mechanism.

    Notes
    -----
    When ``config.formalism.iit.shortcircuit_distinctions`` is set,
    evaluation stops as soon as the distinction is known to be reducible:
    if the effect direction has no candidate purviews, or once the cause
    MICE comes out with φ = 0, the remaining search is skipped and the
    unevaluated direction is a null MICE carrying the
    :attr:`~pyphi.models.explanation.NullResultReason.OTHER_DIRECTION_REDUCIBLE`
    reason. The distinction's φ (the minimum across directions) is
    unaffected.
    """
    explicit = (
        purviews is not None or cause_purviews is not None or effect_purviews is not None
    )
    seen: _Seen | None = {} if explicit else None
    mechanism = _units(cs, mechanism, seen)
    if not mechanism:
        return _ra.null_distinction(cs)
    if explicit:
        cause_purviews, effect_purviews = _directional_purviews(
            cs, purviews, cause_purviews, effect_purviews, seen=seen
        )
    shortcircuit = config.formalism.iit.shortcircuit_distinctions

    if (
        shortcircuit
        and not _candidate_purviews(
            cs, Direction.EFFECT, mechanism, effect_purviews, kwargs
        )[0]
    ):
        # The effect side is trivially reducible, so the distinction's φ is 0
        # no matter the cause; the cause search is skipped.
        effect = find_mice(
            cs, Direction.EFFECT, mechanism, purviews=effect_purviews, **kwargs
        )
        cause = MaximallyIrreducibleCause(
            _null_ria(
                Direction.CAUSE,
                mechanism,
                (),
                reasons=(NullResultReason.OTHER_DIRECTION_REDUCIBLE,),
                unit_labels=cs.unit_labels,
                mechanism_state=_utils.state_of(mechanism, cs.state),
            )
        )
        return Distinction(mechanism=mechanism, cause=cause, effect=effect)

    cause = find_mice(cs, Direction.CAUSE, mechanism, purviews=cause_purviews, **kwargs)
    if shortcircuit and not cause:
        effect = MaximallyIrreducibleEffect(
            _null_ria(
                Direction.EFFECT,
                mechanism,
                (),
                reasons=(NullResultReason.OTHER_DIRECTION_REDUCIBLE,),
                unit_labels=cs.unit_labels,
                mechanism_state=_utils.state_of(mechanism, cs.state),
            )
        )
        return Distinction(mechanism=mechanism, cause=cause, effect=effect)

    effect = find_mice(
        cs, Direction.EFFECT, mechanism, purviews=effect_purviews, **kwargs
    )
    return Distinction(mechanism=mechanism, cause=cause, effect=effect)


def _reports_purview_margin() -> bool:
    """A difference of heuristic upper bounds cannot certify a margin."""
    iit = config.formalism.iit
    return iit.version == "IIT_3_0" or iit.mip_search != "UPPER_BOUND"


def finalize_mice(
    direction: Direction,
    rias: Iterable[Any],
    canonical_purviews: Iterable[tuple[int, ...]],
    *,
    system: System | None = None,
    mechanism: tuple[int, ...] | None = None,
    default: Any = None,
) -> Any:
    """Assemble the winning MICE from per-purview RIAs in canonical order.

    Restores ``canonical_purviews`` order, resolves purview ties, computes the
    ``purview_margin`` for exact searches, and runs ``validate_phi_bounds``
    when ``system`` is supplied. Shared by :func:`find_mice` and sharded
    campaign merges.
    """
    mice_cls = (
        MaximallyIrreducibleCause
        if direction == Direction.CAUSE
        else MaximallyIrreducibleEffect
    )
    order = {tuple(p): i for i, p in enumerate(canonical_purviews)}
    ordered_rias = sorted(rias, key=lambda ria: order[tuple(ria.purview)])
    all_mice = [mice_cls(ria) for ria in ordered_rias]
    ties = (
        tuple(resolve_ties.purviews(all_mice, default=default))
        if default is not None
        else tuple(resolve_ties.purviews(all_mice))
    )
    for tie in ties:
        tie.set_purview_ties(ties)
    winner = ties[0]
    others = [m for m in all_mice if m is not winner]
    if others and _reports_purview_margin():
        # numerics: exact — reported margin, not a selection.
        best_rival = max(float(m.phi) for m in others)
        # numerics: exact — reported margin, not a selection.
        winner.purview_margin = max(0.0, float(winner.phi) - best_rival)
    if system is not None:
        _validate_mice_bounds(winner, system, direction, mechanism)
    return winner


def _validate_mice_bounds(
    winner: Any, system: System, direction: Direction, mechanism: tuple[int, ...] | None
) -> None:
    if config.infrastructure.validate_phi_bounds and winner.purview:
        from pyphi.formalism.iit4 import bounds

        mech = tuple(mechanism) if mechanism is not None else tuple(winner.mechanism)
        bounds.check_phi_bound(
            winner.phi,
            lambda: bounds.distinction_phi_upper_bound(mech, winner.purview),
            system=system,
            label=f"MICE phi ({direction.name}, mechanism={mech}, "
            f"purview={winner.purview})",
        )
        bounds.check_phi_bound(
            winner.phi,
            lambda: bounds.partition_phi_upper_bound(winner.partition),
            system=system,
            label=f"MICE MIP phi ({direction.name}, mechanism={mech}, "
            f"purview={winner.purview})",
        )


def evaluate_mechanism_partition_stride(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    partitions: Iterable[Any],
    indices: Iterable[int],
    *,
    state: Any | None = None,
) -> tuple[Any, list[int], list[Any]]:
    """Evaluate a mechanism-partition stride for one specified-state pin.

    Returns ``(winner, evaluated_indices, evaluated_candidates)`` ordered by
    increasing global partition index, matching the exact prefix a sequential
    sweep evaluates. When ``indices`` are supplied out of ascending order
    (e.g. ``bottleneck_first``) and ``shortcircuit_sia`` is enabled, any
    remaining partition whose global index exceeds the smallest zero-φ index
    already found is skipped without evaluation, preserving bit-identical
    results while still pruning reducible tails.
    """
    mechanism, purview = _unit_pair(cs, mechanism, purview)
    if state is not None:
        if config.formalism.iit.version == "IIT_3_0":
            raise ValueError("passing `state` is not supported with IIT 3.0")
        _check_state(cs, purview, state)

    def _null(**kw: Any) -> Any:
        return _null_ria(
            direction,
            mechanism,
            purview,
            specified_state=state,
            unit_labels=cs.unit_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
            **kw,
        )

    if not purview:
        return _null(reasons=(NullResultReason.EMPTY_PURVIEW,)), [], []

    if (
        len(cs.substrate.factored_tpm.alphabet_sizes)
        > _ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
        and config.formalism.iit.version != "IIT_3_0"
    ):
        if direction == Direction.CAUSE:
            _, rep, _ = _ra.compact_cause_repertoire_bundle(cs, mechanism, purview)
        elif direction == Direction.EFFECT:
            rep = _ra.compact_effect_repertoire(cs, mechanism, purview)
        else:
            _validate.direction(direction)
            raise AssertionError("unreachable")
    else:
        rep = _ra.repertoire(cs, direction, mechanism, purview)

    if direction == Direction.CAUSE and np.all(rep == 0):
        return _null(reasons=(NullResultReason.UNREACHABLE_STATE,)), [], []

    parts_list = list(partitions)
    idx_list = list(indices)
    if len(parts_list) != len(idx_list):
        raise ValueError("partitions and indices must have the same length")
    if not parts_list:
        return _null(phi=0), [], []

    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    reordered = idx_list != sorted(idx_list)
    evaluated: list[tuple[int, Any]] = []
    stop_bound: int | None = None

    if reordered and shortcircuit:
        for part, global_idx in zip(parts_list, idx_list, strict=True):
            if stop_bound is not None and global_idx > stop_bound:
                continue
            ria = evaluate_partition(
                cs,
                direction,
                mechanism,
                purview,
                part,
                repertoire=rep,
                state=state,
            )
            evaluated.append((global_idx, ria))
            if not ria and (stop_bound is None or global_idx < stop_bound):
                stop_bound = global_idx
        evaluated.sort(key=lambda pair: pair[0])
        if stop_bound is not None:
            evaluated = [pair for pair in evaluated if pair[0] <= stop_bound]
    else:
        for part, global_idx in zip(parts_list, idx_list, strict=True):
            ria = evaluate_partition(
                cs,
                direction,
                mechanism,
                purview,
                part,
                repertoire=rep,
                state=state,
            )
            evaluated.append((global_idx, ria))
            if shortcircuit and not ria:
                break
        if reordered:
            evaluated.sort(key=lambda pair: pair[0])

    eval_indices = [idx for idx, _ in evaluated]
    candidates = [ria for _, ria in evaluated]
    replay = _partition_replay(cs, candidates)
    mip_strategy = config.formalism.iit.mip_tie_resolution
    mip_names = (mip_strategy,) if isinstance(mip_strategy, str) else tuple(mip_strategy)
    lex_key = None
    if "PARTITION_LEX" in mip_names:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(
            cs,
            mechanism=mechanism,
            purview=purview,
            specified_state=state,
        )
    ties = tuple(
        resolve_ties.partitions(
            candidates, default=_null(phi=0), partition_replay=replay, lex_key=lex_key
        )
    )
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    others = [c for c in candidates if c is not winner]
    if (
        others
        and winner.normalized_phi is not None
        and all(c.normalized_phi is not None for c in others)
        and len(candidates) == len(parts_list)
    ):
        w = float(winner.normalized_phi)
        # numerics: exact — reported margin, not a selection.
        min_other = min(float(c.normalized_phi) for c in others)
        gap = min_other - w
        if replay is None and config.formalism.iit.version != "IIT_3_0":
            from pyphi.formalism.iit4._partition_scores import float_ties_minimum

            if float_ties_minimum(min_other, w):
                gap = 0.0
        winner.partition_margin = (
            replay.margin(winner, others) if replay else max(0.0, gap)
        )
    return winner, eval_indices, candidates


def evaluate_mechanism_partition_stride_summary(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    partitions: Iterable[Any],
    indices: Iterable[int],
    *,
    scheme: str,
    stride: tuple[int, int],
    state: Any | None = None,
) -> tuple[Any, Any]:
    """Evaluate a mechanism-partition stride and return ``(winner, StrideSummary)``.

    Streams ascending strides through :class:`~pyphi._selection.StrideSummaryFold`
    so dominated partition analyses are discarded immediately. Reordered
    (``bottleneck_first``) strides delegate to
    :func:`evaluate_mechanism_partition_stride` and summarize the sorted prefix.
    """
    from pyphi.campaign.merge import _pin_key
    from pyphi.campaign.models import StrideSummary

    mechanism, purview = _unit_pair(cs, mechanism, purview)
    if state is not None:
        if config.formalism.iit.version == "IIT_3_0":
            raise ValueError("passing `state` is not supported with IIT 3.0")
        _check_state(cs, purview, state)

    def _null(**kw: Any) -> Any:
        return _null_ria(
            direction,
            mechanism,
            purview,
            specified_state=state,
            unit_labels=cs.unit_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
            **kw,
        )

    def _empty_summary(ria: Any) -> StrideSummary:
        return StrideSummary(
            stride=stride,
            partition_count=0,
            evaluated_count=0,
            scheme=scheme,
            pin_key=_pin_key(ria),
        )

    if not purview:
        ria = _null(reasons=(NullResultReason.EMPTY_PURVIEW,))
        return ria, _empty_summary(ria)

    if (
        len(cs.substrate.factored_tpm.alphabet_sizes)
        > _ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
        and config.formalism.iit.version != "IIT_3_0"
    ):
        if direction == Direction.CAUSE:
            _, rep, _ = _ra.compact_cause_repertoire_bundle(cs, mechanism, purview)
        elif direction == Direction.EFFECT:
            rep = _ra.compact_effect_repertoire(cs, mechanism, purview)
        else:
            _validate.direction(direction)
            raise AssertionError("unreachable")
    else:
        rep = _ra.repertoire(cs, direction, mechanism, purview)

    if direction == Direction.CAUSE and np.all(rep == 0):
        ria = _null(reasons=(NullResultReason.UNREACHABLE_STATE,))
        return ria, _empty_summary(ria)

    parts_seq = partitions if isinstance(partitions, Sequence) else list(partitions)
    idx_seq = indices if isinstance(indices, Sequence) else list(indices)
    if len(parts_seq) != len(idx_seq):
        raise ValueError("partitions and indices must have the same length")
    if not parts_seq:
        ria = _null(phi=0)
        return ria, _empty_summary(ria)

    reordered = any(idx_seq[i] > idx_seq[i + 1] for i in range(len(idx_seq) - 1))
    if reordered:
        from pyphi.campaign.runner import _build_stride_summary

        pin_ria, eval_indices, candidates = evaluate_mechanism_partition_stride(
            cs,
            direction,
            mechanism,
            purview,
            parts_seq,
            idx_seq,
            state=state,
        )
        partition_indices = dict(zip(parts_seq, idx_seq, strict=True))
        if candidates and pin_ria.partition in partition_indices:
            summary = _build_stride_summary(
                pin_ria,
                pin_ria.partition_ties,
                stride,
                len(parts_seq),
                partition_indices,
                eval_indices,
                candidates,
                config.formalism.iit.mip_tie_resolution,
                scheme=scheme,
                pin_key=_pin_key(pin_ria),
            )
            return pin_ria, summary
        return pin_ria, _empty_summary(pin_ria)

    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    iit4 = config.formalism.iit.version != "IIT_3_0"
    replay_spec = _mechanism_replay_spec(cs, direction, mechanism, purview, state, rep)
    replay = replay_spec.build() if replay_spec is not None else None
    default_ria = _null(phi=0)
    mip_strategy = config.formalism.iit.mip_tie_resolution
    mip_names = (mip_strategy,) if isinstance(mip_strategy, str) else tuple(mip_strategy)
    lex_key = None
    if "PARTITION_LEX" in mip_names:
        from pyphi.automorphism import canonical_partition_key_fn

        lex_key = canonical_partition_key_fn(
            cs,
            mechanism=mechanism,
            purview=purview,
            specified_state=state,
        )
    inner_fold = mechanism_partition_fold(
        strategy=mip_strategy,
        exact_partition=iit4,
        replay=replay,
        replay_spec=replay_spec,
        default=default_ria,
        lex_key=lex_key,
    )
    stride_fold = StrideSummaryFold(
        inner_fold,
        global_indices=idx_seq,
        stride=stride,
        partition_count=len(parts_seq),
        strategy=config.formalism.iit.mip_tie_resolution,
        scheme=scheme,
        shortcircuit=shortcircuit,
        iit4=iit4,
        system_level=False,
        pin_key=_pin_key(default_ria),
    )
    acc = stride_fold.create()
    evaluated = 0
    complete = True
    for pos, part in enumerate(parts_seq):
        ria = evaluate_partition(
            cs,
            direction,
            mechanism,
            purview,
            part,
            repertoire=rep,
            state=state,
        )
        acc.add(ria, pos)
        evaluated += 1
        if shortcircuit and not ria:
            complete = evaluated == len(parts_seq)
            break
    selection, summary = acc.finish(complete=complete, evaluated=evaluated)
    ties = selection.ties
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    if selection.margin is not None:
        winner.partition_margin = selection.margin
    return winner, summary


def all_distinctions(cs: System, *, scope: Any | None = None, **kwargs: Any) -> Any:
    """Return the distinctions over all nonempty mechanisms or a given scope.

    Use a :class:`~pyphi.scope.CESScope` to restrict mechanisms or
    purviews. Keyword overrides for parallel distinction evaluation follow
    ``config.infrastructure.parallel_distinction_evaluation``.
    """
    from pyphi.formalism import _distinctions

    # Individual mechanism and purview filters belong to the lower-level
    # computation. Without a scope this query always covers the full system.
    if scope is None and kwargs:
        _conf.reject_unknown_kwargs("all_distinctions", kwargs)
    with cs._analysis_context():
        return _distinctions.compute_distinctions(cs, scope=scope, **kwargs)


# ---- system irreducibility ----


def sia(cs: System, **kwargs: Any) -> Any:
    """Run system irreducibility analysis via the active formalism."""
    import time

    from pyphi.provenance import stamp_wall_time

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    start = time.perf_counter()
    result = formalism.evaluate_system(cs, **kwargs)
    return stamp_wall_time(result, time.perf_counter() - start)
