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
from collections.abc import Iterator
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import conf as _conf
from pyphi import numerics
from pyphi import resolve_ties
from pyphi import utils as _utils
from pyphi import validate as _validate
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
from pyphi.parallel import map_reduce
from pyphi.partition import mechanism_partitions

from .base import FORMALISM_REGISTRY

if TYPE_CHECKING:
    from pyphi.system import System
    from pyphi.types import Mechanism
    from pyphi.types import NodeIndices
    from pyphi.types import Purview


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
    _validate.node_states(state.state, sizes, purview)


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

    Used by formalism MIP-search routines to evaluate all candidate
    mechanism partitions for a (state, direction, mechanism, purview)
    combination.
    """
    # The sweep below stops at the first reducible partition, so the scheme's
    # partitions are consumed lazily and their construction stops with it. A
    # caller-supplied set is a concrete collection and is taken as given.
    if partitions is None:
        partitions = mechanism_partitions(mechanism, purview, cs.node_labels)
        n_partitions = None
    else:
        partitions = tuple(partitions)
        n_partitions = len(partitions)

    def _eval(partition: Any) -> Any:
        return evaluate_partition(
            cs,
            direction,
            mechanism,
            purview,
            partition,
            repertoire=repertoire,
            state=specified_state,
            **kwargs,
        )

    candidate_mips = map_reduce(
        _eval,
        partitions,
        shortcircuit_func=(
            _utils.is_falsy
            if config.formalism.iit.shortcircuit_sia
            else _never_shortcircuit
        ),
        desc="Evaluating mechanism partitions",
        **parallel_kwargs,
    )
    assert candidate_mips is not None, "map_reduce() should not return None"
    candidates = list(candidate_mips)

    ties = tuple(
        resolve_ties.partitions(
            candidates,
            default=_null_ria(
                direction,
                mechanism,
                purview,
                phi=0,
                specified_state=specified_state,
                node_labels=cs.node_labels,
                mechanism_state=_utils.state_of(mechanism, cs.state),
            ),
        )
    )
    for tie in ties:
        tie.set_partition_ties(ties)
    winner = ties[0]
    # The margin is only meaningful when every partition was evaluated: a
    # short-circuited sweep yields a truncated prefix whose gap says nothing
    # about the full partition set.
    others = [c for c in candidates if c is not winner]
    if (
        others
        and winner.normalized_phi is not None
        and all(c.normalized_phi is not None for c in others)
        and len(candidates) == _partition_total(n_partitions, mechanism, purview)
    ):
        # numerics: exact — reported margin, not a selection.
        gap = min(float(c.normalized_phi) for c in others) - float(winner.normalized_phi)
        winner.partition_margin = max(0.0, gap)
    return winner


type _Seen = dict[int, tuple[Iterator[Any], tuple[int, ...]]]


def _units(cs: Any, nodes: Any, seen: _Seen | None = None) -> NodeIndices:
    """``nodes`` as sorted node indices of ``cs``, given in any order and,
    for a System, as indices or labels."""
    if seen is not None and type(nodes) is not tuple and isinstance(nodes, Iterator):
        # Keep the iterator alive. A generator of candidates can otherwise
        # reuse its predecessor's id for a different set of units.
        key = id(nodes)
        if key not in seen:
            seen[key] = (nodes, _units(cs, nodes))
        return seen[key][1]
    coerce = getattr(cs, "_coerce_units", None)
    return coerce(nodes) if coerce is not None else tuple(sorted(nodes))


def _unit_pair(cs: Any, mechanism: Any, purview: Any) -> tuple[Mechanism, Purview]:
    """Coerce both arguments, consuming a shared iterator just once."""
    units = _units(cs, mechanism)
    return units, units if purview is mechanism else _units(cs, purview)


def _mechanism_and_purviews(
    cs: Any, mechanism: Any, purviews: Any
) -> tuple[Mechanism, Any]:
    """Read a mechanism and any candidates with one shared iterator cache."""
    if purviews is None:
        return _units(cs, mechanism), None
    seen: _Seen = {}
    units = _units(cs, mechanism, seen)
    return units, [_units(cs, p, seen) for p in purviews]


def _null_mice_reason(
    cs: Any, mechanism: tuple[int, ...], purviews: Any
) -> NullResultReason:
    """Why a MICE search found nothing to evaluate.

    An empty mechanism, or an explicit list that names no purview of this
    system, is :attr:`NullResultReason.NO_PURVIEWS`. Every other empty
    result is the connectivity shortcut: no unit is linked to the mechanism
    in this direction, or every linked purview is block-reducible, so φ is
    0 and no repertoire is computed.
    """
    if not mechanism:
        return NullResultReason.NO_PURVIEWS
    if purviews is not None and not _utils.explicit_subsets(cs.node_indices, purviews):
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
            node_labels=cs.node_labels,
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

    if partitions is not None:
        partitions = tuple(partitions)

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
    if not numerics.is_positive(float(cause_phi)):
        return cause_phi
    return min(cause_phi, phi_effect_mip(cs, mechanism, purview, **kwargs))


# ---- MICE / MIE search ----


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
    When ``config.infrastructure.validate_phi_bounds``
    is set and a purview is found, the winning φ is checked against the
    distinction and partition upper bounds. The bounds are certified for
    binary units under IIT 4.0 with the generalized intrinsic difference;
    outside that domain the check is skipped.
    """
    mechanism, purviews = _mechanism_and_purviews(cs, mechanism, purviews)
    purviews_list = _ra.potential_purviews(cs, direction, mechanism, purviews)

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
        null_reason = _null_mice_reason(cs, mechanism, purviews)
    no_purviews = mice_class(
        _null_ria(
            direction,
            mechanism,
            (),
            reasons=(null_reason,),
            node_labels=cs.node_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
        )
    )

    if not purviews_list:
        return no_purviews

    def _find_mip(purview: tuple[int, ...]) -> Any:
        return find_mip(cs, direction, mechanism, purview)

    parallel_kwargs = _conf.parallel_kwargs(
        dict(config.infrastructure.parallel_purview_evaluation),
        **kwargs,
    )

    from pyphi.parallel import _in_worker

    winner = None
    if not any(
        key in kwargs
        for key in (
            "partitions",
            "state",
            "mechanism_measure",
            "specification_measure",
        )
    ) and (
        not parallel_kwargs.get("parallel", False)
        or _in_worker.get()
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
        )

    if winner is None:
        mip_results = map_reduce(
            _find_mip,
            purviews_list,
            total=len(purviews_list),
            desc="Evaluating purviews",
            # Cost ~ repertoire state space over the purview (2**|purview|);
            # heterogeneous across purviews, cheap and exact.
            size_func=lambda purview: 2 ** len(purview),
            **parallel_kwargs,
        )

        # Parallel evaluation returns results in completion / cost-bin order;
        # restore the canonical purview enumeration order so tie resolution
        # selects the same winner as sequential evaluation.
        order = {purview: index for index, purview in enumerate(purviews_list)}
        mip_results = sorted(mip_results, key=lambda ria: order[ria.purview])

        all_mice = [mice_class(result) for result in mip_results]
        ties = tuple(resolve_ties.purviews(all_mice, default=no_purviews))
        for tie in ties:
            tie.set_purview_ties(ties)
        winner = ties[0]
        # The purview sweep is always exhaustive, so the margin is exact
        # whenever a competing purview exists.
        other_mice = [m for m in all_mice if m is not winner]
        if other_mice:
            # numerics: exact — reported margin, not a selection.
            best_rival_phi = max(float(m.phi) for m in other_mice)
            # numerics: exact — reported margin, not a selection.
            winner.purview_margin = max(0.0, float(winner.phi) - best_rival_phi)
    if config.infrastructure.validate_phi_bounds and winner.purview:
        from pyphi.formalism.iit4 import bounds

        bounds.check_phi_bound(
            winner.phi,
            lambda: bounds.distinction_phi_upper_bound(mechanism, winner.purview),
            system=cs,
            label=f"MICE phi ({direction.name}, mechanism={mechanism}, "
            f"purview={winner.purview})",
        )
        bounds.check_phi_bound(
            winner.phi,
            lambda: bounds.partition_phi_upper_bound(winner.partition),
            system=cs,
            label=f"MICE MIP phi ({direction.name}, mechanism={mechanism}, "
            f"purview={winner.purview})",
        )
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

    if shortcircuit and not _ra.potential_purviews(
        cs, Direction.EFFECT, mechanism, effect_purviews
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
                node_labels=cs.node_labels,
                mechanism_state=_utils.state_of(mechanism, cs.state),
            )
        )
        return Distinction(mechanism=mechanism, cause=cause, effect=effect)

    cause = find_mice(cs, Direction.CAUSE, mechanism, purviews=cause_purviews, **kwargs)
    if shortcircuit and not numerics.is_positive(float(cause.phi)):
        effect = MaximallyIrreducibleEffect(
            _null_ria(
                Direction.EFFECT,
                mechanism,
                (),
                reasons=(NullResultReason.OTHER_DIRECTION_REDUCIBLE,),
                node_labels=cs.node_labels,
                mechanism_state=_utils.state_of(mechanism, cs.state),
            )
        )
        return Distinction(mechanism=mechanism, cause=cause, effect=effect)

    effect = find_mice(
        cs, Direction.EFFECT, mechanism, purviews=effect_purviews, **kwargs
    )
    return Distinction(mechanism=mechanism, cause=cause, effect=effect)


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
    exact ``purview_margin``, and runs ``validate_phi_bounds`` when ``system``
    is supplied. Shared by :func:`find_mice` and sharded campaign merges.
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
    if others:
        # numerics: exact — reported margin, not a selection.
        best_rival = max(float(m.phi) for m in others)
        # numerics: exact — reported margin, not a selection.
        winner.purview_margin = max(0.0, float(winner.phi) - best_rival)
    if (
        system is not None
        and config.infrastructure.validate_phi_bounds
        and winner.purview
    ):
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
    return winner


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
            node_labels=cs.node_labels,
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
    ties = tuple(resolve_ties.partitions(candidates, default=_null(phi=0)))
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
        # numerics: exact — reported margin, not a selection.
        gap = min(float(c.normalized_phi) for c in others) - float(winner.normalized_phi)
        winner.partition_margin = max(0.0, gap)
    return winner, eval_indices, candidates


def all_distinctions(cs: System, *, scope: Any | None = None, **kwargs: Any) -> Any:
    """Return the distinctions over all nonempty mechanisms or a given scope.

    Use a :class:`~pyphi.scope.CESScope` to restrict mechanisms or
    purviews. Keyword overrides for parallel distinction evaluation follow
    ``config.infrastructure.parallel_distinction_evaluation``.
    """
    from pyphi.formalism import iit3

    # Individual mechanism and purview filters belong to the lower-level
    # computation. Without a scope this query always covers the full system.
    if scope is None and kwargs:
        _conf.reject_unknown_kwargs("all_distinctions", kwargs)
    return iit3._compute_distinctions(cs, scope=scope, **kwargs)


# ---- system irreducibility ----


def sia(cs: System, **kwargs: Any) -> Any:
    """Run system irreducibility analysis via the active formalism."""
    import time

    from pyphi.provenance import stamp_wall_time

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    start = time.perf_counter()
    result = formalism.evaluate_system(cs, **kwargs)
    return stamp_wall_time(result, time.perf_counter() - start)
