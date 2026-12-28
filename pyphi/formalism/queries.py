"""The quantities that each version of IIT defines in its own way.

These functions compute φ, causes and effects, distinctions and φₛ as the version
in ``config.formalism.iit.version`` defines them. They are also methods of
:class:`~pyphi.system.System`, which is the usual way to call them: for example,
``system.mic(mechanism)`` is ``mic(system, mechanism)``. Unlike these functions,
the methods reject options they do not know and accept measures by name.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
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
from pyphi._selection import mechanism_partition_fold
from pyphi._selection import purview_selection_fold
from pyphi._units import Seen as _Seen
from pyphi._units import read_once
from pyphi._units import unit_pair
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.conf.constraints import incompatibility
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

from ._partition_ranges import search_partitions
from .base import FORMALISM_REGISTRY
from .base import MeasureNotCompatibleError
from .base import PhiFormalism

if TYPE_CHECKING:
    from pyphi.system import System
    from pyphi.types import Mechanism
    from pyphi.types import Purview
    from pyphi.types import UnitIndices


# ---- mechanism partition evaluation ----


def _check_state(cs: System, purview: Purview, state: Any) -> None:
    """Raise an error if ``state`` does not give a possible state of ``purview``."""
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
    """Return the irreducibility analysis of a mechanism for one partition.

    Its ``phi`` is the difference that the partition makes. :func:`find_mip` finds
    the partition that makes the least difference.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int, ...]
        The unit indices of the mechanism, in ascending order.
    purview : tuple[int, ...]
        The unit indices of the purview, in ascending order.
    partition : JointPartition
        The partition of the mechanism and the purview.
    repertoire : numpy.ndarray, optional
        The repertoire of the mechanism over the purview, if already computed.
    partitioned_repertoire : numpy.ndarray or float, optional
        The repertoire after the partition, if already computed. Under IIT 4.0,
        this is the probability of the specified state only.
    partitioned_repertoire_kwargs : dict, optional
        Options for computing the partitioned repertoire. Used by IIT 3.0 only.
    **kwargs
        ``state``: the specified state of the purview, as a
        :class:`~pyphi.models.state_specification.StateSpecification`. Required
        under IIT 4.0. ``mechanism_measure``: a measure to use in place of the
        configured one, as an object.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis for this partition.

    Raises
    ------
    TypeError
        If ``state`` is not a specified state.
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
    """Return the number of partitions that a complete search evaluates.

    ``known`` is the number of partitions that the caller supplied. None means that
    the partitions are those of the configured scheme, whose number depends only on
    the sizes of the mechanism and the purview.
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
    """Evaluate one partition. Defined at module level so that workers can receive it."""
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
    """Return what a worker needs to compare nearly tied partitions, or None.

    It is defined for one specified state under IIT 4.0 with the generalized
    intrinsic difference.
    """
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
    """Find the minimum partition of a mechanism for one specified state.

    Partitions are evaluated one after the other and only those tied for the
    minimum are kept, so memory does not grow with the number of partitions. The
    search stops at a partition with φ = 0 if ``shortcircuit_sia`` is on.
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
    selection = search_partitions(
        "mechanism",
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
    """Return the units in ascending order, for an object that cannot convert labels."""
    return tuple(sorted(nodes))


def _units(cs: Any, nodes: Any, seen: _Seen | None = None) -> UnitIndices:
    """Return the indices of a group of units, in ascending order.

    If ``cs`` is a system, the units can also be labels.
    """
    if seen is not None:
        nodes = read_once(nodes, seen)
    return getattr(cs, "_coerce_units", _sorted_units)(nodes)


def _unit_pair(cs: Any, mechanism: Any, purview: Any) -> tuple[Mechanism, Purview]:
    """Return the indices of a mechanism and a purview.

    They may be the same iterator, which is then read only once.
    """
    return unit_pair(getattr(cs, "_coerce_units", _sorted_units), mechanism, purview)


def _mechanism_and_purviews(
    cs: Any, mechanism: Any, purviews: Any
) -> tuple[Mechanism, Any]:
    """Return the indices of a mechanism and of each purview to consider for it."""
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
    """Return the purviews to search, and whether some with φ = 0 were left out.

    Purviews that the connections rule out are always left out (see
    :func:`~pyphi.core.repertoire_algebra.potential_purviews`). If the version of IIT
    allows it, so are those over which the transition probabilities make φ zero in
    every state. The second value tells whether there were any of these.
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
    """Return why there was no purview to evaluate for a mechanism.

    - :attr:`NullResultReason.NO_PURVIEWS`: the mechanism is empty, or none of the
      purviews given belongs to the system.
    - :attr:`NullResultReason.TPM_REDUCIBLE`: the transition probabilities rule out
      a purview that the connectivity allows.
    - :attr:`NullResultReason.CONNECTIVITY_REDUCIBLE`: the connectivity rules out
      every purview.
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
    """Return the purviews to consider for causes and for effects.

    An iterator that is given for both is read only once.
    """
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


def _check_measures(formalism: PhiFormalism, given: Mapping[str, Any]) -> None:
    """Raise an error if a version of IIT does not accept a measure given to a call.

    A function without a ``name`` is not a registered measure, and is not checked.
    """
    for argument, option in (
        ("mechanism_measure", "mechanism_phi_measure"),
        ("specification_measure", "specification_measure"),
    ):
        name = getattr(given.get(argument), "name", None)
        if name is not None:
            message = incompatibility(formalism, option, name, f"{argument}={name!r}")
            if message is not None:
                raise MeasureNotCompatibleError(message)


def find_mip(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    partitions: Any | None = None,
    state: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Return the irreducibility analysis of a mechanism over a purview.

    It gives φ and the minimum partition, the one that makes the least difference to
    the cause or effect of the mechanism over the purview.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    partitions : Iterable[JointPartition], optional
        The partitions to evaluate. Defaults to those that
        ``config.formalism.iit.mechanism_partition_scheme`` names.
    state : StateSpecification, optional
        The state of the purview for which to evaluate φ. By default, the state
        that the mechanism specifies. Not available under IIT 3.0.
    **kwargs
        ``mechanism_measure`` and, under IIT 4.0, ``specification_measure``
        replace the configured measures, as objects. ``parallel``, ``progress``
        and the other keys of
        ``config.infrastructure.parallel_mechanism_partition_evaluation``
        override that option.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis for the minimum partition. Its φ is 0 if the purview is
        empty, or if no state of a cause purview can lead to the state of the
        mechanism.

    Raises
    ------
    TypeError
        If ``state`` is not a specified state.
    ValueError
        If ``direction`` is neither cause nor effect, a unit does not exist or is
        repeated, or ``state`` or ``specification_measure`` is given under IIT 3.0.
    ~pyphi.formalism.base.MeasureNotCompatibleError
        If the version of IIT does not define a measure that is given.
    """
    mechanism, purview = _unit_pair(cs, mechanism, purview)
    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    if config.formalism.iit.version == "IIT_3_0":
        for option, value in (
            ("state", state),
            ("specification_measure", kwargs.get("specification_measure")),
        ):
            if value is not None:
                raise ValueError(f"passing `{option}` is not supported with IIT 3.0")
    elif state is not None:
        _check_state(cs, purview, state)
    if config.infrastructure.validate_config:
        _check_measures(formalism, kwargs)

    def null_mip(reason: NullResultReason) -> Any:
        return _null_ria(
            direction,
            mechanism,
            purview,
            specified_state=state,
            unit_labels=cs.unit_labels,
            mechanism_state=_utils.state_of(mechanism, cs.state),
            reasons=(reason,),
        )

    if not purview:
        return null_mip(NullResultReason.EMPTY_PURVIEW)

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
        return null_mip(NullResultReason.UNREACHABLE_STATE)

    parallel_kwargs = _conf.parallel_kwargs(
        dict(config.infrastructure.parallel_mechanism_partition_evaluation),
        **kwargs,
    )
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
    """Return the irreducibility analysis of a mechanism's cause over a purview.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mip`.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis for the minimum partition.
    """
    return find_mip(cs, Direction.CAUSE, mechanism, purview, **kwargs)


def effect_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> Any:
    """Return the irreducibility analysis of a mechanism's effect over a purview.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mip`.

    Returns
    -------
    RepertoireIrreducibilityAnalysis
        The analysis for the minimum partition.
    """
    return find_mip(cs, Direction.EFFECT, mechanism, purview, **kwargs)


def phi_cause_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> float:
    """Return the φ of a mechanism's cause over a purview.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mip`.
    """
    mip = cause_mip(cs, mechanism, purview, **kwargs)
    return mip.phi if mip else 0


def phi_effect_mip(
    cs: System,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    **kwargs: Any,
) -> float:
    """Return the φ of a mechanism's effect over a purview.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mip`.
    """
    mip = effect_mip(cs, mechanism, purview, **kwargs)
    return mip.phi if mip else 0


def phi(
    cs: System,
    mechanism: Iterable[int | str],
    purview: Iterable[int | str],
    **kwargs: Any,
) -> float:
    """Return the smaller of a mechanism's cause and effect φ over one purview.

    Here the cause and the effect have the same purview. In a distinction each has
    its own; use :func:`phi_max` for the φ_d of a distinction.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purview : Iterable[int or str]
        The units of the purview, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mip` for each direction.
    """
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
    """Return the cause or effect of a mechanism over one purview."""
    return mice_class(find_mip(system, direction, mechanism, purview))


def _purview_cost(purview: tuple[int, ...]) -> int:
    """Estimate the work for a purview by its number of states, for binary units."""
    return 1 << len(purview)


def find_mice(
    cs: System,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Any | None = None,
    **kwargs: Any,
) -> Any:
    """Return the maximally irreducible cause or effect of a mechanism.

    This is the cause or effect over the purview with the largest φ.
    ``config.formalism.iit.purview_tie_resolution`` determines what happens if
    several purviews tie.

    Parameters
    ----------
    cs : System
        The system.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    purviews : Iterable[Iterable[int or str]], optional
        The purviews to consider. By default, all those in the system.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_purview_evaluation`` override that
        option. Other names are ignored.

    Returns
    -------
    MaximallyIrreducibleCause or MaximallyIrreducibleEffect
        The cause or effect. If there is no purview to evaluate, its φ is 0, its
        purview is empty and ``reasons`` tells why.

    Raises
    ------
    ValueError
        If ``direction`` is neither cause nor effect, or a unit does not exist or
        is repeated.

    Notes
    -----
    Purviews that the connections rule out are not evaluated (see
    :meth:`System.potential_purviews <pyphi.system.System.potential_purviews>`). Under
    IIT 4.0, neither are those that the transition probabilities make reducible in every
    state. If the largest φ is 0, such purviews are therefore missing from the ties.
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
        winner = ties[0]
        margin = None
        if _reports_purview_margin():
            margin = selection.margin
            if margin is None and skipped_zeros:
                # numerics: exact — the only rivals have φ = 0.
                margin = max(0.0, float(winner.phi))
        for tie in ties:
            tie.set_purview_ties(ties, margin)
    _validate_mice_bounds(winner, cs, direction, mechanism)
    return winner


def mic(cs: System, mechanism: tuple[int, ...], **kwargs: Any) -> Any:
    """Return the maximally irreducible cause of a mechanism.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mice`.

    Returns
    -------
    MaximallyIrreducibleCause
        The cause over the purview with the largest φ.
    """
    return find_mice(cs, Direction.CAUSE, mechanism, **kwargs)


def mie(cs: System, mechanism: tuple[int, ...], **kwargs: Any) -> Any:
    """Return the maximally irreducible effect of a mechanism.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    **kwargs
        Passed to :func:`find_mice`.

    Returns
    -------
    MaximallyIrreducibleEffect
        The effect over the purview with the largest φ.
    """
    return find_mice(cs, Direction.EFFECT, mechanism, **kwargs)


def phi_max(cs: System, mechanism: Iterable[int | str]) -> float:
    """Return φ_d, the integrated information of the distinction of a mechanism.

    This is the smaller of the φ of the mechanism's maximally irreducible cause and
    that of its maximally irreducible effect. It is 0 if the mechanism does not
    specify a distinction.

    Parameters
    ----------
    cs : System
        The system.
    mechanism : Iterable[int or str]
        The units of the mechanism, as indices or labels in any order.
    """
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
    """Return the distinction that a mechanism specifies.

    It consists of the mechanism's maximally irreducible cause and its maximally
    irreducible effect, and its φ_d is the smaller of their φ. The mechanism does
    not specify a distinction if φ_d is 0. The object returned is then false in a
    condition such as ``if distinction:``.

    Parameters
    ----------
    cs : System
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
        Passed to :func:`find_mice` for each direction.

    Returns
    -------
    Distinction
        The distinction.

    Notes
    -----
    If ``config.formalism.iit.shortcircuit_distinctions`` is on, the effect is not
    computed once the cause is found to have φ = 0, and the cause is not computed if
    the mechanism has no effect purview to evaluate. The part left out has the
    reason ``OTHER_DIRECTION_REDUCIBLE``. φ_d is the same either way.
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
    """Whether differences in φ between purviews are exact.

    They are not with ``mip_search="UPPER_BOUND"``, which gives upper bounds of φ.
    """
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
    """Return the best cause or effect from the analyses of different purviews.

    This selects as :func:`find_mice` does, for analyses that were computed
    separately, such as by the tasks of a campaign.

    Parameters
    ----------
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    rias : Iterable[RepertoireIrreducibilityAnalysis]
        The analysis of the mechanism over each purview.
    canonical_purviews : Iterable[tuple[int, ...]]
        All of the purviews, in the order in which :func:`find_mice` evaluates
        them. If several still tie, the first of them is returned.
    system : System, optional
        The system. If given, and ``config.infrastructure.validate_phi_bounds`` is
        on, φ is checked against its upper bounds.
    mechanism : tuple[int, ...], optional
        The mechanism, for the same check. Defaults to that of the best analysis.
    default : optional
        What to return if there are no analyses.

    Returns
    -------
    MaximallyIrreducibleCause or MaximallyIrreducibleEffect
        The cause or effect with the largest φ.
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
    winner = ties[0]
    margin = None
    others = [m for m in all_mice if m is not winner]
    if others and _reports_purview_margin():
        # numerics: exact — reported margin, not a selection.
        best_rival = max(float(m.phi) for m in others)
        # numerics: exact — reported margin, not a selection.
        margin = max(0.0, float(winner.phi) - best_rival)
    for tie in ties:
        tie.set_purview_ties(ties, margin)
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


def all_distinctions(cs: System, *, scope: Any | None = None, **kwargs: Any) -> Any:
    """Return the distinctions of a system.

    Parameters
    ----------
    cs : System
        The system.
    scope : CESScope, optional
        The mechanisms and purviews to consider. All of them by default.
    **kwargs
        ``parallel``, ``progress`` and the other keys of
        ``config.infrastructure.parallel_distinction_evaluation`` override that
        option.

    Returns
    -------
    UnresolvedDistinctions
        Every distinction with φ_d > 0. Under IIT 4.0, these include distinctions
        that are not congruent with the cause and effect states that the system
        specifies. They are not part of its cause-effect structure.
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
    """Return the irreducibility analysis of a system, including φₛ.

    Parameters
    ----------
    cs : System
        The system.
    **kwargs
        The options of :meth:`System.sia() <pyphi.system.System.sia>`, except
        ``formalism``.

    Returns
    -------
    SystemIrreducibilityAnalysis or IIT3SystemIrreducibilityAnalysis
        The analysis for the minimum partition.
    """
    import time

    from pyphi.provenance import stamp_wall_time

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    start = time.perf_counter()
    result = formalism.evaluate_system(cs, **kwargs)
    return stamp_wall_time(result, time.perf_counter() - start)
