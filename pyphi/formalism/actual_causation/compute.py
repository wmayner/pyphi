"""The steps in the computation of actual causation (Albantakis et al. 2019).

:mod:`pyphi.actual` is the interface to them. Of use on their own are
:data:`partitioned_repertoire_schemes`, the rules for the repertoire of a
partitioned occurrence, and the functions :func:`probability_distance` and
:func:`account_distance`.
"""

from __future__ import annotations

import functools
import logging
from decimal import Decimal
from itertools import chain
from math import inf
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import conf
from pyphi import connectivity
from pyphi import numerics
from pyphi import resolve_ties
from pyphi._selection import AcSiaSelectionFold
from pyphi._units import NonemptySubsets
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.measures.distribution import actual_causation_measures as measures
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.distribution import weighted_pointwise_mutual_information
from pyphi.measures.protocols import DistributionMeasure
from pyphi.models import Account
from pyphi.models import AcRepertoireIrreducibilityAnalysis
from pyphi.models import AcSystemIrreducibilityAnalysis
from pyphi.models import CausalLink
from pyphi.models import DirectedAccount
from pyphi.models import DirectedJointPartition
from pyphi.models import NullResultReason
from pyphi.models import _null_ac_ria
from pyphi.models import _null_ac_sia
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types
from pyphi.registry import Registry

from . import _probability

if TYPE_CHECKING:
    from pyphi.actual import Transition
    from pyphi.protocols import RepertoireProvider

    from .formalism import _Algorithms

log = logging.getLogger(__name__)


class PartitionedRepertoireSchemeRegistry(Registry):
    """The rules for the repertoire of a partitioned occurrence, by name.

    :data:`partitioned_repertoire_schemes` holds the names that
    ``config.formalism.actual_causation.partitioned_repertoire_scheme`` accepts. The
    built-in one is ``"PRODUCT"``, the definition of the paper: the product of the
    repertoires of the parts (Albantakis et al. 2019, Eq. 8 for effects and Eq. 10
    for causes).

    To add a rule, register a function that takes three arguments: the transition in
    one direction (a :class:`~pyphi.actual.TransitionSystem`), the direction, and the
    partition (a :class:`~pyphi.models.partitions.JointPartition`). It returns the
    distribution over the states of the purview, in the form that
    :meth:`Transition.repertoire() <pyphi.actual.Transition.repertoire>` returns.
    Then set the option to its name. Registration applies only to the current
    process, so the new name cannot be used with
    ``config.infrastructure.parallel = True``.

    Examples
    --------
    Give each state of the purview the same probability after any partition:

    >>> import numpy as np
    >>> import pyphi
    >>> from pyphi import Direction
    >>> @partitioned_repertoire_schemes.register("UNIFORM")
    ... def uniform(system, direction, partition):
    ...     repertoire = system.repertoire(direction, (), partition.purview)
    ...     return np.full(repertoire.shape, 1 / repertoire.size)
    >>> substrate = pyphi.examples.actual_causation_substrate()
    >>> gates = ("OR", "AND")
    >>> transition = pyphi.actual.Transition(substrate, (1, 0), (1, 0), gates, gates)
    >>> with pyphi.config.override(partitioned_repertoire_scheme="UNIFORM"):
    ...     transition.find_mip(Direction.EFFECT, gates, gates).alpha
    2.0

    Remove it again:

    >>> del partitioned_repertoire_schemes.store["UNIFORM"]
    """

    desc = "partitioned-repertoire schemes"


partitioned_repertoire_schemes = PartitionedRepertoireSchemeRegistry()
"""The rules for the repertoire of a partitioned occurrence, by name.

The option ``config.formalism.actual_causation.partitioned_repertoire_scheme``
selects one."""


def _resolve_repertoire_scheme(scheme=None):
    """Return ``scheme``, or the configured one if it is None."""
    if scheme is None:
        name = config.formalism.actual_causation.partitioned_repertoire_scheme
        return partitioned_repertoire_schemes[name]
    return scheme


@partitioned_repertoire_schemes.register("PRODUCT")
def _partitioned_repertoire_product(
    transition_system: RepertoireProvider,
    direction: Direction,
    partition: Any,
) -> Any:
    """Return the product of the repertoires of the parts."""
    repertoires = [
        transition_system.repertoire(direction, part.mechanism, part.purview)
        for part in partition
    ]
    return functools.reduce(np.multiply, repertoires)


def probability_distance(
    p: _probability.Probability,
    q: _probability.Probability,
    measure: str | None = None,
    *,
    alpha_measure: DistributionMeasure | None = None,
    signed: bool = False,
) -> float:
    """Return how much larger one probability is than another, by the measure of α.

    The default measure, ``"PMI"``, is log₂(p / q). It gives the cause or effect
    information when ``q`` is the probability of a state without the mechanism, and α
    when it is the probability after the minimum information partition.

    Parameters
    ----------
    p : float or decimal.Decimal
        The probability of a state given the mechanism. PMI and WPMI accept a
        Decimal, for a probability that is too small for a float.
    q : float or decimal.Decimal
        The probability to compare it with.
    measure : str, optional
        The name of a measure in
        :data:`pyphi.measures.distribution.actual_causation_measures`. Defaults to
        ``config.formalism.actual_causation.alpha_measure``.
    alpha_measure : callable, optional
        The measure as a function, in place of ``measure``.
    signed : bool, optional
        What PMI and WPMI return if one of the probabilities is zero. By default,
        this is 0. If True, it is +∞ for ``q`` = 0, and for ``p`` = 0 it is −∞ with
        PMI and 0 with WPMI. It is always 0 if both are zero.

    Returns
    -------
    float
        The value, rounded to ``config.numerics.precision`` decimal places. It is
        negative if ``p`` is the smaller one.

    Raises
    ------
    ValueError
        If both ``measure`` and ``alpha_measure`` are given.
    KeyError
        If no measure has the name ``measure``.
    FloatingPointError
        If a Decimal is given for a measure other than PMI and WPMI.

    Examples
    --------
    >>> probability_distance(0.5, 0.25, measure="PMI")
    1.0
    >>> probability_distance(0.5, 0.25, measure="WPMI")
    0.5
    """
    if alpha_measure is not None and measure is not None:
        raise ValueError(
            "probability_distance accepts at most one of "
            "`measure` or `alpha_measure`; got both."
        )
    if alpha_measure is None:
        name = (
            config.formalism.actual_causation.alpha_measure
            if measure is None
            else measure
        )
        measure_func = measures[name]
    else:
        measure_func = alpha_measure
    weighted = measure_func is weighted_pointwise_mutual_information
    scaled = isinstance(p, Decimal) or isinstance(q, Decimal)
    if (signed or scaled) and (weighted or measure_func is pointwise_mutual_information):
        if p == 0.0:
            return -inf if signed and q > 0.0 and not weighted else 0.0
        if q == 0.0:
            return inf if signed else 0.0
        if scaled:
            dist = _probability.log_ratio(p, q, weighted=weighted)
        else:
            dist = pointwise_mutual_information(float(p), float(q))
            if weighted:
                dist *= float(p)
    elif scaled:
        raise FloatingPointError(
            "Cannot pass a positive probability below the normal float range "
            "to a custom actual-causation measure."
        )
    else:
        dist = measure_func(float(p), float(q))
    return round(dist, config.numerics.precision)


def account_distance(A1, A2):
    """Return the total α of one causal account minus that of another.

    For the account of a transition and its account after the minimum information
    partition, this is 𝒜 (Albantakis et al. 2019, Eqs. A1-A3).

    Parameters
    ----------
    A1 : Account or DirectedAccount
        The first account.
    A2 : Account or DirectedAccount
        The account whose total α is subtracted.
    """
    return A1._sum_alpha - A2._sum_alpha


def _resolve_mechanism_scheme(scheme):
    """Return ``scheme``, or the configured one if it is None."""
    if scheme is None:
        return partition_types[
            config.formalism.actual_causation.mechanism_partition_scheme
        ]
    return scheme


def _ac_mechanism_partitions(mechanism, purview, unit_labels=None, scheme=None):
    """Return the partitions of a mechanism and a purview for actual causation.

    ``scheme`` is the function that generates them, by default the configured one.
    The default setting, ``JOINT_PARTITION_ALL``, gives those of Albantakis et al.
    (2019), Eqs. 7 and 9 and Fig. 3. For a mechanism of one unit, that is only the
    partition that separates it from the whole purview.
    """
    return _resolve_mechanism_scheme(scheme)(mechanism, purview, unit_labels)


def _find_mip(
    transition: Transition,
    direction,
    mechanism,
    purview,
    allow_neg=False,
    *,
    alpha_measure: DistributionMeasure | None = None,
    partitioned_repertoire_scheme=None,
    mechanism_partition_scheme=None,
):
    """Return the analysis of a mechanism over a purview, with its α.

    α is the smallest value of :func:`probability_distance` over the partitions. Unless
    ``allow_neg`` is True, the search stops at the first partition with a value of 0 or
    less and returns an analysis with α = 0.

    Parameters
    ----------
    transition : Transition
        The transition.
    direction : Direction
        ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    allow_neg : bool
        Whether α can be negative.
    alpha_measure : callable, optional
        The measure of α. Defaults to the configured one.
    partitioned_repertoire_scheme : callable, optional
        The rule for the partitioned repertoire. Defaults to the configured one.
    mechanism_partition_scheme : callable, optional
        The function that generates the partitions. Defaults to the configured one.

    Returns
    -------
    AcRepertoireIrreducibilityAnalysis
        The analysis for the minimum information partition.
    """
    if not purview:
        return _null_ac_ria(
            transition.mechanism_state(direction),
            direction,
            mechanism,
            purview,
            reasons=[NullResultReason.EMPTY_PURVIEW],
            unit_labels=transition.unit_labels,
        )

    probability = _probability.for_ratio(
        transition.probability, direction, mechanism, purview
    )

    def candidates():
        for partition in _ac_mechanism_partitions(
            mechanism, purview, transition.unit_labels, mechanism_partition_scheme
        ):
            partitioned_probability = _probability.for_ratio(
                transition.partitioned_probability,
                direction,
                partition,
                partitioned_repertoire_scheme=partitioned_repertoire_scheme,
            )
            alpha = probability_distance(
                probability,
                partitioned_probability,
                alpha_measure=alpha_measure,
                signed=allow_neg,
            )
            if not allow_neg and (numerics.eq(alpha, 0) or alpha < 0):
                yield _null_ac_ria(
                    transition.mechanism_state(direction),
                    direction,
                    mechanism,
                    purview,
                    partition,
                    reasons=[NullResultReason.REDUCIBLE_OVER_PARTITION],
                    unit_labels=transition.unit_labels,
                )
                return
            yield AcRepertoireIrreducibilityAnalysis(
                state=transition.mechanism_state(direction),
                direction=direction,
                mechanism=mechanism,
                purview=purview,
                partition=partition,
                probability=probability,
                partitioned_probability=partitioned_probability,
                unit_labels=transition.unit_labels,
                alpha=alpha,
            )

    outcome = resolve_ties._resolve_ac_search(
        candidates(), resolve_ties.resolve_ac_partition_tie
    )
    if outcome is None:
        return None
    winner = outcome.resolved
    if winner is not None and len(outcome.tied_set) > 1:
        winner.set_partition_ties(outcome.tied_set)
    return winner


def _keep_alpha(alpha: float, allow_neg: bool) -> bool:
    """Return whether a link with this α belongs in a causal account."""
    if allow_neg:
        return not numerics.eq(alpha, 0)
    return numerics.is_positive(alpha)


def _find_causal_link(
    transition: Transition,
    direction,
    mechanism,
    purviews=None,
    allow_neg=False,
    *,
    alpha_measure: DistributionMeasure | None = None,
    partitioned_repertoire_scheme=None,
    mechanism_partition_scheme=None,
):
    """Return the actual cause or effect of a mechanism.

    This is the purview with the largest α. If several tie, the link lists them in its
    ``extended_purview``; :mod:`pyphi.resolve_ties` determines which is its
    ``purview``.

    Parameters
    ----------
    transition : Transition
        The transition.
    direction : Direction
        ``Direction.CAUSE`` for the actual cause, ``Direction.EFFECT`` for the
        actual effect.
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purviews : Iterable[tuple[int, ...]], optional
        The unit indices of each purview to consider. All of them by default.
    allow_neg : bool
        Whether α can be negative.
    alpha_measure, partitioned_repertoire_scheme, mechanism_partition_scheme : optional
        As in :func:`_find_mip`.

    Returns
    -------
    CausalLink
        The link. Its α is 0 and its purview is None if there is no actual cause or
        effect. A purview with α = 0 is never one.
    """
    purviews = transition._potential_purviews(direction, mechanism, purviews)

    # Find the maximal RIA over the remaining purviews.
    if not purviews:
        max_ria = _null_ac_ria(
            transition.mechanism_state(direction),
            direction,
            mechanism,
            None,
            reasons=[NullResultReason.NO_PURVIEWS],
            unit_labels=transition.unit_labels,
        )
        return CausalLink(max_ria)

    # Finds rias with maximum alpha
    all_ria = (
        _find_mip(
            transition,
            direction,
            mechanism,
            purview,
            allow_neg=allow_neg,
            alpha_measure=alpha_measure,
            partitioned_repertoire_scheme=partitioned_repertoire_scheme,
            mechanism_partition_scheme=mechanism_partition_scheme,
        )
        for purview in purviews
    )
    valid_ria = (
        ria for ria in all_ria if ria is not None and _keep_alpha(ria.alpha, allow_neg)
    )
    outcome = resolve_ties._resolve_ac_search(
        valid_ria, resolve_ties.resolve_ac_causal_link_tie
    )
    if outcome is None:
        return CausalLink(
            _null_ac_ria(
                transition.mechanism_state(direction),
                direction,
                mechanism,
                None,
                reasons=[NullResultReason.NO_POSITIVE_ALPHA],
                unit_labels=transition.unit_labels,
            )
        )
    winner = outcome.resolved
    assert winner is not None, "AC causal-link cascade returned no winner"
    extended_purview = tuple(r.purview for r in outcome.tied_set)
    purview_ties = tuple(outcome.tied_set) if len(outcome.tied_set) > 1 else None
    return CausalLink(winner, extended_purview, purview_ties=purview_ties)


def _directed_account(
    transition,
    direction,
    mechanisms=None,
    purviews=None,
    allow_neg=False,
    *,
    algorithms: _Algorithms | None = None,
    **options,
):
    """Return the causal links of a transition in one direction.

    ``mechanisms`` and ``purviews`` restrict the search to these sets of unit indices.
    Links with α = 0 are left out, and so are those with a negative α unless
    ``allow_neg`` is True. ``algorithms`` holds the measure and partition rules, and
    ``options`` the options of parallel computation.
    """
    mechanism_indices = transition.mechanism_indices(direction)
    if mechanisms is None:
        mechanisms = NonemptySubsets(mechanism_indices)
    elif not isinstance(mechanisms, NonemptySubsets):
        available = set(mechanism_indices)
        mechanisms = tuple(
            m for m in dict.fromkeys(mechanisms) if available.issuperset(m)
        )
    parallel_kwargs = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_distinction_evaluation),
        **options,
    )
    links = map_reduce(
        _evaluate_causal_link,
        mechanisms,
        total=mechanisms.total if isinstance(mechanisms, NonemptySubsets) else None,
        ordered=True,
        map_kwargs={
            "transition": transition,
            "direction": direction,
            "purviews": purviews,
            "allow_neg": allow_neg,
            **(algorithms or {}),
        },
        desc="Evaluating causal links",
        **parallel_kwargs,
    )
    return DirectedAccount(link for link in links if _keep_alpha(link.alpha, allow_neg))


def _evaluate_causal_link(mechanism, *, transition, direction, **kwargs):
    """Return the causal link of one mechanism."""
    return _find_causal_link(transition, direction, mechanism, **kwargs)


def _account(
    transition,
    direction=Direction.BIDIRECTIONAL,
    allow_neg=False,
    **kwargs,
):
    """Return the causal links of a transition, in both directions or in one.

    The result is an :class:`~pyphi.models.Account` for ``Direction.BIDIRECTIONAL``,
    the default, and a :class:`~pyphi.models.DirectedAccount` otherwise. The other
    arguments are those of :func:`_directed_account`.
    """

    def directed(d):
        return _directed_account(transition, d, allow_neg=allow_neg, **kwargs)

    if direction != Direction.BIDIRECTIONAL:
        return directed(direction)
    return Account(chain(directed(Direction.CAUSE), directed(Direction.EFFECT)))


def _evaluate_partition(
    partition,
    transition,
    unpartitioned_account,
    direction=Direction.BIDIRECTIONAL,
    algorithms: _Algorithms | None = None,
):
    """Return the irreducibility analysis of a transition for one partition."""
    partitioned_transition = transition.apply_partition(partition)
    # Inside the partition sweep, so sequential and without its own bar.
    partitioned_account = _account(
        partitioned_transition,
        direction,
        algorithms=algorithms,
        parallel=False,
        progress=False,
    )

    log.debug("Finished evaluating %s.", partition)
    alpha = account_distance(unpartitioned_account, partitioned_account)

    return AcSystemIrreducibilityAnalysis(
        alpha=numerics.round_to_precision(alpha),
        direction=direction,
        account=unpartitioned_account,
        partitioned_account=partitioned_account,
        partition=partition,
        before_state=transition.before_state,
        after_state=transition.after_state,
        size=len(transition),
        unit_indices=transition.unit_indices,
        cause_indices=transition.cause_indices,
        effect_indices=transition.effect_indices,
        unit_labels=transition.substrate.unit_labels,
    )


def _get_partitions(transition, direction, mechanism_partition_scheme=None):
    """Yield the partitions of a transition, without repetition.

    Two partitions are the same if they sever the same connections, even if one was
    generated for causes and the other for effects.
    """
    directions = (
        Direction.both() if direction is Direction.BIDIRECTIONAL else (direction,)
    )
    scheme = _resolve_mechanism_scheme(mechanism_partition_scheme)
    candidates = (
        DirectedJointPartition(d, inner, transition.unit_labels)
        for d in directions
        for inner in scheme(
            transition.mechanism_indices(d),
            transition.purview_indices(d),
            transition.unit_labels,
        )
    )
    # The built-in generator already guarantees unique edge cuts within
    # one direction. Only the union and custom schemes need a seen set.
    if len(directions) == 1 and scheme is all_joint_partitions:
        yield from candidates
        return
    # Store one bit per possible edge in this transition. Retaining the
    # edge tuples of every cut can dwarf the accounts being compared.
    width = len(transition.effect_indices)
    row = {u: i * width for i, u in enumerate(transition.cause_indices)}
    column = {u: i for i, u in enumerate(transition.effect_indices)}
    yielded: set[int] = set()
    for partition in candidates:
        mask = sum(1 << (row[i] + column[j]) for i, j in partition.removed_edges())
        if mask not in yielded:
            yielded.add(mask)
            yield partition


def _sia(
    transition,
    direction=Direction.BIDIRECTIONAL,
    *,
    algorithms: _Algorithms | None = None,
    **options,
):
    """Return the irreducibility analysis of a transition, with its 𝒜.

    𝒜 is the smallest value of :func:`account_distance` over the partitions, between
    the accounts before and after the partition. It is 0, and no partition is
    evaluated, if the transition is empty, is not weakly connected or has no causal
    links.

    Parameters
    ----------
    transition : Transition
        The transition.
    direction : Direction
        ``Direction.CAUSE``, ``Direction.EFFECT`` or ``Direction.BIDIRECTIONAL``.
    algorithms : _Algorithms, optional
        The measure and partition rules. Defaults to the configured ones.
    **options
        Options of parallel computation.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        The analysis for the minimum information partition.
    """
    log.info("Calculating big-alpha for %s...", transition)

    if not transition:
        log.info("Transition %s is empty; returning null SIA immediately.", transition)
        return _null_ac_sia(transition, direction, reasons=[NullResultReason.NO_SYSTEM])

    if not connectivity.is_weak(transition.substrate.cm, transition.unit_indices):
        log.info(
            "%s is not strongly/weakly connected; returning null SIA immediately.",
            transition,
        )
        return _null_ac_sia(
            transition, direction, reasons=[NullResultReason.NO_WEAK_CONNECTIVITY]
        )

    log.debug("Finding unpartitioned account...")
    unpartitioned_account = _account(
        transition,
        direction,
        algorithms=algorithms,
        parallel=False,
        progress=False,
    )
    log.debug("Found unpartitioned account.")

    if not unpartitioned_account:
        log.info("Empty unpartitioned account; returning null AC SIA immediately.")
        return _null_ac_sia(
            transition,
            direction,
            reasons=[NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE],
        )

    cuts = _get_partitions(
        transition, direction, (algorithms or {}).get("mechanism_partition_scheme")
    )
    options = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_partition_evaluation),
        **options,
    )
    # Zero is a possible minimum, not a certificate of a unique MIP.
    outcome = map_fold(
        _evaluate_partition,
        cuts,
        folder=AcSiaSelectionFold(),
        map_kwargs={
            "transition": transition,
            "direction": direction,
            "unpartitioned_account": unpartitioned_account,
            "algorithms": algorithms,
        },
        ordered=True,
        desc="Evaluating transition partitions",
        **options,
    )
    if outcome is None:
        log.info("No partitions to evaluate; returning null AC SIA.")
        return _null_ac_sia(
            transition, direction, reasons=[NullResultReason.NO_VALID_PARTITIONS]
        )
    result = outcome.resolved
    assert result is not None, "AC SIA cascade returned no winner"
    if len(outcome.tied_set) > 1:
        result.set_ties(outcome.tied_set)
    log.info("Finished calculating big-ac-phi data for %s.", transition)
    log.debug("RESULT: \n%s", result)
    return result
