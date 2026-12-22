"""Actual-causation compute algorithms (Albantakis et al. 2019).

The algorithm layer of the AC formalism: account/SIA evaluation, mechanism
and causal-link MIP search, the partitioned-repertoire / background /
alpha-aggregation registries, and the ``probability_distance`` /
``account_distance`` utilities. Operates on :class:`pyphi.actual.Transition`
objects passed in; the data layer (``Transition`` / ``TransitionSystem``)
lives in :mod:`pyphi.actual`.
"""

from __future__ import annotations

import functools
import logging
from decimal import Decimal
from itertools import batched
from itertools import chain
from math import inf
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import conf
from pyphi import connectivity
from pyphi import numerics
from pyphi import resolve_ties
from pyphi._progress import tqdm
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
    """Registry of partitioned-repertoire computation schemes for actual causation.

    Schemes consume ``(transition_system, direction, partition)`` and
    return the partitioned repertoire as a probability distribution
    consistent with the parent System's TPM shape.
    """

    desc = "partitioned-repertoire schemes"


partitioned_repertoire_schemes = PartitionedRepertoireSchemeRegistry()


def _resolve_repertoire_scheme(scheme=None):
    """Resolve the default only for calls made outside formalism dispatch."""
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
    """Compute the distance between two probabilities in actual causation.

    The result is rounded to ``config.numerics.precision`` decimal places. It
    is signed rather than a metric distance: the default ``PMI`` measure is the
    pointwise mutual information ``log2(p / q)``, which is negative when ``p <
    q``.

    Parameters
    ----------
    p : float or decimal.Decimal
        The intact probability. Positive values below the normal float
        range are passed to PMI and WPMI as decimals.
    q : float or decimal.Decimal
        The comparison probability, using the same convention.
    measure : str, optional
        Measure name registered in
        :data:`pyphi.measures.distribution.actual_causation_measures`. Mutually
        exclusive with ``alpha_measure``.
    alpha_measure : DistributionMeasure, optional
        Resolved measure callable (e.g., from
        :func:`pyphi.measures.distribution.resolve_actual_causation_measure`).
        Internal callers thread the resolved object through to avoid repeated
        registry lookups; external callers may pass ``measure`` instead. If both
        are ``None``, the active configuration's ``alpha_measure`` is resolved.
    signed : bool, optional
        Use the extended-real log ratio for signed PMI and WPMI. Both
        measures yield zero when both probabilities are zero. For zero
        unpartitioned probability and positive partitioned probability,
        PMI yields −∞ and WPMI yields zero by its weighted limit.
        Positive unpartitioned probability against zero yields +∞.

    Returns
    -------
    float
        The probability distance between ``p`` and ``q``.

    Raises
    ------
    ValueError
        If both ``measure`` and ``alpha_measure`` are given.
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
    """Return the distance between two accounts.

    Defined as the difference in total α: ``sum(α over A1) - sum(α over A2)``.
    This is signed, and for the unpartitioned-minus-partitioned pairing used in
    the AC system analysis it gives the account's big-α (𝒜).

    Parameters
    ----------
    A1 : Account
        The first account.
    A2 : Account
        The second account.

    Returns
    -------
    float
        The distance between the two accounts.
    """
    return A1._sum_alpha - A2._sum_alpha


def _resolve_mechanism_scheme(scheme):
    if scheme is None:
        return partition_types[
            config.formalism.actual_causation.mechanism_partition_scheme
        ]
    return scheme


def _ac_mechanism_partitions(mechanism, purview, unit_labels=None, scheme=None):
    """Yield mechanism partitions under the actual-causation partition scheme.

    Public requests supply the scheme selected by the AC formalism.
    Direct calls default to the active AC configuration. The default
    ``JOINT_PARTITION_ALL`` enumerates the family in Albantakis et al.
    (2019), Eq. 7 and Fig. 3B. For first-order occurrences, only the full
    cut is permitted.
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
    """Find the ratio minimum information partition for a mechanism
    over a purview.

    Evaluates every mechanism partition, scores each by α (the
    ``alpha_measure`` distance between the unpartitioned and partitioned
    probabilities), and returns the partition of minimum α. The search
    returns a null analysis on the first nonpositive partition score when
    ``allow_neg`` is false. Signed analysis considers every partition,
    including those with a zero score.

    Parameters
    ----------
    direction : Direction
        The temporal direction, ``Direction.CAUSE`` or ``Direction.EFFECT``.
    mechanism : tuple[int]
        A mechanism.
    purview : tuple[int]
        A purview.
    allow_neg : bool
        If true, α is allowed to be negative. Otherwise, negative values of α
        are treated as if they were zero.
    alpha_measure : DistributionMeasure, optional
        Resolved alpha measure callable. When ``None``,
        ``config.formalism.actual_causation.alpha_measure`` is resolved at the
        call boundary.
    mechanism_partition_scheme : optional
        Resolved scheme enumerating eligible partitions.
    partitioned_repertoire_scheme : optional
        Resolved partitioned-repertoire scheme callable. When ``None``,
        ``config.formalism.actual_causation.partitioned_repertoire_scheme`` is
        resolved at the call boundary.

    Returns
    -------
    AcRepertoireIrreducibilityAnalysis
        The irreducibility analysis for the mechanism.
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
    """Whether a nonzero α can contribute a causal link."""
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
    """Return the maximally irreducible cause or effect ratio for a
    mechanism.

    Runs :func:`_find_mip` over every candidate purview and returns the causal
    link of maximum α, resolving ties via :mod:`pyphi.resolve_ties`. The
    returned :class:`~pyphi.models.actual_causation.CausalLink` records the tied
    purviews as its extended purview.

    Parameters
    ----------
    direction : Direction
        The temporal direction, specifying cause or effect.
    mechanism : tuple[int]
        The mechanism to be tested for irreducibility.
    purviews : tuple[int], optional
        Restrict the possible purviews to a subset of the system. This is
        useful, for example, for finding only causal links that are "about" a
        certain subset of nodes.
    allow_neg : bool
        If true, α is allowed to be negative. Otherwise, negative values of α
        are treated as if they were zero.
    alpha_measure : DistributionMeasure, optional
        Resolved alpha measure callable. When ``None``,
        ``config.formalism.actual_causation.alpha_measure`` is resolved at the
        call boundary.
    mechanism_partition_scheme : optional
        Resolved scheme enumerating eligible partitions.
    partitioned_repertoire_scheme : optional
        Resolved partitioned-repertoire scheme callable. When ``None``,
        ``config.formalism.actual_causation.partitioned_repertoire_scheme`` is
        resolved at the call boundary.

    Returns
    -------
    CausalLink
        The link with maximum α among eligible purviews. Zero scores are
        excluded, and negative scores are eligible when ``allow_neg`` is
        true. A null link is returned when no purview is eligible.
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
    """Return the set of all
    :class:`~pyphi.models.actual_causation.CausalLink` of the specified
    direction.

    One causal link is found per candidate mechanism (the whole non-empty
    powerset of mechanism indices when ``mechanisms`` is ``None``); links with
    zero α are dropped from the returned
    :class:`~pyphi.models.DirectedAccount`.

    The formalism supplies the resolved algorithms separately from
    the parallel execution options.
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
    """Evaluate one mechanism in a directed account sweep."""
    return _find_causal_link(transition, direction, mechanism, **kwargs)


def _account(
    transition,
    direction=Direction.BIDIRECTIONAL,
    allow_neg=False,
    **kwargs,
):
    """Return the set of all causal links for a
    :class:`~pyphi.actual.Transition`.

    A bidirectional account (the default) is the union of the cause-side and
    effect-side directed accounts, returned as an
    :class:`~pyphi.models.Account`; a directional call returns the single
    :class:`~pyphi.models.DirectedAccount`.

    Parameters
    ----------
    transition : Transition
        The transition of interest.
    direction : Direction
        By default (``Direction.BIDIRECTIONAL``) the account contains actual
        causes and actual effects.
    allow_neg : bool
        If true, α is allowed to be negative. Otherwise, negative values of α
        are treated as if they were zero.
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
    """Find the system irreducibility analysis for a given partition.

    Returns the :class:`~pyphi.models.AcSystemIrreducibilityAnalysis` for the
    transition under ``partition``.
    """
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
    """Yield each severance pattern once, including across the two directions."""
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


def _partition_analyses(cuts, map_kwargs, options):
    """Bound the number of full accounts retained by the eager map backend."""
    # Each batch must still be large enough to trigger parallel dispatch.
    size = max(64, options["sequential_threshold"]) if options["parallel"] else 64
    for batch in batched(cuts, size, strict=False):
        yield from map_reduce(
            _evaluate_partition,
            batch,
            map_kwargs=map_kwargs,
            ordered=True,
            **options,
        )


def _sia(
    transition,
    direction=Direction.BIDIRECTIONAL,
    *,
    algorithms: _Algorithms | None = None,
    **options,
):
    """Return the minimal information partition of a transition in a specific
    direction.

    Computes the unpartitioned account, then evaluates every system partition
    and selects the one of minimum big-α (𝒜), the account distance between the
    unpartitioned and partitioned accounts. A null analysis is returned
    immediately when the transition is empty, is not at least weakly connected,
    or has an empty unpartitioned account.

    Parameters
    ----------
    transition : Transition
        The candidate system.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        A nested structure containing all the data from the intermediate
        calculations. The top level contains the basic irreducibility
        information for the given system.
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
    show_progress = options["progress"]
    options["progress"] = False
    candidates = _partition_analyses(
        cuts,
        {
            "transition": transition,
            "direction": direction,
            "unpartitioned_account": unpartitioned_account,
            "algorithms": algorithms,
        },
        options,
    )
    if show_progress:
        candidates = iter(tqdm(candidates, desc="Evaluating transition partitions"))
    outcome = resolve_ties._resolve_ac_search(
        candidates, resolve_ties.resolve_ac_sia_tie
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
