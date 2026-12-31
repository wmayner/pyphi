"""The steps in the computation of actual causation (Albantakis et al. 2019).

:mod:`pyphi.actual` is the interface to them. Of use on their own are
:data:`partitioned_repertoire_schemes`, the rules for the repertoire of a
partitioned occurrence, and the functions :func:`probability_distance` and
:func:`account_distance`.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from decimal import Decimal
from itertools import chain
from math import inf
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import conf
from pyphi import connectivity
from pyphi import numerics
from pyphi import utils
from pyphi._units import NonemptySubsets
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.measures.distribution import actual_causation_measures as measures
from pyphi.measures.distribution import pointwise_mutual_information
from pyphi.measures.distribution import weighted_pointwise_mutual_information
from pyphi.models import Account
from pyphi.models import AcRepertoireIrreducibilityAnalysis
from pyphi.models import AcSystemIrreducibilityAnalysis
from pyphi.models import CausalLink
from pyphi.models import DirectedAccount
from pyphi.models import DirectedJointPartition
from pyphi.models import NullCut
from pyphi.models import NullResultReason
from pyphi.models import _null_ac_ria
from pyphi.models import _null_ac_sia
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.partition import all_joint_partitions
from pyphi.partition import partition_types
from pyphi.registry import Registry

from . import _probability
from ._ties import AlphaTies

if TYPE_CHECKING:
    from pyphi.actual import Transition
    from pyphi.system import System

log = logging.getLogger(__name__)


class PartitionedRepertoireSchemeRegistry(Registry):
    """The rules for the repertoire of a partitioned occurrence, by name.

    :data:`partitioned_repertoire_schemes` holds the names that
    ``config.formalism.actual_causation.partitioned_repertoire_scheme`` accepts. The
    built-in one is ``"PRODUCT"``, the definition of the paper: the product of the
    repertoires of the parts (Albantakis et al. 2019, Eq. 8 for effects and Eq. 10
    for causes).

    To add a rule, register a function that takes three arguments: the
    :class:`~pyphi.system.System` that causes or effects are computed from
    (:attr:`Transition.system <pyphi.actual.Transition.system>`), the direction, and
    the partition (a :class:`~pyphi.models.partitions.JointPartition`). It returns the
    distribution over the states of the purview, in the form that
    :meth:`Transition.repertoire() <pyphi.actual.Transition.repertoire>` returns.
    Then set the option to its name.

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


def _configured_repertoire_scheme():
    name = config.formalism.actual_causation.partitioned_repertoire_scheme
    return partitioned_repertoire_schemes[name]


@partitioned_repertoire_schemes.register("PRODUCT")
def _partitioned_repertoire_product(
    system: System,
    direction: Direction,
    partition: Any,
) -> Any:
    """Return the product of the repertoires of the parts."""
    repertoires = [
        system.repertoire(direction, part.mechanism, part.purview) for part in partition
    ]
    return functools.reduce(np.multiply, repertoires)


def probability_distance(
    p: _probability.Probability,
    q: _probability.Probability,
    measure: str | Callable[..., Any] | None = None,
    *,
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
    measure : str or callable, optional
        The measure, as a function or by its name in
        :data:`pyphi.measures.distribution.actual_causation_measures`. Defaults to
        ``config.formalism.actual_causation.alpha_measure``.
    signed : bool, optional
        What PMI and WPMI return if one of the probabilities is zero. By default,
        this is 0. If True, it is +∞ for ``q`` = 0, and for ``p`` = 0 it is −∞ with
        PMI and 0 with WPMI. It is always 0 if both are zero.

    Returns
    -------
    float
        The value. It is negative if ``p`` is the smaller one.

    Raises
    ------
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
    if measure is None:
        measure = config.formalism.actual_causation.alpha_measure
    if isinstance(measure, str):
        measure = measures[measure]
    weighted = measure is weighted_pointwise_mutual_information
    scaled = isinstance(p, Decimal) or isinstance(q, Decimal)
    if (signed or scaled) and (weighted or measure is pointwise_mutual_information):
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
        dist = measure(float(p), float(q))
    return float(dist)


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


def _configured_partition_scheme():
    """Return the function that generates the partitions of a mechanism and a purview.

    The default setting, ``JOINT_PARTITION_ALL``, gives those of Albantakis et al.
    (2019), Eqs. 7 and 9 and Fig. 3. For a mechanism of one unit, that is only the
    partition that separates it from the whole purview.
    """
    return partition_types[config.formalism.actual_causation.mechanism_partition_scheme]


def _find_mip(transition: Transition, direction, mechanism, purview, allow_neg=False):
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

    Returns
    -------
    AcRepertoireIrreducibilityAnalysis
        The analysis for the minimum information partition.
    """

    def null(reason, partition=None):
        return _null_ac_ria(
            transition.mechanism_state(direction),
            direction,
            mechanism,
            purview,
            partition,
            reasons=[reason],
            unit_labels=transition.unit_labels,
        )

    if not purview:
        return null(NullResultReason.EMPTY_PURVIEW)

    probability = _probability.for_ratio(
        transition.probability, direction, mechanism, purview
    )
    measure = measures[config.formalism.actual_causation.alpha_measure]
    repertoire_scheme = _configured_repertoire_scheme()
    partitions = _configured_partition_scheme()(
        mechanism, purview, transition.unit_labels
    )

    def candidates():
        for partition in partitions:
            partitioned_probability = _probability.for_ratio(
                transition.partitioned_probability,
                direction,
                partition,
                partitioned_repertoire_scheme=repertoire_scheme,
            )
            alpha = probability_distance(
                probability, partitioned_probability, measure, signed=allow_neg
            )
            if not allow_neg and (numerics.eq(alpha, 0) or alpha < 0):
                yield null(NullResultReason.REDUCIBLE_OVER_PARTITION, partition)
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

    ties = AlphaTies()(candidates())
    if not ties:
        return null(NullResultReason.NO_PARTITIONS)
    mip = _first(ties, lambda ria: ria.partition.lex_key())
    mip.set_partition_ties(ties)
    return mip


def _first(ties, key):
    """Return the tied analysis that comes first by ``key``."""
    # The key takes longer to compute than the rest of the choice.
    return ties[0] if len(ties) == 1 else min(ties, key=key)


def _keep_alpha(alpha: float, allow_neg: bool) -> bool:
    """Return whether a link with this α belongs in a causal account."""
    if allow_neg:
        return not numerics.eq(alpha, 0)
    return numerics.is_positive(alpha)


def _find_causal_link(
    transition: Transition, direction, mechanism, purviews=None, allow_neg=False
):
    """Return the actual cause or effect of a mechanism.

    This is the purview with the largest α. If several tie and none contains another,
    the actual cause or effect is indeterminate (Albantakis et al. 2019, Definitions 1
    and 2). The link then lists them all in its ``extended_purview``, and its
    ``purview`` is the first in the order of the unit indices.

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

    Returns
    -------
    CausalLink
        The link. Its α is 0 and its purview is None if there is no actual cause or
        effect. A purview with α = 0 is never one.
    """
    purviews = transition._potential_purviews(
        direction, mechanism, purviews, allow_neg=allow_neg
    )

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
        _find_mip(transition, direction, mechanism, purview, allow_neg)
        for purview in purviews
    )
    valid_ria = (ria for ria in all_ria if _keep_alpha(ria.alpha, allow_neg))
    ties = _minimal_purviews(AlphaTies(maximize=True)(valid_ria))
    if not ties:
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
    return CausalLink(
        _first(ties, lambda ria: ria.purview),
        tuple(ria.purview for ria in ties),
        purview_ties=ties if len(ties) > 1 else None,
    )


def _minimal_purviews(rias):
    """Return the analyses whose purview does not contain that of another one.

    An actual cause or effect has no subset with the same α (Albantakis et al. 2019,
    condition 2 of Definitions 1 and 2).
    """
    purviews = [set(ria.purview) for ria in rias]
    return tuple(
        ria
        for ria, purview in zip(rias, purviews, strict=True)
        if not any(purview > other for other in purviews)
    )


def _directed_account(
    transition, direction, mechanisms=None, purviews=None, allow_neg=False, **options
):
    """Return the causal links of a transition in one direction.

    ``mechanisms`` and ``purviews`` restrict the search to these sets of unit indices.
    Links with α = 0 are left out, and so are those with a negative α unless
    ``allow_neg`` is True. ``options`` are the options of parallel computation.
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
        map_kwargs={
            "transition": transition,
            "direction": direction,
            "purviews": purviews,
            "allow_neg": allow_neg,
        },
        desc="Evaluating causal links",
        **parallel_kwargs,
    )
    return DirectedAccount(link for link in links if _keep_alpha(link.alpha, allow_neg))


def _evaluate_causal_link(mechanism, *, transition, direction, **kwargs):
    """Return the causal link of one mechanism."""
    return _find_causal_link(transition, direction, mechanism, **kwargs)


def _account(transition, direction, **kwargs):
    """Return the causal links of a transition, in both directions or in one.

    The result is an :class:`~pyphi.models.Account` for ``Direction.BIDIRECTIONAL``
    and a :class:`~pyphi.models.DirectedAccount` otherwise. The other arguments are
    those of :func:`_directed_account`.
    """
    if direction != Direction.BIDIRECTIONAL:
        return _directed_account(transition, direction, **kwargs)
    return Account(
        chain(*(_directed_account(transition, d, **kwargs) for d in Direction.both()))
    )


def _evaluate_partition(partition, transition, unpartitioned_account, direction):
    """Return the irreducibility analysis of a transition for one partition."""
    partitioned_transition = transition.apply_partition(partition)
    # Inside the partition sweep, so sequential and without its own bar.
    partitioned_account = _account(
        partitioned_transition, direction, parallel=False, progress=False
    )

    log.debug("Finished evaluating %s.", partition)
    alpha = account_distance(unpartitioned_account, partitioned_account)

    return AcSystemIrreducibilityAnalysis(
        alpha=alpha,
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
        unit_labels=transition.unit_labels,
    )


def _get_partitions(transition, direction):
    """Yield the partitions of a transition, without repetition.

    Two partitions are the same if they sever the same connections, even if one was
    generated for causes and the other for effects.
    """
    directions = (
        Direction.both() if direction is Direction.BIDIRECTIONAL else (direction,)
    )
    scheme = _configured_partition_scheme()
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


def _is_unconnected(transition, direction):
    """Return whether 𝒜 is 0 because the units of a transition are not all connected.

    A partition of the causes or of the effects then separates them without a loss. This
    holds only for both directions together: the partitions for one direction do not
    separate the units that are only in the purviews (Albantakis et al. 2019,
    Eqs. A1-A3).
    """
    return direction is Direction.BIDIRECTIONAL and not connectivity.is_weak(
        transition.substrate.cm, transition.unit_indices
    )


def _sia(transition, direction, **options):
    """Return the irreducibility analysis of a transition, with its 𝒜.

    𝒜 is the smallest value of :func:`account_distance` over the partitions, between
    the accounts before and after the partition. It is 0, and no partition is
    evaluated, if the transition is empty or has no causal links, and for both
    directions together also if it is not weakly connected. With ``shortcircuit_sia``,
    the search stops at the first partition with a value of 0 or less.

    Parameters
    ----------
    transition : Transition
        The transition.
    direction : Direction
        ``Direction.CAUSE``, ``Direction.EFFECT`` or ``Direction.BIDIRECTIONAL``.
    **options
        Options of parallel computation.

    Returns
    -------
    AcSystemIrreducibilityAnalysis
        The analysis for the minimum information partition.

    Raises
    ------
    ValueError
        If the transition is already partitioned.
    """
    if not isinstance(transition.partition, NullCut):
        raise ValueError(
            "𝒜 compares a transition with each of its partitions, so it isn't defined "
            "for a transition that is already partitioned; "
            "`transition.apply_partition(None)` restores its connections"
        )
    log.info("Calculating big-alpha for %s...", transition)

    if not transition:
        log.info("Transition %s is empty; returning null SIA immediately.", transition)
        return _null_ac_sia(transition, direction, reasons=[NullResultReason.NO_SYSTEM])

    log.debug("Finding unpartitioned account...")
    unpartitioned_account = _account(
        transition, direction, parallel=False, progress=False
    )
    log.debug("Found unpartitioned account.")

    if _is_unconnected(transition, direction):
        log.info("%s is not weakly connected; returning null SIA.", transition)
        return _null_ac_sia(
            transition,
            direction,
            unpartitioned_account,
            reasons=[NullResultReason.NO_WEAK_CONNECTIVITY],
        )

    if not unpartitioned_account:
        log.info("Empty unpartitioned account; returning null AC SIA immediately.")
        return _null_ac_sia(
            transition,
            direction,
            reasons=[NullResultReason.EMPTY_CAUSE_EFFECT_STRUCTURE],
        )

    options = conf.parallel_kwargs(
        dict(config.infrastructure.parallel_partition_evaluation),
        **options,
    )
    ties = map_fold(
        _evaluate_partition,
        _get_partitions(transition, direction),
        folder=AlphaTies(),
        map_kwargs={
            "transition": transition,
            "direction": direction,
            "unpartitioned_account": unpartitioned_account,
        },
        # One partition without a loss of α is enough to show that 𝒜 isn't positive.
        shortcircuit_func=(
            utils.is_falsy if config.formalism.iit.shortcircuit_sia else None
        ),
        desc="Evaluating transition partitions",
        **options,
    )
    if not ties:
        log.info("No partitions to evaluate; returning null AC SIA.")
        return _null_ac_sia(
            transition,
            direction,
            unpartitioned_account,
            reasons=[NullResultReason.NO_VALID_PARTITIONS],
        )
    result = _first(ties, lambda sia: sia.partition.lex_key())
    result.set_ties(ties)
    log.info("Finished calculating big-ac-phi data for %s.", transition)
    log.debug("RESULT: \n%s", result)
    return result
