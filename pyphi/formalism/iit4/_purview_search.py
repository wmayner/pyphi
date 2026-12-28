"""Search for the purview over which a mechanism has the largest φ.

The maximally irreducible cause or effect of a mechanism is the one over the purview with
the largest φ (Albantakis et al. 2023, Eq. 45). This module finds it in three steps:

1. For each candidate purview, it finds the specified states, and a bound that φ over the
   purview can't exceed.
2. In the order of these bounds, it finds the minimum partition for each specified state
   (:func:`pyphi.formalism.iit4._mechanism_mip.minimum_partition`). It ends when a bound
   is below the second-largest φ, because no purview that is left can then be the winner
   or the runner-up.
3. It evaluates in full the purviews that could win.

Some purviews are left out before this search because φ over them is certain to be zero
(:func:`pyphi.formalism.iit4._dependence.candidate_purviews`). A purview with units that
aren't linked with the mechanism is left out during the search if φ over the units that
are linked is small enough (:meth:`_Search.bound_from_linked_units`).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from collections.abc import Hashable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from typing import Any
from typing import cast

import numpy as np

from pyphi import numerics
from pyphi import resolve_ties
from pyphi import utils
from pyphi._progress import tqdm
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.formalism._queries import find_mip
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models import NullResultReason
from pyphi.models import _null_ria
from pyphi.models.partitions import JointPartition
from pyphi.models.state_specification import StateSpecification

from . import _cause_purviews
from . import _dependence
from . import _effect_purviews
from . import _mechanism_mip
from ._mechanism_mip import BelowCutoff
from ._minimum import PARTITION_RULES
from ._minimum import MinimumPartition

_RULES = PARTITION_RULES | {"PURVIEW_SIZE", "NEGATIVE_PURVIEW_SIZE"}
"""The rules for ties that can be applied before purviews are evaluated in full."""


def ranks_purviews() -> bool:
    """Whether the configured rule for ties between purviews can be applied here."""
    names = resolve_ties.rules(config.formalism.iit.purview_tie_resolution)
    return names[0] in resolve_ties.POSITIVE_BEATS_ZERO and _RULES.issuperset(names)


def applies() -> bool:
    """Whether the configuration allows :func:`find_mice` to be used.

    Otherwise, every purview has to be evaluated in full. This depends on the version of
    IIT, the measure of φ, the partition scheme and the rules for ties.
    """
    return (
        _mechanism_mip.applies()
        and ranks_purviews()
        and _RULES.issuperset(
            resolve_ties.rules(config.formalism.iit.state_tie_resolution)
        )
    )


# ---- the specified states of each purview ----


@dataclass(frozen=True, slots=True)
class _SpecifiedStates:
    """The specified state of a purview, or all of them if several tie.

    They are kept as arrays, because most purviews are ruled out before an object for
    each state is needed.

    Attributes
    ----------
    repertoire : numpy.ndarray
        The cause or effect repertoire of the mechanism over the purview.
    forward : numpy.ndarray or None
        The probability of the mechanism's state for each cause state, or of each effect
        state, if it is known already.
    places : tuple[numpy.ndarray, ...]
        For each unit of the purview, its state in each of the specified states. The
        arrays are empty if no state of the purview can lead to that of the mechanism.
    specification : Callable
        Builds the specification of the first state, which is linked to the others.
    """

    repertoire: np.ndarray
    forward: np.ndarray | None
    places: tuple[np.ndarray, ...]
    specification: Callable[[], StateSpecification]

    def __len__(self) -> int:
        return len(self.places[0])

    def __iter__(self) -> Iterator[tuple[int, ...]]:
        return zip(*(place.tolist() for place in self.places), strict=True)

    def selectivities(self) -> list[float]:
        """Return the selectivity in each of the states."""
        return self.repertoire.squeeze()[self.places].tolist()

    def objects(self, labels: Any) -> tuple[StateSpecification, ...]:
        """Return the specification of each state."""
        first = self.specification()
        first.set_unit_labels(labels)
        return first.ties


@dataclass(frozen=True, slots=True)
class _Candidate:
    """A purview with its specified states and a bound on φ.

    ``linked`` holds the positions of the units that are linked with the mechanism
    (:func:`pyphi.formalism.iit4._dependence.linked_positions`). ``states`` is ``None``
    if the purview needs the general search.
    """

    index: int
    purview: tuple[int, ...]
    linked: tuple[int, ...]
    bound: float = math.inf
    states: _SpecifiedStates | None = None


def _repertoires(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    *,
    composite: CompositeMeasure | None,
    effect_pair: _effect_purviews.EffectPair | None,
    cause_forward: _cause_purviews.ForwardCause | None,
) -> tuple[Any, Any | None, Any | None]:
    """Return the repertoire, forward and unconstrained probabilities over a purview.

    The last two are ``None`` if the specification measure doesn't compare them, or if
    they are too small for a float.
    """
    if composite is None:
        return ra.repertoire(system, direction, mechanism, purview), None, None
    if direction == Direction.EFFECT:
        if effect_pair is not None:
            effect, unconstrained = effect_pair(purview)
        else:
            effect = ra.effect_repertoire(system, mechanism, purview)
            unconstrained = ra.unconstrained_forward_effect_repertoire(
                system, mechanism, purview
            )
        return effect, effect, unconstrained
    if cause_forward is not None:
        forward = cause_forward(purview)
    else:
        forward = ra.forward_cause_repertoire(system, mechanism, purview)
    total = float(forward.sum())
    if total < numerics.SMALLEST_NORMAL * forward.size:
        return ra.cause_repertoire(system, mechanism, purview), None, None
    unconstrained = np.full(forward.shape, total / forward.size)
    return ra._freeze(forward / total), forward, ra._freeze(unconstrained)


# The measure compares arrays entry by entry. Small purviews are compared in groups, with
# one call for each group, which saves most of the time that a call takes.
_GROUP_SIZE = 16
_MAX_STATES_IN_GROUP = 256
type _Arrays = tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray]


def _from_values(
    direction: Direction,
    purview: tuple[int, ...],
    repertoire: np.ndarray,
    forward: np.ndarray,
    unconstrained: np.ndarray,
    values: np.ndarray,
) -> _SpecifiedStates:
    """Return the states with the largest value of the specification measure."""
    maxima = ra._state_maxima(values)
    places = np.unravel_index(maxima.indices, maxima.shape, order="F")
    specification = partial(
        ra._specification_from_maxima,
        direction,
        purview,
        forward,
        unconstrained,
        maxima,
    )
    return _SpecifiedStates(repertoire, forward, places, specification)


def _from_specification(
    repertoire: np.ndarray, forward: np.ndarray | None, first: StateSpecification
) -> _SpecifiedStates:
    """Return the states of a specification that is built already."""
    places = tuple(np.array([state.state for state in first.ties], dtype=np.intp).T)
    return _SpecifiedStates(repertoire, forward, places, lambda: first)


def _no_state() -> StateSpecification:
    raise AssertionError("no state of this purview can lead to that of the mechanism")


def _of_group(
    direction: Direction, group: Sequence[_Arrays]
) -> Iterator[_SpecifiedStates]:
    """Yield the specified states of several small purviews."""
    _, selectivity, forward, unconstrained = zip(*group, strict=True)
    values = generalized_intrinsic_difference(
        np.concatenate(forward, axis=None),
        np.concatenate(unconstrained, axis=None),
        np.concatenate(selectivity, axis=None),
    )
    stops = np.cumsum([array.size for array in selectivity])
    parts = np.split(values, stops[:-1])
    for (purview, rep, fwd, ue), part in zip(group, parts, strict=True):
        yield _from_values(direction, purview, rep, fwd, ue, part.reshape(rep.shape))


def _specified_states(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    specification_measure: Any,
) -> list[_SpecifiedStates]:
    """Find the specified states of each purview."""
    composite = (
        cast(CompositeMeasure, specification_measure)
        if satisfies_composite_measure(specification_measure)
        else None
    )
    effect_pair = cause_forward = None
    if composite is not None and len(purviews) > 1:
        if direction == Direction.EFFECT:
            effect_pair = _effect_purviews.by_purview(system, mechanism, purviews)
        else:
            cause_forward = _cause_purviews.by_purview(system, mechanism, purviews)

    found: dict[tuple[int, ...], _SpecifiedStates] = {}
    small: list[_Arrays] = []
    for purview in purviews:
        rep, fwd, ue = _repertoires(
            system,
            direction,
            mechanism,
            purview,
            composite=composite,
            effect_pair=effect_pair,
            cause_forward=cause_forward,
        )
        if composite is not None and fwd is not None and ue is not None:
            if (
                composite is not generalized_intrinsic_difference
                or not rep.shape == fwd.shape == ue.shape
            ):
                first = ra.intrinsic_specification_from_repertoires(
                    direction, purview, rep, fwd, ue, specification_measure=composite
                )
                found[purview] = _from_specification(rep, fwd, first)
            elif rep.size <= _MAX_STATES_IN_GROUP and (
                direction == Direction.EFFECT or ue.item(0) >= numerics.SMALLEST_NORMAL
            ):
                small.append((purview, rep, fwd, ue))
            else:
                values = ra._composite_specification_values(
                    direction, rep, fwd, ue, composite
                )
                found[purview] = _from_values(direction, purview, rep, fwd, ue, values)
        elif direction == Direction.CAUSE and np.all(rep == 0):
            nowhere = (np.empty(0, dtype=np.intp),) * len(purview)
            found[purview] = _SpecifiedStates(rep, fwd, nowhere, _no_state)
        else:
            first = system.intrinsic_specification(
                direction,
                mechanism,
                purview,
                specification_measure=specification_measure,
            )
            found[purview] = _from_specification(rep, fwd, first)
    for group in itertools.batched(small, _GROUP_SIZE, strict=False):
        for arrays, states in zip(group, _of_group(direction, group), strict=True):
            found[arrays[0]] = states
    return [found[purview] for purview in purviews]


# ---- a bound on φ over each purview ----


class _Bounds:
    """Bounds on φ over the purviews of one mechanism in one direction.

    The bound is φ over the partition that severs the mechanism from its whole purview.
    No partition has a larger maximum possible φ. The minimum partition has at most the
    normalized φ of that partition, and therefore at most its φ.
    """

    def __init__(
        self, system: Any, direction: Direction, mechanism: tuple[int, ...]
    ) -> None:
        tables = system._unit_tables(direction)
        # The probability of each unit's states without any input.
        self._severed = {
            unit: tables.distribution(unit, {}) for unit in system.unit_indices
        }
        # For causes, the mechanism's own state is the same for every purview.
        self._of_mechanism: float | None = None
        if direction == Direction.CAUSE:
            self._of_mechanism = math.prod(
                float(self._severed[unit][system.state[unit]]) for unit in mechanism
            )

    def __call__(self, purview: tuple[int, ...], states: _SpecifiedStates) -> float:
        """Return the largest bound among the specified states.

        It is infinite if a probability is too small for a float to hold in full.
        """
        if not len(states):
            return 0.0
        if states.forward is None:
            return math.inf
        intact = states.forward.squeeze()[states.places].tolist()
        if self._of_mechanism is not None:
            severed = itertools.repeat(self._of_mechanism, len(intact))
        else:
            factors = [
                self._severed[unit][place].tolist()
                for unit, place in zip(purview, states.places, strict=True)
            ]
            severed = map(math.prod, zip(*factors, strict=True))
        bound = 0.0
        for probability, without_input, selectivity in zip(
            intact, severed, states.selectivities(), strict=True
        ):
            if not probability:
                continue  # φ is zero in an impossible state.
            if min(probability, without_input) < numerics.SMALLEST_NORMAL:
                return math.inf
            bound = max(bound, selectivity * math.log2(probability / without_input))
        return bound


def _candidates(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    specification_measure: Any,
) -> list[_Candidate]:
    """Find each purview's specified states and a bound on φ over it."""
    solvers = {
        size: _mechanism_mip.solver(len(mechanism), size, direction)
        for size in set(map(len, purviews))
    }
    searched = [
        i for i, purview in enumerate(purviews) if solvers[len(purview)] != "enumerated"
    ]
    bound = _Bounds(system, direction, mechanism)
    specified = _specified_states(
        system,
        direction,
        mechanism,
        [purviews[i] for i in searched],
        specification_measure,
    )
    linked = _dependence.linked_positions(system, direction, mechanism, purviews)
    candidates = [
        _Candidate(i, purview, positions)
        for i, (purview, positions) in enumerate(zip(purviews, linked, strict=True))
    ]
    for i, states in zip(searched, specified, strict=True):
        phi = bound(purviews[i], states)
        candidates[i] = _Candidate(i, purviews[i], linked[i], phi, states)
    return candidates


# ---- φ over each purview ----


class _Scored:
    """φ of a purview or of one of its states, before any analysis is built.

    It has the attributes that :mod:`pyphi.resolve_ties` compares.
    """

    __slots__ = ()

    purview: tuple[int, ...]
    minimum: MinimumPartition

    @property
    def phi(self) -> float:
        return self.minimum.phi

    @property
    def normalized_phi(self) -> float:
        return self.minimum.normalized_phi

    @property
    def signed_normalized_phi(self) -> float:
        return self.minimum.signed_normalized_phi

    @property
    def partition(self) -> JointPartition:
        return self.minimum.partition

    def __bool__(self) -> bool:
        # numerics: exact — φ is zero only over a partition that changes nothing.
        return self.phi > 0


@dataclass(frozen=True, slots=True)
class _ScoredState(_Scored):
    """φ for one specified state, which is given by its number among them."""

    purview: tuple[int, ...]
    number: int
    minimum: MinimumPartition


@dataclass(frozen=True, slots=True)
class _ScoredPurview(_Scored):
    """φ over one purview, which is that of its best state.

    ``states`` are all the states that tie as the best.
    """

    purview: tuple[int, ...]
    specified: _SpecifiedStates
    states: tuple[_ScoredState, ...]
    minimum: MinimumPartition


def _allowance(phi: float) -> float:
    """Return a difference in φ that is safely larger than any rounding error."""
    # numerics: exact — the size of φ sets the scale.
    return max(10 * numerics.tolerance(), 1e-12) * max(1.0, abs(phi))


class _Search:
    """The search over the purviews of one mechanism in one direction."""

    def __init__(
        self,
        system: Any,
        direction: Direction,
        mechanism: tuple[int, ...],
        mechanism_measure: Any,
    ) -> None:
        self.system = system
        self.direction = direction
        self.mechanism = mechanism
        self.mechanism_measure = mechanism_measure
        self.state_rules = resolve_ties.rules(config.formalism.iit.state_tie_resolution)
        # For purviews whose units are all linked with the mechanism: at most how large φ
        # is for each specified state, divided by the selectivity.
        self._ratios: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}

    def _general(self, purview: tuple[int, ...]) -> Any:
        """Evaluate a purview with the general search."""
        return find_mip(self.system, self.direction, self.mechanism, purview)

    def _unreachable(self, purview: tuple[int, ...]) -> Any:
        """Return the result for a purview that can't lead to the mechanism's state."""

        return _null_ria(
            self.direction,
            self.mechanism,
            purview,
            reasons=(NullResultReason.UNREACHABLE_STATE,),
            unit_labels=self.system.unit_labels,
            mechanism_state=utils.state_of(self.mechanism, self.system.state),
        )

    def bound_from_linked_units(self, candidate: _Candidate) -> float:
        """Return a bound on φ that follows from φ over the purview's linked units.

        The other units multiply φ over every partition by the probability of their
        states, and their connections can only add to the maximum possible φ. So φ over
        the minimum partition is at most φ over the linked units in the same state, times
        that probability. The result is infinite if φ over the linked units isn't known.
        """
        states = candidate.states
        if states is None or len(candidate.linked) == len(candidate.purview):
            return math.inf
        core = tuple(candidate.purview[i] for i in candidate.linked)
        ratios = self._ratios.get(core)
        if ratios is None:
            return math.inf
        columns = [states.places[i].tolist() for i in candidate.linked]
        of_core = set(zip(*columns, strict=True))
        most = max(ratios.get(state, math.inf) for state in of_core)
        return max(states.selectivities()) * most

    def score(self, candidate: _Candidate, cutoff: float) -> Any | None:
        """Find φ over a purview for each of its specified states.

        Returns ``None`` if φ doesn't exceed the cutoff in any of them.
        """
        purview, states = candidate.purview, candidate.states
        if states is None:
            return self._general(purview)
        if not len(states):
            return self._unreachable(purview)
        scored = self._scored_states(candidate, cutoff)
        if not scored:
            return None
        best = resolve_ties.states(scored)
        return _ScoredPurview(purview, states, best, best[0].minimum)

    def _scored_states(self, candidate: _Candidate, cutoff: float) -> list[_ScoredState]:
        """Find φ over a purview for each specified state, if it exceeds the cutoff."""
        purview, linked, states = candidate.purview, candidate.linked, candidate.states
        assert states is not None
        if cutoff > 0:
            bound = self.bound_from_linked_units(candidate)
            if bound + _allowance(bound) < cutoff:
                return []
        if len(states) > 1 and self.state_rules[:1] != ("PHI",):
            # A state with a smaller φ may be preferred.
            cutoff = 0.0
        ratios: dict[tuple[int, ...], float] = {}
        if len(linked) == len(purview):
            self._ratios[purview] = ratios
        known: dict[Hashable, MinimumPartition | None] = {}
        scored = []
        for number, (state, selectivity) in enumerate(
            zip(states, states.selectivities(), strict=True)
        ):
            key = selectivity, tuple([state[i] for i in linked])
            if key not in known:
                try:
                    known[key] = _mechanism_mip.minimum_partition(
                        self.system,
                        self.direction,
                        self.mechanism,
                        purview,
                        state,
                        selectivity,
                        phi_cutoff=max(0.0, cutoff),
                    )
                except BelowCutoff:
                    known[key] = None
            minimum = known[key]
            if minimum is not None:
                scored.append(_ScoredState(purview, number, minimum))
            if selectivity:
                phi = cutoff if minimum is None else minimum.phi
                ratios[state] = phi / selectivity
        return scored

    def evaluate(self, purview: _ScoredPurview) -> Any:
        """Build the full analysis of a purview."""
        specified = purview.specified.objects(self.system.unit_labels)
        ties = tuple(
            _mechanism_mip.analysis(
                state.minimum,
                specified[state.number],
                purview.specified.repertoire,
                self.mechanism_measure,
            )
            for state in purview.states
        )
        for tie in ties:
            tie.set_state_ties(ties)
        return ties[0]


def find_mice(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    *,
    show_progress: bool = False,
) -> tuple[tuple[Any, ...], tuple[float, ...]]:
    """Find the candidate purviews with the largest φ, if :func:`applies` allows it.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism.
    purviews : Sequence[tuple[int, ...]]
        The candidate purviews, in the order of the general search.
    show_progress : bool, optional
        Whether to show a progress bar.

    Returns
    -------
    analyses : tuple
        The analyses of the purviews that tie by the first rule, in the order of
        ``purviews``. The other rules are for the caller, who may have more purviews. If
        φ is 0 over all of these, only one is analyzed.
    left_out : tuple of float
        The largest φ over the others that were evaluated, if there are any. φ over the
        rest is smaller than over at least two purviews, so the purview margin doesn't
        depend on it.
    """
    iit = config.formalism.iit
    measure = resolve_mechanism_measure(iit.mechanism_phi_measure)
    search = _Search(system, direction, mechanism, measure)
    candidates = _candidates(
        system,
        direction,
        mechanism,
        purviews,
        resolve_mechanism_measure(iit.specification_measure),
    )
    # φ over the complete cut is a bound only if these compare φ or normalized φ.
    first_rule = resolve_ties.rules(iit.purview_tie_resolution)[0]
    bounded = first_rule == "PHI" and (
        _mechanism_mip.partition_rules()[0] in resolve_ties.POSITIVE_BEATS_ZERO
    )
    if bounded:
        candidates.sort(key=lambda candidate: candidate.bound, reverse=True)
    scored: list[tuple[int, Any]] = []
    largest: list[float] = []
    for candidate in tqdm(
        candidates, desc="Evaluating purviews", disable=not show_progress
    ):
        cutoff = 0.0
        if bounded and len(largest) == 2:
            cutoff = largest[1] - _allowance(largest[1])
            if candidate.bound + _allowance(candidate.bound) < cutoff:
                break
        entry = search.score(candidate, cutoff)
        if entry is not None:
            scored.append((candidate.index, entry))
            # numerics: exact — the cutoff allows for rounding.
            largest = sorted((*largest, float(entry.phi)), reverse=True)[:2]
    entries = [entry for _, entry in sorted(scored, key=itemgetter(0))]
    best = resolve_ties.resolve(entries, first_rule)
    if not best[0]:
        # φ is 0 over all of them, so at most one is reported.
        best = resolve_ties.purviews(entries)
    kept = {id(entry) for entry in best}
    others = [float(entry.phi) for entry in entries if id(entry) not in kept]
    analyses = tuple(
        search.evaluate(entry) if isinstance(entry, _ScoredPurview) else entry
        for entry in best
    )
    # numerics: exact — the margin is a distance from it.
    return analyses, (max(others),) if others else ()
