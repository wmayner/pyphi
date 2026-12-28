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
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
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
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.measures.protocols import CompositeMeasure
from pyphi.measures.protocols import satisfies_composite_measure
from pyphi.models.partitions import JointPartition
from pyphi.models.state_specification import StateSpecification

from . import _cause_purviews
from . import _dependence
from . import _effect_purviews
from . import _kernels
from . import _mechanism_mip
from ._mechanism_mip import BelowCutoff
from ._mechanism_mip import MinimumPartition
from ._ranking import PARTITION_RULES

_RULES = PARTITION_RULES | {"PURVIEW_SIZE", "NEGATIVE_PURVIEW_SIZE"}
"""The rules for ties that can be applied before purviews are evaluated in full."""


def rules(strategy: str | Sequence[str]) -> tuple[str, ...]:
    """Return the rules of a strategy for ties, which can be a single name."""
    return (strategy,) if isinstance(strategy, str) else tuple(strategy)


def ranks_purviews() -> bool:
    """Whether the configured rule for ties between purviews can be applied here."""
    names = rules(config.formalism.iit.purview_tie_resolution)
    return names[0] in resolve_ties.POSITIVE_BEATS_ZERO and _RULES.issuperset(names)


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

    def selectivities(self) -> np.ndarray:
        """Return the selectivity in each of the states."""
        return self.repertoire.squeeze()[self.places]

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
    use_compact: bool,
    cause_forward: _cause_purviews.ForwardCause | None = None,
) -> tuple[Any, Any, Any | None]:
    """Return selectivity, forward and unconstrained arrays for a purview."""
    fwd: Any = None
    ue: Any = None
    if composite is not None and direction == Direction.EFFECT:
        if effect_pair is not None:
            rep, ue = effect_pair(purview)
        elif use_compact:
            rep = ra.compact_effect_repertoire(system, mechanism, purview)
            ue = ra.compact_unconstrained_forward_effect_repertoire(
                system, mechanism, purview
            )
        else:
            rep = ra.effect_repertoire(system, mechanism, purview)
            ue = ra.unconstrained_forward_effect_repertoire(system, mechanism, purview)
        fwd = rep
    elif composite is not None and direction == Direction.CAUSE:
        if use_compact:
            fwd, rep, ue = ra.compact_cause_repertoire_bundle(system, mechanism, purview)
            if np.all(rep == 0):
                ue = None
        else:
            fwd = (
                cause_forward(purview)
                if cause_forward is not None
                else ra.forward_cause_repertoire(system, mechanism, purview, None)
            )
            total = float(fwd.sum())
            if total >= numerics.SMALLEST_NORMAL * fwd.size:
                rep = ra._freeze(fwd / total)
                ue = ra._freeze(np.full(fwd.shape, total / fwd.size))
            else:
                rep = ra.cause_repertoire(system, mechanism, purview)
                fwd = None
    else:
        rep = (
            ra.compact_repertoire(system, direction, mechanism, purview)
            if use_compact
            else ra.repertoire(system, direction, mechanism, purview)
        )
    return rep, fwd, ue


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
    use_compact = system.substrate.size > ra._MAX_REPERTOIRE_SUBSTRATE_SIZE
    effect_pair = cause_forward = None
    if composite is not None and not use_compact and len(purviews) > 1:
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
            use_compact=use_compact,
            cause_forward=cause_forward,
        )
        if composite is not None and ue is not None:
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
        self._direction = direction
        self._tables = _kernels.factor_tables(system)
        self._cause = math.prod(map(self._tables.unconstrained_cause, mechanism))

    def __call__(self, purview: tuple[int, ...], states: _SpecifiedStates) -> float:
        """Return the largest bound among the specified states.

        It is infinite if a probability is too small for a float to hold in full.
        """
        if not len(states):
            return 0.0
        if states.forward is None:
            return math.inf
        probability = states.forward.squeeze()[states.places]
        severed = np.full_like(probability, self._cause)
        if self._direction == Direction.EFFECT:
            severed[:] = 1.0
            for unit, place in zip(purview, states.places, strict=True):
                severed *= self._tables.unconstrained_effect(unit)[place]
        selectivity = states.selectivities()
        possible = probability > 0
        if not possible.all():
            # φ is zero in an impossible state.
            if not possible.any():
                return 0.0
            probability, severed, selectivity = (
                values[possible] for values in (probability, severed, selectivity)
            )
        if min(probability.min(), severed.min()) < numerics.SMALLEST_NORMAL:
            return math.inf
        return max(0.0, float((selectivity * np.log2(probability / severed)).max()))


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
    """φ for one specified state."""

    purview: tuple[int, ...]
    specified_state: StateSpecification
    minimum: MinimumPartition


@dataclass(frozen=True, slots=True)
class _ScoredPurview(_Scored):
    """φ over one purview, which is that of its best state.

    ``states`` are the ones that could be the best when φ is evaluated in full.
    """

    purview: tuple[int, ...]
    repertoire: Any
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
        mice_class: Any,
    ) -> None:
        self.system = system
        self.direction = direction
        self.mechanism = mechanism
        self.mechanism_measure = mechanism_measure
        self.mice_class = mice_class
        self.state_rules = rules(config.formalism.iit.state_tie_resolution)
        # For purviews whose units are all linked with the mechanism: at most how large φ
        # is for each specified state, divided by the selectivity.
        self._ratios: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}

    def _general(self, purview: tuple[int, ...]) -> Any:
        """Evaluate a purview with the general search."""
        from pyphi.formalism.queries import find_mip

        return self.mice_class(
            find_mip(self.system, self.direction, self.mechanism, purview)
        )

    def _unreachable(self, purview: tuple[int, ...]) -> Any:
        """Return the result for a purview that can't lead to the mechanism's state."""
        from pyphi.models import NullResultReason
        from pyphi.models import _null_ria

        return self.mice_class(
            _null_ria(
                self.direction,
                self.mechanism,
                purview,
                reasons=(NullResultReason.UNREACHABLE_STATE,),
                unit_labels=self.system.unit_labels,
                mechanism_state=utils.state_of(self.mechanism, self.system.state),
            )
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
        return float(states.selectivities().max()) * most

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
            return None if scored is not None else self._general(purview)
        best = tuple(resolve_ties.states(scored))
        contenders = _contenders(scored, best, self.state_rules)
        result = _ScoredPurview(
            purview, states.repertoire, tuple(contenders), best[0].minimum
        )
        if len(contenders) > len(best):
            # Which states tie depends on rounding, and φ can depend on that.
            return self.evaluate(result)
        return result

    def _scored_states(
        self, candidate: _Candidate, cutoff: float
    ) -> list[_ScoredState] | None:
        """Find φ over a purview for each specified state, if it exceeds the cutoff.

        Returns ``None`` if the search doesn't apply to one of them.
        """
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
        for specified, selectivity in zip(
            states.objects(self.system.unit_labels),
            states.selectivities().tolist(),
            strict=True,
        ):
            state = specified.state
            key = selectivity, tuple([state[i] for i in linked])
            if key not in known:
                try:
                    known[key] = found = _mechanism_mip.minimum_partition(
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
                else:
                    if found is None:
                        return None
            minimum = known[key]
            if minimum is not None:
                scored.append(_ScoredState(purview, specified, minimum))
            if selectivity:
                phi = cutoff if minimum is None else minimum.phi
                ratios[state] = phi / selectivity
        return scored

    def evaluate(self, purview: _ScoredPurview) -> Any:
        """Build the full analysis of a purview that could win."""
        analyses = []
        for state in purview.states:
            analysis = _mechanism_mip.analysis(
                state.minimum,
                state.specified_state,
                purview.repertoire,
                self.mechanism_measure,
            )
            if analysis is None:
                return self._general(purview.purview)
            analyses.append(analysis)
        ties = tuple(resolve_ties.states(analyses))
        for tie in ties:
            tie.set_state_ties(ties)
        return self.mice_class(ties[0])


def _contenders(
    entries: Sequence[Any], survivors: Iterable[Any], names: Sequence[str]
) -> list[Any]:
    """Return the entries that could win when φ is evaluated in full.

    These are the ones that win now, and any others within rounding of the best by the
    first rule.
    """
    if names[0] not in resolve_ties.POSITIVE_BEATS_ZERO:
        return list(entries)
    value_of = resolve_ties.phi_object_tie_resolution_strategies[names[0]]
    values = [float(value_of(entry)) for entry in entries]
    best = max(values)
    least = best - _allowance(best)
    winners = set(map(id, survivors))
    return [
        entry
        for entry, value in zip(entries, values, strict=True)
        if value >= least or id(entry) in winners
    ]


def find_mice(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[tuple[int, ...]],
    *,
    mice_class: Any,
    no_purviews: Any,
    show_progress: bool = False,
    skipped_zeros: bool = False,
) -> Any | None:
    """Find the candidate purview with the largest φ.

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
    mice_class : type
        The class of the result, a maximally irreducible cause or effect.
    no_purviews : object
        The result if no purview is selected.
    show_progress : bool, optional
        Whether to show a progress bar.
    skipped_zeros : bool, optional
        Whether purviews that are certain to have φ = 0 were left out of ``purviews``.
        They still count as rivals in the purview margin.

    Returns
    -------
    MaximallyIrreducibleCauseOrEffect or None
        The result, or ``None`` if the configuration or the system is not one that the
        tables support. The caller then runs the general search.
    """
    iit = config.formalism.iit
    if not (iit.version.startswith("IIT_4_0") and ranks_purviews()):
        return None
    measure = resolve_mechanism_measure(iit.mechanism_phi_measure)
    if not _mechanism_mip.supports(system, mechanism, measure):
        return None
    if not set(rules(iit.state_tie_resolution)) <= _RULES:
        return None

    search = _Search(system, direction, mechanism, measure, mice_class)
    candidates = _candidates(
        system,
        direction,
        mechanism,
        purviews,
        resolve_mechanism_measure(iit.specification_measure),
    )
    names = rules(iit.purview_tie_resolution)
    # φ over the complete cut is a bound only if these compare φ or normalized φ.
    bounded = names[0] == "PHI" and not resolve_ties.POSITIVE_BEATS_ZERO.isdisjoint(
        _mechanism_mip.partition_rules()[:1]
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
    # Ties are resolved in the order of the purviews.
    entries = [entry for _, entry in sorted(scored, key=lambda pair: pair[0])]

    winners = list(resolve_ties.purviews(entries, default=no_purviews))
    evaluated = {
        id(entry): search.evaluate(entry) if isinstance(entry, _ScoredPurview) else entry
        for entry in (_contenders(entries, winners, names) if winners[0] else winners)
    }
    ties = tuple(resolve_ties.purviews(evaluated.values(), default=no_purviews))
    winner, margin = ties[0], None
    if len(purviews) > 1 or skipped_zeros:
        rivals = (evaluated.get(id(entry), entry) for entry in entries)
        # numerics: exact — a difference between two values of φ.
        rival = max(
            (float(entry.phi) for entry in rivals if entry is not winner), default=0.0
        )
        # numerics: exact — a distance is not negative.
        margin = max(0.0, float(winner.phi) - rival)
    for tie in ties:
        tie.set_purview_ties(ties, margin)
    return winner
