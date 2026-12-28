# pyright: strict
"""The specified states of systems with too many states to list.

The intrinsic specification of a state is p·log₂(p/q). For an effect, p is the
probability of the state given the current one, and q is its average over all states
that the system could be in (Mayner et al. 2026, Eq. 9). For a cause, p is the posterior
probability of the state, and q is the same for all states (Eq. 7). Repertoires are
arrays with one such value for every state. Here the values come from the probabilities
of the single units instead.

*Cause.* p·log₂(p/q) grows with p wherever it isn't negative. So the most probable cause
state is specified. The posterior probability is a product with one factor for each unit,
which depends on this unit's inputs. Its maximum and its sum are found by variable
elimination (:mod:`pyphi.core._elimination`).

*Effect.* The units are independent of each other given the current state. So it is easy
to list the most probable effect states in order. For each of them, q is found by
variable elimination. No state can have more than p·log₂|Ω|, where |Ω| is the number of
states. Once this is less than the best value so far, the specified state is found. If
that doesn't happen soon, the best state is improved by changing one unit at a time, and
it isn't certain that it is the right one.

The time depends on how densely the units are connected. If the tables for elimination
would get too large, there is no result.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from pyphi import numerics
from pyphi.conf import config
from pyphi.core import _elimination
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models.state_specification import StateSpecification
from pyphi.models.state_specification import SystemStateSpecification

from . import _tables

MAX_COMPARED_STATES = 2**20
"""With more states than this, it takes seconds to compare them all."""

MAX_LISTED_STATES = 64
"""How many effect states are evaluated in the order of their probability."""

MAX_CHANGED_UNITS = 32
"""How many units are changed to improve an effect state."""

_LN2 = math.log(2)


def _sizes(substrate: Any, units: Sequence[int]) -> dict[int, int]:
    """Return the number of states of each unit."""
    sizes = substrate.factored_tpm.alphabet_sizes
    return {unit: int(sizes[unit]) for unit in units}


def too_large(substrate: Any, units: Sequence[int]) -> bool:
    """Whether a system has too many units or states for repertoires.

    Parameters
    ----------
    substrate : pyphi.substrate.Substrate
        The substrate.
    units : sequence of int
        The units of the system.
    """
    n_states = math.prod(_sizes(substrate, units).values())
    return (
        len(units) > ra.MAX_REPERTOIRE_SUBSTRATE_SIZE
        or n_states > ra.MAX_FORWARD_ARRAY_ENTRIES
    )


def _applies(substrate: Any, units: Sequence[int], measure: Any) -> bool:
    """Whether to find the specified states of a system in this way if possible."""
    n_states = math.prod(_sizes(substrate, units).values())
    return (
        n_states > MAX_COMPARED_STATES
        and _tables.enabled()
        and _tables.compares_by_gid(measure)
    )


def _elimination_order(
    substrate: Any, units: Sequence[int], scopes: Sequence[Sequence[int]]
) -> _elimination.Order | None:
    """Return the order in which to eliminate the units, if the tables are small enough.

    ``scopes`` has the units on which each factor depends.
    """
    # With larger tables, it would be faster to compare all states if possible.
    listable = not too_large(substrate, units)
    limit = 2**16 if listable else _elimination.MAX_TABLE_ENTRIES
    return _elimination.elimination_order(scopes, _sizes(substrate, units), limit)


class SpecifiedStates(NamedTuple):
    """The specified cause and effect states of a system.

    ``certain`` is whether each is proved to be the only one with the greatest intrinsic
    specification.
    """

    state: SystemStateSpecification
    certain: bool


def specified_states(
    system: Any, *, specification_measure: Any, directions: Sequence[Direction]
) -> SpecifiedStates | None:
    """Find the states that a system with many states specifies, without repertoires.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    specification_measure : callable
        The measure of intrinsic specification. Only the generalized intrinsic difference
        is possible.
    directions : sequence of Direction
        Whether to find the cause state, the effect state, or both.

    Returns
    -------
    SpecifiedStates or None
        ``None`` if the system has at most :data:`MAX_COMPARED_STATES` states, if its
        units are too densely connected, or if the measure is another one.
    """
    if not _applies(system.substrate, system.unit_indices, specification_measure):
        return None
    found: dict[Direction, tuple[StateSpecification, bool]] = {}
    for direction in directions:
        factors = _Factors(system, direction)
        if factors.order is None:
            return None
        find = _cause if direction == Direction.CAUSE else _effect
        found[direction] = find(system, factors)
    states = {direction: state for direction, (state, _) in found.items()}
    return SpecifiedStates(
        SystemStateSpecification(
            cause=states.get(Direction.CAUSE), effect=states.get(Direction.EFFECT)
        ),
        all(certain for _, certain in found.values()),
    )


def elimination_entries(substrate: Any, units: Sequence[int]) -> int | None:
    """Return how many table entries it takes to find a system's specified states.

    ``None`` if :func:`specified_states` would not find them.

    Parameters
    ----------
    substrate : pyphi.substrate.Substrate
        The substrate.
    units : sequence of int
        The units of the system.
    """
    measure = resolve_mechanism_measure(config.formalism.iit.specification_measure)
    if not _applies(substrate, units, measure):
        return None
    tpm = substrate.factored_tpm._essential()
    scopes = [[i for i in tpm.parents(unit) if i in units] for unit in units]
    order = _elimination_order(substrate, units, scopes)
    return None if order is None else order.entries


def selectivity(system: Any, direction: Direction, state: tuple[int, ...]) -> float:
    """Return the probability of a cause or effect state of a whole system.

    This is an entry of the system's cause or effect repertoire. The repertoire is
    computed only if the system has few states or is densely connected.

    Parameters
    ----------
    system : pyphi.system.System
        The system.
    direction : Direction
        ``CAUSE`` for the posterior probability of a previous state, ``EFFECT`` for the
        probability of a next state.
    state : tuple[int, ...]
        The state of the system's units.

    Raises
    ------
    ValueError
        If the repertoire is needed but would be too large.
    """
    known = system._unit_tables(direction).derived
    key = "selectivity", state
    if key not in known:
        log_probability = None
        n_states = math.prod(_sizes(system.substrate, system.unit_indices).values())
        if n_states > MAX_COMPARED_STATES:
            factors = _Factors(system, direction)
            if direction == Direction.EFFECT:
                log_probability = _log_probability(factors.log_probabilities(), state)
            elif factors.order is not None:
                log_probability = _elimination.log_probability(
                    factors(system.proper_state),
                    factors.order,
                    dict(zip(factors.sizes, state, strict=True)),
                )
        if log_probability is None:
            units = tuple(system.unit_indices)
            repertoire = ra.repertoire(system, direction, units, units)
            known[key] = float(repertoire.squeeze()[state])
        else:
            known[key] = math.exp(log_probability)
    return known[key]


class _Factors:
    """The probability of each unit's state, given its inputs in the system.

    Attributes
    ----------
    sizes : dict[int, int]
        The number of states of each unit.
    order : tuple of int or None
        The order in which to eliminate the units. ``None`` if a table would get too
        large.
    """

    def __init__(self, system: Any, direction: Direction) -> None:
        self._system = system
        self._tables = system._unit_tables(direction)
        self.sizes = _sizes(system.substrate, system.unit_indices)
        self._inputs = {
            unit: tuple(sorted(self._tables.inputs(unit).intersection(self.sizes)))
            for unit in self.sizes
        }
        # Every unit has to occur in some table.
        self._ones = [
            ((np.ones(size), np.zeros((), dtype=np.int64)), (unit,))
            for unit, size in self.sizes.items()
            if not any(unit in inputs for inputs in self._inputs.values())
        ]
        self._kept: dict[tuple[int, int], _elimination.Table] = {}
        scopes = [*self._inputs.values(), *(axes for _, axes in self._ones)]
        order = _elimination_order(system.substrate, system.unit_indices, scopes)
        self.order = None if order is None else order.units

    def __call__(self, state: Sequence[int]) -> list[_elimination.Factor]:
        """Return the tables for one state of the system."""
        units = tuple(self.sizes)
        if self._tables.product_is_safe(units, state) and self.log_states < 700:
            one = np.zeros((), dtype=np.int64)
            tables = (
                (self._tables.likelihood(unit, own, self._inputs[unit]), one)
                for unit, own in zip(units, state, strict=True)
            )
        else:
            tables = map(self._scaled, units, state)
        return [*zip(tables, self._inputs.values(), strict=True), *self._ones]

    def _scaled(self, unit: int, state: int) -> _elimination.Table:
        """Return the probability of one unit's state, with binary exponents."""
        if (unit, state) not in self._kept:
            self._kept[unit, state] = self._tables.scaled_likelihood(
                unit, state, self._inputs[unit]
            )
        return self._kept[unit, state]

    def log_probabilities(self) -> list[NDArray[np.float64]]:
        """Return the logarithms of each unit's probabilities in the current state."""
        given = dict(zip(self.sizes, self._system.proper_state, strict=True))
        with np.errstate(divide="ignore"):
            return [np.log(self._tables.distribution(u, given)) for u in self.sizes]

    @property
    def log_states(self) -> float:
        """The natural logarithm of the number of states of the system."""
        return math.fsum(map(math.log, self.sizes.values()))


def _specification(
    system: Any, direction: Direction, state: tuple[int, ...], **values: Any
) -> StateSpecification:
    """Return a specified state of a system."""
    return StateSpecification(
        direction=direction,
        purview=tuple(system.unit_indices),
        state=state,
        unit_labels=system.unit_labels,
        **values,
    )


def _cause(system: Any, factors: _Factors) -> tuple[StateSpecification, bool]:
    """Return the specified cause state, and whether it is certain."""
    units = tuple(factors.sizes)
    assert factors.order is not None
    found = _elimination.most_probable(factors(system.proper_state), factors.order)
    state = tuple(found.state[unit] for unit in units)
    known = system._unit_tables(Direction.CAUSE).derived
    known["selectivity", state] = math.exp(found.log_probability)

    def specification(log_probability: float) -> float:
        probability = math.exp(log_probability)
        if not probability:
            return 0.0
        return probability * (factors.log_states + log_probability) / _LN2

    best = specification(found.log_probability)
    second = specification(found.second_log_probability)
    # An impossible state has the value 0, and less probable states than the second can
    # have more than a negative value.
    others = max(second, 0.0)
    certain = numerics.lt(others, best)
    return _specification(
        system,
        Direction.CAUSE,
        state,
        intrinsic_specification=best,
        repertoire=np.asarray(
            ra.forward_probability(system, Direction.CAUSE, units, units, state)
        ),
        unconstrained_repertoire=np.asarray(
            math.exp(found.log_sum - factors.log_states)
        ),
        runner_up_intrinsic_specification=second if second >= 0 else None,
        _ties=None if certain else (),
    ), certain


class _EffectState(NamedTuple):
    """An effect state, with the logarithms of its probability and that by chance."""

    specification: float
    state: tuple[int, ...]
    log_probability: float
    log_by_chance: float


def _effect(system: Any, factors: _Factors) -> tuple[StateSpecification, bool]:
    """Return the specified effect state, and whether it is certain."""
    chances = factors.log_probabilities()
    order = factors.order
    assert order is not None

    def evaluate(state: tuple[int, ...]) -> _EffectState:
        log_probability = _log_probability(chances, state)
        by_chance = _elimination.log_sum(factors(state), order) - factors.log_states
        # The states that are evaluated are possible.
        bits = (log_probability - by_chance) / _LN2
        value = math.exp(log_probability) * bits
        return _EffectState(value, state, log_probability, by_chance)

    evaluated: list[_EffectState] = []
    # The most that a state can have which isn't evaluated.
    limit = 0.0
    for probability, state in _most_probable_states(chances, MAX_LISTED_STATES + 1):
        limit = probability * factors.log_states / _LN2
        enough = len(evaluated) == MAX_LISTED_STATES
        if enough or (evaluated and numerics.lt(limit, max(evaluated).specification)):
            break
        evaluated.append(evaluate(state))
    else:
        # The other states are impossible.
        limit = 0.0
    best, *others = sorted(evaluated, key=lambda e: -e.specification)
    second = others[0] if others else None
    certain = numerics.lt(
        max(limit, second.specification if second else 0.0), best.specification
    )
    if not certain:
        for place, chance in enumerate(chances[:MAX_CHANGED_UNITS]):
            for own in np.flatnonzero(chance > -math.inf).tolist():
                state = (*best.state[:place], own, *best.state[place + 1 :])
                other = evaluate(state)
                if numerics.lt(best.specification, other.specification):
                    best = other
    if not certain or (second and second.specification < limit):
        second = None
    return _specification(
        system,
        Direction.EFFECT,
        best.state,
        intrinsic_specification=best.specification,
        repertoire=np.asarray(math.exp(best.log_probability)),
        unconstrained_repertoire=np.asarray(math.exp(best.log_by_chance)),
        runner_up_state=second.state if second else None,
        runner_up_intrinsic_specification=second.specification if second else None,
        _ties=None if certain else (),
    ), certain


def _log_probability(
    chances: Sequence[NDArray[np.float64]], state: tuple[int, ...]
) -> float:
    """Return the logarithm of the probability of a state of independent units."""
    return math.fsum(
        float(chance[own]) for chance, own in zip(chances, state, strict=True)
    )


def _most_probable_states(
    chances: Sequence[NDArray[np.float64]], number: int
) -> list[tuple[float, tuple[int, ...]]]:
    """Return the most probable states of independent units, the most probable first.

    Parameters
    ----------
    chances : sequence of numpy.ndarray
        The logarithm of the probability of each unit's states.
    number : int
        How many states to return, if so many are possible.

    Returns
    -------
    list
        The probability of each state, and the state.
    """
    # The first units of one of the most probable states are in one of the most probable
    # states of these units.
    total = np.zeros(1)
    states = np.zeros((1, 0), dtype=np.intp)
    for chance in chances:
        totals = total[:, None] + chance
        first = np.argsort(-totals, axis=None, kind="stable")[:number]
        row, own = np.unravel_index(first, totals.shape)
        total, states = totals[row, own], np.column_stack([states[row], own])
    return [
        (math.exp(log_probability), tuple(state))
        for log_probability, state in zip(total.tolist(), states.tolist(), strict=True)
        if log_probability > -math.inf
    ]
