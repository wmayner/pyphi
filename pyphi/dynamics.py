# dynamics.py
"""Simulate how the state of a substrate changes over time.

:func:`simulate` draws one trajectory at random from the transition
probabilities. :func:`mean_dynamics` averages many trajectories that start from
every possible state. :func:`settle` follows the most probable transitions to a
fixed point. To compute φ along a trajectory, pass its states to
:func:`pyphi.analyze_trajectory`. See :doc:`/howto/dynamics` for a guide.

A trajectory is a list of states in order of time. The first is the initial
state, at time 0, and each of the others is one update later than the one
before it. A state is a tuple with one entry per unit, in the order of the
substrate's units. The entry is the index of the unit's state: 0 for OFF and 1
for ON if the unit is binary.
"""

from __future__ import annotations

import functools
import sys
from bisect import bisect_right
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from itertools import repeat
from typing import Any
from typing import cast

import numpy as np
from numpy.typing import ArrayLike

from . import utils
from ._units import as_integer
from ._workflow import materialize_state
from ._workflow import run_batch
from .conf._helpers import check_parallel_flag
from .core.tpm.factored import FactoredTPM
from .exceptions import NonConvergenceError
from .substrate import Substrate
from .substrate import _coerce_state_to_indices
from .substrate import _StateIndices

type _State = tuple[int, ...]


def _is_dataframe(obj: object) -> bool:
    """Check for ``pandas.DataFrame`` without importing pandas eagerly."""
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _as_substrate(tpm: Any) -> Substrate:
    """Return the dynamics as a substrate, which checks probabilities and states."""
    if _is_dataframe(tpm):
        raise TypeError(
            "a state-by-state DataFrame can only be given to simulate(); pass a "
            "Substrate, a FactoredTPM or an array of transition probabilities"
        )
    return tpm if isinstance(tpm, Substrate) else Substrate(tpm)


def _state_indices(substrate: Substrate, state: Iterable[Any]) -> _State:
    """Return a state as the index of each unit's state, or raise an error."""
    return _coerce_state_to_indices(materialize_state(state), substrate.state_space)


def _state_type(substrate: Substrate) -> type[tuple]:
    """Return the type of the states to return, which are indices.

    If the states of a unit have other integers as labels, a plain tuple of indices
    would be read as labels when it is passed on. A subclass of tuple marks it.
    """
    for labels in substrate.state_space:
        if labels != tuple(range(len(labels))) and not all(
            isinstance(label, str) for label in labels
        ):
            return _StateIndices
    return tuple


def _sampler(tpm: FactoredTPM, rng: np.random.Generator) -> Callable[[_State], _State]:
    """Return a function that draws the next state at random, given the current one.

    There is one draw for each unit, in unit order. The unit's next state is the first
    whose cumulative probability exceeds the draw, so it never has probability 0.
    """
    # The units with the same inputs, which need the same rows of their tables
    groups: dict[tuple[tuple[int, int], ...], list[tuple[int, list[list[float]]]]] = {}
    for unit in range(tpm.n_units):
        table = tpm.compact_factor(unit)
        cumulative = table.reshape(-1, table.shape[-1]).cumsum(axis=1)
        # The last one is 1, which no draw reaches.
        limits = (cumulative[:, :-1] / cumulative[:, -1:]).tolist()
        inputs = tuple(zip(tpm.parents(unit), table.shape[:-1], strict=True))
        groups.setdefault(inputs, []).append((unit, limits))
    members = list(groups.items())

    def step(state: _State) -> _State:
        draws = rng.random(len(state)).tolist()
        following = list(state)
        for inputs, units in members:
            row = 0
            for parent, size in inputs:
                row = row * size + state[parent]
            for unit, limits in units:
                following[unit] = bisect_right(limits[row], draws[unit])
        return tuple(following)

    return step


def _summed_states(
    seed: np.random.SeedSequence | np.random.Generator,
    *,
    tpm: FactoredTPM,
    initial_states: list[_State],
    timesteps: int,
    clamp: dict[int, int],
) -> np.ndarray:
    """Simulate a trajectory from each initial state and add up their states."""
    step = _sampler(tpm, np.random.default_rng(seed))
    total = np.zeros((timesteps, tpm.n_units))
    for initial_state in initial_states:
        state = initial_state
        for t in range(timesteps):
            state = apply_clamp(clamp, step(state)) if t else state
            total[t] += state
    return total


def mean_dynamics(
    tpm: ArrayLike | Any,
    repetitions: int = 100,
    *,
    timesteps: int = 100,
    clamp: Mapping | None = None,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    parallel: bool | None = None,
    progress: bool | None = None,
) -> np.ndarray:
    """Return the average state of each unit over time, from every initial state.

    Every state of the units that are not clamped is the initial state of
    ``repetitions`` simulated trajectories. The number of initial states doubles
    with each binary unit, so this suits small substrates.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        The dynamics to simulate, in any form that :func:`simulate` accepts except
        a DataFrame.
    repetitions : int, optional
        The number of trajectories from each initial state. 100 by default.
    timesteps : int, optional
        The number of time steps, including time 0. 100 by default.
    clamp : mapping, optional
        Units to hold in a fixed state at every time, given as in :func:`simulate`.
    seed : int, optional
        The seed for the simulation. The result for a given seed is the same
        whether or not it runs in parallel.
    rng : numpy.random.Generator, optional
        A generator to draw from instead of using a seed. The trajectories are then
        simulated one after the other. Without ``rng`` or ``seed``, each call gives
        a different sample.
    parallel : bool, optional
        Whether to use parallel processes. By default,
        ``config.infrastructure.parallel`` decides.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``config.infrastructure.progress_bars`` decides.

    Returns
    -------
    numpy.ndarray
        The averages, with shape ``(timesteps, n_units)``. Entry ``[t, i]`` is the
        mean index of unit ``i``'s state at time ``t``. For a binary unit this is
        the fraction of trajectories in which it is ON. Row 0 averages the initial
        states.

    Raises
    ------
    TypeError
        If ``tpm`` is a DataFrame, ``clamp`` is not a single mapping, or both ``rng``
        and ``seed`` are given.
    ValueError
        If the transition probabilities are not valid, ``clamp`` has a unit or a
        state that does not exist, ``repetitions`` is less than 1, ``timesteps`` is
        negative, or ``rng`` is given with ``parallel=True``.
    """
    substrate = _as_substrate(tpm)
    repetitions = as_integer("repetitions", repetitions, minimum=1)
    timesteps = as_integer("timesteps", timesteps, minimum=0)
    if clamp is not None and not isinstance(clamp, Mapping):
        raise TypeError(
            "mean_dynamics takes a single clamp mapping, which applies at every "
            "step, not a per-step schedule of clamps"
        )
    fixed = substrate._fixed_indices(clamp or {})

    if rng is None:
        sources: list[Any] = np.random.SeedSequence(seed).spawn(repetitions)
    elif seed is not None:
        raise TypeError("give at most one of rng and seed")
    elif check_parallel_flag(parallel):
        raise ValueError(
            "mean_dynamics(..., parallel=True) requires seed= (or neither), "
            "not a shared rng Generator"
        )
    else:
        sources = [rng] * repetitions
        parallel = False

    sizes = substrate.tpm.alphabet_sizes
    free = tuple(k for unit, k in enumerate(sizes) if unit not in fixed)
    initial_states = [insert_clamp(fixed, state) for state in utils.all_states(free)]
    totals = run_batch(
        functools.partial(
            _summed_states,
            tpm=substrate.tpm,
            initial_states=initial_states,
            timesteps=timesteps,
            clamp=fixed,
        ),
        sources,
        parallel=parallel,
        progress=progress,
        desc="Simulating mean dynamics",
        chunksize=None,
    )
    return np.sum(totals, axis=0) / (repetitions * len(initial_states))


def simulate(
    tpm: ArrayLike | Any,
    initial_state: Iterable[Any] | None = None,
    timesteps: int | None = 100,
    clamp: Iterable[Mapping] | Mapping | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
):
    """Simulate a trajectory and return the state at each time step.

    At each step, the next state of every unit is drawn at random given the current
    state of all the units, independently of the other units' next states.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM, array_like or pandas.DataFrame
        The dynamics to simulate. This is a :class:`~pyphi.substrate.Substrate`, or
        transition probabilities in one of the forms that it accepts, such as:

        - a :class:`~pyphi.core.tpm.factored.FactoredTPM`;
        - for binary units, an array of the probability that each unit is ON next.
          Its shape is ``(2, ..., 2, n)``, indexed by the current state and the
          unit, or ``(2**n, n)``, with one row per current state and the first unit
          changing fastest from row to row;
        - for units with any number of states, an array of the probability of each
          next state of each unit. Its shape is
          ``(*alphabet_sizes, n, max(alphabet_sizes))``, indexed by the current
          state, the unit and its next state, as in
          :meth:`Substrate.joint_tpm <pyphi.substrate.Substrate.joint_tpm>`.

        It can also be a DataFrame of the probability of each next state (columns)
        given each current state (rows), both labeled by state tuples. The units'
        next states are then drawn together, so they can be correlated.
    initial_state : sequence, optional
        The state at time 0, with one entry per unit, as in
        :class:`~pyphi.system.System`. By default, each unit's state is drawn
        uniformly at random; for a DataFrame, one of its rows is.
    timesteps : int, optional
        The number of states to return, counting the initial state. 100 by default.
        Not used if ``clamp`` changes over time.
    clamp : mapping or iterable of mappings, optional
        Units to hold in a fixed state, such as ``{0: 1}`` for unit 0 in state 1.
        With a substrate, labels can be used for the unit and its state. One
        mapping applies at every time, including time 0. To change the clamp over
        time, give one mapping for each state to return (``{}`` for no clamp). The
        number of mappings then sets the length of the trajectory and must be
        finite.
    rng : numpy.random.Generator, optional
        The random number generator to draw from.
    seed : int, optional
        The seed for a new generator. Without ``rng`` or ``seed``, each call gives
        a different trajectory.

    Returns
    -------
    list of tuple of int
        The trajectory. Element ``t`` is the state at time ``t``, as a tuple of
        state indices in unit order. Element 0 is the initial state, with any clamp
        applied.

    Raises
    ------
    TypeError
        If both ``rng`` and ``seed`` are given, or ``timesteps`` is not an integer.
    ValueError
        If the transition probabilities are not valid, ``initial_state`` does not have
        one entry per unit, it or ``clamp`` has a unit or a state that does not exist,
        or ``timesteps`` is negative.

    Notes
    -----
    Anything but a substrate or a DataFrame is converted to a substrate at each call.
    To simulate a large network many times, create the substrate first.

    The rows of a DataFrame do not have to add up to 1. They are used as relative
    weights.

    Examples
    --------
    In this substrate, A is the OR of B and C, B copies C, and C is the XOR of A
    and B:

    >>> from pyphi import dynamics, examples
    >>> substrate = examples.basic_substrate()
    >>> dynamics.simulate(substrate, (1, 0, 0), timesteps=4)
    [(1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 0, 0)]
    >>> dynamics.simulate(substrate, (1, 0, 0), timesteps=4, clamp={"A": 1})
    [(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)]
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    elif seed is not None:
        raise TypeError("give at most one of rng and seed")

    state_type: type[tuple] = tuple
    if _is_dataframe(tpm):
        start, step, fixed_states = _state_by_state_model(tpm, initial_state, rng)
    else:
        substrate = _as_substrate(tpm)
        state_type = _state_type(substrate)
        step = _sampler(substrate.tpm, rng)
        fixed_states = substrate._fixed_indices
        if initial_state is None:
            start = tuple(int(rng.integers(k)) for k in substrate.tpm.alphabet_sizes)
        else:
            start = _state_indices(substrate, initial_state)

    clamps: Iterable[Mapping[int, int]]
    if clamp is None or isinstance(clamp, Mapping):
        fixed = fixed_states(cast("Mapping[Any, Any]", clamp or {}))
        clamps = repeat(fixed, as_integer("timesteps", timesteps, minimum=0))
    else:
        clamps = map(fixed_states, clamp)

    states: list[_State] = []
    for fixed in clamps:
        state = step(states[-1]) if states else start
        states.append(state_type(apply_clamp(fixed, state)))
    return states


def _state_by_state_model(
    tpm: Any, initial_state: Iterable[Any] | None, rng: np.random.Generator
) -> tuple[_State, Callable[[_State], _State], Callable[[Any], Mapping[int, int]]]:
    """Return what a simulation needs, given a state-by-state DataFrame.

    This is the initial state, a function that draws the next state and one that
    checks a clamp. The next state of all the units is drawn at once, which keeps the
    correlations between them.
    """
    weights = np.asarray(tpm.to_numpy(), dtype=float)
    largest = weights.max(axis=1, keepdims=True, initial=0.0)
    if np.any(weights < 0) or not np.all(np.isfinite(largest) & (largest > 0)):
        raise ValueError(
            "every row of a state-by-state TPM must be a finite, non-negative vector "
            "with a positive total"
        )
    # Relative to the largest entry, no sum overflows.
    cumulative = (weights / largest).cumsum(axis=1)
    rows = dict(zip(tpm.index, cumulative / cumulative[:, -1:], strict=True))
    unit_states = [set(states) for states in zip(*rows, strict=True)]
    next_states = list(tpm.columns)

    def step(state: _State) -> _State:
        if state not in rows:
            raise ValueError(f"the TPM has no row for state {state}")
        return next_states[bisect_right(rows[state], rng.random())]

    def fixed_states(clamp: Mapping) -> Mapping:
        for unit, state in clamp.items():
            if unit not in range(len(unit_states)) or state not in unit_states[unit]:
                raise ValueError(
                    f"the TPM has no row with unit {unit!r} in state {state!r}"
                )
        return clamp

    if initial_state is None:
        start = tpm.index[int(rng.integers(len(tpm.index)))]
    else:
        start = materialize_state(initial_state)
        if start not in rows:
            raise ValueError(f"the TPM has no row for state {start}")
    return tuple(int(state) for state in start), step, fixed_states


def most_probable_next_state(tpm, state):
    """Return the state in which every unit takes its most probable next value.

    The units are independent given the current state, so this is also the most
    probable next state of the whole substrate. If several values of a unit are
    equally probable, the one with the lowest index is taken: a binary unit that is
    ON with probability 1/2 is taken to be OFF.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        The dynamics, in any form that :func:`simulate` accepts except a DataFrame.
    state : sequence
        The current state, given as in :func:`simulate`.

    Returns
    -------
    tuple of int
        The next state, as the index of each unit's state.

    Raises
    ------
    TypeError
        If ``tpm`` is a DataFrame.
    ValueError
        If ``state`` does not have one entry per unit, or has a state that does not
        exist.

    Notes
    -----
    Anything but a substrate is converted to one at each call. For many states of a
    network, create the substrate first.
    """
    substrate = _as_substrate(tpm)
    probabilities = substrate.tpm.row(_state_indices(substrate, state))
    return _state_type(substrate)(probabilities.argmax(axis=1).tolist())


def settle(tpm, initial_state, *, clamp=None, max_steps=None):
    """Follow the most probable transitions from a state to a fixed point.

    Each step goes to :func:`most_probable_next_state`, so nothing is drawn at
    random.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        The dynamics, in any form that :func:`simulate` accepts except a DataFrame.
    initial_state : sequence
        The state to start from, given as in :func:`simulate`.
    clamp : mapping, optional
        Units to hold in a fixed state throughout, given as in :func:`simulate`.
    max_steps : int, optional
        The number of steps within which the fixed point must be reached. By
        default there is no limit.

    Returns
    -------
    list of tuple of int
        The states visited, from the initial state (with any clamp applied) to the
        fixed point. The number of steps taken is one less than the length.

    Raises
    ------
    NonConvergenceError
        If the states enter a cycle, or no fixed point is reached within
        ``max_steps``.
    TypeError
        If ``tpm`` is a DataFrame, or ``max_steps`` is not an integer.
    ValueError
        If ``initial_state`` does not have one entry per unit, it or ``clamp`` has a
        unit or a state that does not exist, or ``max_steps`` is negative.

    Examples
    --------
    >>> from pyphi import dynamics, examples
    >>> substrate = examples.basic_substrate()
    >>> dynamics.settle(substrate, (0, 1, 0), clamp={"C": 0})
    [(0, 1, 0), (1, 0, 0), (0, 0, 0)]
    """
    substrate = _as_substrate(tpm)
    if max_steps is not None:
        max_steps = as_integer("max_steps", max_steps, minimum=0)
    fixed = substrate._fixed_indices(clamp or {})
    state_type = _state_type(substrate)
    state = state_type(apply_clamp(fixed, _state_indices(substrate, initial_state)))
    trajectory = [state]
    seen = {state}
    while True:
        nxt = most_probable_next_state(substrate, state)
        nxt = state_type(apply_clamp(fixed, nxt))
        if nxt == state:
            return trajectory
        if nxt in seen:
            raise NonConvergenceError(
                f"no fixed point; entered a limit cycle at {nxt} "
                f"(trajectory: {[*trajectory, nxt]})"
            )
        trajectory.append(nxt)
        seen.add(nxt)
        state = nxt
        # The just-appended state may itself be the fixed point (confirmed on
        # the next iteration), so the best-case settling time here is
        # len(trajectory) - 1; raise only when even that exceeds the cap.
        if max_steps is not None and len(trajectory) - 1 > max_steps:
            raise NonConvergenceError(f"did not settle within max_steps={max_steps}")


def number_of_units(tpm: ArrayLike | Any):
    """Return the number of units in a substrate or TPM.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM or array_like
        The dynamics, in any form that :func:`simulate` accepts except a DataFrame.

    Returns
    -------
    int
        The number of units.
    """
    return _as_substrate(tpm).size


def apply_clamp(clamp, state):
    """Return a state with the clamped units set to their fixed values.

    Parameters
    ----------
    clamp : mapping of int to int
        The state index in which each clamped unit is held, by unit index.
    state : tuple of int
        A state of all the units.

    Returns
    -------
    tuple of int
        The state of all the units, with the clamped ones replaced.
    """
    if not clamp:
        return state
    state = list(state)
    for index, unit_state in clamp.items():
        state[index] = unit_state
    return tuple(state)


def insert_clamp(clamp, state):
    """Return the state of all the units, given the state of those that are free.

    Parameters
    ----------
    clamp : mapping of int to int
        The state index in which each clamped unit is held, by unit index.
    state : tuple of int
        The states of the other units, in unit order.

    Returns
    -------
    tuple of int
        The state of all the units.

    Examples
    --------
    >>> insert_clamp({1: 1}, (0, 0))
    (0, 1, 0)
    """
    if not clamp:
        return state
    state = list(state)
    for index, unit_state in sorted(clamp.items()):
        state.insert(index, unit_state)
    return tuple(state)
