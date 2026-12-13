# dynamics.py
"""Functions for simulating system state trajectories."""

from __future__ import annotations

import sys
from bisect import bisect_right
from collections.abc import Iterable
from collections.abc import Mapping
from itertools import repeat
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import utils
from .exceptions import NonConvergenceError


def _is_dataframe(obj: object) -> bool:
    """Check for ``pandas.DataFrame`` without importing pandas eagerly."""
    pd = sys.modules.get("pandas")
    return pd is not None and isinstance(obj, pd.DataFrame)


def _unwrap_factored(tpm: Any) -> tuple[Any | None, Any | None]:
    """Return ``(substrate_or_None, factored_tpm_or_None)`` for a
    :class:`~pyphi.substrate.Substrate` or ``FactoredTPM``."""
    from .core.tpm.factored import FactoredTPM
    from .substrate import Substrate

    if isinstance(tpm, Substrate):
        return tpm, tpm.factored_tpm
    if isinstance(tpm, FactoredTPM):
        return None, tpm
    return None, None


def _coerce_clamp_for_substrate(substrate: Any, clamp: Mapping) -> dict[int, int]:
    """Translate unit-label keys and state-label values for a ``Substrate`` clamp."""
    if not clamp:
        return {}
    return substrate._fixed_indices(clamp)


def _state_sequence(state):
    """Materialize iterable inputs while preserving explicitly indexed tuples."""
    return state if isinstance(state, tuple) else tuple(state)


def _state_type(substrate):
    """Preserve positional meaning when returning a state to the same substrate."""
    if substrate is not None:
        for labels in substrate.state_space:
            # Standard integer alphabets and text labels already accept
            # positional tuples. Preserve their ordinary tuple outputs.
            if all(isinstance(label, str) for label in labels):
                continue
            if any(i != label for i, label in enumerate(labels)):
                from .substrate import _StateIndices

                return _StateIndices
    return tuple


def _sample_row(
    dists: np.ndarray, alphabet_sizes: tuple[int, ...], rng
) -> tuple[int, ...]:
    """Sample one next state per unit from ``(n_units, max_alphabet)`` rows."""
    nxt = []
    for i, a in enumerate(alphabet_sizes):
        cumulative = np.cumsum(dists[i, :a])
        j = bisect_right(cumulative, rng.random() * cumulative[-1])
        if j >= a:
            # Rounding placed the draw past the end: take the last value with
            # positive probability.
            j = int(np.flatnonzero(dists[i, :a] > 0)[-1])
        nxt.append(j)
    return tuple(nxt)


def _factored_stepper(factored_tpm: Any, rng):
    """Build a one-step O(N) sampler directly over a ``FactoredTPM``."""
    alphabets = factored_tpm.alphabet_sizes

    def step(state):
        return _sample_row(factored_tpm.row(state), alphabets, rng)

    return step


def _deterministic_stepper(tpm: Any):
    """Build a reusable deterministic most-probable-next-state stepper."""
    _, factored = _unwrap_factored(tpm)
    if factored is not None:
        alphabets = factored.alphabet_sizes

        def step_factored(state):
            dists = factored.row(state)
            return tuple(int(np.argmax(dists[i, :a])) for i, a in enumerate(alphabets))

        return step_factored

    arr = np.asarray(tpm, dtype=float)
    layout = _explicit_alphabet_layout(arr)
    if layout is not None:
        _, alphabets = layout

        def step_explicit(state):
            dists = arr[tuple(state)]
            return tuple(int(np.argmax(dists[i, :a])) for i, a in enumerate(alphabets))

        return step_explicit

    def step_sbn(state):
        elementwise_probabilities = arr[tuple(state)]
        return tuple((elementwise_probabilities > 0.5).astype(int).tolist())

    return step_sbn


def mean_dynamics(
    tpm: ArrayLike | Any,
    repetitions: int = 100,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    **kwargs,
):
    """Return a sample of the dynamics averaged over all initial states.

    Every state of the unclamped units is used as an initial state, with the
    clamped units inserted at their clamped values, and each is simulated
    ``repetitions`` times.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM, or numpy.ndarray
        A :class:`~pyphi.substrate.Substrate`, a
        :class:`~pyphi.core.tpm.factored.FactoredTPM`, a state-by-node
        multidimensional binary TPM, or an explicit-alphabet TPM of shape
        ``(*alphabet_sizes, n_units, max_alphabet)``. The state-by-state
        DataFrame form that :func:`simulate` accepts is not supported here.
    repetitions : int, optional
        Number of trajectories simulated from each initial state.
    seed : int, optional
        Seed for a new generator.
    rng : numpy.random.Generator, optional
        Generator to draw from. A single generator, ``rng`` or one seeded
        with ``seed``, is shared across all repetitions, so a given seed
        reproduces the whole sample. Give at most one of ``seed`` and
        ``rng``; with neither, the sample is not reproducible.
    **kwargs
        Passed to :func:`simulate`. ``clamp``, if given, is one mapping
        applied at every step (or None); a per-step schedule is not
        supported, because the clamp also determines the set of initial
        states.

    Returns
    -------
    numpy.ndarray
        The mean state of each unit at each time, of shape
        ``(timesteps, n_units)``. Row 0 is the mean over the initial states.

    Raises
    ------
    TypeError
        If ``tpm`` is a DataFrame, if ``clamp`` is not a mapping or None, or
        if both ``rng`` and ``seed`` are given.
    """
    if _is_dataframe(tpm):
        raise TypeError(
            "mean_dynamics does not support the state-by-state DataFrame form; "
            "pass a Substrate, FactoredTPM, or state-by-node / explicit-alphabet array"
        )
    substrate, factored = _unwrap_factored(tpm)
    if factored is None:
        tpm = np.asarray(tpm, dtype=float)
    kwargs["rng"] = _generator(rng, seed)
    clamp = kwargs.get("clamp")
    if clamp is None:
        clamp = {}
    if not isinstance(clamp, Mapping):
        raise TypeError(
            "mean_dynamics supports a single clamp mapping applied at every "
            "step, not a per-step schedule of clamps"
        )
    if substrate is not None:
        clamp = _coerce_clamp_for_substrate(substrate, clamp)
        # Iterate over positional state indices using the underlying FactoredTPM
        # so custom integer state_space labels are not re-coerced.
        tpm = factored
    kwargs["clamp"] = clamp
    alphabets = factored.alphabet_sizes if factored is not None else _alphabet_sizes(tpm)
    free = tuple(a for i, a in enumerate(alphabets) if i not in clamp)
    initial_states = [insert_clamp(clamp, state) for state in utils.all_states(free)]
    data = np.array(
        [
            [
                simulate(tpm, initial_state=initial_state, **kwargs)
                for initial_state in initial_states
            ]
            for _ in range(repetitions)
        ]
    )
    return data.mean(axis=(0, 1))


def _generator(rng: np.random.Generator | None, seed: int | None) -> np.random.Generator:
    """The generator to draw from: ``rng``, or a new one seeded with ``seed``."""
    if rng is not None and seed is not None:
        raise TypeError("give at most one of rng and seed")
    return rng if rng is not None else np.random.default_rng(seed)


def simulate(
    tpm: ArrayLike | Any,
    initial_state: Iterable[Any] | None = None,
    timesteps: int | None = 100,
    clamp: Iterable[Mapping] | Mapping | None = None,
    *,
    rng: np.random.Generator | None = None,
    seed: int | None = None,
):
    """Return a simulated timeseries of system states.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM, pandas.DataFrame or numpy.ndarray
        A substrate, its factored TPM, a state-by-state DataFrame (rows
        indexed by state tuples), a state-by-node multidimensional binary
        TPM, or an explicit-alphabet TPM of shape
        ``(*alphabet_sizes, n_units, max_alphabet)`` (as
        produced by :meth:`~pyphi.substrate.Substrate.joint_tpm`).
    initial_state : Iterable[int], optional
        The starting state: a tuple, a list, or a one-dimensional array. If
        None, each unit is drawn uniformly from its own alphabet.
    timesteps : int, optional
        Number of states to return when ``clamp`` is a single mapping or
        None. The initial state is the first of them, so ``timesteps - 1``
        transitions are sampled, and ``timesteps=0`` returns an empty list.
        Not used when ``clamp`` is a per-step schedule.
    clamp : Mapping or Iterable[Mapping], optional
        Units held fixed to a given value: either one mapping applied at
        every step, or any iterable (a list, a generator, an iterator) with
        one mapping per returned state. The first clamp is applied to the
        initial state, and each later one to the state sampled from the
        state before it. A per-step schedule determines the length of the
        trajectory: one state is returned per clamp, an empty schedule
        returns an empty list, and an unbounded iterator does not terminate.
    rng : numpy.random.Generator, optional
        Generator to draw from.
    seed : int, optional
        Seed for a new generator. Give at most one of ``rng`` and ``seed``;
        if both are None, the trajectory is not reproducible.

    Returns
    -------
    list[tuple[int, ...]]
        The trajectory of states, starting with the (clamped) initial state.
        With a substrate, the positional tuples can be passed directly to
        ``analyze_trajectory``, including when state labels are integers.

    Raises
    ------
    TypeError
        If both ``rng`` and ``seed`` are given.
    ValueError
        If ``initial_state`` does not have one entry per unit, if
        ``timesteps`` is negative, if ``timesteps`` is None while ``clamp``
        is a single mapping or None, or if a row of the TPM is not a
        non-negative, finite distribution with a positive total.

    Notes
    -----
    A next-state distribution whose total differs from 1 is sampled in
    proportion to its entries, so a state with probability 0 is never
    entered.
    """
    rng = _generator(rng, seed)

    substrate, factored = _unwrap_factored(tpm)
    if factored is not None:
        N = factored.n_nodes
        alphabets = factored.alphabet_sizes
        step = _factored_stepper(factored, rng)
        if initial_state is None:
            initial_state = tuple(int(rng.integers(a)) for a in alphabets)
        elif substrate is not None:
            from .substrate import _coerce_state_to_indices

            state_seq = _state_sequence(initial_state)
            if len(state_seq) != N:
                raise ValueError(
                    "initial_state must have length equal to the number of units"
                )
            initial_state = _coerce_state_to_indices(state_seq, substrate.state_space)
    elif _is_dataframe(tpm):
        df: Any = tpm
        N = len(df.index[0])
        step = _state_by_state_stepper(df, rng)
        if initial_state is None:
            # Sample from the TPM's own state labels so every unit is drawn
            # over its full alphabet, not just {0, 1}.
            labels = df.index
            initial_state = tuple(labels[int(rng.integers(len(labels)))])
    else:
        arr = np.asarray(tpm, dtype=float)
        layout = _explicit_alphabet_layout(arr)
        if layout is None:
            # Binary state-by-node multidimensional TPM.
            step = _state_by_node_stepper(arr, rng)
            N = number_of_units(arr)
            if initial_state is None:
                initial_state = tuple(rng.integers(low=0, high=2, size=N))
        else:
            N, alphabets = layout
            step = _explicit_alphabet_stepper(arr, alphabets, rng)
            if initial_state is None:
                # Draw each unit from its own alphabet.
                initial_state = tuple(int(rng.integers(a)) for a in alphabets)

    # A list or array would be read by NumPy as an advanced index selecting
    # whole rows, so states are always tuples of integers.
    initial_state = _as_state(initial_state)

    if len(initial_state) != N:
        raise ValueError("initial_state must have length equal to the number of units")

    if clamp is None:
        clamp = {}

    if isinstance(clamp, Mapping):
        if timesteps is None:
            raise ValueError(
                "timesteps=None requires an explicit iterable of per-step "
                "clamps; with a single clamp mapping, pass an integer "
                "number of timesteps"
            )
        if timesteps < 0:
            raise ValueError(f"timesteps must be non-negative; got {timesteps}")
        resolved_clamp = (
            _coerce_clamp_for_substrate(substrate, clamp)
            if substrate is not None
            else clamp
        )
        clamps: Iterable[Mapping] = repeat(resolved_clamp, timesteps)
    elif substrate is not None:
        clamps = (_coerce_clamp_for_substrate(substrate, c) for c in clamp)
    else:
        clamps = iter(clamp)

    state_type = _state_type(substrate)
    states: list[tuple[int, ...]] = []
    for current_clamp in clamps:
        state = step(states[-1]) if states else initial_state
        states.append(state_type(apply_clamp(current_clamp, state)))
    return states


def _as_state(state) -> tuple[int, ...]:
    """Return ``state`` as a tuple of Python integers."""
    return tuple(int(x) for x in state)


def _sampling_weights(probabilities: np.ndarray, description: str) -> np.ndarray:
    """Validate the last axis and rescale only rows at risk of overflow or underflow."""
    peak = probabilities.max(axis=-1, keepdims=True, initial=0.0)
    if np.any(probabilities < 0) or not np.all(np.isfinite(peak)) or np.any(peak <= 0):
        raise ValueError(
            f"every {description} must be a finite, non-negative vector "
            "with a positive total"
        )

    # Leave room to sum the row and multiply by a 53-bit uniform draw.
    # Normal inputs keep the exact same cumulative sums and draw sequence.
    limits = np.finfo(float)
    extreme = (peak < limits.tiny * 2**53) | (
        peak > limits.max / (2 * probabilities.shape[-1])
    )
    if not np.any(extreme):
        return probabilities
    with np.errstate(under="ignore"):
        return probabilities / np.where(extreme, peak, 1.0)


def _state_by_state_stepper(tpm, rng):
    """Build a one-step sampler for a state-by-state DataFrame.

    Precompute cumulative probabilities for each row. A binary search
    samples the full joint next state in ``O(log K)`` per step, preserving
    correlations between units at ``t+1``.

    The uniform draw is scaled by the row's total, so a row is sampled in
    proportion to its entries whatever its total (a row normalized in single
    precision, for example, has a total slightly different from 1). A draw
    that rounding places past the end of the cumulative row falls on the
    last column with positive probability, so a state with probability 0 is
    never returned.

    Raises
    ------
    ValueError
        If a row has a negative or non-finite entry, or a total of zero.
    """
    probabilities = _sampling_weights(
        np.asarray(tpm.to_numpy(), dtype=float), "row of a state-by-state TPM"
    )
    cumulative = probabilities.cumsum(axis=1)
    labels = list(tpm.columns)
    last_positive = (
        probabilities.shape[1] - 1 - np.argmax(probabilities[:, ::-1] > 0, axis=1)
    )
    rows = {
        label: (row, float(row[-1]), int(last))
        for label, row, last in zip(tpm.index, cumulative, last_positive, strict=True)
    }

    def step(state):
        row, total, last = rows[state]
        # The right insertion point skips zero-mass intervals. Exclude
        # the final positive column so it is the fallback on rounding.
        return labels[bisect_right(row, rng.random() * total, 0, last)]

    return step


def _explicit_alphabet_layout(tpm):
    """Detect the explicit-alphabet TPM layout.

    Returns ``(n_units, alphabet_sizes)`` if ``tpm`` has the explicit-alphabet
    shape ``(*alphabet_sizes, n_units, max_alphabet)`` (as produced by
    :meth:`~pyphi.substrate.Substrate.joint_tpm`), and ``None`` otherwise.
    """
    shape = tpm.shape
    if tpm.ndim >= 3:
        n = int(shape[-2])
        if (
            tpm.ndim == n + 2
            and all(s >= 2 for s in shape[:n])
            and shape[-1] == max(shape[:n])
        ):
            return n, tuple(int(s) for s in shape[:n])
    return None


def _alphabet_sizes(tpm):
    """Per-unit alphabet sizes for either accepted ndarray TPM form."""
    layout = _explicit_alphabet_layout(tpm)
    if layout is not None:
        return layout[1]
    return (2,) * number_of_units(tpm)


def _explicit_alphabet_stepper(tpm, alphabet_sizes, rng):
    """Build a one-step sampler for an explicit-alphabet TPM.

    Samples each unit independently from its own next-state distribution
    (slots ``[:alphabet_sizes[i]]`` of the trailing axis, ignoring padding).
    Each distribution is sampled in proportion to its entries.

    Raises
    ------
    ValueError
        If a unit's next-state distribution has a negative or non-finite
        entry, or a total of zero.
    """
    weights = tpm
    for i, a in enumerate(alphabet_sizes):
        rows = tpm[..., i, :a]
        checked = _sampling_weights(
            rows, "next-state distribution of an explicit-alphabet TPM"
        )
        if checked is not rows:
            if weights is tpm:
                weights = tpm.copy()
            weights[..., i, :a] = checked

    def step(state):
        return _sample_row(weights[tuple(state)], alphabet_sizes, rng)

    return step


def _state_by_node_stepper(tpm, rng):
    """Build a one-step sampler for a multidimensional state-by-node TPM.

    Samples each unit independently from its own ``P(on | state)`` — exact for
    the conditionally-independent TPMs IIT uses, and ``O(N)`` vectorized numpy
    per step.
    """

    def step(state):
        probabilities = tpm[tuple(state)]
        on = probabilities > rng.random(len(probabilities))
        return tuple(on.astype(int).tolist())

    return step


def most_probable_next_state(tpm, state):
    """Return the deterministic most-probable next state.

    Deterministic counterpart of the sampled step: each unit takes its
    most-probable next value (for binary state-by-node TPMs, ON iff
    P(ON) > 0.5; for explicit-alphabet / factored TPMs or a :class:`Substrate`,
    the argmax over the unit's own alphabet). ``state`` may be a tuple, a list,
    or a one-dimensional array (and accepts state labels for a ``Substrate``).
    """
    substrate, _ = _unwrap_factored(tpm)
    if substrate is not None:
        from .substrate import _coerce_state_to_indices

        state = _coerce_state_to_indices(_state_sequence(state), substrate.state_space)
    next_state = _deterministic_stepper(tpm)(state)
    return _state_type(substrate)(next_state)


def settle(tpm, initial_state, *, clamp=None, max_steps=None):
    """Iterate the most-probable-transition map to a fixed point.

    Deterministic complement to :func:`simulate`: each step takes the
    most-probable next state (each unit ON iff its ON-probability exceeds 0.5)
    instead of sampling.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM, or np.ndarray
        A :class:`~pyphi.substrate.Substrate`, a
        :class:`~pyphi.core.tpm.factored.FactoredTPM`, a state-by-node
        multidimensional TPM (binary), or an explicit-alphabet TPM of shape
        ``(*alphabet_sizes, n_units, max_alphabet)``.
    initial_state : tuple[int, ...]
        The starting state (accepts state labels when ``tpm`` is a ``Substrate``).
    clamp : Mapping or None, optional
        Units held fixed to a given value every step. Accepts unit labels and
        state labels when ``tpm`` is a ``Substrate``.
    max_steps : int or None, optional
        Optional cap on the number of steps; raises if exceeded.

    Returns
    -------
    list[tuple[int, ...]]
        The trajectory of states ending at the fixed point. The fixed point is
        the last element and the settling time is ``len(result) - 1``.

    Raises
    ------
    ~pyphi.exceptions.NonConvergenceError
        If the map enters a limit cycle, or does not settle within
        ``max_steps``.
    """
    if clamp is None:
        clamp = {}
    substrate, _ = _unwrap_factored(tpm)
    n_units = number_of_units(tpm)
    start = _state_sequence(initial_state)
    if len(start) != n_units:
        raise ValueError("initial_state must have length equal to the number of units")
    if substrate is not None:
        from .substrate import _coerce_state_to_indices

        start = _coerce_state_to_indices(start, substrate.state_space)
        clamp = _coerce_clamp_for_substrate(substrate, clamp)
    step = _deterministic_stepper(tpm)
    state_type = _state_type(substrate)
    state = state_type(apply_clamp(clamp, start))
    trajectory = [state]
    seen = {state}
    while True:
        nxt = state_type(apply_clamp(clamp, step(state)))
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


# TODO: move to tpm module
def number_of_units(tpm: ArrayLike | Any):
    """Number of units of a Substrate, FactoredTPM, or ndarray TPM."""
    _, factored = _unwrap_factored(tpm)
    if factored is not None:
        return factored.n_nodes
    arr = np.asarray(tpm)
    layout = _explicit_alphabet_layout(arr)
    if layout is not None:
        return layout[0]
    return arr.shape[-1]


def apply_clamp(clamp, state):
    if not clamp:
        return state
    state = list(state)
    for index, unit_state in clamp.items():
        state[index] = unit_state
    return tuple(state)


def insert_clamp(clamp, state):
    if not clamp:
        return state
    state = list(state)
    for index, unit_state in sorted(clamp.items()):
        state.insert(index, unit_state)
    return tuple(state)
