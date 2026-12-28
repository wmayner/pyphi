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
import math
import os
import sys
from bisect import bisect_right
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from itertools import repeat
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import utils
from ._progress import tqdm
from ._units import as_integer
from ._workflow import materialize_state
from ._workflow import run_batch
from .conf import config
from .conf import fallback
from .conf._helpers import check_parallel_flag
from .conf._helpers import check_progress_flag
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
    return materialize_state(state)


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
    """Sample one next state per unit from ``(n_units, max_alphabet)`` rows.

    Consumes one ``rng.random()`` draw per unit in unit order without
    allocating per-unit cumulative arrays. Rounding past the cumulative total
    always falls back to the last state with positive probability so zero-mass
    states are never entered.
    """
    nxt: list[int] = []
    for i, a in enumerate(alphabet_sizes):
        if a == 2:
            p0 = float(dists[i, 0])
            p1 = float(dists[i, 1])
            u = rng.random() * (p0 + p1)
            if u < p0:
                nxt.append(0)
            elif p1 > 0.0:
                nxt.append(1)
            else:
                nxt.append(0)
            continue
        row = dists[i]
        total = 0.0
        last_pos = 0
        for k in range(a):
            w = float(row[k])
            total += w
            if w > 0.0:
                last_pos = k
        target = rng.random() * total
        acc = 0.0
        chosen = last_pos
        for k in range(last_pos):
            acc += float(row[k])
            if target < acc:
                chosen = k
                break
        nxt.append(chosen)
    return tuple(nxt)


def _factored_stepper(factored_tpm: Any, rng):
    """Build a one-step O(N + E) sampler directly over a ``FactoredTPM``.

    Precomputes per-unit flat buffer offsets and parent strides once so each
    step reads directly from Python floats without per-step NumPy allocation
    or bounds-check overhead, while consuming the exact same ``rng.random()``
    draws in unit order as :func:`_explicit_alphabet_stepper`.
    """
    _, parent_index, strides, offsets, _, _ = factored_tpm._row_lookup()
    flat: list[float] = factored_tpm._flat.tolist()
    alphabets = factored_tpm.alphabet_sizes
    units_spec: list[tuple[int, int, tuple[tuple[int, int], ...]]] = []
    for i, a in enumerate(alphabets):
        p_strides = tuple(
            (int(parent_index[i, d]), int(strides[i, d]))
            for d in range(len(factored_tpm._parents[i]))
        )
        units_spec.append((a, int(offsets[i]), p_strides))
    rand = rng.random

    if all(a == 2 for a in alphabets):
        binary_spec = [(off, ps) for _, off, ps in units_spec]

        def step_binary(state):
            nxt: list[int] = []
            append = nxt.append
            for off, p_strides in binary_spec:
                idx = off
                for p, s in p_strides:
                    idx += state[p] * s
                p0 = flat[idx]
                p1 = flat[idx + 1]
                u = rand() * (p0 + p1)
                if u < p0:
                    append(0)
                elif p1 > 0.0:
                    append(1)
                else:
                    append(0)
            return tuple(nxt)

        return step_binary

    def step_general(state):
        nxt: list[int] = []
        append = nxt.append
        for a, off, p_strides in units_spec:
            idx = off
            for p, s in p_strides:
                idx += state[p] * s
            if a == 2:
                p0 = flat[idx]
                p1 = flat[idx + 1]
                u = rand() * (p0 + p1)
                if u < p0:
                    append(0)
                elif p1 > 0.0:
                    append(1)
                else:
                    append(0)
                continue
            total = 0.0
            last_pos = 0
            for k in range(a):
                w = flat[idx + k]
                total += w
                if w > 0.0:
                    last_pos = k
            target = rand() * total
            acc = 0.0
            chosen = last_pos
            for k in range(last_pos):
                acc += flat[idx + k]
                if target < acc:
                    chosen = k
                    break
            append(chosen)
        return tuple(nxt)

    return step_general


def _as_array_tpm(tpm: Any) -> np.ndarray:
    """Return an ndarray TPM, reshaping a 2-D state-by-unit TPM.

    A binary state-by-unit TPM may be given in its 2-D form of shape
    ``(2**n_units, n_units)``, as accepted by :class:`~pyphi.substrate.Substrate`.
    The steppers index multidimensional state-by-unit TPMs by state tuple, so
    the 2-D form is reshaped to ``(2,) * n_units + (n_units,)``.
    """
    arr = np.asarray(tpm, dtype=float)
    if arr.ndim == 2:
        from . import convert

        rows, n_units = arr.shape
        if n_units == 0 or rows.bit_count() != 1 or rows.bit_length() != n_units + 1:
            raise ValueError(
                "a 2-D state-by-unit TPM must have shape (2**n_units, n_units); "
                f"got shape {arr.shape}"
            )
        arr = convert.to_multidimensional(arr)
    return arr


def _deterministic_stepper(tpm: Any):
    """Build a reusable deterministic most-probable-next-state stepper."""
    _, factored = _unwrap_factored(tpm)
    if factored is not None:
        alphabets = factored.alphabet_sizes

        def step_factored(state):
            dists = factored.row(state)
            return tuple(int(np.argmax(dists[i, :a])) for i, a in enumerate(alphabets))

        return step_factored

    arr = _as_array_tpm(tpm)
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


def _build_array_or_factored_stepper(tpm: Any, rng: np.random.Generator):
    """Build a reusable one-step sampler for a FactoredTPM or ndarray TPM."""
    _, factored = _unwrap_factored(tpm)
    if factored is not None:
        return _factored_stepper(factored, rng)
    arr = _as_array_tpm(tpm)
    layout = _explicit_alphabet_layout(arr)
    if layout is None:
        return _state_by_unit_stepper(arr, rng)
    _, alphabets = layout
    return _explicit_alphabet_stepper(arr, alphabets, rng)


def _accumulate_repetition(
    step,
    initial_states: Sequence[tuple[int, ...]],
    timesteps: int,
    clamp: Mapping[int, int],
    n_units: int,
) -> np.ndarray:
    """Run one repetition over all ``initial_states`` and return summed states."""
    acc = np.zeros((timesteps, n_units), dtype=np.float64)
    for initial_state in initial_states:
        state = apply_clamp(clamp, initial_state)
        acc[0] += state
        for t in range(1, timesteps):
            state = apply_clamp(clamp, step(state))
            acc[t] += state
    return acc


def _mean_dynamics_worker(
    rep_seed: np.random.SeedSequence,
    *,
    tpm: Any,
    initial_states: tuple[tuple[int, ...], ...],
    timesteps: int,
    clamp: dict[int, int],
    n_units: int,
) -> np.ndarray:
    """Simulate one repetition of :func:`mean_dynamics` and return the summed states."""
    rng = np.random.default_rng(rep_seed)
    step = _build_array_or_factored_stepper(tpm, rng)
    return _accumulate_repetition(step, initial_states, timesteps, clamp, n_units)


def mean_dynamics(
    tpm: ArrayLike | Any,
    repetitions: int = 100,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    parallel: bool | None = None,
    progress: bool | None = None,
    **kwargs,
):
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
    **kwargs
        ``timesteps``, the number of time steps including time 0 (100 by default),
        and ``clamp``, a mapping of units to hold in a fixed state, both as in
        :func:`simulate`. The clamp cannot change over time.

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
        If ``tpm`` is a DataFrame, ``clamp`` is not a single mapping, both ``rng``
        and ``seed`` are given, or ``initial_state`` is given.
    ValueError
        If ``repetitions`` is less than 1, ``timesteps`` is negative, ``rng`` is
        given with ``parallel=True``, or the transition probabilities are not valid.
    """
    if _is_dataframe(tpm):
        raise TypeError(
            "mean_dynamics does not support the state-by-state DataFrame form; "
            "pass a Substrate, FactoredTPM, or state-by-unit / explicit-alphabet array"
        )
    if rng is not None and seed is not None:
        raise TypeError("give at most one of rng and seed")
    repetitions = as_integer("repetitions", repetitions, minimum=1)
    parallel_flag = check_parallel_flag(parallel)
    progress_flag = check_progress_flag(progress)
    if "initial_state" in kwargs:
        raise TypeError(
            "mean_dynamics enumerates all unclamped initial states; do not pass "
            "initial_state"
        )
    unknown = set(kwargs) - {"timesteps", "clamp"}
    if unknown:
        name = sorted(unknown)[0]
        raise TypeError(f"mean_dynamics() got an unexpected keyword argument {name!r}")
    if parallel_flag is True and rng is not None:
        raise ValueError(
            "mean_dynamics(..., parallel=True) requires seed= (or neither), "
            "not a shared rng Generator"
        )

    timesteps_raw = kwargs.get("timesteps", 100)
    if timesteps_raw is None:
        raise ValueError("timesteps must be a non-negative integer, not None")
    timesteps = as_integer("timesteps", timesteps_raw, minimum=0)

    clamp = kwargs.get("clamp")
    if clamp is None:
        clamp = {}
    if not isinstance(clamp, Mapping):
        raise TypeError(
            "mean_dynamics supports a single clamp mapping applied at every "
            "step, not a per-step schedule of clamps"
        )

    substrate, factored = _unwrap_factored(tpm)
    if substrate is not None:
        clamp_dict = _coerce_clamp_for_substrate(substrate, clamp)
        # Iterate over positional state indices using the underlying FactoredTPM
        # so custom integer state_space labels are not re-coerced.
        tpm_model: Any = factored
    elif factored is not None:
        clamp_dict = dict(clamp)
        tpm_model = factored
    else:
        clamp_dict = dict(clamp)
        tpm_model = _as_array_tpm(tpm)

    alphabets = (
        factored.alphabet_sizes if factored is not None else _alphabet_sizes(tpm_model)
    )
    n_units = len(alphabets)
    if timesteps == 0:
        # Still validate TPM entries eagerly even when returning an empty array.
        _build_array_or_factored_stepper(tpm_model, np.random.default_rng(0))
        return np.empty((0, n_units), dtype=np.float64)

    free = tuple(a for i, a in enumerate(alphabets) if i not in clamp_dict)
    initial_states = tuple(
        insert_clamp(clamp_dict, state) for state in utils.all_states(free)
    )
    n_trajectories = repetitions * len(initial_states)

    if rng is not None:
        show_progress = fallback(progress_flag, config.infrastructure.progress_bars)
        step = _build_array_or_factored_stepper(tpm_model, rng)
        total = np.zeros((timesteps, n_units), dtype=np.float64)
        rep_iter: Iterable[int] = (
            tqdm(range(repetitions), desc="Simulating mean dynamics")
            if show_progress
            else range(repetitions)
        )
        for _ in rep_iter:
            total += _accumulate_repetition(
                step, initial_states, timesteps, clamp_dict, n_units
            )
        return total / n_trajectories

    # Validate TPM once before dispatching to workers.
    _build_array_or_factored_stepper(tpm_model, np.random.default_rng(0))
    rep_seeds = np.random.SeedSequence(seed).spawn(repetitions)
    worker = functools.partial(
        _mean_dynamics_worker,
        tpm=tpm_model,
        initial_states=initial_states,
        timesteps=timesteps,
        clamp=clamp_dict,
        n_units=n_units,
    )
    n_workers = max(1, os.cpu_count() or 1)
    chunksize = max(1, math.ceil(repetitions / (n_workers * 4)))
    totals = run_batch(
        worker,
        rep_seeds,
        parallel=parallel_flag,
        progress=progress_flag,
        desc="Simulating mean dynamics",
        chunksize=chunksize,
    )
    total = np.zeros((timesteps, n_units), dtype=np.float64)
    for part in totals:
        total += part
    return total / n_trajectories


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
    """Simulate a trajectory and return the state at each time step.

    At each step, the next state of every unit is drawn at random given the current
    state of all the units, independently of the other units' next states.

    Parameters
    ----------
    tpm : Substrate, FactoredTPM, array_like or pandas.DataFrame
        The dynamics to simulate. This is a :class:`~pyphi.substrate.Substrate` or
        its transition probabilities, as one of:

        - a :class:`~pyphi.core.tpm.factored.FactoredTPM`;
        - for binary units, an array of the probability that each unit is ON next.
          Its shape is ``(2, ..., 2, n)``, indexed by the current state and the
          unit, or ``(2**n, n)``, with one row per current state and the first unit
          changing fastest from row to row;
        - for units with any number of states, an array of the probability of each
          next state of each unit. Its shape is
          ``(*alphabet_sizes, n, max(alphabet_sizes))``, indexed by the current
          state, the unit and its next state, as in
          :meth:`Substrate.joint_tpm <pyphi.substrate.Substrate.joint_tpm>`;
        - a DataFrame of the probability of each next state (columns) given each
          current state (rows), both labeled by state tuples. Here the units' next
          states are drawn together, so they can be correlated.
    initial_state : sequence, optional
        The state at time 0, with one entry per unit. With a substrate, the entries
        are state labels, as in :class:`~pyphi.system.System`. Otherwise they are
        state indices. By default, each unit's state is drawn uniformly at random;
        for a DataFrame, one of its rows is.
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
        If ``initial_state`` does not have one entry per unit, ``timesteps`` is
        negative, or the transition probabilities are not valid.

    Notes
    -----
    Probabilities of next states that do not add up to exactly 1 are used as
    relative weights.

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
    rng = _generator(rng, seed)

    substrate, factored = _unwrap_factored(tpm)
    if factored is not None:
        N = factored.n_units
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
        else:
            state_seq = _as_state(_state_sequence(initial_state))
            if len(state_seq) != N:
                raise ValueError(
                    "initial_state must have length equal to the number of units"
                )
            for idx, (val, size) in enumerate(zip(state_seq, alphabets, strict=True)):
                if not 0 <= val < size:
                    raise ValueError(
                        f"state {state_seq} has an entry outside its unit's "
                        f"alphabet at unit {idx}; the alphabet sizes are {alphabets}"
                    )
            initial_state = state_seq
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
        arr = _as_array_tpm(tpm)
        layout = _explicit_alphabet_layout(arr)
        if layout is None:
            # Binary state-by-unit multidimensional TPM.
            step = _state_by_unit_stepper(arr, rng)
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
        timesteps = as_integer("timesteps", timesteps, minimum=0)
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


def _state_by_unit_stepper(tpm, rng):
    """Build a one-step sampler for a multidimensional state-by-unit TPM.

    Each unit turns ON with its own probability given the state, independently of
    the others.

    Raises
    ------
    ValueError
        If any entry is non-finite or outside ``[0, 1]``.
    """
    if not np.all(np.isfinite(tpm)) or np.any((tpm < 0.0) | (tpm > 1.0)):
        raise ValueError(
            "every entry of a state-by-unit TPM must be a finite probability in [0, 1]"
        )

    def step(state):
        probabilities = tpm[tuple(state)]
        on = probabilities > rng.random(len(probabilities))
        return tuple(on.astype(int).tolist())

    return step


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
        If ``state`` does not have one entry per unit.
    """
    if _is_dataframe(tpm):
        raise TypeError(
            "most_probable_next_state does not support the state-by-state DataFrame "
            "form; pass a Substrate, FactoredTPM, or state-by-unit / explicit-alphabet "
            "array"
        )
    substrate, _ = _unwrap_factored(tpm)
    n_units = number_of_units(tpm)
    state_seq = _state_sequence(state)
    if len(state_seq) != n_units:
        raise ValueError("state must have length equal to the number of units")
    if substrate is not None:
        from .substrate import _coerce_state_to_indices

        state_seq = _coerce_state_to_indices(state_seq, substrate.state_space)
    next_state = _deterministic_stepper(tpm)(state_seq)
    return _state_type(substrate)(next_state)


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
        If ``initial_state`` does not have one entry per unit, or ``max_steps`` is
        negative.

    Examples
    --------
    >>> from pyphi import dynamics, examples
    >>> substrate = examples.basic_substrate()
    >>> dynamics.settle(substrate, (0, 1, 0), clamp={"C": 0})
    [(0, 1, 0), (1, 0, 0), (0, 0, 0)]
    """
    if _is_dataframe(tpm):
        raise TypeError(
            "settle does not support the state-by-state DataFrame form; "
            "pass a Substrate, FactoredTPM, or state-by-unit / explicit-alphabet array"
        )
    if max_steps is not None:
        max_steps = as_integer("max_steps", max_steps, minimum=0)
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
    _, factored = _unwrap_factored(tpm)
    if factored is not None:
        return factored.n_units
    arr = np.asarray(tpm)
    layout = _explicit_alphabet_layout(arr)
    if layout is not None:
        return layout[0]
    return arr.shape[-1]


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
