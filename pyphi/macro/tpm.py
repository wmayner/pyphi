"""The four-step macro TPM construction (Marshall et al. 2026, Eqs. 26-40).

Step 1 discounts micro connections extrinsic to the macro unit being
updated (Eqs. 26-30). Step 2 chains the modified probabilities into
micro-update sequences (Eq. 31). Step 3 causally marginalizes the
background, conditioning on the current micro state for effects (Eq. 33)
and Bayesian-weighting the pre-window background state for causes
(Eq. 34). Step 4 compresses sequences into macro states via the mapping
preimages and the sequence-proportion weights ``r(u^S, s)``
(Eqs. 35-40). Steps 2 and 4 are fused: sequence probabilities are
accumulated per chaining step into per-update state classes of the
unit's micro constituents, never materializing the full sequence tensor.
Steps 1-2 read neither the unit's mapping nor the micro history, so
their intermediates are cached per substrate content fingerprint,
keyed on the unit's footprint, micro grain, and apportionment
structure; units differing only in their mapping reuse the cached
prefix.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import exceptions
from pyphi import utils
from pyphi import validate
from pyphi.cache.content import ContentCache
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.labels import _is_sequence
from pyphi.macro.units import MacroUnit
from pyphi.macro.units import _mixed_radix_digits

if TYPE_CHECKING:
    from pyphi.substrate import Substrate


def _system_micro_indices(units) -> tuple[int, ...]:
    """``U^S``: the sorted union of the units' micro constituents."""
    out: set[int] = set()
    for unit in units:
        out |= set(unit.micro_constituents)
    return tuple(sorted(out))


def _patron_units(units) -> dict[int, int]:
    """Map each apportioned background index to its patron unit's index."""
    out: dict[int, int] = {}
    for k, unit in enumerate(units):
        for w in unit.background_apportionment:
            out[w] = k
    return out


_CONSTRUCTION_CACHE = ContentCache("macro.construction")


def _apportionment_key(units) -> tuple:
    """The patron structure Step 1 reads (Eq. 29), as a canonical key.

    For each apportioned background index, its patron unit's keep-set
    (the patron's micro constituents plus its apportionment), sorted by
    background index. Empty when no unit is apportioned — Step 1 then
    depends only on the substrate and the updating unit's footprint.
    """
    key = []
    for unit in units:
        if unit.background_apportionment:
            keep = tuple(
                sorted(set(unit.micro_constituents) | set(unit.background_apportionment))
            )
            key.extend((w, keep) for w in unit.background_apportionment)
    return tuple(sorted(key))


def _sequence_distributions_of(substrate, units, j, patron) -> np.ndarray:
    """Steps 1-2 for updating unit ``j`` (Eqs. 26-31, 35-36), cached.

    These intermediates do not read the unit's mapping or the micro
    history: Step 1 depends on the substrate TPM, the unit's footprint,
    and the patron structure; Step 2 adds only the micro grain. They are
    cached per substrate content fingerprint under
    ``(footprint, micro_grain, apportionment key)`` — the discounted
    transition matrix separately under ``(footprint, apportionment key)``
    so different grains share it — and reused by every unit variant with
    the same key. Entries are evicted when the last live substrate
    carrying the fingerprint is garbage-collected. Cached arrays are
    immutable. Disabled (no reads or writes) when
    ``config.infrastructure.cache_macro_construction`` is off.
    """
    from pyphi.conf import config as _config

    unit = units[j]
    factored = substrate.factored_tpm

    def compute_transition():
        return utils.np_immutable(
            _full_transition_matrix(
                _discounted_on_probabilities(factored, units, j, patron)
            )
        )

    if not _config.infrastructure.cache_macro_construction:
        return _unit_sequence_distributions(compute_transition(), unit)

    fingerprint = substrate._fingerprint
    app_key = _apportionment_key(units)
    _CONSTRUCTION_CACHE.observe(substrate, fingerprint)

    def compute_sequence():
        transition = _CONSTRUCTION_CACHE.get_or_compute(
            fingerprint,
            ("transition", unit.micro_constituents, app_key),
            compute_transition,
        )
        return utils.np_immutable(_unit_sequence_distributions(transition, unit))

    return _CONSTRUCTION_CACHE.get_or_compute(
        fingerprint,
        ("sequence", unit.micro_constituents, unit.micro_grain, app_key),
        compute_sequence,
    )


def _discounted_on_probabilities(
    factored: FactoredTPM,
    units: tuple[MacroUnit, ...],
    j: int,
    patron: dict[int, int] | None = None,
) -> np.ndarray:
    """Step 1 (Eqs. 26-30): modified ON probabilities for updating unit ``j``.

    ``patron`` is the ``_patron_units(units)`` map; it depends only on
    ``units`` (not ``j``), so a caller updating every unit may build it once
    and pass it in. If ``None``, it is computed here.

    Returns
    -------
    np.ndarray
        ``(2**n, n)`` — for each universe state (little-endian row
        index) and micro unit, the modified probability that the unit is
        ON at the next micro update.
    """
    n = factored.n_nodes
    constituents = set(units[j].micro_constituents)
    if patron is None:
        patron = _patron_units(units)
    columns = []
    for i in range(n):
        # Broadcast to the full universe grid: a size-1 (non-input) axis is
        # constant in that input, and the flatten below requires 2**n rows.
        p_on = np.broadcast_to(factored.factor(i)[..., 1], factored.alphabet_sizes)
        if i in constituents:
            out = p_on  # Eq. 27: connections among U^J kept intact
        elif i in patron:
            k = patron[i]
            keep = set(units[k].micro_constituents) | set(
                units[k].background_apportionment
            )
            axes = tuple(a for a in range(n) if a not in keep)
            if axes:
                out = np.broadcast_to(p_on.mean(axis=axes, keepdims=True), p_on.shape)
            else:
                out = p_on  # Eq. 29 with nothing to noise
        else:
            # Eq. 28: other system units and unapportioned background
            out = np.full(p_on.shape, p_on.mean())
        columns.append(np.asarray(out).reshape(-1, order="F"))
    return np.stack(columns, axis=1)


def _full_transition_matrix(on_probabilities: np.ndarray) -> np.ndarray:
    """Row-stochastic ``(2**n, 2**n)`` matrix from ON probabilities (Eq. 30).

    Rows and columns are little-endian universe state indices.
    """
    num_states, n = on_probabilities.shape
    transition = np.ones((num_states, num_states))
    column_bits = np.arange(num_states)
    for i in range(n):
        bit = (column_bits >> i) & 1
        p = on_probabilities[:, i][:, np.newaxis]
        transition *= np.where(bit[np.newaxis, :] == 1, p, 1.0 - p)
    return transition


def _unit_sequence_distributions(transition: np.ndarray, unit: MacroUnit) -> np.ndarray:
    """Steps 2+4a fused (Eqs. 31, 35-36).

    Chains ``tau_J`` micro updates of the discounted transition matrix,
    accumulating probability into per-update state classes of ``U^J``.
    With the pinned digit convention, a sequence-class index is directly
    an index into ``unit.micro_mapping``.

    Returns
    -------
    np.ndarray
        ``(2**n, 2**(m * tau_J))`` — for each starting universe state,
        the probability of each ``U^J`` state-sequence.

    Notes
    -----
    A sequence-class index is a number in base ``2**m`` whose ``k``-th
    digit, least significant first, is the ``U^J`` state class after
    micro update ``k + 1``.

    The chain carries, for each starting state, the joint probability of
    the classes of the updates already left behind and the universe state
    after the latest update. The class of the latest update is a function
    of that universe state, so it becomes a digit only when the chain
    advances past it: the states of each class are advanced together, by
    one matrix product per class. The final update is folded straight
    into classes through the ``(2**n, 2**m)`` matrix of class
    probabilities, so its universe state never joins the sequence axis.
    The largest intermediate therefore has ``2**n · 2**(m·(tau_J − 2)) ·
    2**n`` entries when ``tau_J >= 3``; for ``tau_J <= 2`` the working
    arrays are the columns of the transition matrix for one class at a
    time, ``2**n · 2**(n − m)`` entries.
    """
    num_states = transition.shape[0]
    num_classes = 2 ** len(unit.micro_constituents)
    idx = np.arange(num_states)
    state_class = np.zeros(num_states, dtype=np.int64)
    for k, u in enumerate(unit.micro_constituents):
        state_class |= ((idx >> u) & 1) << k
    # The universe states of each class; every class has the same number.
    members = np.argsort(state_class, kind="stable").reshape(num_classes, -1)
    # P(class of the next update | universe state).
    class_transition = np.stack(
        [transition[:, states].sum(axis=1) for states in members], axis=1
    )
    tau = unit.micro_grain
    if tau == 1:
        return class_transition
    # chain[x, s, u]: P(classes of updates 1..t-1 = s, state after update t
    # = u | start x). At t = 1 the sequence axis holds the empty prefix.
    chain = transition[:, np.newaxis, :]
    for _ in range(tau - 2):
        num_prefixes = chain.shape[1]
        flat = chain.reshape(num_states * num_prefixes, num_states)
        # Axes (start, class of update t, earlier classes, state after t + 1):
        # the new digit is the most significant so far.
        advanced = np.empty((num_states, num_classes, num_prefixes, num_states))
        for a in range(num_classes):
            advanced[:, a] = (flat[:, members[a]] @ transition[members[a]]).reshape(
                num_states, num_prefixes, num_states
            )
        chain = advanced.reshape(num_states, num_classes * num_prefixes, num_states)
    num_prefixes = chain.shape[1]
    flat = chain.reshape(num_states * num_prefixes, num_states)
    # Axes (start, class of update tau, class of update tau - 1, earlier
    # classes): C order reads them as the digits, most significant first.
    out = np.empty((num_states, num_classes, num_classes, num_prefixes))
    for a in range(num_classes):
        block = (flat[:, members[a]] @ class_transition[members[a]]).reshape(
            num_states, num_prefixes, num_classes
        )
        out[:, :, a, :] = block.transpose(0, 2, 1)
    return out.reshape(num_states, -1)


def _unit_macro_probabilities(sequence_dist: np.ndarray, unit: MacroUnit) -> np.ndarray:
    """Eq. 35: probability of each macro state of ``J`` per starting state.

    Compresses the ``U^J`` sequence-class distribution through the
    unit's composed truth table ``g_J``.

    Returns
    -------
    np.ndarray
        ``(2**n, 2)``.
    """
    table = np.asarray(unit.micro_mapping)
    return np.stack(
        [
            sequence_dist[:, table == 0].sum(axis=1),
            sequence_dist[:, table == 1].sum(axis=1),
        ],
        axis=1,
    )


def _unit_final_state_proportions(unit: MacroUnit, j: int) -> np.ndarray:
    """Per-unit factor of ``r(u^S, s)`` (Eqs. 37-39).

    The proportion of ``g_J``-preimage sequences for macro state ``j``
    that end in each final ``U^J`` state. Counting is uniform over
    sequences (Eq. 38), not probability-weighted.
    """
    m = len(unit.micro_constituents)
    tau = unit.micro_grain
    table = np.asarray(unit.micro_mapping)
    idx = np.arange(len(table))
    final_state = idx >> (m * (tau - 1))
    counts = np.array(
        [np.sum((table == j) & (final_state == f)) for f in range(2**m)],
        dtype=np.float64,
    )
    return counts / counts.sum()


def _state_weights(units, system_indices, macro_state) -> np.ndarray:
    """``r(u^S, s)`` over system micro states (Eqs. 37-39).

    Factorizes as the product of per-unit final-state proportions
    because the ``U^J`` are disjoint (Eq. 19) and exactly cover ``U^S``
    (Eq. 23).
    """
    num_system_states = 2 ** len(system_indices)
    position = {u: k for k, u in enumerate(system_indices)}
    idx = np.arange(num_system_states)
    weights = np.ones(num_system_states)
    for unit, j in zip(units, macro_state, strict=True):
        local = np.zeros(num_system_states, dtype=np.int64)
        for b, u in enumerate(unit.micro_constituents):
            local |= ((idx >> position[u]) & 1) << b
        weights *= _unit_final_state_proportions(unit, j)[local]
    return weights


def _background_weights_cause(
    factored: FactoredTPM, system_indices, earliest
) -> np.ndarray:
    """``q_c`` (Eq. 34): Bayes posterior over the pre-window background.

    The posterior over the background state one micro update before the
    earliest state of the current window, given that earliest universe
    state, with a uniform prior over the full prior state. Computed from
    the ORIGINAL (undiscounted) TPM.

    Returns
    -------
    np.ndarray
        ``(2**|W|,)`` over little-endian background states.
    """
    n = factored.n_nodes
    likelihood = np.ones((2,) * n)
    for i in range(n):
        likelihood = likelihood * factored.factor(i)[..., earliest[i]]
    total = likelihood.sum()
    if total <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(tuple(earliest))
    system_axes = tuple(sorted(system_indices))
    if system_axes:
        posterior = likelihood.sum(axis=system_axes)
    else:
        posterior = likelihood
    return (posterior / total).reshape(-1, order="F")


def _background_weights_effect(background_indices, current_state) -> np.ndarray:
    """``q_e`` (Eq. 33): delta on the current background micro state."""
    weights = np.zeros(2 ** len(background_indices))
    index = 0
    for k, i in enumerate(background_indices):
        index |= current_state[i] << k
    weights[index] = 1.0
    return weights


def _initial_distribution_indices(n: int, system_indices):
    """Precompute the (loop-invariant) index vectors for the initial
    universe-state distributions.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``(system_part, background_part, idx)`` mapping each universe
        state to its system and background sub-state indices.
    """
    background_indices = tuple(i for i in range(n) if i not in set(system_indices))
    idx = np.arange(2**n)
    system_part = np.zeros(2**n, dtype=np.int64)
    for k, i in enumerate(system_indices):
        system_part |= ((idx >> i) & 1) << k
    background_part = np.zeros(2**n, dtype=np.int64)
    for k, i in enumerate(background_indices):
        background_part |= ((idx >> i) & 1) << k
    return system_part, background_part, idx


def _initial_distributions(
    num_system_states: int,
    system_part: np.ndarray,
    background_part: np.ndarray,
    idx: np.ndarray,
    background_weights: np.ndarray,
) -> np.ndarray:
    """Initial universe-state distribution per system micro state.

    The index vectors (``system_part``, ``background_part``, ``idx``)
    depend only on ``(n, system_indices)`` and are precomputed once by
    :func:`_initial_distribution_indices`; only ``background_weights``
    varies per direction.

    Returns
    -------
    np.ndarray
        ``(2**|U^S|, 2**n)`` — row ``u^S`` is the distribution with the
        system part pinned to ``u^S`` and the background part distributed
        per ``background_weights``.
    """
    init = np.zeros((num_system_states, len(idx)))
    init[system_part, idx] = background_weights[background_part]
    return init


def _validate_units(substrate: Substrate, units: tuple[MacroUnit, ...]) -> None:
    if not units:
        raise ValueError("at least one macro unit is required")
    sizes = substrate.factored_tpm.alphabet_sizes
    if any(size != 2 for size in sizes):
        raise ValueError(f"the substrate must be binary; got alphabet sizes {sizes}")
    n = substrate.size
    claimed: set[int] = set()
    for unit in units:
        footprint = set(unit.micro_constituents) | set(unit.background_apportionment)
        if max(footprint) >= n:
            raise ValueError(
                f"unit references indices outside the substrate (size {n}): "
                f"{sorted(i for i in footprint if i >= n)}"
            )
        if claimed & footprint:
            raise ValueError(
                "units' micro constituents and apportionments must be "
                f"pairwise disjoint (Eq. 19); overlap: {sorted(claimed & footprint)}"
            )
        claimed |= footprint
    system = set(_system_micro_indices(units))
    for unit in units:
        if set(unit.background_apportionment) & system:
            raise ValueError(
                "background apportionment must lie outside the system's "
                "micro constituents: "
                f"{sorted(set(unit.background_apportionment) & system)}"
            )
        _validate_nested_apportionment(unit)


def _validate_nested_apportionment(unit: MacroUnit) -> None:
    """Eq. 13: constituents' apportionments nest within their parent's."""
    parent = set(unit.background_apportionment)
    for c in unit.constituents:
        if isinstance(c, MacroUnit):
            if not set(c.background_apportionment) <= parent:
                raise ValueError(
                    "a constituent's background apportionment must be a "
                    "subset of its parent's (Eq. 13); offending indices: "
                    f"{sorted(set(c.background_apportionment) - parent)}"
                )
            _validate_nested_apportionment(c)


def _normalized_history(substrate, micro_history, required: int):
    """Validate an observed micro history and return its trailing window.

    A bare state is accepted when ``required == 1``.
    """
    if isinstance(micro_history, (bytes, Mapping)) or not _is_sequence(micro_history):
        # The message for a state that is not a sequence, as analyze gives.
        validate.state_length(micro_history, substrate.size)  # pyright: ignore[reportArgumentType]
        raise ValueError("micro_history must be a state or a sequence of states")
    history: tuple[Any, ...] = (
        micro_history if isinstance(micro_history, tuple) else tuple(micro_history)
    )
    if history and not _is_sequence(history[0]):
        if required != 1:
            raise ValueError(
                f"micro_history must be a sequence of {required} universe "
                "states (oldest first); got a bare state"
            )
        history = (history,)
    if len(history) < required:
        raise ValueError(
            f"micro_history must have at least {required} entries (the maximum "
            f"micro grain); got {len(history)}"
        )
    from pyphi.substrate import _coerce_state_to_indices

    n = substrate.size
    states: list[tuple[int, ...]] = []
    for entry in history:
        if (
            not _is_sequence(entry)
            or len(entry) != n
            or any(_is_sequence(v) for v in entry)
        ):
            raise ValueError(
                f"each history entry must be a binary universe state of "
                f"length {n}; got {entry}"
            )
        try:
            # Keep ``_StateIndices`` so repeated normalization or downstream
            # ``System`` construction never re-interprets positional indices
            # as custom state labels.
            indices = _coerce_state_to_indices(entry, substrate.state_space)
        except ValueError as err:
            raise ValueError(
                f"each history entry must be a binary universe state of "
                f"length {n}; got {entry}"
            ) from err
        if any(v not in (0, 1) for v in indices):
            raise ValueError(
                f"each history entry must be a binary universe state of "
                f"length {n}; got {entry}"
            )
        states.append(indices)
    for before, after in pairwise(states):
        validate.transition_states(substrate, before, after)
    return tuple(states[-required:])


def _normalize_history(units, substrate, micro_history):
    return _normalized_history(
        substrate, micro_history, max(unit.micro_grain for unit in units)
    )


def macro_tpms(substrate, units, micro_history):
    """The macro cause and effect TPMs ``(T_c, T_e)`` (Eqs. 26-42).

    Parameters
    ----------
    substrate : Substrate
        A binary :class:`~pyphi.substrate.Substrate` for the micro
        universe.
    units : sequence of MacroUnit
        The system's macro units. Their ``U^J union W^J`` must be
        pairwise disjoint (Eq. 19).
    micro_history : sequence of universe states
        Observed universe micro states, oldest first. The construction uses
        the trailing ``max(tau_J)`` entries.

    Returns
    -------
    tuple[FactoredTPM, FactoredTPM]
        ``(T_c, T_e)`` with one factor per macro unit over the macro
        system's states.

    Raises
    ------
    ValueError
        If the substrate is not binary, the units are not pairwise
        disjoint (Eq. 19), or ``micro_history`` has fewer than
        ``max(tau_J)`` entries.
    pyphi.exceptions.TransitionUnreachableError
        If consecutive states have zero transition probability.

    Notes
    -----
    Units at different grains use separate trailing windows. A unit's
    cause-side background weights are conditioned on the earliest state
    in its own window.
    """
    units = tuple(units)
    _validate_units(substrate, units)
    history = _normalize_history(units, substrate, micro_history)
    return _macro_tpms(substrate, units, history)


def _macro_tpms(substrate, units, micro_history):
    """Construct macro TPMs from validated units and history."""
    factored = substrate.factored_tpm
    n = factored.n_nodes
    system_indices = _system_micro_indices(units)
    background_indices = tuple(i for i in range(n) if i not in set(system_indices))
    current_state = micro_history[-1]
    num_macro = len(units)
    macro_shape = (2,) * num_macro
    num_system_states = 2 ** len(system_indices)
    factors_cause = []
    factors_effect = []
    effect_weights = _background_weights_effect(background_indices, current_state)

    # These depend only on (units, system_indices, n) — not on the unit ``j``
    # being updated or the cause/effect direction — so build them once.
    patron = _patron_units(units)
    system_part, background_part, idx = _initial_distribution_indices(n, system_indices)
    weight_table = [
        _state_weights(units, system_indices, _mixed_radix_digits(s, macro_shape))
        for s in range(2**num_macro)
    ]

    for j, unit in enumerate(units):
        sequence_dist = _sequence_distributions_of(substrate, units, j, patron)
        macro_prob_full = _unit_macro_probabilities(sequence_dist, unit)
        earliest = micro_history[len(micro_history) - unit.micro_grain]
        cause_weights = _background_weights_cause(factored, system_indices, earliest)
        unit_factors = []
        for background_weights in (cause_weights, effect_weights):
            init = _initial_distributions(
                num_system_states, system_part, background_part, idx, background_weights
            )
            prob_given_system_state = init @ macro_prob_full  # (2**|S|, 2)
            factor = np.zeros((*macro_shape, 2))
            for s_index in range(2**num_macro):
                macro_state = _mixed_radix_digits(s_index, macro_shape)
                factor[macro_state] = weight_table[s_index] @ prob_given_system_state
            unit_factors.append(factor)
        factors_cause.append(unit_factors[0])
        factors_effect.append(unit_factors[1])
    return (
        FactoredTPM(factors=factors_cause),
        FactoredTPM(factors=factors_effect),
    )
