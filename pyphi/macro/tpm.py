"""The cause and effect TPMs of a system of macro units.

:func:`macro_tpms` computes them from the TPM of the micro units, in the four
steps of Marshall et al. (2026), Eqs. 26-40. For each macro unit:

1. Change how the micro units respond, so that no effect reaches the macro unit
   by way of another one. Its own micro constituents respond as before. A
   background unit that is apportioned to a macro unit responds only to the
   micro constituents of that unit and to the background units apportioned to
   it. All other micro units respond as if to noise (Eqs. 26-30).
2. Compute the probability of every sequence of micro states in the course of
   one update of the macro unit (Eq. 31).
3. Account for the background. The effect TPM fixes it at its current state (Eq.
   33). The cause TPM averages over its possible states just before the update,
   each weighted by its probability given the state that was observed next (Eq.
   34).
4. Add up the probabilities of the sequences that the mapping assigns to each
   state of the macro unit, and average over the micro states that correspond to
   each state of the system (Eqs. 35-40).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import exceptions
from pyphi import utils
from pyphi import validate
from pyphi.cache.content import ContentCache
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm._support import require_predecessor
from pyphi.core.tpm.factored import FactoredTPM
from pyphi.labels import _is_sequence
from pyphi.macro.units import MacroUnit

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


def _normalized_factor(factored: FactoredTPM, i: int) -> np.ndarray:
    """Return unit ``i``'s compact factor with unit-sum binary rows.

    Returns the stored view directly when every row already sums to ``1.0``
    (preserving rare-branch entries such as ``(2**-60, 1.0)`` without
    copying the factor). Divides non-unit rows accepted within numerical
    tolerance by their row sum so small residuals cannot compound across
    multi-unit products or chained temporal steps.
    """
    return _dyadic.normalized_binary(factored.factor(i), i)


def _class_transition_from_factors(
    factored: FactoredTPM,
    micro_constituents: tuple[int, ...],
) -> np.ndarray:
    """Return the scaled one-step distribution on the union of the inputs.

    Each input has its own axis, singleton for an unused input. The
    trailing axis enumerates constituent states in little-endian order.

    At ``tau = 1``, Step 1 leaves each constituent's own factor intact
    (Eq. 27) and summing the remaining ``n - m`` conditionally independent
    units over ``{0, 1}`` yields 1 identically, so neither Step 1 discounting
    nor the ``(2**n, 2**n)`` transition matrix is needed.
    """
    factors = [_normalized_factor(factored, u) for u in micro_constituents]
    # Every factor has one singleton or binary input axis per site.
    # np.broadcast_shapes can reject arrays with more than 32 axes.
    shape = tuple(max(s) for s in zip(*(p.shape[:-1] for p in factors), strict=True))
    num_classes = 1 << len(factors)
    out = np.empty((*shape, num_classes), dtype=np.float64, order="F")
    branches = ((p[..., 0], p[..., 1]) for p in factors)
    return _binary_product(out, branches, initial=_FORWARD_SCALE)


def _binary_product(
    out, branches, *, initial: float, branch_scale: float = 1.0
) -> np.ndarray:
    """Fill little-endian joint probabilities, retaining ``initial`` as row scale.

    Each step doubles the number of columns. The total work is linear
    in the output size. Both branches are stored because subtracting
    from one can erase a positive probability. Discounted temporal
    branches already carry a factor of ``branch_scale`` each.
    """
    out[..., 0] = initial
    for k, (off, on) in enumerate(branches):
        width = 1 << k
        prefix = out[..., :width]
        np.multiply(prefix, on[..., None], out=out[..., width : 2 * width])
        prefix *= off[..., None]
        if branch_scale != 1.0:
            out[..., : 2 * width] *= 1.0 / branch_scale
    return out


def _sequence_distributions_of(substrate, units, j, patron) -> np.ndarray:
    """Steps 1-2 for updating unit ``j`` (Eqs. 26-31, 35-36), cached.

    Step 1 depends on the substrate TPM, the unit's footprint and the
    patron structure. When Step 2 groups states by their constituent
    outputs, the groups depend on the inner maps and the result is local
    to this call. The other cases share tables of final states or full
    histories. These tables are cached separately for a given substrate
    fingerprint, footprint, grain and apportionment. Different grains
    share the discounted transition matrix. At ``micro_grain == 1`` the
    remaining ``n - m`` units sum
    out analytically, so the ``(2**n, 2**n)`` transition matrix is bypassed
    and only the constituents' input axes have extent two. The last axis
    indexes the sequence class. For every grain the result
    retains a factor of ``_FORWARD_SCALE`` until the final contraction.
    Entries are evicted when the last live
    substrate carrying the fingerprint is garbage-collected. Cached arrays
    are immutable. Disabled (no reads or writes) when
    ``config.infrastructure.cache_macro_construction`` is off.
    """
    from pyphi.conf import config as _config

    unit = units[j]
    factored = substrate.factored_tpm

    if unit.micro_grain == 1:

        def compute_tau1():
            return utils.np_immutable(
                _class_transition_from_factors(factored, unit.micro_constituents)
            )

        if not _config.infrastructure.cache_macro_construction:
            return compute_tau1()

        fingerprint = substrate._fingerprint
        _CONSTRUCTION_CACHE.observe(substrate, fingerprint)
        return _CONSTRUCTION_CACHE.get_or_compute(
            fingerprint,
            ("sequence", unit.micro_constituents, 1, ()),
            compute_tau1,
        )

    def compute_transition():
        return utils.np_immutable(
            _full_transition_matrix(
                _discounted_probabilities(
                    factored, units, j, patron, outcome=1, scale=_FORWARD_SCALE
                ),
                _discounted_probabilities(
                    factored, units, j, patron, outcome=0, scale=_FORWARD_SCALE
                ),
                scale=_FORWARD_SCALE,
            )
        )

    final_only = unit._final_mapping is not None

    def sequences(transition):
        if unit._step_classes is None:
            table = _unit_sequence_distributions(
                transition, unit, final_only=final_only, scale=_FORWARD_SCALE
            )
        else:
            table = _constituent_histories(
                transition, unit, unit._step_classes, scale=_FORWARD_SCALE
            )
        return table.reshape(*factored.alphabet_sizes, -1, order="F")

    if not _config.infrastructure.cache_macro_construction:
        return sequences(compute_transition())

    fingerprint = substrate._fingerprint
    app_key = _apportionment_key(units)
    _CONSTRUCTION_CACHE.observe(substrate, fingerprint)

    def compute_sequence():
        transition = _CONSTRUCTION_CACHE.get_or_compute(
            fingerprint,
            ("transition", unit.micro_constituents, app_key),
            compute_transition,
        )
        return utils.np_immutable(sequences(transition))

    if unit._step_classes is not None:
        # Distinct constituent maps share a transition but can assign
        # different letters to exactly the same microscopic state.
        return compute_sequence()

    return _CONSTRUCTION_CACHE.get_or_compute(
        fingerprint,
        (
            "final" if final_only else "sequence",
            unit.micro_constituents,
            unit.micro_grain,
            app_key,
        ),
        compute_sequence,
    )


def _discounted_probabilities(
    factored: FactoredTPM,
    units: tuple[MacroUnit, ...],
    j: int,
    patron: dict[int, int] | None = None,
    *,
    outcome: int = 1,
    scale: float = 1.0,
) -> np.ndarray:
    """Step 1 (Eqs. 26-30) gives modified probabilities for updating unit ``j``.

    ``patron`` is the ``_patron_units(units)`` map; it depends only on
    ``units`` (not ``j``), so a caller updating every unit may build it once
    and pass it in. If ``None``, it is computed here. Multiplying by
    ``scale`` before averaging preserves small contributions from noised
    inputs through subsequent temporal updates.

    Returns
    -------
    np.ndarray
        ``(2**n, n)`` — for each universe state (little-endian row
        index) and micro unit, the modified probability that the unit is
        in state ``outcome`` at the next micro update.
    """
    n = factored.n_units
    constituents = set(units[j].micro_constituents)
    if patron is None:
        patron = _patron_units(units)
    columns = []
    for i in range(n):
        # Broadcast to the full universe grid: a size-1 (non-input) axis is
        # constant in that input, and the flatten below requires 2**n rows.
        column = _normalized_factor(factored, i)[..., outcome]
        if scale != 1.0:
            column = column * scale
        column = np.broadcast_to(column, factored.alphabet_sizes)
        if i in constituents:
            out = column  # Eq. 27: connections among U^J kept intact
        elif i in patron:
            k = patron[i]
            keep = set(units[k].micro_constituents) | set(
                units[k].background_apportionment
            )
            axes = tuple(a for a in range(n) if a not in keep)
            if axes:
                out = np.broadcast_to(
                    column.mean(axis=axes, keepdims=True), column.shape
                )
            else:
                out = column  # Eq. 29 with nothing to noise
        else:
            # Eq. 28: other system units and unapportioned background
            out = np.full(column.shape, column.mean())
        columns.append(np.asarray(out).reshape(-1, order="F"))
    return np.stack(columns, axis=1)


def _full_transition_matrix(
    on_probabilities: np.ndarray, off_probabilities: np.ndarray, *, scale: float = 1.0
) -> np.ndarray:
    """Transition matrix retaining the scale of both input branches (Eq. 30).

    Rows and columns are little-endian universe state indices.
    """
    num_states, n = on_probabilities.shape
    transition = np.empty((num_states, 1 << n))
    branches = zip(off_probabilities.T, on_probabilities.T, strict=True)
    return _binary_product(transition, branches, initial=scale, branch_scale=scale)


# Several paths, output columns or starting states can each contribute
# less than half a subnormal but jointly have representable probability.
# Keep a power of two on the forward tables until the last sum. Products
# of two scaled tables carry twice the exponent, still far below overflow.
_FORWARD_SCALE = 2.0**128


def _constituent_histories(
    transition: np.ndarray,
    unit: MacroUnit,
    classes: tuple[int, ...],
    *,
    scale: float = 1.0,
) -> np.ndarray:
    """Distribution of joint constituent histories at each micro origin.

    The output retains the same scale as the input transition. The
    suffix law is conditional on the entire next universe state.
    Histories with the same letter can therefore have different futures.
    Prepending a letter puts it in the least significant digit, matching
    ``unit.mapping``. For k one-step constituents spanning m micro units
    the sequence axis has 2**(k * τ) entries in place of 2**(m * τ).
    """
    states = np.arange(len(transition))
    local = np.zeros_like(states)
    for i, u in enumerate(unit.micro_constituents):
        local |= ((states >> u) & 1) << i
    letters = np.asarray(classes)[local]
    base = 1 << len(unit.constituents)
    members = [np.flatnonzero(letters == a) for a in range(base)]
    suffix = np.stack(
        [np.take(transition, group, axis=1).sum(axis=1) for group in members],
        axis=1,
    )
    for _ in range(1, unit.update_grain):
        longer = np.empty((*suffix.shape, base))
        for a, group in enumerate(members):
            longer[:, :, a] = np.take(transition, group, axis=1) @ suffix[group]
        longer /= scale
        suffix = longer.reshape(len(states), -1)
    return suffix


def _unit_sequence_distributions(
    transition: np.ndarray,
    unit: MacroUnit,
    *,
    final_only: bool = False,
    scale: float = 1.0,
) -> np.ndarray:
    """Steps 2+4a fused (Eqs. 31, 35-36).

    Chains ``tau_J`` micro updates of the discounted transition matrix,
    accumulating probability into per-update state classes of ``U^J``.
    Sequence indices follow ``unit.micro_mapping``. If ``final_only`` is true
    the mapping reads just the last micro frame. Each step propagates
    the final-state distribution through the full transition kernel.
    Each result retains the scale of the input transition.

    Returns
    -------
    np.ndarray
        ``(2**n, 2**(m * tau_J))`` — for each starting universe state,
        the probability of each ``U^J`` state-sequence. In final-only
        mode the second axis has just ``2**m`` entries.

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
    # P(class of the next update | universe state). Use np.take so each
    # gathered slice is C-contiguous along axis 1 and NumPy uses pairwise
    # summation rather than strided sequential accumulation.
    class_transition = np.stack(
        [np.take(transition, states, axis=1).sum(axis=1) for states in members],
        axis=1,
    )
    tau = unit.micro_grain
    if final_only:
        for _ in range(tau - 1):
            class_transition = transition @ class_transition
            # Roundoff in a nearly absorbing row compounds over long windows.
            class_transition /= class_transition.sum(axis=1, keepdims=True) / scale
        return class_transition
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
            advanced[:, a] = (
                np.take(flat, members[a], axis=1) @ transition[members[a]]
            ).reshape(num_states, num_prefixes, num_states)
        if scale != 1.0:
            advanced /= scale
        chain = advanced.reshape(num_states, num_classes * num_prefixes, num_states)
    num_prefixes = chain.shape[1]
    flat = chain.reshape(num_states * num_prefixes, num_states)
    # Axes (start, class of update tau, class of update tau - 1, earlier
    # classes): C order reads them as the digits, most significant first.
    out = np.empty((num_states, num_classes, num_classes, num_prefixes))
    for a in range(num_classes):
        block = (
            np.take(flat, members[a], axis=1) @ class_transition[members[a]]
        ).reshape(num_states, num_prefixes, num_classes)
        out[:, :, a, :] = block.transpose(0, 2, 1)
    if scale != 1.0:
        out /= scale
    return out.reshape(num_states, -1)


def _unit_macro_probabilities(sequence_dist: np.ndarray, unit: MacroUnit) -> np.ndarray:
    """Eq. 35: probability of each macro state of ``J`` per starting state.

    Histories of constituent letters use the direct mapping. Final states
    and micro histories each use the corresponding composed mapping.

    Returns
    -------
    np.ndarray
        One axis per input and a final binary macro-state axis.
    """
    if unit._final_mapping is not None:
        table = np.asarray(unit._final_mapping)
    elif unit._step_classes is not None:
        table = np.asarray(unit.mapping)
    else:
        table = np.asarray(unit.micro_mapping)
    return _sum_columns(sequence_dist, table)


def _sum_columns(sequence_dist, table):
    """Combine the mutually exclusive words that map to each output."""
    cols0 = np.flatnonzero(table == 0)
    cols1 = np.flatnonzero(table == 1)
    return np.stack(
        [
            np.take(sequence_dist, cols0, axis=-1).sum(axis=-1),
            np.take(sequence_dist, cols1, axis=-1).sum(axis=-1),
        ],
        axis=-1,
    )


def _unit_final_state_counts(unit: MacroUnit, j: int) -> np.ndarray:
    """Count sequences ending in each micro state in the preimage of state j."""
    m = len(unit.micro_constituents)
    tau = unit.micro_grain
    if tau > 1 and unit._final_mapping is not None:
        # Any prefix gives the same output at a fixed endpoint.
        dtype = object if m * tau > 53 else np.int64
        hits = (np.asarray(unit._final_mapping) == j).astype(dtype)
        return hits * (1 << (m * (tau - 1)))
    if unit._step_classes is not None:
        # Uniform formal histories give each prefix letter its number
        # of micro preimages. The final micro state is already fixed.
        classes = np.asarray(unit._step_classes)
        weights = np.bincount(classes)
        dtype = object if m * tau > 53 else np.int64
        counts = (np.asarray(unit.mapping) == j).astype(dtype)
        for _ in range(tau - 1):
            counts = counts.reshape(-1, len(weights)) @ weights
        return counts[classes]

    table = np.asarray(unit.micro_mapping)
    idx = np.arange(len(table))
    final_state = idx >> (m * (tau - 1))
    return np.bincount(final_state[table == j], minlength=2**m)


def _unit_final_state_proportions(unit: MacroUnit, j: int) -> np.ndarray:
    """Per-unit factor of ``r(u^S, s)`` (Eqs. 37-39).

    The proportion of ``g_J``-preimage sequences for macro state ``j``
    that end in each final ``U^J`` state. Sequences have uniform weight.
    """
    counts = _unit_final_state_counts(unit, j)
    if counts.dtype == object:
        total = sum(counts)
        return np.fromiter((n / total for n in counts), dtype=np.float64)
    weights = counts.astype(np.float64)
    return weights / weights.sum()


# Leave 53 significand bits plus one bit per possible binary input axis.
# The dense likelihood has at most 64 axes, so 128 bits suffice. Even
# after rescaling the largest likelihood to 2**(n+54), summing 2**n of
# them and multiplying by this power of two stays within float64 range.
_BACKGROUND_SCALE = 2.0**128


def _background_weights_cause(
    factored: FactoredTPM, system_indices, earliest, *, scaled: bool = False
) -> np.ndarray:
    """``q_c`` (Eq. 34): Bayes posterior over the pre-window background.

    The posterior over the background state one micro update before the
    earliest state of the current window, given that earliest universe
    state, with a uniform prior over the full prior state. Computed from
    the ORIGINAL (undiscounted) TPM. With ``scaled=True`` carry an extra
    factor of ``_BACKGROUND_SCALE`` through the final weighted sum.

    Returns
    -------
    np.ndarray
        ``(2**|W|,)`` over little-endian background states.
    """
    n = factored.n_units
    system_set = set(system_indices)
    # With no background, only the existence of a predecessor matters.
    if len(system_set) == n:
        require_predecessor(factored, earliest)
        return np.full(1, _BACKGROUND_SCALE if scaled else 1.0)
    factors = [_normalized_factor(factored, i)[..., earliest[i]] for i in range(n)]
    likelihood = np.ones((2,) * n, dtype=np.float64)
    try:
        with np.errstate(under="raise"):
            for factor in factors:
                likelihood *= factor
    except FloatingPointError:
        from pyphi.core.repertoire_algebra import _rescaled_product

        # An individual state can underflow while another still has unit
        # likelihood. Restore all relative weights before marginalizing.
        # Leave 53 bits for the smallest normalized tail and n bits
        # for adding up to 2**n terms. Even the sum stays in range.
        with np.errstate(under="ignore"):
            likelihood = _rescaled_product(
                likelihood.shape, factors, max_exponent=n + 54
            )
    system_axes = tuple(sorted(system_set))
    background_axes = tuple(i for i in range(n) if i not in system_set)
    # Reversed background axes flatten to little-endian order in C layout;
    # moving system_axes to the trailing contiguous axis ensures pairwise
    # summation for both the marginal and its normalizing total.
    order = (*reversed(background_axes), *system_axes)
    if order != tuple(range(n)):
        likelihood = np.transpose(likelihood, order)
    contiguous = np.ascontiguousarray(likelihood).reshape(
        2 ** len(background_axes), 2 ** len(system_axes)
    )
    posterior = contiguous.sum(axis=-1)
    total = float(posterior.sum())
    if total <= 0.0:
        raise exceptions.StateUnreachableBackwardsError(tuple(earliest))
    if scaled:
        # Individual probabilities can round to zero even though their
        # contribution after summation is representable.
        posterior *= _BACKGROUND_SCALE
    return posterior / total


def _background_factors(factored, earliest, keep):
    """Likelihoods connected by shared inputs to any retained input.

    Removed components contribute a constant to the joint marginal.
    It cancels in the normalization only when positive.
    """
    relevant = _dyadic.connected_outputs(
        (factored.parents(i) for i in range(factored.n_units)), keep
    )
    if len(relevant) != factored.n_units:
        require_predecessor(factored, earliest)
    return [
        _dyadic.binary(_normalized_factor(factored, i), earliest[i]) for i in relevant
    ]


def _projected_background(factored, earliest, keep):
    """Joint background posterior on the inputs of one receiver.

    All observations constrain the same prior state. Sum out the system
    inputs and unused exterior inputs jointly, keeping the remaining
    axes in little-endian order. The returned probabilities
    carry a factor of ``_BACKGROUND_SCALE`` through the contraction.
    """
    from pyphi.core.tpm.marginalization import _frexp_sum_all
    from pyphi.core.tpm.marginalization import _sum_product_frexp_raw

    factors = _background_factors(factored, earliest, keep)
    # Match the ordinary floating calculation on observed columns.
    # A marked entry later replays both the posterior and the forward
    # probability with exact unit-sum binary rows.
    likelihoods = [row.selected for row in factors]
    weights = _dyadic.projected_weights(likelihoods, keep)
    if weights is not None:
        total = int(weights.sum())
        if not total:
            raise exceptions.StateUnreachableBackwardsError(earliest)
        scale = int(_BACKGROUND_SCALE)
        posterior = np.fromiter(
            (int(w) * scale / total for w in weights), dtype=np.float64
        )
        return posterior

    # Track exponents separately for wider products. Carry the scale
    # through the division so small posterior tails survive the sum.
    m, e = _sum_product_frexp_raw(likelihoods, frozenset(keep))
    total_m, total_e = _frexp_sum_all(m, e)
    if not total_m:
        raise exceptions.StateUnreachableBackwardsError(earliest)
    with np.errstate(under="ignore"):
        posterior = np.ldexp(m / total_m * _BACKGROUND_SCALE, e - total_e)
    return posterior.ravel(order="F")


def _group_inputs(probabilities, blocks, background) -> np.ndarray:
    """Group micro inputs by macro unit, with background states last.

    Each group, including the background, stays singleton when none of
    its inputs is used. Reversing each block makes the reshaped indices
    little-endian.
    """
    order = [-1]  # the binary outcome
    shape = [2]
    widths = [2]
    for block in blocks:
        size = max(probabilities.shape[i] for i in block)
        order.extend(reversed(block))
        shape.extend([size] * len(block))
        widths.append(size ** len(block))
    order.extend(reversed(background))
    size = max((probabilities.shape[i] for i in background), default=1)
    shape.extend([size] * len(background))
    widths.append(size ** len(background))
    if len(order) < probabilities.ndim:
        # Omitted background inputs have singleton axes.
        order.extend(i for i in range(probabilities.ndim - 1) if i not in order)
        shape.extend([1] * (len(order) - len(shape)))
    aligned = np.broadcast_to(probabilities.transpose(order), shape)
    return aligned.reshape(widths)


def _contract_state_weights(
    prob_by_unit_micro: np.ndarray,
    unit_proportions: list[np.ndarray],
) -> np.ndarray:
    """Contract per-unit micro-state axes with ``r(u^J, s_J)`` (Eqs. 37-40).

    Axis 0 is the next macro state and axis ``1 + k`` indexes unit ``k``'s
    micro constituent states in little-endian order. Keep unused inputs
    singleton through rounding. Each sum uses a C-contiguous last axis.
    """
    tensor = prob_by_unit_micro
    for proportions in unit_proportions:
        moved = np.moveaxis(tensor, 1, -1)
        if moved.shape[-1] == 1:
            tensor = moved
            continue
        if moved.shape[-1] == 2:
            # A point intervention selects a column. Check both rows
            # explicitly because the integer replay can carry counts.
            pair = (
                proportions[0, 0],
                proportions[0, 1],
                proportions[1, 0],
                proportions[1, 1],
            )
            if pair == (1, 0, 0, 1):
                tensor = moved
                continue
            if pair == (0, 1, 1, 0):
                tensor = moved[..., ::-1]
                continue
        moved = np.ascontiguousarray(moved)
        tensor = (moved[..., np.newaxis, :] * proportions).sum(axis=-1)
    # Even a receiver that uses no system inputs needs its own copy.
    # Unscaling the effect must leave the scaled forward table intact.
    return np.moveaxis(tensor, 0, -1).copy()


def _unscale(values, scale: float):
    """Undo scaling and flag small entries before a midpoint can round to zero."""
    # A sequence of rounded products can move a subnormal result
    # several ulps into the first normal exponent.
    near = (values >= scale * 2.0**-1074 / 4) & (values < scale * 2.0**-1021)
    values /= scale
    return near if np.any(near) else None


def _output_mapping(unit):
    """Drop ignored outputs before multiplying the contributing factors."""
    sites = unit.micro_constituents
    table = np.asarray(unit.micro_mapping).reshape((2,) * len(sites), order="F")
    table = _dyadic.compact(table)
    required = [i for i, size in zip(sites, table.shape, strict=True) if size > 1]
    return required, table.ravel(order="F")


def _integer_forward(factored, unit, sequence, blocks, background):
    """Replay small one-step products on the normalized binary64 factors."""
    divisor = 1
    branches = []
    sites, mapping = _output_mapping(unit)
    for i in sites:
        factor, denominator = _dyadic.integers(
            _dyadic.binary(_normalized_factor(factored, i))
        )
        divisor *= denominator
        branches.append((factor[..., 0], factor[..., 1]))
    shape = (*sequence.shape[:-1], len(mapping))
    joint = _binary_product(np.empty(shape, dtype=object), branches, initial=1)
    probabilities = _sum_columns(joint, mapping)
    return _group_inputs(probabilities, blocks, background), divisor


def _replace_contraction(result, near, marginal, units, divisor) -> None:
    """Contract the integer receiver table with exact endpoint counts."""
    proportions = []
    # An unused input cell has total probability one under either
    # letter. Cancel both integer totals before expanding the output.
    widths = marginal.shape[1:]
    for width, unit in zip(widths, units, strict=True):
        if width == 1:
            continue
        off = _unit_final_state_counts(unit, 0).astype(object)
        on = _unit_final_state_counts(unit, 1).astype(object)
        a, b = int(off.sum()), int(on.sum())
        common = math.lcm(a, b)
        proportions.append(np.stack((off * (common // a), on * (common // b))))
        divisor *= common
    packed = marginal.reshape((2, *(w for w in widths if w > 1)))
    total = _contract_state_weights(packed, proportions)
    _dyadic.replace(result, near, total, divisor)


def _input_preimages(source, active):
    """Integer multiplicities of source endpoints on the inputs in use."""
    sites = source.micro_constituents
    omitted = tuple(j for j, i in enumerate(sites) if i not in active)
    inputs = tuple(i for i in sites if i in active)
    options = []
    for letter in (0, 1):
        counts = _unit_final_state_counts(source, letter).reshape(
            (2,) * len(sites), order="F"
        )
        if omitted:
            counts = counts.sum(axis=omitted)
        counts = np.asarray(counts).ravel(order="F")
        options.append((np.flatnonzero(counts), counts, int(counts.sum())))
    return inputs, options


def _row_mass(tables, state, columns):
    """Exact probability of a set of receiver columns on one input row."""

    branches = []
    divisor = 1
    for axes, table in tables:
        row = table[tuple(state[i] for i in axes)]
        off, scale = _dyadic.binary_ratio(float(row[0]), float(row[1]))
        branches.append((off, scale - off))
        divisor *= scale
    total = sum(
        math.prod(p[(y >> j) & 1] for j, p in enumerate(branches)) for y in columns
    )
    return total, divisor


def _repair_one_step(
    result, near, factored, unit, units, state, background, *, cause: bool, exact=None
):
    """Stream rare one-step products over the input and output preimages.

    Keep the observations and the forward calculation separate. A cause
    uses the joint posterior of the exterior, including the evidence
    about system sites. Then resample the system inputs independently
    from their endpoint counts. Effects use the current exterior state.
    """
    sites, mapping = _output_mapping(unit)
    tables = []
    # A cached posterior is indexed by all the original exterior inputs.
    active = set(background) if exact is not None else set()
    for site in sites:
        p = _normalized_factor(factored, site)
        axes = tuple(i for i, size in enumerate(p.shape[:-1]) if size > 1)
        active.update(axes)
        tables.append((axes, p.squeeze()))
    columns = {t: np.flatnonzero(mapping == t) for t in (0, 1) if near[..., t].any()}

    def mass(state, target):
        return _row_mass(tables, state, columns[target])

    _repair_cells(
        result,
        near,
        factored,
        units,
        state,
        background,
        active,
        mass,
        cause=cause,
        exact=exact,
    )


def _repair_temporal(
    effect,
    cause,
    small_effect,
    small_cause,
    factored,
    unit,
    units,
    earliest,
    current,
    background,
    patron,
):
    """Use the same integer transition for both observation directions."""

    from pyphi.macro._temporal import integer_columns

    targets = [
        t
        for t in (0, 1)
        if any(
            mask is not None and mask[..., t].any()
            for mask in (small_effect, small_cause)
        )
    ]
    kept = {
        i: units[j].micro_constituents + units[j].background_apportionment
        for i, j in patron.items()
    }
    rows = [_normalized_factor(factored, i) for i in range(factored.n_units)]
    columns = integer_columns(unit, rows, kept, targets)
    active = {
        i
        for table, _ in columns.values()
        for i, size in enumerate(table.shape)
        if size > 1
    }

    def mass(state, target):
        table, divisor = columns[target]
        index = tuple(state[i] if size > 1 else 0 for i, size in enumerate(table.shape))
        return int(table[index]), divisor

    if small_effect is not None:
        _repair_cells(
            effect,
            small_effect,
            factored,
            units,
            current,
            background,
            active,
            mass,
            cause=False,
        )
    if small_cause is not None:
        _repair_cells(
            cause,
            small_cause,
            factored,
            units,
            earliest,
            background,
            active,
            mass,
            cause=True,
        )


def _repair_cells(
    result,
    near,
    factored,
    units,
    state,
    background,
    active,
    row_mass,
    *,
    cause: bool,
    exact=None,
):
    """Average selected forward columns with exact endpoint and exterior weights."""
    from itertools import batched

    sources = [
        (j, *_input_preimages(source, active))
        for j, source in enumerate(units)
        if near.shape[j] > 1
    ]
    background = tuple(i for i in background if i in active)
    current = sum(int(state[i]) << j for j, i in enumerate(background))
    inputs = list(state)

    def blocks():
        if not cause or not background:
            yield ((current, 1),), 1
        elif exact is not None:
            yield tuple((i, int(w)) for i, w in enumerate(exact) if w), 1
        else:
            rows = _background_factors(factored, state, background)
            yield from _dyadic.weight_blocks(rows, background)

    def install(axes, index):
        for k, site in enumerate(axes):
            inputs[site] = (index >> k) & 1

    selected = (cell for cell in np.ndindex(near.shape) if near[cell])
    for cells in batched(selected, 4096, strict=False):
        partial = [_dyadic.DyadicSum() for _ in cells]
        mass = _dyadic.DyadicSum()
        for block in blocks():
            if block is None:
                raise exceptions.IntractableCauseInversionError(
                    "cannot resolve a macro probability near the subnormal range "
                    "within the integer posterior budget for "
                    f"{len(background)} retained background inputs"
                )
            posterior, scale = block
            mass.add(sum(w for _, w in posterior), scale)
            for j, cell in enumerate(cells):
                choices = [options[cell[i]] for i, _, options in sources]
                shape = tuple(len(indices) for indices, _, _ in choices)
                for assignment in np.ndindex(shape):
                    weight = 1
                    for (_, axes, _), (indices, counts, _), index in zip(
                        sources, choices, assignment, strict=True
                    ):
                        word = int(indices[index])
                        install(axes, word)
                        weight *= int(counts[word])
                    for exterior, likelihood in posterior:
                        install(background, exterior)
                        numerator, divisor = row_mass(inputs, cell[-1])
                        partial[j].add(likelihood * weight * numerator, scale * divisor)
        for cell, value in zip(cells, partial, strict=True):
            count = math.prod(options[cell[i]][2] for i, _, options in sources)
            result[cell] = value.normalized(mass, count)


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
    apportioned: set[int] = set()
    for c in unit.constituents:
        if isinstance(c, MacroUnit):
            # Micro constituents are disjoint by construction and the
            # parent's apportionment is outside all its constituents.
            if not apportioned.isdisjoint(c.background_apportionment):
                raise ValueError(
                    "sibling apportionments must be pairwise disjoint (Eq. 19)"
                )
            apportioned.update(c.background_apportionment)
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
    """Compute the cause TPM and the effect TPM of a system of macro units.

    :meth:`MacroSystem.from_micro() <pyphi.macro.system.MacroSystem.from_micro>` calls
    this function. Call it directly to look at the TPMs without analyzing the system.

    Parameters
    ----------
    substrate : Substrate
        The substrate of the micro units, all of which must be binary.
    units : sequence of MacroUnit
        The units of the system. No two can have a micro constituent or an apportioned
        background unit in common (Marshall et al. 2026, Eq. 19).
    micro_history : sequence
        The states of the whole substrate at successive updates, oldest first and ending
        with the current state. As many are needed as the largest
        :attr:`~pyphi.macro.units.MacroUnit.micro_grain` among the units. If that is 1,
        the current state by itself is enough.

    Returns
    -------
    tuple[FactoredTPM, FactoredTPM]
        The cause TPM (Eq. 41) and the effect TPM (Eq. 42). Each has one factor for each
        macro unit, with the probability of its next state given the states of all the
        macro units.

    Raises
    ------
    ValueError
        If the substrate is not binary, the units cannot form a system in it, or
        ``micro_history`` is too short.
    pyphi.exceptions.TransitionUnreachableError
        If a state in ``micro_history`` cannot follow the one before it.
    pyphi.exceptions.StateUnreachableError
        If no earlier state could have led to the first one used of ``micro_history``.
    pyphi.exceptions.IntractableCauseInversionError
        If averaging over the background needs too large an array. Also if a probability
        is so small that floating-point arithmetic is not reliable, and computing it
        with integers is too costly.
    pyphi.exceptions.IntractableMacroTransitionError
        If there is such a small probability for a macro unit that takes several micro
        updates, and computing it with integers is too costly.

    Notes
    -----
    For each macro unit, only the last states of ``micro_history`` are used, as many as
    its micro grain. For the cause TPM, the background is averaged over its states one
    update before the first of these.
    """
    units = tuple(units)
    _validate_units(substrate, units)
    history = _normalize_history(units, substrate, micro_history)
    return _macro_tpms(substrate, units, history)


def _macro_tpms(substrate, units, micro_history):
    """Construct macro TPMs from validated units and history."""
    factored = substrate.factored_tpm
    n = factored.n_units
    system_indices = _system_micro_indices(units)
    system_set = set(system_indices)
    background_indices = tuple(i for i in range(n) if i not in system_set)
    current_state = micro_history[-1]
    factors_cause = []
    factors_effect = []

    # All updating units use the same proportions r(u^J, s_J).
    patron = _patron_units(units)
    unit_proportions = [
        np.stack(
            [
                _unit_final_state_proportions(unit, 0),
                _unit_final_state_proportions(unit, 1),
            ],
            axis=0,
        )
        for unit in units
    ]
    blocks = [unit.micro_constituents for unit in units]
    # The small dense path fixes the order of existing reductions.
    # At larger sizes retain only a receiver's actual exterior axes.
    full_replay = _dyadic.fits(factored.alphabet_sizes, 2)
    posteriors: dict[tuple[int, ...], dict] = {}
    for j, unit in enumerate(units):
        sequence_dist = _sequence_distributions_of(substrate, units, j, patron)
        probabilities = _unit_macro_probabilities(sequence_dist, unit)
        background = background_indices
        one_step = unit.micro_grain == 1
        project = not full_replay and one_step
        if project:
            background = tuple(
                i for i in background_indices if probabilities.shape[i] > 1
            )
        by_unit = _group_inputs(probabilities, blocks, background)

        earliest = tuple(micro_history[len(micro_history) - unit.micro_grain])
        cause_weights = exact = None
        index = 0
        # Intermediate contractions never exceed the packed table
        # (each active input contracts to two entries). Repeated rows
        # enter only after every distinct probability has been rounded.
        packed = (
            one_step
            and _dyadic.fits((), by_unit.size)
            and _dyadic.fits((), sequence_dist.size)
        )
        if by_unit.shape[-1] > 1:
            cache = posteriors.setdefault(earliest, {})
            key = project, background
            if key not in cache:
                if project:
                    cache[key] = (
                        _projected_background(factored, earliest, background),
                        None,
                    )
                else:
                    cache[key] = (
                        _background_weights_cause(
                            factored, system_indices, earliest, scaled=True
                        ),
                        None,
                    )
            cause_weights, exact = cache[key]
            index = sum(int(current_state[w]) << k for k, w in enumerate(background))
        elif earliest not in posteriors:
            # The unused posterior sums to one only if a common predecessor
            # exists. A later receiver may need a joint marginal.
            require_predecessor(factored, earliest)
            posteriors[earliest] = {}

        at_current = by_unit[..., index]
        effect = _contract_state_weights(at_current, unit_proportions)
        small_effect = _unscale(effect, _FORWARD_SCALE)
        # A single binary target under point interventions only copies
        # a stored column, possibly exchanging the two output labels.
        if (
            small_effect is not None
            and one_step
            and len(unit.micro_constituents) == 1
            and all(
                width == 1 or (width == 2 and source.micro_grain == 1)
                for width, source in zip(by_unit.shape[1:-1], units, strict=True)
            )
        ):
            small_effect = None
        factors_effect.append(effect)
        if cause_weights is not None:
            # Sum over a contiguous last axis for pairwise accumulation.
            marginal = np.multiply(by_unit, cause_weights, order="C").sum(axis=-1)
            cause = _contract_state_weights(marginal, unit_proportions)
            small_cause = _unscale(cause, _BACKGROUND_SCALE * _FORWARD_SCALE)
            if (
                small_cause is not None
                and project
                and len(background) <= 12
                and exact is None
            ):
                exact = _dyadic.projected_weights(
                    _background_factors(factored, earliest, background),
                    background,
                    retry=True,
                )
                if exact is not None:
                    posteriors[earliest][project, background] = (cause_weights, exact)
        else:
            cause = effect
            small_cause = None
        factors_cause.append(cause)

        # A one-bit asymmetry in a contraction can break an exact tie
        # between cuts of different sizes. Round bounded aggregate tables
        # from their integer contractions, including ordinary probabilities.
        if (
            full_replay
            and len(unit.micro_constituents) > 1
            and (packed or (not one_step and _dyadic.fits((), sequence_dist.size)))
        ):
            small_effect = np.ones_like(effect, dtype=bool)
            if cause_weights is not None:
                small_cause = np.ones_like(cause, dtype=bool)
        if small_effect is None and small_cause is None:
            continue
        if not one_step:
            _repair_temporal(
                effect,
                cause,
                small_effect,
                small_cause,
                factored,
                unit,
                units,
                earliest,
                current_state,
                background,
                patron,
            )
            continue
        if not packed or (small_cause is not None and project and exact is None):
            if small_effect is not None:
                _repair_one_step(
                    effect,
                    small_effect,
                    factored,
                    unit,
                    units,
                    earliest,
                    background,
                    cause=False,
                )
            if small_cause is not None:
                _repair_one_step(
                    cause,
                    small_cause,
                    factored,
                    unit,
                    units,
                    earliest,
                    background,
                    cause=True,
                    exact=exact,
                )
            continue
        forward, divisor = _integer_forward(
            factored, unit, sequence_dist, blocks, background
        )
        if small_effect is not None:
            _replace_contraction(
                effect, small_effect, forward[..., index], units, divisor
            )
        if small_cause is not None:
            weights = exact
            if weights is None:
                weights = _dyadic.background_weights(
                    (
                        _dyadic.binary(_normalized_factor(factored, i), s)
                        for i, s in enumerate(earliest)
                    ),
                    factored.alphabet_sizes,
                    system_indices,
                ).ravel(order="F")
            _replace_contraction(
                cause,
                small_cause,
                (forward * weights).sum(axis=-1),
                units,
                divisor * int(weights.sum()),
            )
    shape = (2,) * (len(units) + 1)

    def expanded(factors):
        # Validation sums each row. Materialize repeated rows once in
        # contiguous storage before validating the full output.
        return FactoredTPM(
            factors=[np.ascontiguousarray(np.broadcast_to(f, shape)) for f in factors]
        )

    return expanded(factors_cause), expanded(factors_effect)
