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
    factor = factored.factor(i)
    total = factor[..., :1] + factor[..., 1:]
    if np.all(total == 1.0):
        return factor
    if np.any(total <= 0.0):
        raise exceptions.InvalidTPM(f"unit {i} has a zero-mass transition row")
    return factor / total


def _class_transition_from_factors(
    factored: FactoredTPM,
    micro_constituents: tuple[int, ...],
) -> np.ndarray:
    """Return the one-step class distribution on the union of the inputs.

    Each input has its own axis, singleton for an unused input. The
    trailing axis enumerates constituent states in little-endian order.

    At ``tau = 1``, Step 1 leaves each constituent's own factor intact
    (Eq. 27) and summing the remaining ``n - m`` conditionally independent
    units over ``{0, 1}`` yields 1 identically, so neither Step 1 discounting
    nor the ``(2**n, 2**n)`` transition matrix is needed.
    """
    factors = [_normalized_factor(factored, u) for u in micro_constituents]
    shape = np.broadcast_shapes(*(p.shape[:-1] for p in factors))
    num_classes = 1 << len(factors)
    out = np.empty((*shape, num_classes), dtype=np.float64, order="F")
    out[..., 0] = 1.0
    for k, factor in enumerate(factors):
        # Each little-endian class so far has two extensions. Write its
        # on branch before replacing the prefix with its off branch.
        width = 1 << k
        prefix = out[..., :width]
        # Both columns are stored. A positive branch can be smaller than
        # half an ulp at one, so reconstructing it can erase a predecessor.
        np.multiply(prefix, factor[..., 1:2], out=out[..., width : 2 * width])
        prefix *= factor[..., :1]
    return out


def _sequence_distributions_of(substrate, units, j, patron) -> np.ndarray:
    """Steps 1-2 for updating unit ``j`` (Eqs. 26-31, 35-36), cached.

    These intermediates do not read the unit's mapping or the micro
    history: Step 1 depends on the substrate TPM, the unit's footprint,
    and the patron structure; Step 2 adds only the micro grain. They are
    cached per substrate content fingerprint under
    ``(footprint, micro_grain, apportionment key)`` — the discounted
    transition matrix separately under ``(footprint, apportionment key)``
    so different grains share it — and reused by every unit variant with
    the same key. At ``micro_grain == 1`` the remaining ``n - m`` units sum
    out analytically, so the ``(2**n, 2**n)`` transition matrix is bypassed
    and only the constituents' input axes have extent two. The last axis
    indexes the sequence class. Entries are evicted when the last live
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
                _discounted_probabilities(factored, units, j, patron, outcome=1),
                _discounted_probabilities(factored, units, j, patron, outcome=0),
            )
        )

    def sequences(transition):
        table = _unit_sequence_distributions(transition, unit)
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

    return _CONSTRUCTION_CACHE.get_or_compute(
        fingerprint,
        ("sequence", unit.micro_constituents, unit.micro_grain, app_key),
        compute_sequence,
    )


def _discounted_probabilities(
    factored: FactoredTPM,
    units: tuple[MacroUnit, ...],
    j: int,
    patron: dict[int, int] | None = None,
    *,
    outcome: int = 1,
) -> np.ndarray:
    """Step 1 (Eqs. 26-30) gives modified probabilities for updating unit ``j``.

    ``patron`` is the ``_patron_units(units)`` map; it depends only on
    ``units`` (not ``j``), so a caller updating every unit may build it once
    and pass it in. If ``None``, it is computed here.

    Returns
    -------
    np.ndarray
        ``(2**n, n)`` — for each universe state (little-endian row
        index) and micro unit, the modified probability that the unit is
        in state ``outcome`` at the next micro update.
    """
    n = factored.n_nodes
    constituents = set(units[j].micro_constituents)
    if patron is None:
        patron = _patron_units(units)
    columns = []
    for i in range(n):
        # Broadcast to the full universe grid: a size-1 (non-input) axis is
        # constant in that input, and the flatten below requires 2**n rows.
        column = np.broadcast_to(
            _normalized_factor(factored, i)[..., outcome], factored.alphabet_sizes
        )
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
    on_probabilities: np.ndarray, off_probabilities: np.ndarray
) -> np.ndarray:
    """Row-stochastic ``(2**n, 2**n)`` matrix from both branches (Eq. 30).

    Rows and columns are little-endian universe state indices.
    """
    num_states, n = on_probabilities.shape
    transition = np.ones((num_states, num_states))
    column_bits = np.arange(num_states)
    for i in range(n):
        bit = (column_bits >> i) & 1
        p = on_probabilities[:, i, np.newaxis]
        q = off_probabilities[:, i, np.newaxis]
        transition *= np.where(bit[np.newaxis, :] == 1, p, q)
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
    # P(class of the next update | universe state). Use np.take so each
    # gathered slice is C-contiguous along axis 1 and NumPy uses pairwise
    # summation rather than strided sequential accumulation.
    class_transition = np.stack(
        [np.take(transition, states, axis=1).sum(axis=1) for states in members],
        axis=1,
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
            advanced[:, a] = (
                np.take(flat, members[a], axis=1) @ transition[members[a]]
            ).reshape(num_states, num_prefixes, num_states)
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
    return out.reshape(num_states, -1)


def _unit_macro_probabilities(sequence_dist: np.ndarray, unit: MacroUnit) -> np.ndarray:
    """Eq. 35: probability of each macro state of ``J`` per starting state.

    Compresses the ``U^J`` sequence-class distribution through the
    unit's composed truth table ``g_J``.

    Returns
    -------
    np.ndarray
        One axis per input and a final binary macro-state axis.
    """
    table = np.asarray(unit.micro_mapping)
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
    table = np.asarray(unit.micro_mapping)
    idx = np.arange(len(table))
    final_state = idx >> (m * (tau - 1))
    return np.bincount(final_state[table == j], minlength=2**m)


def _unit_final_state_proportions(unit: MacroUnit, j: int) -> np.ndarray:
    """Per-unit factor of ``r(u^S, s)`` (Eqs. 37-39).

    The proportion of ``g_J``-preimage sequences for macro state ``j``
    that end in each final ``U^J`` state. Sequences have uniform weight.
    """
    counts = _unit_final_state_counts(unit, j).astype(np.float64)
    return counts / counts.sum()


# Leave 53 significand bits plus one bit per possible binary input axis.
# The dense likelihood has at most 64 axes, so 128 bits suffice. Even
# after rescaling the largest likelihood to 2**(n+54), summing 2**n of
# them and multiplying by this power of two stays within float64 range.
_BACKGROUND_SCALE = 2.0**128
_SCALED_ULP = _BACKGROUND_SCALE * 2.0**-1074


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
    n = factored.n_nodes
    factors = [_normalized_factor(factored, i)[..., earliest[i]] for i in range(n)]
    system_set = set(system_indices)
    # Without a background the posterior is a point mass whenever any
    # predecessor is possible. Try the all-zero input before constructing
    # the joint likelihood. Check factors separately to avoid underflow.
    if len(system_set) == n and all(f.flat[0] > 0 for f in factors):
        return np.full(1, _BACKGROUND_SCALE if scaled else 1.0)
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


def _group_inputs(probabilities, blocks, background) -> np.ndarray:
    """Group micro inputs by macro unit, with background states last.

    An unused group can stay singleton until its own contraction. The
    background always expands in full for the posterior-weighted sum.
    Reversing each block makes a C-order reshape index it little-endian.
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
    shape.extend([2] * len(background))
    widths.append(1 << len(background))
    aligned = np.broadcast_to(probabilities.transpose(order), shape)
    return aligned.reshape(widths)


def _contract_state_weights(
    prob_by_unit_micro: np.ndarray,
    unit_proportions: list[np.ndarray],
) -> np.ndarray:
    """Contract per-unit micro-state axes with ``r(u^J, s_J)`` (Eqs. 37-40).

    Axis 0 is the next macro state and axis ``1 + k`` indexes unit ``k``'s
    micro constituent states in little-endian order. An unused unit can
    keep a singleton axis until its own contraction. Each contraction sums
    along a C-contiguous trailing axis of size ``2**m_k`` so rounding error
    stays O(K * m_k * eps) regardless of ``|U^S|``.
    """
    tensor = prob_by_unit_micro
    for proportions in unit_proportions:
        moved = np.ascontiguousarray(np.moveaxis(tensor, 1, -1))
        tensor = (moved[..., np.newaxis, :] * proportions).sum(axis=-1)
    return np.ascontiguousarray(np.moveaxis(tensor, 0, -1))


def _unscale_cause(cause, by_unit, units, factored, system_indices, earliest) -> None:
    """Undo background scaling and resolve ambiguous zeros in small contractions."""
    alphabet = factored.alphabet_sizes
    if not _dyadic.fits(alphabet, 2):
        cause /= _BACKGROUND_SCALE
        return
    # Identify the two exponent ranges adjoining half a subnormal ulp
    # before rescaling turns a possible midpoint into an actual zero.
    near = (cause >= _SCALED_ULP / 4) & (cause < _SCALED_ULP)
    cause /= _BACKGROUND_SCALE
    if not np.any(near):
        return

    weights = _dyadic.background_weights(
        (_normalized_factor(factored, i)[..., s] for i, s in enumerate(earliest)),
        alphabet,
        system_indices,
    ).ravel(order="F")
    forward, scale = _dyadic.integers(by_unit)
    marginal = (forward * weights).sum(axis=-1)
    divisor = scale * int(weights.sum())
    proportions = []
    # Rounding 1/3 before replay would make an unused OR input change
    # the answer. Give both rows the same exact integer total.
    for unit in units:
        off = _unit_final_state_counts(unit, 0).astype(object)
        on = _unit_final_state_counts(unit, 1).astype(object)
        a, b = int(off.sum()), int(on.sum())
        common = math.lcm(a, b)
        proportions.append(np.stack((off * (common // a), on * (common // b))))
        divisor *= common
    total = _contract_state_weights(marginal, proportions)
    _dyadic.replace(cause, near, total, divisor)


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
    background_state = sum(
        int(current_state[w]) << k for k, w in enumerate(background_indices)
    )

    cause_weights_by_earliest: dict[tuple[int, ...], np.ndarray] = {}
    for j, unit in enumerate(units):
        sequence_dist = _sequence_distributions_of(substrate, units, j, patron)
        probabilities = _unit_macro_probabilities(sequence_dist, unit)
        by_unit = _group_inputs(probabilities, blocks, background_indices)

        earliest = tuple(micro_history[len(micro_history) - unit.micro_grain])
        cause_weights = cause_weights_by_earliest.get(earliest)
        if cause_weights is None:
            cause_weights = _background_weights_cause(
                factored, system_indices, earliest, scaled=bool(background_indices)
            )
            cause_weights_by_earliest[earliest] = cause_weights

        # Effects condition on today's background. With no background its
        # sole posterior weight is one, so causes use the same contraction.
        effect = _contract_state_weights(
            by_unit[..., background_state], unit_proportions
        )
        factors_effect.append(effect)
        if background_indices:
            # Sum over a contiguous last axis for pairwise accumulation.
            marginal = np.multiply(by_unit, cause_weights, order="C").sum(axis=-1)
            cause = _contract_state_weights(marginal, unit_proportions)
            _unscale_cause(cause, by_unit, units, factored, system_indices, earliest)
            factors_cause.append(cause)
        else:
            factors_cause.append(effect)
    return (
        FactoredTPM(factors=factors_cause),
        FactoredTPM(factors=factors_effect),
    )
