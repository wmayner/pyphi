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

The calculation uses exact integers, and each probability is rounded only once, at the
end. With floats, two probabilities that are equal could come out slightly different.
A partition that changes nothing would then seem to make a difference, and φₛ would be
a tiny number instead of 0. Floats are used only for units that would need too large a
table of integers.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from functools import partial
from itertools import chain
from itertools import pairwise
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import exceptions
from pyphi import utils
from pyphi import validate
from pyphi._units import is_sequence
from pyphi.cache import ObjectCache
from pyphi.conf import config
from pyphi.core.tpm import _dyadic
from pyphi.core.tpm import marginalization
from pyphi.core.tpm._support import require_predecessor
from pyphi.macro.units import MacroUnit

if TYPE_CHECKING:
    from pyphi.substrate import Substrate

_CONSTRUCTION_CACHE = ObjectCache("macro.construction")


def _cached(function, substrate, *args):
    """Return ``function(substrate, *args)``, from the cache if it is there.

    ``config.infrastructure.cache_macro_construction`` turns the cache off.
    """
    if not config.infrastructure.cache_macro_construction:
        return function(substrate, *args)
    return _CONSTRUCTION_CACHE.get(
        substrate, (function.__name__, *args), partial(function, substrate, *args)
    )


def _system_micro_indices(units) -> tuple[int, ...]:
    """``U^S``: the sorted union of the units' micro constituents."""
    return tuple(sorted({i for unit in units for i in unit.micro_constituents}))


def _micro_inputs(substrate: Substrate, i: int) -> tuple[int, ...]:
    """Return the units whose states make a difference to a micro unit's next state."""
    return substrate.factored_tpm._essential().parents(i)


def _micro_table(substrate: Substrate, i: int, exact: bool) -> NDArray[Any]:
    """Return a micro unit's transition probabilities, or integers proportional to them.

    There is one axis for each of its :func:`_micro_inputs`, and a last one for its next
    state.
    """
    table = substrate.factored_tpm._essential().compact_factor(i)
    # Divide each row by its sum. Otherwise small deviations from 1 would add up in
    # products of many probabilities.
    table = table / table.sum(axis=-1, keepdims=True)
    if exact:
        # The larger probability is 1 minus the smaller, so that all rows have the same
        # sum. An input that makes no difference then has no effect at all.
        smaller, one = _dyadic.integers(table.min(axis=-1, keepdims=True))
        table = np.where(table <= table[..., ::-1], smaller, one - smaller)
    return utils.np_immutable(table)


def _mapping_tables(substrate: Substrate, unit: MacroUnit, exact: bool):
    """Return the tables of :meth:`MacroUnit._state_tables` as integers or floats."""
    dtype = object if exact else np.float64
    tables = unit._state_tables(substrate.size)
    return [(table.astype(dtype, order="C"), labels) for table, labels in tables]


def _from_micro_states(
    substrate: Substrate,
    unit: MacroUnit,
    apportioned: tuple[tuple[int, tuple[int, ...]], ...],
    exact: bool,
) -> tuple[NDArray[Any], tuple[int, ...]]:
    """Return the probability of a unit's next state for each micro state before it.

    This is the sum in Eq. 35 over the sequences of Eq. 31. It is taken over the micro
    states at one update after the other, from the last to the first.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    unit : MacroUnit
        The unit.
    apportioned : tuple of tuple
        The background units that are apportioned to any unit of the system, each with
        the micro units that it responds to.
    exact : bool
        Whether to compute with integers.

    Returns
    -------
    table : numpy.ndarray
        One axis for each micro unit in ``inputs``, and a last one for the unit's next
        state. The entries are proportional to the probabilities.
    inputs : tuple of int
        The micro units whose states make a difference, in ascending order.

    Raises
    ------
    pyphi.exceptions.IntractableMacroTransitionError
        If a table would be too large.
    """
    n = substrate.size
    responds_to = dict(apportioned)

    @cache
    def response(i: int) -> tuple[tuple[int, ...], NDArray[Any]]:
        """The inputs that micro unit ``i`` responds to, and its probabilities."""
        inputs = _micro_inputs(substrate, i)
        table = _cached(_micro_table, substrate, i, exact)
        if i in unit.micro_constituents:  # Eq. 27
            return inputs, table
        # The other inputs are averaged out, as if they were noise (Eqs. 28-29).
        kept = tuple(p for p in inputs if p in responds_to.get(i, ()))
        noise = tuple(k for k, p in enumerate(inputs) if p not in kept)
        return kept, table.sum(axis=noise) if exact else table.mean(axis=noise)

    tables = _mapping_tables(substrate, unit, exact)
    stride = n + len(unit._nested_units)
    state = tables[-1][1][-1]
    for time in range(unit.micro_grain, 0, -1):
        now = time * stride
        after = {u for _, labels in tables for u in labels if now <= u < now + n}
        for u in sorted(after):
            inputs, table = response(u - now)
            tables.append((table, (*(now - stride + p for p in inputs), u)))
        # First sum over the states of the micro units, and then over those of nested
        # units after this update and the one before. This order keeps the tables small.
        labels = {u for _, own in tables for u in own}
        try:
            for drop in (range(now, now + n), range(now - stride + n, state)):
                tables = marginalization._eliminate(tables, labels.difference(drop))
        except exceptions.IntractableCauseInversionError as error:
            raise exceptions.IntractableMacroTransitionError(
                "the transition probabilities of a macro unit with micro constituents "
                f"{unit.micro_constituents} and micro grain {unit.micro_grain} need too "
                "large a table"
            ) from error
    table, (*inputs, _) = marginalization._multiply(tables)
    return utils.np_immutable(table), tuple(inputs)


def _last_state_counts(
    substrate: Substrate, unit: MacroUnit, sites: tuple[int, ...], exact: bool
) -> NDArray[Any]:
    """Return how often micro units end in each state, for each state of a macro unit.

    The entries are proportional to the number of sequences of micro states (Eqs.
    38-39).

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    unit : MacroUnit
        The macro unit.
    sites : tuple of int
        Some of its micro constituents, in ascending order.
    exact : bool
        Whether to compute with integers.

    Returns
    -------
    numpy.ndarray
        The rows are for the joint states of ``sites`` after the last micro update, the
        columns for the state of the macro unit.
    """
    tables = _mapping_tables(substrate, unit, exact)
    stride = substrate.size + len(unit._nested_units)
    last = [unit.micro_grain * stride + i for i in sites]
    state = tables[-1][1][-1]
    counts, labels = marginalization._multiply(
        marginalization._eliminate(tables, {*last, state})
    )
    # If a micro state makes no difference, the counts are the same for both.
    counts = counts.reshape([2 if u in labels else 1 for u in (*last, state)])
    counts = np.broadcast_to(counts, (2,) * counts.ndim).reshape(-1, 2)
    return utils.np_immutable(counts)


def _background_weights(
    substrate: Substrate,
    observed: tuple[int, ...],
    background: tuple[int, ...],
    exact: bool,
) -> NDArray[Any]:
    """Return the probability of each past state of some background units (Eq. 34).

    It is conditional on the next state of the whole substrate, ``observed``, with a
    uniform prior. There is one axis for each unit in ``background``. The entries are
    proportional to the probabilities.

    Raises
    ------
    pyphi.exceptions.StateUnreachableBackwardsError
        If no past state leads to ``observed``.
    pyphi.exceptions.IntractableCauseInversionError
        If a table would be too large, or the probabilities are too small for floats.
    """
    require_predecessor(substrate.factored_tpm, observed)
    inputs = [_micro_inputs(substrate, i) for i in range(substrate.size)]
    # The states of the other units multiply every probability by the same factor.
    tables = [
        (_cached(_micro_table, substrate, i, exact)[..., observed[i]], inputs[i])
        for i in _dyadic.connected_outputs(inputs, background)
    ]
    if not tables:
        return np.ones((), dtype=object if exact else np.float64)
    weights, _ = marginalization._multiply(
        marginalization._eliminate(tables, background)
    )
    if not exact and weights.max() < 1e-250:
        raise exceptions.IntractableCauseInversionError(
            f"every past state leads to {observed} with a probability too small for "
            "floating-point arithmetic, and exact integers would need too large a table"
        )
    return utils.np_immutable(weights)


def _from_unit_states(
    substrate: Substrate,
    units: tuple[MacroUnit, ...],
    j: int,
    history: tuple[tuple[int, ...], ...],
    exact: bool,
) -> NDArray[np.float64]:
    """Return the probability of unit ``j``'s next state for each state of the system.

    The probabilities for each micro state are averaged over the states of the
    background (Eqs. 32-34) and over the micro states that correspond to each state of
    the units (Eqs. 37-40).

    Returns
    -------
    numpy.ndarray
        The factor of the cause TPM and that of the effect TPM, or a single one if they
        are the same. Each has one axis for each unit, and a last one for the next state
        of unit ``j``.
    """
    unit = units[j]
    apportioned = ()
    if unit.micro_grain > 1:  # The background's response takes one update.
        apportioned = tuple(
            sorted(
                (w, source.micro_constituents + source.background_apportionment)
                for source in units
                for w in source.background_apportionment
            )
        )
    table, inputs = _cached(_from_micro_states, substrate, unit, apportioned, exact)
    used = [tuple(i for i in u.micro_constituents if i in inputs) for u in units]
    background = tuple(i for i in inputs if i not in chain(*used))
    earliest = history[len(history) - unit.micro_grain]
    weights = _cached(_background_weights, substrate, earliest, background, exact)

    # Group the inputs by unit, after those in the background.
    order = (inputs.index(i) for i in chain(background, *used))
    table = table.transpose(*order, -1)
    effect = table[tuple(history[-1][i] for i in background)]
    tables = effect[..., np.newaxis]
    if background:  # Otherwise, the two TPMs are the same.
        cause = weights.ravel() @ table.reshape(weights.size, -1)
        tables = np.stack([cause.reshape(effect.shape), effect], axis=-1)
    for source, sites in zip(units, used, strict=True):
        counts = _cached(_last_state_counts, substrate, source, sites, exact)
        # The first axis is for the source's micro states. Its state becomes the last.
        tables = tables.reshape(len(counts), -1).T @ counts
    tables = tables.reshape(2, -1, *(2,) * len(units))
    tables = np.moveaxis(tables, (1, 0), (0, -1))
    # For integers, this is the only step that rounds.
    return np.asarray(tables / tables.sum(axis=-1, keepdims=True), dtype=np.float64)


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
    if isinstance(micro_history, (bytes, Mapping)) or not is_sequence(micro_history):
        # The message for a state that is not a sequence, as analyze gives.
        validate.state_length(micro_history, substrate.size)  # pyright: ignore[reportArgumentType]
        raise ValueError("micro_history must be a state or a sequence of states")
    history: tuple[Any, ...] = (
        micro_history if isinstance(micro_history, tuple) else tuple(micro_history)
    )
    if history and not is_sequence(history[0]):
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
    n = substrate.size
    states: list[tuple[int, ...]] = []
    for entry in history:
        if (
            not is_sequence(entry)
            or len(entry) != n
            or any(is_sequence(v) for v in entry)
        ):
            raise ValueError(
                f"each history entry must be a binary universe state of "
                f"length {n}; got {entry}"
            )
        try:
            indices = validate._coerce_state(entry, substrate.state_space)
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
    pyphi.exceptions.IntractableMacroTransitionError
        If the transition probabilities of a macro unit need too large a table.
    pyphi.exceptions.IntractableCauseInversionError
        If averaging over the background needs too large a table. Also if every state of
        the background is so improbable that floats cannot represent it, and a table of
        exact integers would be too large.

    Notes
    -----
    For each macro unit, only the last states of ``micro_history`` are used, as many as
    its micro grain. For the cause TPM, the background is averaged over its states one
    update before the first of these.

    Each probability is the exact result for the TPM of the micro units, rounded once.
    The exception is a macro unit for which this would need a table of more than 2¹⁸
    integers. Its probabilities are computed with floats. They then have the usual
    rounding errors, and one that is below about 10⁻³⁰⁰ can become 0.
    """
    units = tuple(units)
    _validate_units(substrate, units)
    history = _normalize_history(units, substrate, micro_history)
    return _macro_tpms(substrate, units, history)


def _macro_tpms(substrate, units, micro_history, unit_labels=None):
    """Compute :func:`macro_tpms` for units and a history that are known to be valid."""
    causes = []
    effects = []
    for j in range(len(units)):
        try:
            tables = _from_unit_states(substrate, units, j, micro_history, exact=True)
        except (
            exceptions.IntractableMacroTransitionError,
            exceptions.IntractableCauseInversionError,
        ):
            tables = _from_unit_states(substrate, units, j, micro_history, exact=False)
        causes.append(tables[0])
        effects.append(tables[-1])
    n = len(units)
    parents = [tuple(range(n))] * n
    cause, effect = (
        substrate.factored_tpm._derive(
            factors, parents, ((0, 1),) * n, unit_labels, keep_labels=False
        )
        for factors in (causes, effects)
    )
    return cause, effect
