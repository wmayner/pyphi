# pyright: strict
"""Purviews over which the transition probabilities make φ zero.

Averaging an input can remove a dependence that the connectivity declares.
An XOR unit with one averaged input, for example, reveals nothing about the
inputs that remain. This module finds the pairs of a mechanism and a purview
for which that happens to enough connections that φ is zero in every
specified state. The purview search leaves these purviews out before it computes
any repertoire (:func:`candidate_purviews`).

The factorization of a partitioned repertoire has *targets* (purview units
for effects, mechanism units for causes) and *sources* (the units on the
other side). Each target's likelihood is averaged uniformly over its inputs
outside the pair. A target depends on a source if that average changes with
the source while the other sources are held fixed. With a link for every
dependence, φ is zero if

1. a mechanism unit has no link, or
2. the links form two or more separate groups.

In both cases some disintegrating partition (Albantakis et al. 2023, Eq. 38)
severs only pairs without a link. It leaves every target's likelihood
unchanged, so φ over it is zero.

A purview unit without a link is different. No disintegrating partition keeps
the whole mechanism in one part with a proper subset of the purview, so
severing that unit also severs links, and φ can be positive.

Notes
-----
Write a likelihood as integers with a common divisor and replace the values
along each input axis with their sum and their differences from the first
state. An entry that takes differences on the inputs S and sums elsewhere is
nonzero for some choice of differences exactly when the inputs in S interact.
With the inputs R retained, the average depends on a source if and only if
the source belongs to such a set S within R. The arithmetic is exact, so no
tolerance enters.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import connectivity as _connectivity
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm import _dyadic
from pyphi.direction import Direction
from pyphi.types import Purview

from . import _kernels
from . import _partition_scores

MAX_UNITS = 62
"""Largest system to test. Its subsets fit in a signed 64-bit mask."""

MAX_CELLS = 1 << 16
"""Largest likelihood table to transform. A larger one is taken to depend on
every declared input."""

_BLOCK = 1 << 16
"""Number of candidate purviews tested together."""

type _Masks = NDArray[np.int64]
type Reads = tuple[tuple[int, ...], _Masks | None]
"""The system positions of the inputs that change a likelihood, and the
sources it depends on for every subset of them that is retained. The second
entry is None for a table above :data:`MAX_CELLS`."""


def applies(system: Any) -> bool:
    """Whether the configuration lets purviews with certain φ = 0 be left out.

    This requires the generalized intrinsic difference over all joint partitions,
    with the minimum partition chosen by φ or normalized φ. The purviews must be
    ranked by one of these too, so that a purview with φ = 0 never displaces one
    with positive φ.
    """
    from . import _mechanism_mip

    return (
        len(system.unit_indices) <= MAX_UNITS
        and _mechanism_mip.certifies_zeros()
        and _kernels.supports(system)
    )


def _likelihoods(
    system: Any, tables: _kernels.FactorTables, unit: int, direction: Direction
) -> list[NDArray[np.object_]]:
    """Collect every integer likelihood from which φ may be computed.

    The rounded table of a cause can lose a dependence that the exact
    evaluation recovers from the counts before a background is averaged, or from
    the likelihood before it underflows.
    """
    if direction == Direction.EFFECT:
        return [
            _dyadic.integers(tables.effect_likelihood(unit, letter))[0]
            for letter in range(tables.alphabet_sizes[unit])
        ]
    found = [_dyadic.integers(tables.cause_likelihood(unit))[0]]
    if unit in tables.cause_counts:
        counts = tables.cause_counts[unit]
    else:
        counts = _partition_scores.background_counts(
            system, unit, tables.cause_inputs[unit]
        )
        tables.cause_counts[unit] = counts
    if counts is not None:
        found.append(counts[0])
    if unit in tables.cause_tails:
        mantissas, exponents = tables.cause_tails[unit]
        shifts = exponents.astype(object) - int(exponents.min())
        found.append(_dyadic.integers(mantissas)[0] << shifts)
    return found


def _interactions(likelihood: NDArray[np.object_]) -> NDArray[np.bool_]:
    """Find the sets of inputs that interact, indexed by bitmask over the axes."""
    table = likelihood
    for axis in range(table.ndim):
        rows = np.moveaxis(table, axis, 0)
        rows = np.concatenate((rows.sum(axis=0, keepdims=True), rows[1:] - rows[:1]))
        table = np.moveaxis(rows, 0, axis)
    present = np.zeros(1 << table.ndim, dtype=np.bool_)
    index = np.zeros(1, dtype=np.int64)
    for axis, position in enumerate(np.nonzero(table)):
        index = index + ((position > 0).astype(np.int64) << axis)
    present[index] = True
    return present


def _compute_reads(
    system: Any, tables: _kernels.FactorTables, unit: int, direction: Direction
) -> Reads:
    inputs = (
        tables.effect_inputs if direction == Direction.EFFECT else tables.cause_inputs
    )[unit]
    slot = {u: i for i, u in enumerate(tables.units)}
    # Check the size before converting any cell to a Python integer. Treating
    # all inputs as active can only make the test less selective.
    if math.prod(tables.alphabet_sizes[u] for u in inputs) > MAX_CELLS:
        return tuple(slot[u] for u in inputs), None
    laws = _likelihoods(system, tables, unit, direction)
    # Drop the inputs that change nothing whatever the others do. A dense
    # declaration of a sparse rule then costs no more than the rule.
    active = [
        axis
        for axis in range(len(inputs))
        if any(np.any(law != law.take([0], axis=axis)) for law in laws)
    ]
    if not active:
        return (), np.zeros(1, dtype=np.int64)
    positions = tuple(slot[inputs[axis]] for axis in active)
    index = tuple(slice(None) if a in active else 0 for a in range(len(inputs)))
    laws = [np.asarray(law[index], dtype=object) for law in laws]
    present = np.logical_or.reduce([_interactions(law) for law in laws])
    reads = np.zeros(1 << len(active), dtype=np.int64)
    subsets = np.arange(len(reads), dtype=np.int64)
    for axis, position in enumerate(positions):
        reads |= np.where(present & ((subsets >> axis) & 1 == 1), 1 << position, 0)
    # A source matters if it belongs to any interacting set that is retained.
    for axis in range(len(active)):
        pairs = reads.reshape(-1, 2, 1 << axis)
        pairs[:, 1] |= pairs[:, 0]
    reads.setflags(write=False)
    return positions, reads


def _links(
    system: Any,
    unit: int,
    direction: Direction,
    retained: _Masks,
    tables: _kernels.FactorTables,
) -> _Masks:
    """Return the sources that a target depends on for each retained set."""
    key = direction, unit
    found = tables.dependence.get(key)
    if found is None:
        found = _compute_reads(system, tables, unit, direction)
        tables.dependence[key] = found
    positions, reads = found
    if reads is None:
        return retained & sum(1 << p for p in positions)
    index = np.zeros_like(retained)
    for axis, position in enumerate(positions):
        index |= ((retained >> position) & 1) << axis
    return reads[index]


def certain_zeros(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: _Masks,
) -> NDArray[np.bool_]:
    """Find the purviews over which φ is zero in every specified state.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`applies` holds.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism units.
    purviews : numpy.ndarray
        Purviews as bitmasks over positions in ``system.unit_indices``.

    Returns
    -------
    numpy.ndarray
        True where φ is certainly zero. False decides nothing.
    """
    tables = _kernels.factor_tables(system)
    units = tables.units
    slot = {u: i for i, u in enumerate(units)}
    mech_mask = sum(1 << slot[u] for u in mechanism)
    whole = np.array([mech_mask], dtype=np.int64)
    if direction == Direction.EFFECT:
        spanned = int(np.bitwise_or.reduce(purviews, initial=0))
        links = [
            np.where(
                (purviews >> i) & 1 == 1,
                _links(system, u, direction, whole, tables),
                0,
            )
            for i, u in enumerate(units)
            if (spanned >> i) & 1
        ]
    else:
        links = [_links(system, u, direction, purviews, tables) for u in mechanism]
    linked = np.zeros_like(purviews)
    for link in links:
        linked |= link
    if direction == Direction.EFFECT:
        zero = linked != whole
    else:
        zero = np.logical_or.reduce([link == 0 for link in links])
    # Grow one group of sources from the first link. Any source that stays
    # outside it belongs to a separate group.
    group = np.zeros_like(purviews)
    for link in links:
        group = np.where(group == 0, link, group)
    while True:
        grown = group
        for link in links:
            grown = np.where(link & grown != 0, link | grown, grown)
        if np.array_equal(grown, group):
            return np.asarray(zero | (group != linked), dtype=np.bool_)
        group = grown


def _unlinked_effect_max(tables: _kernels.FactorTables, unit: int) -> float:
    """Return ``max_z p_e(z | ∅)`` for one unit without building its subset table."""
    likelihood = tables.effect_likelihood
    n = likelihood(unit, 0).size
    if n > MAX_CELLS:
        # An oversize table can be unlinked by connectivity alone. Avoid
        # summing it or guessing the probability used to scale state gaps.
        return math.nan
    return min(
        1.0,
        max(
            math.fsum(likelihood(unit, letter).reshape(-1)) / n
            for letter in range(tables.alphabet_sizes[unit])
        ),
    )


def purview_extensions(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[Purview],
) -> dict[int, tuple[int, float]]:
    """Map each purview with unlinked units to its linked core and scale factor.

    When a purview ``Z`` splits into linked units ``Z_0`` and unlinked units
    ``F``, every disintegrating partition ``θ`` of ``(M, Z)`` restricts to a
    disintegrating partition ``θ|_{Z_0}`` of ``(M, Z_0)`` with
    ``φ(M, Z, z, θ) = p(z_F) · φ(M, Z_0, z_0, θ|_{Z_0})``. The maximum possible φ
    over ``θ`` is at most that over ``θ|_{Z_0}`` plus a constant ``Δ``, and equals
    this sum when ``F`` joins the part with no mechanism units. If the minimum
    partition is chosen by φ or normalized φ, this gives the bound in
    :mod:`pyphi.formalism.iit4._purview_extensions` for each fixed state. Changing
    the specified state can break the bound.

    Parameters
    ----------
    system : pyphi.system.System
        A system supported by the factor tables with at most :data:`MAX_UNITS`
        units.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism units.
    purviews : Sequence[tuple[int, ...]]
        Candidate purviews in search order.

    Returns
    -------
    dict[int, tuple[int, float]]
        ``index -> (core_index, factor)`` for every purview at ``index`` in
        ``purviews`` that has both linked units (whose core purview also
        appears in ``purviews``, at ``core_index``) and at least one unlinked
        purview unit. ``factor`` is ``max_{z_F} p_e(z_F | ∅)`` for effects and
        ``1 / |Ω_F|`` for causes.
    """
    if (
        len(purviews) <= 1
        or not mechanism
        or direction not in (Direction.CAUSE, Direction.EFFECT)
    ):
        return {}
    tables = _kernels.factor_tables(system)
    units = tables.units
    if len(units) > MAX_UNITS:
        return {}
    slot = {u: i for i, u in enumerate(units)}
    bits = {u: 1 << i for u, i in slot.items()}
    try:
        mech_mask = sum(map(bits.__getitem__, mechanism))
        masks = np.array(
            [sum(map(bits.__getitem__, z)) for z in purviews], dtype=np.int64
        )
    except KeyError:
        # Leave invalid candidates to the ordinary validation path.
        return {}

    if direction == Direction.EFFECT:
        whole = np.array([mech_mask], dtype=np.int64)
        spanned = int(np.bitwise_or.reduce(masks, initial=0))
        linked_purview = 0
        for i, u in enumerate(units):
            if (spanned >> i) & 1 and _links(system, u, direction, whole, tables)[0]:
                linked_purview |= 1 << i
        core_masks = masks & linked_purview
    else:
        linked = np.zeros_like(masks)
        for u in mechanism:
            linked |= _links(system, u, direction, masks, tables)
        core_masks = masks & linked

    free_masks = masks ^ core_masks
    is_ext = (core_masks != 0) & (free_masks != 0)
    core_pos: dict[int, int] = {}
    if is_ext.any():
        core_indices = np.flatnonzero((free_masks == 0) & (core_masks != 0))
        for idx in core_indices.tolist():
            core_pos.setdefault(int(masks[idx]), idx)
    if not core_pos:
        return {}

    ext_indices = np.flatnonzero(is_ext)
    ext_cores = core_masks[ext_indices]
    ext_free = free_masks[ext_indices]
    spanned_free = int(np.bitwise_or.reduce(ext_free))

    alphas = np.ones(len(ext_indices), dtype=np.float64)
    for i, u in enumerate(units):
        if (spanned_free >> i) & 1:
            unit_factor = (
                1.0 / tables.alphabet_sizes[u]
                if direction == Direction.CAUSE
                else _unlinked_effect_max(tables, u)
            )
            alphas = np.where((ext_free >> i) & 1, alphas * unit_factor, alphas)

    result: dict[int, tuple[int, float]] = {}
    for idx, cm, alpha in zip(
        ext_indices.tolist(), ext_cores.tolist(), alphas.tolist(), strict=True
    ):
        core_idx = core_pos.get(cm)
        if core_idx is not None and math.isfinite(alpha):
            result[idx] = (core_idx, alpha)
    return result


def _canonical(purviews: Iterable[Purview]) -> tuple[Purview, ...]:
    return tuple(sorted(purviews, key=lambda units: (len(units), units)))


def _named_purviews(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Iterable[Purview],
) -> tuple[tuple[Purview, ...], bool]:
    connected = ra.potential_purviews(system, direction, mechanism, purviews)
    if not connected:
        return connected, False
    slot = {u: i for i, u in enumerate(system.unit_indices)}
    masks = np.array([sum(1 << slot[u] for u in z) for z in connected], dtype=np.int64)
    zero = certain_zeros(system, direction, mechanism, masks)
    if not zero.any():
        return connected, False
    return tuple(z for z, skip in zip(connected, zero, strict=True) if not skip), True


def candidate_purviews(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Iterable[Purview] | None = None,
) -> tuple[tuple[Purview, ...], bool]:
    """Return the purviews that could be the cause or effect of a mechanism.

    Parameters
    ----------
    system : pyphi.system.System
        A system for which :func:`applies` holds.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism : tuple[int, ...]
        The mechanism units.
    purviews : Iterable[tuple[int, ...]], optional
        Restrict the candidates to these purviews.

    Returns
    -------
    purviews : tuple[tuple[int, ...], ...]
        :func:`~pyphi.core.repertoire_algebra.potential_purviews` without the
        purviews that :func:`certain_zeros` finds, in the same order.
    skipped : bool
        Whether any of those potential purviews were left out.

    Notes
    -----
    :func:`~pyphi.core.repertoire_algebra.potential_purviews` also leaves out a
    purview with a unit that has no connection with the mechanism. φ over it can be
    positive, but is at most φ over the purview without that unit, so the largest φ
    is still found. Such a purview is not counted in the purview margin, and a tie
    with it is not reported.

    Without an explicit list, subsets are tested as bitmasks and only those that
    remain become tuples. A mechanism with φ = 0 over nearly every purview then
    needs little memory.
    """
    if purviews is not None:
        return _named_purviews(system, direction, mechanism, purviews)
    if not mechanism:
        return (), False
    # A distinction asks for the effect candidates before its cause search
    # and again for the effect search.
    recent = _kernels.factor_tables(system).candidates
    found = recent.get(direction)
    if found is None or found[0] != mechanism:
        found = mechanism, _all_candidates(system, direction, mechanism)
        recent[direction] = found
    return found[1]


def _all_candidates(
    system: Any, direction: Direction, mechanism: tuple[int, ...]
) -> tuple[tuple[Purview, ...], bool]:
    cm = ra._effective_cm(system)  # pyright: ignore[reportPrivateUsage]
    units: tuple[int, ...] = tuple(system.unit_indices)
    reachable = ra.reachable_units(cm, direction, mechanism, units)
    if not reachable:
        return (), False
    source, target = direction.order(mechanism, reachable)
    if _connectivity.block_reducible(cm, source, target):
        return (), False
    slot = {u: i for i, u in enumerate(units)}

    def purview(mask: int) -> Purview:
        return tuple(u for axis, u in enumerate(reachable) if (mask >> axis) & 1)

    count = 1 << len(reachable)
    kept: list[int] = []
    skipped = False

    def connected(candidates: Iterable[Purview]) -> list[Purview]:
        return ra.irreducible_purviews(cm, direction, mechanism, candidates)

    # Start with the largest masks. A skipped purview counts as a rival
    # only if it passes the connectivity test. Keep at most one block of
    # rejected masks in memory while looking for such a witness.
    for start in reversed(range(1, count, _BLOCK)):
        local = np.arange(start, min(start + _BLOCK, count), dtype=np.int64)
        masks = np.zeros_like(local)
        for axis, unit in enumerate(reachable):
            masks |= ((local >> axis) & 1) << slot[unit]
        zero = certain_zeros(system, direction, mechanism, masks)
        kept.extend(local[~zero].tolist())
        if not skipped:
            skipped = any(
                connected((purview(int(mask)),)) for mask in reversed(local[zero])
            )
    if len(kept) == count - 1:
        return ra.potential_purviews(system, direction, mechanism), False

    return _canonical(connected(purview(mask) for mask in kept)), skipped
