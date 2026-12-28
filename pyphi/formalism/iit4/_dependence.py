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
from pyphi.conf import config
from pyphi.core import repertoire_algebra as ra
from pyphi.core.tpm import _dyadic
from pyphi.direction import Direction
from pyphi.types import Purview

from . import _kernels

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

    A partition that changes nothing proves that φ is zero if all joint partitions are
    compared by the generalized intrinsic difference, and the minimum partition is chosen
    by φ or normalized φ. The purviews must be ranked by one of these too, so that a
    purview with φ = 0 never displaces one with positive φ.
    """
    from pyphi import resolve_ties

    from . import _mechanism_mip
    from . import _purview_search

    iit = config.formalism.iit
    leaders = resolve_ties.POSITIVE_BEATS_ZERO
    return (
        len(system.unit_indices) <= MAX_UNITS
        and _mechanism_mip.config_uses_fast_mechanism_kernel()
        and not leaders.isdisjoint(_mechanism_mip.partition_rules()[:1])
        and _purview_search.ranks_purviews()
        and not leaders.isdisjoint(_purview_search.rules(iit.purview_tie_resolution)[:1])
        and _kernels.supports(system)
    )


def _likelihoods(
    system: Any, tables: _kernels.FactorTables, unit: int, direction: Direction
) -> list[NDArray[np.object_]]:
    """Return the likelihood of each state of a target in integers.

    A cause has only the current state. The integers have one axis for each input, with a
    single entry if the likelihood doesn't change along it.
    """
    effect = direction == Direction.EFFECT
    inputs = (tables.effect_inputs if effect else tables.cause_inputs)[unit]
    laws: list[NDArray[np.object_]] = []
    for state in range(tables.alphabet_sizes[unit]) if effect else [None]:
        cells, _ = _kernels.exact_likelihood(system, direction, unit, state)
        if cells.dtype != object:
            varies = [np.any(cells != cells.take([0], i)) for i in range(cells.ndim)]
            cells = cells[tuple(slice(None if varied else 1) for varied in varies)]
            cells, _ = _dyadic.integers(cells)
        others = tuple(range(len(inputs), cells.ndim))
        laws.append(np.asarray(cells.sum(axis=others), dtype=object))
    return laws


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


def linked_positions(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purviews: Sequence[Purview],
) -> list[tuple[int, ...]]:
    """Return the positions in each purview of the units linked with the mechanism.

    An effect purview unit is linked if its likelihood depends on the mechanism, once the
    inputs outside the mechanism are averaged. A cause purview unit is linked if the
    likelihood of some mechanism unit depends on it, once the inputs outside the purview
    are averaged.

    The state of the other units changes φ only through the selectivity, which is
    multiplied by the probability of that state. φ over every partition is therefore the
    same for two states of a purview that differ only in units that aren't linked and
    have the same selectivity.
    """
    everything = [tuple(range(len(purview))) for purview in purviews]
    if not purviews or len(system.unit_indices) > MAX_UNITS:
        return everything
    tables = _kernels.factor_tables(system)
    bits = {unit: 1 << i for i, unit in enumerate(tables.units)}
    masks = np.array([sum(map(bits.__getitem__, z)) for z in purviews], dtype=np.int64)
    if direction == Direction.EFFECT:
        whole = np.array([sum(map(bits.__getitem__, mechanism))], dtype=np.int64)
        units = {unit for purview in purviews for unit in purview}
        linked = masks & sum(
            bits[u] for u in units if _links(system, u, direction, whole, tables)[0]
        )
    else:
        linked = np.zeros_like(masks)
        for unit in mechanism:
            linked |= _links(system, unit, direction, masks, tables)
    return [
        positions
        if mask == some
        else tuple(i for i in positions if bits[purview[i]] & some)
        for purview, positions, mask, some in zip(
            purviews, everything, masks.tolist(), linked.tolist(), strict=True
        )
    ]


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
    Without an explicit list, a purview with a unit that has no connection with the
    mechanism is left out too. φ over it can be positive, but is at most φ over the
    purview without that unit, so the largest φ is still found. Such a purview is not
    counted in the purview margin, and a tie with it is not reported.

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
    cm = system._effective_cm
    units: tuple[int, ...] = tuple(system.unit_indices)
    reachable = _connectivity.reachable_units(cm, direction, mechanism, units)
    connected = _connectivity.irreducibility_test(cm, direction, mechanism)
    # If φ is zero over all the units, it is zero over every set of them.
    if not connected(reachable):
        return (), False
    slot = {u: i for i, u in enumerate(units)}

    def purview(mask: int) -> Purview:
        return tuple(u for axis, u in enumerate(reachable) if (mask >> axis) & 1)

    count = 1 << len(reachable)
    kept: list[int] = []
    skipped = False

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
                connected(purview(int(mask))) for mask in reversed(local[zero])
            )
    if len(kept) == count - 1:
        return ra.potential_purviews(system, direction, mechanism), False

    return _canonical(filter(connected, map(purview, kept))), skipped
