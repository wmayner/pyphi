# pyright: strict
"""A faster search for a system partition with low φ, which can miss the minimum.

The exact search (:mod:`pyphi.formalism.iit4._system_mip`) ends at about 20 units. If
``config.formalism.iit.mip_search`` is ``"UPPER_BOUND"``, large systems are searched in
this way instead. Only some of the partitions are evaluated, and nothing is proved about
the others. Over the partition that is found, normalized φ is at least as large as over
the minimum partition for the same specified states, before the intrinsic-information
requirement. φ itself can also be smaller.

*A partition* is written as one integer for each unit. Units with the same integer form
a part. The remainder of the integer after division by three says which connections of
the part are cut: those from the other parts, those to them, or both (Albantakis et al.
2023, Eqs. 14-16).

*The search* looks for low integrated cause information and for low integrated effect
information separately, because φ is the smaller of both. It starts from many partitions,
the best of some simple ones and random ones. It changes each of them for as long as the
normalized value gets smaller: two parts become one, a unit goes to another part or
forms its own, or other connections of a part are cut. In each step every such change is
evaluated, and also some of the best ones together. This takes a table for each unit over
its own inputs only. So sparsely connected systems of 100 units can be searched in a few
seconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut

from . import _large_systems
from . import _system_mip
from . import _tables
from ._phi_terms import TargetFactors
from ._phi_terms import exact_phi
from ._phi_terms import information_lost
from ._phi_terms import rounding_error

MAX_EXACT_UNITS = 12
"""Systems with at most this many units are searched exactly. That takes no longer."""

SIMPLE_STARTS = 6
RANDOM_STARTS = 16
"""How many simple and random partitions the search starts from."""

SEED = 0
"""The seed of the random partitions."""

_INPUTS, _OUTPUTS, _BOTH = range(3)
"""What is cut: the connections of a part from the others, to the others, or both."""

_TOLERANCE = 1e-12
"""Relative difference up to which two values of φ count as equal."""

_MAX_COMBINED = 64
"""How many changes are made at once at most."""

_MAX_ENTRIES = 2**18
"""How many partitions are evaluated at a time, times the number of connections."""

type _Partitions = NDArray[np.int16]
"""One partition in each row, with one integer for each unit."""


def applies(n_units: int, scheme: str | None = None, measure: Any = None) -> bool:
    """Whether the minimum partition of a system is searched for in this way.

    Parameters
    ----------
    n_units : int
        The number of units in the system.
    scheme : str, optional
        The partition scheme. By default, the configured one.
    measure : callable, optional
        The measure of φₛ. By default, the configured one.
    """
    if (
        config.formalism.iit.mip_search != "UPPER_BOUND"
        or n_units == 1
        or not _tables.cover_system_partitions(scheme, measure)
    ):
        return False
    exact = _system_mip.solver(n_units, scheme, measure)
    return n_units > MAX_EXACT_UNITS or exact == "enumerated"


def find_system_mip(
    system: Any,
    states: Mapping[Direction, tuple[int, ...]],
) -> EdgeCut:
    """Find a partition of a system with low normalized φ.

    Parameters
    ----------
    system : pyphi.system.System
        A system of at least two units, without a partition.
    states : Mapping[Direction, tuple[int, ...]]
        The specified cause state, effect state or both.

    Returns
    -------
    DirectedSetPartition or TotalCut
        The best partition that was found. It need not be the minimum partition. If
        ``shortcircuit_sia`` is on, the search ends with a partition over which φ is
        zero.
    """
    iit = config.formalism.iit
    directions = [
        _DirectionPhi(system, direction, state) for direction, state in states.items()
    ]
    found: list[_Partitions] = []
    for row, phi, phi_of in _local_minima(directions):
        found.append(row)
        # numerics: exact — only a φ that may be zero ends the search.
        if iit.shortcircuit_sia and phi <= phi_of.rounding:
            partition = _partition(system, row)
            # numerics: exact — rounding can hide that φ is positive.
            if phi < -phi_of.rounding or phi_of.exact(partition.removed_edges()) <= 0:
                return partition
    rows = np.array(found)
    values = np.min([phi_of(rows) for phi_of in directions], axis=0)
    best = _least(*values)
    if iit.system_partition_include_total:
        total = min(phi_of.total() for phi_of in directions)
        if total <= values[1, best]:
            return TotalCut(tuple(system.unit_indices), unit_labels=system.unit_labels)
    return _partition(system, rows[best])


def _local_minima(
    directions: Sequence[_DirectionPhi],
) -> Iterator[tuple[_Partitions, float, _DirectionPhi]]:
    """Yield partitions that no single change improves in one of the directions.

    With each, φ in that direction is returned, and what computes it.
    """
    for starts in zip(*map(_starts, directions), strict=True):
        for phi_of, start in zip(directions, starts, strict=True):
            yield *_improved(start, phi_of), phi_of


def _improved(row: _Partitions, phi_of: _DirectionPhi) -> tuple[_Partitions, float]:
    """Change a partition for as long as normalized φ gets smaller."""
    before = phi_of(row[None])
    while True:
        changed = _changed(row, phi_of.linked)
        after = phi_of(changed)
        first = np.lexsort((-after[0], after[1]))[:_MAX_COMBINED]
        several = _combined(row, changed[first])
        partitions = np.concatenate([row[None], changed[first[:1]], several])
        values = np.concatenate([before, after[:, first[:1]], phi_of(several)], axis=1)
        best = _least(*values)
        if not best:
            return row, float(before[0, 0])
        row = _renumbered(partitions[best])
        # Normalized φ never gets larger, so that no partition comes twice.
        before = np.array([values[0, [best]], np.minimum(values[1, [best]], before[1])])


def _least(phi: NDArray[np.float64], normalized: NDArray[np.float64]) -> int:
    """Return where normalized φ is least, and among equal ones, where φ is largest."""
    least = normalized.min()
    tied = np.flatnonzero(normalized <= least + _TOLERANCE * abs(least))
    return int(tied[phi[tied].argmax()])


def _keeps(partitions: _Partitions) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return which units keep their outputs and lose their inputs, or the opposite.

    Connections from the first to the second are the only ones between parts that are
    not cut.
    """
    cut = partitions % 3
    return cut == _INPUTS, cut == _OUTPUTS


def _partition(system: Any, row: _Partitions) -> DirectedSetPartition:
    """Return a partition of a system."""
    sources, targets = _keeps(row)
    kept = (row[:, None] == row) | (sources[:, None] & targets)
    parts = [tuple(np.flatnonzero(row == part).tolist()) for part in np.unique(row)]
    return DirectedSetPartition(
        tuple(system.unit_indices),
        1 - kept,
        set_partition=sorted(parts),
        unit_labels=system.unit_labels,
    )


# ---- φ over many partitions ----


class _DirectionPhi:
    """Integrated cause or effect information of a system over many partitions at once.

    It is a sum of one term for each unit, which depends on the inputs that the unit
    keeps.

    Attributes
    ----------
    linked : numpy.ndarray
        1 if two units are the same or have a connection in either direction, else 0.
    strength : numpy.ndarray
        How much the probabilities change if only the connection from one unit (row) to
        another (column) is cut.
    rounding : float
        How far the sum can be from exact φ.
    exact : callable
        Returns exact φ, given the connections that are cut.
    """

    def __init__(
        self, system: Any, direction: Direction, state: tuple[int, ...]
    ) -> None:
        units = tuple(system.unit_indices)
        sizes = system.substrate.tpm.alphabet_sizes
        self._bits = np.log2([sizes[unit] for unit in units])
        factors = TargetFactors(system, direction, units, units, state)
        selectivity = _large_systems.selectivity(system, direction, state)
        found = [
            _lost_over_inputs(factors, target, selectivity)
            for target in range(len(units))
        ]
        self.linked = np.eye(len(units), dtype=np.float32)
        self.strength = np.zeros((len(units), len(units)))
        # The inputs of each unit, and what they add to the bitmask of those that it
        # keeps. A unit with few inputs is an input of itself that adds nothing.
        shape = len(units), max(len(inputs) for _, inputs in found)
        self._inputs = np.indices(shape)[0]
        self._bit = np.zeros(shape, dtype=np.intp)
        for target, (table, inputs) in enumerate(found):
            for place, source in enumerate(inputs):
                self._inputs[target, place] = source
                self._bit[target, place] = 1 << place
                self.linked[source, target] = self.linked[target, source] = 1
                # The entry for all inputs but this one.
                without = table[len(table) - 1 - (1 << place)]
                self.strength[source, target] = abs(without)
        # The terms of all units for every bitmask, and where those of each unit begin.
        tables = [table for table, _ in found]
        self._terms = selectivity * np.concatenate(tables)
        self._start = np.cumsum([0, *map(len, tables[:-1])])
        largest = np.array([np.abs(table).max() for table in tables])
        self.rounding = rounding_error(
            largest, selectivity, factors.roundings, factors.smallest()
        )
        self.exact = partial(
            exact_phi, system, direction, units, units, state, selectivity
        )

    def __call__(self, partitions: _Partitions) -> NDArray[np.float64]:
        """Return φ, before negative values are set to zero, and normalized φ.

        They are the two rows of the array.
        """
        step = max(1, _MAX_ENTRIES // (self._inputs.size + 3 * len(self._bits)))
        blocks = [
            self._evaluate(partitions[start : start + step])
            for start in range(0, len(partitions), step)
        ]
        phi, maximum = np.concatenate(blocks, axis=1)
        return np.array([phi, phi / maximum])

    def _evaluate(self, partitions: _Partitions) -> NDArray[np.float64]:
        """Return φ and the maximum possible φ over each partition."""
        n_units, n_partitions = len(self._bits), len(partitions)
        # With one partition in each column, this is several times faster.
        part = np.ascontiguousarray(partitions.T)
        sources, targets = _keeps(part)
        kept = part[self._inputs] == part[:, None]
        kept |= sources[self._inputs] & targets[:, None]
        kept_inputs = np.einsum("tip,ti->tp", kept, self._bit)
        phi = self._terms[self._start[:, None] + kept_inputs].sum(axis=0)
        # The maximum counts all pairs of units, connected or not, except those in the
        # same part and those from ``sources`` to ``targets``.
        place = part + (int(part.max()) + 1) * np.arange(n_partitions)
        size = np.bincount(place.reshape(-1))[place]
        together = self._bits @ size + (self._bits @ sources) * targets.sum(axis=0)
        return np.array([phi, n_units * self._bits.sum() - together])

    def total(self) -> float:
        """Return normalized φ over the partition that cuts every connection."""
        phi = float(self._terms[self._start].sum())
        return phi / float(len(self._bits) * self._bits.sum())


def _lost_over_inputs(
    factors: TargetFactors, target: int, selectivity: float
) -> tuple[NDArray[np.float64], tuple[int, ...]]:
    """Return how much less probable a unit's state gets, for each set of kept inputs."""
    table, inputs = factors.table_over_inputs(target)
    if not selectivity:
        # An impossible state makes φ zero over every partition.
        return np.zeros(len(table)), inputs

    def exact_ratio(_: int, kept: int) -> tuple[int, int]:
        sources = (1 << source for bit, source in enumerate(inputs) if kept >> bit & 1)
        return factors.ratio(target, sum(sources))

    return information_lost(table[None], exact_ratio)[0], inputs


# ---- the partitions to look at ----


def _starts(phi_of: _DirectionPhi) -> _Partitions:
    """Return the partitions from which the search starts."""
    strength = phi_of.strength
    groups = [
        _modules(strength + strength.T),
        _closed_groups(strength),
        _closed_groups(strength.T),
    ]
    simple = _divided(_in_two(np.concatenate(groups)))
    phi, normalized = phi_of(simple)
    simple = simple[np.lexsort((-phi, normalized))[:SIMPLE_STARTS]]
    n_units = len(phi_of.linked)
    # Every unit alone, without any connections or with those from every second unit.
    unit = np.arange(n_units)
    alone = 3 * unit + np.array([np.full(n_units, _BOTH), unit % 2])
    rng = np.random.default_rng(SEED)
    # Up to three parts, or up to six.
    n_parts = rng.choice([3, 6], size=(RANDOM_STARTS, 1))
    random = rng.integers(0, n_parts, size=(RANDOM_STARTS, n_units))
    return _divided(np.concatenate([simple, alone, random]).astype(np.int16))


def _modules(strength: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return groups of units that are strongly connected with each other.

    This is spectral partitioning. Strongly connected units have similar values in the
    first eigenvectors of the graph Laplacian. The groups are neighbors in the order of
    the second eigenvector, which separates two modules, or on the circle given by the
    second and the third, which divides a ring. Each unit alone is a group too.
    """
    n_units = len(strength)
    _, vectors = np.linalg.eigh(np.diag(strength.sum(axis=0)) - strength)
    x, y = vectors[:, 1], vectors[:, min(2, n_units - 1)]
    rank, place = (np.argsort(np.argsort(value)) for value in (x, np.arctan2(y, x)))
    first, length = np.indices((n_units, n_units // 2)).reshape(2, -1, 1)
    return np.concatenate(
        [(place - first) % n_units <= length, rank < np.arange(1, n_units)[:, None]]
    )


def _closed_groups(strength: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Return groups of units that no strong connection leaves.

    Strong connections can enter such a group, unlike those of :func:`_modules`. Each
    consists of the units that one unit reaches over connections of a certain strength.
    """
    n_units = len(strength)
    # How strong the weakest connection is on the best path from one unit to another.
    width = strength.copy()
    np.fill_diagonal(width, np.inf)
    for unit in range(n_units):
        width = np.maximum(width, np.minimum(width[:, [unit]], width[unit]))
    reached = width[:, None] >= width[:, :, None]
    # Each group once. For 100 units, numpy.unique would take half a second for this.
    different = dict.fromkeys(map(bytes, reached.reshape(-1, n_units)))
    return np.frombuffer(b"".join(different), dtype=np.bool_).reshape(-1, n_units)


def _in_two(groups: NDArray[np.bool_]) -> _Partitions:
    """Return the partitions into each group and the rest, in all three directions."""
    group = np.array([[_INPUTS], [_OUTPUTS], [_BOTH]])
    rest = np.array([[_OUTPUTS], [_INPUTS], [_BOTH + 3]])
    partitions = np.where(groups[:, None], group, rest).astype(np.int16)
    return partitions.reshape(-1, groups.shape[1])


def _divided(partitions: _Partitions) -> _Partitions:
    """Leave out rows with only one part."""
    return partitions[(partitions != partitions[:, :1]).any(axis=1)]


def _changed(row: _Partitions, linked: NDArray[np.float32]) -> _Partitions:
    """Return the partitions that differ from one by a single change.

    Units and parts that aren't connected are not put together. This would leave φ as it
    is and lower its maximum. A new part has a larger integer than all others.
    """
    n_units = len(row)
    parts = np.unique(row)
    new = 3 * (parts[-1] // 3 + 1) + np.arange(3, dtype=row.dtype)
    inside = (row == parts[:, None]).astype(linked.dtype)
    near = inside @ linked
    # Two parts become one. If they are the same, only what is cut changes.
    one, two = np.nonzero(np.triu(near @ inside.T))
    joined = np.where((inside[one] + inside[two])[:, None] > 0, new[:, None], row)
    # A unit goes to another part or forms its own.
    part, unit = np.nonzero(near * (1 - inside))
    unit = np.append(unit, np.repeat(np.arange(n_units), 3))
    moved = np.tile(row, (len(unit), 1))
    moved[np.arange(len(unit)), unit] = np.append(parts[part], np.tile(new, n_units))
    return _divided(np.concatenate([joined.reshape(-1, n_units), moved]))


def _combined(row: _Partitions, changed: _Partitions) -> _Partitions:
    """Return partitions with the first two, four, eight … of some changes of one.

    Units that one change concerns stay as they are in the later ones.
    """
    # Two changes with a new part each make two new parts.
    number = np.arange(len(changed), dtype=row.dtype)[:, None]
    changed = np.where(changed > row.max(), changed + 3 * number, changed)
    combined = [row]
    for other in changed:
        combined.append(np.where(combined[-1] == row, other, combined[-1]))
    first = 2 ** np.arange(1, len(changed).bit_length())
    return _divided(np.array(combined)[first])


def _renumbered(row: _Partitions) -> _Partitions:
    """Return the same partition with integers that are as small as possible."""
    parts, part = np.unique(row, return_inverse=True)
    return (3 * part + parts[part] % 3).astype(row.dtype)


__all__ = ["applies", "find_system_mip"]
