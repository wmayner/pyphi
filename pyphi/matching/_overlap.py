"""Sums over the components of several structures, each component counted once.

The structures are those that several stimuli trigger, and each holds every
relation among its distinctions. Perceptual differentiation (Eq. 19) takes,
for every unique component of the structures, the largest perception value it
attains in any of them. Summing each structure's perceptual richness counts a
component once for every structure that holds it, so

    D_p = Σ_i P_i − Σ_c [ Σ_{i ∈ T(c)} p_i(c) − max_{i ∈ T(c)} p_i(c) ]

where the second sum runs over the components c held by two or more
structures, T(c) are those structures and p_i(c) is the perception value of
c in structure i. The richness values have a closed form
(:attr:`pyphi.matching.Perception.richness`), so only the shared components
have to be listed. This module lists them, as blocks of perception values,
and computes the two quantities that need no listing at all: the summed φ of
all components, which is the differentiation D (Eq. 16), and bounds on the
bracket above.

Throughout, a relation among two or more distinctions is identified with
the set of its relata, and its φ_r is the number of state-tagged purview
units all relata share times the smallest density among them (Albantakis et
al. 2023, S3 Text). Each such unit contributes that smallest density, so
every sum over relations is taken unit by unit, over the subsets of the
distinctions on that unit.
"""

from __future__ import annotations

import math
from collections import Counter
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from pyphi import numerics
from pyphi.combinatorics import ScaledSum
from pyphi.combinatorics import scaled_to_float
from pyphi.exceptions import WorkLimitExceeded

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .perception import DistinctionInstance
    from .perception import Perception

#: Upper limit on the number of array elements one block of subsets holds.
_BLOCK_ELEMENTS = 2**18

#: Listing this many rows takes about a second. For more, the bounds are tried first.
FEW_ROWS = 2**20

#: The largest number of rows that are listed. That many take about a quarter of an hour
#: for D_p, and up to a few hours for the expected values of matching.
MAX_ROWS = 2**30

#: A block of perception values: the structure index of each column (one
#: row for all components, or one row per component), the value of each
#: component (a row) in each of those structures (0 where the structure does
#: not hold it), and the number of times every row counts.
type ValueBlock = tuple[np.ndarray, np.ndarray, int]


def accumulate_union_relation_sum(
    total: ScaledSum, densities: Sequence[float], masks: Sequence[int], full: int
) -> None:
    """Add Σ ``min q(S)`` over the subsets S held whole by some structure.

    The subsets are those of two or more of the given distinctions (the
    distinctions on one purview unit) whose presence masks have a structure
    in common.

    Parameters
    ----------
    total : pyphi.combinatorics.ScaledSum
        The accumulator that receives the terms.
    densities : Sequence[float]
        The density of each distinction.
    masks : Sequence[int]
        The presence mask of each distinction: bit ``k`` is set when
        structure ``k`` holds it.
    full : int
        The mask with the bit of every structure set.

    Notes
    -----
    The distinctions are taken from the largest density down, so each is the
    minimum of the subsets it forms with those taken before it. A table maps
    a mask to the number of subsets of the distinctions already taken whose
    masks intersect to it, starting with the empty subset at ``full``. A
    distinction with mask μ is the minimum of one subset for every table
    entry that shares a structure with μ, less one for the empty subset;
    the table then gains, for every entry at a mask m, its count at ``m & μ``. Entries
    that reach the empty mask are dropped, since no superset can regain a
    structure. Counts are exact integers and every term is non-negative, so
    there is no cancellation. The table holds the masks that occur as
    intersections, at most ``2**K`` for ``K`` structures.
    """
    order = sorted(range(len(densities)), key=lambda i: -densities[i])
    table: dict[int, int] = {full: 1}
    values = []
    counts = []
    for index in order:
        mask = masks[index]
        count = sum(number for other, number in table.items() if other & mask) - 1
        if count:
            values.append(densities[index])
            counts.append(count)
        gained: dict[int, int] = {}
        for other, number in table.items():
            common = other & mask
            if common:
                gained[common] = gained.get(common, 0) + number
        for common, number in gained.items():
            table[common] = table.get(common, 0) + number
    total.add(values, coefficients=counts)


def relation_value_blocks(
    present: np.ndarray, density: np.ndarray, triggering: np.ndarray
) -> Iterator[np.ndarray]:
    """Yield the perception values of every shared relation on one unit.

    The relations are the subsets of two or more of the given distinctions
    that at least two structures hold whole.

    Parameters
    ----------
    present : numpy.ndarray
        Boolean, ``(distinctions, structures)``: which structure holds which
        distinction.
    density : numpy.ndarray
        The density of each distinction in each structure.
    triggering : numpy.ndarray
        The triggering coefficient of each distinction in each structure.

    Yields
    ------
    numpy.ndarray
        Blocks of shape ``(subsets, structures)``: ``min q(S) · mean t(S)``
        in each structure that holds S whole, and 0 in the others. Every
        subset appears in exactly one block.

    Notes
    -----
    Subsets are grown one distinction at a time: a set of rows holds the
    subsets of the distinctions taken so far that two or more structures
    share, and each new distinction is joined to all of them at once. A
    subset that fewer than two structures hold is dropped, with all its
    supersets. When the rows outgrow the block limit they are split, and
    each part is continued separately with the remaining distinctions.
    """
    n_distinctions, n_structures = present.shape
    limit = max(64, _BLOCK_ELEMENTS // max(n_structures, 1))
    empty = (
        np.zeros((0, n_structures), dtype=bool),
        np.zeros((0, n_structures)),
        np.zeros((0, n_structures)),
        np.zeros(0),
    )

    def expand(rows, start: int, seed: bool) -> Iterator[np.ndarray]:
        held, lowest, summed, size = rows
        for index in range(start, n_distinctions):
            both = held & present[index]
            keep = both.sum(axis=1) >= 2
            additions = []
            if keep.any():
                joined = both[keep]
                joined_lowest = np.minimum(lowest[keep], density[index])
                joined_summed = summed[keep] + triggering[index]
                joined_size = size[keep] + 1
                yield np.where(
                    joined, joined_lowest * joined_summed / joined_size[:, None], 0.0
                )
                additions.append((joined, joined_lowest, joined_summed, joined_size))
            if seed and present[index].sum() >= 2:
                additions.append(
                    (
                        present[index][None, :],
                        density[index][None, :],
                        triggering[index][None, :],
                        np.ones(1),
                    )
                )
            if not additions:
                continue
            held, lowest, summed, size = (
                np.concatenate([current, *(addition[part] for addition in additions)])
                for part, current in enumerate((held, lowest, summed, size))
            )
            if len(size) > limit and index + 1 < n_distinctions:
                # Only the first part goes on to start subsets of the
                # remaining distinctions alone.
                for first in range(0, len(size), limit // 2):
                    part = slice(first, first + limit // 2)
                    yield from expand(
                        (held[part], lowest[part], summed[part], size[part]),
                        index + 1,
                        seed and first == 0,
                    )
                return

    yield from expand(empty, 0, True)


def count_shared_relations(present: np.ndarray) -> int:
    """Return the number of rows that :func:`relation_value_blocks` yields.

    Parameters
    ----------
    present : numpy.ndarray
        As for :func:`relation_value_blocks`.

    Notes
    -----
    No subset is listed. A table maps each combination of two or more structures to
    the number of subsets of the distinctions taken so far that exactly these
    structures hold whole.
    """
    # Every structure holds the empty subset.
    table = {-1: 1}
    for row in present:
        holders = sum(1 << column for column in np.flatnonzero(row).tolist())
        for other, number in list(table.items()):
            common = other & holders
            if common.bit_count() > 1:
                table[common] = table.get(common, 0) + number
    # A relation has at least two distinctions.
    return sum(table.values()) - 1 - int((present.sum(axis=1) > 1).sum())


def _inverse_sizes(largest: int) -> np.ndarray:
    """``1 / s`` at index ``s`` for the subset sizes 1 to ``largest``; 0 at 0."""
    inverse = np.zeros(largest + 1)
    inverse[1:] = 1.0 / np.arange(1, largest + 1)
    return inverse


def relation_class_sums(
    present: np.ndarray, density: np.ndarray, triggering: np.ndarray
) -> tuple[float, float, float]:
    """Sums over the shared relations on one unit that bound their maxima.

    The shared relations (see :func:`relation_value_blocks`) are grouped
    into classes by the set T of structures that hold them whole. Within a
    class, the summed largest perception value Σ_S max_{i∈T} p_i(S) lies
    between the largest of the structures' sums and the sum taken with each
    distinction's largest triggering coefficient among T.

    Parameters
    ----------
    present, density, triggering : numpy.ndarray
        As for :func:`relation_value_blocks`.

    Returns
    -------
    tuple[float, float, float]
        Summed over the classes: Σ_{i∈T} Σ_S p_i(S); max_{i∈T} Σ_S p_i(S);
        and Σ_S min q(S) · mean_{d∈S} max_{i∈T} t_i(d).

    Notes
    -----
    The distinctions are taken from the largest density down, as in
    :func:`accumulate_union_relation_sum`, with a table that maps each
    intersection of presence masks to the subsets that produce it, resolved
    by size: their number and, for each structure, their summed triggering
    coefficients. That gives every structure's sum for every class in one
    pass. The third sum weights each distinction by a maximum that depends
    on the class, so it takes one pass per class over the distinctions that
    all of the class's structures hold. Nothing is subtracted. Counts are
    floats, so the sums are ``inf`` or ``nan`` when a count exceeds the
    floating-point range.
    """
    n_distinctions, n_structures = present.shape
    bits = [
        sum(1 << column for column in np.flatnonzero(row).tolist()) for row in present
    ]
    order = np.argsort(-density.max(axis=1), kind="stable").tolist()
    inverse_size = _inverse_sizes(n_distinctions)
    # mask -> [count by size, summed triggering by size and structure]
    table: dict[int, list[np.ndarray]] = {}
    classes: dict[int, np.ndarray] = {}

    def gain(target: dict[int, list[np.ndarray]], mask: int, count, summed) -> None:
        entry = target.get(mask)
        if entry is None:
            target[mask] = [count.copy(), summed.copy()]
        else:
            entry[0] += count
            entry[1] += summed

    with np.errstate(over="ignore", invalid="ignore"):
        for step, index in enumerate(order):
            hi = min(step + 2, n_distinctions + 1)
            inv_slice = inverse_size[:hi, None]
            gained: dict[int, list[np.ndarray]] = {}
            for mask, (count, summed) in table.items():
                common = mask & bits[index]
                if common.bit_count() < 2:
                    continue
                joined_count = np.zeros_like(count)
                joined_count[1:hi] = count[: hi - 1]
                joined_summed = np.zeros_like(summed)
                joined_summed[1:hi] = (
                    summed[: hi - 1] + count[: hi - 1, None] * triggering[index]
                )
                # Summing over sizes s the summed triggering divided by s gives
                # the summed mean; this distinction is the minimum of each subset.
                classes[common] = classes.get(common, 0.0) + density[index] * (
                    joined_summed[:hi] * inv_slice
                ).sum(axis=0)
                gain(gained, common, joined_count, joined_summed)
            alone_count = np.zeros(n_distinctions + 1)
            alone_count[1] = 1.0
            alone_summed = np.zeros((n_distinctions + 1, n_structures))
            alone_summed[1] = triggering[index]
            gain(gained, bits[index], alone_count, alone_summed)
            for mask, (count, summed) in gained.items():
                gain(table, mask, count, summed)
        total = lower = upper = 0.0
        for mask, sums in classes.items():
            columns = [column for column in range(n_structures) if mask >> column & 1]
            total += float(sums[columns].sum())
            lower += float(sums[columns].max())
            upper += _class_sum_with_largest_weights(
                mask, columns, bits, order, density, triggering, n_distinctions
            )
    return total, lower, upper


def _class_sum_with_largest_weights(
    mask, columns, bits, order, density, triggering, n_distinctions
) -> float:
    """Σ ``min q(S) · mean w(S)`` over the subsets S held by exactly ``mask``.

    ``w`` is each distinction's largest triggering coefficient, and q its
    largest density, among the structures of ``mask``. The table is keyed by
    the structures outside ``mask`` that a subset's members still share; a
    subset belongs to the class when none is left.
    """
    members = [index for index in order if bits[index] & mask == mask]
    inverse_size = _inverse_sizes(n_distinctions)
    table: dict[int, list[np.ndarray]] = {}
    result = 0.0

    def gain(target, key, count, summed) -> None:
        entry = target.get(key)
        if entry is None:
            target[key] = [count.copy(), summed.copy()]
        else:
            entry[0] += count
            entry[1] += summed

    with np.errstate(over="ignore", invalid="ignore"):
        for step, index in enumerate(members):
            hi = min(step + 2, n_distinctions + 1)
            inv_slice = inverse_size[:hi]
            weight = float(triggering[index, columns].max())
            lowest = float(density[index, columns].max())
            outside = bits[index] & ~mask
            gained: dict[int, list[np.ndarray]] = {}
            for other, (count, summed) in table.items():
                common = other & outside
                joined_count = np.zeros_like(count)
                joined_count[1:hi] = count[: hi - 1]
                joined_summed = np.zeros_like(summed)
                joined_summed[1:hi] = summed[: hi - 1] + count[: hi - 1] * weight
                if not common:
                    result += lowest * float((joined_summed[:hi] * inv_slice).sum())
                gain(gained, common, joined_count, joined_summed)
            alone_count = np.zeros(n_distinctions + 1)
            alone_count[1] = 1.0
            alone_summed = np.zeros(n_distinctions + 1)
            alone_summed[1] = weight
            gain(gained, outside, alone_count, alone_summed)
            for key, (count, summed) in gained.items():
                gain(table, key, count, summed)
    return result


class PooledStructures:
    """The components of several structures, and which structures hold each.

    It is true if two or more structures have a component in common.

    Perceptions with the same distinctions and equal triggering coefficients have the
    same perception values, so they count as one structure.

    Parameters
    ----------
    perceptions : Sequence[Perception]
        The perceptions. The structure of each holds every relation among its
        distinctions.
    key : Callable
        Maps a distinction to its component identity: distinctions of
        different structures with equal keys are one component.

    Attributes
    ----------
    column : dict[int, int]
        The column of the blocks that holds the values of a perception, by the
        :func:`id` of the perception.
    """

    def __init__(self, perceptions: Sequence[Perception], key: Callable):
        self.column: dict[int, int] = {}
        self._structures: list[Perception] = []
        by_key: dict[object, dict[int, DistinctionInstance]] = {}
        # The structures that have the same distinctions.
        alike: dict[frozenset, list[tuple[int, dict[object, DistinctionInstance]]]] = {}
        for perception in perceptions:
            instances = {key(i.distinction): i for i in perception._instances}
            candidates = alike.setdefault(frozenset(instances), [])
            new = len(self._structures)
            equal = (
                column
                for column, other in candidates
                if all(
                    numerics.eq(instance.triggering, other[k].triggering)
                    for k, instance in instances.items()
                )
            )
            column = next(equal, new)
            if column == new:
                self._structures.append(perception)
                candidates.append((column, instances))
                for k, instance in instances.items():
                    by_key.setdefault(k, {})[column] = instance
            self.column[id(perception)] = column
        #: For each distinction, its instance in each structure that holds it.
        self._distinctions = list(by_key.values())
        self._shared = [holders for holders in self._distinctions if len(holders) > 1]

    def __bool__(self) -> bool:
        return bool(self._shared)

    @cached_property
    def richness(self) -> tuple[float, ...]:
        """The perceptual richness of each structure."""
        return tuple(float(structure.richness) for structure in self._structures)

    def differentiation(self) -> float:
        """Return the summed φ of all components, each counted once.

        It is ``inf`` if it exceeds the floating-point range.
        """
        phis: list[float] = []
        on_unit: dict[object, list[tuple[float, int]]] = {}
        for holders in self._distinctions:
            # numerics: exact — φ_d of a component is the largest among equal instances
            instance = max(holders.values(), key=lambda instance: instance.phi)
            phis += (instance.phi, instance.self_relation_phi)
            mask = sum(1 << structure for structure in holders)
            for atom in instance.atoms:
                on_unit.setdefault(atom, []).append((instance.density, mask))
        total = ScaledSum()
        total.add(phis)
        full = (1 << len(self._structures)) - 1
        for members in on_unit.values():
            densities, masks = zip(*members, strict=True)
            accumulate_union_relation_sum(total, densities, masks, full)
        return scaled_to_float(*total.result())

    def distinction_blocks(self) -> Iterator[ValueBlock]:
        """Yield the values of the shared distinctions and self-relations."""
        by_size: dict[int, list[dict[int, DistinctionInstance]]] = {}
        for holders in self._shared:
            by_size.setdefault(len(holders), []).append(holders)
        for group in by_size.values():
            columns = np.array([list(holders) for holders in group])
            yield (
                columns,
                np.array(
                    [
                        [i.triggering * i.phi for i in holders.values()]
                        for holders in group
                    ]
                ),
                1,
            )
            reflexive = [
                row
                for row, holders in enumerate(group)
                if any(i.self_overlap for i in holders.values())
            ]
            if reflexive:
                yield (
                    columns[reflexive],
                    np.array(
                        [
                            [
                                i.triggering * i.self_relation_phi
                                for i in group[row].values()
                            ]
                            for row in reflexive
                        ]
                    ),
                    1,
                )

    @cached_property
    def _unit_groups(self) -> list[tuple[np.ndarray, tuple[np.ndarray, ...], int]]:
        """The shared distinctions on each purview unit, as arrays.

        Each entry is ``(columns, (present, density, triggering), multiplicity)``:
        the structures involved, the three ``(distinctions, structures)``
        arrays of :func:`relation_value_blocks`, and the number of purview
        units that carry exactly these distinctions.
        """
        on_unit: dict[object, list[int]] = {}
        for serial, holders in enumerate(self._shared):
            # The instances of a component have the same purviews and
            # specified states, so any of them gives its units.
            for atom in next(iter(holders.values())).atoms:
                on_unit.setdefault(atom, []).append(serial)
        groups = Counter(tuple(members) for members in on_unit.values())
        result = []
        for members, multiplicity in groups.items():
            if len(members) < 2:
                continue
            columns = sorted(set().union(*(self._shared[m] for m in members)))
            position = {structure: column for column, structure in enumerate(columns)}
            shape = (len(members), len(columns))
            present = np.zeros(shape, dtype=bool)
            density = np.zeros(shape)
            triggering = np.zeros(shape)
            for row, member in enumerate(members):
                for structure, instance in self._shared[member].items():
                    column = position[structure]
                    present[row, column] = True
                    density[row, column] = instance.density
                    triggering[row, column] = instance.triggering
            result.append(
                (np.array(columns), (present, density, triggering), multiplicity)
            )
        return result

    @cached_property
    def n_rows(self) -> int:
        """The number of rows that :meth:`relation_blocks` yields."""
        return sum(
            count_shared_relations(present)
            for _columns, (present, _density, _triggering), _ in self._unit_groups
        )

    def relation_blocks(self) -> Iterator[ValueBlock]:
        """Yield the values of every relation that two or more structures hold.

        A relation that shares several purview units is listed once per
        unit, each time with the value one unit contributes, so the rows of
        a relation add up to its perception values.
        """
        for columns, arrays, multiplicity in self._unit_groups:
            for values in relation_value_blocks(*arrays):
                yield columns, values, multiplicity

    def blocks(self) -> Iterator[ValueBlock]:
        """Yield the perception values of every shared component.

        Raises
        ------
        WorkLimitExceeded
            If the relations have more than ``MAX_ROWS`` rows.
        """
        if self.n_rows > MAX_ROWS:
            raise WorkLimitExceeded(
                "terms for the relations that several structures have in common",
                self.n_rows,
                MAX_ROWS,
                "Differentiation.perceptual_differentiation_bounds bounds D_p without "
                "them. For exact values, compute smaller structures, for example with "
                "scope=CESScope.up_to_order(2) in PerceptualSystem.perceptions.",
            )
        yield from self.distinction_blocks()
        yield from self.relation_blocks()

    def excess(self) -> float:
        """What the shared components add to the summed richness beyond D_p.

        The sum over the shared components of the summed perception values
        less the largest one.
        """
        return math.fsum(
            multiplicity * float((values.sum(axis=1) - values.max(axis=1)).sum())
            for _columns, values, multiplicity in self.blocks()
        )

    def excess_bounds(self) -> tuple[float, float]:
        """Lower and upper bounds on :meth:`excess`, with no relation listed.

        The shared distinctions and self-relations enter exactly. The shared
        relations enter through :func:`relation_class_sums`.
        """
        exact = math.fsum(
            float((values.sum(axis=1) - values.max(axis=1)).sum())
            for _columns, values, _multiplicity in self.distinction_blocks()
        )
        totals, lowers, uppers = [], [], []
        for _columns, arrays, multiplicity in self._unit_groups:
            total, lower, upper = relation_class_sums(*arrays)
            totals.append(multiplicity * total)
            lowers.append(multiplicity * lower)
            uppers.append(multiplicity * upper)
        total = math.fsum(totals)
        # The largest value is at least ``lower`` and at most ``upper``.
        return (
            exact + total - math.fsum(uppers),
            exact + total - math.fsum(lowers),
        )
