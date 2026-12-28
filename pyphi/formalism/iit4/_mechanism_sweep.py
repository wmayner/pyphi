"""Bounded scalar replay of a crowded binary mechanism search.

An assignment of the purview depends only on its size and the number of
mechanism blocks. Each block probability depends only on its own units.
The scalar probability product and the number of severed links then
determine the score. Share these operations without regrouping products.
"""

from __future__ import annotations

import functools
import math
from bisect import bisect_right
from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi.combinatorics import joint_partition_count as _joint_partitions
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import _joint_assignments

from . import _kernels
from . import _partition_scores as ps

# At most 1,444,149 cuts. The largest template contains 19,320 rows.
_MAX_SIDE = 6
_MAX_PROBABILITIES = 8192
_MAX_TIES = 4096

type _Blocks = tuple[tuple[int, ...], ...]


@functools.lru_cache(maxsize=36)
def _assignments(k: int, z: int) -> NDArray[np.uint8]:
    """Encode each purview block as a mask in the public traversal order."""
    if k == 1:
        masks = np.array([[0, (1 << z) - 1]], dtype=np.uint8)
    else:
        rows = _joint_assignments(tuple(range(z)), k)
        masks = np.fromiter(
            (sum(1 << j for j in part) for row in rows for part in row),
            dtype=np.uint8,
        ).reshape(-1, k + 1)
    masks.setflags(write=False)
    return masks


@ra.transient_repertoires()
def repeated_scores(
    system: Any,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    state: tuple[int, ...],
    selectivity: float,
    shortcircuit: bool,
) -> _kernels.Selection | None:
    """Try the ordinary binary sweep for the default two ranking keys.

    An excess of distinct products or final ties, or any unsafe product,
    leaves the pair to the general search. Only the selected partitions
    and one nearest rival survive the sweep.
    """
    m, z = len(mechanism), len(purview)
    if max(m, z) > _MAX_SIDE:
        return None
    total = _joint_partitions(m, z)
    # Each cut needs only an index for (product, number of severed links).
    # Preserve the original order for short-circuiting and selecting ties.
    width = m * z
    codes = np.empty(total, dtype=np.uint32)
    subsets = [tuple(j for j in range(z) if mask & (1 << j)) for mask in range(1 << z)]
    sizes = np.array(list(map(len, subsets)), dtype=np.uint8)
    law = ps.DirectionLaw(system, direction, mechanism, purview, state, selectivity)
    counts = law.binary_counts
    intact = math.prod(counts[:, -1])
    if not intact:
        return None
    parts: dict[tuple[int, ...], NDArray[np.object_]] = {}
    ids: dict[int, int] = {}
    ratios: list[Fraction] = []
    starts: list[int] = []
    groups: list[_Blocks] = []
    end = 0
    for group in combinatorics.set_partitions(mechanism):
        blocks = (*map(tuple, group), ())
        assignments = _assignments(len(group), z)
        if not len(assignments):
            continue
        starts.append(end)
        groups.append(blocks)
        start, end = end, end + len(assignments)
        factors = np.empty(assignments.shape, dtype=object)
        losses = np.full(len(assignments), width, dtype=np.uint8)
        for i, block in enumerate(blocks):
            if block not in parts:
                mask = sum(1 << mechanism.index(unit) for unit in block)
                targets = [mechanism.index(unit) for unit in block]
                parts[block] = np.array(
                    [
                        math.prod(counts[j, mask] for j in subset)
                        if direction == Direction.EFFECT
                        else math.prod(counts[j, kept] for j in targets)
                        for kept, subset in enumerate(subsets)
                    ],
                    dtype=object,
                )
            column = assignments[:, i]
            factors[:, i] = parts[block][column]
            losses -= len(block) * sizes[column]
        products = np.prod(factors, axis=1)
        stopped = False
        if shortcircuit:
            hits = np.flatnonzero(products >= intact)
            if len(hits):
                stopped = True
                end = start + int(hits[0]) + 1
                products, losses = products[: end - start], losses[: end - start]
        unique, inverse = np.unique(products, return_inverse=True)
        if len(unique) > _MAX_PROBABILITIES:
            return None
        keys = []
        for value in unique:
            if value not in ids:
                if not value or len(ratios) >= _MAX_PROBABILITIES:
                    return None
                ids[value] = len(ratios)
                ratios.append(Fraction(int(intact), int(value)))
            keys.append(ids[value])
        batch = np.asarray(keys, dtype=np.uint32)[inverse.reshape(-1)]
        codes[start:end] = batch * width + losses - 1
        if stopped:
            break

    def partition(row: int) -> JointPartition:
        group_index = bisect_right(starts, row) - 1
        blocks = groups[group_index]
        masks = _assignments(len(blocks) - 1, z)[row - starts[group_index]]
        labels = system.unit_labels
        return JointPartition(
            *(
                Part(block, tuple(purview[j] for j in subsets[mask]), unit_labels=labels)
                for block, mask in zip(blocks, masks, strict=True)
            ),
            unit_labels=labels,
        )

    # Equal integer products at the same weight are genuinely tied.
    codes = codes[:end]
    present, frequency = np.unique(codes, return_counts=True)

    def loss(code: int) -> ps.Loss:
        return ps.Loss(ratios[code // width], law.selectivity, 1 << (1 + code % width))

    def least(options: list[int], key: str) -> list[int]:
        keyed = [(code, loss(code).key(key)) for code in options]
        best = keyed[0][1]
        for _, score in keyed[1:]:
            if score.compare(best) < 0:
                best = score
        ceiling = best.tie_ceiling()
        return [
            code for code, score in keyed if score.ties_minimum(best, ceiling=ceiling)
        ]

    ranked = least(present.tolist(), "NORMALIZED_PHI")
    selected = least(ranked, "NEGATIVE_PHI")
    rows = np.flatnonzero(np.isin(codes, selected))
    if len(rows) > _MAX_TIES:
        return None
    nearest = ()
    if end == total and end > 1:
        winner = int(codes[rows[0]])
        options = [
            int(c)
            for c, n in zip(present, frequency, strict=True)
            if n > 1 or c != winner
        ]
        rival = least(options, "NORMALIZED_PHI")[0]
        closest = codes == rival
        closest[rows[0]] = False
        nearest = (partition(int(closest.argmax())),)
    return _kernels.Selection(
        ties=tuple(partition(int(row)) for row in rows),
        signed_phi=tuple(loss(int(codes[row])).raw_value() for row in rows),
        runner_up=None,
        nearest=nearest,
        complete=end == total,
    )
