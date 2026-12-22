"""Bounded scalar replay of a crowded binary mechanism search.

An assignment of the purview depends only on its size and the number of
mechanism blocks. Each block probability depends only on its own units.
The scalar probability product and the number of severed links then
determine the score. Share these operations without regrouping products.
"""

from __future__ import annotations

import functools
from bisect import bisect_right
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pyphi import combinatorics
from pyphi import numerics
from pyphi.combinatorics import joint_partition_count as _joint_partitions
from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.measures.distribution import generalized_intrinsic_difference
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import _joint_assignments

from . import _kernels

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
    intact = ra.forward_probability(system, direction, mechanism, purview, state)
    parts: dict[tuple[int, ...], NDArray[np.float64]] = {}
    ids: dict[float, int] = {}
    scores: list[float] = []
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
        factors = np.empty(assignments.shape)
        losses = np.full(len(assignments), width, dtype=np.uint8)
        for i, block in enumerate(blocks):
            if block not in parts:
                parts[block] = np.array(
                    [
                        ra.forward_probability(
                            system,
                            direction,
                            block,
                            tuple(purview[j] for j in subset),
                            tuple(state[j] for j in subset),
                        )
                        for subset in subsets
                    ]
                )
            column = assignments[:, i]
            factors[:, i] = parts[block][column]
            losses -= len(block) * sizes[column]
        # Match the scalar path's product of parts, in part order.
        products = np.prod(factors, axis=1)
        if (products < ra._SMALLEST_NORMAL).any():
            return None
        unique, inverse = np.unique(products, return_inverse=True)
        if len(unique) > _MAX_PROBABILITIES:
            return None
        keys = []
        for value in unique:
            p = float(value)
            if p not in ids:
                if len(scores) >= _MAX_PROBABILITIES:
                    return None
                ids[p] = len(scores)
                scores.append(
                    float(generalized_intrinsic_difference(intact, p, selectivity))
                )
            keys.append(ids[p])
        batch = np.asarray(keys, dtype=np.uint32)[inverse.reshape(-1)]
        codes[start:end] = batch * width + losses - 1
        if shortcircuit:
            stop = _kernels.first_reducible(np.maximum(np.asarray(scores)[batch], 0.0))
            if stop is not None:
                end = start + stop + 1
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

    # Use a global extremum for each tie key. A chain of pairwise
    # approximate equalities need not be a tie with that extremum.
    codes = codes[:end]
    phi = np.maximum(np.asarray(scores), 0.0)[:, None]
    normalized = phi * (1.0 / np.arange(1, width + 1))
    present = np.zeros_like(normalized, dtype=bool)
    present.ravel()[codes] = True
    normalized[~present] = np.inf
    tied = numerics.eq_mask(normalized, float(normalized.min()))
    best = float(phi[tied.any(axis=1)].max())
    tied &= numerics.eq_mask(phi, best)
    selected = tied.ravel()[codes]
    if np.count_nonzero(selected) > _MAX_TIES:
        return None
    rows = np.flatnonzero(selected)
    nearest = ()
    if end == total and end > 1:
        # Equal codes have exactly the same scalar score. Exclude only
        # the first winning occurrence when measuring the margin.
        winner = codes[rows[0]]
        if np.count_nonzero(codes[rows] == winner) == 1:
            normalized.flat[winner] = np.inf
        closest = codes == normalized.argmin()
        closest[rows[0]] = False
        nearest = (partition(int(closest.argmax())),)
    return _kernels.Selection(
        ties=tuple(partition(int(row)) for row in rows),
        signed_phi=tuple(scores[int(codes[row]) // width] for row in rows),
        runner_up=None,
        nearest=nearest,
        complete=end == total,
    )
