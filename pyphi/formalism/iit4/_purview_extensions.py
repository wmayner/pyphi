"""Bounds on φ when a purview gains units with no link to the mechanism.

A link is a dependence of one unit on another, as found by
:mod:`pyphi.formalism.iit4._dependence`. If a purview consists of linked units
and others, its φ is at most a known probability times the φ of the linked units
alone. The purview search
(:func:`pyphi.formalism.iit4._mechanism_mip.find_mice_from_tables`) evaluates
the purview of linked units first, and skips an extension that can be neither
the winner nor the runner-up.

*Proof.* Let Z consist of a linked core C and additional units F. For a fixed
state, every partition restricts to a disintegrating partition on C. Conversely
every partition on C extends to Z by separating F from the whole mechanism
(Albantakis et al., 2023, Eq. 38). Write L for φ over a partition before the
positive-part operator, and K for its maximum possible φ. The L of every
extension is the original L times p, the unconstrained probability of the added
effect state or the uniform probability of the added cause state. Among the
extensions of one partition, the largest maximum possible φ is K + D, with the
same D for every partition of C.

Thus the least L scales by p. If partitions are chosen by normalized φ, let i
minimize L/K on C and j minimize L/(K+D) after extension. If Lⱼ > Lᵢ,
the second condition implies Kⱼ > Kᵢ. But then
(Kⱼ+D)/(Kᵢ+D) < Kⱼ/Kᵢ, which contradicts the first. So the L of the extended
purview is at most p Lᵢ under either rule.

This argument fixes the state. The search also checks that scaling the
intrinsic information cannot bring a new state into the tie, and bounds
every tied state that could compete. An extension is skipped only if its bound
is below the second-largest φ, so a losing extension can still set the purview
margin.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from pyphi.core import repertoire_algebra as ra
from pyphi.direction import Direction
from pyphi.types import Purview

from . import _kernels

_MIN_CUT_LOG2 = math.log2(_kernels.MIN_REORDERED_PRODUCT)


def cut_capacity(
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: Purview,
    sizes: Sequence[int],
) -> float:
    """Return the maximum possible φ over the complete cut of a pair.

    This is the largest of all partitions, and equals the number of connections if
    every unit is binary.
    """
    sources, targets = direction.order(mechanism, purview)
    return len(targets) * math.fsum(math.log2(sizes[u]) for u in sources)


# A small batch lets a tighter runner-up stop the next group before any
# of its repertoires are made.
_BATCH = 16


@dataclass(frozen=True, slots=True)
class _Specification:
    """What a purview's specified states contribute to the bounds of its extensions.

    These are the largest intrinsic information, its distance from that of the next
    state, and the least forward probability, selectivity and unconstrained
    probability among the tied states.
    """

    maximum: float
    gap: float
    probability: float
    selectivity: float
    unconstrained: float


class Search:
    """Choose which purviews to evaluate: linked cores first, then their extensions.

    The caller passes each purview's specified states to :meth:`record`, and updates
    ``bounds`` (upper bounds on φ) and ``floor`` (the second-largest φ found so far)
    before it requests the next batch.
    """

    def __init__(
        self,
        direction: Direction,
        mechanism: tuple[int, ...],
        sizes: Sequence[int],
        purviews: Sequence[Purview],
        families: dict[int, tuple[int, float]],
        *,
        state_leader: str,
        tolerance: float,
        guard: float,
    ) -> None:
        self.direction = direction
        self.mechanism = mechanism
        self.sizes = sizes
        self.purviews = purviews
        self.families = families
        self.state_leader = state_leader
        self.tolerance = tolerance
        self.guard = guard
        self.floor = -math.inf
        self.bounds: dict[int, float] = {}
        self.specs: dict[Purview, _Specification] = {}
        self._indices = {z: i for i, z in enumerate(purviews)}

    def record(
        self,
        purview: Purview,
        rep: np.ndarray,
        fwd: np.ndarray,
        ue: np.ndarray,
        values: np.ndarray,
        maxima: ra._StateMaxima,
    ) -> None:
        """Keep what the extensions' bounds need from a purview's specified states."""
        indices = maxima.indices
        if not indices.size or (self.state_leader != "PHI" and len(indices) > 1):
            return
        flat = values.ravel(order="F")
        if not np.isfinite(flat).all():
            return
        maximum = float(maxima.scores.max())
        if len(indices) == flat.size:
            gap = math.inf
        elif len(indices) == 1 and maxima.runner_information is not None:
            gap = maximum - maxima.runner_information
        else:
            outside = np.ones(flat.size, dtype=bool)
            outside[indices] = False
            gap = maximum - float(flat[outside].max())
        self.specs[purview] = _Specification(
            maximum,
            gap,
            float(fwd.ravel(order="F")[indices].min()),
            float(rep.ravel(order="F")[indices].min()),
            float(ue.ravel(order="F")[indices].min()),
        )

    def core_positions(self, index: int) -> tuple[int, ...] | None:
        """Return the positions of a cause purview's linked units, if it has others.

        Cause states that differ only outside these positions can share one
        partition search.
        """
        if self.direction != Direction.CAUSE or index not in self.families:
            return None
        core = self.purviews[self.families[index][0]]
        return tuple(j for j, unit in enumerate(self.purviews[index]) if unit in core)

    def _from_parent(self, parent: int, factor: float, capacity: float) -> float:
        """Bound φ over an extension by that over a smaller purview.

        The bound is infinite unless the added units are certain not to change
        which states are specified.
        """
        info = self.specs.get(self.purviews[parent])
        bound = self.bounds.get(parent, math.inf)
        if info is None or not math.isfinite(bound) or not 0 < factor <= 1:
            return math.inf

        # The maximum probability of the free letters is a product of at
        # most 62 means, or a ratio of two such products. Leave space on
        # both sides for their rounding and for the GID comparisons.
        scale = max(1.0, factor * info.maximum)
        pad = max(10 * self.tolerance, 1e-11, self.guard) * scale
        if factor * min(info.maximum, info.gap) <= pad:
            return math.inf

        # A tied state must retain at least half the maximum probability
        # of the free letters given the gap above. Check partial cuts too.
        # A cut includes the intact cell among at most 2**capacity cells.
        low = factor / 2
        probability = info.probability
        if self.direction == Direction.EFFECT:
            probability *= low
        if (
            info.selectivity * low < ra._SMALLEST_NORMAL
            or info.unconstrained * low < ra._SMALLEST_NORMAL
            or probability < ra._SMALLEST_NORMAL
            or math.log2(probability) - capacity < _MIN_CUT_LOG2
        ):
            return math.inf
        raw = factor * bound
        return raw + max(1e-9, (10 + capacity) * self.tolerance, self.guard) * max(
            1.0, raw
        )

    def _bound(self, index: int) -> float:
        """Return the best bound from the core and the next smaller extensions."""
        core, factor = self.families[index]
        z = self.purviews[index]
        capacity = cut_capacity(self.direction, self.mechanism, z, self.sizes)
        best = self._from_parent(core, factor, capacity)
        if len(z) == len(self.purviews[core]) + 1 or best < self.floor:
            return best
        # Look up at most |Z| parents instead of comparing every pair of
        # purviews. A parent with a different core proves nothing here.
        for i, unit in enumerate(z):
            if unit in self.purviews[core]:
                continue
            parent = self._indices.get(z[:i] + z[i + 1 :])
            if parent is None or parent not in self.families:
                continue
            parent_core, parent_factor = self.families[parent]
            if parent_core != core or parent_factor < ra._SMALLEST_NORMAL:
                continue
            best = min(best, self._from_parent(parent, factor / parent_factor, capacity))
            if best < self.floor:
                break
        return best

    def batches(self) -> Iterator[Sequence[int]]:
        """Yield batches of indices into ``purviews``, skipping any below the floor."""
        groups: dict[int, list[int]] = defaultdict(list)
        for i, z in enumerate(self.purviews):
            if i in self.families:
                core, _ = self.families[i]
                groups[len(z) - len(self.purviews[core])].append(i)
            else:
                groups[0].append(i)
        yield groups.pop(0)
        for depth in sorted(groups):
            remaining = sorted((-self._bound(i), i) for i in groups[depth])
            start = 0
            while start < len(remaining):
                # Before a second score exists, one extension can establish it.
                batch_size = 1 if self.floor == -math.inf else _BATCH
                batch = [
                    index
                    for neg, index in remaining[start : start + batch_size]
                    if -neg >= self.floor
                ]
                if not batch:
                    break
                yield batch
                start += batch_size
