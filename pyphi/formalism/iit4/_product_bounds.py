"""Exact tests for binary pairs in which very many partitions tie.

The searches for a mechanism's minimum partition give up when thousands of
partitions tie or nearly tie. This module recognizes two such cases with integer
arithmetic. *Targets* are the units at the later end of the connections between
mechanism and purview (the purview for effects, the mechanism for causes), and
*sources* those at the earlier end. The probabilities of a target are written as
integers over a common divisor, which cancels from the ratio between the intact
and the partitioned probability.

- φ is exactly zero over every partition that leaves each target's probability
  unchanged. :func:`certify_zero_tie_family` proves that there are such partitions
  from the sources that each target depends on, and
  :func:`first_component_preserving_partition` builds the first.
- If every severed connection reduces the probability by nearly the same
  factor, all normalized values are nearly equal. :func:`centered_costs` removes
  the part they have in common, so that the remaining differences can be
  compared.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any
from typing import cast

import numpy as np
from numpy.typing import NDArray

from pyphi.core.tpm import _dyadic
from pyphi.direction import Direction
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import all_joint_partitions
from pyphi.partition import k_partitions

from . import _kernels
from . import _partition_scores as scores

_ZERO_TIE_STRATEGIES = frozenset(
    {"NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "PHI", "NEGATIVE_PHI"}
)


@dataclass(frozen=True)
class ZeroTieCertificate:
    """A family of partitions proved to have φ = 0.

    Attributes
    ----------
    components : tuple or None
        Groups of mechanism and purview units. The family consists of the
        partitions that keep each group in one part, or of all partitions if
        this is ``None``.
    single_prefix_stop : bool
        Whether the general search stops at the first of them. If not, the family
        has at least two, so the partition margin is zero.
    """

    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] | None
    single_prefix_stop: bool


def factor_counts(values: _kernels.MechanismFactors) -> NDArray[np.object_]:
    """Return the probabilities of each target as integers over a common divisor.

    They are taken from the tabulated values, for a table without a system from
    which the exact probabilities could be computed.
    """
    return np.stack([_dyadic.integers(row)[0] for row in values.factors])


def _centered_costs_and_tie_width(
    counts: NDArray[np.object_],
) -> tuple[NDArray[np.float64], float] | None:
    """Return each target's cost without the part common to all severed connections.

    If keeping fewer than all sources always lowers a target's probability, φ is
    positive over every partition and the positive-part operator has no effect.
    Subtracting k times a constant from the logarithmic loss over each partition
    that severs k connections then shifts all normalized values equally. The
    remainder is computed from integer differences before any logarithm is taken.

    If the remainder is zero everywhere, all partitions tie on normalized φ.
    Otherwise it is rescaled, and one unit is added for each severed connection,
    which leaves the order of the normalized values unchanged. The second value
    returned is the largest difference, on the same scale, that still counts as a
    tie. Returns ``None`` if some probability is not lowered or the remainder is too
    large.
    """
    width = counts.shape[1]
    if np.any(counts[:, :-1] >= counts[:, -1:]) or np.any(counts <= 0):
        return None
    rate = Fraction(int(counts[0, -2]), int(counts[0, -1]))
    weights = width.bit_length() - 1 - np.bitwise_count(np.arange(width, dtype=np.intp))
    terms = np.zeros(counts.shape, dtype=float)
    for k in range(1, width.bit_length()):
        masks = np.flatnonzero(weights == k)
        ref = rate**k
        expected = counts[:, -1:] * ref.numerator
        diff = counts[:, masks] * ref.denominator - expected
        delta = np.asarray(diff / expected, dtype=float)
        if np.any(np.abs(delta) > 0.5) or np.any((diff != 0) & (delta == 0)):
            return None
        terms[:, masks] = -np.log1p(delta)
    scale = float(np.max(np.abs(terms)))
    if not scale:
        return terms, 0.0
    base_loss = -math.log(float(rate))
    nonzero = weights > 0
    per_link = terms[:, nonzero] / weights[nonzero]
    lo = float(per_link.min())
    hi = float(per_link.max())
    min_rate = base_loss + lo
    rate_tol = max(
        scores.REL_TIE_TOL * max(min_rate, 0.0),
        min(
            scores.LOG_TIE_TOL * math.log(2.0),
            scores.WEAK_REL_CAP * max(min_rate, 0.0),
        ),
    )
    if min_rate > 1000.0 * rate_tol and (hi - lo) <= 0.25 * rate_tol:
        return np.zeros_like(terms), 0.0
    tie_width = rate_tol / scale
    # Keep the trial iteration nonnegative without losing differences
    # between near-geometric rates. The new units are O(1).
    terms /= scale
    terms += weights
    return terms, tie_width


def centered_costs(counts: NDArray[np.object_]) -> NDArray[np.float64] | None:
    """Return the costs of :func:`_centered_costs_and_tie_width` without the width."""
    result = _centered_costs_and_tie_width(counts)
    return None if result is None else result[0]


def _in_domain(values: _kernels.MechanismFactors, direction: Direction) -> bool:
    """Whether the pair is binary with 2 to 16 units a side and no tiny probability."""
    t, s = values.n_targets, values.n_sources
    f = values.factors
    return (
        2 <= t <= 16
        and 2 <= s <= 16
        and values.source_sizes is None
        and direction in Direction.both()
        and f.dtype == np.float64
        and f.shape == (t, 1 << s)
        and 2.0**-400 <= values.probability <= 1.0
        and 2.0**-400 <= values.selectivity <= 1.0
        and bool(np.all(f > 0.0))
        and bool(np.all(f <= 1.0))
        and math.prod(f.min(axis=1).tolist()) >= 2.0**-400
    )


def _exact_intact_product(intact: NDArray[np.float64], probability: float) -> bool:
    """Whether every parenthesization of ``intact`` equals ``probability`` bit-for-bit.

    A binary64 float has exact rational form ``odd * 2**e``. If the product of
    all odd parts fits in 53 bits (and normal range is already guarded by
    ``_in_domain``), every intermediate subset product in every multiplication
    order is exact in binary64 with zero rounding error.
    """
    odd_prod = 1
    for value in intact.tolist():
        num, _ = float(value).as_integer_ratio()
        if num <= 0:
            return False
        odd = num >> ((num & -num).bit_length() - 1)
        odd_prod *= odd
        if odd_prod.bit_length() > 53:
            return False
    return math.prod(float(v) for v in intact.tolist()) == probability


def _minimal_supports(
    f: NDArray[np.float64] | NDArray[np.object_],
) -> tuple[int, ...] | None:
    """Return the least set of sources that preserves each target's probability.

    Target ``i`` has support ``M_i`` iff ``f[i, mask] == f[i, full]`` holds
    bit-for-bit for precisely those masks with ``(mask & M_i) == M_i``. Returns
    ``None`` if some target has no such set.
    """
    t, width = f.shape
    idx = np.arange(width, dtype=np.intp)
    supports: list[int] = []
    for i in range(t):
        same = f[i] == f[i, -1]
        if bool(np.all(same)):
            supports.append(0)
            continue
        same_masks = idx[same]
        support = int(np.bitwise_and.reduce(same_masks))
        if not bool(np.array_equal(same, (idx & support) == support)):
            return None
        supports.append(support)
    return tuple(supports)


def _dependency_components(
    supports: tuple[int, ...],
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """Group the units connected by a dependence."""
    t = len(supports)
    s = len(purview) if direction == Direction.CAUSE else len(mechanism)
    parent = list(range(t + s))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    active_targets: list[int] = []
    active_sources: set[int] = set()
    for i, mask in enumerate(supports):
        if mask == 0:
            continue
        active_targets.append(i)
        bits = mask
        while bits:
            lsb = bits & -bits
            b = lsb.bit_length() - 1
            active_sources.add(b)
            union(i, t + b)
            bits ^= lsb

    groups_t: dict[int, list[int]] = {}
    groups_s: dict[int, list[int]] = {}
    for i in active_targets:
        groups_t.setdefault(find(i), []).append(i)
    for b in sorted(active_sources):
        groups_s.setdefault(find(t + b), []).append(b)

    components: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for root in sorted(groups_t):
        ts = tuple(groups_t[root])
        ss = tuple(groups_s[root])
        if direction == Direction.CAUSE:
            mc = tuple(mechanism[i] for i in ts)
            pc = tuple(purview[b] for b in ss)
        else:
            mc = tuple(mechanism[b] for b in ss)
            pc = tuple(purview[i] for i in ts)
        components.append((mc, pc))
    components.sort()
    return tuple(components)


def first_component_preserving_partition(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    components: Sequence[tuple[tuple[int, ...], tuple[int, ...]]],
    unit_labels: Any = None,
) -> JointPartition | None:
    """Return the first partition that keeps each group of units in one part.

    Parameters
    ----------
    mechanism, purview : tuple[int, ...]
        The units of the pair, in ascending order.
    components : Sequence
        The groups, each as its mechanism units and its purview units. They share no
        units, and neither side of a group is empty.
    unit_labels : UnitLabels, optional
        The labels to give the partition.

    Returns
    -------
    JointPartition or None
        The first such partition in the order of
        :func:`~pyphi.partition.all_joint_partitions`, or ``None`` if every
        partition divides a group.
    """
    if not components:
        every = all_joint_partitions(mechanism, purview, unit_labels)
        return cast(JointPartition, next(iter(every)))
    grouped = {i for units, _ in components for i in units}
    blocks = [*components, *(((i,), ()) for i in mechanism if i not in grouped)]
    if len(blocks) < 2:
        return None
    # In enumeration order, the first division of the mechanism to keep the blocks
    # whole separates the one whose last unit comes first from all the others.
    first, own = min(blocks, key=lambda block: block[0][-1])
    others = {j for units, js in blocks if units != first for j in js}
    if not own:
        sides = (), purview
    elif not others:
        sides = purview, ()
    else:
        sides = next(
            (one, other)
            for pair in k_partitions(purview, 2)
            for one, other in (pair, pair[::-1])
            if others.isdisjoint(one) and set(own).isdisjoint(other)
        )
    rest = tuple(i for i in mechanism if i not in first)
    return JointPartition(
        Part(first, tuple(sides[0]), unit_labels=unit_labels),
        Part(rest, tuple(sides[1]), unit_labels=unit_labels),
        Part((), (), unit_labels=unit_labels),
        unit_labels=unit_labels,
    )


def certify_zero_tie_family(
    values: _kernels.MechanismFactors,
    direction: Direction,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    strategy: Sequence[str],
    *,
    shortcircuit: bool,
    counts: NDArray[np.object_] | None = None,
) -> ZeroTieCertificate | None:
    """Prove that a known family of partitions has φ = 0, without listing it.

    The probability of each target is checked to be largest when it keeps all its
    sources. A partition can therefore preserve the product of these probabilities
    only by preserving every factor, that is, by keeping each target with the
    sources it depends on. These partitions form the family.

    Parameters
    ----------
    values : MechanismFactors
        The factors, selectivity and probability of the pair.
    direction : Direction
        ``CAUSE`` or ``EFFECT``.
    mechanism, purview : tuple[int, ...]
        The units of the pair.
    strategy : Sequence[str]
        The configured rules for ties between partitions.
    shortcircuit : bool
        Whether the general search stops at the first partition with φ = 0.
    counts : numpy.ndarray, optional
        The probabilities as exact integers. When given, the family is checked
        against them as well as against the rounded values.

    Returns
    -------
    ZeroTieCertificate or None
        ``None`` if no such family is proved.
    """
    exact_product = _exact_intact_product(
        values.factors[:, -1], float(values.probability)
    )
    if not (
        bool(strategy)
        and strategy[0] in ("NORMALIZED_PHI", "PHI")
        and (shortcircuit or set(strategy) <= _ZERO_TIE_STRATEGIES)
        and _in_domain(values, direction)
        and (exact_product or counts is not None)
    ):
        return None
    supports = _minimal_supports(values.factors)
    if (
        supports is None
        or np.any(values.factors > values.factors[:, -1:])
        or (
            counts is not None
            and (
                np.any(counts > counts[:, -1:]) or _minimal_supports(counts) != supports
            )
        )
    ):
        return None
    components = _dependency_components(supports, direction, mechanism, purview)
    if not components:
        return ZeroTieCertificate(components=None, single_prefix_stop=shortcircuit)
    # The parts of the mechanism are made of the groups and the units without one.
    blocks = len(mechanism) - sum(len(units) - 1 for units, _ in components)
    free = len(purview) - sum(len(units) for _, units in components)
    if blocks < 2 or (blocks == 2 and not free and not shortcircuit):
        # There is no such partition, or only one, which leaves the margin open.
        return None
    return ZeroTieCertificate(components=components, single_prefix_stop=shortcircuit)
