# pyright: strict
"""Compact, canonically ordered, lazily iterable partition-tie sequences.

When a mechanism MIP search certifies an exact symbolic family of co-optimal
joint partitions (for example, all joint partitions on a flat table, or all
component-preserving partitions on a decoupled/driver table), the number of
co-winners can reach billions or exceed ``sys.maxsize``.

This module preserves the **complete mathematical tie set** in exact
:func:`pyphi.partition.all_joint_partitions` enumeration order using
:math:`O(m + p)` memory, :math:`O(1)` exact arbitrary-precision cardinality
(:attr:`~PartitionTieSequence.size`), :math:`O(m + p)` structural membership
tests, lazy streaming iteration, and polynomial-time random access/ranking.
"""

from __future__ import annotations

import itertools
import math
import operator
import sys
from abc import ABC
from abc import abstractmethod
from collections.abc import Iterator
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from typing import overload

from pyphi import combinatorics
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import Part
from pyphi.partition import all_joint_partitions

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels
    from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect
    from pyphi.models.ria import RepertoireIrreducibilityAnalysis


def _validate_units(units: tuple[int, ...], name: str) -> tuple[int, ...]:
    result = tuple(int(u) for u in units)
    if not result:
        raise ValueError(f"{name} must be non-empty")
    if any(result[i] >= result[i + 1] for i in range(len(result) - 1)):
        raise ValueError(f"{name} must be strictly ascending, got {result!r}")
    return result


def _safe_len(size: int) -> int:
    if size > sys.maxsize:
        raise OverflowError(
            f"partition tie count ({size:,}) exceeds sys.maxsize ({sys.maxsize:,}); "
            "use .size for exact cardinality, slicing, or lazy iteration."
        )
    return size


def _normalize_index(index: int, size: int) -> int:
    idx = operator.index(index)
    if idx < 0:
        idx += size
    if not 0 <= idx < size:
        raise IndexError(f"index {index} out of range for length {size}")
    return idx


# ---- Exact ranking & unranking for Knuth k-partitions & permutations ----


def _unrank_k_partition(n: int, k: int, idx: int) -> tuple[tuple[int, ...], ...]:
    """Unrank the ``idx``-th partition of ``range(n)`` into ``k`` blocks
    in exact :func:`pyphi.partition.k_partitions` (Knuth Gray-code) order."""
    if k == 1:
        return (tuple(range(n)),)
    if k == n:
        return tuple((i,) for i in range(n))
    a = [0] * n
    mu = k
    nu = n
    sigma = 0
    direction = 1
    stirling = combinatorics.stirling_second
    while 1 < mu < nu:
        s_new = stirling(nu - 1, mu - 1)
        s_att = stirling(nu - 1, mu)
        if direction == 1:
            if idx < s_new:
                a[nu - 1] = mu - 1
                sigma = (mu + sigma) % 2
                mu -= 1
                nu -= 1
            else:
                idx -= s_new
                step, idx = divmod(idx, s_att)
                lbl = (mu - 1) - step
                a[nu - 1] = lbl
                if (lbl + sigma) % 2:
                    direction = -direction
                sigma = 0
                nu -= 1
        else:
            att_total = mu * s_att
            if idx < att_total:
                lbl, idx = divmod(idx, s_att)
                a[nu - 1] = lbl
                if (lbl + sigma) % 2:
                    direction = -direction
                sigma = 0
                nu -= 1
            else:
                idx -= att_total
                a[nu - 1] = mu - 1
                sigma = (mu + sigma) % 2
                mu -= 1
                nu -= 1
    if mu == nu:
        for j in range(nu):
            a[j] = j
    blocks: list[list[int]] = [[] for _ in range(k)]
    for pos, lbl in enumerate(a):
        blocks[lbl].append(pos)
    return tuple(tuple(b) for b in blocks)


def _rank_k_partition(blocks: tuple[tuple[int, ...], ...], n: int) -> int:
    """Rank sorted positional ``blocks`` of ``range(n)`` in exact Knuth order."""
    k = len(blocks)
    if k <= 1 or k == n:
        return 0
    labels = [0] * n
    is_new = [False] * n
    for lbl, block in enumerate(blocks):
        is_new[block[0]] = True
        for pos in block:
            labels[pos] = lbl
    mu = k
    nu = n
    sigma = 0
    direction = 1
    rank = 0
    stirling = combinatorics.stirling_second
    while 1 < mu < nu:
        s_new = stirling(nu - 1, mu - 1)
        s_att = stirling(nu - 1, mu)
        pos = nu - 1
        if is_new[pos]:
            if direction == -1:
                rank += mu * s_att
            sigma = (mu + sigma) % 2
            mu -= 1
            nu -= 1
        else:
            lbl = labels[pos]
            if direction == 1:
                rank += s_new + ((mu - 1) - lbl) * s_att
            else:
                rank += lbl * s_att
            if (lbl + sigma) % 2:
                direction = -direction
            sigma = 0
            nu -= 1
    return rank


def _unrank_permutation[T](items: Sequence[T], idx: int) -> tuple[T, ...]:
    """Unrank the ``idx``-th permutation in ``itertools.permutations`` order."""
    pool = list(items)
    n = len(pool)
    out: list[T] = []
    fact = math.factorial(n - 1) if n > 1 else 1
    for rem in range(n, 0, -1):
        q, idx = divmod(idx, fact)
        out.append(pool.pop(q))
        if rem > 1:
            fact //= rem - 1
    return tuple(out)


def _rank_permutation[T](items: Sequence[T], perm: Sequence[T]) -> int:
    """Rank ``perm`` among ``itertools.permutations(items)``."""
    pool = list(items)
    n = len(pool)
    rank = 0
    fact = math.factorial(n - 1) if n > 1 else 1
    for rem, item in zip(range(n, 0, -1), perm, strict=True):
        pos = pool.index(item)
        pool.pop(pos)
        rank += pos * fact
        if rem > 1:
            fact //= rem - 1
    return rank


# ---- Generic lazy slice view ----


def _slice_bounds(slc: slice, size: int) -> tuple[int, int, int]:
    """Arbitrary-precision equivalent of ``slice.indices(size)``."""
    step = 1 if slc.step is None else operator.index(slc.step)
    if step == 0:
        raise ValueError("slice step cannot be zero")
    if step > 0:
        if slc.start is None:
            start = 0
        else:
            start = operator.index(slc.start)
            start = max(0, start + size) if start < 0 else min(size, start)
        if slc.stop is None:
            stop = size
        else:
            stop = operator.index(slc.stop)
            stop = max(0, stop + size) if stop < 0 else min(size, stop)
    else:
        if slc.start is None:
            start = size - 1
        else:
            start = operator.index(slc.start)
            start = max(-1, start + size) if start < 0 else min(size - 1, start)
        if slc.stop is None:
            stop = -1
        else:
            stop = operator.index(slc.stop)
            stop = max(-1, stop + size) if stop < 0 else min(size - 1, stop)
    return start, stop, step


class _LazySliceSequence[T](Sequence[T]):
    """Read-only lazy slice over any sequence supporting ``.size`` and ``item_at``."""

    __slots__ = ("_size", "_source", "_start", "_step")

    def __init__(self, source: Any, start: int, stop: int, step: int) -> None:
        self._source = source
        self._start = start
        self._step = step
        if step > 0:
            self._size = max(0, (stop - start + step - 1) // step)
        else:
            self._size = max(0, (start - stop - step - 1) // (-step))

    @property
    def size(self) -> int:
        return self._size

    def __len__(self) -> int:
        return _safe_len(self._size)

    def __iter__(self) -> Iterator[T]:
        if self._size == 0:
            return
        if self._step == 1 and hasattr(self._source, "iter_range"):
            yield from self._source.iter_range(self._start, self._start + self._size)
            return
        pos = self._start
        for _ in range(self._size):
            yield self._source.item_at(pos)
            pos += self._step

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> _LazySliceSequence[T]: ...
    def __getitem__(self, index: int | slice) -> T | _LazySliceSequence[T]:
        if isinstance(index, slice):
            start, stop, step = _slice_bounds(index, self._size)
            new_start = self._start + start * self._step
            new_step = self._step * step
            new_size = (
                max(0, (stop - start + step - 1) // step)
                if step > 0
                else max(0, (start - stop - step - 1) // (-step))
            )
            if new_size == 0:
                return _LazySliceSequence(self._source, 0, 0, 1)
            new_stop = new_start + new_size * new_step
            return _LazySliceSequence(self._source, new_start, new_stop, new_step)
        idx = _normalize_index(index, self._size)
        return self._source.item_at(self._start + idx * self._step)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(size={self._size:,}, "
            f"start={self._start:,}, step={self._step})"
        )


# ---- Symbolic PartitionFamily hierarchy ----


def _canonical_cut_signature(
    partition: JointPartition,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple[frozenset[tuple[tuple[int, ...], tuple[int, ...]]], bool] | None:
    """Validate that ``partition`` partitions ``(mechanism, purview)`` and return
    its set of non-empty ``(sorted_mech, sorted_purv)`` parts plus whether it
    is the unsplit complete cut."""
    seen_m: list[int] = []
    seen_p: list[int] = []
    nonempty_parts: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for part in partition:
        m_part = tuple(sorted(part.mechanism))
        p_part = tuple(sorted(part.purview))
        seen_m.extend(m_part)
        seen_p.extend(p_part)
        if m_part or p_part:
            nonempty_parts.append((m_part, p_part))
    if tuple(sorted(seen_m)) != mechanism or tuple(sorted(seen_p)) != purview:
        return None
    if len(seen_m) != len(mechanism) or len(seen_p) != len(purview):
        return None
    mech_parts = [m for m, _ in nonempty_parts if m]
    if len(mech_parts) == 1:
        if all(not (m and p) for m, p in nonempty_parts):
            return frozenset(((mechanism, ()), ((), purview))), True
        return None
    return frozenset(nonempty_parts), False


class PartitionFamily(Sequence[JointPartition], ABC):
    """Abstract base for compact, canonically ordered sets of ``JointPartition``s."""

    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    unit_labels: UnitLabels | None

    @property
    @abstractmethod
    def size(self) -> int:
        """Exact number of partitions in the family (arbitrary-precision int)."""

    @abstractmethod
    def unrank(self, index: int) -> JointPartition:
        """Return the ``index``-th partition in ``all_joint_partitions`` order."""

    @abstractmethod
    def rank(self, partition: JointPartition) -> int:
        """Return the exact 0-based index of ``partition`` (or raise ValueError)."""

    @abstractmethod
    def contains(self, partition: JointPartition) -> bool:
        """Whether ``partition`` equals an exact member of this family."""

    @abstractmethod
    def contains_cut(self, partition: JointPartition) -> bool:
        """Whether ``partition`` induces the same edge cut as a family member."""

    @abstractmethod
    def __iter__(self) -> Iterator[JointPartition]: ...

    def item_at(self, index: int) -> JointPartition:
        return self.unrank(index)

    def iter_range(self, start: int, stop: int) -> Iterator[JointPartition]:
        if start == 0 and stop == self.size:
            yield from self
            return
        if start == 0:
            yield from itertools.islice(self, stop)
            return
        for idx in range(start, stop):
            yield self.unrank(idx)

    def __len__(self) -> int:
        return _safe_len(self.size)

    def count(self, value: Any) -> int:
        return 1 if value in self else 0

    @overload
    def __getitem__(self, index: int) -> JointPartition: ...
    @overload
    def __getitem__(self, index: slice) -> _LazySliceSequence[JointPartition]: ...
    def __getitem__(
        self, index: int | slice
    ) -> JointPartition | _LazySliceSequence[JointPartition]:
        if isinstance(index, slice):
            start, stop, step = _slice_bounds(index, self.size)
            return _LazySliceSequence(self, start, stop, step)
        return self.unrank(_normalize_index(index, self.size))

    def __contains__(self, item: object) -> bool:
        if not isinstance(item, JointPartition):
            return False
        return self.contains(item)

    def index(
        self,
        value: Any,
        start: int = 0,
        stop: int = sys.maxsize,
    ) -> int:
        if not isinstance(value, JointPartition):
            raise ValueError(f"{value!r} is not in {type(self).__name__}")
        pos = self.rank(value)
        n = self.size
        lo = start + n if start < 0 else start
        hi = stop + n if stop < 0 else stop
        if lo <= pos < hi:
            return pos
        raise ValueError(f"{value!r} is not in range [{start}, {stop})")


# ---- Family 1: AllJointPartitionsFamily ----


def _all_joint_assignment_counts(p: int, k: int) -> tuple[int, int, int, int]:
    """Counts ``(c_{k-1}, c_k, c_{k+1}, total)`` for ``_joint_assignments(p, k)``."""
    stirling = combinatorics.stirling_second
    c_prev = stirling(p, k - 1) * math.factorial(k) if k - 1 <= p else 0
    c_eq = stirling(p, k) * math.factorial(k + 1) if k <= p else 0
    c_next = stirling(p, k + 1) * math.factorial(k + 1) if k + 1 <= p else 0
    return c_prev, c_eq, c_next, c_prev + c_eq + c_next


def _all_joint_mech_dp(m: int, p: int) -> tuple[tuple[int, ...], ...]:
    """Exact DP table ``dp[rem][b]`` for non-complete ``all_joint_partitions(m, p)``."""
    max_b = min(m, p + 1)
    dp: list[list[int]] = [[0] * (max_b + 1) for _ in range(m)]
    for b in range(2, max_b + 1):
        dp[0][b] = _all_joint_assignment_counts(p, b)[3]
    for rem in range(1, m):
        for b in range(1, max_b + 1):
            total = b * dp[rem - 1][b]
            if b < max_b:
                total += dp[rem - 1][b + 1]
            dp[rem][b] = total
    return tuple(tuple(row) for row in dp)


def _parse_mech_blocks(
    partition: JointPartition, m: int, k: int, mech_pos: dict[int, int]
) -> list[tuple[int, ...]] | None:
    m_blocks: list[tuple[int, ...]] = []
    seen_m: list[int] = []
    for j in range(k):
        mb = partition[j].mechanism
        if not mb or any(u not in mech_pos for u in mb):
            return None
        pos_mb = tuple(mech_pos[u] for u in mb)
        if any(pos_mb[i] >= pos_mb[i + 1] for i in range(len(pos_mb) - 1)):
            return None
        m_blocks.append(pos_mb)
        seen_m.extend(pos_mb)
    if len(seen_m) != m or len(set(seen_m)) != m:
        return None
    labels = [0] * m
    for blk_idx, mb in enumerate(m_blocks):
        for u in mb:
            labels[u] = blk_idx
    _, expected_blocks = combinatorics._set_partition_order(  # pyright: ignore[reportPrivateUsage]
        labels
    )
    return m_blocks if tuple(m_blocks) == expected_blocks else None


def _parse_purv_blocks(
    partition: JointPartition, p: int, k: int, purv_pos: dict[int, int]
) -> list[tuple[int, ...]] | None:
    p_blocks: list[tuple[int, ...]] = []
    seen_p: list[int] = []
    empty_mech_slots = 0
    for j in range(k + 1):
        pb = partition[j].purview
        if not pb:
            if j < k:
                empty_mech_slots += 1
            p_blocks.append(())
            continue
        if any(u not in purv_pos for u in pb):
            return None
        pos_pb = tuple(purv_pos[u] for u in pb)
        if any(pos_pb[i] >= pos_pb[i + 1] for i in range(len(pos_pb) - 1)):
            return None
        p_blocks.append(pos_pb)
        seen_p.extend(pos_pb)
    if len(seen_p) != p or len(set(seen_p)) != p or empty_mech_slots > 1:
        return None
    return p_blocks


def _parse_joint_blocks(
    partition: JointPartition,
    m: int,
    p: int,
    mech_pos: dict[int, int],
    purv_pos: dict[int, int],
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]] | None:
    """Validate a non-complete ``all_joint_partitions`` member and return
    its positional ``(mech_blocks, purv_blocks)``."""
    k = len(partition) - 1
    if k < 2 or k > min(m, p + 1) or partition[k].mechanism:
        return None
    m_blocks = _parse_mech_blocks(partition, m, k, mech_pos)
    if m_blocks is None:
        return None
    p_blocks = _parse_purv_blocks(partition, p, k, purv_pos)
    if p_blocks is None:
        return None
    return m_blocks, p_blocks


class AllJointPartitionsFamily(PartitionFamily):
    """All disintegrating partitions in exact :func:`all_joint_partitions` order."""

    def __init__(
        self,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        unit_labels: UnitLabels | None = None,
    ) -> None:
        self.mechanism = _validate_units(mechanism, "mechanism")
        self.purview = _validate_units(purview, "purview")
        self.unit_labels = unit_labels
        self._m = len(self.mechanism)
        self._p = len(self.purview)
        self._size = combinatorics.joint_partition_count(self._m, self._p)
        self._mech_pos = {u: i for i, u in enumerate(self.mechanism)}
        self._purv_pos = {u: i for i, u in enumerate(self.purview)}
        self._dp: tuple[tuple[int, ...], ...] | None = None

    def _mech_dp(self) -> tuple[tuple[int, ...], ...]:
        if self._dp is None:
            self._dp = _all_joint_mech_dp(self._m, self._p)
        return self._dp

    @property
    def size(self) -> int:
        return self._size

    def _complete_cut(self) -> JointPartition:
        ul = self.unit_labels
        return JointPartition(
            Part(self.mechanism, (), unit_labels=ul),
            Part((), self.purview, unit_labels=ul),
            unit_labels=ul,
        )

    def __iter__(self) -> Iterator[JointPartition]:
        yield from cast(
            "Iterator[JointPartition]",
            all_joint_partitions(
                self.mechanism, self.purview, unit_labels=self.unit_labels
            ),
        )

    def unrank(self, index: int) -> JointPartition:
        idx = _normalize_index(index, self._size)
        if idx == 0:
            return self._complete_cut()
        idx -= 1
        m, p = self._m, self._p
        max_b = min(m, p + 1)
        dp = self._mech_dp()

        blocks: list[list[int]] = [[m - 1]]
        for pos in range(m - 2, -1, -1):
            b = len(blocks)
            stay = dp[pos][b]
            stay_total = b * stay
            if idx < stay_total:
                slot, idx = divmod(idx, stay)
                blocks[slot].insert(0, pos)
            else:
                idx -= stay_total
                assert b < max_b
                blocks.insert(0, [pos])

        k = len(blocks)
        c_prev, c_eq, _, _ = _all_joint_assignment_counts(p, k)
        if idx < c_prev:
            r = k - 1
            perm_count = math.factorial(k)
        elif idx < c_prev + c_eq:
            idx -= c_prev
            r = k
            perm_count = math.factorial(k + 1)
        else:
            idx -= c_prev + c_eq
            r = k + 1
            perm_count = math.factorial(k + 1)

        group_idx, perm_idx = divmod(idx, perm_count)
        grouping = _unrank_k_partition(p, r, group_idx)
        choices: list[tuple[int, ...]] = [
            tuple(self.purview[j] for j in g) for g in grouping
        ]
        if r <= k:
            choices.insert(0, ())
        assignment = _unrank_permutation(choices, perm_idx)
        if r < k:
            assignment = (*assignment, ())

        ul = self.unit_labels
        mech_blocks = (*(tuple(self.mechanism[i] for i in b) for b in blocks), ())
        return JointPartition(
            *(
                Part(mb, pb, unit_labels=ul)
                for mb, pb in zip(mech_blocks, assignment, strict=True)
            ),
            unit_labels=ul,
        )

    def _validate_and_parse(
        self, partition: JointPartition
    ) -> tuple[bool, list[tuple[int, ...]], list[tuple[int, ...]]] | None:
        """Parse an exact ``all_joint_partitions`` member into positional blocks."""
        if partition == self._complete_cut():
            return True, [], []
        parsed = _parse_joint_blocks(
            partition, self._m, self._p, self._mech_pos, self._purv_pos
        )
        if parsed is None:
            return None
        return False, parsed[0], parsed[1]

    def contains(self, partition: JointPartition) -> bool:
        return self._validate_and_parse(partition) is not None

    def contains_cut(self, partition: JointPartition) -> bool:
        return (
            _canonical_cut_signature(partition, self.mechanism, self.purview) is not None
        )

    def rank(self, partition: JointPartition) -> int:
        parsed = self._validate_and_parse(partition)
        if parsed is None:
            raise ValueError(f"{partition!r} is not in AllJointPartitionsFamily")
        is_complete, m_blocks, p_blocks = parsed
        if is_complete:
            return 0

        m, p = self._m, self._p
        dp = self._mech_dp()
        labels = [0] * m
        for blk_idx, mb in enumerate(m_blocks):
            for u in mb:
                labels[u] = blk_idx
        choices_key, _ = combinatorics._set_partition_order(  # pyright: ignore[reportPrivateUsage]
            labels
        )
        rank = 1
        b = 1
        for step, choice in enumerate(choices_key):
            rem = m - 2 - step
            if choice < b:
                rank += choice * dp[rem][b]
            else:
                rank += b * dp[rem][b]
                b += 1

        k = len(m_blocks)
        nonempty_p = tuple(sorted(pb for pb in p_blocks if pb))
        r = len(nonempty_p)
        c_prev, c_eq, _, _ = _all_joint_assignment_counts(p, k)
        if r == k - 1:
            perm_count = math.factorial(k)
            choices: list[tuple[int, ...]] = [(), *nonempty_p]
            perm_seq = p_blocks[:k]
        elif r == k:
            rank += c_prev
            perm_count = math.factorial(k + 1)
            choices = [(), *nonempty_p]
            perm_seq = p_blocks
        else:
            rank += c_prev + c_eq
            perm_count = math.factorial(k + 1)
            choices = list(nonempty_p)
            perm_seq = p_blocks

        group_rank = _rank_k_partition(nonempty_p, p)
        perm_rank = _rank_permutation(choices, perm_seq)
        return rank + group_rank * perm_count + perm_rank

    def __repr__(self) -> str:
        return (
            f"AllJointPartitionsFamily(mechanism={self.mechanism!r}, "
            f"purview={self.purview!r}, size={self._size:,})"
        )


# ---- Family 2: ComponentPreservingFamily ----


def _normalize_components(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    components: Sequence[tuple[Sequence[int], Sequence[int]]],
) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    mech_set = set(mechanism)
    purv_set = set(purview)
    used_m: set[int] = set()
    used_p: set[int] = set()
    normalized: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    for raw_m, raw_p in components:
        mc = tuple(sorted(int(u) for u in raw_m))
        pc = tuple(sorted(int(u) for u in raw_p))
        if not mc or not pc:
            raise ValueError(
                "each dependency component must have non-empty "
                "mechanism and purview slices"
            )
        if len(set(mc)) != len(mc) or len(set(pc)) != len(pc):
            raise ValueError("duplicate unit inside a dependency component")
        if not (set(mc) <= mech_set and set(pc) <= purv_set):
            raise ValueError("component units must lie within mechanism and purview")
        if used_m.intersection(mc) or used_p.intersection(pc):
            raise ValueError("dependency components must be pairwise disjoint")
        used_m.update(mc)
        used_p.update(pc)
        normalized.append((mc, pc))
    normalized.sort()
    return tuple(normalized)


class _PinnedKPartitionCodec:
    """Knuth Gray-code ``k_partitions(p, r)`` codec constrained by pinned groups."""

    __slots__ = (
        "_fast_label",
        "_fast_path",
        "_free_only",
        "_group_min",
        "_group_of",
        "_k",
        "_max_pinned_min",
        "_memo",
        "_p",
        "_r",
        "_rem_free_le",
    )

    def __init__(
        self,
        p: int,
        groups: tuple[tuple[int, ...], ...],
        free_only: bool,
    ) -> None:
        self._p = p
        self._k = len(groups)
        self._free_only = free_only
        self._r = self._k + int(free_only)
        ordered = sorted(groups, key=lambda g: g[0])
        self._group_min = tuple(g[0] for g in ordered)
        self._max_pinned_min = max(self._group_min)
        group_of = [-1] * p
        for g_idx, g in enumerate(ordered):
            for pos in g:
                group_of[pos] = g_idx
        self._group_of = tuple(group_of)

        rem_free = [0] * p
        acc = 0
        first_free = p
        for pos in range(p):
            if group_of[pos] == -1:
                acc += 1
                if first_free == p:
                    first_free = pos
            rem_free[pos] = acc
        self._rem_free_le = tuple(rem_free)
        self._fast_path = first_free > self._max_pinned_min
        self._fast_label = tuple(group_of)
        self._memo: dict[tuple[int, int, tuple[int, ...], bool], int] = {}

    def _base_mu_eq_1(
        self, pos: int, group_labels: tuple[int, ...], free_only_closed: bool
    ) -> int:
        owner = -1
        for g, lbl in enumerate(group_labels):
            if lbl > 0:
                return 0
            if lbl == 0:
                if owner != -1:
                    return 0
                owner = g
        for x in range(pos + 1):
            g = self._group_of[x]
            if g != -1:
                if owner == -1:
                    owner = g
                elif owner != g:
                    return 0
        if not free_only_closed:
            return 1 if owner == -1 else 0
        return 1 if owner != -1 else 0

    def _base_mu_eq_nu(
        self, pos: int, group_labels: tuple[int, ...], free_only_closed: bool
    ) -> int:
        mu = pos + 1
        used_by: dict[int, int] = {}
        for g, lbl in enumerate(group_labels):
            if lbl >= 0:
                if lbl >= mu or lbl in used_by:
                    return 0
                used_by[lbl] = g
        assigned_g: dict[int, int] = {
            g: lbl for g, lbl in enumerate(group_labels) if lbl >= 0
        }
        for x in range(mu):
            g = self._group_of[x]
            if g == -1:
                continue
            prev_lbl = assigned_g.get(g)
            if prev_lbl is not None and prev_lbl != x:
                return 0
            prev_g = used_by.get(x)
            if prev_g is not None and prev_g != g:
                return 0
            assigned_g[g] = x
            used_by[x] = g
        if not free_only_closed:
            return 1 if len(used_by) == mu - 1 else 0
        return 1 if len(used_by) == mu else 0

    def _step_new(
        self,
        pos: int,
        mu: int,
        group_labels: tuple[int, ...],
        free_only_closed: bool,
        lbl: int,
    ) -> tuple[int, tuple[int, ...], bool] | None:
        g = self._group_of[pos]
        if g == -1:
            owner = next(
                (idx_g for idx_g, gl in enumerate(group_labels) if gl == lbl), -1
            )
            if owner != -1:
                if self._group_min[owner] < pos:
                    return None
                new_gl = list(group_labels)
                new_gl[owner] = -2
                return mu - 1, tuple(new_gl), free_only_closed
            return None if free_only_closed else (mu - 1, group_labels, True)
        if (
            pos != self._group_min[g]
            or group_labels[g] not in (-1, lbl)
            or any(idx_g != g and gl == lbl for idx_g, gl in enumerate(group_labels))
        ):
            return None
        new_gl = list(group_labels)
        new_gl[g] = -2
        return mu - 1, tuple(new_gl), free_only_closed

    def _step_attach(
        self,
        pos: int,
        mu: int,
        group_labels: tuple[int, ...],
        free_only_closed: bool,
        lbl: int,
    ) -> tuple[int, tuple[int, ...], bool] | None:
        g = self._group_of[pos]
        if g == -1 or group_labels[g] == lbl:
            return mu, group_labels, free_only_closed
        if group_labels[g] != -1 or any(
            idx_g != g and gl == lbl for idx_g, gl in enumerate(group_labels)
        ):
            return None
        new_gl = list(group_labels)
        new_gl[g] = lbl
        return mu, tuple(new_gl), free_only_closed

    def _step_general(
        self,
        pos: int,
        mu: int,
        group_labels: tuple[int, ...],
        free_only_closed: bool,
        is_new: bool,
        lbl: int,
    ) -> tuple[int, tuple[int, ...], bool] | None:
        if is_new:
            return self._step_new(pos, mu, group_labels, free_only_closed, lbl)
        return self._step_attach(pos, mu, group_labels, free_only_closed, lbl)

    def _count_general(
        self, pos: int, mu: int, group_labels: tuple[int, ...], free_only_closed: bool
    ) -> int:
        if mu < 1 or pos + 1 < mu:
            return 0
        if mu == 1:
            return self._base_mu_eq_1(pos, group_labels, free_only_closed)
        if mu == pos + 1:
            return self._base_mu_eq_nu(pos, group_labels, free_only_closed)
        key = (pos, mu, group_labels, free_only_closed)
        cached = self._memo.get(key)
        if cached is not None:
            return cached
        total = 0
        nxt = self._step_general(pos, mu, group_labels, free_only_closed, True, mu - 1)
        if nxt is not None:
            total += self._count_general(pos - 1, *nxt)
        for lbl in range(mu):
            nxt = self._step_general(pos, mu, group_labels, free_only_closed, False, lbl)
            if nxt is not None:
                total += self._count_general(pos - 1, *nxt)
        self._memo[key] = total
        return total

    def _count_fast(self, pos: int, mu: int) -> int:
        if pos < 0:
            return 1 if mu == 0 else 0
        rem_f = self._rem_free_le[pos]
        if mu == self._k + 1:
            return 0 if rem_f == 0 else (self._k + 1) ** rem_f - self._k**rem_f
        if pos >= self._max_pinned_min:
            return self._k**rem_f
        return 1

    def _fast_branches(
        self, pos: int, mu: int, direction: int
    ) -> list[tuple[bool, int, int]]:
        g = self._fast_label[pos]
        if g != -1:
            if pos == self._group_min[g]:
                return [(True, mu - 1, mu - 1)] if g == mu - 1 else []
            return [(False, g, mu)] if g < mu else []
        can_attach = mu == self._k or (pos > 0 and self._rem_free_le[pos - 1] > 0)
        branches: list[tuple[bool, int, int]] = []
        if direction == 1:
            if mu == self._k + 1:
                branches.append((True, self._k, self._k))
            if can_attach:
                branches.extend((False, lbl, mu) for lbl in range(mu - 1, -1, -1))
        else:
            if can_attach:
                branches.extend((False, lbl, mu) for lbl in range(mu))
            if mu == self._k + 1:
                branches.append((True, self._k, self._k))
        return branches

    def unrank(self, idx: int) -> tuple[tuple[int, ...], ...]:
        p, r = self._p, self._r
        if r == 1:
            return (tuple(range(p)),)
        if r == p:
            return tuple((i,) for i in range(p))
        a = [0] * p
        mu = r
        nu = p
        sigma = 0
        direction = 1
        if self._fast_path:
            while 1 < mu < nu:
                pos = nu - 1
                for is_new, lbl, next_mu in self._fast_branches(pos, mu, direction):
                    cnt = self._count_fast(pos - 1, next_mu)
                    if idx < cnt:
                        a[pos] = lbl
                        if is_new:
                            sigma = (mu + sigma) % 2
                            mu = next_mu
                        else:
                            if (lbl + sigma) % 2:
                                direction = -direction
                            sigma = 0
                        nu -= 1
                        break
                    idx -= cnt
            if mu == nu:
                for j in range(nu):
                    a[j] = j
        else:
            gl = (-1,) * self._k
            closed = not self._free_only
            while 1 < mu < nu:
                pos = nu - 1
                ordered_moves = (
                    [(True, mu - 1), *((False, lbl) for lbl in range(mu - 1, -1, -1))]
                    if direction == 1
                    else [*((False, lbl) for lbl in range(mu)), (True, mu - 1)]
                )
                for is_new, lbl in ordered_moves:
                    nxt = self._step_general(pos, mu, gl, closed, is_new, lbl)
                    if nxt is None:
                        continue
                    cnt = self._count_general(pos - 1, *nxt)
                    if cnt == 0:
                        continue
                    if idx < cnt:
                        a[pos] = lbl
                        if is_new:
                            sigma = (mu + sigma) % 2
                        else:
                            if (lbl + sigma) % 2:
                                direction = -direction
                            sigma = 0
                        mu, gl, closed = nxt
                        nu -= 1
                        break
                    idx -= cnt
            if mu == nu:
                for j in range(nu):
                    a[j] = j
        blocks: list[list[int]] = [[] for _ in range(r)]
        for pos, lbl in enumerate(a):
            blocks[lbl].append(pos)
        return tuple(tuple(b) for b in blocks)

    def rank(self, blocks: tuple[tuple[int, ...], ...]) -> int:
        p, r = self._p, self._r
        if r <= 1 or r == p:
            return 0
        labels = [0] * p
        is_new_arr = [False] * p
        for lbl, block in enumerate(blocks):
            is_new_arr[block[0]] = True
            for pos in block:
                labels[pos] = lbl
        mu = r
        nu = p
        sigma = 0
        direction = 1
        total_rank = 0
        if self._fast_path:
            while 1 < mu < nu:
                pos = nu - 1
                target = (is_new_arr[pos], labels[pos])
                for is_new, lbl, next_mu in self._fast_branches(pos, mu, direction):
                    if (is_new, lbl) == target:
                        if is_new:
                            sigma = (mu + sigma) % 2
                            mu = next_mu
                        else:
                            if (lbl + sigma) % 2:
                                direction = -direction
                            sigma = 0
                        nu -= 1
                        break
                    total_rank += self._count_fast(pos - 1, next_mu)
            return total_rank

        gl = (-1,) * self._k
        closed = not self._free_only
        while 1 < mu < nu:
            pos = nu - 1
            target = (is_new_arr[pos], labels[pos])
            ordered_moves = (
                [(True, mu - 1), *((False, lbl) for lbl in range(mu - 1, -1, -1))]
                if direction == 1
                else [*((False, lbl) for lbl in range(mu)), (True, mu - 1)]
            )
            for is_new, lbl in ordered_moves:
                nxt = self._step_general(pos, mu, gl, closed, is_new, lbl)
                if nxt is None:
                    continue
                if (is_new, lbl) == target:
                    if is_new:
                        sigma = (mu + sigma) % 2
                    else:
                        if (lbl + sigma) % 2:
                            direction = -direction
                        sigma = 0
                    mu, gl, closed = nxt
                    nu -= 1
                    break
                total_rank += self._count_general(pos - 1, *nxt)
        return total_rank

    def iter_all(self) -> Iterator[tuple[tuple[int, ...], ...]]:
        p, r = self._p, self._r
        if r == 1:
            yield (tuple(range(p)),)
            return
        if r == p:
            yield tuple((i,) for i in range(p))
            return
        a = [0] * p

        def emit() -> tuple[tuple[int, ...], ...]:
            blocks: list[list[int]] = [[] for _ in range(r)]
            for pos, lbl in enumerate(a):
                blocks[lbl].append(pos)
            return tuple(tuple(b) for b in blocks)

        if self._fast_path:

            def dfs_fast(
                nu: int, mu: int, sigma: int, direction: int
            ) -> Iterator[tuple[tuple[int, ...], ...]]:
                if mu == 1:
                    for j in range(nu):
                        a[j] = 0
                    yield emit()
                    return
                if mu == nu:
                    for j in range(nu):
                        a[j] = j
                    yield emit()
                    return
                pos = nu - 1
                for is_new, lbl, next_mu in self._fast_branches(pos, mu, direction):
                    if self._count_fast(pos - 1, next_mu) == 0:
                        continue
                    a[pos] = lbl
                    if is_new:
                        yield from dfs_fast(nu - 1, next_mu, (mu + sigma) % 2, direction)
                    else:
                        next_dir = -direction if (lbl + sigma) % 2 else direction
                        yield from dfs_fast(nu - 1, mu, 0, next_dir)

            yield from dfs_fast(p, r, 0, 1)
            return

        def dfs_general(
            nu: int,
            mu: int,
            sigma: int,
            direction: int,
            gl: tuple[int, ...],
            closed: bool,
        ) -> Iterator[tuple[tuple[int, ...], ...]]:
            if mu == 1:
                if self._base_mu_eq_1(nu - 1, gl, closed):
                    for j in range(nu):
                        a[j] = 0
                    yield emit()
                return
            if mu == nu:
                if self._base_mu_eq_nu(nu - 1, gl, closed):
                    for j in range(nu):
                        a[j] = j
                    yield emit()
                return
            pos = nu - 1
            ordered_moves = (
                [(True, mu - 1), *((False, lbl) for lbl in range(mu - 1, -1, -1))]
                if direction == 1
                else [*((False, lbl) for lbl in range(mu)), (True, mu - 1)]
            )
            for is_new, lbl in ordered_moves:
                nxt = self._step_general(pos, mu, gl, closed, is_new, lbl)
                if nxt is None or self._count_general(pos - 1, *nxt) == 0:
                    continue
                a[pos] = lbl
                next_mu, next_gl, next_closed = nxt
                if is_new:
                    yield from dfs_general(
                        nu - 1,
                        next_mu,
                        (mu + sigma) % 2,
                        direction,
                        next_gl,
                        next_closed,
                    )
                else:
                    next_dir = -direction if (lbl + sigma) % 2 else direction
                    yield from dfs_general(
                        nu - 1, next_mu, 0, next_dir, next_gl, next_closed
                    )

        yield from dfs_general(p, r, 0, 1, (-1,) * self._k, not self._free_only)


class ComponentPreservingFamily(PartitionFamily):
    """All disintegrating partitions keeping every dependency component intact."""

    def __init__(
        self,
        mechanism: tuple[int, ...],
        purview: tuple[int, ...],
        components: Sequence[tuple[Sequence[int], Sequence[int]]],
        unit_labels: UnitLabels | None = None,
    ) -> None:
        self.mechanism = _validate_units(mechanism, "mechanism")
        self.purview = _validate_units(purview, "purview")
        self.components = _normalize_components(self.mechanism, self.purview, components)
        self.unit_labels = unit_labels
        self._m = len(self.mechanism)
        self._p = len(self.purview)
        self._mech_pos = {u: i for i, u in enumerate(self.mechanism)}
        self._purv_pos = {u: i for i, u in enumerate(self.purview)}
        self._comp_mech_pos = tuple(
            tuple(self._mech_pos[u] for u in mc) for mc, _ in self.components
        )
        self._comp_purv_pos = tuple(
            tuple(self._purv_pos[u] for u in pc) for _, pc in self.components
        )
        used_m = {i for mc in self._comp_mech_pos for i in mc}
        used_p = {j for pc in self._comp_purv_pos for j in pc}
        self._free_m = tuple(i for i in range(self._m) if i not in used_m)
        self._free_p = tuple(j for j in range(self._p) if j not in used_p)

        if not self.components:
            self._fallback_all: AllJointPartitionsFamily | None = (
                AllJointPartitionsFamily(self.mechanism, self.purview, unit_labels)
            )
            self._size = self._fallback_all.size
            self._role: tuple[tuple[int, int], ...] = ()
            self._rem_comp_right: tuple[int, ...] = ()
            self._dp: tuple[tuple[tuple[int, ...], ...], ...] = ()
            return

        if self._free_m and self._free_p:
            raise ValueError(
                "ComponentPreservingFamily currently requires either no free "
                "mechanism units or no free purview units"
            )
        self._fallback_all = None

        role: list[tuple[int, int]] = [(0, -1)] * self._m
        for c, mc in enumerate(self._comp_mech_pos):
            rightmost = mc[-1]
            for pos in mc:
                role[pos] = (1, c) if pos == rightmost else (2, c)
        self._role = tuple(role)

        rem_comp = [0] * self._m
        acc = 0
        for pos in range(self._m):
            rem_comp[pos] = acc
            if role[pos][0] == 1:
                acc += 1
        self._rem_comp_right = tuple(rem_comp)

        self._dp = self._build_mech_dp()
        init_kind, _ = self._role[self._m - 1]
        self._size = (
            self._dp[self._m - 1][1][0]
            if init_kind == 1
            else self._dp[self._m - 1][0][1]
        )

    def _build_mech_dp(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        m = self._m
        max_b = min(m, self._p + 1)
        n_fp = len(self._free_p)
        dp: list[list[list[int]]] = [
            [[0] * (max_b + 1) for _ in range(max_b + 1)] for _ in range(m)
        ]
        for b_c in range(max_b + 1):
            for b_f in range(2):
                k = b_c + b_f
                if 2 <= k <= max_b:
                    dp[0][b_c][b_f] = (b_c + 1) ** n_fp if b_f == 0 else 1

        for rem in range(1, m):
            pos = rem - 1
            kind, _ = self._role[pos]
            rem_c = self._rem_comp_right[pos]
            for b_c in range(max_b + 1):
                for b_f in range(max_b - b_c + 1):
                    if b_c + b_f == 0:
                        continue
                    if kind == 2:
                        dp[rem][b_c][b_f] = dp[rem - 1][b_c][b_f]
                    elif kind == 1:
                        total = b_c * dp[rem - 1][b_c][b_f]
                        if b_f > 0:
                            total += b_f * dp[rem - 1][b_c + 1][b_f - 1]
                        if b_c + b_f < max_b:
                            total += dp[rem - 1][b_c + 1][b_f]
                        dp[rem][b_c][b_f] = total
                    else:
                        total = (b_c + b_f) * dp[rem - 1][b_c][b_f]
                        if b_c + b_f < max_b and b_f < 1 + rem_c:
                            total += dp[rem - 1][b_c][b_f + 1]
                        dp[rem][b_c][b_f] = total
        return tuple(tuple(tuple(row) for row in layer) for layer in dp)

    @property
    def size(self) -> int:
        return self._size

    def _pinned_groups_for_mech_blocks(
        self, blocks: Sequence[Sequence[int]]
    ) -> tuple[tuple[int, ...], ...]:
        block_of_comp = [-1] * len(self.components)
        for blk_idx, blk in enumerate(blocks):
            for pos in blk:
                kind, comp = self._role[pos]
                if kind == 1:
                    block_of_comp[comp] = blk_idx
        per_block: list[list[int]] = [[] for _ in range(len(blocks))]
        for comp, blk_idx in enumerate(block_of_comp):
            per_block[blk_idx].extend(self._comp_purv_pos[comp])
        return tuple(tuple(sorted(g)) for g in per_block)

    def _build_partition(
        self,
        mech_blocks: Sequence[Sequence[int]],
        purv_blocks: Sequence[tuple[int, ...]],
    ) -> JointPartition:
        ul = self.unit_labels
        parts = [
            Part(
                tuple(self.mechanism[i] for i in mb),
                tuple(self.purview[j] for j in pb),
                unit_labels=ul,
            )
            for mb, pb in zip(mech_blocks, purv_blocks[:-1], strict=True)
        ]
        parts.append(
            Part((), tuple(self.purview[j] for j in purv_blocks[-1]), unit_labels=ul)
        )
        return JointPartition(*parts, unit_labels=ul)

    def _purview_assignment_from_knuth(
        self,
        pinned: tuple[tuple[int, ...], ...],
        knuth_blocks: tuple[tuple[int, ...], ...],
    ) -> list[tuple[int, ...]]:
        k = len(pinned)
        block_for_pos: dict[int, tuple[int, ...]] = {}
        for kb in knuth_blocks:
            for pos in kb:
                block_for_pos[pos] = kb
        assignment: list[tuple[int, ...]] = []
        used: set[tuple[int, ...]] = set()
        for g in pinned:
            kb = block_for_pos[g[0]]
            assignment.append(kb)
            used.add(kb)
        if len(knuth_blocks) == k:
            assignment.append(())
        else:
            free_block = next(kb for kb in knuth_blocks if kb not in used)
            assignment.append(free_block)
        return assignment

    def _iter_mech_partitions(self) -> Iterator[list[list[int]]]:
        if self._size == 0:
            return
        m = self._m
        max_b = min(m, self._p + 1)
        dp = self._dp
        init_kind, init_comp = self._role[m - 1]
        blocks: list[list[int]] = [[m - 1]]
        is_comp: list[bool] = [init_kind == 1]
        comp_block: dict[int, list[int]] = (
            {init_comp: blocks[0]} if init_kind == 1 else {}
        )

        def dfs(pos: int, b_c: int, b_f: int) -> Iterator[list[list[int]]]:
            if pos < 0:
                if dp[0][b_c][b_f] > 0:
                    yield [list(b) for b in blocks]
                return
            kind, comp = self._role[pos]
            if kind == 2:
                target = comp_block[comp]
                target.insert(0, pos)
                yield from dfs(pos - 1, b_c, b_f)
                target.pop(0)
                return
            if kind == 1:
                for j in range(len(blocks)):
                    was_comp = is_comp[j]
                    nb_c, nb_f = (b_c, b_f) if was_comp else (b_c + 1, b_f - 1)
                    if dp[pos][nb_c][nb_f] == 0:
                        continue
                    blocks[j].insert(0, pos)
                    is_comp[j] = True
                    comp_block[comp] = blocks[j]
                    yield from dfs(pos - 1, nb_c, nb_f)
                    del comp_block[comp]
                    is_comp[j] = was_comp
                    blocks[j].pop(0)
                if b_c + b_f < max_b and dp[pos][b_c + 1][b_f] > 0:
                    new_blk = [pos]
                    blocks.insert(0, new_blk)
                    is_comp.insert(0, True)
                    comp_block[comp] = new_blk
                    yield from dfs(pos - 1, b_c + 1, b_f)
                    del comp_block[comp]
                    is_comp.pop(0)
                    blocks.pop(0)
                return
            for j in range(len(blocks)):
                if dp[pos][b_c][b_f] == 0:
                    continue
                blocks[j].insert(0, pos)
                yield from dfs(pos - 1, b_c, b_f)
                blocks[j].pop(0)
            if (
                b_c + b_f < max_b
                and b_f < 1 + self._rem_comp_right[pos]
                and dp[pos][b_c][b_f + 1] > 0
            ):
                blocks.insert(0, [pos])
                is_comp.insert(0, False)
                yield from dfs(pos - 1, b_c, b_f + 1)
                is_comp.pop(0)
                blocks.pop(0)

        yield from dfs(m - 2, int(init_kind == 1), int(init_kind == 0))

    def __iter__(self) -> Iterator[JointPartition]:
        if self._fallback_all is not None:
            yield from self._fallback_all
            return
        if not self._free_p:
            for m_blocks in self._iter_mech_partitions():
                pinned = self._pinned_groups_for_mech_blocks(m_blocks)
                yield self._build_partition(m_blocks, (*pinned, ()))
            return
        for m_blocks in self._iter_mech_partitions():
            pinned = self._pinned_groups_for_mech_blocks(m_blocks)
            for free_only in (False, True):
                codec = _PinnedKPartitionCodec(self._p, pinned, free_only)
                for knuth_blocks in codec.iter_all():
                    assignment = self._purview_assignment_from_knuth(
                        pinned, knuth_blocks
                    )
                    yield self._build_partition(m_blocks, assignment)

    def unrank(self, index: int) -> JointPartition:
        if self._fallback_all is not None:
            return self._fallback_all.unrank(index)
        idx = _normalize_index(index, self._size)
        m = self._m
        max_b = min(m, self._p + 1)
        dp = self._dp
        init_kind, init_comp = self._role[m - 1]
        blocks: list[list[int]] = [[m - 1]]
        is_comp: list[bool] = [init_kind == 1]
        comp_block: dict[int, list[int]] = (
            {init_comp: blocks[0]} if init_kind == 1 else {}
        )
        b_c = int(init_kind == 1)
        b_f = int(init_kind == 0)

        for pos in range(m - 2, -1, -1):
            kind, comp = self._role[pos]
            if kind == 2:
                comp_block[comp].insert(0, pos)
                continue
            if kind == 1:
                placed = False
                for j in range(len(blocks)):
                    was_comp = is_comp[j]
                    nb_c, nb_f = (b_c, b_f) if was_comp else (b_c + 1, b_f - 1)
                    cnt = dp[pos][nb_c][nb_f]
                    if idx < cnt:
                        blocks[j].insert(0, pos)
                        is_comp[j] = True
                        comp_block[comp] = blocks[j]
                        b_c, b_f = nb_c, nb_f
                        placed = True
                        break
                    idx -= cnt
                if not placed:
                    assert b_c + b_f < max_b
                    new_blk = [pos]
                    blocks.insert(0, new_blk)
                    is_comp.insert(0, True)
                    comp_block[comp] = new_blk
                    b_c += 1
                continue
            stay = dp[pos][b_c][b_f]
            stay_total = len(blocks) * stay
            if idx < stay_total:
                slot, idx = divmod(idx, stay)
                blocks[slot].insert(0, pos)
            else:
                idx -= stay_total
                assert b_c + b_f < max_b
                blocks.insert(0, [pos])
                is_comp.insert(0, False)
                b_f += 1

        pinned = self._pinned_groups_for_mech_blocks(blocks)
        if not self._free_p:
            return self._build_partition(blocks, (*pinned, ()))
        k = len(blocks)
        n_fp = len(self._free_p)
        count_r_k = k**n_fp
        if idx < count_r_k:
            codec = _PinnedKPartitionCodec(self._p, pinned, free_only=False)
            knuth_blocks = codec.unrank(idx)
        else:
            codec = _PinnedKPartitionCodec(self._p, pinned, free_only=True)
            knuth_blocks = codec.unrank(idx - count_r_k)
        assignment = self._purview_assignment_from_knuth(pinned, knuth_blocks)
        return self._build_partition(blocks, assignment)

    def _validate_and_parse(
        self, partition: JointPartition
    ) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]] | None:
        parsed = _parse_joint_blocks(
            partition, self._m, self._p, self._mech_pos, self._purv_pos
        )
        if parsed is None:
            return None
        m_blocks, p_blocks = parsed
        labels = [0] * self._m
        for blk_idx, mb in enumerate(m_blocks):
            for u in mb:
                labels[u] = blk_idx
        p_owner = [-1] * self._p
        for slot, pb in enumerate(p_blocks):
            for u in pb:
                p_owner[u] = slot
        for mc, pc in zip(self._comp_mech_pos, self._comp_purv_pos, strict=True):
            slot = labels[mc[0]]
            if any(labels[u] != slot for u in mc[1:]) or any(
                p_owner[u] != slot for u in pc
            ):
                return None
        return m_blocks, p_blocks

    def contains(self, partition: JointPartition) -> bool:
        if self._fallback_all is not None:
            return self._fallback_all.contains(partition)
        return self._validate_and_parse(partition) is not None

    def contains_cut(self, partition: JointPartition) -> bool:
        if self._fallback_all is not None:
            return self._fallback_all.contains_cut(partition)
        sig = _canonical_cut_signature(partition, self.mechanism, self.purview)
        if sig is None:
            return False
        parts, is_complete = sig
        if is_complete:
            return False
        m_owner: dict[int, int] = {}
        p_owner: dict[int, int] = {}
        for part_idx, (mp, pp) in enumerate(parts):
            for u in mp:
                m_owner[u] = part_idx
            for v in pp:
                p_owner[v] = part_idx
        for mc, pc in self.components:
            slot = m_owner[mc[0]]
            if any(m_owner[u] != slot for u in mc[1:]):
                return False
            if any(p_owner[v] != slot for v in pc):
                return False
        return True

    def rank(self, partition: JointPartition) -> int:
        if self._fallback_all is not None:
            return self._fallback_all.rank(partition)
        parsed = self._validate_and_parse(partition)
        if parsed is None:
            raise ValueError(f"{partition!r} is not in ComponentPreservingFamily")
        m_blocks, p_blocks = parsed
        m = self._m
        dp = self._dp
        labels = [0] * m
        for blk_idx, mb in enumerate(m_blocks):
            for u in mb:
                labels[u] = blk_idx
        choices_key, _ = combinatorics._set_partition_order(  # pyright: ignore[reportPrivateUsage]
            labels
        )

        init_kind, _ = self._role[m - 1]
        is_comp: list[bool] = [init_kind == 1]
        b_c = int(init_kind == 1)
        b_f = int(init_kind == 0)
        rank = 0
        for step, choice in enumerate(choices_key):
            pos = m - 2 - step
            kind, _ = self._role[pos]
            if kind == 2:
                continue
            if kind == 1:
                if choice < len(is_comp):
                    for j in range(choice):
                        nb_c, nb_f = (b_c, b_f) if is_comp[j] else (b_c + 1, b_f - 1)
                        rank += dp[pos][nb_c][nb_f]
                    if not is_comp[choice]:
                        is_comp[choice] = True
                        b_c += 1
                        b_f -= 1
                else:
                    for j in range(len(is_comp)):
                        nb_c, nb_f = (b_c, b_f) if is_comp[j] else (b_c + 1, b_f - 1)
                        rank += dp[pos][nb_c][nb_f]
                    is_comp.insert(0, True)
                    b_c += 1
                continue
            stay = dp[pos][b_c][b_f]
            if choice < len(is_comp):
                rank += choice * stay
            else:
                rank += len(is_comp) * stay
                is_comp.insert(0, False)
                b_f += 1

        if not self._free_p:
            return rank

        k = len(m_blocks)
        pinned = self._pinned_groups_for_mech_blocks(m_blocks)
        nonempty_p = tuple(sorted(pb for pb in p_blocks if pb))
        if len(nonempty_p) == k:
            codec = _PinnedKPartitionCodec(self._p, pinned, free_only=False)
            return rank + codec.rank(nonempty_p)
        codec = _PinnedKPartitionCodec(self._p, pinned, free_only=True)
        return rank + (k ** len(self._free_p)) + codec.rank(nonempty_p)

    def __repr__(self) -> str:
        return (
            f"ComponentPreservingFamily(mechanism={self.mechanism!r}, "
            f"purview={self.purview!r}, components={len(self.components)}, "
            f"size={self._size:,})"
        )


# ---- Lazy RIA & MICE tie sequences ----


class PartitionTieSequence(Sequence["RepertoireIrreducibilityAnalysis"]):
    """Compact, ordered, lazily iterable view of partition-tied RIAs.

    ``ties[0]`` is always the exact winning :class:`RepertoireIrreducibilityAnalysis`
    instance (``ties[0] is winner``). Remaining ties are materialized on demand
    with shared immutable arrays and dynamic ``_state_ties`` linkage.
    """

    __slots__ = ("_family", "_winner", "_zero_loss")

    def __init__(
        self,
        winner: RepertoireIrreducibilityAnalysis,
        family: PartitionFamily,
        *,
        zero_loss: bool = True,
    ) -> None:
        if family.size < 1:
            raise ValueError("PartitionTieSequence requires a non-empty family")
        self._winner = winner
        self._family = family
        self._zero_loss = zero_loss

    @property
    def winner(self) -> RepertoireIrreducibilityAnalysis:
        return self._winner

    @property
    def partitions(self) -> PartitionFamily:
        return self._family

    @property
    def zero_loss(self) -> bool:
        return self._zero_loss

    @property
    def size(self) -> int:
        return self._family.size

    def _materialize_ria(
        self, partition: JointPartition
    ) -> RepertoireIrreducibilityAnalysis:
        from pyphi.models.ria import RepertoireIrreducibilityAnalysis

        w = self._winner
        if partition == w.partition:
            return w
        signed_norm = 0.0 if self._zero_loss else w.signed_normalized_phi
        ria = RepertoireIrreducibilityAnalysis(
            phi=w.signed_phi,
            direction=w.direction,
            mechanism=w.mechanism,
            purview=w.purview,
            partition=partition,
            repertoire=None,
            partitioned_repertoire=None,
            specified_state=w.specified_state,
            mechanism_state=w.mechanism_state,
            current_state=w.current_state,
            unit_labels=w.unit_labels,
            selectivity=w.selectivity,
            reasons=w.reasons,
            signed_phi=w.signed_phi,
            partition_margin=w.partition_margin,
            signed_normalized_phi=signed_norm,
            precision=w.precision,
            _derive_normalization=not self._zero_loss and signed_norm is None,
        )
        ria._repertoire = w._repertoire  # pyright: ignore[reportPrivateUsage]
        ria._partitioned_repertoire = w._partitioned_repertoire  # pyright: ignore[reportPrivateUsage]
        object.__setattr__(ria, "_partition_ties", self)
        ria._state_ties = w._state_ties  # pyright: ignore[reportPrivateUsage]
        return ria

    def item_at(self, index: int) -> RepertoireIrreducibilityAnalysis:
        if index == 0:
            return self._winner
        return self._materialize_ria(self._family.unrank(index))

    def iter_range(
        self, start: int, stop: int
    ) -> Iterator[RepertoireIrreducibilityAnalysis]:
        if start == 0 and stop == self.size:
            yield from self
            return
        for offset, part in enumerate(self._family.iter_range(start, stop)):
            if start + offset == 0:
                yield self._winner
            else:
                yield self._materialize_ria(part)

    def contains_partition(self, partition: JointPartition) -> bool:
        return self._family.contains(partition)

    def contains_cut(self, partition: JointPartition) -> bool:
        return self._family.contains_cut(partition)

    def partition_index(self, partition: JointPartition) -> int:
        return self._family.rank(partition)

    def __len__(self) -> int:
        return _safe_len(self._family.size)

    def count(self, value: Any) -> int:
        return 1 if value in self else 0

    def __iter__(self) -> Iterator[RepertoireIrreducibilityAnalysis]:
        it = iter(self._family)
        try:
            next(it)
        except StopIteration:
            return
        yield self._winner
        for part in it:
            yield self._materialize_ria(part)

    @overload
    def __getitem__(self, index: int) -> RepertoireIrreducibilityAnalysis: ...
    @overload
    def __getitem__(
        self, index: slice
    ) -> _LazySliceSequence[RepertoireIrreducibilityAnalysis]: ...
    def __getitem__(
        self, index: int | slice
    ) -> (
        RepertoireIrreducibilityAnalysis
        | _LazySliceSequence[RepertoireIrreducibilityAnalysis]
    ):
        if isinstance(index, slice):
            start, stop, step = _slice_bounds(index, self.size)
            return _LazySliceSequence(self, start, stop, step)
        return self.item_at(_normalize_index(index, self.size))

    def __contains__(self, item: object) -> bool:
        from pyphi.models.ria import RepertoireIrreducibilityAnalysis

        if not isinstance(item, RepertoireIrreducibilityAnalysis):
            return False
        if item is self._winner:
            return True
        return item == self._winner and self._family.contains(item.partition)

    def __repr__(self) -> str:
        return (
            f"PartitionTieSequence(size={self.size:,}, "
            f"family={type(self._family).__name__}, "
            f"first={self._winner.partition!r})"
        )


class MappedMiceTieSequence(Sequence["MaximallyIrreducibleCauseOrEffect"]):
    """Lazy ``Sequence[MICE]`` view wrapping an owner's lazy RIA ``partition_ties``."""

    __slots__ = ("_owner", "_ria_ties")

    def __init__(
        self,
        owner: MaximallyIrreducibleCauseOrEffect,
        ria_ties: PartitionTieSequence,
    ) -> None:
        self._owner = owner
        self._ria_ties = ria_ties

    @property
    def owner(self) -> MaximallyIrreducibleCauseOrEffect:
        return self._owner

    @property
    def size(self) -> int:
        return self._ria_ties.size

    def _wrap(
        self, ria: RepertoireIrreducibilityAnalysis
    ) -> MaximallyIrreducibleCauseOrEffect:
        owner = self._owner
        if ria is owner.ria:
            return owner
        owner_any: Any = owner
        wrapped = type(owner)(ria)
        object.__setattr__(wrapped, "_partition_ties", self)
        object.__setattr__(wrapped, "_state_ties", owner_any._state_ties)
        object.__setattr__(wrapped, "_purview_ties", owner_any._purview_ties)
        object.__setattr__(wrapped, "_purview_margin", owner_any._purview_margin)
        return wrapped

    def item_at(self, index: int) -> MaximallyIrreducibleCauseOrEffect:
        if index == 0:
            return self._owner
        return self._wrap(self._ria_ties.item_at(index))

    def iter_range(
        self, start: int, stop: int
    ) -> Iterator[MaximallyIrreducibleCauseOrEffect]:
        if start == 0 and stop == self.size:
            yield from self
            return
        for offset, ria in enumerate(self._ria_ties.iter_range(start, stop)):
            if start + offset == 0:
                yield self._owner
            else:
                yield self._wrap(ria)

    def contains_partition(self, partition: JointPartition) -> bool:
        return self._ria_ties.contains_partition(partition)

    def contains_cut(self, partition: JointPartition) -> bool:
        return self._ria_ties.contains_cut(partition)

    def __len__(self) -> int:
        return _safe_len(self._ria_ties.size)

    def count(self, value: Any) -> int:
        return 1 if value in self else 0

    def __iter__(self) -> Iterator[MaximallyIrreducibleCauseOrEffect]:
        it = iter(self._ria_ties)
        try:
            next(it)
        except StopIteration:
            return
        yield self._owner
        for ria in it:
            yield self._wrap(ria)

    @overload
    def __getitem__(self, index: int) -> MaximallyIrreducibleCauseOrEffect: ...
    @overload
    def __getitem__(
        self, index: slice
    ) -> _LazySliceSequence[MaximallyIrreducibleCauseOrEffect]: ...
    def __getitem__(
        self, index: int | slice
    ) -> (
        MaximallyIrreducibleCauseOrEffect
        | _LazySliceSequence[MaximallyIrreducibleCauseOrEffect]
    ):
        if isinstance(index, slice):
            start, stop, step = _slice_bounds(index, self.size)
            return _LazySliceSequence(self, start, stop, step)
        return self.item_at(_normalize_index(index, self.size))

    def __contains__(self, item: object) -> bool:
        from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect

        if not isinstance(item, MaximallyIrreducibleCauseOrEffect):
            return False
        if item is self._owner:
            return True
        return item.ria in self._ria_ties

    def __repr__(self) -> str:
        return (
            f"MappedMiceTieSequence(size={self.size:,}, "
            f"first={self._ria_ties.winner.partition!r})"
        )
