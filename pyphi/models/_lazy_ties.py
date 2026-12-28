# pyright: strict
"""Sequences of tied partitions that are too many to store.

If ``config.formalism.iit.shortcircuit_sia`` is off, all the partitions of a
mechanism and its purview over which φ is 0 are kept as ties. When φ is 0 for a
structural reason, there can be billions of them, or even more than
``sys.maxsize``. The classes here describe them by a rule and create each one
only when it is asked for. ``ria.partition_ties`` is then a
:class:`PartitionTieSequence`.

Partitions are in the order of :func:`pyphi.partition.all_joint_partitions`.
The number of partitions, the partition at a given position and the position of
a given partition are all computed without listing the others.

Notes
-----
For m mechanism units and p purview units, let b = min(m, p + 1). The tables
that this needs have O(mb) integers for :class:`AllJointPartitionsFamily` and
O(mb²) for :class:`ComponentPreservingFamily`.
"""

from __future__ import annotations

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
    """Return the partition of ``range(n)`` into ``k`` blocks at position ``idx``.

    The order is that of :func:`pyphi.partition.k_partitions` (Knuth's Gray code).
    """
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
    """Return the position of a partition of ``range(n)`` in Knuth's order.

    Each block is sorted, and so are the blocks. This is the inverse of
    :func:`_unrank_k_partition`.
    """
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
    """Return the permutation at a position in ``itertools.permutations`` order."""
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
    """Return the position of a permutation in ``itertools.permutations`` order."""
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


class _RankedSequence[T](Sequence[T], ABC):
    """A sequence whose members are computed from their position.

    ``len()`` raises :class:`OverflowError` if there are more than ``sys.maxsize``
    members. :attr:`size` gives their number in every case. A slice is computed
    only when it is used, like the sequence itself.
    """

    __slots__ = ()

    @property
    @abstractmethod
    def size(self) -> int:
        """The exact number of members."""
        ...

    @abstractmethod
    def item_at(self, index: int) -> T:
        """Return the member at a position, counted from 0."""
        ...

    @abstractmethod
    def _position(self, value: object) -> int: ...

    def __len__(self) -> int:
        return _safe_len(self.size)

    def __bool__(self) -> bool:
        return self.size != 0

    def __reversed__(self) -> Iterator[T]:
        return iter(self[::-1])

    def count(self, value: Any) -> int:
        """Return 1 if a value is a member, and 0 otherwise."""
        return int(value in self)

    def index(self, value: Any, start: int = 0, stop: int | None = None) -> int:
        """Return the position of a member.

        Parameters
        ----------
        value : Any
            The member. For the analyses of tied partitions, the partition is
            compared too.
        start : int, optional
            The first position to consider.
        stop : int, optional
            The position after the last one to consider. By default, the end.

        Returns
        -------
        int
            Its position.

        Raises
        ------
        ValueError
            If the value is not a member, or not between those positions.
        """
        pos = self._position(value)
        if pos not in range(self.size)[start:stop]:
            raise ValueError("member outside the requested range")
        return pos

    def __contains__(self, item: object) -> bool:
        try:
            self._position(item)
        except ValueError:
            return False
        return True

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> _LazySliceSequence[T]: ...
    def __getitem__(self, index: int | slice) -> T | _LazySliceSequence[T]:
        if isinstance(index, slice):
            return self._slice(index)
        return self.item_at(_normalize_index(index, self.size))

    def _slice(self, index: slice) -> _LazySliceSequence[T]:
        return _LazySliceSequence(self, range(self.size)[index])

    def iter_range(self, start: int, stop: int) -> Iterator[T]:
        """Yield the members from one position up to another.

        Parameters
        ----------
        start : int
            The first position.
        stop : int
            The position after the last one.
        """
        if start == 0:
            # islice limits stop to sys.maxsize. range accepts any Python int.
            for _, item in zip(range(stop), self, strict=False):
                yield item
        else:
            for idx in range(start, stop):
                yield self.item_at(idx)


class _LazySliceSequence[T](_RankedSequence[T]):
    """A slice of a :class:`_RankedSequence`, computed when it is used."""

    __slots__ = ("_indices", "_source")

    def __init__(self, source: _RankedSequence[T], indices: range) -> None:
        self._source = source
        self._indices = indices

    @property
    def size(self) -> int:
        """The number of members."""
        r = self._indices
        return (r[-1] - r[0]) // r.step + 1 if r else 0

    def _slice(self, index: slice) -> _LazySliceSequence[T]:
        return _LazySliceSequence(self._source, self._indices[index])

    def item_at(self, index: int) -> T:
        return self._source.item_at(self._indices[index])

    def _position(self, value: object) -> int:
        return self._indices.index(self._source.index(value))

    def __iter__(self) -> Iterator[T]:
        r = self._indices
        if r.step == 1:
            yield from self._source.iter_range(r.start, r.stop)
        else:
            for idx in r:
                yield self._source.item_at(idx)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(size={self.size:,}, indices={self._indices!r})"


# ---- Symbolic PartitionFamily hierarchy ----


def _canonical_cut_signature(
    partition: JointPartition,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
) -> tuple[frozenset[tuple[tuple[int, ...], tuple[int, ...]]], bool] | None:
    """Return a description of a partition that depends only on what it cuts.

    Returns
    -------
    tuple[frozenset, bool] or None
        The parts that are not empty, each as its sorted mechanism units and
        purview units, and whether the partition cuts the whole mechanism from the
        whole purview. ``None`` if it is not a partition of this mechanism and
        purview.
    """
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


class PartitionFamily(_RankedSequence[JointPartition], ABC):
    """A set of partitions of a mechanism and its purview, in a fixed order.

    It is a sequence of :class:`~pyphi.models.partitions.JointPartition`.

    Attributes
    ----------
    mechanism : tuple[int, ...]
        The indices of the units in the mechanism.
    purview : tuple[int, ...]
        The indices of the units in the purview.
    unit_labels : UnitLabels or None
        The labels to give the partitions.
    """

    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    unit_labels: UnitLabels | None

    @property
    @abstractmethod
    def size(self) -> int:
        """The exact number of partitions."""

    @abstractmethod
    def unrank(self, index: int) -> JointPartition:
        """Return the partition at a position.

        Parameters
        ----------
        index : int
            The position. A negative one counts from the end.

        Returns
        -------
        JointPartition
            The partition.

        Raises
        ------
        IndexError
            If there is no such position.
        """

    @abstractmethod
    def rank(self, partition: JointPartition) -> int:
        """Return the position of a partition.

        Parameters
        ----------
        partition : JointPartition
            The partition.

        Returns
        -------
        int
            Its position.

        Raises
        ------
        ValueError
            If the partition is not in the set.
        """

    @abstractmethod
    def contains(self, partition: JointPartition) -> bool:
        """Return whether a partition is in the set.

        Parameters
        ----------
        partition : JointPartition
            The partition.

        Returns
        -------
        bool
            True if the set has a partition with the same parts in the same order.
        """

    @abstractmethod
    def contains_cut(self, partition: JointPartition) -> bool:
        """Return whether some partition in the set cuts the same connections.

        Parameters
        ----------
        partition : JointPartition
            The partition to compare with. Its parts can be in any order.

        Returns
        -------
        bool
            True if one of them cuts exactly the same connections.
        """

    @abstractmethod
    def __iter__(self) -> Iterator[JointPartition]: ...

    def item_at(self, index: int) -> JointPartition:
        """Return the partition at a position, counted from 0."""
        return self.unrank(index)

    def __contains__(self, item: object) -> bool:
        return isinstance(item, JointPartition) and self.contains(item)

    def _position(self, value: object) -> int:
        if not isinstance(value, JointPartition):
            raise ValueError("expected a joint partition")
        return self.rank(value)


# ---- Family 1: AllJointPartitionsFamily ----


def _all_joint_assignment_counts(p: int, k: int) -> tuple[int, int, int, int]:
    """Return how many ways there are to assign the purview to ``k`` mechanism parts.

    The first three values are the numbers in which the purview has ``k − 1``,
    ``k`` and ``k + 1`` parts that are not empty. The last is their sum.
    """
    stirling = combinatorics.stirling_second
    c_prev = stirling(p, k - 1) * math.factorial(k) if k - 1 <= p else 0
    c_eq = stirling(p, k) * math.factorial(k + 1) if k <= p else 0
    c_next = stirling(p, k + 1) * math.factorial(k + 1) if k + 1 <= p else 0
    return c_prev, c_eq, c_next, c_prev + c_eq + c_next


def _all_joint_mech_dp(m: int, p: int) -> tuple[tuple[int, ...], ...]:
    """Return a table that counts partitions by how the mechanism is divided.

    Entry ``[rem][b]`` is the number of partitions when ``rem`` mechanism units are
    still to be assigned and ``b`` parts exist already. The partition that cuts the
    whole mechanism from the whole purview is not counted.
    """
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
    """Return the parts of a partition as positions in the mechanism and purview.

    Returns
    -------
    tuple[list, list] or None
        The mechanism parts and the purview parts. ``None`` if
        :func:`~pyphi.partition.all_joint_partitions` does not give this partition,
        or if it cuts the whole mechanism from the whole purview.
    """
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
    """All partitions of a mechanism and its purview.

    They are the ones that :func:`pyphi.partition.all_joint_partitions` gives.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The indices of the units in the mechanism, in ascending order.
    purview : tuple[int, ...]
        The indices of the units in the purview, in ascending order.
    unit_labels : UnitLabels, optional
        The labels to give the partitions.

    Raises
    ------
    ValueError
        If the mechanism or the purview is empty or not in ascending order.
    """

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
        # Importing pyphi.partition first initializes this model package.
        from pyphi.partition import all_joint_partitions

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
        """Return whether a partition cuts everything, and its parts as positions.

        Returns ``None`` if the partition is not in the set.
        """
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
    """Rank purview blocks in Knuth order subject to pinned groups.

    Each group must occupy a different block. At most one additional
    block may contain only free positions. Knuth's order fixes a suffix
    first. For counting compatible prefixes the open, unreserved labels
    are interchangeable until a group's first pin chooses one of them.
    """

    def __init__(
        self,
        p: int,
        groups: tuple[tuple[int, ...], ...],
        free_only: bool,
        *,
        extra_blocks: int | None = None,
    ) -> None:
        extra = int(free_only) if extra_blocks is None else extra_blocks
        self._p = p
        self._r = len(groups) + extra
        groups = tuple(sorted(groups, key=lambda group: group[0]))
        self._first = tuple(group[0] for group in groups)
        self._group = [-1] * p
        for g, positions in enumerate(groups):
            for pos in positions:
                self._group[pos] = g
        self._free = [0]
        for group_id in self._group:
            self._free.append(self._free[-1] + int(group_id == -1))
        self._fixed = extra <= 1 and bool(groups) and self._free[self._first[-1]] == 0

    def _count_prefix(self, n: int, blocks: int, labels: tuple[int, ...]) -> int:
        """Count prefixes using exactly ``blocks`` labels in first-use order.

        A suffix pin reserves its label. A group confined to the prefix
        has label −1 until its first pin, and a closed group has label −2.
        After each position, ``ways[j]`` counts prefixes with j open labels.
        This takes O(n × blocks) operations and O(blocks + groups) space.
        """
        if n < blocks or blocks < len(labels) - labels.count(-2):
            return 0
        if self._fixed:
            # Every group begins before the first free position. All
            # labels are known, and only the extra block must be filled.
            k = len(labels)
            free = self._free[n]
            if blocks > k:
                return (k + 1) ** free - k**free
            return k**free
        reserved = [False] * blocks
        for label in labels:
            if label >= 0:
                reserved[label] = True
        slots = [0]
        for taken in reserved:
            slots.append(slots[-1] + int(not taken))
        ways = [1] + [0] * blocks
        assigned = 0
        for pos in range(n):
            group = self._group[pos]
            if group >= 0 and self._first[group] != pos:
                # Repeated pins have exactly one choice.
                continue
            label = labels[group] if group >= 0 else None
            # Iterate backwards so that opening a block does not reuse it
            # at the same position.
            for j in range(min(pos + 1, blocks), -1, -1):
                if label is None:
                    attach, open_new = j, True
                elif label == -1:
                    attach = max(0, slots[j] - assigned)
                    open_new = j > 0 and not reserved[j - 1]
                else:
                    attach, open_new = int(label < j), label == j - 1
                ways[j] = attach * ways[j] + (ways[j - 1] if j and open_new else 0)
            if label == -1:
                assigned += 1
        return ways[blocks]

    def _branches(
        self, n: int, blocks: int, labels: tuple[int, ...], sigma: int, direction: int
    ) -> Iterator[tuple[int, int, int, tuple[int, ...], int, int]]:
        """Yield the feasible Knuth moves and their subtree sizes."""
        pos = n - 1
        group = self._group[pos]
        # The extra move closes the last label at its first occurrence.
        moves = range(blocks, -1, -1) if direction == 1 else range(blocks + 1)
        for move in moves:
            closes = move == blocks
            label = blocks - 1 if closes else move
            remaining = blocks - int(closes)
            if remaining > pos or (remaining == 0 and pos):
                continue
            if (
                self._fixed
                and group >= 0
                and (label != group or closes != (self._first[group] == pos))
            ):
                continue
            updated = labels
            if group >= 0:
                if labels[group] not in (-1, label):
                    continue
                if labels[group] == -1 and label in labels:
                    continue
                updated = (*labels[:group], label, *labels[group + 1 :])
            if closes and label in updated:
                owner = updated.index(label)
                if self._first[owner] < pos:
                    continue
                updated = (*updated[:owner], -2, *updated[owner + 1 :])
            count = self._count_prefix(pos, remaining, updated)
            if count:
                parity = (blocks + sigma) % 2 if closes else 0
                reverse = not closes and (label + sigma) % 2
                yield (
                    count,
                    label,
                    remaining,
                    updated,
                    parity,
                    -direction if reverse else direction,
                )

    def rank(self, blocks: tuple[tuple[int, ...], ...]) -> int:
        """Sum the sizes of the preceding subtrees along one path."""
        target = [0] * self._p
        for label, block in enumerate(blocks):
            for pos in block:
                target[pos] = label
        rank = 0
        remaining = self._r
        labels = (-1,) * len(self._first)
        sigma, direction = 0, 1
        for n in range(self._p, 0, -1):
            wanted = target[n - 1]
            closes = blocks[wanted][0] == n - 1
            for count, label, after, updated, parity, step in self._branches(
                n, remaining, labels, sigma, direction
            ):
                if label == wanted and after == remaining - int(closes):
                    remaining, labels, sigma, direction = after, updated, parity, step
                    break
                rank += count
            else:
                raise ValueError("partition violates pinned groups")
        return rank

    def unrank(self, idx: int) -> tuple[tuple[int, ...], ...]:
        """Return one partition, skipping all earlier subtrees."""
        return next(self.iter_all(idx))

    def iter_all(self, skip: int = 0) -> Iterator[tuple[tuple[int, ...], ...]]:
        """Stream partitions starting at the given rank in filtered Knuth order."""
        result = [0] * self._p

        def visit(
            n: int, remaining: int, labels: tuple[int, ...], sigma: int, direction: int
        ) -> Iterator[tuple[tuple[int, ...], ...]]:
            nonlocal skip
            if not n:
                blocks: list[list[int]] = [[] for _ in range(self._r)]
                for pos, label in enumerate(result):
                    blocks[label].append(pos)
                yield tuple(tuple(block) for block in blocks)
                return
            for count, label, after, updated, parity, step in self._branches(
                n, remaining, labels, sigma, direction
            ):
                if skip >= count:
                    skip -= count
                    continue
                result[n - 1] = label
                yield from visit(n - 1, after, updated, parity, step)

        yield from visit(self._p, self._r, (-1,) * len(self._first), 0, 1)


class ComponentPreservingFamily(PartitionFamily):
    """The partitions that keep given groups of units together.

    A group has units of the mechanism and units of the purview that depend on each
    other. The partitions in this set cut no connection within a group. If there
    are no dependencies outside the groups, they make no difference, and φ is 0
    over each of them.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The indices of the units in the mechanism, in ascending order.
    purview : tuple[int, ...]
        The indices of the units in the purview, in ascending order.
    components : Sequence[tuple[Sequence[int], Sequence[int]]]
        The groups, each as its mechanism units and its purview units. Neither can
        be empty. No two groups can share a mechanism unit or a purview unit.
        Without any groups, the set has all partitions.
    unit_labels : UnitLabels, optional
        The labels to give the partitions.

    Raises
    ------
    ValueError
        If the arguments do not meet these conditions, or if units of the mechanism
        and units of the purview are both left without a group.
    """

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


def first_component_preserving_partition(
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    components: Sequence[tuple[Sequence[int], Sequence[int]]],
    unit_labels: UnitLabels | None = None,
) -> JointPartition | None:
    """Return the first partition that keeps given groups of units together.

    This works even if units of both the mechanism and the purview are left without
    a group, which :class:`ComponentPreservingFamily` does not support.

    Parameters
    ----------
    mechanism : tuple[int, ...]
        The indices of the units in the mechanism, in ascending order.
    purview : tuple[int, ...]
        The indices of the units in the purview, in ascending order.
    components : Sequence[tuple[Sequence[int], Sequence[int]]]
        The groups, as for :class:`ComponentPreservingFamily`.
    unit_labels : UnitLabels, optional
        The labels to give the partition.

    Returns
    -------
    JointPartition or None
        The first such partition in the order of
        :func:`~pyphi.partition.all_joint_partitions`, or ``None`` if there is
        none.
    """
    mech = _validate_units(mechanism, "mechanism")
    purv = _validate_units(purview, "purview")
    norm_comps = _normalize_components(mech, purv, components)
    if not norm_comps:
        return AllJointPartitionsFamily(mech, purv, unit_labels).unrank(0)

    m, p = len(mech), len(purv)
    mech_pos = {u: i for i, u in enumerate(mech)}
    purv_pos = {u: i for i, u in enumerate(purv)}
    used_m = {mech_pos[u] for mc, _ in norm_comps for u in mc}
    used_p = {purv_pos[u] for _, pc in norm_comps for u in pc}
    if len(used_m) == m or len(used_p) == p:
        family = ComponentPreservingFamily(mech, purv, norm_comps, unit_labels)
        return family.unrank(0) if family.size >= 1 else None

    comp_of_m = [-1] * m
    comp_p_masks: list[int] = []
    for cid, (mc, pc) in enumerate(norm_comps):
        for u in mc:
            comp_of_m[mech_pos[u]] = cid
        comp_p_masks.append(sum(1 << purv_pos[u] for u in pc))
    n_free_p = p - len(used_p)
    max_b = min(m, p + 1)

    def find_first_mech(
        pos: int,
        blocks: list[list[int]],
        block_pmask: list[int],
        comp_blk: dict[int, int],
    ) -> tuple[list[list[int]], list[int]] | None:
        if pos < 0:
            free_blocks = sum(1 for pm in block_pmask if pm == 0)
            return (
                (blocks, block_pmask)
                if len(blocks) >= 2 and free_blocks <= 1 + n_free_p
                else None
            )

        cid = comp_of_m[pos]
        if cid >= 0 and cid in comp_blk:
            target_blk = comp_blk[cid]
            blocks[target_blk].insert(0, pos)
            res = find_first_mech(pos - 1, blocks, block_pmask, comp_blk)
            if res is None:
                blocks[target_blk].pop(0)
            return res

        pm_add = comp_p_masks[cid] if cid >= 0 else 0
        for j in range(len(blocks)):
            blocks[j].insert(0, pos)
            old_pm = block_pmask[j]
            block_pmask[j] = old_pm | pm_add
            if cid >= 0:
                comp_blk[cid] = j
            res = find_first_mech(pos - 1, blocks, block_pmask, comp_blk)
            if res is not None:
                return res
            if cid >= 0:
                del comp_blk[cid]
            block_pmask[j] = old_pm
            blocks[j].pop(0)

        if len(blocks) < max_b:
            new_comp_blk = {c: idx + 1 for c, idx in comp_blk.items()}
            if cid >= 0:
                new_comp_blk[cid] = 0
            return find_first_mech(
                pos - 1,
                [[pos], *blocks],
                [pm_add, *block_pmask],
                new_comp_blk,
            )
        return None

    cid0 = comp_of_m[m - 1]
    init_pm = [comp_p_masks[cid0] if cid0 >= 0 else 0]
    init_cb = {cid0: 0} if cid0 >= 0 else {}
    mech_res = find_first_mech(m - 2, [[m - 1]], init_pm, init_cb)
    if mech_res is None:
        return None
    m_blocks, b_pmasks = mech_res
    k = len(m_blocks)
    pinned_slots = [j for j, pm in enumerate(b_pmasks) if pm != 0]
    free_slots = [j for j, pm in enumerate(b_pmasks) if pm == 0]
    pinned_groups = tuple(
        tuple(i for i in range(p) if (b_pmasks[j] >> i) & 1) for j in pinned_slots
    )
    n_pin = len(pinned_groups)

    for r in (k - 1, k, k + 1):
        if r < max(1, n_pin) or r > p:
            continue
        extra = r - n_pin
        if extra > n_free_p:
            continue
        codec = _PinnedKPartitionCodec(
            p, pinned_groups, free_only=extra > 0, extra_blocks=extra
        )
        knuth_blocks = codec.unrank(0)
        sorted_blocks = sorted(knuth_blocks)
        block_for_pos = {pos: kb for kb in sorted_blocks for pos in kb}
        assignment: list[tuple[int, ...]] = [()] * (k + 1)
        used_blocks: set[tuple[int, ...]] = set()
        for slot, g in zip(pinned_slots, pinned_groups, strict=True):
            kb = block_for_pos[g[0]]
            assignment[slot] = kb
            used_blocks.add(kb)
        remaining_items: list[tuple[int, ...]] = []
        if r <= k:
            remaining_items.append(())
        remaining_items.extend(kb for kb in sorted_blocks if kb not in used_blocks)
        open_slots = free_slots if r < k else [*free_slots, k]
        for slot, item in zip(open_slots, remaining_items, strict=True):
            assignment[slot] = item
        parts = [
            Part(
                tuple(mech[i] for i in mb),
                tuple(purv[j] for j in pb),
                unit_labels=unit_labels,
            )
            for mb, pb in zip(m_blocks, assignment[:-1], strict=True)
        ]
        parts.append(
            Part((), tuple(purv[j] for j in assignment[-1]), unit_labels=unit_labels)
        )
        return JointPartition(*parts, unit_labels=unit_labels)
    return None


# ---- Lazy RIA & MICE tie sequences ----


class PartitionTieSequence(_RankedSequence["RepertoireIrreducibilityAnalysis"]):
    """The analyses over all partitions that tie, each created when it is asked for.

    ``ria.partition_ties`` is one of these if many partitions tie because they make
    no difference and ``config.formalism.iit.shortcircuit_sia`` is off. There can be
    billions of them. Index it, slice it or loop over it like a list. The first
    member is the analysis with the partition that is reported. :attr:`size` is the
    number of partitions, even where it is too large for ``len()``.

    Parameters
    ----------
    winner : RepertoireIrreducibilityAnalysis
        The analysis over the first of the partitions.
    family : PartitionFamily
        The partitions.
    zero_loss : bool, optional
        Whether they make no difference, so that φ is 0 over each of them.

    Notes
    -----
    Analyses that differ only in their partition are equal, but ``in``, ``count()``
    and ``index()`` compare the partitions too.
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
        """The analysis over the first of the partitions, which is the one reported."""
        return self._winner

    @property
    def partitions(self) -> PartitionFamily:
        """The tied partitions, without their analyses."""
        return self._family

    @property
    def zero_loss(self) -> bool:
        """Whether the partitions make no difference, so that φ is 0 over each."""
        return self._zero_loss

    @property
    def size(self) -> int:
        """The exact number of tied partitions."""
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
            repertoire=w.repertoire,
            partitioned_repertoire=w.partitioned_repertoire,
            specified_state=w.specified_state,
            mechanism_state=w.mechanism_state,
            current_state=w.current_state,
            unit_labels=w.unit_labels,
            selectivity=w.selectivity,
            reasons=None if w.reasons is None else list(w.reasons),
            signed_phi=w.signed_phi,
            partition_margin=None,
            signed_normalized_phi=signed_norm,
            precision=w.precision,
            _derive_normalization=not self._zero_loss and signed_norm is None,
        )
        object.__setattr__(ria, "_partition_ties", self)
        ria._state_ties = w.state_ties  # pyright: ignore[reportPrivateUsage]
        return ria

    def item_at(self, index: int) -> RepertoireIrreducibilityAnalysis:
        """Return the analysis at a position, counted from 0."""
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
        """Return whether a partition is one of those that tie.

        Parameters
        ----------
        partition : JointPartition
            The partition.

        Returns
        -------
        bool
            True if one of them has the same parts in the same order.
        """
        return self._family.contains(partition)

    def contains_cut(self, partition: JointPartition) -> bool:
        """Return whether a partition cuts the same connections as one that ties.

        Parameters
        ----------
        partition : JointPartition
            The partition. Its parts can be in any order.

        Returns
        -------
        bool
            True if one of those that tie cuts exactly the same connections.
        """
        return self._family.contains_cut(partition)

    def partition_index(self, partition: JointPartition) -> int:
        """Return the position of a partition among those that tie.

        Parameters
        ----------
        partition : JointPartition
            The partition.

        Returns
        -------
        int
            Its position.

        Raises
        ------
        ValueError
            If it is not one of them.
        """
        return self._family.rank(partition)

    def __iter__(self) -> Iterator[RepertoireIrreducibilityAnalysis]:
        it = iter(self._family)
        try:
            next(it)
        except StopIteration:
            return
        yield self._winner
        for part in it:
            yield self._materialize_ria(part)

    def _position(self, value: object) -> int:
        from pyphi.models.ria import RepertoireIrreducibilityAnalysis

        if not isinstance(value, RepertoireIrreducibilityAnalysis) or value not in self:
            raise ValueError("not a member of this partition family")
        return self._family.rank(value.partition)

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


class MappedMiceTieSequence(_RankedSequence["MaximallyIrreducibleCauseOrEffect"]):
    """The causes or effects over all partitions that tie, each created when needed.

    ``distinction.cause.partition_ties`` and ``distinction.effect.partition_ties``
    are one of these if their analysis has a :class:`PartitionTieSequence`. It works
    in the same way.

    Parameters
    ----------
    owner : MaximallyIrreducibleCauseOrEffect
        The cause or effect that is reported.
    ria_ties : PartitionTieSequence
        The analyses over the tied partitions. The first is that of ``owner``.
    """

    __slots__ = ("_owner", "_ria_ties")

    def __init__(
        self,
        owner: MaximallyIrreducibleCauseOrEffect,
        ria_ties: PartitionTieSequence,
    ) -> None:
        if owner.ria is not ria_ties.winner:
            raise ValueError("the MICE owner must wrap the first partition")
        self._owner = owner
        self._ria_ties = ria_ties

    @property
    def owner(self) -> MaximallyIrreducibleCauseOrEffect:
        """The cause or effect that is reported."""
        return self._owner

    @property
    def size(self) -> int:
        """The exact number of tied partitions."""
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
        """Return the cause or effect at a position, counted from 0."""
        return self._wrap(self._ria_ties.item_at(index))

    def iter_range(
        self, start: int, stop: int
    ) -> Iterator[MaximallyIrreducibleCauseOrEffect]:
        return map(self._wrap, self._ria_ties.iter_range(start, stop))

    def contains_partition(self, partition: JointPartition) -> bool:
        """Return whether a partition is one of those that tie.

        Parameters
        ----------
        partition : JointPartition
            The partition.

        Returns
        -------
        bool
            True if one of them has the same parts in the same order.
        """
        return self._ria_ties.contains_partition(partition)

    def contains_cut(self, partition: JointPartition) -> bool:
        """Return whether a partition cuts the same connections as one that ties.

        Parameters
        ----------
        partition : JointPartition
            The partition. Its parts can be in any order.

        Returns
        -------
        bool
            True if one of those that tie cuts exactly the same connections.
        """
        return self._ria_ties.contains_cut(partition)

    def __iter__(self) -> Iterator[MaximallyIrreducibleCauseOrEffect]:
        return map(self._wrap, self._ria_ties)

    def _position(self, value: object) -> int:
        from pyphi.models.mice import MaximallyIrreducibleCauseOrEffect

        if not isinstance(value, MaximallyIrreducibleCauseOrEffect) or value not in self:
            raise ValueError("not a member of this partition family")
        return self._ria_ties.index(value.ria)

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
