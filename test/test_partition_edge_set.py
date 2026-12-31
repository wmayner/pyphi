"""Total edge-set interface on partitions/cuts."""

from __future__ import annotations

import math
from itertools import permutations
from itertools import product

import numpy as np
import pytest

from pyphi.direction import Direction
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import DirectedJointPartition
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import JointBipartition
from pyphi.models.partitions import JointPartition
from pyphi.models.partitions import JointTripartition
from pyphi.models.partitions import NullCut
from pyphi.models.partitions import Part
from pyphi.models.partitions import TotalCut
from pyphi.utils import powerset

_JP = JointPartition(Part((0,), (1,)), Part((1,), (0,)))

# Each entry: a partition, and the connections that it cuts.
CASES = [
    (NullCut((0, 1, 2)), set()),
    (DirectedBipartition(Direction.EFFECT, (0,), (1, 2)), {(0, 1), (0, 2)}),
    (
        DirectedBipartition(Direction.CAUSE, (0, 3), (1, 2)),
        {(0, 1), (0, 2), (3, 1), (3, 2)},
    ),
    (EdgeCut((0, 2, 3), np.zeros((3, 3), dtype=int)), set()),
    (
        EdgeCut((0, 2, 3), np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])),
        {(0, 2), (2, 3), (3, 0)},
    ),
    (TotalCut((1, 2, 4)), set(product((1, 2, 4), repeat=2))),
    (
        DirectedSetPartition(
            (0, 1, 2), np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]]), [[0], [1, 2]]
        ),
        {(0, 1), (0, 2), (1, 0), (2, 0)},
    ),
    (_JP, {(0, 0), (1, 1)}),
    (
        JointBipartition(Part((0, 2), (1,)), Part((1,), (0, 2))),
        {(0, 0), (0, 2), (2, 0), (2, 2), (1, 1)},
    ),
    (
        JointTripartition(Part((0,), (3,)), Part((1,), ()), Part((), (2,))),
        {(0, 2), (1, 2), (1, 3)},
    ),
    (
        DirectedJointPartition(
            Direction.EFFECT, JointPartition(Part((0,), (3,)), Part((2,), (1,)))
        ),
        {(0, 1), (2, 3)},
    ),
    (
        DirectedJointPartition(
            Direction.CAUSE, JointPartition(Part((0,), (3,)), Part((2,), (1,)))
        ),
        {(1, 0), (3, 2)},
    ),
]
PARTITIONS = [partition for partition, _ in CASES]


@pytest.mark.parametrize(
    ("partition", "cut"),
    CASES,
    ids=lambda x: "" if isinstance(x, set) else type(x).__name__,
)
def test_every_method_describes_the_same_cuts(partition, cut):
    assert partition.removed_edges() == cut
    assert partition.num_connections_cut() == len(cut)
    assert partition.max_possible_phi() == len(cut)
    for n in (5, 8):
        matrix = [[int((a, b) in cut) for b in range(n)] for a in range(n)]
        assert partition.cut_matrix(n).tolist() == matrix
    kept = np.ones((5, 5), dtype=int)
    for a, b in cut:
        kept[a, b] = 0
    assert np.array_equal(partition.apply_cut(np.ones((5, 5), dtype=int)), kept)
    groups = list(powerset(range(5)))
    for sources, targets in product(groups, groups):
        assert partition.cuts_connections(sources, targets) is any(
            (a, b) in cut for a in sources for b in targets
        )


@pytest.mark.parametrize("sizes", [(2,) * 5, (2, 3, 4, 2, 5)])
@pytest.mark.parametrize(
    ("partition", "cut"),
    CASES,
    ids=lambda x: "" if isinstance(x, set) else type(x).__name__,
)
def test_largest_phi_counts_the_states_of_the_earlier_units(partition, cut, sizes):
    """The connections of a mechanism's partition run from the purview for causes."""
    for direction in Direction.both():
        reverse = isinstance(partition, JointPartition) and direction is Direction.CAUSE
        expected = sum(math.log2(sizes[b if reverse else a]) for a, b in cut)
        largest = partition.max_possible_phi(sizes, direction)
        assert largest == pytest.approx(expected, abs=1e-12)


def test_removed_edges_returns_python_ints():
    p = EdgeCut((0, 2), np.array([[0, 1], [0, 0]]))
    (edge,) = p.removed_edges()
    assert type(edge[0]) is int and type(edge[1]) is int


def test_num_connections_cut_preserves_eq24_counts():
    # Values the deleted JointPartition Eq. 24 override produced.
    assert JointPartition(Part((0,), (1,)), Part((1,), (0,))).num_connections_cut() == 2
    jb = JointBipartition(Part((0, 2), (1,)), Part((1,), (0, 2)))
    assert jb.num_connections_cut() == 5


def _edgecut(edges, n=4):
    m = np.zeros((n, n), dtype=int)
    for a, b in edges:
        m[a, b] = 1
    return EdgeCut(tuple(range(n)), m)


def test_refines_is_superset_of_severed_edges():
    coarse = _edgecut([(0, 1)])
    fine = _edgecut([(0, 1), (1, 0)])
    assert fine.refines(coarse)  # fine severs a superset
    assert not coarse.refines(fine)
    assert coarse.coarsens(fine)
    assert not fine.coarsens(coarse)


def test_refines_is_reflexive():
    p = _edgecut([(0, 1), (2, 3)])
    assert p.refines(p) and p.coarsens(p)


def test_refines_partial_order_has_incomparable_pairs():
    a = _edgecut([(0, 1)])
    b = _edgecut([(1, 0)])
    assert not a.refines(b) and not b.refines(a)  # genuinely partial


def test_refines_is_transitive():
    a = _edgecut([(0, 1), (1, 0), (2, 3)])
    b = _edgecut([(0, 1), (1, 0)])
    c = _edgecut([(0, 1)])
    assert a.refines(b) and b.refines(c) and a.refines(c)


def test_total_order_matches_lex_key():
    items = [
        DirectedBipartition(Direction.EFFECT, (1,), (2,)),
        NullCut((0, 1)),
        DirectedBipartition(Direction.EFFECT, (0,), (1,)),
    ]
    assert sorted(items) == sorted(items, key=lambda p: p.lex_key())


def test_total_order_operators():
    a = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    b = DirectedBipartition(Direction.EFFECT, (1,), (2,))
    lo, hi = sorted([a, b], key=lambda p: p.lex_key())
    assert lo < hi and lo <= hi and hi > lo and hi >= lo
    assert not (hi < lo)


def test_total_order_coherent_for_equal_key_unequal_structure():
    """CAUSE and EFFECT cuts over the same nodes share a lex_key but are
    unequal objects; the comparison operators must still form a coherent
    equal-rank ordering (<= true both ways, > false both ways)."""
    a = DirectedBipartition(Direction.CAUSE, (0,), (1,))
    b = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    assert a.lex_key() == b.lex_key() and a != b  # the genuine-difference pair
    assert a <= b <= a
    assert a >= b >= a
    assert not (a < b) and not (b < a)
    assert not (a > b) and not (b > a)


def test_nullcut_sorts_first():
    null = NullCut((0, 1))
    cut = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    assert sorted([cut, null]) == [null, cut]  # lex_key("") sorts first


def test_equality_unchanged():
    a = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    b = DirectedBipartition(Direction.EFFECT, (0,), (1,))
    assert a == b and hash(a) == hash(b)


@pytest.mark.parametrize("p", PARTITIONS, ids=lambda p: type(p).__name__)
def test_every_partition_has_a_normalization_factor(p):
    assert p.normalization_factor() == 1 / max(p.num_connections_cut(), 1)


def test_order_of_the_parts_does_not_matter():
    """Partitions with the same parts cut the same connections."""
    parts = Part((0,), (1,)), Part((1,), (0,)), Part((), (2,))
    first, *others = (JointPartition(*order) for order in permutations(parts))
    for other in others:
        assert first == other
        assert hash(first) == hash(other)
    assert first != JointPartition(*parts[:2])
    assert first != JointPartition(Part((0,), (0,)), Part((1,), (1,)), Part((), (2,)))
    assert JointPartition(Part((), ()), Part((), ())) != JointPartition(Part((), ()))
