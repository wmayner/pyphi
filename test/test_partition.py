import itertools

import numpy as np
import pytest

from pyphi import Direction
from pyphi import config
from pyphi import examples
from pyphi.combinatorics import directed_set_partition_count
from pyphi.combinatorics import joint_partition_count
from pyphi.combinatorics import set_partitions as partitions
from pyphi.conf import presets
from pyphi.measures.distribution import resolve_mechanism_measure
from pyphi.models import JointBipartition
from pyphi.models import JointPartition
from pyphi.models import JointTripartition
from pyphi.models import Part
from pyphi.partition import _direction_chunks
from pyphi.partition import _k_partition_key
from pyphi.partition import all_joint_partitions
from pyphi.partition import directed_bipartition
from pyphi.partition import directed_set_partitions
from pyphi.partition import directed_tripartition_indices
from pyphi.partition import joint_bipartitions
from pyphi.partition import k_partitions
from pyphi.partition import partition_types
from pyphi.partition import system_partition_types
from pyphi.partition import wedge_tripartitions


def test_partitions():
    assert list(partitions([])) == []
    assert list(partitions([0])) == [[[0]]]
    assert list(partitions(range(4))) == [
        [[0, 1, 2, 3]],
        [[0], [1, 2, 3]],
        [[0, 1], [2, 3]],
        [[1], [0, 2, 3]],
        [[0], [1], [2, 3]],
        [[0, 1, 2], [3]],
        [[1, 2], [0, 3]],
        [[0], [1, 2], [3]],
        [[0, 2], [1, 3]],
        [[2], [0, 1, 3]],
        [[0], [2], [1, 3]],
        [[0, 1], [2], [3]],
        [[1], [0, 2], [3]],
        [[1], [2], [0, 3]],
        [[0], [1], [2], [3]],
    ]


@pytest.mark.parametrize("nontrivial", [False, True])
def test_bounded_partitions_preserve_order(nontrivial):
    for n in range(8):
        units = range(n)
        reference = list(partitions(units, nontrivial))
        for limit in range(n + 2):
            actual = partitions(units, nontrivial, max_blocks=limit)
            assert list(actual) == [p for p in reference if len(p) <= limit]


def test_directed_bipartition():
    answer = [
        ((), (1, 2, 3)),
        ((1,), (2, 3)),
        ((2,), (1, 3)),
        ((1, 2), (3,)),
        ((3,), (1, 2)),
        ((1, 3), (2,)),
        ((2, 3), (1,)),
        ((1, 2, 3), ()),
    ]
    assert answer == directed_bipartition((1, 2, 3))
    # Test with empty input
    assert directed_bipartition(()) == []


def test_directed_tripartition_indices():
    assert directed_tripartition_indices(0) == []
    assert directed_tripartition_indices(2) == [
        ((0, 1), (), ()),
        ((0,), (1,), ()),
        ((0,), (), (1,)),
        ((1,), (0,), ()),
        ((), (0, 1), ()),
        ((), (0,), (1,)),
        ((1,), (), (0,)),
        ((), (1,), (0,)),
        ((), (), (0, 1)),
    ]


def test_k_partition():
    # Special/edge cases
    for n, k in list(itertools.product(range(-1, 2), repeat=2))[:-1]:
        assert list(k_partitions(range(n), k)) == []
    assert list(k_partitions(range(1), 1)) == [[[0]]]
    assert list(k_partitions(range(3), 1)) == [[[0, 1, 2]]]
    assert list(k_partitions(range(3), 3)) == [[[0], [1], [2]]]
    assert list(k_partitions(range(4), 3)) == [
        [[0, 1], [2], [3]],
        [[0], [1, 2], [3]],
        [[0, 2], [1], [3]],
        [[0], [1], [2, 3]],
        [[0], [1, 3], [2]],
        [[0, 3], [1], [2]],
    ]
    assert list(k_partitions(range(5), 2)) == [
        [[0, 1, 2, 3], [4]],
        [[0, 2, 3], [1, 4]],
        [[0, 3], [1, 2, 4]],
        [[0, 1, 3], [2, 4]],
        [[0, 1], [2, 3, 4]],
        [[0], [1, 2, 3, 4]],
        [[0, 2], [1, 3, 4]],
        [[0, 1, 2], [3, 4]],
        [[0, 1, 2, 4], [3]],
        [[0, 2, 4], [1, 3]],
        [[0, 4], [1, 2, 3]],
        [[0, 1, 4], [2, 3]],
        [[0, 1, 3, 4], [2]],
        [[0, 3, 4], [1, 2]],
        [[0, 2, 3, 4], [1]],
    ]
    assert list(k_partitions(range(5), 3)) == [
        [[0, 1, 2], [3], [4]],
        [[0, 1], [2, 3], [4]],
        [[0], [1, 2, 3], [4]],
        [[0, 2], [1, 3], [4]],
        [[0, 2, 3], [1], [4]],
        [[0, 3], [1, 2], [4]],
        [[0, 1, 3], [2], [4]],
        [[0, 1], [2], [3, 4]],
        [[0], [1, 2], [3, 4]],
        [[0, 2], [1], [3, 4]],
        [[0], [1], [2, 3, 4]],
        [[0], [1, 3], [2, 4]],
        [[0, 3], [1], [2, 4]],
        [[0, 3], [1, 4], [2]],
        [[0], [1, 3, 4], [2]],
        [[0], [1, 4], [2, 3]],
        [[0, 2], [1, 4], [3]],
        [[0], [1, 2, 4], [3]],
        [[0, 1], [2, 4], [3]],
        [[0, 1, 4], [2], [3]],
        [[0, 4], [1, 2], [3]],
        [[0, 2, 4], [1], [3]],
        [[0, 4], [1], [2, 3]],
        [[0, 4], [1, 3], [2]],
        [[0, 3, 4], [1], [2]],
    ]
    assert list(k_partitions(range(6), 3)) == [
        [[0, 1, 2, 3], [4], [5]],
        [[0, 1, 2], [3, 4], [5]],
        [[0, 2], [1, 3, 4], [5]],
        [[0], [1, 2, 3, 4], [5]],
        [[0, 1], [2, 3, 4], [5]],
        [[0, 1, 3], [2, 4], [5]],
        [[0, 3], [1, 2, 4], [5]],
        [[0, 2, 3], [1, 4], [5]],
        [[0, 2, 3, 4], [1], [5]],
        [[0, 3, 4], [1, 2], [5]],
        [[0, 1, 3, 4], [2], [5]],
        [[0, 1, 4], [2, 3], [5]],
        [[0, 4], [1, 2, 3], [5]],
        [[0, 2, 4], [1, 3], [5]],
        [[0, 1, 2, 4], [3], [5]],
        [[0, 1, 2], [3], [4, 5]],
        [[0, 1], [2, 3], [4, 5]],
        [[0], [1, 2, 3], [4, 5]],
        [[0, 2], [1, 3], [4, 5]],
        [[0, 2, 3], [1], [4, 5]],
        [[0, 3], [1, 2], [4, 5]],
        [[0, 1, 3], [2], [4, 5]],
        [[0, 1], [2], [3, 4, 5]],
        [[0], [1, 2], [3, 4, 5]],
        [[0, 2], [1], [3, 4, 5]],
        [[0], [1], [2, 3, 4, 5]],
        [[0], [1, 3], [2, 4, 5]],
        [[0, 3], [1], [2, 4, 5]],
        [[0, 3], [1, 4], [2, 5]],
        [[0], [1, 3, 4], [2, 5]],
        [[0], [1, 4], [2, 3, 5]],
        [[0, 2], [1, 4], [3, 5]],
        [[0], [1, 2, 4], [3, 5]],
        [[0, 1], [2, 4], [3, 5]],
        [[0, 1, 4], [2], [3, 5]],
        [[0, 4], [1, 2], [3, 5]],
        [[0, 2, 4], [1], [3, 5]],
        [[0, 4], [1], [2, 3, 5]],
        [[0, 4], [1, 3], [2, 5]],
        [[0, 3, 4], [1], [2, 5]],
        [[0, 3, 4], [1, 5], [2]],
        [[0, 4], [1, 3, 5], [2]],
        [[0, 4], [1, 5], [2, 3]],
        [[0, 2, 4], [1, 5], [3]],
        [[0, 4], [1, 2, 5], [3]],
        [[0, 1, 4], [2, 5], [3]],
        [[0, 1], [2, 4, 5], [3]],
        [[0], [1, 2, 4, 5], [3]],
        [[0, 2], [1, 4, 5], [3]],
        [[0], [1, 4, 5], [2, 3]],
        [[0], [1, 3, 4, 5], [2]],
        [[0, 3], [1, 4, 5], [2]],
        [[0, 3], [1, 5], [2, 4]],
        [[0], [1, 3, 5], [2, 4]],
        [[0], [1, 5], [2, 3, 4]],
        [[0, 2], [1, 5], [3, 4]],
        [[0], [1, 2, 5], [3, 4]],
        [[0, 1], [2, 5], [3, 4]],
        [[0, 1, 3], [2, 5], [4]],
        [[0, 3], [1, 2, 5], [4]],
        [[0, 2, 3], [1, 5], [4]],
        [[0, 2], [1, 3, 5], [4]],
        [[0], [1, 2, 3, 5], [4]],
        [[0, 1], [2, 3, 5], [4]],
        [[0, 1, 2], [3, 5], [4]],
        [[0, 1, 2, 5], [3], [4]],
        [[0, 1, 5], [2, 3], [4]],
        [[0, 5], [1, 2, 3], [4]],
        [[0, 2, 5], [1, 3], [4]],
        [[0, 2, 3, 5], [1], [4]],
        [[0, 3, 5], [1, 2], [4]],
        [[0, 1, 3, 5], [2], [4]],
        [[0, 1, 5], [2], [3, 4]],
        [[0, 5], [1, 2], [3, 4]],
        [[0, 2, 5], [1], [3, 4]],
        [[0, 5], [1], [2, 3, 4]],
        [[0, 5], [1, 3], [2, 4]],
        [[0, 3, 5], [1], [2, 4]],
        [[0, 3, 5], [1, 4], [2]],
        [[0, 5], [1, 3, 4], [2]],
        [[0, 5], [1, 4], [2, 3]],
        [[0, 2, 5], [1, 4], [3]],
        [[0, 5], [1, 2, 4], [3]],
        [[0, 1, 5], [2, 4], [3]],
        [[0, 1, 4, 5], [2], [3]],
        [[0, 4, 5], [1, 2], [3]],
        [[0, 2, 4, 5], [1], [3]],
        [[0, 4, 5], [1], [2, 3]],
        [[0, 4, 5], [1, 3], [2]],
        [[0, 3, 4, 5], [1], [2]],
    ]


def test_joint_bipartitions():
    mechanism, purview = (0,), (1, 2)
    answer = {
        JointBipartition(Part((), (2,)), Part((0,), (1,))),
        JointBipartition(Part((), (1,)), Part((0,), (2,))),
        JointBipartition(Part((), (1, 2)), Part((0,), ())),
    }
    assert set(joint_bipartitions(mechanism, purview)) == answer


def test_wedge_tripartitions():
    mechanism, purview = (0,), (1, 2)
    assert set(wedge_tripartitions(mechanism, purview)) == {
        JointTripartition(Part((), ()), Part((), (1, 2)), Part((0,), ())),
    }

    mechanism, purview = (3, 4), (5, 6)
    assert set(wedge_tripartitions(mechanism, purview)) == {
        JointTripartition(Part((), ()), Part((), (5, 6)), Part((3, 4), ())),
        JointTripartition(Part((), ()), Part((3,), ()), Part((4,), (5, 6))),
        JointTripartition(Part((), ()), Part((3,), (5,)), Part((4,), (6,))),
        JointTripartition(Part((), ()), Part((3,), (5, 6)), Part((4,), ())),
        JointTripartition(Part((), ()), Part((3,), (6,)), Part((4,), (5,))),
        JointTripartition(Part((), (5,)), Part((3,), ()), Part((4,), (6,))),
        JointTripartition(Part((), (5,)), Part((3,), (6,)), Part((4,), ())),
        JointTripartition(Part((), (6,)), Part((3,), ()), Part((4,), (5,))),
        JointTripartition(Part((), (6,)), Part((3,), (5,)), Part((4,), ())),
    }


def test_partitioned_repertoire_with_tripartition(s):
    tripartition = JointTripartition(Part((), (1,)), Part((0,), ()), Part((), (2,)))

    assert (
        s.partitioned_repertoire(
            Direction.CAUSE,
            tripartition,
            mechanism_measure=resolve_mechanism_measure(
                config.formalism.iit.mechanism_phi_measure
            ),
            state=tuple(s.state[node] for node in tripartition.purview),
        )
        == 0.75
    )


def test_tripartitions_choses_smallest_purview(s):
    mechanism = (1, 2)

    # In phi-tie, chose the smaller purview (0,)
    with config.override(purview_tie_resolution=["PHI", "NEGATIVE_PURVIEW_SIZE"]):
        mie = s.mie(mechanism)
        assert mie.phi == 2.0
        assert mie.purview == (0,)


@pytest.mark.parametrize("include_total", [False, True])
def test_first_representative_of_each_directed_cut(include_total):
    """An independent scalar enumerator also checks nonconsecutive, unsorted units."""
    units = (4, 0, 5, 1)
    expected = {}
    if include_total:
        expected[frozenset(itertools.product(units, repeat=2))] = None
    for blocks in partitions(units, nontrivial=True):
        parts = tuple(sorted(tuple(sorted(block)) for block in blocks))
        for assignment in itertools.product(Direction.all(), repeat=len(blocks)):
            removed = set()
            for block, direction in zip(blocks, assignment, strict=True):
                outside = set(units) - set(block)
                if direction != Direction.EFFECT:
                    removed.update(itertools.product(outside, block))
                if direction != Direction.CAUSE:
                    removed.update(itertools.product(block, outside))
            expected.setdefault(frozenset(removed), parts)

    with config.override(system_partition_include_total=include_total):
        actual = [
            (cut.removed_edges(), getattr(cut, "parts", None))
            for cut in directed_set_partitions(units)
        ]
    assert actual == list(expected.items())


@pytest.mark.parametrize(
    ("mechanism", "purview"), [((2, 0, 1), (3, 0, 2)), ((2, 0, 3, 1), (3,))]
)
def test_joint_partition_order_and_labels(mechanism, purview):
    """Compare every small block assignment, including both empty slots."""
    from pyphi.labels import UnitLabels

    units = (0, 1, 2, 3)
    labels = UnitLabels(("A", "B", "C", "D"), units)
    expected = []
    for grouping in partitions(mechanism):
        blocks = (*map(tuple, grouping), ())
        for r in range(1, min(len(blocks), len(purview)) + 1):
            for split in k_partitions(purview, r):
                slots = tuple(map(tuple, split)) + ((),) * (len(blocks) - r)
                for assignment in sorted(set(itertools.permutations(slots))):
                    if blocks[0] == mechanism and assignment[0]:
                        continue
                    if assignment[:-1].count(()) > 1:
                        continue
                    expected.append(tuple(zip(blocks, assignment, strict=True)))

    results = list(all_joint_partitions(mechanism, purview, unit_labels=labels))
    assert [tuple((p.mechanism, p.purview) for p in cut) for cut in results] == expected
    assert all(cut.unit_labels is labels for cut in results)
    assert all(part.unit_labels is labels for cut in results for part in cut)


def test_all_joint_partitions():
    mechanism, purview = (0, 1), (2,)
    assert set(all_joint_partitions(mechanism, purview)) == {
        JointPartition(Part((0, 1), ()), Part((), (2,))),
        JointPartition(Part((0,), (2,)), Part((1,), ()), Part((), ())),
        JointPartition(Part((0,), ()), Part((1,), (2,)), Part((), ())),
    }

    mechanism, purview = (0, 1), (2, 3)
    assert set(all_joint_partitions(mechanism, purview)) == {
        JointPartition(Part((0, 1), ()), Part((), (2, 3))),
        JointPartition(Part((0,), ()), Part((1,), (2, 3)), Part((), ())),
        JointPartition(Part((0,), (2, 3)), Part((1,), ()), Part((), ())),
        JointPartition(Part((0,), ()), Part((1,), (3,)), Part((), (2,))),
        JointPartition(Part((0,), (2,)), Part((1,), ()), Part((), (3,))),
        JointPartition(Part((0,), ()), Part((1,), (2,)), Part((), (3,))),
        JointPartition(Part((0,), (3,)), Part((1,), (2,)), Part((), ())),
        JointPartition(Part((0,), (3,)), Part((1,), ()), Part((), (2,))),
        JointPartition(Part((0,), (2,)), Part((1,), (3,)), Part((), ())),
    }


def test_partition_types():
    assert partition_types["JOINT_BIPARTITION"] == joint_bipartitions
    assert partition_types["WEDGE_TRIPARTITION"] == wedge_tripartitions
    assert partition_types["JOINT_PARTITION_ALL"] == all_joint_partitions
    assert set(partition_types.all()) == {
        "JOINT_BIPARTITION",
        "WEDGE_TRIPARTITION",
        "JOINT_PARTITION_ALL",
    }


def test_bidirectional_cut_matrices_symmetric_and_complete():
    """Every yielded bidirectional cut matrix is symmetric, and the family
    covers all 2^(n(n-1)/2) - 1 nonzero symmetric matrices exactly once."""
    import numpy as np

    from pyphi.partition import _cut_matrices

    for n in range(2, 6):
        matrices = list(_cut_matrices(n, symmetric=True))
        assert all(np.array_equal(m, m.T) for m in matrices), (
            f"n={n}: asymmetric matrix in the bidirectional family"
        )
        distinct = {m.tobytes() for m in matrices}
        expected = 2 ** (n * (n - 1) // 2) - 1
        assert len(matrices) == expected, (n, len(matrices), expected)
        assert len(distinct) == expected, (n, len(distinct), expected)


def test_k_partitions_more_blocks_than_elements_is_empty():
    # There are no partitions of an n-set into k > n nonempty blocks.
    assert list(k_partitions(range(3), 4)) == []
    assert list(k_partitions(range(2), 5)) == []


@pytest.mark.parametrize(
    ("m", "p"),
    [(1, 1), (2, 1), (2, 2), (3, 2), (3, 3), (4, 2), (4, 3)],
)
def test_all_joint_partitions_yields_unique_cuts(m, p):
    """Every induced edge cut appears exactly once: partitions sharing a cut
    are the same physical partition, and duplicates made identical-cut ties
    unresolvable downstream."""
    mechanism = tuple(range(m))
    purview = tuple(range(m, m + p))
    partitions = list(all_joint_partitions(mechanism, purview))
    keys = [x.lex_key() for x in partitions]
    assert len(keys) == len(set(keys))
    # The memoized sweep counts must match the generator exactly.
    from pyphi.cost import partition_sweep_count

    assert len(partitions) == partition_sweep_count(m, p)


_SYSTEM_SCHEMES = [
    "DIRECTED_BIPARTITION",
    "DIRECTED_BIPARTITION_CUT_ONE",
    "DIRECTED_BIPARTITION_SEQUENTIAL",
    "EDGE_CUT_ALL",
    "EDGE_CUT_BIDIRECTIONAL",
    "DIRECTED_SET_PARTITION",
]


@pytest.mark.parametrize("scheme", _SYSTEM_SCHEMES)
@pytest.mark.parametrize("n", [2, 3, 4])
def test_system_partition_schemes_yield_unique_cuts(scheme, n):
    """No system scheme may yield the same induced edge cut twice: the
    evaluation depends only on the cut, so a repeated cut is the same
    physical partition evaluated again."""

    parts = list(system_partition_types[scheme](tuple(range(n))))
    keys = [p.lex_key() for p in parts]
    assert len(keys) == len(set(keys))


@pytest.mark.parametrize(
    ("n", "count"), [(1, 1), (2, 3), (3, 22), (4, 150), (5, 1_061), (6, 7_896)]
)
def test_number_of_directed_set_partitions(n, count):
    assert sum(1 for _ in directed_set_partitions(range(n))) == count
    assert directed_set_partition_count(n) == count


@pytest.mark.parametrize(("m", "p", "count"), [(6, 4, 40_341), (11, 1, 2_047)])
def test_number_of_joint_partitions(m, p, count):
    assert sum(1 for _ in all_joint_partitions(range(m), range(p))) == count
    assert joint_partition_count(m, p) == count


def test_directed_bipartition_of_one_single_element_yields_nothing():
    """A single-element sequence has no bipartition with two nonempty parts,
    so no cut exists; the empty-part (no-op) splits must not be yielded."""
    from pyphi.partition import directed_bipartition_of_one

    assert list(directed_bipartition_of_one((0,))) == []
    # Multi-element sequences are unaffected.
    assert list(directed_bipartition_of_one((0, 1))) == [((0,), (1,)), ((1,), (0,))]


def test_directed_bipartition_cut_one_scheme_empty_for_single_node():
    parts = list(system_partition_types["DIRECTED_BIPARTITION_CUT_ONE"]((0,)))
    assert parts == []


def test_what_keeps_a_system_connected_is_left_out():
    """φₛ doesn't change if a scheme also yields what is no partition of the system.

    A partition leaves some part of the system without outputs to the rest (Albantakis
    et al. 2023, Eqs. 14-16). Severing a single connection often doesn't, and a loss of
    zero over it says nothing about the system.
    """
    from pyphi.models.partitions import EdgeCut

    name = "DIRECTED_SET_PARTITION_OR_ONE_CONNECTION"

    @system_partition_types.register(name)
    def scheme(units, unit_labels=None):
        for connection in np.argwhere(~np.eye(len(units), dtype=bool)):
            severed = np.zeros((len(units), len(units)), dtype=int)
            severed[tuple(connection)] = 1
            yield EdgeCut(units, severed, unit_labels=unit_labels)
        yield from directed_set_partitions(units, unit_labels=unit_labels)

    system = examples.iit4_2023_fig1a_system()
    try:
        with config.override(**presets.iit4_2023):
            expected = system.sia()
            with config.override(system_partition_scheme=name):
                found = system.sia()
    finally:
        del system_partition_types.store[name]
    assert expected.phi > 0
    assert found.phi == pytest.approx(expected.phi, abs=1e-12)
    assert found.partition == expected.partition


def test_complete_edge_cut_normalization_matches_connections_cut():
    """The complete cut severs all n**2 connections (self-loops included)
    and is normalized by the inherited uniform rule -- one over the number
    of severed connections. For a single unit the factor is 1, so the
    monad's irreducibility test is unaffected by the rule.
    """
    from pyphi.models import TotalCut

    for n in (1, 2, 3, 4):
        cut = TotalCut(tuple(range(n)))
        assert cut.num_connections_cut() == n**2
        assert cut.normalization_factor() == 1 / n**2


def test_part_ordering_ignores_node_labels():
    """Ordering must match __eq__/__hash__, which ignore unit_labels.

    Regression: dataclass(order=True) compared unit_labels too, so equal
    Parts differing only in labels raised TypeError under ``<`` (None vs
    UnitLabels) and label-distinct tied Parts ordered strictly.
    """
    from pyphi.labels import UnitLabels

    labels = UnitLabels("AB", (0, 1))
    labeled = Part((0,), (1,), unit_labels=labels)
    unlabeled = Part((0,), (1,))
    assert labeled == unlabeled
    assert not labeled < unlabeled
    assert not unlabeled < labeled
    assert labeled <= unlabeled and unlabeled >= labeled
    assert Part((0,), (0,)) < Part((0,), (1,), unit_labels=labels)
    assert sorted([labeled, unlabeled, Part((0,), (0,))])[0] == Part((0,), (0,))


def test_edge_cut_equal_cuts_hash_equal_across_dtypes():
    """__eq__ (np.array_equal) is dtype-blind, so the hash must be too."""
    import numpy as np

    from pyphi.models import EdgeCut

    matrix = np.array([[0, 1], [1, 0]])
    a = EdgeCut((0, 1), matrix)
    b = EdgeCut((0, 1), matrix.astype(float))
    c = EdgeCut((0, 1), matrix.astype(bool))
    assert a == b == c
    assert hash(a) == hash(b) == hash(c)


class TestSchemeRegistrationValidation:
    """Validate both direct calls and dispatch with labels before search."""

    @pytest.mark.parametrize(
        ("registry", "scheme"),
        [
            (partition_types, lambda: ()),
            (partition_types, lambda _m, _p: ()),
            (partition_types, lambda _m, _p, *, unit_labels=None: (unit_labels,)),
            (system_partition_types, lambda _m, _p: ()),
            (system_partition_types, lambda _nodes: ()),
            (system_partition_types, lambda _nodes, labels=None: (labels,)),
        ],
        ids=[
            "mechanism-no-arguments",
            "mechanism-short",
            "mechanism-keyword-only",
            "system-mechanism-shaped",
            "system-short",
            "system-wrong-keyword",
        ],
    )
    def test_rejects_incompatible_signatures(self, registry, scheme):
        local = type(registry)()
        with pytest.raises(TypeError, match=r"does not accept.*unit_labels"):
            local.register("INVALID")(scheme)
        assert not local

    @pytest.mark.parametrize("registry", [partition_types, system_partition_types])
    def test_rejects_non_callables(self, registry):
        with pytest.raises(TypeError):
            type(registry)().register("INVALID")(object())

    def test_registered_schemes_receive_labels(self, monkeypatch):
        from pyphi.partition import mechanism_partitions
        from pyphi.partition import system_partitions
        from test.conftest import IIT_4_CONFIG

        for registry in (partition_types, system_partition_types):
            monkeypatch.setattr(registry, "store", registry.store.copy())
        calls = []

        @partition_types.register("TEST_LABELS")
        def mechanism(m, p, labels=None):
            calls.append((m, p, labels))
            return ()

        @system_partition_types.register("TEST_LABELS")
        def system(nodes, *, unit_labels=None):
            calls.append((nodes, unit_labels))
            return ()

        assert not calls
        assert partition_types["TEST_LABELS"] is mechanism
        assert system_partition_types["TEST_LABELS"] is system
        labels = object()
        with (
            IIT_4_CONFIG,
            config.override(
                {
                    "iit.mechanism_partition_scheme": "TEST_LABELS",
                    "iit.system_partition_scheme": "TEST_LABELS",
                }
            ),
        ):
            assert not list(mechanism_partitions((1,), (0,), labels))
            assert not list(system_partitions((0, 1), labels))
        assert calls == [((1,), (0,), labels), ((0, 1), labels)]


def test_wedge_tripartitions_count_matches_closed_form_and_is_deduplicated():
    from pyphi.combinatorics import wedge_tripartition_count

    for m in range(1, 5):
        for p in range(1, 4):
            got = list(wedge_tripartitions(tuple(range(m)), tuple(range(m, m + p))))
            assert len(got) == wedge_tripartition_count(m, p)
            assert len(set(got)) == len(got)


def test_asymmetric_cut_matrices_complete_and_unique():
    from pyphi.partition import _cut_matrices

    for n in (2, 3, 4):
        mats = list(_cut_matrices(n, symmetric=False))
        expected = 2 ** (n * (n - 1)) - 1
        assert len(mats) == expected
        assert len({m.tobytes() for m in mats}) == expected
        assert all((m.diagonal() == 0).all() for m in mats)


def test_complete_joint_partition_handles_empty_and_list_schemes(monkeypatch):
    from pyphi.partition import complete_joint_partition

    with pytest.raises(ValueError, match="no mechanism partitions exist"):
        complete_joint_partition((), (0,))

    monkeypatch.setattr(partition_types, "store", partition_types.store.copy())

    @partition_types.register("LIST_SCHEME")
    def list_scheme(m, p, unit_labels=None):
        return [JointBipartition(Part(m, ()), Part((), p), unit_labels=unit_labels)]

    with config.override({"iit.mechanism_partition_scheme": "LIST_SCHEME"}):
        part = complete_joint_partition((0,), (1,))
        assert part.mechanism == (0,) and part.purview == (1,)


def test_key_of_a_partition_into_k_parts_gives_its_place():
    for n in range(1, 9):
        for k in range(1, n + 1):
            keys = [
                _k_partition_key(tuple(map(tuple, parts)), n)
                for parts in k_partitions(range(n), k)
            ]
            assert keys == sorted(set(keys))


@pytest.mark.parametrize("cache_limit", [2, 11])
def test_directions_of_the_parts_in_chunks(cache_limit):
    for n_parts in range(2, 7):
        every = np.array(list(itertools.product((0, 1, 2), repeat=n_parts)))
        distinct = (every == 0).any(axis=1) & (every == 1).any(axis=1)
        distinct[0] = True
        for max_rows in (1, 7, 13, 50):
            chunks = list(_direction_chunks(n_parts, max_rows, cache_limit=cache_limit))
            assert all(0 < len(chunk) <= max_rows for chunk in chunks)
            np.testing.assert_array_equal(np.concatenate(chunks), every[distinct])
