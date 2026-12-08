"""Edge cuts are stored in one canonical form, so that relabeling a structure
gives the structure a recomputation on the relabeled substrate gives.

An edge cut whose node indices are given out of order is reordered on
construction (ascending indices, with the rows and columns of the matrix and
the blocks of a set partition following them). Two descriptions of the same
severed connections are therefore equal and hash equally.
"""

import itertools

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.labels import NodeLabels
from pyphi.models.partitions import DirectedSetPartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import TotalCut
from test import example_substrates as es
from test.conftest import IIT_4_CONFIG

# Severs 0→1 and 0→2 when the rows and columns are nodes (0, 1, 2).
CUT = np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]])

PERMUTATIONS = list(itertools.permutations(range(3)))


def _permuted(indices):
    """``CUT`` with its rows and columns in the order ``indices``."""
    return CUT[np.ix_(indices, indices)]


@pytest.mark.parametrize("indices", PERMUTATIONS)
def test_edge_cut_is_stored_with_ascending_indices(indices):
    cut = EdgeCut(indices, _permuted(indices))
    assert cut.node_indices == (0, 1, 2)
    assert np.array_equal(cut._cut_matrix, CUT)
    assert cut.removed_edges() == {(0, 1), (0, 2)}
    assert cut == EdgeCut((0, 1, 2), CUT)
    assert hash(cut) == hash(EdgeCut((0, 1, 2), CUT))
    assert np.array_equal(cut.cut_matrix(3), CUT)


def test_edge_cut_over_a_subset_of_a_larger_system():
    # Nodes (5, 2): the connection 5→2 is severed.
    cut = EdgeCut((5, 2), np.array([[0, 1], [0, 0]]))
    assert cut.node_indices == (2, 5)
    assert cut.removed_edges() == {(5, 2)}
    assert cut == EdgeCut((2, 5), np.array([[0, 0], [1, 0]]))
    embedded = cut.cut_matrix(6)
    assert embedded[5, 2] == 1
    assert embedded.sum() == 1


def test_cuts_severing_different_connections_stay_unequal():
    assert EdgeCut((0, 1, 2), CUT) != EdgeCut((0, 1, 2), CUT.T)
    # The same matrix read against another index order is another cut.
    assert EdgeCut((1, 0, 2), CUT) != EdgeCut((0, 1, 2), CUT)
    assert EdgeCut((1, 0, 2), CUT).removed_edges() == {(1, 0), (1, 2)}


@pytest.mark.parametrize("indices", PERMUTATIONS)
def test_directed_set_partition_blocks_follow_the_indices(indices):
    # Blocks are positions in ``indices``; the parts are {0} and {1, 2}.
    position = {node: k for k, node in enumerate(indices)}
    blocks = [[position[0]], [position[1], position[2]]]
    partition = DirectedSetPartition(indices, _permuted(indices), blocks)
    assert partition.node_indices == (0, 1, 2)
    assert np.array_equal(partition._cut_matrix, CUT)
    assert partition.parts == ((0,), (1, 2))
    assert partition.set_partition == ((0,), (1, 2))
    assert partition.num_parts == 2
    reference = DirectedSetPartition((0, 1, 2), CUT, [[0], [1, 2]])
    assert partition == reference
    assert hash(partition) == hash(reference)
    assert str(partition) == str(reference)


def test_total_cut_is_stored_with_ascending_indices():
    cut = TotalCut((2, 0, 1))
    assert cut.node_indices == (0, 1, 2)
    assert cut == TotalCut((0, 1, 2))
    assert hash(cut) == hash(TotalCut((0, 1, 2)))
    assert len(cut.removed_edges()) == 9


@pytest.mark.parametrize("new_indices", PERMUTATIONS)
def test_relabel_carries_the_severed_connections_to_the_new_names(new_indices):
    original = DirectedSetPartition((0, 1, 2), CUT, [[0], [1, 2]])
    relabeled = original.relabel(new_indices)
    mapping = dict(zip((0, 1, 2), new_indices, strict=True))
    assert relabeled.node_indices == (0, 1, 2)
    assert relabeled.removed_edges() == {
        (mapping[a], mapping[b]) for a, b in original.removed_edges()
    }
    assert {frozenset(part) for part in relabeled.parts} == {
        frozenset(mapping[i] for i in part) for part in original.parts
    }
    assert type(relabeled) is DirectedSetPartition
    # Relabeling back gives the original.
    inverse = tuple(new_indices.index(i) for i in range(3))
    assert relabeled.relabel(inverse) == original
    assert hash(relabeled.relabel(inverse)) == hash(original)
    # The plain edge cut and the total cut relabel the same way.
    edge = EdgeCut((0, 1, 2), CUT).relabel(new_indices)
    assert type(edge) is EdgeCut
    assert edge.removed_edges() == relabeled.removed_edges()
    assert TotalCut((0, 1, 2)).relabel(new_indices) == TotalCut((0, 1, 2))


def test_relabel_keeps_or_replaces_node_labels():
    labels = NodeLabels(("A", "B", "C"), (0, 1, 2))
    other = NodeLabels(("X", "Y", "Z"), (0, 1, 2))
    partition = DirectedSetPartition((0, 1, 2), CUT, [[0], [1, 2]], node_labels=labels)
    assert partition.relabel((2, 0, 1)).node_labels is labels
    assert partition.relabel((2, 0, 1), other).node_labels is other


def test_relabel_requires_one_index_per_node():
    partition = DirectedSetPartition((0, 1, 2), CUT, [[0], [1, 2]])
    with pytest.raises(ValueError, match="same length"):
        partition.relabel((0, 1))


# Relabeling a structure against recomputing it
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def _relabeled_and_recomputed(system, permutation):
    """The structure of ``system`` relabeled by ``permutation`` (new index
    ``i`` holds old node ``permutation[i]``), and the structure computed on
    the permuted system."""
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        base = system.ces()
        recomputed = es.permuted_system(system, permutation).ces()
    mapping = {old: permutation.index(old) for old in range(len(permutation))}
    relabeled = base.relabel(mapping, node_labels=recomputed.sia.node_labels)
    return relabeled, recomputed


@pytest.mark.parametrize("example", ["basic_system", "xor_system"])
@pytest.mark.parametrize("permutation", PERMUTATIONS)
def test_relabeled_structure_equals_recomputation(example, permutation):
    relabeled, recomputed = _relabeled_and_recomputed(
        getattr(examples, example)(), permutation
    )
    assert relabeled.sia.partition.node_indices == (0, 1, 2)
    assert relabeled.sia.partition == recomputed.sia.partition
    assert hash(relabeled.sia.partition) == hash(recomputed.sia.partition)
    assert relabeled.sia == recomputed.sia
    assert relabeled.distinctions == recomputed.distinctions
    assert relabeled == recomputed
    assert hash(relabeled) == hash(recomputed)


@pytest.mark.parametrize("permutation", PERMUTATIONS)
def test_relabeled_structure_with_a_tied_partition(permutation):
    # ``grid3_system`` has two minimum partitions that tie on every criterion
    # before the label-order tie-break (cutting the outputs of either end
    # unit). A recomputation breaks the tie by the new label order, so it may
    # report the other one; everything else agrees, and the relabeled
    # partition severs the image of the original connections.
    system = examples.grid3_system()
    relabeled, recomputed = _relabeled_and_recomputed(system, permutation)
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        base = system.ces()
    mapping = {old: permutation.index(old) for old in range(3)}

    assert relabeled.sia.partition.node_indices == (0, 1, 2)
    assert relabeled.sia.partition.removed_edges() == {
        (mapping[a], mapping[b]) for a, b in base.sia.partition.removed_edges()
    }
    assert float(relabeled.sia.phi) == pytest.approx(float(recomputed.sia.phi))
    assert float(relabeled.big_phi) == pytest.approx(float(recomputed.big_phi))
    assert relabeled.distinctions == recomputed.distinctions
    assert relabeled.sia.system_state == recomputed.sia.system_state
    if relabeled.sia.partition == recomputed.sia.partition:
        assert relabeled == recomputed
        assert hash(relabeled) == hash(recomputed)
    else:
        # The other minimum partition: as many severed connections, all
        # leaving one unit.
        mine = relabeled.sia.partition.removed_edges()
        theirs = recomputed.sia.partition.removed_edges()
        assert len(mine) == len(theirs) == 2
        assert len({a for a, _ in mine}) == len({a for a, _ in theirs}) == 1


def test_grid3_tie_is_between_two_partitions_before_label_order():
    """The premise of the test above, checked directly: exactly two system
    partitions of ``grid3_system`` share the minimum on every tie-resolution
    criterion that precedes ``PARTITION_LEX``."""
    from pyphi import numerics
    from pyphi.formalism import iit4
    from pyphi.formalism.base import FORMALISM_REGISTRY
    from pyphi.formalism.iit4.formalism import _resolve_system_measures
    from pyphi.partition import system_partitions

    system = examples.grid3_system()
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        assert pyphi.config.formalism.iit.sia_tie_resolution == (
            "NORMALIZED_PHI",
            "SIGNED_NORMALIZED_PHI",
            "NEGATIVE_PHI",
            "PARTITION_LEX",
        )
        minimum = system.sia()
        measure, _ = _resolve_system_measures(
            FORMALISM_REGISTRY[pyphi.config.formalism.iit.version], None, None
        )
        evaluated = [
            iit4.evaluate_partition(
                partition, system, minimum.system_state, system_measure=measure
            )
            for partition in system_partitions(
                system.node_indices, node_labels=system.node_labels
            )
        ]

    def key(sia):
        return (
            float(sia.normalized_phi),
            float(sia.signed_normalized_phi),
            -float(sia.phi),
        )

    tied = [
        sia
        for sia in evaluated
        if all(numerics.eq(a, b) for a, b in zip(key(sia), key(minimum), strict=True))
    ]
    assert len(tied) == 2
    assert minimum.partition in [sia.partition for sia in tied]
