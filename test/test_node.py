import numpy as np

from pyphi.node import Node
from pyphi.node import generate_nodes
from pyphi.system import System


def test_node_init_tpm(s):
    # fmt: off
    answer = [
        np.array([
            [[[1, 0],
              [0, 1]],
             [[0, 1],
              [0, 1]]],
        ]),
        np.array([
            [[[1, 0],
              [0, 1]]],
        ]),
        np.array([
            [[[1, 0]],
              [[0, 1]]],
             [[[0, 1]],
               [[1, 0]]],
        ]),
    ]
    # fmt: on
    for node in s.nodes:
        assert np.array_equal(node.cause_marginal, node.effect_marginal)
        assert np.array_equal(node.cause_marginal, answer[node.index])
        assert np.array_equal(node.effect_marginal, answer[node.index])


def test_node_init_inputs(s):
    answer = [s.node_indices[1:], s.node_indices[2:3], s.node_indices[:2]]
    for node in s.nodes:
        assert set(node.inputs) == set(answer[node.index])


def test_node_eq(s):
    assert s.nodes[1] == Node(s.cause_marginal, s.effect_marginal, s.cm, 1, 0, "B")


def test_node_neq_by_index(s):
    assert s.nodes[0] != Node(s.cause_marginal, s.effect_marginal, s.cm, 1, 0, "B")


def test_node_neq_by_state(s):
    other_s = System(s.substrate, (1, 1, 1), subset=s.node_indices)
    assert other_s.nodes[1] != Node(s.cause_marginal, s.effect_marginal, s.cm, 1, 0, "B")


def test_repr(s):
    print(repr(s.nodes[0]))


def test_str(s):
    print(str(s.nodes[0]))


def test_generate_nodes(s):
    nodes = generate_nodes(
        s.cause_marginal, s.effect_marginal, s.cm, s.state, s.node_indices, s.node_labels
    )

    # fmt: off
    node0_tpm = np.array([
        [[[1, 0],
          [0, 1]],
         [[0, 1],
          [0, 1]]],
    ])
    # fmt: on
    assert np.array_equal(nodes[0].cause_marginal, nodes[0].effect_marginal)
    assert np.array_equal(nodes[0].cause_marginal, node0_tpm)
    assert np.array_equal(nodes[0].effect_marginal, node0_tpm)
    assert nodes[0].inputs == {1, 2}
    assert nodes[0].outputs == {2}
    assert nodes[0].label == "A"

    # fmt: off
    node1_tpm = np.array([
        [[[1, 0],
          [0, 1]]],
    ])
    # fmt: on
    assert np.array_equal(nodes[1].cause_marginal, nodes[1].effect_marginal)
    assert np.array_equal(nodes[1].cause_marginal, node1_tpm)
    assert np.array_equal(nodes[1].effect_marginal, node1_tpm)
    assert nodes[1].inputs == {2}
    assert nodes[1].outputs == {0, 2}
    assert nodes[1].label == "B"

    # fmt: off
    node2_tpm = np.array([
        [[[1, 0]],
         [[0, 1]]],
        [[[0, 1]],
         [[1, 0]]]
    ])
    # fmt: on
    assert np.array_equal(nodes[2].cause_marginal, nodes[2].effect_marginal)
    assert np.array_equal(nodes[2].cause_marginal, node2_tpm)
    assert np.array_equal(nodes[2].effect_marginal, node2_tpm)
    assert nodes[2].inputs == {0, 1}
    assert nodes[2].outputs == {0, 1}
    assert nodes[2].label == "C"


def test_generate_nodes_default_labels(s):
    nodes = generate_nodes(
        s.cause_marginal, s.effect_marginal, s.cm, s.state, s.node_indices
    )
    assert [n.label for n in nodes] == ["n0", "n1", "n2"]


def test_node_comparisons_with_foreign_types():
    from pyphi import examples

    node = examples.basic_system().nodes[0]
    assert (node == "not a node") is False
    assert (node != "not a node") is True
    import pytest

    with pytest.raises(TypeError):
        _ = node < "not a node"


def test_node_label_with_subset_node_labels(s):
    """Regression: Node.label must look up by node index, not positional slot,
    so proper-subset NodeLabels with non-contiguous indices return the right
    label instead of indexing out of range or returning the wrong node."""
    subset_indices = (1, 2)
    nodes = generate_nodes(
        s.cause_marginal, s.effect_marginal, s.cm, s.state, subset_indices
    )
    assert [n.label for n in nodes] == ["n1", "n2"]


def test_node_hash_is_lazy_and_ignores_negative_zero(s, monkeypatch):
    from pyphi import utils

    calls = 0
    real_np_hash = utils.np_hash

    def counting_hash(a):
        nonlocal calls
        calls += 1
        return real_np_hash(a)

    monkeypatch.setattr(utils, "np_hash", counting_hash)
    node = Node(s.cause_marginal, s.effect_marginal, s.cm, 0, 1, s.node_labels)
    assert calls == 0  # not hashed during __init__
    h1 = hash(node)
    assert calls == 2  # cause + effect marginals hashed once
    assert hash(node) == h1
    assert calls == 2  # cached thereafter

    # Flip sign of a zero entry on a copy; equality and hash must agree.
    other = Node(s.cause_marginal, s.effect_marginal, s.cm, 0, 1, s.node_labels)
    cm_copy = other.cause_marginal.astype(float, copy=True)
    zeros = np.argwhere(cm_copy == 0.0)
    assert len(zeros) > 0
    cm_copy[tuple(zeros[0])] = -0.0
    other.cause_marginal = cm_copy
    assert node == other
    assert hash(node) == hash(other)
    assert np.signbit(other.cause_marginal[tuple(zeros[0])])
