import itertools

import numpy as np
import pytest

import pyphi
from pyphi import convert
from pyphi import graph
from pyphi.direction import Direction
from pyphi.macro import MacroSystem
from pyphi.macro import micro_unit
from pyphi.models.partitions import DirectedBipartition
from pyphi.substrate import Substrate


def _phantom_edge_substrate():
    """2-node binary substrate whose declared cm over-specifies one edge.

    node0' = node1 (copy)  -> real edge 1->0
    node1' = 0 (constant)  -> no real edge into node1
    Declared cm adds a phantom edge 0->1 (over-specification, allowed by connectivity validation).
    """
    # state-by-unit, LOLI order: (0,0),(1,0),(0,1),(1,1)
    tpm = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    declared_cm = np.array([[0, 1], [1, 0]])
    sub = Substrate(tpm, cm=declared_cm, unit_labels=["A", "B"])
    # Precondition: the inferred (real) connectivity is edge 1->0 only.
    assert np.array_equal(sub.factored_tpm.infer_cm(), np.array([[0, 0], [1, 0]]))
    return sub


def test_to_networkx_inferred_edges_match_infer_cm():
    sub = pyphi.examples.grid3_substrate()
    g = sub.to_networkx()  # inferred default
    inferred = sub.factored_tpm.infer_cm()
    labels = list(sub.unit_labels)
    expected = {
        (labels[a], labels[b])
        for a in range(sub.size)
        for b in range(sub.size)
        if inferred[a, b]
    }
    assert set(g.edges()) == expected
    assert set(g.nodes()) == set(labels)


def test_to_networkx_inferred_vs_declared_drops_phantom_edge():
    sub = _phantom_edge_substrate()
    inferred = sub.to_networkx()
    declared = sub.to_networkx(connectivity="declared")
    assert set(inferred.edges()) == {("B", "A")}
    assert set(declared.edges()) == {("A", "B"), ("B", "A")}


def test_to_networkx_preserves_self_loops_and_kary_labels():
    sub = pyphi.examples.gomez_p53_mdm2_substrate()  # k-ary (ternary P)
    g = sub.to_networkx()
    inferred = sub.factored_tpm.infer_cm()
    labels = list(sub.unit_labels)
    assert g.number_of_nodes() == sub.size
    assert set(g.nodes()) == set(labels)
    # Self-loops preserved where the inferred matrix has a nonzero diagonal.
    for i in range(sub.size):
        assert g.has_edge(labels[i], labels[i]) == bool(inferred[i, i])


def test_to_networkx_rejects_unknown_connectivity():
    sub = pyphi.examples.basic_substrate()
    with pytest.raises(ValueError, match="connectivity"):
        sub.to_networkx(connectivity="bogus")


def test_from_networkx_round_trip():
    sub = pyphi.examples.grid3_substrate()
    g = sub.to_networkx()  # inferred; grid3's declared cm equals its inferred cm
    rebuilt = Substrate.from_networkx(
        g, sub.joint_tpm(), unit_labels=list(sub.unit_labels)
    )
    assert np.array_equal(np.asarray(rebuilt.cm), sub.factored_tpm.infer_cm())
    assert list(rebuilt.unit_labels) == list(sub.unit_labels)


def test_from_networkx_accepts_a_state_by_state_table():
    """The graph has all connections of the network, whatever the form of its TPM."""
    networkx = pytest.importorskip("networkx")
    drawn = networkx.DiGraph([("A", "A"), ("B", "A"), ("B", "B")])
    tpm = np.array([[0.2, 0.2], [0.4, 0.2], [0.8, 0.4], [0.7, 0.4]])
    table = convert.state_by_unit2state_by_state(tpm)
    rebuilt = graph.substrate_from_networkx(drawn, table)
    np.testing.assert_array_equal(rebuilt.cm, [[1, 0], [1, 1]])


def test_from_networkx_size_mismatch_raises():
    sub = pyphi.examples.grid3_substrate()  # 3 nodes
    g = sub.to_networkx()
    two_node_tpm = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="node"):
        Substrate.from_networkx(g, two_node_tpm)


def test_from_networkx_under_specified_topology_rejected():
    # A graph missing a real TPM edge must be rejected by the connectivity validator.
    import networkx as nx

    # node0'=node1 (real edge 1->0); supply a graph with NO edges.
    tpm = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    empty = nx.DiGraph()
    empty.add_nodes_from([0, 1])
    with pytest.raises(Exception, match="under-specified"):
        Substrate.from_networkx(empty, tpm)


def _copy_pair_tpm():
    """State-by-node TPM of two units that copy each other (edges 0->1, 1->0)."""
    return np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("weight", [1.0, 0.5, 0.99, 2.0, 3, -1.0, -0.4, 0.0])
def test_from_networkx_ignores_edge_weights(weight):
    """Connectivity is the graph's adjacency: an edge is a connection whatever
    its ``weight`` attribute, including weights that truncate to 0 as integers
    and weights that are not 0 or 1."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(0, 1, weight=weight)
    g.add_edge(1, 0, weight=weight)
    sub = Substrate.from_networkx(g, _copy_pair_tpm())
    assert np.array_equal(np.asarray(sub.cm), [[0, 1], [1, 0]])
    assert np.asarray(sub.cm).dtype.kind == "i"


def test_from_networkx_real_valued_coupling_matrix_graph():
    """A graph built by ``nx.from_numpy_array`` from a real-valued coupling
    matrix carries a ``weight`` on every edge; the substrate rebuilt from it
    has the TPM-inferred adjacency and equals the reference substrate."""
    import networkx as nx

    weights = np.array([[0.0, 1.0, 0.5], [1.0, 0.0, 1.0], [0.5, 1.0, 0.0]])
    reference = pyphi.substrate_generator.build_substrate(
        "ising", weights, temperature=0.5
    )
    g = nx.from_numpy_array(weights, create_using=nx.DiGraph)
    rebuilt = Substrate.from_networkx(g, reference.joint_tpm())
    inferred = np.asarray(reference.factored_tpm.infer_cm(), dtype=int)
    assert np.array_equal(inferred, (weights != 0).astype(int))
    assert np.array_equal(np.asarray(rebuilt.cm), inferred)
    assert np.allclose(rebuilt.joint_tpm(), reference.joint_tpm())


def test_from_networkx_multigraph_parallel_edges_count_once():
    import networkx as nx

    g = nx.MultiDiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(0, 1)
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    sub = Substrate.from_networkx(g, _copy_pair_tpm())
    assert np.array_equal(np.asarray(sub.cm), [[0, 1], [1, 0]])


def test_system_to_networkx_node_attributes():
    system = pyphi.examples.basic_system()
    g = system.to_networkx()
    labels = list(system.substrate.unit_labels)
    for i, label in enumerate(labels):
        assert g.nodes[label]["state"] == system.state[i]
        assert g.nodes[label]["in_system"] == (i in system.unit_indices)
    # Every node carries both attributes.
    assert all("state" in d and "in_system" in d for _, d in g.nodes(data=True))


@pytest.mark.parametrize("connectivity", ["inferred", "declared"])
def test_graph_of_a_partitioned_system_lacks_the_cut_connections(connectivity):
    system = pyphi.examples.basic_system()
    cut = system.apply_partition(DirectedBipartition(Direction.EFFECT, (0,), (1, 2)))
    whole = set(system.to_networkx(connectivity).edges)
    assert ("A", "C") in whole
    assert set(cut.to_networkx(connectivity).edges) == whole - {("A", "C")}


def test_graph_of_a_macro_system_has_the_connections_of_both_tpms():
    # A is ON if B and C were. With C OFF now, B has no effect on A, but C could have
    # been ON before, so B is a cause of A.
    states = itertools.product([0, 1], repeat=3)
    tpm = [[0.9 if b and c else 0.1, 0.9 if a else 0.1, 0.5] for c, b, a in states]
    substrate = Substrate(np.array(tpm), unit_labels=["A", "B", "C"])
    units = [micro_unit(0), micro_unit(1)]
    system = MacroSystem.from_micro(substrate, units, (0, 0, 0))
    assert set(system.to_networkx().edges) == {("A", "B"), ("B", "A")}


def test_to_graphml_round_trip(tmp_path):
    import networkx as nx

    sub = pyphi.examples.grid3_substrate()
    path = tmp_path / "grid3.graphml"
    sub.to_graphml(str(path))
    reread = nx.read_graphml(str(path))
    original = sub.to_networkx()
    assert set(reread.nodes()) == set(original.nodes())
    assert set(reread.edges()) == set(original.edges())


def test_to_adjacency_labeled_dataframe():
    sub = pyphi.examples.grid3_substrate()
    df = sub.to_adjacency()
    labels = list(sub.unit_labels)
    assert list(df.index) == labels
    assert list(df.columns) == labels
    assert np.array_equal(df.to_numpy(), sub.factored_tpm.infer_cm())


def test_topology_helpers_on_cyclic_substrate():
    import networkx as nx

    sub = pyphi.examples.grid3_substrate()
    g = sub.to_networkx()
    assert graph.is_strongly_connected(sub) == nx.is_strongly_connected(
        nx.convert_node_labels_to_integers(g)
    )
    sccs = graph.strongly_connected_components(sub)
    assert all(isinstance(c, tuple) for c in sccs)
    assert sum(len(c) for c in sccs) == sub.size
    assert isinstance(graph.is_dag(sub), bool)
    assert set(graph.in_degree(sub)) == set(range(sub.size))
    assert set(graph.out_degree(sub)) == set(range(sub.size))


def test_topology_helpers_dag_detection():
    # node0'=node1 (edge 1->0), node1'=0 (constant): a single edge, acyclic.
    tpm = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    sub = Substrate(tpm, cm=np.array([[0, 0], [1, 0]]), unit_labels=["A", "B"])
    assert graph.is_dag(sub) is True
    assert graph.simple_cycles(sub) == []
    assert graph.in_degree(sub) == {0: 1, 1: 0}
    assert graph.out_degree(sub) == {0: 0, 1: 1}


def test_components_and_cycles_agree_with_networkx():
    import networkx as nx

    rng = np.random.default_rng(0)
    acyclic = 0
    for density in np.repeat([0.05, 0.1, 0.2, 0.3], 15):
        cm = (rng.random((6, 6)) < density).astype(int)
        sub = Substrate(np.full((64, 6), 0.5), cm=cm)
        network = nx.from_numpy_array(cm, create_using=nx.DiGraph)
        groups = graph.strongly_connected_components(sub, "declared")
        assert {frozenset(group) for group in groups} == {
            frozenset(group) for group in nx.strongly_connected_components(network)
        }
        # A group comes after all groups that it has connections to.
        position = {unit: i for i, group in enumerate(groups) for unit in group}
        assert all(position[a] >= position[b] for a, b in network.edges)
        is_dag = graph.is_dag(sub, "declared")
        assert is_dag is nx.is_directed_acyclic_graph(network)
        acyclic += is_dag
    assert 0 < acyclic < 60


# --- DBN export ---------------------------------------------------------------


def _asymmetric_dbn_substrate():
    """3-node binary substrate with distinct parent sets.

    A' = A          (self-loop; parent {A})
    B' = A and C    (parents {A, C})
    C' = 1           (constant; no parents)

    state-by-unit, LOLI order: index = A + 2*B + 4*C.
    """
    tpm = np.array(
        [
            [0.0, 0.0, 1.0],  # A0 B0 C0
            [1.0, 0.0, 1.0],  # A1 B0 C0
            [0.0, 0.0, 1.0],  # A0 B1 C0
            [1.0, 0.0, 1.0],  # A1 B1 C0
            [0.0, 0.0, 1.0],  # A0 B0 C1
            [1.0, 1.0, 1.0],  # A1 B0 C1
            [0.0, 0.0, 1.0],  # A0 B1 C1
            [1.0, 1.0, 1.0],  # A1 B1 C1
        ]
    )
    sub = Substrate(tpm, unit_labels=["A", "B", "C"])
    # Precondition: inferred parents are A<-{A}, B<-{A,C}, C<-{}.
    assert np.array_equal(
        sub.factored_tpm.infer_cm(),
        np.array([[1, 1, 0], [0, 0, 0], [0, 1, 0]]),
    )
    return sub


def test_dbn_dict_edges_match_inferred_cm():
    sub = _asymmetric_dbn_substrate()
    dbn = graph.substrate_to_dbn_dict(sub)
    inferred = sub.factored_tpm.infer_cm()
    labels = list(sub.unit_labels)
    expected = {
        (labels[a], labels[b])
        for a in range(sub.size)
        for b in range(sub.size)
        if inferred[a, b]
    }
    assert set(dbn["edges"]) == expected
    assert dbn["variables"] == {"A": 2, "B": 2, "C": 2}


def test_dbn_dict_cpd_shapes_and_parents():
    sub = _asymmetric_dbn_substrate()
    cpds = graph.substrate_to_dbn_dict(sub)["cpds"]
    # A' = A: one parent (itself), table P(A'|A) shape (2, 2).
    assert cpds["A"]["parents"] == ["A"]
    assert cpds["A"]["table"].shape == (2, 2)
    # B' = A and C: parents in ascending index order [A, C], shape (2, 2, 2).
    assert cpds["B"]["parents"] == ["A", "C"]
    assert cpds["B"]["table"].shape == (2, 2, 2)
    # C' = 1: parentless marginal, shape (2,).
    assert cpds["C"]["parents"] == []
    assert cpds["C"]["table"].shape == (2,)


def test_dbn_dict_cpd_values_and_normalization():
    sub = _asymmetric_dbn_substrate()
    cpds = graph.substrate_to_dbn_dict(sub)["cpds"]
    # P(A'|A): A=0 -> [1,0], A=1 -> [0,1].
    np.testing.assert_allclose(cpds["A"]["table"], [[1.0, 0.0], [0.0, 1.0]])
    # P(B'|A,C): on iff A=1 and C=1.
    b = cpds["B"]["table"]  # axes (A, C, B')
    np.testing.assert_allclose(b[1, 1], [0.0, 1.0])
    np.testing.assert_allclose(b[0, 1], [1.0, 0.0])
    np.testing.assert_allclose(b[1, 0], [1.0, 0.0])
    # P(C') = always 1.
    np.testing.assert_allclose(cpds["C"]["table"], [0.0, 1.0])
    # Every CPD's last axis (the child distribution) sums to 1.
    for cpd in cpds.values():
        np.testing.assert_allclose(cpd["table"].sum(axis=-1), 1.0)


def test_dbn_dict_cpd_matches_reduced_factor():
    sub = _asymmetric_dbn_substrate()
    ftpm = sub.factored_tpm
    cm = ftpm.infer_cm()
    cpds = graph.substrate_to_dbn_dict(sub)["cpds"]
    labels = list(sub.unit_labels)
    for i, label in enumerate(labels):
        parents = [a for a in range(sub.size) if cm[a, i]]
        index = tuple(slice(None) if a in parents else 0 for a in range(sub.size))
        np.testing.assert_allclose(cpds[label]["table"], ftpm.factor(i)[index])


def test_dbn_dict_kary_cpd_shapes():
    sub = pyphi.examples.gomez_p53_mdm2_substrate()  # k-ary (ternary node)
    ftpm = sub.factored_tpm
    cm = ftpm.infer_cm()
    alphabets = ftpm.alphabet_sizes
    cpds = graph.substrate_to_dbn_dict(sub)["cpds"]
    labels = list(sub.unit_labels)
    for i, label in enumerate(labels):
        parents = [a for a in range(sub.size) if cm[a, i]]
        expected_shape = (*(alphabets[a] for a in parents), alphabets[i])
        assert cpds[label]["table"].shape == expected_shape
        np.testing.assert_allclose(cpds[label]["table"].sum(axis=-1), 1.0)


def test_dbn_digraph_nodes_edges_and_acyclic():
    import networkx as nx

    sub = _asymmetric_dbn_substrate()
    g = graph.substrate_to_dbn(sub)
    labels = list(sub.unit_labels)
    # All 2N time-indexed nodes present.
    assert set(g.nodes()) == {(label, t) for label in labels for t in (0, 1)}
    # Inter-slice edges only; matches inferred parents.
    expected_edges = {
        (("A", 0), ("A", 1)),
        (("A", 0), ("B", 1)),
        (("C", 0), ("B", 1)),
    }
    assert set(g.edges()) == expected_edges
    # The 2-timeslice unroll is acyclic even though the substrate has a self-loop.
    assert nx.is_directed_acyclic_graph(g)
    # Self-loop became an inter-slice edge, not a within-slice loop.
    assert not g.has_edge(("A", 0), ("A", 0))


def test_dbn_digraph_cpd_attrs():
    sub = _asymmetric_dbn_substrate()
    g = graph.substrate_to_dbn(sub)
    assert g.nodes[("B", 1)]["parents"] == ["A", "C"]
    assert g.nodes[("B", 1)]["cpd"].shape == (2, 2, 2)
    assert g.nodes[("B", 1)]["time"] == 1
    assert g.nodes[("A", 0)]["time"] == 0
    assert "cpd" not in g.nodes[("A", 0)]


def test_dbn_digraph_matches_dict():
    sub = _asymmetric_dbn_substrate()
    g = graph.substrate_to_dbn(sub)
    dbn = graph.substrate_to_dbn_dict(sub)
    # Same edges (as parent->child) and identical CPD tables.
    assert {(u[0], v[0]) for u, v in g.edges()} == set(dbn["edges"])
    for label, cpd in dbn["cpds"].items():
        assert g.nodes[(label, 1)]["parents"] == cpd["parents"]
        np.testing.assert_array_equal(g.nodes[(label, 1)]["cpd"], cpd["table"])


def test_substrate_to_dbn_methods_delegate():
    sub = _asymmetric_dbn_substrate()
    d_method = sub.to_dbn_dict()
    d_func = graph.substrate_to_dbn_dict(sub)
    assert d_method["variables"] == d_func["variables"]
    assert d_method["edges"] == d_func["edges"]
    assert d_method["cpds"].keys() == d_func["cpds"].keys()
    for label in d_func["cpds"]:
        assert d_method["cpds"][label]["parents"] == d_func["cpds"][label]["parents"]
        np.testing.assert_array_equal(
            d_method["cpds"][label]["table"], d_func["cpds"][label]["table"]
        )
    g_method = sub.to_dbn()
    g_func = graph.substrate_to_dbn(sub)
    assert set(g_method.edges()) == set(g_func.edges())
    assert set(g_method.nodes()) == set(g_func.nodes())


def test_topology_helpers_do_not_require_networkx(monkeypatch):
    """Pure topology queries run on the edge matrix without touching networkx."""

    class _BlockedNX:
        def __getattr__(self, name):
            raise AssertionError(f"networkx.{name} should not be called")

    monkeypatch.setattr(graph, "nx", _BlockedNX())
    sub = _asymmetric_dbn_substrate()
    assert graph.is_strongly_connected(sub) is False
    assert set(graph.strongly_connected_components(sub)) == {(0,), (1,), (2,)}
    assert graph.is_dag(sub) is False  # A has a self-loop
    assert graph.in_degree(sub) == {0: 1, 1: 2, 2: 0}
    assert graph.out_degree(sub) == {0: 2, 1: 0, 2: 1}


def test_from_networkx_constructs_substrate_once_and_accepts_factored_tpm(monkeypatch):
    sub = pyphi.examples.grid3_substrate()
    g = sub.to_networkx()

    calls = 0
    real_init = Substrate.__init__

    def counted_init(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return real_init(self, *args, **kwargs)

    monkeypatch.setattr(Substrate, "__init__", counted_init)
    rebuilt = Substrate.from_networkx(g, sub.joint_tpm())
    assert calls == 1
    assert rebuilt == sub

    rebuilt_factored = Substrate.from_networkx(g, sub.factored_tpm)
    assert calls == 2
    assert rebuilt_factored == sub


def test_to_graphml_accepts_pathlike(tmp_path):
    import networkx as nx

    sub = pyphi.examples.grid3_substrate()
    path = tmp_path / "grid3_pathlike.graphml"
    graph.to_graphml(sub, path)
    reread = nx.read_graphml(path)
    assert set(reread.nodes()) == set(sub.unit_labels)
