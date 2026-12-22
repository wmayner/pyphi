# graph.py
"""Bridge between PyPhi value types and graph representations.

Exports static structure (directed graphs over the TPM-inferred causal
connectivity, ``FactoredTPM.infer_cm``; pass ``connectivity="declared"`` to
use the substrate's declared connectivity matrix verbatim) and dynamics (the
two-timeslice dynamic Bayesian network export, which carries each unit's
conditional probability distribution over its inferred parents).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np

from pyphi import connectivity as _connectivity
from pyphi.deferred.deferred_import import networkx as nx

if TYPE_CHECKING:
    import networkx
    import pandas

    from pyphi.substrate import Substrate
    from pyphi.system import System


def _edge_matrix(substrate: Substrate, connectivity: str = "inferred") -> np.ndarray:
    """Return the chosen connectivity matrix as an integer ndarray.

    ``"inferred"`` (default) returns the true causal edges
    (:meth:`FactoredTPM.infer_cm`); ``"declared"`` returns ``substrate.cm``.
    """
    if connectivity == "inferred":
        return np.asarray(substrate.factored_tpm.infer_cm(), dtype=int)
    if connectivity == "declared":
        return np.asarray(substrate.cm, dtype=int)
    raise ValueError(
        f"connectivity must be 'inferred' or 'declared'; got {connectivity!r}"
    )


def _index_digraph(
    substrate: Substrate, connectivity: str = "inferred"
) -> networkx.DiGraph:
    """Integer-node DiGraph (nodes 0..n-1) over the chosen connectivity."""
    matrix = _edge_matrix(substrate, connectivity)
    g = nx.from_numpy_array(matrix, create_using=nx.DiGraph)
    # cm is binary, so from_numpy_array's weight=1 attributes carry no
    # information; drop them so the graph is genuinely unweighted.
    for _, _, data in g.edges(data=True):
        data.pop("weight", None)
    return g


def substrate_to_networkx(
    substrate: Substrate, connectivity: str = "inferred"
) -> networkx.DiGraph:
    """Return a node-labeled directed graph over the substrate's connectivity."""
    g = _index_digraph(substrate, connectivity)
    nx.relabel_nodes(
        g,
        dict(zip(range(substrate.size), substrate.node_labels, strict=False)),
        copy=False,
    )
    return g


def substrate_from_networkx(
    graph: networkx.DiGraph,
    tpm,
    *,
    node_labels=None,
) -> Substrate:
    """Build a :class:`Substrate` from a DiGraph topology plus a TPM.

    The graph supplies the connectivity (its adjacency, self-loops kept) and the node
    order (``node_labels`` if given, else ``list(graph.nodes())``). ``tpm`` is required
    and must accept the forms ``Substrate(tpm=...)`` accepts, with a unit order matching
    the node order. Construction validates connectivity, so a topology that omits a real
    TPM edge is rejected.

    Notes
    -----
    Only the presence of an edge is read. Edge attributes, including ``weight``, are
    ignored: an edge of any weight, 0 included, is a connection, and parallel edges of a
    multigraph count as one.
    """
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.substrate import Substrate

    nodes = list(node_labels) if node_labels is not None else list(graph.nodes())
    n = len(nodes)
    # Build the FactoredTPM once to determine the TPM's true unit count
    # across all accepted forms (state-by-node, multidimensional, explicit-
    # alphabet joint, or FactoredTPM) without constructing a throwaway Substrate.
    ftpm = (
        tpm
        if isinstance(tpm, FactoredTPM)
        else FactoredTPM.from_joint(Substrate._coerce_joint_array(tpm))
    )
    n_units = ftpm.n_nodes
    if n != n_units:
        raise ValueError(
            f"graph has {n} node(s) but the TPM implies {n_units} unit(s); "
            "node count and TPM unit count must match"
        )
    # ``weight=None`` reads the adjacency: every edge contributes 1 whatever its
    # ``weight`` attribute (parallel edges of a multigraph add up, hence ``!= 0``).
    cm = (nx.to_numpy_array(graph, nodelist=nodes, weight=None) != 0).astype(int)
    return Substrate(ftpm, cm=cm, node_labels=[str(node) for node in nodes])


def system_to_networkx(
    system: System, connectivity: str = "inferred"
) -> networkx.DiGraph:
    """Return the substrate graph with per-node state and membership attributes.

    Each node gains ``state`` (its current value) and ``in_system`` (whether the
    node is in ``system.node_indices`` vs the background).
    """
    g = substrate_to_networkx(system.substrate, connectivity)
    in_system = set(system.node_indices)
    for index, label in enumerate(system.substrate.node_labels):
        g.nodes[label]["state"] = int(system.state[index])
        g.nodes[label]["in_system"] = index in in_system
    return g


def to_graphml(
    substrate: Substrate,
    path: str | os.PathLike[str],
    connectivity: str = "inferred",
) -> None:
    """Write the substrate graph to a GraphML file."""
    nx.write_graphml(substrate_to_networkx(substrate, connectivity), os.fspath(path))


def to_adjacency(
    substrate: Substrate, connectivity: str = "inferred"
) -> pandas.DataFrame:
    """Return the chosen connectivity matrix as a node-labeled DataFrame."""
    import pandas as pd

    labels = pd.Index(list(substrate.node_labels))
    return pd.DataFrame(
        _edge_matrix(substrate, connectivity), index=labels, columns=labels
    )


def _tarjan_scc(matrix: np.ndarray) -> list[tuple[int, ...]]:
    """Iterative Tarjan strongly connected components over adjacency ``matrix``."""
    n = int(matrix.shape[0])
    adj = [tuple(int(j) for j in np.flatnonzero(matrix[i])) for i in range(n)]
    index = [-1] * n
    lowlink = [0] * n
    on_stack = [False] * n
    tarjan_stack: list[int] = []
    components: list[tuple[int, ...]] = []
    next_index = 0

    for start in range(n):
        if index[start] != -1:
            continue
        index[start] = lowlink[start] = next_index
        next_index += 1
        tarjan_stack.append(start)
        on_stack[start] = True
        call_stack: list[tuple[int, int]] = [(start, 0)]
        while call_stack:
            v, nbr_pos = call_stack[-1]
            nbrs = adj[v]
            if nbr_pos < len(nbrs):
                call_stack[-1] = (v, nbr_pos + 1)
                w = nbrs[nbr_pos]
                if index[w] == -1:
                    index[w] = lowlink[w] = next_index
                    next_index += 1
                    tarjan_stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, 0))
                elif on_stack[w]:
                    lowlink[v] = min(lowlink[v], index[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == index[v]:
                    comp: list[int] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == v:
                            break
                    components.append(tuple(sorted(comp)))
    return components


def is_strongly_connected(substrate: Substrate, connectivity: str = "inferred") -> bool:
    """Whether the substrate graph is strongly connected (a complex must be)."""
    return _connectivity.is_strong(_edge_matrix(substrate, connectivity))


def strongly_connected_components(
    substrate: Substrate, connectivity: str = "inferred"
) -> list[tuple[int, ...]]:
    """Strongly connected components as tuples of node indices."""
    return _tarjan_scc(_edge_matrix(substrate, connectivity))


def is_dag(substrate: Substrate, connectivity: str = "inferred") -> bool:
    """Whether the substrate graph is acyclic."""
    matrix = _edge_matrix(substrate, connectivity)
    n = int(matrix.shape[0])
    adj = [tuple(int(j) for j in np.flatnonzero(matrix[i])) for i in range(n)]
    in_deg = [int(d) for d in matrix.sum(axis=0)]
    queue = [i for i in range(n) if in_deg[i] == 0]
    visited = 0
    while queue:
        u = queue.pop()
        visited += 1
        for v in adj[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    return visited == n


def simple_cycles(
    substrate: Substrate, connectivity: str = "inferred"
) -> list[list[int]]:
    """All simple cycles as lists of node indices.

    Requires the ``visualize`` extra (``networkx``).
    """
    return [
        list(cycle)
        for cycle in nx.simple_cycles(_index_digraph(substrate, connectivity))
    ]


def in_degree(substrate: Substrate, connectivity: str = "inferred") -> dict[int, int]:
    """In-degree per node index."""
    matrix = _edge_matrix(substrate, connectivity)
    return {i: int(d) for i, d in enumerate(matrix.sum(axis=0))}


def out_degree(substrate: Substrate, connectivity: str = "inferred") -> dict[int, int]:
    """Out-degree per node index."""
    matrix = _edge_matrix(substrate, connectivity)
    return {i: int(d) for i, d in enumerate(matrix.sum(axis=1))}


def _dbn_factors(
    substrate: Substrate,
) -> Iterator[tuple[str, list[str], np.ndarray]]:
    """Yield ``(child_label, parent_labels, cpd_table)`` per node, index order.

    ``parent_labels`` are the node's TPM-inferred in-neighbours in ascending
    index order. ``cpd_table`` is ``factor(i)`` reduced to its parent axes
    (index ``0`` along every non-parent input axis, exact because the factor is
    constant there), leaving the parent axes in that order followed by the
    child's own distribution axis last.
    """
    ftpm = substrate.factored_tpm
    labels = list(substrate.node_labels)
    n = substrate.size
    cm = np.asarray(ftpm.infer_cm(), dtype=int)
    for i in range(n):
        unit_parents = ftpm.parents(i)
        parents = [a for a in unit_parents if cm[a, i]]
        index = tuple(slice(None) if a in parents else 0 for a in unit_parents)
        table = np.asarray(ftpm.compact_factor(i))[index]
        yield labels[i], [labels[a] for a in parents], table


def substrate_to_dbn_dict(substrate: Substrate) -> dict:
    """Return the substrate's 2-timeslice DBN as a plain dict.

    Keys: ``"variables"`` (label -> alphabet size), ``"edges"`` (inter-slice
    ``(parent, child)`` pairs, implicitly ``t -> t+1``), and ``"cpds"``
    (label -> ``{"parents": [...], "table": ndarray}``). Pure numpy/dict; does
    not import networkx.
    """
    alphabets = substrate.factored_tpm.alphabet_sizes
    labels = list(substrate.node_labels)
    variables = {labels[i]: int(alphabets[i]) for i in range(substrate.size)}
    edges: list[tuple[str, str]] = []
    cpds: dict[str, dict] = {}
    for child, parents, table in _dbn_factors(substrate):
        cpds[child] = {"parents": parents, "table": table}
        edges.extend((parent, child) for parent in parents)
    return {"variables": variables, "edges": edges, "cpds": cpds}


def substrate_to_dbn(substrate: Substrate) -> networkx.DiGraph:
    """Return the substrate's 2-timeslice DBN as a ``networkx.DiGraph``.

    Each node label ``X`` becomes two variables, ``(X, 0)`` at time ``t`` and
    ``(X, 1)`` at ``t+1``. The only edges are inter-slice ``(parent, 0) ->
    (child, 1)`` over the node's inferred parents, so the graph is acyclic even
    when the substrate is cyclic. Each ``(X, 1)`` node carries ``cpd`` (the CPD
    ndarray) and ``parents`` (ordered parent labels); every node carries
    ``time``. Requires the ``visualize`` extra (networkx).
    """
    g = nx.DiGraph()
    for label in substrate.node_labels:
        g.add_node((label, 0), time=0)
        g.add_node((label, 1), time=1)
    for child, parents, table in _dbn_factors(substrate):
        g.nodes[(child, 1)]["cpd"] = table
        g.nodes[(child, 1)]["parents"] = parents
        for parent in parents:
            g.add_edge((parent, 0), (child, 1))
    return g
