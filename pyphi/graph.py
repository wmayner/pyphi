# graph.py
"""The connections of a substrate, as a graph.

In the graph each unit is a node and each connection is an edge. Some functions convert
the graph to other formats: a `NetworkX <https://networkx.org>`_ graph, a GraphML file
or a pandas table. Others answer questions about it, such as whether it is strongly
connected. :func:`substrate_to_dbn` also exports the transition probabilities, as a
dynamic Bayesian network.

By default the edges are the connections that the TPM implies: there is an edge from
unit ``i`` to unit ``j`` if the probabilities of unit ``j``'s next state depend on the
state of unit ``i``. With ``connectivity="declared"`` they are the connections in the
substrate's connectivity matrix, which can also contain connections without any effect.
A substrate that is created without a connectivity matrix has one with every possible
connection.

The functions that convert to or from NetworkX, :func:`to_graphml` and
:func:`simple_cycles` need NetworkX, which ``pip install "pyphi[visualize]"`` installs.
:class:`~pyphi.substrate.Substrate` has methods for the conversions, such as
:meth:`~pyphi.substrate.Substrate.to_networkx`.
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
    """Return the chosen connectivity matrix as an array of integers.

    ``"inferred"`` is the matrix that the TPM implies and ``"declared"`` is the
    substrate's own.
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
    """Return the connections of a substrate as a graph with unit indices as nodes."""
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
    """Return the connections of a substrate as a NetworkX graph.

    :meth:`Substrate.to_networkx <pyphi.substrate.Substrate.to_networkx>` calls this
    function.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use: those that the TPM implies, which is the default, or
        those in the substrate's connectivity matrix.

    Returns
    -------
    networkx.DiGraph
        A directed graph with the unit labels as nodes.

    Raises
    ------
    ValueError
        If ``connectivity`` has another value.
    """
    g = _index_digraph(substrate, connectivity)
    nx.relabel_nodes(
        g,
        dict(zip(range(substrate.size), substrate.unit_labels, strict=False)),
        copy=False,
    )
    return g


def substrate_from_networkx(
    graph: networkx.DiGraph,
    tpm,
    *,
    unit_labels=None,
) -> Substrate:
    """Create a substrate from a NetworkX graph of its connections and a TPM.

    :meth:`Substrate.from_networkx <pyphi.substrate.Substrate.from_networkx>` calls this
    function.

    Parameters
    ----------
    graph : networkx.DiGraph
        The connections, with one node for each unit. The attributes of the edges are
        ignored, so an edge with ``weight`` 0 is a connection too.
    tpm : array_like or FactoredTPM
        The TPM, in any form that :class:`~pyphi.substrate.Substrate` accepts.
    unit_labels : sequence, optional
        The nodes of the graph, in the order of the TPM's units. By default this is the
        order in which the graph lists them.

    Returns
    -------
    Substrate
        The substrate. Its unit labels are the graph's nodes, as strings.

    Raises
    ------
    ValueError
        If the graph and the TPM have different numbers of units, or if the graph lacks a
        connection that the TPM implies.
    """
    from pyphi.core.tpm.factored import FactoredTPM
    from pyphi.substrate import Substrate

    nodes = list(unit_labels) if unit_labels is not None else list(graph.nodes())
    n = len(nodes)
    # Build the FactoredTPM once to determine the TPM's true unit count
    # across all accepted forms (state-by-unit, multidimensional, explicit-
    # alphabet joint, or FactoredTPM) without constructing a throwaway Substrate.
    ftpm = (
        tpm
        if isinstance(tpm, FactoredTPM)
        else FactoredTPM.from_joint(Substrate._coerce_joint_array(tpm))
    )
    n_units = ftpm.n_units
    if n != n_units:
        raise ValueError(
            f"graph has {n} node(s) but the TPM implies {n_units} unit(s); "
            "node count and TPM unit count must match"
        )
    # ``weight=None`` reads the adjacency: every edge contributes 1 whatever its
    # ``weight`` attribute (parallel edges of a multigraph add up, hence ``!= 0``).
    cm = (nx.to_numpy_array(graph, nodelist=nodes, weight=None) != 0).astype(int)
    return Substrate(ftpm, cm=cm, unit_labels=[str(node) for node in nodes])


def system_to_networkx(
    system: System, connectivity: str = "inferred"
) -> networkx.DiGraph:
    """Return the connections of a system's substrate as a NetworkX graph with states.

    :meth:`System.to_networkx <pyphi.system.System.to_networkx>` calls this function.

    Parameters
    ----------
    system : System
        The system.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    networkx.DiGraph
        The graph of the whole substrate. Each node has the attribute ``state``, the
        unit's current state, and ``in_system``, which is ``False`` for a background
        unit.
    """
    g = substrate_to_networkx(system.substrate, connectivity)
    in_system = set(system.unit_indices)
    for index, label in enumerate(system.substrate.unit_labels):
        g.nodes[label]["state"] = int(system.state[index])
        g.nodes[label]["in_system"] = index in in_system
    return g


def to_graphml(
    substrate: Substrate,
    path: str | os.PathLike[str],
    connectivity: str = "inferred",
) -> None:
    """Write the connections of a substrate to a GraphML file.

    GraphML is an XML format for graphs that many other programs can read.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    path : str or os.PathLike
        The file to write.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.
    """
    nx.write_graphml(substrate_to_networkx(substrate, connectivity), os.fspath(path))


def to_adjacency(
    substrate: Substrate, connectivity: str = "inferred"
) -> pandas.DataFrame:
    """Return the connections of a substrate as a table with unit labels.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    pandas.DataFrame
        The connectivity matrix. The entry in row ``A`` and column ``B`` is 1 if there is
        a connection from unit ``A`` to unit ``B``, and 0 if not.
    """
    import pandas as pd

    labels = pd.Index(list(substrate.unit_labels))
    return pd.DataFrame(
        _edge_matrix(substrate, connectivity), index=labels, columns=labels
    )


def _tarjan_scc(matrix: np.ndarray) -> list[tuple[int, ...]]:
    """Return the strongly connected components of a graph, by Tarjan's algorithm."""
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
    """Return whether every unit of a substrate can affect every other unit.

    The effect can be through other units.

    Only then can the whole substrate be a complex, because φₛ is 0 for a system that is
    not strongly connected (Albantakis et al. 2023).

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    bool
        Whether there is a path of connections from every unit to every other unit.
    """
    return _connectivity.is_strong(_edge_matrix(substrate, connectivity))


def strongly_connected_components(
    substrate: Substrate, connectivity: str = "inferred"
) -> list[tuple[int, ...]]:
    """Return the largest groups of units that can all affect each other.

    Within a group there is a path of connections from every unit to every other. A unit
    that shares no cycle with another unit is a group of its own.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    list of tuple of int
        The unit indices of each group. A group comes after all groups that it has
        connections to.
    """
    return _tarjan_scc(_edge_matrix(substrate, connectivity))


def is_dag(substrate: Substrate, connectivity: str = "inferred") -> bool:
    """Return whether a substrate has no cycles, so that no unit can affect itself.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    bool
        ``True`` if no path of connections leads from a unit back to itself. A
        connection from a unit to itself is such a path.
    """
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
    """Return every cycle of connections that contains no unit twice.

    There can be exponentially many.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    list of list of int
        The unit indices of each cycle, in the order of its connections.
    """
    return [
        list(cycle)
        for cycle in nx.simple_cycles(_index_digraph(substrate, connectivity))
    ]


def in_degree(substrate: Substrate, connectivity: str = "inferred") -> dict[int, int]:
    """Return the number of connections that each unit receives.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    dict of int to int
        The number for each unit index. A unit's connection to itself counts.
    """
    matrix = _edge_matrix(substrate, connectivity)
    return {i: int(d) for i, d in enumerate(matrix.sum(axis=0))}


def out_degree(substrate: Substrate, connectivity: str = "inferred") -> dict[int, int]:
    """Return the number of connections that each unit sends.

    Parameters
    ----------
    substrate : Substrate
        The substrate.
    connectivity : {"inferred", "declared"}, optional
        Which connections to use, as for :func:`substrate_to_networkx`.

    Returns
    -------
    dict of int to int
        The number for each unit index. A unit's connection to itself counts.
    """
    matrix = _edge_matrix(substrate, connectivity)
    return {i: int(d) for i, d in enumerate(matrix.sum(axis=1))}


def _dbn_factors(
    substrate: Substrate,
) -> Iterator[tuple[str, list[str], np.ndarray]]:
    """Yield each unit's label, its inputs' labels, and its transition probabilities.

    The inputs are those that the TPM implies, in index order. The table has one axis for
    the state of each input, in that order, and a last axis for the unit's next state.
    """
    ftpm = substrate.factored_tpm
    labels = list(substrate.unit_labels)
    n = substrate.size
    cm = np.asarray(ftpm.infer_cm(), dtype=int)
    for i in range(n):
        unit_parents = ftpm.parents(i)
        parents = [a for a in unit_parents if cm[a, i]]
        index = tuple(slice(None) if a in parents else 0 for a in unit_parents)
        table = np.asarray(ftpm.compact_factor(i))[index]
        yield labels[i], [labels[a] for a in parents], table


def substrate_to_dbn_dict(substrate: Substrate) -> dict:
    """Return a substrate's dynamics as a dynamic Bayesian network, in a dictionary.

    The network has variables for every unit at two times, ``t`` and ``t + 1``. A unit at
    ``t + 1`` depends only on its inputs at ``t``. This function does not need NetworkX.
    :meth:`Substrate.to_dbn_dict <pyphi.substrate.Substrate.to_dbn_dict>` calls it.

    Parameters
    ----------
    substrate : Substrate
        The substrate. The inputs of a unit are those that the TPM implies.

    Returns
    -------
    dict
        ``"variables"`` gives the number of states of each unit, by label. ``"edges"`` is
        a list of pairs of labels, an input at ``t`` and a unit that it affects at
        ``t + 1``. ``"cpds"`` gives each unit's conditional probability distribution, by
        label, as a dictionary: ``"parents"`` lists the labels of its inputs, and
        ``"table"`` is an array with one axis for the state of each input, in that order,
        and a last axis for the unit's own state at ``t + 1``.
    """
    alphabets = substrate.factored_tpm.alphabet_sizes
    labels = list(substrate.unit_labels)
    variables = {labels[i]: int(alphabets[i]) for i in range(substrate.size)}
    edges: list[tuple[str, str]] = []
    cpds: dict[str, dict] = {}
    for child, parents, table in _dbn_factors(substrate):
        cpds[child] = {"parents": parents, "table": table}
        edges.extend((parent, child) for parent in parents)
    return {"variables": variables, "edges": edges, "cpds": cpds}


def substrate_to_dbn(substrate: Substrate) -> networkx.DiGraph:
    """Return a substrate's dynamics as a dynamic Bayesian network, in a NetworkX graph.

    The graph has two nodes for every unit, one for each of the times ``t`` and
    ``t + 1``. It therefore has no cycles, even if the substrate does.
    :meth:`Substrate.to_dbn <pyphi.substrate.Substrate.to_dbn>` calls this function.

    Parameters
    ----------
    substrate : Substrate
        The substrate. The inputs of a unit are those that the TPM implies.

    Returns
    -------
    networkx.DiGraph
        The unit with label ``X`` has a node ``(X, 0)`` for time ``t`` and a node
        ``(X, 1)`` for time ``t + 1``, each with this number as the attribute ``time``.
        There is an edge to ``(X, 1)`` from the node ``(Y, 0)`` of each input ``Y``. The
        nodes for ``t + 1`` also have the attributes ``parents`` and ``cpd``, which are
        ``"parents"`` and ``"table"`` in :func:`substrate_to_dbn_dict`.
    """
    g = nx.DiGraph()
    for label in substrate.unit_labels:
        g.add_node((label, 0), time=0)
        g.add_node((label, 1), time=1)
    for child, parents, table in _dbn_factors(substrate):
        g.nodes[(child, 1)]["cpd"] = table
        g.nodes[(child, 1)]["parents"] = parents
        for parent in parents:
            g.add_edge((parent, 0), (child, 1))
    return g
