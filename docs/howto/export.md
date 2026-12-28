---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Export results

To use networks and results in other programs, convert them to tables or graphs:

| To export | Call | You get |
| --- | --- | --- |
| The distinctions of a structure | `analysis.ces.to_pandas()` | A table with one row per distinction |
| The relations of a structure | `analysis.relations.materialize().to_pandas()` | A table with one row per relation |
| The main values of an analysis | `analysis.to_pandas()` | A table with one row |
| A {doc}`sweep <sweep>` or trajectory | `result.to_pandas()` | A table with one row per system |
| The transition probabilities | `substrate.tpm.to_pandas()`, `.to_xarray()` | A table, or an array with named axes |
| The connections | `substrate.to_networkx()`, `.to_graphml(path)`, `.to_adjacency()` | A graph, a file, or a table |
| The network as a dynamic Bayesian network | `substrate.to_dbn()`, `.to_dbn_dict()` | A graph, or a dictionary |

Graphs need the `visualize` extra, and arrays with named axes need the `xarray` extra
({doc}`/platforms`).

```{code-cell} python
:tags: [remove-cell]

import pyphi

pyphi.config.progress_bars = False
```

## Tables

```{code-cell} python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))

table = analysis.ces.to_pandas()
table
```

This is an ordinary pandas table. For a spreadsheet or for R, write it to a file with
`table.to_csv("distinctions.csv")`. In this file, states and sets of units are text, such as
`"(0, 1, 1)"`. If you read it with Python again, turn them back into tuples, for example with
`pandas.read_csv(path, converters={"mechanism": ast.literal_eval})`.

### Transition probabilities

The table has one row for each state of the network. The columns give the probability that each
unit is ON in the next step:

```{code-cell} python
substrate.tpm.to_pandas()
```

If a unit has more than two states, each row gives one probability instead: that of one state
of one unit.

`to_xarray` returns the same probabilities as an array from which you can select by state. This
gives the probabilities that A is OFF and ON after the state (0, 1, 1):

```{code-cell} python
array = substrate.tpm.to_xarray()
array["A"].sel(A_now=0, B_now=1, C_now=1).values
```

The axis for the next state of A is called `A_next`.

## Graphs

```{code-cell} python
graph = substrate.to_networkx()
list(graph.edges)
```

For Gephi, Cytoscape and similar programs, write the graph to a file with
`substrate.to_graphml("network.graphml")`.

The graph has a connection wherever one unit changes the probabilities of another. To export the
connectivity matrix that you gave to {class}`~pyphi.substrate.Substrate` instead, pass
`"declared"`, as in `substrate.to_networkx("declared")`.

### Dynamic Bayesian network

In this form, each unit at time $t + 1$ has a table of probabilities given its inputs at time
$t$:

```{code-cell} python
network = substrate.to_dbn_dict()
network["cpds"]["A"]
```

The last axis of `table` is the unit's own next state, and the others are its inputs.
`network["edges"]` lists the connections.

`substrate.to_dbn()` returns a NetworkX graph in which every unit appears twice: `("A", 0)` is A
at time $t$, and `("A", 1)` is A at time $t + 1$. This graph has no cycles, even if the network
does.

## Where to go next

- {doc}`save-load`: save results so that PyPhi can load them again.
- {doc}`sweep`: one table for many states and systems.
- {doc}`visualize`: draw a structure or a network.
