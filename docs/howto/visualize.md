---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Visualize results

PyPhi ships plotting helpers for the objects it computes: the cause-effect
structure and its relations, the connectivity and transition probabilities of a
substrate, cause and effect repertoires, a simulated trajectory, and the Ising
building blocks used to generate substrates. This guide walks through each on a
small example system. The helpers need the `visualize` extra (see {doc}`/getting-started/index`).

The cause-effect-structure plots (`plot_ces`, `highlight_phi_fold`) use
[Plotly](https://plotly.com/python/) and are interactive — drag to rotate the
3-D hypergraph, hover for detail. The rest use Matplotlib, and each returns its
figure and axes as a `(fig, ax)` pair. In a notebook, leave the figure as
the last expression in a cell. In a script, assign it to `fig` and call
`fig.show()`.

```{code-cell} python
:tags: [remove-cell]

# Sphinx supplies MathJax. Load Plotly once without a second MathJax runtime.
from itertools import count
from IPython import get_ipython
from IPython.display import HTML, display
from plotly.graph_objects import Figure

plot_ids = count()

def display_plotly(figure):
    index = next(plot_ids)
    display(HTML(figure.to_html(
        full_html=False,
        include_plotlyjs="cdn" if index == 0 else False,
        include_mathjax=False,
        div_id=f"pyphi-plot-{index}",
    )))

formatter = get_ipython().display_formatter.ipython_display_formatter
formatter.for_type(Figure, display_plotly)
```

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
import pyphi
from pyphi import examples, visualize as viz

pyphi.config.progress_bars = False
```

## Plotting a cause-effect structure

`plot_ces` renders the cause-effect structure of a system — its distinctions and
the relations among them. Compute one first:

```{code-cell} python
ces = examples.xor_system().ces()
```

(The XOR system's *system-level* φₛ is 0 — see
{doc}`../theory/intrinsic-information` — but its cause-effect structure is
rich, which is what the plots show.)

`plot_ces` offers five views of the same structure, chosen with `view`. The
**lattice** view is a 2-D Hasse diagram of the distinctions ordered by inclusion;
marker size encodes each distinction's total relation φ ($\Sigma\varphi_r$), color its own φ.

```{code-cell} python
viz.plot_ces(ces, view="lattice")
```

The **hypergraph** view places each distinction's cause and effect purviews as
vertices in 3-D and draws the relation faces among them:

```{code-cell} python
viz.plot_ces(ces, view="hypergraph")
```

The **scatter** view embeds distinctions on a deterministic projection of their
unit composition, sized by relation φ and colored by relational role:

```{code-cell} python
viz.plot_ces(ces, view="scatter")
```

The **matrix** view is a distinction-by-distinction heatmap of shared relation φ,
with each distinction's self-relation strength on the diagonal:

```{code-cell} python
viz.plot_ces(ces, view="matrix")
```

The **spectrum** view summarizes the high-degree structure as a bar panel of
relation count and $\Sigma\varphi_r$ per relation degree:

```{code-cell} python
viz.plot_ces(ces, view="spectrum")
```

## Visualizing analytically-computed relations

For larger structures the relation set is far too big to enumerate, so by
default PyPhi computes relations *analytically* — every aggregate answered in
closed form, nothing materialized (see {doc}`query-relations`). Only the
hypergraph view draws individual relations. Because an analytical relation
set cannot be listed, that view draws the **strongest** relations by
$\varphi_r$, the strongest 1000 unless `max_relations` says otherwise, and its
title says how many of the relations it shows:

```{code-cell} python
analytical_ces = examples.xor_system().ces()

viz.plot_ces(analytical_ces, view="hypergraph", max_relations=8)
```

`max_relations` affects only the relation faces the hypergraph view draws.
The other four views are exact whatever the limit, because they read
closed-form totals over every relation of the structure, not the drawn ones:

- **marker sizes** in the lattice and scatter views are each distinction's
  total relation φ;
- **matrix cells** are the summed $\varphi_r$ of every relation that two
  distinctions share;
- **scatter markers** distinguish a distinction that is related to another
  from one that is not, over all relations;
- **spectrum bars** are the exact count and $\Sigma\varphi_r$ at each degree.

The projection that every view is drawn from shows this directly. Its totals
do not change as the limit tightens:

```{code-cell} python
from pyphi.visualize.projection import project_ces

tight = project_ces(analytical_ces, max_relations=1)
loose = project_ces(analytical_ces, max_relations=99)

same_sizes = [n.sum_phi_relations for n in tight.nodes] == [
    n.sum_phi_relations for n in loose.nodes
]
same_matrix = [list(row) for row in tight.pair_sum_phi] == [
    list(row) for row in loose.pair_sum_phi
]
print("identical marker sizes:", same_sizes)
print("identical matrix cells:", same_matrix)
print("relation faces carried:", len(tight.faces), "and", len(loose.faces))
```

The relation faces are also computed lazily: `CESProjection.faces` and
`CESProjection.edges` are built when a renderer first reads them, so the
lattice, scatter, matrix and spectrum views never pay for selecting and
unfolding the strongest relations.

```{code-cell} python
viz.plot_ces(analytical_ces, view="matrix", max_relations=1)
```

## Plotting a structure you built yourself

A structure you assembled by hand — for instance, distinctions restored from a
checkpoint — plots the same way. Build a `CauseEffectStructure`; the plot path
never reads its `sia`, so `None` is fine, and the only requirement is that the
structure be relation-closed:

```{code-cell} python
from pyphi.models import CauseEffectStructure

rebuilt = CauseEffectStructure(None, ces.distinctions, ces.relations)
viz.plot_ces(rebuilt, view="lattice")
```

## Highlighting a Φ-fold

A Φ-fold is a seed distinction together with every relation incident to it.
`highlight_phi_fold` draws the whole structure dimmed with the fold in full
color, so a distinction's relational neighborhood stands out. Seed a fold with a
mechanism drawn from the structure:

```{code-cell} python
fold = ces.fold([(0, 1)])
viz.highlight_phi_fold(fold)
```

## Substrate connectivity

`plot_system` draws a substrate's connectivity graph, coloring each node by
whether it belongs to the candidate system and by its current state:

```{code-cell} python
system = examples.xor_system()
viz.plot_system(system);
```

`plot_graph` draws the bare directed graph of any connectivity matrix (as a
`networkx` graph), without the system coloring:

```{code-cell} python
import networkx as nx

graph = nx.from_numpy_array(system.cm, create_using=nx.DiGraph)
viz.plot_graph(graph);
```

`plot_tpm` shows the transition probability matrix as a heatmap. Pass it a
substrate (or the substrate's TPM) and it draws the state-by-state matrix,
with rows as current states and columns as next states, labeled in
little-endian order. Units may have any number of states. A 2-D array is
drawn as given:

```{code-cell} python
fig, ax = viz.plot_tpm(examples.xor_substrate())
```

A state-by-state matrix has one cell per pair of states, so `plot_tpm` refuses
a substrate with more than 4,096 states (`max_states`); plot a subset of the
units instead.

## Repertoires

A repertoire is a probability distribution over states. `plot_distribution` draws
one (or several, overlaid) as a bar panel — here the system's cause repertoire
over its past states:

```{code-cell} python
repertoire = system.cause_repertoire(system.unit_indices, system.unit_indices)
fig, ax = viz.plot_distribution(repertoire)
```

`plot_repertoires` compares the intact system's forward repertoire against its
minimum-information-partitioned counterpart, in both directions, from a
system-irreducibility analysis (the result of `pyphi.analyze` is accepted in
its place). The effect panel is a probability distribution over next states.
The cause panel gives the probability of the current state given each
candidate cause state, a likelihood, so its bars need not sum to 1. The
function draws IIT 4.0 results:

```{code-cell} python
sia = system.sia()
fig, axes = viz.plot_repertoires(system, sia)
```

## Trajectories

`plot_dynamics` draws a state raster: time on the x-axis, units on the y-axis,
cell brightness for each unit's state along a trajectory. Simulate one from a
multidimensional state-by-unit TPM (with a seeded generator, so it reproduces):

```{code-cell} python
from pyphi import convert, dynamics

tpm = convert.to_multidimensional(examples.xor_substrate().tpm.to_pandas().values)
trajectory = dynamics.simulate(
    tpm, initial_state=(1, 0, 0), timesteps=20, rng=np.random.default_rng(0)
)
fig, ax = viz.plot_dynamics(np.array(trajectory), unit_labels=list(system.unit_labels))
```

Any array of shape `(timesteps, units)` works, so a recorded or synthetic
trajectory can be drawn the same way.

## Ising building blocks

The `ising` helpers visualize the activation function used by the Ising
substrate generator. `plot` overlays the activation sigmoid with each state's
input energy against its spin-on probability, for a given coupling matrix,
temperature, and field:

```{code-cell} python
weights = np.array([[0.0, 1.0], [1.0, 0.0]])
viz.ising.plot(weights, temperature=1.0, field=0.0);
```

`plot_sigmoid` draws the activation probability curve alone, over a range of
input energies:

```{code-cell} python
viz.ising.plot_sigmoid(np.linspace(-5, 5, 100), temperature=1.0, field=0.0);
```

## Saving a figure

The cause-effect-structure plots (`plot_ces`, `highlight_phi_fold`) are Plotly
figures. Save one as a self-contained HTML file — no network or CDN, opens in any
browser — with inline Plotly.js:

```python
fig = viz.plot_ces(ces, view="hypergraph")
fig.write_html("ces.html", include_plotlyjs="inline")
```

Do not rasterize these to PNG: static image export needs
[kaleido](https://github.com/plotly/Kaleido), which PyPhi does not depend on, and these figures are meant to be rotated and hovered. Keep the
cause-effect-structure plots as HTML.

Every Matplotlib helper (`plot_system`, `plot_graph`, `plot_tpm`,
`plot_distribution`, `plot_repertoires`, `plot_dynamics`, and the Ising helpers
`ising.plot`, `ising.plot_sigmoid` and `ising.plot_inputs`) returns the figure
and its axes (for `plot_repertoires`, an array of two axes). Save the figure as
an image:

```python
fig, ax = viz.plot_tpm(examples.xor_substrate())
fig.savefig("figure.png", dpi=120, bbox_inches="tight")
```
