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

# Visualize results

Most results have a `plot()` method. It needs the `visualize` extra
({doc}`/getting-started/index`).

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/plotly_html.py
```

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

analysis = pyphi.analyze(substrate, state)
analysis.plot()
```

Each marker is a distinction. It is larger the more φ its relations have, and its color shows
its own φ. Lines connect each mechanism to the smaller ones that it contains. Capital letters
are units that are ON. Move the mouse over a marker to see its values.

## What `plot()` shows

| Result of | What you see |
| --- | --- |
| {func}`pyphi.analyze` | The structure: its distinctions and relations |
| `result.diff(other)` ({doc}`compare-results`) | What changed between two results |
| {func}`pyphi.sweep` ({doc}`sweep`) | A value for each state, system or network |
| {func}`pyphi.analyze_trajectory` ({doc}`dynamics`) | φₛ over time, with the states |
| {func}`pyphi.landscape_section` ({doc}`landscape`) | φₛ as a parameter of the network varies |
| {func}`pyphi.optimize` ({doc}`landscape`) | The networks that were tried, and the best so far |
| {func}`pyphi.phi_posterior` ({doc}`estimate-from-data`) | How uncertain φₛ is, given the data |
| {func}`pyphi.macro.complexes` ({doc}`grain-search`) | Complexes at every grain, and the candidates they exclude |
| {mod}`pyphi.matching` ({doc}`matching`) | Perception and matching of stimuli |
| a {class}`~pyphi.substrate.Substrate` | The probability of each next state |
| a {class}`~pyphi.system.System` | What the minimum partition changes |

## Choose a view of the structure

`view` selects one of five views:

| `view=` | Shows |
| --- | --- |
| `"lattice"` | Which mechanisms specify distinctions, and which contain others (the default) |
| `"hypergraph"` | Causes, effects and the relations among them, in three dimensions |
| `"matrix"` | How strongly each pair of distinctions is related |
| `"spectrum"` | How much φ belongs to relations between two, three or more distinctions |
| `"scatter"` | Which distinctions consist of similar units |

The hypergraph is the view that papers on IIT show. This is the structure of the units A and
B alone. Drag it to rotate it. Brown labels are causes, green labels are effects, and each
diamond is a place where some of them overlap:

```{code-cell} python
system = pyphi.System(substrate, state, subset=("A", "B"))
structure = system.ces()

structure.plot(view="hypergraph", layout="embedding")
```

With `layout="embedding"`, causes and effects that consist of similar units are close
together. The default layout sorts them by size instead. With two units, and sometimes with
more, it puts all points in one plane, and the figure then shows only a gray area.

The hypergraph draws the 1,000 strongest relations, unless you choose another number with
`max_relations`. The other views always take all of them into account. To color one
distinction and its relations and leave the rest gray, plot its fold:
`structure.fold(["B"]).plot(layout="embedding")` ({doc}`query-relations`).

The matrix is easier to read when there are many distinctions:

```{code-cell} python
analysis.plot(view="matrix")
```

{func}`~pyphi.visualize.plot_ces` describes every option.

## Show the network

`plot_system` draws the units and their connections. Units of the system are blue, and
background units gray. Dark units are ON:

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Drawing of a network of three units. A and B are blue and drive each other. C is
      gray. A drives C, C drives B, and each unit is also connected to itself.
---
positions = {"A": (0, 0), "B": (2, 0), "C": (1, 1.5)}

figure, axes = pyphi.visualize.plot_system(system, pos=positions)
```

An arrow from one unit to another means that the next state of the second depends on the
first. Without `pos`, the units are on a circle, in their order.

A plot of the substrate shows how likely each next state is. Each row is a current state and
each column a next state, with the first unit written first:

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Heatmap with one row for each current state of the three units and one column for
      each next state. The color shows the probability of the next state, up to 0.56.
---
figure, axes = substrate.plot(figsize=(5, 5))
```

A plot of the system compares its probabilities with those after the minimum partition. The
difference between the two is what $\varphi_s$ measures:

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Two bar charts, one for causes and one for effects. Both compare the probabilities
      of the system with those after the partition, for each state of A and B. The state
      with A ON and B OFF has the highest bar in both, and the partition lowers it.
---
figure, axes = system.plot()
```

## Change the appearance

A {class}`~pyphi.visualize.Theme` changes the colors, sizes and fonts:

```{code-cell} python
theme = pyphi.visualize.Theme(colorscale="Plasma", text_size=16)
analysis.plot(theme=theme)
```

The figures are ordinary [Plotly](https://plotly.com/python/) or
[Matplotlib](https://matplotlib.org) figures, so you can change anything else with those
libraries.

## Save a figure

Plots of networks and probabilities are Matplotlib figures:

```python
figure, axes = substrate.plot()
figure.savefig("tpm.pdf", bbox_inches="tight")
```

All others are Plotly figures. As a web page they stay interactive:

```python
figure = structure.plot(view="hypergraph", layout="embedding")
figure.write_html("structure.html")
```

For an image, for example in a paper, install the package `kaleido` and use
`figure.write_image("structure.pdf")`
([Plotly's guide](https://plotly.com/python/static-image-export/)).

Part of a hypergraph can lie outside the frame. On the screen you can zoom out. In a saved
figure, move the camera further away first:

```python
figure.update_layout(scene_camera_eye={"x": 1.9, "y": 1.9, "z": 1.9})
```

## Where to go next

- {ref}`plots` in the API reference lists every plotting function.
- {doc}`query-relations` gives the numbers behind these figures.
