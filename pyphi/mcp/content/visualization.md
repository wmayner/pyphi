# Plotting results

The `plot` tool draws a result or a network and saves the figure to a temporary folder, which is
deleted when the server stops. To make a figure that the user keeps, or to change how it looks,
write Python. Both need the `visualize` extra.

## In Python

Most results have a `plot()` method:

```python
analysis = pyphi.analyze(substrate, state)
figure = analysis.plot()                    # the structure
figure.write_html("structure.html")         # interactive, opens in any browser
```

| Object | What `plot()` shows |
| --- | --- |
| Result of `analyze`, or `analysis.ces` | The distinctions and relations |
| `a.diff(b)` | What changed between two results |
| `ces.fold(["B"])` | The distinctions of these mechanisms with their relations in color, the rest in gray. Use `layout="embedding"`. |
| Result of `sweep`, `analyze_trajectory`, `landscape_section`, `optimize`, `phi_posterior` | A value for each state, moment, parameter or data set |
| `pyphi.macro.complexes(...)` | Complexes at every grain. Don't use it to compare groupings of the same units: candidates that differ only in their grain are drawn as one. |
| A substrate | The probability of each next state |
| A system | What the minimum partition changes |

A result with φₛ alone (`compute="sia"`), a single distinction and a list of complexes from
`substrate.complexes` have no `plot()`. `pyphi.visualize.plot_system(system)` draws the units and
their connections.

Substrates, systems and `plot_system` give Matplotlib figures:
`figure, axes = substrate.plot()`, then `figure.savefig("tpm.pdf")`. All others are Plotly
figures. For an image of those, install `kaleido` and call
`figure.write_image("structure.pdf")`. In a notebook, a figure is shown if it is the last line of
a cell.

## Views of a structure

`analysis.plot(view=...)` and the tool's `view` argument select one of five. In Python, the
function behind them is `pyphi.visualize.plot_ces`.

| View | Shows | Use it for |
| --- | --- | --- |
| `"lattice"`, the default | Which mechanisms specify distinctions, and which contain others. A larger marker has relations with more φ. The color is the φ of the distinction. | A first look |
| `"hypergraph"` | Causes, effects and relations in three dimensions, as in papers on IIT | Small structures |
| `"matrix"` | How strongly each pair of distinctions is related | Many distinctions |
| `"spectrum"` | How much φ belongs to relations between two, three or more distinctions | Many relations |
| `"scatter"` | Which distinctions consist of similar units | Comparing distinctions |

- **An empty hypergraph.** For a system of two units, and sometimes for others, the default
  layout puts all points in one plane, and the figure shows only a gray area. In Python, use
  `analysis.plot(view="hypergraph", layout="embedding")`. The tool has no such option.
- **How many relations are drawn.**
  `max_relations` limits only the relations the `"hypergraph"` view draws. By default these are
  the 1,000 with the most φ, and the title says how many there are. The other views always
  include all relations. This works with the default setting `relation_computation="ANALYTICAL"`,
  in which relations are summed without being listed, so don't change it to `"CONCRETE"` for a
  plot.

## Explain what you drew

Say which quantity the size and the color show, and give the numbers from the result along with
the figure. If you look at the image yourself, check the values with `inspect` before you
describe them.

The guide with examples of every figure is
<https://pyphi.readthedocs.io/en/latest/howto/visualize.html>.
