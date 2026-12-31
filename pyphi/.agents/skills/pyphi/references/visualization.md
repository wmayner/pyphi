# Plotting results

Most result objects provide a `plot()` method, which requires the `visualize` extra.

```python
analysis = pyphi.analyze(substrate, state)
figure = analysis.plot()                    # the structure
figure.write_html("structure.html")         # interactive, opens in any browser
```

| Object | What `plot()` shows |
| --- | --- |
| Result of `analyze` or `analysis.ces` | Distinctions and relations |
| `a.diff(b)` | Changes between two results |
| `ces.fold(["B"])` | Distinctions of the selected mechanisms and their relations in color, with the rest in gray |
| Result of `sweep`, `analyze_trajectory`, `landscape_section`, `optimize`, or `phi_posterior` | Values across states, time steps, parameters, or datasets |
| `pyphi.macro.complexes(...)` | One bar per candidate system, labeled by its unit groupings and mappings, with complexes highlighted in color |
| A substrate | Next-state transition probabilities |
| A system | Effect of the minimum partition |

Results containing φₛ alone (`compute="sia"`), individual distinctions, and lists of complexes
returned by `substrate.complexes` do not have a `plot()` method.
`pyphi.visualize.plot_system(system)` draws the system's units and connections.

Substrates, systems, and `plot_system` return Matplotlib figures
(`figure, axes = substrate.plot()`, saved via `figure.savefig("tpm.pdf")`). All other `plot()`
methods return Plotly figures; to export static images from Plotly, install `kaleido` and call
`figure.write_image("structure.pdf")`. In a notebook, a figure renders automatically when placed
on the last line of a cell.

## Views of a structure

`analysis.plot(view=...)` selects one of five views (implemented by `pyphi.visualize.plot_ces`).

| View | Shows | Use it for |
| --- | --- | --- |
| `"lattice"` (default) | Which mechanisms specify distinctions and their inclusion hierarchy. Marker size reflects total relation φ; color reflects distinction φ. | Initial overview |
| `"hypergraph"` | Causes, effects, and relations in three dimensions, as in IIT papers | Small structures |
| `"matrix"` | Pairwise relation strength between distinctions | Many distinctions |
| `"spectrum"` | Total φ contributed by relations of order two, three, or higher | Many relations |
| `"scatter"` | Similarity of unit composition across distinctions | Comparing distinctions |

`max_relations` limits only the relations the `"hypergraph"` view draws (by default, the 1,000
highest-φ relations, with the total count shown in the title). The other views always include all
relations. All views work with the default setting `relation_computation="ANALYTICAL"`, which sums
relations without enumerating them; do not switch to `"CONCRETE"` for plotting.

## Explaining a figure

State which quantities are mapped to marker size and color, and report the numerical values from
the result alongside the figure. If you inspect the rendered image yourself, verify the underlying
numerical values in the result object before describing them.

For examples of every view, see <https://pyphi.readthedocs.io/en/latest/howto/visualize.html>.
