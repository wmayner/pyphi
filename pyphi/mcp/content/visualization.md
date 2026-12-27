# Plotting a Φ-structure and other figures

Use the `visualize` extra with the same PyPhi version and source as the
project. For a preview install, use `pyphi[visualize]` before the `@` in the
[installation command](https://pyphi.readthedocs.io/en/latest/getting-started/index.html).
The `plot` tool exposes the common helpers in `pyphi.visualize`. For
anything past its presets — a specific view, an analytically-computed structure,
or a structure you assembled yourself — drive `pyphi.visualize.plot_ces`
directly in Python. This is the reference for doing that without guessing.

## Getting a plottable cause-effect structure

`plot_ces` draws a **cause-effect structure** (Φ-structure): the distinctions a
system specifies and the relations among them. The normal way to get one:

```python
import pyphi
from pyphi import visualize as viz

analysis = pyphi.analyze(substrate, state)   # or: pyphi.analyze(substrate, state, compute="ces")
viz.plot_ces(analysis.ces, view="lattice")
```

`analysis.ces` is a `CauseEffectStructure`. `system.ces()` returns the same
thing. `plot_ces` also takes the analysis itself and draws its structure.

## The five views

`plot_ces(ces, view=...)` offers five views of one structure:

- `"lattice"` (default) — 2-D Hasse diagram of the distinctions ordered by
  inclusion; marker size is total relation φ, color is own φ.
- `"hypergraph"` — the interactive **3-D** view: cause/effect purviews as
  vertices, relation faces among them.
- `"scatter"` — distinctions on a deterministic embedding of their unit
  composition.
- `"matrix"` — distinction-by-distinction heatmap of shared relation φ.
- `"spectrum"` — bar panel of relation count and Σφ_r per relation degree.

`"barycentric"` is **not** a view — it is the default value of the separate
`layout=` argument (within-level ordering). Passing `view="barycentric"` fails.

Through the `plot` tool: `plot(result_ref, kind="ces", view="hypergraph")`.

## Concrete vs analytical relations, and `max_relations`

A common mistake is to believe `plot_ces` requires concrete (enumerable)
relations. It does not. The rule:

- The default `relation_computation` is `"ANALYTICAL"`: `ces.relations` is a
  closed-form summary that cannot be listed. `plot_ces(ces)` works with no
  extra arguments. The `"hypergraph"` view, the one view that draws
  individual relations, draws the strongest 1000 by φ_r (via
  `relations.strongest(k)`); pass `max_relations=N` to choose the limit.
- Under `relation_computation="CONCRETE"` the relation set is enumerable and
  the `"hypergraph"` view draws every relation unless `max_relations` limits
  it.

```python
ces = system.ces()
viz.plot_ces(ces, view="hypergraph")                    # draws the strongest 1000 relations
viz.plot_ces(ces, view="hypergraph", max_relations=8)    # draws only the strongest 8
```

`max_relations` limits only the relations the `"hypergraph"` view draws, and
that view's title says how many of the relations it shows. The other four
views are exact whatever the limit: marker sizes, the `"matrix"` cells, the
`"scatter"` markers and the `"spectrum"` bars read closed-form totals over
every relation, not the drawn ones. Through the tool:
`plot(result_ref, kind="ces", view="hypergraph", max_relations=8)`.

## Plotting a structure you built yourself

A structure you assembled by hand — for example distinctions restored from a
checkpoint — plots the same way. Construct a `CauseEffectStructure`; `sia` is not
read on the plot path, so `None` is fine:

```python
from pyphi.models import CauseEffectStructure

ces = CauseEffectStructure(None, distinctions, relations)
viz.plot_ces(ces, view="lattice")
```

The only requirement is that the structure be **relation-closed** — a `PhiFold`
(a single distinction's relational neighborhood) is not, and raises `TypeError`;
use `highlight_phi_fold` for that. The `plot` tool cannot reach a hand-built
object (it plots results from `analyze`), so this case is Python-only.

## Plotting workflow, statistical, and comparison results

Every major PyPhi 2.0 result type exposes a `.plot(**kwargs)` convenience method
backed by a Theme-aware Plotly renderer in `pyphi.visualize`:

- `LandscapeSection.plot()` / `plot_landscape(section, y="phi", show_boundaries=True, show_margins=False)` — 1-D φₛ / signed φₛ curves with regime-boundary lines, tied-point markers, and optional selection-margin panels.
- `OptimizationResult.plot()` / `plot_optimization(result)` — running best-so-far trajectory with population evaluations and unreachable markers.
- `PhiPosterior.plot()` / `plot_phi_posterior(posterior, threshold=None)` — mixture distribution separating the φₛ = 0 point mass from positive draws, with conditional quantiles and maximal-complex identity frequencies.
- `CoverageReport.plot()` / `plot_coverage(coverage)` and `SubstratePosterior.plot(kind="coverage" | "edge_probability", ...)` — state observation counts and edge-probability heatmaps.
- `SweepResult.plot()` / `plot_sweep(result)` — automatic bar, line, or 2-axis heatmap view across varying sweep axes (also reachable through the MCP `plot` tool with `kind="sweep"` on collected campaign sweeps).
- `TrajectoryAnalysis.plot()` / `plot_trajectory(trajectory)` — analyzed quantity over time aligned with a unit-by-time state raster.
- `ComplexesResult.plot()` / `plot_complexes(result)` — accepted complexes alongside excluded candidates and certified-ceiling gated bounds.
- `ResultDiff.plot()` / `plot_diff(diff)` — diverging bar chart of element-level numeric changes (`b − a`).
- `MatchingResult.plot()` / `ExactMatchingResult.plot()` / `plot_matching(result)` — per-trial or expected world vs. noise differentiation and optional window-length gap curve.
- `Perception.plot()` / `plot_perception(perception)` and `Differentiation.plot()` / `plot_differentiation(diff)` — per-distinction triggered perception vs. raw φ_d, and per-stimulus richness vs. pooled D_p and D.

Backend dependencies are loaded lazily per renderer: pure projection helpers
(`project_ces`, `Theme`, `HypergraphGeometry`, `state_by_state`) require no
plotting packages, Plotly renderers require only `plotly`, and Matplotlib
helpers require only `matplotlib` (plus `networkx` or `seaborn` where used).

## Saving and viewing a figure

`plot_ces`, `highlight_phi_fold`, and the result-plot helpers above return
**Plotly** figures. Save one as a self-contained HTML file — no network or CDN,
opens in any browser — with inline Plotly.js:

```python
fig = viz.plot_ces(analysis.ces, view="hypergraph")
fig.write_html("ces.html", include_plotlyjs="inline")
```

**Do not try to export these to PNG.** Static image export needs `kaleido`,
which PyPhi does not depend on (and current kaleido versions require a separate
Chrome download), and a still frame of a figure meant to be rotated and hovered
is misleading. Keep Plotly figures as HTML. In a notebook, `fig.show()` displays
them inline. The static helpers (`plot_system`, `plot_graph`, `plot_tpm`,
`plot_distribution`, `plot_repertoires`, `plot_dynamics`, the Ising helpers) use
Matplotlib and accept an optional `theme=Theme(...)` argument. Each returns its
figure and axes, `fig, ax = viz.plot_tpm(...)`, and the figure saves the usual
way, `fig.savefig("figure.png")`. `plot_tpm(substrate)` draws a substrate's
state-by-state matrix, with units of any number of states, and refuses a
state space of more than 4,096 states unless `max_states` says otherwise.

## The full surface

This covers the cause-effect-structure plots. For the complete walkthrough of
every helper on a worked example — connectivity, repertoires, trajectories, the
Ising building blocks, and Φ-fold highlighting — see the "Visualize results"
how-to at https://pyphi.readthedocs.io/en/latest/howto/visualize.html (markdown
source: `_sources/howto/visualize.md.txt` under the site root), or read the
docstrings directly (`help(pyphi.visualize.plot_ces)`).
