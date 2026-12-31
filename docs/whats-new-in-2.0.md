# What is new in PyPhi 2.0

PyPhi 2.0 is a rewrite. It computes IIT 4.0, the current version of the theory, and it
covers parts of IIT that PyPhi 1.x did not. Most names in the API have changed.
{doc}`migration/migration-2.0` shows how to port code from 1.x, and the
[changelog](https://github.com/wmayner/pyphi/blob/main/CHANGELOG.md) has the details. PyPhi
2.0 requires Python 3.13 or later.

## IIT 4.0

PyPhi computes IIT 4.0 (Albantakis et al., 2023) with the current definition of
$\varphi_s$ (Mayner, Marshall & Tononi, 2026). A single function performs the complete
analysis:

```python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))

analysis.phi            # φₛ ≈ 0.0405, system integrated information
analysis.big_phi        # Φ ≈ 1.5627, structure integrated information
analysis.distinctions   # what each mechanism in the system specifies
analysis.explain()      # the result in words
```

The structure includes the relations among its distinctions. PyPhi counts them and sums
their φ without listing them, so even a structure with billions of relations remains
tractable ({doc}`theory/distinctions-and-relations`).

To use an earlier version of the theory, add `formalism="IIT_4_0_2023"` or
`formalism="IIT_3_0"` ({doc}`howto/earlier-versions`).

## More kinds of systems

- **Units with more than two states**, including in combination with binary units
  ({doc}`howto/build-substrate`).
- **Macro units.** A system can consist of groups of units and longer time steps.
  PyPhi can search for the units, the grain, and the boundaries with the highest $\varphi_s$
  (Marshall et al., 2026; {doc}`howto/grain-search`).
- **Small systems in large networks.** A network can have hundreds of units if each has only
  a few inputs ({doc}`howto/large-systems`).
- **Networks from data.** Estimate a network from recorded activity, and see how uncertain
  its $\varphi_s$ is ({doc}`howto/estimate-from-data`).
- **Networks from rules.** Describe units as logic gates, sigmoids, and other rules, instead
  of writing out a matrix ({doc}`reference/mechanisms`).

## More questions

- **Perception and matching.** How a stimulus triggers part of a structure, and how well
  a system matches its environment (Mayner, Juel & Tononi, 2024; {doc}`howto/matching`).
- **Actual causation.** What caused what in a single event. Included in PyPhi 1.x as well,
  it now also supports units with more than two states ({doc}`tutorials/actual-causation`).
- **Upper bounds.** Limits that the $\varphi_s$ and Φ of a system cannot exceed, given its
  number of units (Zaeemzadeh & Tononi, 2024; {ref}`upper-bounds`).

## Larger systems

On one processor core and within a few minutes, PyPhi finds the exact $\varphi_s$ of a system
with about 18 units, the complete structure of one with about 8, and all the complexes in a
network of about 12 ({doc}`theory/computational-complexity`). It scales further when units
are identical and in the same state ({ref}`symmetric-networks`). For example, it finds all
the complexes in a ring of 17 majority gates that are all ON in 15 seconds.

```{image} _static/computing-time-light.svg
:class: only-light
:alt: Two line charts of computing time on a logarithmic scale. For φₛ of 10 units, 2.0.0rc4 would take 3 days and PyPhi 2.0 takes 0.1 seconds. For the Φ-structure of 7 units, it is 3 days and 8 seconds.
```

```{image} _static/computing-time-dark.svg
:class: only-dark
:alt: Two line charts of computing time on a logarithmic scale. For φₛ of 10 units, 2.0.0rc4 would take 3 days and PyPhi 2.0 takes 0.1 seconds. For the Φ-structure of 7 units, it is 3 days and 8 seconds.
```

The chart is for rings in which all units are ON and each is a noisy majority of itself and
its two neighbors, with connections of random strength, on one core of an Intel Xeon Gold
6138. PyPhi 2.0 found $\varphi_s$ of 8 units in 0.1 seconds and the structure of 6 units in 2
seconds. The last release candidate, 2.0.0rc4, took 46 minutes and 1.6 hours. The dots show
three networks for each size, and the open circles are estimates.

{func}`pyphi.estimate_analysis <pyphi.cost.estimate_analysis>` estimates in advance how
long an analysis will take. Beyond these sizes, you can compute a part of the structure, or
search for $\varphi_s$ with a faster method that is not exact ({doc}`howto/large-systems`).

## Results that you can inspect

- **Explain, compare, plot, and export.** Results provide `explain()`, `diff()`, `plot()`,
  and `to_pandas()` ({doc}`howto/read-result`).
- **Ties are reported.** Sometimes two partitions, states, purviews, or overlapping systems
  tie. PyPhi reports when this occurs and how close the runner-up was
  ({doc}`howto/tie-breaking`).
- **Results record how they were computed**, with all settings and versions, and you can
  save them to a file and load them again ({doc}`howto/save-load`).

## Many analyses at once

A sweep computes many states, subsets, or networks and returns a table:

```python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
sweep = pyphi.sweep(substrate, states="all")
sweep.df
```

You can also follow a system through time ({doc}`howto/dynamics`), vary a parameter of a
network or optimize it ({doc}`howto/landscape`), and distribute the work over several cores
({doc}`howto/parallel`) or a cluster ({doc}`howto/campaigns`).

## AI assistants

PyPhi includes a skill, a set of instructions that assistants such as Claude Code and Codex can
read. It shows them how to build networks, analyze them, and explain and visualize the results
with your installed version of PyPhi ({doc}`howto/ai-assistants`).
