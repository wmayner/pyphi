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

# Simulate and analyze dynamics

Integrated information is defined for a system in a single state. To see how it
varies as a network evolves, simulate the network or take a recording of it, and
analyze each state it visits.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/plotly_html.py
```

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
```

## Simulate a trajectory

Specify the starting state, the number of states to return, and a seed:

```{code-cell} python
states = substrate.simulate((0, 1, 1), timesteps=40, seed=0)
states[:5]
```

Each step is drawn from the network's transition probabilities, so a different
seed gives a different trajectory.

## Analyze every state along the way

{func}`pyphi.analyze_trajectory` computes each distinct state once and restores
the results to trajectory order:

```{code-cell} python
trajectory = pyphi.analyze_trajectory(substrate, states)
trajectory
```

```{code-cell} python
trajectory.df[["time", "state", "phi"]].head()
```

```{code-cell} python
trajectory.plot()
```

The strip below the curve shows the state of each unit. In some of the states
the network visits, $\varphi_s$ of the three units is positive, whereas in
others it is zero. This is not a measure of activity: $\varphi_s$ depends on
what the system *could* do from its current state, and a network that stays in
the same state keeps the same value.

By default only $\varphi_s$ is computed. Pass `compute=None` for the full
structure of each state, and `subset=` to follow one system instead of the whole
network. The full result for each state is in `trajectory.unique_results`.

A recording works in the same way, as a list of states. A recorded state that is
impossible under the model raises an error; `on_unreachable="skip"` retains its
row with missing values.

## Hold units fixed

`clamp=` holds units fixed in a specified state for the entire run:

```{code-cell} python
substrate.simulate((0, 1, 1), timesteps=5, seed=0, clamp={"C": 0})
```

For a stimulus that changes over time, pass a list with one mapping per step. An
empty mapping leaves every unit free:

```{code-cell} python
stimulus = [{"C": 1}, {"C": 1}, {}, {}, {"C": 0}]
substrate.simulate((0, 1, 1), seed=0, clamp=stimulus)
```

Clamping changes which states the network visits, not the substrate being
analyzed. To analyze a network in which a unit is permanently fixed, modify the
substrate as described in {doc}`compare-results`.

## Summarize the dynamics

{func}`~pyphi.dynamics.mean_dynamics` averages many runs from every possible
starting state. Each row is a time step, and each column is the fraction of runs in
which that unit is ON:

```{code-cell} python
from pyphi import dynamics

dynamics.mean_dynamics(substrate, repetitions=200, timesteps=5, seed=0).round(2)
```

{func}`~pyphi.dynamics.settle` follows the *most probable* transition at each step
until the state stops changing, and raises
{class}`~pyphi.exceptions.NonConvergenceError` if it enters a cycle instead. It is
useful for logic-gate networks:

```{code-cell} python
gates = pyphi.examples.basic_substrate()
dynamics.settle(gates, (0, 1, 0), clamp={"C": 0})
```

## Where to go next

- {doc}`sweep` analyzes every possible state rather than only those that occur.
- {doc}`estimate-from-data` works in the reverse direction, estimating a substrate from a recording.
- {doc}`matching` examines how a system's structure relates to a sequence of stimuli.
