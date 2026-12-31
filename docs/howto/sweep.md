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

# Analyze many states or systems

{func}`pyphi.sweep` repeats an analysis for many states, systems, or networks, and collects the
results in a single table.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/plotly_html.py
```

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
```

## Every state of a network

```{code-cell} python
states = pyphi.sweep(substrate, states="all")
states.df[["state", "phi"]].round(4)
```

The column `phi` is $\varphi_s$. It depends on the state: in four of the eight states, this
network does not exist as one whole. `plot` shows the same numbers:

```{code-cell} python
states.plot()
```

`states` can also be a single state or a list of states, such as the rows of an array.

## Every system in a network

`subsets="all"` analyzes every combination of units:

```{code-cell} python
systems = pyphi.sweep(substrate, states=(0, 1, 1), subsets="all")
systems.df[["subset", "phi"]].sort_values("phi", ascending=False).round(4)
```

The system with the largest $\varphi_s$, C on its own, is a complex. A system that shares a
unit with it cannot be one, even if it has the second-largest value.
{meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>` applies this rule for you.

To specify the systems manually, pass a list such as `subsets=[("A", "B"), ("B", "C")]`.

## Several networks

Pass the networks as a dictionary. Its keys become the labels in the `substrate` column and
may also be numbers, such as parameter values. Here, the same pair of units is evaluated at
three noise levels:

```{code-cell} python
from pyphi.substrate_generator import build_substrate

weights = np.array([[0.2, 0.9], [0.7, 0.2]])
determinism = {"noisy": 1.0, "medium": 2.0, "reliable": 4.0}
networks = {
    name: build_substrate("sigmoid", weights, determinism=value)
    for name, value in determinism.items()
}

comparison = pyphi.sweep(networks, states="all")
table = comparison.df.pivot(index="state", columns="substrate", values="phi")
table[["noisy", "medium", "reliable"]].round(3)
```

With very little noise, $\varphi_s$ becomes small, because each state leaves hardly any
alternatives ({doc}`/theory/intrinsic-information`).

To vary a parameter in small steps, see {doc}`landscape`. To compare versions of IIT, use
`formalisms=["IIT_4_0_2023", "IIT_4_0_2026"]`, which adds the version to the table in the same
way.

## Choose what to compute

By default, a sweep computes only $\varphi_s$, because each row costs as much as a separate
analysis. `compute` changes this:

| `compute` | The table contains |
| --- | --- |
| `"sia"` | $\varphi_s$, the minimum partition, the specified states, and {doc}`how close the result was <tie-breaking>` to being different |
| `"distinctions"` | The number of distinctions and the sum of their $\varphi$ |
| `None` | Everything: $\varphi_s$, Φ, the number of distinctions, and the sums over distinctions and relations |
| A function | What the function returns for each system |

```{code-cell} python
full = pyphi.sweep(substrate, states="all", compute=None)
full.df[["state", "phi", "big_phi", "n_distinctions", "sum_phi_r"]].round(3)
```

The complete result behind each row is `full[0]`, `full[1]`, and so on. Here, each one is an
`Analysis`, as returned by {func}`pyphi.analyze`.

A custom function receives a {class}`~pyphi.system.System`. If it returns a number, that
number appears in the `value` column. If it returns a dictionary, each key becomes a column.
This function returns the $\varphi$ of the distinction specified by A and B together:

```{code-cell} python
def phi_of_ab(system):
    return system.distinction(("A", "B")).phi


result = pyphi.sweep(substrate, states="all", compute=phi_of_ab)
result.df[["state", "value"]].round(3)
```

They specify a distinction only when one is ON and the other is OFF.

{class}`~pyphi.SweepResult` describes all columns. The minimum partition, the specified states,
and their margins appear only in tables created with `compute="sia"`.

## States that cannot occur

In a network without noise, some states have no possible cause, so they cannot be analyzed.
With `"all"`, PyPhi omits them and records them in `skipped`:

```{code-cell} python
pyphi.sweep(pyphi.examples.basic_substrate(), states="all").skipped
```

If you pass the states explicitly, an unreachable state raises an error unless you set
`on_unreachable="skip"`. The check runs before any computation begins.

## Long sweeps

- `parallel=True` divides the rows among the cores ({doc}`parallel`).
- With `pyphi.config.disk_cache_results = True`, completed rows are preserved if you stop
  and restart ({doc}`cache`).
- {doc}`campaigns` distributes a sweep across the machines of a cluster.
- `pyphi.save(states, "states.json")` saves the table along with the complete results
  ({doc}`save-load`).

## Where to go next

- {doc}`dynamics` analyzes the states a network visits over time.
- {doc}`compare-results` shows in detail what differs between two rows.
- {doc}`landscape` varies a parameter of the network and searches for the largest $\varphi$.
