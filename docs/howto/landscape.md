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

# Vary a network's parameters

$\varphi_s$ depends on the strength of connections, the amount of noise, and every other
parameter of a network. This page shows how to plot $\varphi_s$ against a parameter, how to
test whether a result would change if a parameter were slightly different, and how to search
for the parameters with the highest $\varphi_s$.

## Plot φₛ against a parameter

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/plotly_html.py
```

Write a function that takes the parameter and returns a network. In this example, two
units copy each other. A makes an error with probability `p`, and B with probability 0.25:

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False


def pair(p):
    tpm = [
        # P(A is ON), P(B is ON) in the next step
        [p, 0.25],      # current state (0, 0)
        [p, 0.75],      # (1, 0)
        [1 - p, 0.25],  # (0, 1)
        [1 - p, 0.75],  # (1, 1)
    ]
    return pyphi.Substrate(tpm, unit_labels=("A", "B"))
```

{func}`pyphi.landscape_section` analyzes the network for each value of the parameter:

```{code-cell} python
section = pyphi.landscape_section(pair, (1, 1), np.linspace(0, 0.5, 26))
section.plot()
```

As expected, $\varphi_s$ falls when A becomes less reliable, and it is zero when A is ON or OFF
at random. Only the first point is lower than the next: without any errors in A, the pair has
fewer {doc}`alternatives <../theory/intrinsic-information>`, and they limit $\varphi_s$ there.
At the midpoint, the slope changes. The table shows why:

```{code-cell} python
section.df.loc[
    11:15, ["theta", "phi", "partition", "partition_margin", "binding", "regime"]
].round(3)
```

The minimum partition cuts the less reliable of the two connections. Up to 0.25, this is
the one from A to B. Beyond that, it is the one from B to A.

In other networks, the state may be unreachable for some values of the parameter. Such a value
raises an error unless you pass `on_unreachable="skip"`, which omits it and records it in
`section.skipped`.

### Where φₛ bends and jumps

The calculation makes several choices: which cause state and effect state the system
specifies, which partition is the minimum one, and which of the quantities is the smallest
(`binding`). As long as they all stay the same, $\varphi_s$ changes smoothly. The column
`regime` numbers these smooth intervals, and `section.boundaries` lists where they end.

| What changes at the boundary | What happens to $\varphi_s$ |
| --- | --- |
| Which quantity is the smallest | Its slope changes. |
| The minimum partition | It can jump, because partitions are compared by *normalized* $\varphi$. |
| The specified cause or effect state | It can jump, often to zero. |

## Vary a connection weight

If the units are functions of weighted sums, {func}`pyphi.weight_axes` constructs this function
for you. This is the network of Fig. 1A in the IIT 4.0 paper, as a function of the weight from
A to B, the entry (0, 1):

```{code-cell} python
from pyphi.substrate_generator import ising

weights = np.array([[-0.2, 0.7, 0.2], [0.7, -0.2, 0.0], [0.0, -0.8, 0.2]])
rules = [ising.probability] * 3
figure_1a = pyphi.weight_axes(rules, weights, [(0, 1)], temperature=0.25)

pyphi.landscape_section(figure_1a, (1, 0, 0), np.linspace(0.4, 0.8, 41)).plot()
```

$\varphi_s$ jumps twice. At about 0.45, the minimum partition changes. Just above 0.7, which
is the weight in the paper, the specified cause state changes, and $\varphi_s$ drops to zero.

## Find out how sensitive a result is

{func}`pyphi.perturb` measures local sensitivity directly, without a plot. It computes the slope
of $\varphi_s$ at a point and estimates how far the parameter can move before one of the
choices changes:

```{code-cell} python
at = pyphi.perturb(figure_1a, (1, 0, 0), 0.7)

print("φ_s:", round(at.value, 3), " slope:", round(at.derivative, 2))
for choice, distance in at.switch_distances.items():
    print(f"{choice}: {distance:.4f}")
```

If the weight increased by about 0.002, the network would specify a different cause state. The
distances are extrapolated from analyses very close to this point, so check the result on the
other side:

```{code-cell} python
for weight in (0.700, 0.702):
    sia = pyphi.analyze(figure_1a(weight), (1, 0, 0), compute="sia")
    cause_state = sia.system_state.cause.state
    print(weight, " φ_s:", round(sia.phi, 3), " cause state:", cause_state)
```

## Search for the highest φₛ

{func}`pyphi.optimize` searches a range of values for each of several parameters. Here it
varies the weights from A to B and from B to A:

```{code-cell} python
builder = pyphi.weight_axes(rules, weights, [(0, 1), (1, 0)], temperature=0.25)
best = pyphi.optimize(
    builder,
    state=(1, 0, 0),
    bounds=[(0, 1.5), (0, 1.5)],
    seed=0,
    popsize=8,
    maxiter=10,
)
best
```

The search is stochastic and can miss the global optimum. Run it with several different seeds
before relying on the result. `best.plot()` shows all evaluated candidates, `best.trajectory`
records them in a table, `best.best_substrate` is the best network, and
`best.save("search.json")` saves the full result.

To search for another quantity, set `quantity` to the name of that quantity or to a function of
the analysis. The network with the highest *normalized* $\varphi_s$, for example, can have a
much lower $\varphi_s$ than others.

:::{dropdown} Values below zero and IIT 3.0
**Signed values.** Some partitions can make the specified state *more* probable.
$\varphi_s$ is zero in that case, but `signed_phi` retains the negative value so that you can
see how far below zero a network lies. This is the value that `optimize` maximizes, allowing it
to rank even networks whose $\varphi_s$ is zero. The functions on this page always search for
the partition with the lowest value. {func}`pyphi.analyze` stops at the first partition with a
value of zero or less, so its `signed_phi` can differ unless you set
`shortcircuit_partitions=False`. `partition_margin` compares these values too. It is omitted
when two partitions have negative values, because PyPhi retains only the lowest.

**IIT 3.0.** `optimize` and `perturb` require `quantity="phi"`, because there are no signed
values. `regime` then depends only on the partition of the system, and Φ can still jump within
a regime when the purview of a concept changes.
:::

## Where to go next

- {doc}`tie-breaking` for the margins in the table.
- {doc}`sweep` to vary the state or the system instead of the network.
- {doc}`estimate-from-data` if the parameters are uncertain because they come from data.
