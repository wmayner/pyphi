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

# Build a substrate

A {class}`~pyphi.substrate.Substrate` is the network that PyPhi analyzes: a set of units,
and the probability of what each unit does next, for every state that the network can be in.
How to build one depends on what you know about your network:

| What you have | How to use it |
| --- | --- |
| A rule for each unit | {ref}`Write a function <substrate-from-function>`, or name {ref}`logic gates <substrate-from-gates>` |
| Connection weights | {ref}`Use sigmoid units <substrate-from-weights>` |
| A transition probability matrix | {ref}`Give it to PyPhi <substrate-from-tpm>` |
| Recordings of the network | {doc}`Estimate the probabilities <estimate-from-data>` |
| The name of a network from a paper | {doc}`Load the example </reference/examples>` |

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

(substrate-from-function)=
## Write a function

Write a function that takes the current state and returns, for each unit, the probability
that it will be ON. Then call it for every state of the network.
`pyphi.utils.all_states` gives the states in the order that PyPhi expects:

```{code-cell} python
def probability_on(state):
    a, b, c = state
    return [
        0.9 if b or c else 0.1,   # A turns ON if B or C is ON
        0.9 if a and c else 0.1,  # B turns ON if A and C are ON
        0.9 if a != b else 0.1,   # C turns ON if A and B differ
    ]


tpm = np.array([probability_on(state) for state in pyphi.utils.all_states(3)])
substrate = pyphi.Substrate(tpm, unit_labels=("A", "B", "C"))
substrate
```

The probabilities are 0.9 and 0.1 rather than 1 and 0 because a network without any noise
always has {ref}`φₛ = 0 <zero-system-phi>`. If you leave out `unit_labels`, the units are
called `u0`, `u1` and so on.

(substrate-connections)=
### Say which units are connected

You don't have to: PyPhi finds the connections in the probabilities. But if you know them,
you can use them to check your table. Give them as a matrix, with a 1 in row *i* and column
*j* if unit *i* is an input to unit *j*:

```{code-cell} python
cm = np.array([
    # to A, B, C
    [0, 1, 1],  # from A
    [1, 0, 1],  # from B
    [1, 1, 0],  # from C
])
substrate = pyphi.Substrate(tpm, cm=cm, unit_labels=("A", "B", "C"))
```

If the probabilities depend on a connection that the matrix leaves out, PyPhi raises an
error that says which one.

:::{dropdown} Can the connectivity matrix change a result?
No, as long as it includes every connection that has an effect. PyPhi computes everything
from the probabilities, which already show which connections these are.

To ignore a connection that does have an effect, set
`pyphi.config.validate_connectivity = False`. PyPhi then averages over the states of the
missing input.
:::

(substrate-from-gates)=
## Combine logic gates

{func}`~pyphi.substrate_generator.create_substrate` takes a description of each unit: the
name of its rule, the numbers of its inputs, and parameters. `floor` and `ceiling` are the
lowest and highest probability, so they add noise to a gate:

```{code-cell} python
from pyphi.substrate_generator import create_substrate

noise = {"floor": 0.1, "ceiling": 0.9}
gates = create_substrate(
    [
        {"mechanism": "or", "inputs": (1, 2), "params": noise},
        {"mechanism": "and", "inputs": (0, 2), "params": noise},
        {"mechanism": "xor", "inputs": (0, 1), "params": noise},
    ],
    unit_labels=("A", "B", "C"),
)
np.allclose(gates.tpm, substrate.tpm)
```

This is the same network as above. {doc}`/reference/mechanisms` lists all the rules.

(substrate-from-weights)=
## Start from connection weights

{func}`~pyphi.substrate_generator.build_substrate` applies one rule to all units, given a
matrix of weights. The weight from unit *i* to unit *j* is in row *i* and column *j*, and 0
means that there is no connection. The units in most networks of the IIT 4.0 papers are
sigmoid units:

```{code-cell} python
from pyphi.substrate_generator import build_substrate

weights = np.array([
    # to A, B, C
    [0.0, 0.7, 0.2],  # from A
    [0.7, 0.0, 0.2],  # from B
    [0.0, 0.2, 0.7],  # from C
])
sigmoids = build_substrate(
    "sigmoid", weights, determinism=3.0, unit_labels=("A", "B", "C")
)
sigmoids
```

The probability that unit $j$ turns ON is

$$ \frac{1}{1 + e^{-k \sum_i w_{ij} x_i}}, $$

where $w_{ij}$ is the weight from unit $i$ and $x_i$ is 1 if that unit is ON and −1 if it is
OFF. If your model counts an OFF unit as 0, add `ising=False`. $k$ is `determinism`, which is
5 unless you give it. The larger it is, the less noise there is. Check both against your
model, because they can change which units form a complex. {doc}`/reference/mechanisms` has
the remaining parameters and all the other rules.

You can also use a function of your own as the rule. It gets the number of the unit, the
weights and the current state, and returns the probability of being ON:

```{code-cell} python
def fraction_of_inputs(unit, weights, state):
    """Return the weighted fraction of the unit's inputs that are ON."""
    return weights[:, unit] @ state / weights[:, unit].sum()


fractions = build_substrate(fraction_of_inputs, weights)
```

(substrate-from-tpm)=
## Use a matrix that you already have

If you have a transition probability matrix with one row for each current state and one
column for each unit, give it to `pyphi.Substrate` as above. Matrices with one column for
each *next state* work too.

**Check the order of the rows first.** In PyPhi, the first unit changes fastest: (0, 0, 0),
(1, 0, 0), (0, 1, 0) and so on. Many other programs use the opposite order, and PyPhi can't
notice the difference in an array. If the last unit changes fastest in your matrix, sort the
rows:

```{code-cell} python
other_order = list(pyphi.utils.all_states(3, big_endian=True))
their_matrix = np.array([probability_on(state) for state in other_order])

rows = [other_order.index(state) for state in pyphi.utils.all_states(3)]
np.allclose(their_matrix[rows], tpm)
```

{doc}`/conventions` defines every form that PyPhi accepts, including the one for
{ref}`units with more than two states <factored-form>`.

(tables-from-pandas)=
### Tables from pandas

PyPhi reads a pandas table by its names, so the order of its rows and columns makes no
difference. The index has one level for each unit, which contains the states 0 and 1. The
levels and the columns are named after the units.

You get such a table if you put a network into random states, write down what it does next,
and take the average for each state. Here are 10,000 simulated trials:

```{code-cell} python
import pandas as pd

rng = np.random.default_rng(0)
before = rng.integers(0, 2, size=(10_000, 3))
after = rng.random(before.shape) < [probability_on(state) for state in before]

before = pd.DataFrame(before, columns=["A", "B", "C"])
after = pd.DataFrame(after, columns=["A", "B", "C"])
table = after.groupby([before.A, before.B, before.C]).mean()
table
```

pandas has sorted the states, so the last unit changes fastest. In the substrate, they are in
PyPhi's order:

```{code-cell} python
pyphi.Substrate(table).tpm.to_pandas()
```

If a state is missing from the table, or if its names don't agree with each other or with
`unit_labels`, PyPhi raises an error. To find out how certain such estimates are, see
{doc}`estimate-from-data`.

## Check what you built

Pick a state for which you know what should happen, and look it up. When only A is ON, B
should stay OFF and C should turn ON:

```{code-cell} python
substrate.tpm.to_pandas().loc[(1, 0, 0)]
```

PyPhi itself checks that the numbers are probabilities, that the connections agree with
them, and that the units don't affect each other within a time step
({doc}`/theory/conditional-independence`). {doc}`/reference/errors` explains the messages.

## Large networks

A table over all states of 20 units has a million rows. If each unit has only a few inputs,
give PyPhi one small table for each unit instead, over the states of its inputs.
{doc}`large-systems` shows how.

## Where to go next

- {doc}`estimate-cost`, before you analyze more than a few units.
- {doc}`read-result` explains what an analysis gives you.
- {doc}`dynamics` simulates the network that you built.
- {doc}`/theory/substrate-and-system` explains what the matrix means in IIT.
