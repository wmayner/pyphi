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

(tpm-conventions)=
# Transition probability and connectivity matrices

A network is described by a transition probability matrix (TPM): the probability of what
each unit does next, for every state that the network can be in. This page defines the
forms that {class}`pyphi.Substrate` accepts, the order of the states, and the connectivity
matrix. To build a network step by step, see {doc}`/howto/build-substrate`.

| Form | Shape for $n$ binary units | Use it for |
| --- | --- | --- |
| {ref}`State-by-unit <state-by-unit-form>` | $2^n \times n$ | Most networks |
| {ref}`Multidimensional <multidimensional-state-by-unit-form>` | $2 \times \dots \times 2 \times n$ | Filling in the probabilities with a loop |
| {ref}`State-by-state <state-by-state-form>` | $2^n \times 2^n$ | A Markov chain over states |
| {ref}`One table for each unit <factored-form>` | | Units with more than two states, and large networks |

(state-by-unit-form)=
## State-by-unit form

There is one row for each current state and one column for each unit. An entry is the
probability that the unit is ON in the next step.

```{code-cell} python
import numpy as np
import pyphi

tpm = np.array([
    [0.1, 0.2],   # current state (0, 0)
    [0.3, 0.4],   # (1, 0)
    [0.5, 0.6],   # (0, 1)
    [0.7, 0.8],   # (1, 1)
])
substrate = pyphi.Substrate(tpm, unit_labels=("A", "B"))
```

To check that you wrote the table in the right order, display it with its labels:

```{code-cell} python
substrate.tpm.to_pandas()
```

(little-endian-convention)=
## Order of the states

The rows go through the states so that **the first unit changes fastest**: (0, 0), (1, 0),
(0, 1), (1, 1). This is the opposite of how binary numbers are usually written, and
mixing up the two orders is the easiest mistake to make. It gives no error, only wrong
results. In a {ref}`table from pandas <tables-from-pandas>`, the order makes no difference,
because PyPhi reads the states from the index.

To convert between a state and its row number (the second argument is the number of units):

```{code-cell} python
from pyphi.convert import le_index2state, state2le_index

state2le_index((1, 0)), le_index2state(2, 2)
```

The order is called *little-endian*, after the order of bytes in some computers: the first
unit is the least significant bit of the row number. The same rule holds for the columns
of a state-by-state matrix, and for units with more than two states.

It applies only to row and column numbers. In a state written as a tuple, the first entry
is always the first unit.

(multidimensional-state-by-unit-form)=
## Multidimensional form

The same numbers, in an array with one axis for the current state of each unit and a last
axis for the units. A state is then an index, so you don't need to think about the order of
rows:

```{code-cell} python
p_on = np.zeros((2, 2, 2))
for a in (0, 1):
    for b in (0, 1):
        p_on[a, b] = [0.1 + 0.2 * a + 0.4 * b, 0.2 + 0.2 * a + 0.4 * b]

np.allclose(np.asarray(pyphi.Substrate(p_on).tpm), tpm)
```

(state-by-state-form)=
## State-by-state form

Entry $(i, j)$ is the probability that the network goes from state $i$ to state $j$, both in
the order above. This form can express something that IIT rules out: units whose next
states depend on each other directly, rather than through the current state. PyPhi rejects
such a matrix with a {class}`~pyphi.exceptions.ConditionallyDependentError`.
{ref}`conditional-independence` explains why, and what to do.

(factored-form)=
## One table for each unit

`marginals` takes one array for each unit, with the probabilities of all of that unit's
states, not only of being ON. The first axes are the current state of each unit in the
network, and the last axis is the unit's next state.

Use this for units with more than two states. Here, P has three states and M has two:

```{code-cell} python
rng = np.random.default_rng(0)
tables = [rng.random((3, 2, 3)), rng.random((3, 2, 2))]
tables = [table / table.sum(axis=-1, keepdims=True) for table in tables]

mixed = pyphi.Substrate(
    marginals=tables, state_space=((0, 1, 2), (0, 1)), unit_labels=("P", "M")
)
mixed.tpm.alphabet_sizes
```

`state_space` gives the states of each unit. In results, a state of such a unit is written
as a subscript: `P₂` is P in state 2. States can also have names, for example
`state_space=(("low", "medium", "high"), ("off", "on"))`. You can then write a state of the
network as `("medium", "off")` or as `(1, 0)`. A number always means the position in the list,
counted from 0.

In a large network, a table over all units is too big. Give each unit a table over its own
inputs with {meth}`Substrate.from_factors <pyphi.substrate.Substrate.from_factors>`
({doc}`/howto/large-systems`).

(extreme-probabilities)=
### Probabilities very close to 0 or 1

The first two forms contain only the probability of being ON, and PyPhi calculates the
probability of being OFF by subtraction. The smaller the result, the fewer of its digits are
correct. If a unit is OFF with a probability of 10⁻⁶, for example, $\varphi$ is reliable to
about 10 decimal places, and PyPhi can miss that two purviews tie. Below about 10⁻¹⁶, the
result is exactly 0, and the event seems impossible. If such rare events matter, give both
probabilities, as `marginals` or as a state-by-state matrix:

```{code-cell} python
tiny = 2.0**-60
table = np.array([[3 * tiny, 1 - 3 * tiny], [tiny, 1 - tiny]])
system = pyphi.System(pyphi.Substrate(marginals=[table]), (0,))
system.cause_repertoire((0,), (0,)).ravel()
```

The unit is OFF, which is three times as likely if it was OFF before. The
{doc}`built-in unit rules </reference/mechanisms>` give PyPhi both probabilities, but a rule
that you write yourself returns only that of being ON.

In the other direction, `np.asarray(substrate.tpm)` and
{func}`~pyphi.convert.state_by_state2state_by_unit` give the probabilities of being ON only.
They raise an error if a probability of being OFF couldn't be recovered from the result to one
part in a million, which can happen below about 10⁻¹⁰.

(cm-conventions)=
## Connectivity matrix

In a connectivity matrix, **rows are the sources and columns are the targets**. Entry
$(i, j)$ is 1 if unit $i$ is an input to unit $j$. This network

```{image} _static/connectivity-matrix-example-network.png
:width: 150px
:alt: Units A, B, C and D, with arrows from A to C, B to A, B to C, C to B, C to D, and D to itself.
```

has this matrix:

```{code-cell} python
cm = np.array([
    # to: A, B, C, D
    [0, 0, 1, 0],  # from A
    [1, 0, 1, 0],  # from B
    [0, 1, 0, 1],  # from C
    [0, 0, 0, 1],  # from D
])
```

The connectivity matrix is optional, and
{ref}`the results are the same without it <substrate-connections>`, because PyPhi finds the
connections in the probabilities. A connection that has no effect does no harm. If you leave
out a connection that does have one, PyPhi raises an error.

## Converting between forms

{mod}`pyphi.convert` has functions for all of these conversions.
{meth}`substrate.joint_tpm() <pyphi.substrate.Substrate.joint_tpm>` gives the probabilities
of all states of all units as one array.
