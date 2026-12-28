# Building a substrate

How to turn a description of some units into a PyPhi substrate.

| You have | Tool | In Python |
| --- | --- | --- |
| A rule for each unit | `build_substrate` | `pyphi.Substrate(tpm, unit_labels=...)` |
| Connection weights and a named rule | `generate_substrate` | `pyphi.substrate_generator.build_substrate` |
| Many units with few inputs each | `build_sparse_substrate` | `pyphi.Substrate.from_factors` |
| A network from the literature | `list_examples`, `load_example` | `pyphi.examples` |
| Recordings of the network | none | `pyphi.estimate_substrate` |

## The transition probability matrix

It says, for every current state of the network, how probable it is that each unit is **ON**
at the next step. It has a row for each state and a column for each unit. The state of the
**first** unit changes fastest, so with three units the rows are:

    (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)

Rows in the opposite order are the most common mistake, and PyPhi can't notice it.

In Python, write a function for the rules and call it for every state. `all_states` gives them
in the right order:

```python
import numpy as np
import pyphi

def probability_on(state):
    a, b, c = state
    return [
        0.9 if b or c else 0.1,   # A turns ON if B or C is ON
        0.9 if a and c else 0.1,  # B turns ON if A and C are ON
        0.9 if a != b else 0.1,   # C turns ON if A and B differ
    ]

tpm = np.array([probability_on(state) for state in pyphi.utils.all_states(3)])
substrate = pyphi.Substrate(tpm, unit_labels=("A", "B", "C"))
```

## Give the units some noise

A network of perfect logic gates, with probabilities of 0 and 1 only, always has φₛ = 0 in
the current version of IIT, because it has only one possible next state. If the user
describes such gates, tell them, and suggest probabilities such as 0.9 and 0.1. Keep the
gates perfect only to reproduce a result from an earlier version of IIT.

`generate_substrate` adds the noise with `params={"floor": 0.1, "ceiling": 0.9}` for the rules
`"or_gate"`, `"and_gate"`, `"xor"`, `"copy"` and `"majority"`. The rules `"or"`, `"and"` and
`"parity"` have no such setting.

## What the matrix has to be

- **Interventional.** It says what a unit does when the network is *put* into a state. It
  comes from the rules that the units follow, not from how often states occurred in a
  recording.
- **Conditionally independent.** The next state of a unit depends only on the current state of
  the network, and not on the next state of another unit. PyPhi rejects a matrix for which
  this doesn't hold. If two units do affect each other within a step, use a shorter
  step, or add the unit that affects both.

## Connections

PyPhi finds the connections in the probabilities, so you can leave the connectivity matrix
out. If you know it, it serves as a check (`cm[i][j]` is 1 if unit i is an input to unit j). A
matrix that omits a connection which the probabilities depend on raises a `ValueError` naming
the missing connections. Extra connections are harmless.

## Units with more than two states

Pass `alphabet=[k_A, k_B, ...]`, and the matrix as an array of shape
`(*alphabet, n_units, max_alphabet)`. Entry `[s_A, s_B, ..., i, k]` is the probability that
unit i is in state k at the next step, given the current state `(s_A, s_B, ...)`. If a unit has
fewer states than the maximum, the rest of its entries are 0. For two units with three and two
states, the shape is `(3, 2, 2, 3)`.

## Check it

`describe_substrate` shows the units, the connections and the matrix. Look at a state for which
you know what should happen, and ask the user whether it is right. Ask them, too, what one step
of time stands for and which state the network is in, because every result depends on that
state.
