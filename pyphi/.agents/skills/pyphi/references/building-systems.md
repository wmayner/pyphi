# Building a substrate

How to construct a PyPhi substrate from unit rules or data.

| You have | Use |
| --- | --- |
| A rule for each unit | `pyphi.Substrate(tpm, unit_labels=...)` |
| Connection weights and a named rule | `pyphi.substrate_generator.build_substrate` |
| Many units with few inputs each | `pyphi.Substrate.from_factors` |
| A network from the literature | `pyphi.examples` |
| Recordings of the network | `pyphi.estimate_substrate` |

## The transition probability matrix

The transition probability matrix (TPM) specifies, for every current state of the network, the
probability that each unit is **ON** at the next time step. It has one row per state and one
column per unit. States follow little-endian ordering: the **first** unit changes fastest, so for
three units the rows are:

    (0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1), (0,1,1), (1,1,1)

Rows in the opposite order are the most common mistake, and PyPhi cannot detect it.

Write a function implementing the unit rules and evaluate it for every state. `all_states` yields
states in little-endian order:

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

## Adding noise to deterministic gates

A network of deterministic logic gates (with probabilities of 0 and 1 only) always has φₛ = 0 in
the 2026 version of IIT 4.0 because each state has only one possible next state. If the user
specifies deterministic gates, inform them of this and suggest noisy probabilities such as 0.9
and 0.1. Keep gates deterministic only when reproducing a result from an earlier version of IIT.

`generate_substrate` adds noise with `params={"floor": 0.1, "ceiling": 0.9}` for all built-in
logic gates, such as `"or"`, `"and"`, `"xor"`, `"copy"`, and `"majority"`.

## Matrix requirements

- **Interventional.** The matrix specifies how each unit behaves when the network is *set* into a
  given state. It reflects the causal rules of the units, not observational state frequencies from
  a recording.
- **Conditionally independent.** The next state of a unit must depend only on the current state of
  the network, not on the simultaneous next state of another unit. PyPhi rejects any matrix that
  violates this condition. If two units influence each other within a single time step, shorten
  the time step or include the common cause.

## Connections

PyPhi infers connections from the transition probabilities, so the connectivity matrix is
optional. When provided, it serves as a consistency check (`cm[i][j]` is 1 if unit i is an input
to unit j). A connectivity matrix that omits a connection on which the probabilities depend
raises a `ValueError` naming the missing connections. Extra connections are harmless.

## Multi-state units

Pass `alphabet=[k_A, k_B, ...]` and provide the TPM as an array of shape
`(*alphabet, n_units, max_alphabet)`. Entry `[s_A, s_B, ..., i, k]` gives the probability that
unit i is in state k at the next step, given the current state `(s_A, s_B, ...)`. If a unit has
fewer states than the maximum, set its remaining entries to 0. For two units with three and two
states, the shape is `(3, 2, 2, 3)`.

## Verification

`describe_substrate` displays the units, the connections, and the matrix. Inspect a state whose
expected transition is known and confirm it with the user. Also confirm what one time step
represents and which current state should be analyzed, because every IIT result depends on that
state.
