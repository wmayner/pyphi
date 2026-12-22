# Building a substrate

How to turn a description of some units into a valid PyPhi substrate.

## The transition probability matrix

A substrate is defined by its **transition probability matrix** (TPM). The
usual input is **state-by-unit** form: one row per current system state, one
column per unit, each entry giving the probability that unit turns **on** at the
next step given that current state.

For `n` binary units there are 2ⁿ rows. States are ordered **little-endian**:
the first unit is the least-significant bit. So for 3 units the rows are, in
order, the states `(0,0,0), (1,0,0), (0,1,0), (1,1,0), (0,0,1), (1,0,1),
(0,1,1), (1,1,1)` — the *first* coordinate flips fastest. Getting this order wrong is
the most common mistake; write the rows out explicitly and check a couple.

## Requirements PyPhi enforces

- **Interventional.** The TPM must describe what happens when the units are
  *perturbed* into each state (the do-operator), not correlations observed in a
  time series. Build it from each unit's input–output function.
- **Conditional independence.** Each unit's next state must depend only on the
  previous state of the system, not on what the other units do at the same
  step. PyPhi rejects a TPM that violates this (it signals a hidden common
  cause). If your units are genuinely coupled within a step, introduce the
  shared variable explicitly as another unit.

## Worked pattern: logic gates

Suppose three binary units A, B, C where each turns on according to a gate over
the others' previous states — say A = OR(B, C), B = COPY(C), C = XOR(A, B). For
each of the 8 current states, compute each gate's output; that gives a
deterministic row (probabilities 0 or 1). Deterministic TPMs always satisfy
conditional independence.

Then build it:

```python
build_substrate(tpm=[[...], ...], unit_labels=["A", "B", "C"])
```

Without `unit_labels`, the units are labeled `u0`, `u1`, `u2`, ….

Pass a **connectivity matrix** only if you are sure of the wiring
(`cm[i][j] = 1` means unit i is an input to unit j). Extra connections are
harmless; a matrix that omits a connection the TPM implies raises a
`ValueError` naming the missing connections. Omitting the matrix is always
correct, just slower.

## Multi-valued units

For units with more than two states, pass `alphabet=[k_A, k_B, ...]` and give
the TPM as a joint array of shape `(*alphabet, n_units, max_alphabet)`. (A
state-by-unit table gives each unit's probability of being on, so it describes
only binary units.) Entry `[s_A, s_B, ..., i, k]` is the
probability that unit i is in state k at the next step, given the current
state `(s_A, s_B, ...)`. A unit with fewer than `max_alphabet` states has zeros
past its own states. For two units with three and two states, the array has
shape `(3, 2, 2, 3)`.

Remember that more states does not necessarily raise Φ, and that a binary
approximation of a multi-valued system generally does not preserve its causal
structure.

## Sparse and generated substrates

For sparse substrates (especially above ~12 units, where a dense 2ⁿ table is
impractical), build directly from local per-unit factors with
`build_sparse_substrate(factors, parents, unit_labels=...)` (Python:
`pyphi.Substrate.from_factors`). For named architectures (Ising, sigmoid,
majority, logic gates, Naka-Rushton, Gaussian), use
`generate_substrate(unit_functions, weights, unit_labels=..., params=...)`
(Python: `pyphi.substrate_generator.build_substrate`), which automatically
builds a sparse `FactoredTPM` when `weights` is sparse.

## Check your work

After building, call `describe_substrate(handle)` to confirm the unit count,
labels, and connectivity, then `analyze(handle, state)` on a state of interest.
If a small deterministic system gives a surprising result, suspect a tie from a
symmetry in the TPM (see the gotchas reference).

## Or start from an example

`list_examples()` shows the standard networks from the literature;
`load_example(name)` loads one. Building on a known example is often faster than
authoring a TPM from scratch.
