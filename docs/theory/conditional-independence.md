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

(conditional-independence)=

# Conditional independence

The units of a substrate must be **conditionally independent**: once the current state
of the whole substrate is given, each unit's next state is independent of the others'
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Eq. 2).

$$ p(\bar{u} \mid u) = \prod_{i=1}^{n} p(\bar{u}_i \mid u) $$

If you give PyPhi one probability per unit and state, as in a state-by-unit matrix,
this is true by construction. It can fail only for a **state-by-state** matrix, which
gives the probability of each joint next state and can therefore describe units that
change together.

## Why IIT requires it

A substrate is meant to be a complete causal model. It contains everything that
influences its units, and units influence each other only from one step to the next,
never within a step. If two units still changed together after their whole past was
fixed, something else would have to be coordinating them: another variable omitted
from the model ([Albantakis et al., 2019](https://doi.org/10.3390/e21050459)).

The calculation relies on it too. A {doc}`partition <system-integration>` cuts individual
connections, by replacing one unit's inputs with noise. That is possible only if each unit
has transition probabilities of its own.

## What PyPhi does

PyPhi checks every state-by-state matrix and rejects one that is not conditionally
independent. For example, take two units that remain unchanged when they agree, and
that either both keep or both flip their states, with equal probability, when they
disagree:

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

tpm = pyphi.examples.cond_depend_tpm()
tpm
```

```{code-cell} python
from textwrap import fill

try:
    pyphi.Substrate(tpm)
except pyphi.exceptions.ConditionallyDependentError as error:
    print(fill(str(error), 85))
```

## What to do about it

**Add the missing variable.** If something coordinates the units, make it a unit of the
substrate. {func}`~pyphi.examples.cond_independ_tpm` does this for the example: a
third unit decides whether the first two flip, and the resulting substrate is
accepted.

**Use a finer time step.** Units that influence each other quickly can look
simultaneous when the step is long. With a sufficiently short step, each influence takes at
least one step.

**Drop the dependence.** If the correlation is an artifact, for example of estimating
the matrix from limited data, convert it to state-by-unit form. This keeps each unit's own
probabilities and discards the correlation:

```{code-cell} python
from pyphi import convert

state_by_unit = convert.state_by_state2state_by_unit(tpm)
pyphi.Substrate(state_by_unit).tpm
```

Do this deliberately, because it changes the model. When the two units disagree, they now
flip independently of each other, so they can reach states that they could not before. The
second and third row of the state-by-state matrix show it:

```{code-cell} python
convert.state_by_unit2state_by_state(state_by_unit)
```

**Allow for rounding.** A matrix is also rejected if its entries were rounded, for example for
a table in a paper, because they are then no longer exactly the products of the units' own
probabilities. The error message reports how large the differences are. If they are small,
lower `precision` accordingly:

```{code-cell} python
import numpy as np

p_on = np.random.default_rng(0).uniform(0.1, 0.9, (8, 3))
rounded = convert.state_by_unit2state_by_state(p_on).round(6)
rounded /= rounded.sum(axis=1, keepdims=True)

with pyphi.config.override(precision=4):
    substrate = pyphi.Substrate(rounded)
    sia = substrate.sia((1, 0, 0))
```

PyPhi then disregards influences between units that are smaller than this difference.
`precision` also determines when two values of $\varphi$ count as equal, so keep it for the
analysis: $\varphi$ cannot be known more precisely than the probabilities. If only three or
four decimals are left, use the state-by-unit form, as above.

Deterministic networks are always conditionally independent, so this issue does not arise for
them.
