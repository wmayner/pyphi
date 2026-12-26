---
jupytext:
  formats: md:myst,ipynb
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Actual causation

{download}`Download this page as a Jupyter notebook <actual-causation.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/actual-causation.ipynb)

This tutorial follows a single observed transition from its cause and effect
repertoires to individual causal links, the complete account and the causal
nexus. Actual causation asks which occurrences in this transition caused
which others. The paper that defines the formalism is

> Albantakis L, Marshall W, Hoel E, Tononi G (2019). What Caused What? A
> Quantitative Account of Actual Causation Using Dynamical Causal Networks.
> *Entropy*, 21 (5), 459. <https://doi.org/10.3390/e21050459>

The tools are in {mod}`pyphi.actual`. We turn off progress bars to keep the
output readable.

```{code-cell} python
:tags: [remove-cell, skip-execution]

import sys
from importlib.util import find_spec

if sys.version_info < (3, 13):
    raise RuntimeError("Select a Python 3.13 or newer kernel before running this notebook.")

if find_spec("pyphi") is None:
    %pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"

import pyphi

if not hasattr(pyphi, "Unit"):
    raise RuntimeError("This notebook needs the PyPhi 2.0 preview. Use a fresh kernel with the installation above.")
```

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

from pyphi import actual, Direction
```

PyPhi uses the 2019 actual causation formalism by default.

## The example network

We work through the basic OR-AND network from Figure 1 of the paper. It is a
two-unit substrate with an `OR` gate (unit `0`) and an `AND` gate (unit `1`).
Each receives input from both units.

```{code-cell} python
substrate = pyphi.examples.actual_causation_substrate()
substrate
```

The transition probability matrix gives the probability that each unit
turns on for each current state of the system.

```{code-cell} python
substrate.tpm
```

We use the names `OR` and `AND` for the two unit indices.

```{code-cell} python
OR, AND = 0, 1
```

## The transition of interest

We observe the whole substrate at time $t-1$ and again at time $t$, with `OR`
on and `AND` off in both observations.

```{code-cell} python
X = Y = (OR, AND)
X_state = Y_state = (1, 0)
```

A {class}`~pyphi.actual.Transition` takes the substrate, both observed
states and two sets of units. The cause set belongs to $t-1$ and the effect
set to $t$. Supply the state of the entire substrate at each time, even
when analyzing a subset. By default, units outside the cause set are fixed at
their observed values at $t-1$.

The *realization* requirement rules out an impossible observation. If an
effect unit has zero probability of taking its observed value given the
before-state, construction raises
{class}`~pyphi.exceptions.TransitionUnreachableError`.

```{code-cell} python
transition = actual.Transition(substrate, X_state, Y_state, X, Y)
transition
```

## Cause and effect repertoires

Cause and effect repertoires can be read off the transition. For example, the
right side of Figure 2A shows how the occurrence $\{OR = 1\}$ at $t-1$
constrains the probability distribution over the purview $\{OR, AND\}$ at $t$.

```{code-cell} python
transition.effect_repertoire((OR,), (OR, AND))
```

Similarly, the right side of Figure 2B shows how the occurrence $\{OR, AND = 10\}$ at $t$
constrains the purview $\{OR\}$ at $t-1$.

```{code-cell} python
transition.cause_repertoire((OR, AND), (OR,))
```

```{note}
In all {class}`~pyphi.actual.Transition` methods the constraining occurrence is
passed as the `mechanism` argument and the constrained occurrence is the
`purview` argument, mirroring the terminology used elsewhere in PyPhi.
```

## Cause and effect ratios

Cause and effect ratios measure how much an occurrence raises or lowers
the probability of an observed purview state. The units are bits. In
Figure 5A, fixing $OR = 1$ at $t-1$ raises the probability that $OR = 1$
at $t$ from $3/4$ to $1$. The effect ratio is $\log_2(4/3)$.

```{code-cell} python
round(transition.effect_ratio((OR,), (OR,)), 6)
```

The same occurrence makes the observed $AND = 0$ less likely. Its
probability falls from $3/4$ to $1/2$, giving a negative effect ratio
of $\log_2(2/3)$.

```{code-cell} python
round(transition.effect_ratio((OR,), (AND,)), 6)
```

Looking back in time, $OR = 1$ at $t$ raises the probability of the
observed pair $(OR, AND) = (1, 0)$ at $t-1$ from $1/4$ to $1/3$.
The cause ratio in Figure 5B is also $\log_2(4/3)$.

```{code-cell} python
round(transition.cause_ratio((OR,), (OR, AND)), 6)
```

## Finding the minimum information partition

To find the irreducible cause or effect ratio $\alpha$ of a particular pair of
occurrences (Figure 5C), use {meth}`~pyphi.actual.Transition.find_mip`. Consider
the candidate effect link $\{OR, AND\} \rightarrow \{OR, AND\}$.

```{code-cell} python
link = transition.find_mip(Direction.EFFECT, (OR, AND), (OR, AND))
```

The returned analysis describes the minimum information partition.
This candidate is reducible because its $\alpha$ is zero.

```{code-cell} python
round(link.alpha, 6)
```

Inspect `partition` to see which cut makes this link reducible.

```{code-cell} python
link.partition
```

The candidate *cause* link $\{OR, AND\} \leftarrow \{OR, AND\}$ (Figure 5D)
is irreducible and has positive $\alpha$.

```{code-cell} python
cause_link = transition.find_mip(Direction.CAUSE, (OR, AND), (OR, AND))
round(cause_link.alpha, 6)
```

To find the maximally irreducible link for an occurrence, use
{meth}`~pyphi.actual.Transition.find_actual_cause` or
{meth}`~pyphi.actual.Transition.find_actual_effect`.

```{code-cell} python
transition.find_actual_cause((OR, AND))
```

## Accounts

{func}`~pyphi.actual.account` collects the irreducible cause and effect
links of this transition.

```{code-cell} python
account = actual.account(transition)
account
```

Figure 6 shows the same five links. Each direction and mechanism contributes
at most one link to the account, even when several purviews tie. The
`extended_purview` attribute lists those alternatives.

```{code-cell} python
len(account)
```

The `mechanisms` and `purviews` filters accept groups of labels or indices.
Each bare label or index in a filter denotes one singleton. For example,
`["OR", "AND"]` asks for two singletons and `[("OR", "AND")]` asks for one
pair. The same `purviews` filter works for a single link. Omitting a filter
searches all eligible candidates. An empty filter selects none.

```{code-cell} python
singletons = ["OR", "AND"]
restricted = actual.account(transition, mechanisms=singletons, purviews=singletons)
effect = transition.find_actual_effect(("OR",), purviews=singletons)
assert effect == restricted[Direction.EFFECT, ("OR",)]
len(restricted)
```

## Irreducible accounts

{func}`~pyphi.actual.sia` evaluates how much of the account's total
strength is lost when the transition is partitioned. The minimum loss
over eligible cuts gives the system irreducibility $\mathcal{A}$.

```{code-cell} python
sia = actual.sia(transition)
round(sia.alpha, 6)
```

The complete account loses $\log_2(9/8) \approx 0.169925$ bits under its
minimum partition. Figure A1B shows the four remaining first-order links.
The second-order cause link has disappeared.

```{code-cell} python
sia.partitioned_account
```

The `partition` attribute gives the selected cut. The `partition_ties`
attribute includes every minimum, even when the score is zero.

```{code-cell} python
sia.partition
```

## The causal nexus

The analysis so far fixed one transition of interest. To search over all
possible transitions between the observed states and keep the irreducible ones,
use {func}`~pyphi.actual.nexus`. Each result is a system irreducibility analysis
whose cause and effect units identify the transition it describes.

```{code-cell} python
labels = substrate.unit_labels
for candidate in actual.nexus(substrate, X_state, Y_state):
    cause = ",".join(labels[i] for i in candidate.cause_indices)
    effect = ",".join(labels[i] for i in candidate.effect_indices)
    print(f"[{cause}] -> [{effect}]   big_alpha = {round(candidate.alpha, 6)}")
```

{func}`~pyphi.actual.causal_nexus` selects a transition with maximal
$\mathcal{A}$ and keeps every transition tied at that score.

```{code-cell} python
cn = actual.causal_nexus(substrate, X_state, Y_state)
round(cn.alpha, 6)
```

Both $OR \rightarrow OR$ and $AND \rightarrow AND$ reach 2 bits. PyPhi
selects a representative by preferring the larger transition and then the
lexicographically smallest pair of cause and effect index tuples. Here the
sizes agree and `OR` has index 0, so `cn` represents $OR \rightarrow OR$.
The two transitions have equal causal standing.

```{code-cell} python
for candidate in cn.nexus_ties:
    cause = labels.coerce_to_labels(candidate.cause_indices)
    effect = labels.coerce_to_labels(candidate.effect_indices)
    print(cause, "->", effect, candidate.alpha, "bits")
    for minimum in candidate.partition_ties:
        print("  Cut edges", sorted(minimum.partition.removed_edges()))
```

For an ordinary `sia`, `nexus_ties` is `None`. For a winning nexus it includes
the winner even when unique. The older `ties` attribute reports the tied
transitions if several maximize $\mathcal{A}$ and the minimum partitions
otherwise. Using the explicit names makes the two comparisons clear.

```{note}
For very rare observations, a joint probability can fall below the normal
floating-point range even though every receiver has positive probability.
Direct calls to `probability` or `partitioned_probability` then raise
`FloatingPointError`. The built-in PMI and weighted PMI calculations keep
the scale through the ratio. In these cases the analysis records the tiny
probabilities as `decimal.Decimal` values.
```

## Where to go next

- {doc}`causal-reductionism` applies actual causation to the question of
  which level of description carries the causal power.
- {doc}`../howto/build-substrate` builds the substrates these transitions run
  over.
