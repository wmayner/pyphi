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

# Substrate and system

PyPhi starts from two things: a **substrate**, which is a set of units and a
complete description of how they influence each other, and a **system**, which is a
candidate set of those units in their current state. They correspond to the first two
postulates, *existence* and *intrinsicality*.

## The substrate is a causal model

A substrate $U = \{U_1, \ldots, U_n\}$ changes state in discrete steps. It is
described completely by its **transition probabilities**: the probability of each
next state $\bar{u}$, given each current state $u$ (Eq. 1; the equation numbers on this
page are those of
[Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465)).

$$ \mathcal{T}_U \equiv p(\bar{u} \mid u) $$

These are causal probabilities. They say what would happen if you *set* the units to
$u$, not only what tends to follow when $u$ occurs by itself. This is how the
existence postulate becomes something to calculate with: a unit has cause-effect power
if its state depends on what some units did before, and affects what some units do next.

Within one step, the units don't influence each other. Given the current state of all
of them, their next states are independent, and the probabilities factorize over the
units (Eq. 2):

$$ p(\bar{u} \mid u) = \prod_{i=1}^{n} p(\bar{u}_i \mid u). $$

PyPhi rejects transition probabilities that don't satisfy this.
{doc}`conditional-independence` explains why, and what to do about it.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
substrate.tpm
```

Each row is a current state, and each column gives the probability that one unit is ON
at the next step. The connections follow from the same probabilities. They are
kept as a matrix, where `cm[i, j]` is 1 if unit `i` influences unit `j`:

```{code-cell} python
substrate.cm
```

{doc}`../howto/build-substrate` shows how to describe a network of your own.

## The system has its own perspective

A system $S$ is a subset of the units, in a state $s$. The intrinsicality postulate
says that its cause-effect power has to be assessed within the system, so the
remaining units $W$ are treated as **background**. They influence what the system
does, but they aren't part of it, and their own causes and effects don't count.

In the example, the system is the pair {A, B}, and C is the background. To consider A and
B alone, IIT averages over the possible states of C, weighted by how probable each of them
is given the current state of all three units (Eqs. 3 and 4):

- **For effects**, what counts is the state of C now. It is known to be ON, so nothing has
  to be averaged.
- **For causes**, what counts is the state of C one step ago, which could have been either.
  Its probability follows from Bayes' rule, with all past states equally likely beforehand.
  Here, C was ON with a probability of 0.44.

This gives two tables of transition probabilities among A and B, one for each direction:

```{code-cell} python
system = pyphi.System(substrate, (0, 1, 1), subset=("A", "B"))
system
```

Both tables give the probability that A or B is ON one step after the state in the row.
Read the **effect TPM** forward: the rows are current states, and the columns are the units
at the next step. Read the **cause TPM** backward: the rows are possible *past* states, and
the columns are the units now. A TPM is a *transition probability matrix*.

Everything that follows is computed from these two tables.

So far, the system is only a candidate, because you chose its units. The next pages ask
whether these units exist as one whole: which states they specify
({doc}`intrinsic-information`), and whether they do so together or could do it in separate
parts ({doc}`system-integration`).
