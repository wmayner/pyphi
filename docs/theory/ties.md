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

# Ties

An analysis makes a series of choices. A system specifies *one* cause state and *one*
effect state. Its minimum partition is the *one* that makes the least difference, relative
to its {ref}`capacity <partition-capacity>`. Each mechanism specifies *one* cause and *one*
effect. And of several systems that share units, at most *one* is a complex. Each choice
maximizes or minimizes a number. When two candidates have the same value, that comparison
alone does not decide between them.

Ties arise from symmetries in the connections of a network or in the behavior of its units. They
are common in small networks of identical units, and unlikely in larger, more realistic ones
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465),
[S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001), p. 2). IIT still needs rules
for them. Without rules, $\Phi$ could depend on an arbitrary choice, an objection raised
against IIT 3.0
([Moon, 2019](https://doi.org/10.3390/e21040405);
[Hanson & Walker, 2023](https://doi.org/10.1093/nc/niad014)). At the same time, Albantakis et
al. (2023, p. 40) note that "the resolution of ties given symmetries in the TPMs of specific
systems" remains open to further evaluation.

This page explains the rules of IIT 4.0 and how PyPhi implements them. To check whether a
tie affects your result, and what to report, see {doc}`../howto/tie-breaking`.

```{code-cell} python
import itertools

import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

## How IIT 4.0 resolves ties

IIT's principle of maximal existence states that "when it comes to a requirement for
existence, what exists is what exists the most"
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Box 2). When
candidates tie at one step of the calculation, they are therefore compared at the next one,
in the order of IIT's postulates, and the largest value wins
([S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001)). The rule for partitions is in
the paper itself, after Eq. 23.

| What ties | What is compared next | If that ties too |
| --- | --- | --- |
| **Cause or effect states of a system** | $\varphi_s$, then $\Phi$[^main-vs-s1] | The system does not specify one definite state, as the information postulate requires, so it is not a complex. The exception is a tie between structures that are identical from the intrinsic perspective (an *extrinsic* tie). |
| **Systems that share units** | $\Phi$ | None of them is a complex, and there is **no** such exception. The search continues with systems that have a lower $\varphi_s$. |
| **Causes or effects of a mechanism** | Whether they are {term}`congruent` with the state that the system specifies, then the $\Phi$ of the whole structure | {ref}`Open in the theory <mechanism-ties>`. $\Phi$ is the same for all of them, while single purviews and relations can differ. |
| **Partitions of a system with the same normalized $\varphi_s$** | $\varphi_s$ before it is divided by the capacity. The largest value counts. | $\varphi_s$ is the same for all of them, and PyPhi shows one. How the units are numbered matters for this only if the partitions are mirror images of each other. |
| **Partitions of a mechanism with the same normalized $\varphi$** | The paper gives no rule for these. PyPhi applies the one for systems. | $\varphi$ is the same for all of them. |

[^main-vs-s1]: The paper states after Eq. 20 that the state that maximizes $\varphi_c$ or
    $\varphi_e$ is chosen. S1 Text (pp. 2–3) is more detailed: it compares $\varphi_s$ and
    then $\Phi$, and PyPhi follows it. By the current definition, $\varphi_s$ includes the
    requirement for intrinsic information
    ([Mayner, Marshall & Tononi, 2026](https://doi.org/10.3390/e28040410), Eq. 23).

## Ties between the states of a system

If several states also tie in $\varphi_s$, `sia.state_tie.status` reports how the tie was
resolved. There are four cases.

### One state gives the largest Φ (`"resolved"`)

Take three units, each of which turns ON when exactly one of the other two is ON, with 15%
noise. Suppose that all three are OFF now. Two past states are equally good causes. If all
units had been OFF, they would most likely be OFF now. And if all had been ON, each would
have had two inputs ON, and would most likely be OFF too. $\varphi_s$ is the same for both
states, but the structures that belong to them have a different $\Phi$:

```{code-cell} python
p_on = np.zeros((2, 2, 2, 3))
for a, b, c in itertools.product((0, 1), repeat=3):
    inputs_on = (b + c, a + c, a + b)
    p_on[a, b, c] = [0.85 if count == 1 else 0.15 for count in inputs_on]

cm = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
xor3 = pyphi.Substrate(p_on, cm=cm, unit_labels=("A", "B", "C"))
sia = pyphi.analyze(xor3, (0, 0, 0), compute="sia")
system = pyphi.System(xor3, (0, 0, 0))

for tied in sia.ties:
    structure = system.ces(sia=tied)
    print(
        "cause", tied.system_state.cause.state,
        " φₛ =", round(float(tied.phi), 4),
        " Φ =", round(float(structure.big_phi), 4),
    )

sia.state_tie.status, sia.system_state.cause.state
```

$\Phi$ is larger if all units were OFF, so that is the cause state that the system
specifies.

### The structures are identical from the intrinsic perspective (`"extrinsic"`)

In a symmetric network, two states can give the same $\varphi_s$ and the same $\Phi$ because
their structures are mirror images of each other. S1 Text (p. 3) exempts this case. When the
tied structures are "actually identical from the intrinsic perspective", the tie is
*extrinsic*, and not a violation of the information postulate.

Take two units that both turn ON when exactly one of them is ON, with 10% noise. If both are
ON now, there are two equally good causes: only A was ON, or only B was. Their structures
are mirror images:

```{code-cell} python
xor2_tpm = np.array([[0.1, 0.1], [0.9, 0.9], [0.9, 0.9], [0.1, 0.1]])
xor2 = pyphi.Substrate(xor2_tpm, unit_labels=("A", "B"))
mirror = pyphi.analyze(xor2, (1, 1))

print("φₛ =", round(float(mirror.phi), 4), " Φ =", round(float(mirror.big_phi), 4))
print("status:", mirror.sia.state_tie.status)
print("tied (cause, effect):", mirror.sia.state_tie.maximizers)
print("selected:", mirror.sia.state_tie.selected)
```

$\varphi_s$ stays positive, and PyPhi shows one of the two states. Which one depends on how
the units are numbered, but the structures differ only in the names of the units.

When are two structures identical from the intrinsic perspective? PyPhi takes this to mean
that one maps to the other when the units are relabeled, possibly together with the states of
individual units, such as exchanging ON and OFF for one of them
({func}`~pyphi.automorphism.are_structures_isomorphic`). A unit's states must be relabeled
consistently everywhere: in its current state, in the mechanisms, and in the causes and
effects. Such a relabeling therefore never changes which causes and effects overlap, or
whether a unit's state in a cause matches its current state.

If causes or effects of mechanisms tie too, a state can have several structures with the
largest $\Phi$ ({ref}`see below <mechanism-ties>`), and those that PyPhi shows for two states
need not be mirror images, even if the states are. PyPhi therefore compares all tied causes
and effects of the two states. If a relabeling maps those of one state to those of the other,
it also maps the structures of one state to those of the other, and the tie is extrinsic.

(specificity-zero)=
### The structures differ (`"nonunique"`)

Two states can also give the same positive $\varphi_s$ and the same $\Phi$, but structures
that differ beyond unit and state labels. In this network of three units, all units are ON:

```{code-cell} python
def probability_on(a, b, c):
    usually_on = (b == c, c or not a, a or not b)  # the rules for A, B and C
    return [0.75 if on else 0.25 for on in usually_on]


p_on = np.array([probability_on(*state) for state in pyphi.utils.all_states(3)])
unresolved = pyphi.analyze(pyphi.Substrate(p_on), (1, 1, 1), compute="sia")

print("reason:", unresolved.reasons[0].name)
print("status:", unresolved.state_tie.status)
print("pre_specificity_phi:", round(unresolved.pre_specificity_phi, 4))
print("reported φₛ:", float(unresolved.phi))
```

Two past states are equally good causes, all units OFF and all units ON. Each gives a
structure with a single distinction, that of C, whose effect is on B. If all units were OFF,
its cause is on B as well. If all were ON, its cause is on A. No relabeling maps one structure
to the other. `ties` has an analysis for each of the two states, from which you can obtain
the structures:

```{code-cell} python
system = pyphi.System(pyphi.Substrate(p_on), (1, 1, 1))

for tie in unresolved.ties:
    structure = system.ces(sia=tie)
    causes = [distinction.cause.purview for distinction in structure.distinctions]
    print(tie.system_state.cause.state, "Φ:", round(structure.big_phi, 4), "causes:", causes)
```

S1 Text (p. 3) states that such a system "does not qualify as a complex". PyPhi's convention is
to represent this by setting $\varphi_s$ to zero, with the reason `NONUNIQUE_SYSTEM_STATE`. The
value that the tied states have in common is kept in `sia.pre_specificity_phi`.

### φₛ is zero for every tied state (`"inapplicable"`)

The system is then not a complex whichever of the states it specifies. In a deterministic
network, for example, $\varphi_s$ is always zero by the current definition. The analysis of
the system leaves the tie open, because comparing $\Phi$ takes the structures.

If you compute the structure, PyPhi applies the same rule as for a positive $\varphi_s$, and
the state with the largest $\Phi$ counts. Take two units that turn ON when exactly one of
them is ON, without noise. Both are OFF now, so they were either both OFF or both ON:

```{code-cell} python
xor_gates = pyphi.Substrate(np.array([[0, 0], [1, 1], [1, 1], [0, 0]]))
system = pyphi.System(xor_gates, (0, 0))
sia = system.sia()

print("φₛ =", sia.phi, " status:", sia.state_tie.status)
for tied in sia.ties:
    print("cause", tied.system_state.cause.state, " Φ =", system.ces(sia=tied).big_phi)

structure = system.ces()
structure.sia.state_tie.status, structure.sia.system_state.cause.state
```

Thus, the specified state in `structure.sia` can differ from the one in `sia`. For the
structure, `state_tie` has one of the first three statuses. If it is `"nonunique"`, the
structure is that of one of several states with the largest $\Phi$, and $\Phi$ is the same
for the others. Which of them PyPhi reports does not depend on how the units are numbered.

If a system is not strongly connected, $\varphi_s$ is zero whatever its state, and PyPhi
determines the states it specifies only when computing the structure. A tie is then
recorded in `ces.sia.state_tie`, but not in the result of `compute="sia"`.

## Ties between systems that share units

When overlapping systems tie for the highest $\varphi_s$, the one with the largest $\Phi$ is
a complex. If they tie in $\Phi$ too, **none** of them is, even if they are mirror images of
each other, because S1 Text (p. 2) makes no exception for them. They do not exclude other
systems either, and the search continues with those that have a lower $\varphi_s$.

Take three units, each of which turns ON when at least one of the others is ON, with 10%
noise. {meth}`~pyphi.substrate.Substrate.complexes` returns the complexes. Its attribute
`ties` lists every group of systems that tied, even when no complex remains:

```{code-cell} python
or3_tpm = np.array(
    [
        [
            0.9 if (b or c) else 0.1,
            0.9 if (a or c) else 0.1,
            0.9 if (a or b) else 0.1,
        ]
        for a, b, c in pyphi.utils.all_states(3)
    ]
)
or3 = pyphi.Substrate(or3_tpm, unit_labels=("A", "B", "C"))

for state in ((1, 0, 0), (0, 0, 0)):
    found = or3.complexes(state)
    print(state)
    print("  complexes:", [(c.unit_indices, round(float(c.phi), 4)) for c in found])
    for group in found.ties:
        print("  tied:", [(s.unit_indices, round(float(s.phi), 4)) for s in group])
```

If only A is ON, the pairs {A, B} and {A, C} tie, and $\varphi_s$ is zero for all other
systems. The network then has no complex. If all three units are OFF, all three pairs tie.
That leaves the whole network, which is a complex although its $\varphi_s$ is much lower.

(mechanism-ties)=
## An open question about mechanisms

When a mechanism has several equally irreducible causes or effects, those that are not
{term}`congruent` with the state that the system specifies are discarded first. From the
rest, IIT selects the combination that maximizes $\Phi$ (S1 Text, p. 3). Relations exist only
where causes and effects overlap in the same state, so the choices for different mechanisms
depend on each other and are made together.

S1 Text does not settle what follows when several combinations give the same maximal $\Phi$,
but different structures. For the states of a system, the answer is that the system is not a
complex. For mechanisms, the question is open. PyPhi shows one of the structures, and
`ces.reading_status` indicates whether others exist ({ref}`the guide <what-to-report>` lists
its values). $\Phi$ is the same for all of them. The purviews of single distinctions, and the
relations between them, can differ.

## What counts as equal

Computed numbers have rounding errors. PyPhi therefore treats two values as equal if they
agree to `config.precision` decimal places, 13 by default. This holds for states,
purviews, $\Phi$, and overlapping systems. Fewer places are correct for a unit that is in a
{ref}`very improbable state <extreme-probabilities>`. There are two exceptions:

- **Zero never ties with a positive value,** however small, because this is the boundary
  between reducible and irreducible.
- **Partitions are compared exactly** under IIT 4.0. However, a computer stores most
  probabilities, such as 0.3, with a tiny error, so partitions that tie in exact arithmetic
  can still differ. Two partitions therefore tie if the difference is no larger than these
  errors can explain, regardless of `precision`. {ref}`Algorithms <exact-comparison>` gives
  the exact rule and an example.

The same rounding errors can make a partition appear to have an effect when it has none in
exact arithmetic. Accordingly, $\varphi$ also counts as zero if rounding error can account
for the change in the logarithm of the probability induced by the partition: at most
$5 \times 10^{-16}/q$, capped at $10^{-13}$, where $q$ is the smallest probability that a unit
has of being in the state in question. In the following network, B is equally likely to be ON
after either of its own states, if we average over the states of A: (0.6 + 0.3)/2 =
(0.8 + 0.1)/2. Its self-connection therefore has no effect on the cause of both units together,
and A and B do not jointly specify a distinction. Floating-point arithmetic produces two
slightly different averages, yet PyPhi identifies the correct distinctions:

```{code-cell} python
p_on = [[0.9, 0.6], [0.9, 0.3], [0.4, 0.8], [0.2, 0.1]]
ces = pyphi.analyze(pyphi.Substrate(p_on, unit_labels=("A", "B")), (0, 1)).ces

print((0.6 + 0.3) / 2, (0.8 + 0.1) / 2)
print([distinction.mechanism_label for distinction in ces.distinctions])
```

A system has no cause if its current state is equally probable after every past state, and
no effect if it leaves the probability of every next state unchanged from chance. Here too,
equal probabilities can be rounded differently. PyPhi counts them as equal up to a relative
difference of $5 \times 10^{-16}/q$ for each unit, and of $10^{-6}$ at most.

A difference that is just large enough to count can matter as much as a tie, if the
probabilities of the network are uncertain. {doc}`../howto/tie-breaking` shows how to determine
how close each choice was.
