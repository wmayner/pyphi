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

IIT's calculation makes a series of choices. A system specifies *one* cause state and
*one* effect state. Its minimum partition is the *one* that makes the least difference,
relative to its size. Each mechanism has *one* cause and *one* effect. Every one of
these is found by comparing numbers, and if two candidates are exactly equal, the
comparison doesn't decide between them.

Ties come from symmetry. They are common in small networks of identical units, which is
what most examples are made of, and unlikely in larger, more realistic systems. IIT needs
a rule for them all the same. Without one, $\Phi$ could depend on an arbitrary choice, an
objection that was raised against IIT 3.0
([Moon, 2019](https://doi.org/10.3390/e21040405);
[Hanson & Walker, 2023](https://doi.org/10.1093/nc/niad014)).

This page explains the rules of IIT 4.0. To find out whether a tie affects a result of
yours, see {doc}`../howto/tie-breaking`.

## An example

Take three units, each of which turns ON when exactly one of the other two is ON. This
works 85% of the time. Now suppose that all three units are OFF.

```{code-cell} python
import itertools

import numpy as np
import pyphi

pyphi.config.progress_bars = False

p_on = np.zeros((2, 2, 2, 3))
for a, b, c in itertools.product((0, 1), repeat=3):
    inputs_on = (b + c, a + c, a + b)
    p_on[a, b, c] = [0.85 if number == 1 else 0.15 for number in inputs_on]

connections = np.ones((3, 3), dtype=int) - np.eye(3, dtype=int)
substrate = pyphi.Substrate(p_on, cm=connections, unit_labels=("A", "B", "C"))
sia = pyphi.analyze(substrate, (0, 0, 0), compute="sia")
```

What was the previous state? If all units had been OFF, they would most likely be OFF now.
But if all had been ON, each would have had two inputs ON, and would most likely be OFF
too. The two past states are equally good causes, and $\varphi_s$ is the same for both. The
structures that belong to them are different:

```{code-cell} python
system = pyphi.System(substrate, (0, 0, 0))

for tied in sia.ties:
    structure = system.ces(sia=tied)
    print(
        "cause", tied.system_state.cause.state,
        " φₛ =", round(float(tied.phi), 4),
        " Φ =", round(float(structure.big_phi), 4),
    )
```

## How IIT resolves them

IIT's principle of maximal existence says that "when it comes to a requirement for
existence, what exists is what exists the most"
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Box 2). If
candidates tie at one step of the calculation, they are therefore compared at the next
one, and the largest value wins. The rules are in the paper's
[S1 Text](https://doi.org/10.1371/journal.pcbi.1011465.s001). The one for partitions is
in the paper itself, after Eq. 23.

| What ties | What is compared next | If that ties too |
| --- | --- | --- |
| **The cause or effect states of a system** | $\varphi_s$, then $\Phi$ | The system doesn't specify one definite state, so it isn't a complex. The exception is a tie between structures that are identical from the system's own perspective. |
| **Two systems that share units** | $\Phi$ | Neither is a complex. The next best system is considered. |
| **The causes or effects of a mechanism** | Whether they agree with the state that the system specifies, then $\Phi$ | {ref}`Not settled <mechanism-ties>`. |
| **Partitions of a system with the same normalized $\varphi_s$** | $\varphi_s$ before it was divided by the size of the partition | $\varphi_s$ is the same for all of them, so it doesn't matter which one is chosen. |

When are two structures identical from the system's own perspective? PyPhi takes this to
mean that one turns into the other if the units are renamed.

In the example, $\Phi$ decides. It is larger if all units were OFF, so that is the cause
state that the system specifies:

```{code-cell} python
sia.state_tie.status, sia.system_state.cause.state
```

(specificity-zero)=
### A tie that can't be resolved

It can happen that $\Phi$ is the same too, although the structures are different. The
system then doesn't specify one definite state, so by the information postulate it isn't
a complex.

In this network, C is usually ON if A was ON or B was OFF. Now all three units are ON:

```{code-cell} python
def probability_on(a, b, c):
    usually_on = (b == c, c or not a, a or not b)  # the rules for A, B and C
    return [0.75 if on else 0.25 for on in usually_on]


p_on = np.array([probability_on(*state) for state in pyphi.utils.all_states(3)])
unresolved = pyphi.analyze(pyphi.Substrate(p_on), (1, 1, 1), compute="sia")
```

Two past states are equally good causes: all units ON, and all units OFF. Each gives a
structure with a single distinction, that of C, with the same $\varphi_d$. The cause of C
is A being ON in one of them, and B being OFF in the other. Nothing decides between the
two.

PyPhi then sets $\varphi_s$ to zero. It gives the reason, and keeps the value that the tied
states have in common in `sia.pre_specificity_phi`:

```{code-cell} python
print(unresolved.reasons[0].name)
print("φₛ before the tie was considered:", round(unresolved.pre_specificity_phi, 4))
print("φₛ reported:", unresolved.phi)
```

When PyPhi compares two structures, it allows the units to be renamed, but not the two
states of a unit. For some networks that matters. If ON and OFF are exchanged for one of
their units, the network is still the same, but PyPhi then finds the two structures
identical and reports a positive $\varphi_s$. The network above isn't one of them. Which
renamings should count is an open question
([issue #162](https://github.com/wmayner/pyphi/issues/162)).

(mechanism-ties)=
## An open question about mechanisms

If a mechanism has several equally good causes or effects, the one to choose is the one
that makes $\Phi$ largest. The choices for different mechanisms depend on each
other, because a relation exists only if its members overlap, so they have to be made
together.

The theory doesn't yet say what follows if several combinations reach the same largest
$\Phi$ but bind the units in different ways. For the states of a whole system, the
answer is that the system isn't a complex. For a mechanism, S1 Text leaves this open.

PyPhi reports one of the combinations and records that there were others:
`ces.reading_status` is then `"tied"`, or `"indeterminate"` if PyPhi could show that the
structures differ. $\Phi$ is the same for all of them. The purviews of individual
distinctions, and the relations between them, can differ.

## What counts as equal

Computed numbers have rounding errors, so PyPhi treats two values as tied if they agree to
`config.numerics.precision` decimal places, 13 by default. There are two exceptions.
A value of zero never ties with a positive one, however small, because the difference
between them is the difference between existing and not existing. And partitions are
compared exactly, with fractions where rounding could change their order, so that the
rounding errors of the calculation don't decide which of them is the lowest.

(missed-partition-ties)=
:::{warning}
The exact comparison can miss a tie between partitions. A computer stores most probabilities,
such as 0.2, with a tiny error, so partitions that tie on paper can differ by about $10^{-17}$
in PyPhi. PyPhi then takes the lowest, even if another has a larger $\varphi_s$. If the units of
a network are equally strong, $\varphi_s$ can therefore be several times smaller than the rule in
the table gives. The guide shows {ref}`how to rule this out <check-missed-ties>`.
:::

A difference that is just large enough to count can matter as much as a tie, because a
tiny change to the network could reverse the choice. PyPhi reports how close each choice
was as a *margin*. See {doc}`../howto/tie-breaking`.
