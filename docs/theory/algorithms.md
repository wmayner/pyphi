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

# Algorithms

The definitions of IIT ask for the minimum over all partitions and the maximum over all
purviews. Exhaustively evaluating all of them is possible only for tiny systems: with 12 units
there are 3.8 billion partitions of the system alone. PyPhi finds the same results with much
less work. This page explains how, for readers who want to check the methods or work on the
code. You do not need it to use PyPhi.

(exact-comparison)=
## What "exact" means

By default, PyPhi is exact in this sense: $\varphi_s$, and the $\varphi$ of each mechanism's
cause and effect, are the same as if every candidate had been evaluated. It skips a
candidate only if it has proved that these values cannot change.

The probabilities and the results are ordinary double-precision numbers. When two
partitions are so close that rounding could change their order, or when a value is close to
zero, PyPhi calculates them again from exact fractions.

The fractions are those of the probabilities as the computer stores them, and most decimal
numbers, such as 0.3, are stored with a tiny error. Partitions that tie analytically can
therefore differ, even in an exact rational comparison. For this reason, a partition ties
with the one that has the lowest normalized $\varphi$, $m$, if its own is higher by no more
than

$$
\max\bigl(10^{-14}\,|m|,\; \min(5 \times 10^{-16}\,p/q,\; 10^{-6}\,|m|)\bigr).
$$

Here, $p$ is the probability of the specified state, which multiplies the logarithm in the
{doc}`definition <system-integration>` of $\varphi$, and $q$ is the smallest probability of a
unit's state that can occur in the logarithm. For a system, the larger $p/q$ of its cause and
its effect counts. The error is large relative to a small $q$ if a unit is OFF although it is
nearly always ON, because $q$ is then calculated as 1 − P(ON) and has the error of P(ON), about
$10^{-16}$.

Zero ties only with zero, and a negative value only with a negative one. $\varphi$ is zero if
the partition changes the logarithm of the probability by at most $5 \times 10^{-16}/q$. If $q$ is
below 0.005, the limit is $10^{-13}$. Any larger change counts. These rules are for the
partitions of IIT 4.0. All other values are compared to `config.precision` decimal
places ({doc}`ties`).

In this example, two units copy each other's state with 30% noise. Cutting one of the two
connections has the same normalized $\varphi$ as cutting both, but the computer stores 0.3 and
1 − 0.7 as different numbers. PyPhi finds the tie, and takes the partition with the larger
$\varphi$, which cuts both:

```{code-cell} python
import numpy as np
import pyphi

p_on = np.array([[0.3, 0.3], [0.3, 0.7], [0.7, 0.3], [0.7, 0.7]])
sia = pyphi.analyze(pyphi.Substrate(p_on), (1, 0), compute="sia")

print("φ_s:", round(float(sia.phi), 6))
print("connections cut:", sia.partition.num_connections_cut())
print("margin to the next partition:", sia.partition_margin)
```

For IIT 4.0, two settings give up exactness: `mip_search="UPPER_BOUND"`, which is described
{ref}`below <faster-search>`, and `allow_greedy_composition`
({ref}`ties in a structure <unresolved-composition>`). Results record when they were used.

## Repertoires

The units are {ref}`conditionally independent <conditional-independence>`. An effect
repertoire is therefore a product with one factor for each unit of the purview, and a cause
repertoire is a product with one factor for each unit of the mechanism, divided by its sum.
A unit's factor depends only on the unit's own inputs, so PyPhi keeps one small table for
each unit and never lists all states of the substrate. Two calculations need more than a
product.

**Averages over the states of a mechanism.** The unconstrained effect repertoire is the
average of the effect repertoire over all states of the mechanism
([Albantakis et al., 2023](https://doi.org/10.1371/journal.pcbi.1011465), Eq. 31). PyPhi
multiplies the tables sequentially and averages over an input as soon as no remaining
table depends on it. This keeps the products small.

**The previous states of the background.** For causes, PyPhi averages over the previous
states of the background units, weighted by their probabilities given the current state
(Eq. 4 of the same paper). These come from a sum over the previous states of all units. PyPhi
sums over one unit at a time, and multiplies only the tables that depend on this unit. In a
ring or another sparse network, the work grows in proportion to the number of units. If
every unit is connected with every other, it doubles with each unit.

## Partitions of a system

**Reading probabilities from tables.** A partition replaces some inputs of some units with
noise. The probability of a state under a partition is still a product with one factor for
each unit, and a unit's factor depends only on *which of its inputs* are replaced. A unit
with $m$ inputs has $2^m$ possible factors, however many partitions there are. PyPhi
calculates them once and then reads the probability under any partition from these tables.

**Finding the minimum.** What happens next depends on the number of units:

| Units | Partitions | Method |
| --- | --- | --- |
| Up to 7 | Up to 61,888 | All are evaluated at once, as arrays. |
| 8 to 20 | 510,313 to $1.4 \times 10^{18}$ | A branch-and-bound search rules out most of them without evaluating them. |
| More than 20 | | Only a {ref}`faster search <faster-search>`, which can miss the minimum, is practical. |

The search uses the fact that the logarithm turns the product into a sum. The $\varphi$ of a
partition is therefore a sum with one term for each unit, $a_i$. So is its largest possible
value, by which it is normalized. For binary units, this is the number of connections that
the partition cuts. If $b_i$ are the terms of that sum, the normalized $\varphi$ is at most
$r$ if and only if

$$
\sum_i \left( a_i - r\, b_i \right) \le 0
$$

([Dinkelbach, 1967](https://doi.org/10.1287/mnsc.13.7.492)). The search has three steps:

1. PyPhi evaluates simple partitions, such as all those with two parts. The second-lowest
   normalized $\varphi$ among them becomes $r$. The minimum and the runner-up cannot be
   above it.
2. PyPhi builds up the other partitions one part at a time. After each part, it calculates
   the lowest value that the sum can still reach, however the remaining units are divided.
   This is quick, because the lowest value for a set of units follows from those for smaller
   sets. If it is above zero, all partitions that begin with these parts are ruled out
   together.
3. When a better partition is found, $r$ decreases, allowing PyPhi to rule out more
   candidates.

This leaves the minimum partition, all partitions that tie with it, and the runner-up. The
$\varphi$ of a partition is the smaller of its values for the cause and for the effect, so
PyPhi does these steps for each of the two.

(too-many-ties)=
If all connections are equally strong, millions of partitions can tie. If more than 65,536
do, PyPhi lists only those with the largest $\varphi$, because the minimum partition is chosen
among these ({doc}`ties`), and does not report a runner-up. If more than 65,536 have this
$\varphi$ too, the list ends there. $\varphi$ remains correct, but not every partition
that ties is listed, and which one is reported can depend on how the units are numbered.
{ref}`Custom rules <list-tied-partitions>` that do not compare $\varphi$ choose among the
listed partitions. If more than 65,536 partitions tie for second place, the margin is correct,
but which one is reported as the runner-up can depend on the numbering, too.

The [docstring of the module](https://github.com/wmayner/pyphi/blob/main/pyphi/formalism/iit4/_search.py)
has the details.

## Partitions of a mechanism

The same tables and the same search work for a mechanism and its purview. The search runs for
every pair of a mechanism and a purview, though, and the numbers of partitions are larger:

| Units in mechanism and purview | Partitions |
| --- | --- |
| 2 and 2 | 9 |
| 4 and 4 | 2,085 |
| 6 and 6 | 1,444,149 |
| 8 and 8 | 2,540,606,805 |

All partitions of small pairs, such as four and five units, are evaluated at once. The search
finds the minimum for larger pairs, with up to 16 units in the mechanism and in the purview.

(skipped-purviews)=
## Purviews that can be skipped

Every mechanism has up to $2^n - 1$ purviews in each direction. PyPhi skips a purview if one
of these arguments applies:

- **No connection.** If a unit of the mechanism has no connection with the purview, or if
  the mechanism divides into two groups that are connected with different units of the
  purview, some partition cuts nothing, and $\varphi$ is zero.
- **No dependence.** A connection may have no effect once other inputs are averaged out. An
  XOR gate with one unknown input is an example: the other input alone provides no information
  about its output. PyPhi finds such cases from the probabilities, and then treats the
  connection as missing.
- **Too low.** $\varphi$ of the partition that cuts everything is quick to calculate. If it is
  already lower than what other purviews achieve, this one cannot be the maximum.
- **Units that add nothing.** Adding a unit to the purview that is not connected with the
  mechanism, or does not depend on it, cannot increase $\varphi$.

PyPhi excludes purviews with unconnected units before it compares the others, so
`purview_margin` does not take them into account ({ref}`missing-margins`). PyPhi infers the
connections from the transition probabilities, so {ref}`whether you declare them <substrate-connections>`
does not affect the result.

There is one case in which such a purview ties with the best one: the unconnected unit is
always in the same state. PyPhi then uses the purview without the unit, and
`ces.reading_status` can be `"unique"`, although the larger purview may have more relations
and give a larger $\Phi$. $\varphi_s$ is zero in this case, because nothing affects this unit, so
the system is not a complex.

(tie-early-stop)=
## When a partition counts as zero

If a partition incurs no loss, $\varphi_s$ is zero, regardless of the other partitions.
By default, PyPhi therefore stops at the first partition with a value of zero or less.
$\varphi_s$ is the same, but there is no margin, and the partition that is reported need not be
the one with the lowest value. With `shortcircuit_partitions=False`, PyPhi finds that partition and
the margin as well.

The option also reports the margins of mechanisms with $\varphi = 0$. But any of the
partitions with a value of zero or less can be reported there. To obtain the one with the
lowest value, add `SIGNED_NORMALIZED_PHI` to `mechanism_partition_tie_resolution`, after
`NORMALIZED_PHI`.

When PyPhi looks for the minimum, a value counts as zero only if floating-point representation
error can account for it ({ref}`above <exact-comparison>`). In this example one
partition incurs no loss at all, and the next best one costs about $10^{-13}$:

```{code-cell} python
a, b, e = 0.25, 0.875, 3 * 2.0**-44
tpm = np.array([
    [a, a, a],
    [a + e, a, a],
    [a, a, a + 4 * e],
    [a + e, a, b],
    [a + 4 * e, a, a],
    [a + 5 * e, b, a],
    [b, a, a + 4 * e],
    [b + e, b, b],
])

with pyphi.config.override(shortcircuit_partitions=False):
    sia = pyphi.analyze(pyphi.Substrate(tpm), (0, 0, 0), compute="sia")

print("φ_s:", sia.phi)
print("margin to the next partition:", sia.partition_margin)
```

`sia.tied_selections` still lists this partition as tied, because it compares the margin with
zero to 13 decimal places.

```{note}
Passing `formalism=` to {func}`pyphi.analyze` sets all options of that version, including
this one. To change it, use `config.override` without `formalism=`.
```

## Relations without listing them

The number of possible relations grows as $2^{2^n - 1}$. PyPhi does not list them, because
the sum of their $\varphi_r$ can be calculated from the distinctions alone.

The $\varphi_r$ of a set of distinctions is the number of units on which all of them agree,
times the smallest value of $q_d = \varphi_d / |z_d|$ among them, where $|z_d|$ is the number of
units in the cause and effect of distinction $d$ together. So each unit $u$ can be considered
separately. Suppose that $m$ distinctions specify $u$ in the same state, and
sort their values: $q_1 \le q_2 \le \dots \le q_m$. In how many sets with two or more distinctions
is $q_i$ the smallest value? In all sets that combine it with some of the $m - i$ larger ones,
which are $2^{m-i} - 1$. Hence

$$
\sum \varphi_r = \sum_{u} \sum_{i=1}^{m_u - 1} \left(2^{m_u - i} - 1\right) q_i
\; + \; \sum_d \varphi_r(\{d\}),
$$

where the last sum is over the relations of a distinction with itself. If some distinctions
specify $u$ in one state and some in the other, each state has its own term in the first
sum, and $|z_d|$ counts both. The result is exact and takes almost no time. Listing the
relations is impossible for all but small structures.
([S3 Text](https://doi.org/10.1371/journal.pcbi.1011465.s003) of the 2023 paper derives the
same result.)

When you do want to inspect relations, {doc}`/howto/query-relations` shows how to retrieve the
strongest ones without listing the rest.

## Choosing among tied causes and effects

A mechanism can have several causes or effects with the same $\varphi$. PyPhi chooses the
combination that gives the structure the largest $\Phi$ ({doc}`ties`). With 20 mechanisms and
two options each, there are a million combinations. PyPhi compares up to 4,096
directly and otherwise uses a branch-and-bound search. It divides the combinations into
groups, for example by whether a certain unit is in the cause or effect of every mechanism
that can have it there. It prunes a group as soon as an upper bound on its $\Phi$ falls below
the best value found. The search has a limit. When it is reached, which can take a few minutes,
PyPhi raises an {class}`~pyphi.exceptions.UnresolvedCompositionError`
({doc}`/reference/errors`). This happens in large systems with a lot of symmetry, such as a
ring of ten identical units.

(symmetric-networks)=
## Identical units

Take a ring of identical units that are all in the same state. If you rotate it by one unit,
only the unit labels change. So a mechanism has the same $\varphi_d$ as those to which it maps
when you rotate or reflect the ring, and its cause and effect move accordingly. PyPhi
finds the cause and effect of only one of these mechanisms, and renumbers the units in the
result to get the others. It does the same for the systems of a network when it looks for
complexes, and for the states that a system specifies equally well.

Under IIT 3.0, it does this only for mechanisms, and analyzes every system. If purviews of the
same size tie there, PyPhi uses the first in the order of the units, and $\Phi$ can depend on
this order ({doc}`/reference/papers`).

In this ring of eight units, many mechanisms are equivalent to another one if all units are
OFF. If one unit is ON, only the mirror image is left:

```{code-cell} python
from pyphi.substrate_generator import build_substrate

ring = np.eye(8) + np.roll(np.eye(8), 1, axis=1) + np.roll(np.eye(8), -1, axis=1)
network = build_substrate("sigmoid", ring)

for state in [(0, 0, 0, 0, 0, 0, 0, 0), (1, 0, 0, 0, 0, 0, 0, 0)]:
    estimate = pyphi.estimate_analysis(network, state)
    print(estimate.equivalent_mechanisms, "of", estimate.mechanisms)
```

A *symmetry* maps each unit to one in the same state such that all connections and
transition probabilities remain unchanged. Probabilities are treated as equal if they differ
by at most a relative tolerance of $10^{-15}$, which accounts for rounding. If yours were
computed with larger errors, round them first, for example with `numpy.round(tpm, 12)`:
otherwise PyPhi computes each unit separately, and the rounding errors can determine whether a
$\varphi$ is positive. If all $n$ units are identical, there are $n!$ symmetries. PyPhi finds
at most $n - 1$ of them, from which the others follow by applying them sequentially.

To find them, PyPhi sorts the units into classes. At first, units are in the same class if
their states are the same, and so are the probabilities of their next states. Then it compares
how the units are connected with those of each class, divides the classes accordingly, and
repeats this until nothing changes. This is called color refinement. It then maps a unit to
another unit in its class, places both in singleton classes, and refines the classes again
until every unit has been assigned. Finally, it compares all probabilities. The same steps
produce a canonical ordering of the units that does not depend on how they are numbered, as in
programs that compare graphs
([McKay & Piperno, 2014](https://doi.org/10.1016/j.jsc.2013.09.003)). PyPhi uses this order
to choose among partitions or states that tie.

All values of $\varphi$ and $\Phi$ are the same as without this shortcut. If several partitions
have the same $\varphi$, another one of them can be shown.

If you use {doc}`your own functions </howto/extend>` for the measure, the partitions, or the
ties, PyPhi computes everything, because such a function may treat units differently. It does
the same with two settings that depend on how the units are numbered: the partitions of
`"DIRECTED_BIPARTITION_SEQUENTIAL"`, and `"PARTITION_LEX"` as a rule for tied states or purviews
of a mechanism. Symmetries that exchange the states of a unit, such as ON and OFF, are not used
either. To see all symmetries of a network, regardless of its state, use
{func}`~pyphi.automorphism.substrate_automorphisms`.

(faster-search)=
## Very large systems

**A partition with low $\varphi$.** With `mip_search="UPPER_BOUND"`, PyPhi looks for a
partition with low normalized $\varphi$ without proving that it is the minimum. Systems of up to
12 units are always searched exactly, because exact search takes no longer at those sizes.

$\varphi_s$ is the smaller of $\varphi_c$ and $\varphi_e$, so PyPhi looks for a partition with low
$\varphi_c$ and for one with low $\varphi_e$ separately. It starts from partitions that are
likely to be good and from random ones. The good ones divide the system where the connections
are weak in both directions, or in one of them. PyPhi improves each start step by step: it
merges two parts, moves a unit to another part, makes it a part of its own, or changes which
connections of a part are cut. At each step, it evaluates all of these moves and applies the
best one, or several of the best ones together, stopping when no further improvement is
possible.

The value that is minimized, `sia.partition_score`, is never below the true minimum for the
same specified state. {doc}`/howto/large-systems` shows how often it was above it in a test,
and how to use this search.

**The specified state.** A system of 20 units has a million states. For larger ones, PyPhi
does not compare all states, whichever search for the partition you choose. The specified cause
state is the most probable one. PyPhi finds it by eliminating one unit at a time, as for the
previous states of the background above, but with the maximum in place of the sum. The
specified effect state need not be the most probable one. However, a state with
probability $p$ cannot have more intrinsic specification than $p$ times the logarithm of the
number of states. PyPhi therefore examines the states in descending order of probability until
this upper bound falls below the best value found. If that does not happen within 64 states,
it refines the best candidate by changing individual units, and `sia.specified_state_certified`
is `False`.

(upper-bounds)=
## Upper bounds

How large can the quantities become? {mod}`pyphi.formalism.iit4.bounds` has functions for
the known limits, most of them from
[Zaeemzadeh & Tononi (2024)](https://doi.org/10.1371/journal.pcbi.1012323). For $n$ binary
units:

| Quantity | Upper bound | With 4 units |
| --- | --- | --- |
| $\varphi_d$ of a mechanism with $\lvert M \rvert$ units over a purview with $\lvert Z \rvert$ units | $\lvert M \rvert \lvert Z \rvert$ | 16 |
| $\varphi_s$ in the 2023 version | $n(n-1)$ | 12 |
| $\varphi_s$ in the 2026 version | the $g$ for which $g(2^g + 1) = n$ | 1.21 |
| The sum of $\varphi_d$ over all distinctions | $n^2\, 2^{n-1}$ | 128 |

The third row follows from the intrinsic-information requirement. A system cannot be both
fully differentiated and fully specific, so $\mathit{ii}(s)$ grows slowly with its size:

```{code-cell} python
from pyphi.formalism.iit4.bounds import intrinsic_information_upper_bound

{n: round(intrinsic_information_upper_bound(n).value, 2) for n in (2, 4, 8, 16)}
```

For the relations there is only a very loose limit that depends on size alone. If you have
the distinctions, {func}`~pyphi.formalism.iit4.bounds.big_phi_measured_bound` gives a much
closer limit on $\Phi$.

## Transition probabilities of macro units

To analyze a grouping of units, PyPhi needs the transition probabilities of the
groups. A macro unit's state depends on the states of its micro units over $\tau$ steps, so
in principle PyPhi must sum over all sequences of $\tau$ states of the network. But each
micro unit depends only on its own inputs, and the macro unit only on its own constituents.
The probability of a sequence is therefore a product of small tables, and PyPhi can sum over
the states of one unit at a time, beginning with the last step. The work depends on how many
units can affect the macro unit within $\tau$ steps, rather than on the size of the network.

The sums use exact integers, and each probability is rounded only once, at the end.
Otherwise, two mathematically equal probabilities could differ slightly, and a reducible system
could receive a tiny positive $\varphi_s$ instead of zero. Only if a table would need more than
$2^{18}$ integers does PyPhi use floating-point numbers instead.

## Where to go next

- {doc}`computational-complexity` for how long analyses take.
- {doc}`ties` for how IIT resolves ties.
- {doc}`/contributing` if you want to work on these algorithms.
