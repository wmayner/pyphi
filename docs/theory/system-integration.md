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

# System integrated information

Does a set of units exist as *one* system? Its **system integrated information**,
$\varphi_s$, measures how strong a candidate it is.

A system specifies a cause state and an effect state ({doc}`intrinsic-information`). The
integration postulate requires it to do so as one whole, rather than as separate parts. The
exclusion postulate then compares overlapping systems, and only the one with the highest
$\varphi_s$ remains.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
sia = pyphi.analyze(substrate, state, subset=("A", "B")).sia
```

The equation numbers on this page are those of
[Mayner, Marshall & Tononi (2026)](https://doi.org/10.3390/e28040410), unless the 2023
paper is mentioned.

## Integration: the minimum partition

To test whether a system is one whole, IIT cuts it into parts and asks how much less
probable the states that it specifies become.

**Cut the system.** Divide it into two or more parts, and cut the inputs, the outputs, or
both, of each part. Where a connection is cut, the unit that receives it responds to
noise instead: its probabilities are averaged over all states of the input, each counted
equally (Eq. 18). This is done for every possible partition $\theta$.

**Measure the loss.** Let $p$ be the probabilities of the whole system, and $p^{\theta}$
those after the cut. The loss for the effect state $s'_e$ and for the cause state $s'_c$ is
(Eqs. 19 and 20)

$$
\begin{aligned}
\varphi_e(\theta) &= p(s'_e \mid s) \;
  \log_2 \frac{p(s'_e \mid s)}{p^{\theta}(s'_e \mid s)}, \\[1ex]
\varphi_c(\theta) &= p(s'_c \mid s) \;
  \log_2 \frac{p(s \mid s'_c)}{p^{\theta}(s \mid s'_c)} .
\end{aligned}
$$

For the cause, the logarithm compares how likely the *current* state is after the cause
state. If a cut makes a state more likely, nothing is lost, and the value is zero (2023,
Eqs. 19 and 20).

**Find the weakest link.** The **minimum partition** (MIP) is the one that incurs the
smallest loss, relative to the number of connections that it cuts. The loss of a partition
is the smaller of $\varphi_c(\theta)$ and $\varphi_e(\theta)$. It is the minimum that counts
because of IIT's principle of minimal existence: nothing exists more than the least it exists.

```{code-cell} python
sia.partition
```

The minimum partition of the pair cuts one connection, from A to B. Without this
connection, the probability of the effect state falls from 0.972 to 0.860. So
$\varphi_e = 0.972 \times \log_2(0.972 / 0.860) = 0.172$.

$\varphi_s$ also cannot be higher than the intrinsic information of the system. It is the
smallest of the three values (Eq. 23), with $\varphi_c$ and $\varphi_e$ taken at the minimum
partition:

$$ \varphi_s = \min\{\varphi_c,\ \varphi_e,\ \mathit{ii}(s)\}. $$

```{code-cell} python
{
    "φ_c": round(float(sia.cause.phi), 3),
    "φ_e": round(float(sia.effect.phi), 3),
    "ii(s)": round(float(sia.intrinsic_information), 3),
    "φₛ": round(float(sia.phi), 3),
}
```

The values of $\varphi_c$ and $\varphi_e$ are the ones in Fig. 1D of the 2023 paper, where
$\varphi_s$ is the smaller of the two. Here the intrinsic information is smaller still.

**A single unit** has nothing to cut. It is a whole by definition, and its $\varphi_s$ is
its intrinsic information, $\mathit{ii}(s)$ (Eq. 14).

{doc}`../howto/read-result` lists the possible reasons for a $\varphi_s$ of zero, and how to
distinguish them.

(partition-capacity)=
### How partitions are compared

A partition that cuts many connections usually loses more than one that cuts few. Therefore,
the loss of each partition is divided by the maximum loss that any system could incur under
it (Eq. 21). For units with two states, this is the number of connections that the partition
cuts, $K(\theta)$:

$$
\text{score}(\theta) =
\frac{\min\{\varphi_c(\theta), \varphi_e(\theta)\}}{K(\theta)} .
$$

It counts connections that could exist, whether or not the substrate has them. PyPhi
extends this to units with more states: a connection from a unit with $k$ states counts
$\log_2 k$.

The partition with the lowest score is the minimum partition. The score is used only to
select it, so $\varphi_s$ itself is not divided by $K$. The intrinsic information is applied
after the partition has been chosen.

## Exclusion: which systems are complexes

Many overlapping sets of units can have positive $\varphi_s$. The exclusion postulate
states that a system is *definite*, so of the sets that overlap, only one exists as a
system in its own right. By the principle of maximal existence, it is the one that exists
the most. IIT finds these systems one at a time (2023, Eqs. 24–26):

1. The set with the highest $\varphi_s$ is a **complex**.
2. Every set that shares a unit with it is excluded.
3. Repeat with the sets that remain.

The example network has seven candidate sets:

```{code-cell} python
from itertools import combinations

candidates = {}
for size in (1, 2, 3):
    for units in combinations("ABC", size):
        phi_s = pyphi.analyze(substrate, state, subset=units, compute="sia").phi
        candidates["".join(units)] = round(float(phi_s), 4)

sorted(candidates.items(), key=lambda item: -item[1])
```

C is first, so it is a complex. That excludes the whole network, which contains C. Among
the sets that remain, the pair {A, B} is highest, so it is a complex too, even though a
set that contains it has a higher $\varphi_s$. (In the 2023 paper, the pair ranks above the
whole network, with 0.17 versus 0.13, because its definition of $\varphi_s$ omits intrinsic
information.)

{meth}`~pyphi.substrate.Substrate.complexes` does this for a whole network:

```{code-cell} python
for complex_ in substrate.complexes(state):
    print(complex_.unit_indices, round(float(complex_.phi), 4))
```

The same competition also decides the {doc}`grain <macro-units>` of the units, when
groups of units are considered as units themselves. The
{doc}`recursive exclusion tutorial <../tutorials/recursive-exclusion>` works through a
longer example.

The specified states, the minimum partition, and the complexes are all chosen by comparing
numbers. {doc}`ties` explains how IIT resolves ties when two candidates are equal, and
{doc}`../howto/tie-breaking` explains how to determine whether they are close.
