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

# How a network divides into complexes

{download}`Download this page as a Jupyter notebook <recursive-exclusion.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/recursive-exclusion.ipynb)

A network contains many sets of units that are integrated to some degree, and most of
them overlap. According to IIT, no unit can belong to two wholes at once, so only some
of these sets exist as one whole. They are called **complexes**. Finding them identifies
which units of a network form a single whole and which merely influence it from outside.

PyPhi finds them by *recursive exclusion* (Marshall et al., 2023). The set with the highest
system integrated information, $\varphi_s$, is a complex, everything that overlaps it is
excluded, and the same rule is applied again to the rest. (If overlapping sets tie for the
highest $\varphi_s$, {doc}`additional rules <../theory/ties>` break the tie.) This page
follows the procedure in a chain of four units. One of the two complexes overlaps a set of
units with a much higher $\varphi_s$. That can look like a mistake until you see why.

```{code-cell} python
:tags: [remove-cell, skip-execution]

import sys
from importlib.util import find_spec

if sys.version_info < (3, 13):
    raise RuntimeError("Select a Python 3.13 or newer kernel before running this notebook.")

if find_spec("pyphi") is None:
    %pip install "pyphi @ git+https://github.com/wmayner/pyphi.git@main"

import pyphi

if not hasattr(pyphi, "Unit"):
    raise RuntimeError("This notebook needs the PyPhi 2.0 preview. Use a fresh kernel with the installation above.")
```

## A chain of four units

Each unit excites its neighbors. A and B are strongly connected, B and C less so, and C and
D least. All four units are OFF:

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False


def probability_on(state):
    a, b, c, d = state
    return [
        0.05 + 0.05 * a + 0.60 * b,  # A
        0.05 + 0.05 * b + 0.60 * a + 0.30 * c,  # B
        0.05 + 0.05 * c + 0.30 * b + 0.15 * d,  # C
        0.05 + 0.05 * d + 0.15 * c,  # D
    ]


p_on = np.array([probability_on(state) for state in pyphi.utils.all_states(4)])
substrate = pyphi.Substrate(p_on, unit_labels=("A", "B", "C", "D"))
state = (0, 0, 0, 0)


def name(system):
    """The units of a system as one word, such as AB."""
    return substrate.unit_labels.label_string(system.unit_indices)
```

## Rank the candidates

Every set of units is a candidate, so this network has fifteen. A *system irreducibility
analysis*, `sia` for short, computes $\varphi_s$ for one of them:

```{code-cell} python
from itertools import combinations

phi_s = {
    units: float(substrate.sia(state, subset=units).phi)
    for size in (1, 2, 3, 4)
    for units in combinations("ABCD", size)
}
```

```{code-cell} python
---
mystnb:
  image:
    alt: 'Bar chart of φₛ for ten candidate systems, from the highest to the lowest.
      AB comes first and is a complex. BC, ABC, ABCD, and BCD follow and are excluded
      by AB. CD is next and is the second complex. The single units come last: AB
      excludes A and B, and CD excludes C and D.'
tags: [hide-input]
---
import matplotlib.pyplot as plt

GREY, COMPLEX = "#80858c", "#1a9e96"

ranking = sorted((units for units in phi_s if phi_s[units] > 0), key=phi_s.get, reverse=True)

fig, (members, values) = plt.subplots(
    1, 2, figsize=(6.5, 3.2), sharey=True, width_ratios=[1, 2.4]
)
winners = []
for row, units in enumerate(ranking):
    rivals = [winner for winner in winners if set(winner) & set(units)]
    if rivals:
        color, label = GREY, "excluded by " + "".join(rivals[0])
    else:
        color, label = COMPLEX, "complex"
        winners.append(units)
    columns = ["ABCD".index(unit) for unit in units]
    members.plot(columns, [row] * len(columns), color=color, lw=2, marker="o", ms=7)
    values.barh(row, phi_s[units], color=color, height=0.6, alpha=0.4 if rivals else 1)
    values.text(
        phi_s[units] + 0.002, row, label, color=color, va="center", fontsize=9,
        weight="normal" if rivals else "bold",
    )
members.set_xticks(range(4), "ABCD")
members.xaxis.tick_top()
members.set(xlim=(-0.4, 3.4), ylim=(len(ranking) - 0.5, -0.5))
values.set_xticks([0, 0.05, 0.1, 0.15], ["0", "0.05", "0.1", "0.15"])
values.set(xlim=(0, 0.18), xlabel="$\\varphi_s$ (ibits)")
for ax in (members, values):
    ax.grid(False)
    ax.tick_params(length=0, labelleft=False)
    ax.spines[:].set_visible(False)
fig.tight_layout(w_pad=0)
plt.show()
```

These are the ten candidates with a positive $\varphi_s$, from the highest to the lowest.
(The other five, such as {A, C}, leave out a unit in the middle of the chain. Nothing
connects their parts, so $\varphi_s$ is zero.) Proceeding down the list, a candidate is a
complex if it shares no unit with any complex ranked above it:

1. {A, B} is at the top, so it is a complex.
2. The next four all contain A or B. They are excluded.
3. {C, D} contains neither, so it is the second complex.
4. The four single units already belong to one of the two complexes. They are excluded too.

{meth}`~pyphi.substrate.Substrate.complexes` performs this entire procedure:

```{code-cell} python
complexes = substrate.complexes(state)

for complex_ in complexes:
    print(name(complex_), round(float(complex_.phi), 4))
```

## A complex can overlap a set with a higher φₛ

{B, C} has almost three times the $\varphi_s$ of {C, D}, and both contain C. Why isn't
{C, D} excluded? Because {B, C} was excluded first, by {A, B}. It does not exist as one whole,
and what does not exist cannot exclude anything else.

Thus, a candidate's $\varphi_s$ alone does not determine whether it is a complex. If its
$\varphi_s$ exceeds that of every overlapping candidate, it is guaranteed to be a complex.
If not, it can still be one, as here, so you need the full ranking evaluated by `complexes`.
Passing `subset=` to {func}`pyphi.analyze` analyzes the specified units without checking
whether they form a complex.

The `excluded` attribute of a complex lists every candidate that shares a unit with it,
including those already excluded by another complex. Only candidates with $\varphi_s = 0$ are
omitted:

```{code-cell} python
for system in complexes[1].excluded:
    print(name(system), round(system.phi, 4))
```

The first four have a higher $\varphi_s$ than {C, D}. It was {A, B} that excluded them.

## How clear was the outcome?

`exclusion_margin` is the difference in $\varphi_s$ between a complex and the highest-scoring
candidate that it directly excluded. That is {B, C} for the first complex, and C alone for
the second:

```{code-cell} python
for complex_ in complexes:
    print(name(complex_), round(complex_.exclusion_margin, 4))
```

If a margin is small, a slightly different network could have another complex. How small is
too small depends on how well you know the probabilities. To find out, change all of them at
random and see how often the network still divides into {A, B} and {C, D}:

```{code-cell} python
def share_unchanged(size, trials=60):
    """How often the network divides as before, with errors of up to `size`."""
    rng = np.random.default_rng(0)
    same = 0
    for _ in range(trials):
        errors = rng.uniform(-size, size, p_on.shape)
        noisy = pyphi.Substrate(np.clip(p_on + errors, 0, 1))
        same += [name(c) for c in noisy.complexes(state)] == ["AB", "CD"]
    return same / trials


for size in (0.01, 0.02, 0.05):
    print(size, f"{share_unchanged(size):.0%}")
```

So the result is reliable if the probabilities are accurate to within 0.01, and uncertain if
they can be off by 0.05. (Sixty trials give only rough percentages. With a thousand, they are
100%, 95%, and 65%.) For a network that was estimated from data, {doc}`../howto/estimate-from-data`
shows how to do this with the uncertainty of the estimate.
If a margin is practically zero, {doc}`../howto/tie-breaking` explains what to do. If two
overlapping sets tie in both $\varphi_s$ and $\Phi$, neither is a complex, and
`substrate.complexes(state).ties` lists them.

## The division depends on the state

When its units are in another state, the same chain can divide in another way. Here are its
sixteen states, sorted by how it divides. A capital letter means that the unit is ON:

```{code-cell} python
states_with = {}
for some_state in pyphi.utils.all_states(4):
    division = " + ".join(sorted(name(c) for c in substrate.complexes(some_state)))
    letters = [u if on else u.lower() for u, on in zip("ABCD", some_state)]
    states_with.setdefault(division, []).append("".join(letters))

for division, states in states_with.items():
    print(f"{division}:", *states)
```

A and B always form a complex. C and D form one together in only five states: whenever both
are OFF, and in *ABcD*. In the other eleven, one of them has a higher $\varphi_s$ on its own
than the pair does, so each forms its own complex. The current state alters how certain the
next state is, and with it the $\varphi_s$ of every set of units ({doc}`network-architectures`
provides an example). A complex is therefore always a set of units in a particular state.

## With your own network

- **Give PyPhi the whole network.** A set of units that you omit cannot exclude another.
  `complexes` takes a few minutes for twelve units ({doc}`../howto/estimate-cost`). In a
  much larger network, you can't compare all the sets, and therefore can't determine which of
  them are complexes. You can only measure how strong a candidate a set is and rule out those
  with $\varphi_s = 0$.
- **Repeat the analysis in several states,** such as those that the network visits during
  simulation ({doc}`../howto/dynamics`).
- **Report how clear the outcome is:** the margins, and how often the complexes stay the same
  when the probabilities are perturbed within their range of uncertainty.

## Next steps

- {doc}`network-architectures` finds the complexes of networks from the IIT 4.0 paper and
  compares their structures.
- {doc}`../howto/grain-search` also considers groups of units as single units.
- Marshall et al. (2023) divide a network of eight units into three complexes in the same
  way. To try it, use `pyphi.examples.marshall_2023_fig3_substrate()`.

## References

- Albantakis L, Barbosa L, Findlay G, et al. (2023). Integrated information theory (IIT)
  4.0. *PLOS Computational Biology* 19(10): e1011465.
  <https://doi.org/10.1371/journal.pcbi.1011465>. See Eqs. 24–26.
- Marshall W, Grasso M, Mayner WGP, et al. (2023). System integrated information. *Entropy*
  25(2): 334. <https://doi.org/10.3390/e25020334>. See Section 2.4 and Algorithm A1.
