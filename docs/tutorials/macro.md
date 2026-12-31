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

# Find the grain at which a system exists

{download}`Download this page as a Jupyter notebook <macro.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/macro.ipynb)

Are two neurons that work closely together two units, or one? Is a time step one
millisecond long, or ten? These are questions about a system's **grain**: what its
units are, and how long each time step lasts. A unit that is made of smaller ones, or that
takes several time steps as one, is called a **macro unit** ({doc}`../theory/macro-units`).

The same neurons can form many different systems, depending on how you group them. Which one
exists is decided by two comparisons of their $\varphi_s$:

1. **Which groups may count as one unit?** Only groups that hold together by themselves. Take
   the members of a group as a system of separate units. Its $\varphi_s$ has to be higher than
   that of any other system that can be built from the same members, out of single units or
   smaller groups. The whole group as one unit is not compared yet.
2. **Which system exists?** A group that passes can be one unit in several ways. For example,
   it could be ON when all of its members are ON, or when at least one is. Each way makes a
   different system. All of these systems compete, along with systems composed of single units.
   The highest $\varphi_s$ wins, and it excludes all other systems that share units with it
   ({doc}`recursive-exclusion`). Ties have their own rule ({ref}`an example <ties-between-grains>`).

This page carries out both comparisons in small networks, first for groups of units and then for
time steps. The last part is for readers of Marshall et al. (2026), the paper that describes
the method. The paper uses an earlier definition of $\varphi_s$, which changes some of the answers.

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

```{code-cell} python
:tags: [remove-cell]

# The drawings of the three networks
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from scipy.spatial import ConvexHull

GREY, DARK = "#80858c", "#33383d"

# Position of each unit, and strength of each connection
drawings = {
    "One pair": (
        {"A": (-0.8, 0), "B": (0.8, 0)},
        {"AB": 0.45, "BA": 0.45, "AA": 0.2, "BB": 0.2},
    ),
    "Two pairs": (
        {"A": (-1.3, 0.65), "B": (-1.3, -0.65), "C": (1.3, 0.65), "D": (1.3, -0.65)},
        {"AB": 0.1, "BA": 0.1, "CD": 0.1, "DC": 0.1}
        | {i + j: 0.4 for i, j in ("AC", "AD", "BC", "BD", "CA", "CB", "DA", "DB")},
    ),
    "Two circuits": (
        {"A": (-1.2, -0.35), "B": (-2, -0.9), "C": (-1.2, 0.75), "D": (-2.7, 0.75),
         "E": (1.2, 0.35), "F": (2, 0.9), "G": (1.2, -0.75), "H": (2.7, -0.75)},
        {"AC": 0.48, "BC": 0.48, "CD": 0.85, "DA": 0.1, "DB": 0.1, "CE": 0.8, "CF": 0.8,
         "EG": 0.48, "FG": 0.48, "GH": 0.85, "HE": 0.1, "HF": 0.1, "GA": 0.8, "GB": 0.8},
    ),
}


def draw(name, groupings, on=False, inches=0.875):
    """Draw a network once for each way of grouping its units.

    `groupings` maps the title of each drawing to the groups that it outlines. The
    units are dark if they are ON. `inches` is the size of one unit of length.
    """
    place, connections = drawings[name]
    loops = any(i == j for i, j in connections)
    width, height = (max(abs(xy[k]) for xy in place.values()) + 0.6 for k in (0, 1))
    width += 0.4 * loops
    size = (2 * width * inches * len(groupings), 2 * height * inches + 0.3)
    fig, axes = plt.subplots(1, len(groupings), figsize=size, squeeze=False)
    circle = np.linspace(0, 2 * np.pi, 60)
    disc = 0.42 * np.column_stack([np.cos(circle), np.sin(circle)])
    for ax, (title, groups) in zip(axes[0], groupings.items()):
        for group in groups:
            points = np.concatenate([np.array(place[u]) + disc for u in group])
            outline = points[ConvexHull(points).vertices]
            ax.add_patch(
                Polygon(outline, fill=False, edgecolor=GREY, lw=1.2, ls=(0, (4, 3)))
            )
        for (i, j), strength in connections.items():
            ends, bend, gap = (place[i], place[j]), 0.12, 16 * inches
            if i == j:  # a loop on the outer side of the unit
                side = np.sign(place[i][0])
                ends = [(place[i][0] + 0.24 * side, y) for y in (0.17, -0.17)]
                bend, gap = -1.9 * side, 0
            ax.add_patch(FancyArrowPatch(
                *ends, arrowstyle="-|>", mutation_scale=10, shrinkA=gap, shrinkB=gap,
                connectionstyle=f"arc3,rad={bend}", color=GREY, lw=0.5 + 1.8 * strength,
                alpha=min(1, 0.3 + strength),
            ))
        for u, xy in place.items():
            ax.add_patch(Circle(xy, 0.27, facecolor=DARK if on else "white",
                                edgecolor=GREY, lw=1.2, zorder=3))
            ax.text(*xy, u, ha="center", va="center_baseline", zorder=4, fontsize=9,
                    color="white" if on else DARK)
        ax.set(xlim=(-width, width), ylim=(-height, height), aspect="equal")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout(w_pad=0)
    plt.show()
```

## Two units, or one?

The first network has two units, A and B. The probability that a unit is ON in the next step
is 0.1, plus 0.2 if it is ON now, plus the strength of their *coupling* if the other unit is
ON now. At the moment, both are ON:

```{code-cell} python
---
mystnb:
  image:
    alt: Two units, A and B, both dark, with an arrow in each direction. Each unit
      also has an arrow to itself.
tags: [remove-input]
---
draw("One pair", {"": []}, on=True)
```

```{code-cell} python
import numpy as np
import pandas as pd
import pyphi
from pyphi.macro import MacroSystem, MacroUnit

pyphi.config.progress_bars = False


def network(probability_on, labels):
    """Make a substrate, given each unit's probability of being ON next."""
    states = pyphi.utils.all_states(len(labels))
    tpm = np.array([probability_on(state) for state in states])
    return pyphi.Substrate(tpm, unit_labels=labels)


def pair(coupling):
    def probability_on(state):
        a, b = state
        return [0.1 + 0.2 * a + coupling * b, 0.1 + 0.2 * b + coupling * a]

    return network(probability_on, "AB")


def phi_s(systems):
    """φₛ of each system, from its system irreducibility analysis (SIA)."""
    values = {name: float(system.sia().phi) for name, system in systems.items()}
    return pd.Series(values, name="φₛ").round(4)


networks = {
    "Weak coupling (0.1)": pair(0.1),
    "Medium coupling (0.3)": pair(0.3),
    "Strong coupling (0.5)": pair(0.5),
}
both_on = (1, 1)
```

### First comparison: may the pair count as one unit?

Besides the pair itself, only two systems can be built from its members, A alone and B alone:

```{code-cell} python
pd.DataFrame({
    name: phi_s({
        "A and B": pyphi.System(substrate, both_on),
        "A": pyphi.System(substrate, both_on, subset=("A",)),
        "B": pyphi.System(substrate, both_on, subset=("B",)),
    })
    for name, substrate in networks.items()
})
```

With the weak coupling, each unit alone has a higher $\varphi_s$ than both together. The pair
does not hold together, so it cannot count as one unit. A and B are two separate complexes.

With the medium and the strong coupling, the pair passes. It *may* now count as one unit, and
the second comparison decides whether it does.

### Second comparison: which system exists?

To describe A and B as a single unit, you have to specify when that unit is ON. This rule is
its **mapping**. It lists the state of the unit for each state of A and B, in the order
00, 10, 01, 11. Here are three mappings, next to A and B as separate units. The `constituents`
are the members of the unit, by their position in the network. With `update_grain=1`, one step
of the unit is one step of the network. `MacroSystem.from_micro` builds a system from the
network, the units, and the current state:

```{code-cell} python
both, at_least_one, first = (0, 0, 0, 1), (0, 1, 1, 1), (0, 1, 0, 1)
mappings = {
    "ON if both are ON": both,
    "ON if at least one is ON": at_least_one,
    "ON if A is ON": first,
}


def as_one_unit(substrate, mapping, state=both_on):
    unit = MacroUnit(constituents=(0, 1), update_grain=1, mapping=mapping)
    return MacroSystem.from_micro(substrate, [unit], state)


pd.DataFrame({
    name: phi_s({
        "Two units": pyphi.System(networks[name], both_on),
        **{
            f"One unit, {rule}": as_one_unit(networks[name], mapping)
            for rule, mapping in mappings.items()
        },
    })
    for name in ("Medium coupling (0.3)", "Strong coupling (0.5)")
})
```

With the medium coupling, the pair exists as one unit, which is ON if at least one of its members
is. With the strong coupling, it exists as a system of two units. The mapping is not yours to
choose: each one defines a different system, and the highest $\varphi_s$ determines which exists.

### Why the mapping matters

The probabilities of the new unit are averages over the states of its members. Several of these
states can count as the same state of the unit, and each of them has the same weight. This is how
likely the unit is to be ON next, with the medium coupling:

```{code-cell} python
for rule, mapping in mappings.items():
    unit = as_one_unit(networks["Medium coupling (0.3)"], mapping)
    after_off, after_on = np.asarray(unit.substrate.tpm)[:, 0]
    print(f"{rule}: {after_on:.0%} after ON, {after_off:.0%} after OFF")
```

The state of the unit makes the biggest difference to its next state if one member is enough. With
the other two mappings, it makes less of a difference, and this limits their $\varphi_s$.

The first two mappings count how many of the units are ON, and the paper calls this
**coarse-graining**. The third one reads only A. It treats the pair as a **black box**, of which
nothing but the output is visible from outside. This is not the same as A alone: B is part of the
unit, so both states of B count. For A alone, B is outside. For the effect of A, it stays ON, and
for the cause, its previous states are weighted by how likely they were.

### Let PyPhi search

You don't have to make these comparisons yourself. With `grains=True`, PyPhi finds the groups
that may count as units, tries coarse-grainings and black boxes, and compares the systems. The
result is a sequence of complexes. The `macro_units` of a complex are all of its units, including
single units of the network. `describe`, a small function in the hidden cell, formats them for
display:

```{code-cell} python
:tags: [hide-input]

RULES = {
    (0, 1): "",
    both: " (ON if both are ON)",
    at_least_one: " (ON if at least one is ON)",
    first: " (ON if the first is ON)",
    (0, 0, 1, 1): " (ON if the second is ON)",
    (0, 1, 1, 0): " (ON if exactly one is ON)",
}


def describe(units, labels):
    """The members of each unit, and when it is ON."""
    return ", ".join(
        "".join(labels[i] for i in unit.constituents)
        + RULES.get(unit.mapping, f" (mapping {unit.mapping})")
        for unit in units
    )
```

```{code-cell} python
for name, substrate in networks.items():
    print(name)
    for complex_ in pyphi.analyze(substrate, both_on, grains=True):
        units = describe(complex_.macro_units, "AB")
        print("  ", round(float(complex_.phi), 4), units)
```

These are the three possible answers: two separate systems, one unit, or one system of two units.

If you only want to know whether one particular group may count as a unit, use
{func}`~pyphi.macro.is_intrinsic_unit`. It makes the first comparison for this group. Its name comes
from the paper, which calls the units of a complex its *intrinsic units*:

```{code-cell} python
unit = MacroUnit(constituents=(0, 1), update_grain=1, mapping=at_least_one)
for name, substrate in networks.items():
    verdict = pyphi.macro.is_intrinsic_unit(substrate, unit, both_on)
    print(f"{name}: {verdict.valid}")
```

(coupling-strength)=
### How strong does the coupling have to be?

The three couplings are examples. This figure shows the whole range from 0 to 0.7, where both units
would be certain to stay ON:

```{code-cell} python
---
mystnb:
  image:
    alt: Line plot of φₛ against the coupling, from 0 to 0.7. The curve of A alone
      falls slowly from 0.18 and drops to zero at the end. The curve of two units
      rises from zero to 0.66 at a coupling of 0.49 and then falls to zero. The curve
      of one unit rises from 0.19 to 0.38 at 0.24 and then falls to 0.14, apart from
      a small rise near 0.6. It is dashed up to a coupling of 0.2. The highest solid
      curve is thick (A alone up to 0.2, one unit up to 0.33, two units up to 0.61,
      and one unit again after that), as labeled above the curves.
tags: [hide-input]
---
from itertools import pairwise

import matplotlib.pyplot as plt

coupling = np.linspace(0, 0.695, 140)
substrates = [pair(strength) for strength in coupling]
exactly_one = (0, 1, 1, 0)


def curve(make_system):
    return np.array([float(make_system(s).sia().phi) for s in substrates])


def one_unit(mapping):
    return curve(lambda s: as_one_unit(s, mapping))


alone = curve(lambda s: pyphi.System(s, both_on, subset=("A",)))
two = curve(lambda s: pyphi.System(s, both_on))
one = np.max([one_unit(m) for m in (both, at_least_one, exactly_one, first)], axis=0)

passes = two > alone
winner = np.select([~passes, one > two], ["alone", "one"], "two")

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for name, values, color, label, place in [
    ("alone", alone, "#80858c", "A alone", (0.36, 0.09)),
    ("one", one, "C1", "One unit,\nbest mapping", (0.1, 0.42)),
    ("two", two, "C0", "Two units", (0.36, 0.55)),
]:
    allowed = passes | (name != "one")
    ax.plot(coupling, np.where(allowed, values, np.nan), color=color, lw=1.2)
    ax.plot(coupling, np.where(allowed, np.nan, values), color=color, lw=1.2, ls="--")
    ax.plot(coupling, np.where(winner == name, values, np.nan), color=color, lw=4)
    ax.text(*place, label, color=color, ha="center", va="center")

borders = [0, *coupling[1:][winner[1:] != winner[:-1]], 0.7]
answers = ["A and B\nseparately", "one\nunit", "one system\nof two units", "one\nunit"]
for (left, right), answer in zip(pairwise(borders), answers, strict=True):
    ax.axvline(left, color="#80858c", lw=0.6)
    ax.text((left + right) / 2, 0.77, answer, ha="center", va="center", fontsize=9)
ax.set(xlabel="Coupling", ylabel=r"$\varphi_s$ (ibits)", xlim=(0, 0.7), ylim=(0, 0.85))
plt.show()
```

The thick line is the $\varphi_s$ of the system that exists. Up to a coupling of about 0.2, each unit
exists on its own. From there to about 0.33, the pair is one unit, and then one system of two units.
From about 0.61, it is one unit again.

Why do the curves rise and fall? $\varphi_s$ cannot exceed either of two limits
({doc}`../theory/system-integration`):

- **How much difference the system makes to itself.** If it has several units, what counts is how much of
  this would be lost by cutting the connections between them. A single unit cannot be cut, so all of its
  influence on itself counts. This is its *specification*.
- **How many alternatives the system has.** This is its *differentiation*. It is low if there is hardly
  any doubt about what the system does next, or about what it did before.

The next figure shows both limits as thin lines. $\varphi_s$, the thick line, follows the lower one. As
one unit, the pair is ON here if at least one of its members is:

```{code-cell} python
---
mystnb:
  image:
    alt: Three line plots against the coupling, for A alone, for the pair as one unit,
      and for the pair as two units. Each shows φₛ and its two limits, and φₛ is always
      equal to the lower one. For the pair, the limit set by the difference rises,
      and the one set by the alternatives falls. They cross at a coupling of 0.24
      for one unit and at 0.49, at a higher value, for two units. For A alone, the
      limit set by the difference is low and falls slightly.
tags: [hide-input]
---
systems = {
    "A alone": (lambda s: pyphi.System(s, both_on, subset=("A",)), "#80858c"),
    "One unit": (lambda s: as_one_unit(s, at_least_one), "C1"),
    "Two units": (lambda s: pyphi.System(s, both_on), "C0"),
}
places = {
    "Alternatives": [(0.3, 0.75), (0.04, 0.56), (0.02, 0.91)],
    "Difference": [(0.3, 0.2), (0.33, 0.63), (0.44, 0.87)],
}

fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.9), sharex=True, sharey=True)
for i, (ax, (name, (make_system, color))) in enumerate(
    zip(axes, systems.items(), strict=True)
):
    # Without any coupling, two units aren't connected and have no limits.
    sias = [make_system(s).sia() for s in substrates[1:]]
    limits = {
        "Alternatives": [min(sia.intrinsic_differentiation.values()) for sia in sias],
        "Difference": [min(sia.cause.phi, sia.effect.phi) for sia in sias],
    }
    ax.plot(coupling[1:], [sia.phi for sia in sias], color=color, lw=6, alpha=0.45)
    for limit, values in limits.items():
        ax.plot(coupling[1:], values, color="#80858c", lw=1.5)
        ax.text(*places[limit][i], limit, fontsize=9)
    ax.set_title(name, fontsize=10, color=color)
axes[0].set(ylabel="ibits", xlim=(0, 0.7), ylim=(0, 1))
axes[1].set(xlabel="Coupling")
fig.tight_layout()
plt.show()
```

With a stronger coupling, the pair makes more of a difference to itself. But when both units are almost
certain to stay ON, there are few alternatives left. $\varphi_s$ is highest where the two limits cross.
One unit has only two states, so it has fewer alternatives than two units, which have four. Its limits
cross at a coupling of 0.24, and those of two units at 0.49. This is why a stronger coupling favors two
units.

For A alone, the first limit falls. The more B does to turn A ON, the less it matters whether A was ON
before.

Close to 0.7, two units have hardly any alternatives left either. The pair then does better as a unit
that is ON if *exactly* one of its members is, which is the best mapping from a coupling of about 0.57.
This unit is OFF now, but it would be OFF, too, if both members were OFF. Its next state is therefore
less certain. With a coupling of 0.65, it stays OFF with a probability of 86%, while both units stay ON
with 90%.

The boundaries between these regimes depend on all the probabilities of the network, so they will
differ in yours.

The first figure also shows why the first comparison is needed. The curve of one unit is dashed where
the pair may not count as one. Without this rule, even two units that are not connected at all would
exist as one unit, because its $\varphi_s$ would be higher than that of each unit alone.

The answer depends on the state, too. If only A is ON, the pair with the medium coupling fails the
first comparison, because A alone has a higher $\varphi_s$ than both together. So A and B are two
separate systems again:

```{code-cell} python
only_a_on = (1, 0)
both_together = pyphi.System(pair(0.3), only_a_on).sia()
print("A and B together:", round(float(both_together.phi), 4))
for complex_ in pyphi.analyze(pair(0.3), only_a_on, grains=True):
    units = describe(complex_.macro_units, "AB")
    print("Complex:", round(float(complex_.phi), 4), units)
```

## Two pairs

In the next network, two pairs drive each other. The units of one pair are likely to turn ON
only when *both* units of the other pair are ON. Within a pair, the connections are weak (thin
arrows). A unit's influence on itself is even weaker, so it is not drawn. All units are OFF:

```{code-cell} python
---
mystnb:
  image:
    alt: Four white units. A and B are on the left and C and D on the right, each
      pair in a dashed outline. The arrows between the pairs are thicker than those
      within them.
tags: [remove-input]
---
draw("Two pairs", {"": ["AB", "CD"]})
```

```{code-cell} python
def pairs(state, response=0.80):
    """A and C respond to the other pair this strongly, B and D with 0.80."""
    a, b, c, d = state
    return [
        0.05 + 0.01 * a + 0.10 * b + response * (c and d),  # A
        0.05 + 0.10 * a + 0.01 * b + 0.80 * (c and d),  # B
        0.05 + 0.01 * c + 0.10 * d + response * (a and b),  # C
        0.05 + 0.10 * c + 0.01 * d + 0.80 * (a and b),  # D
    ]


two_pairs = network(pairs, "ABCD")
all_off = (0, 0, 0, 0)

for complex_ in two_pairs.complexes(all_off):
    print("Complex:", "".join(complex_.unit_labels))

phi_s({
    "A": pyphi.System(two_pairs, all_off, subset=("A",)),
    "A and B": pyphi.System(two_pairs, all_off, subset=("A", "B")),
    "All four units": pyphi.System(two_pairs, all_off),
}).to_frame()
```

If each unit is treated individually, the network splits into two complexes, one for each pair,
even though the connections between the pairs are the strongest. A single unit makes hardly any
difference to the rest of the network: while all units are OFF, the other pair would not respond
if only one unit were ON. So little would be lost if one unit of each pair no longer reached the
others. The $\varphi_s$ of all four units measures the loss at this weakest point, so it is low.

What if a pair can also be one unit? Each pair passes the first comparison, although a coupling of
0.1 was too weak for that in the first network. What matters is not the coupling strength alone,
but the comparison with A alone and B alone. Here, both have almost no $\varphi_s$, because they
hardly depend on their own state (0.01, instead of 0.2 in the first network).

```{code-cell} python
result = pyphi.analyze(two_pairs, all_off, grains=True)
best = result.maximal_complex
print(round(float(best.phi), 4), describe(best.macro_units, "ABCD"))

pairs_as_two_units = MacroSystem.from_micro(two_pairs, best.macro_units, all_off)
if_cd_off, if_cd_on = np.asarray(pairs_as_two_units.substrate.tpm)[[0, 2], 0]
print(f"AB turns ON: {if_cd_on:.0%} if CD is ON, {if_cd_off:.0%} if CD is OFF")
```

Now the whole network is one complex, made of two units. Its $\varphi_s$ is almost five times
as high as that of either pair on its own, because a pair as one unit does make a difference to the
other one.

(ties-between-grains)=
### Look for ties before you report a result

Four other systems have a higher $\varphi_s$ than this complex, but they tie with each other:

```{code-cell} python
for group in result.ties:
    for system in group:
        phi = round(float(system.sia().phi), 4)
        print(phi, describe(system.macro_units, "ABCD"))
```

Each of them reads only one unit of each pair. The two units of a pair are exactly alike here, so
the four systems have the same $\varphi_s$. The one with the highest $\Phi$ would then win, but that
is the same for all four, too. A complex has to be one definite system, so none of them is one, and
the best system without a rival takes their place (Albantakis et al., 2023, S1 Text).

Real units are hardly ever exactly alike. If A and C respond to the other pair just a little less
strongly than B and D, the tie is gone, and one of the four is the complex:

```{code-cell} python
uneven = network(lambda state: pairs(state, response=0.79), "ABCD")
result = pyphi.analyze(uneven, all_off, grains=True)
best = result.maximal_complex
print(round(float(best.phi), 4), describe(best.macro_units, "ABCD"))
print("Ties:", len(result.ties), "| Margin:", round(best.exclusion_margin, 4))

rival = max(best.excluded, key=lambda system: system.phi)
print("Next best:", round(float(rival.phi), 4), describe(rival.macro_units, "ABCD"))
```

The decision is close, though. The `exclusion_margin` is the difference in $\varphi_s$ between
the complex and the highest-scoring excluded system. So look at both: `result.ties` lists only
systems that are equal, and a small margin shows that two are nearly equal. In either case, a
tiny difference between units could change the answer, so report the rivals along with the complex.

## One step, or several?

The same question arises for time. Take a single unit that changes its state with a probability
of only 10% in each step, and that is ON at the moment. What if several of these steps count as
one? The first comparison is not needed here, because a single unit has no smaller parts.

```{code-cell} python
def over(steps, change=0.1):
    """A unit that is ON, with several steps of the network as one step."""
    substrate = pyphi.Substrate([[change], [1 - change]], unit_labels="A")
    mapping = pyphi.macro.blackbox(1, update_grain=steps, output_constituents=(0,))
    unit = MacroUnit(constituents=(0,), update_grain=steps, mapping=mapping)
    return MacroSystem.from_micro(substrate, [unit], [(1,)] * steps)
```

The state of the system is now a list with one state for each step, from the oldest to the current
one. {func}`~pyphi.macro.blackbox` makes a mapping that reads only the last of them, for a group
that has just one member here. Other mappings can use all steps, for example "ON if the unit was ON
in most of them".

```{code-cell} python
---
mystnb:
  image:
    alt: Line plot against the number of steps of the network in one step of the unit,
      from one to eight. The limit set by the alternatives rises from 0.15 to 0.78.
      The limit set by the difference falls from 0.76 to 0.13. φₛ follows the lower
      of the two. It rises from 0.15 to 0.40 at three steps, and then falls to 0.13.
tags: [hide-input]
---
steps = range(1, 9)
sias = [over(n).sia() for n in steps]
curves = {
    "Alternatives": [min(sia.intrinsic_differentiation.values()) for sia in sias],
    "Difference": [min(sia.intrinsic_specification.values()) for sia in sias],
}

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.plot(steps, [sia.phi for sia in sias], lw=6, alpha=0.45, marker="o")
ax.text(3.15, 0.31, r"$\varphi_s$", color="C0", fontsize=12)
for name, values in curves.items():
    ax.plot(steps, values, color="#80858c", lw=1.5, marker="o", ms=4)
    ax.text(8.2, values[-1], name, va="center")
ax.set(xlabel="Steps of the network in one step of the unit", ylabel="ibits", ylim=0)
plt.show()
```

These are the same two limits as before. Over one step, the unit is ON again with a probability of 90%,
so it has few alternatives. Over many steps, it could be in either state, but its state now makes hardly
any difference to that later one. $\varphi_s$ is highest near the point where the limits cross, at three
steps.

The best number of steps depends on how fast the unit changes:

```{code-cell} python
for change in (0.05, 0.1, 0.2):
    phis = {steps: float(over(steps, change).sia().phi) for steps in range(1, 11)}
    best = max(phis, key=phis.get)
    print(f"{change:.0%} per step: best over {best} step(s), φₛ = {phis[best]:.2f}")
```

PyPhi finds this grain automatically if the search is allowed to group multiple steps into one.
It then requires the recent states of the network, one for each step, oldest first. For your own
network, pass the sequence of states it visited:

```{code-cell} python
slow_unit = pyphi.Substrate([[0.1], [0.9]], unit_labels="A")
bounds = pyphi.macro.SearchBounds(max_update_grain=5)
best = pyphi.analyze(slow_unit, [(1,)] * 5, grains=bounds).maximal_complex
print(round(float(best.phi), 4), "over", best.macro_units[0].update_grain, "steps")
```

If the best number of steps is the largest one that you allowed, allow more. In a network with
several units, each of them can have its own number of steps.

## What the examples show

- Two units may count as one only if they hold together: as a system, they need a higher
  $\varphi_s$ than each of them alone. How strong their coupling has to be for that depends on the
  other probabilities and on the state.
- A pair that holds together is not always a single unit. In the first network, it was one unit
  with the medium coupling, and a system of two units with the strong one. Nobody has to choose:
  the highest $\varphi_s$ decides, unless several systems tie for it.
- The grain also determines the system's boundaries. The two pairs form two complexes when each
  unit is treated individually, and one complex when each pair forms a macro unit.
- Longer steps can raise $\varphi_s$, but only up to a point. After that, the current state of a
  unit carries too little information about the next state.

## With your own network

- **Start with the finest grain that you can describe:** the smallest units and the shortest time
  step. PyPhi can join units and steps, but it cannot split them.
- **Count the systems before you search** ({ref}`how to <cost-of-a-grain-search>`). Their number grows
  extremely fast with the size of the network. With the default limits, a search takes less than a
  second for four units and more than a minute for some networks of eight.
- **Let PyPhi make both comparisons** with `grains=True`. By default, the search considers groups of
  up to four units, and time steps no longer than a single step of the network.
  {class}`~pyphi.macro.SearchBounds` allows larger groups, longer steps, and more mappings.
- **Repeat the search in several states.** A pair can be one unit in one state and two separate
  systems in another.
- **Repeat it for other probabilities, too,** if yours are estimates. In the network with two pairs, a
  change of 0.01 led to another complex. {doc}`../howto/estimate-from-data` shows how to draw networks
  that are compatible with your data.
- **Report how clear the answer is, and how far you searched:** the ties, the margin, and the limits
  of the search. With larger groups, longer steps, or more mappings, PyPhi can find another system.

{doc}`../howto/grain-search` is the guide to these searches. It also shows how to get the Φ-structure
of the system that you found. {doc}`../theory/macro-units` explains the rules behind them.

## For readers of the paper

Marshall et al. (2026) work through three networks. The first one is a pair with different
probabilities from the one above, and the second is the network with two pairs.

### Two circuits

The third network of the paper has two identical halves of four units, and all units are ON. A
and B receive the output of the other half. If either of them was ON, C turns ON, and C is the
output of its own half. D receives C and feeds back to A and B. The weakest connections, of 0.05
or less, are not drawn:

```{code-cell} python
---
mystnb:
  image:
    alt: The same network twice, with eight dark units in two halves. A and B have
      arrows to C, C has one to D, and D has thin ones back to A and B. E, F, G, and
      H are connected in the same way. Thick arrows lead from C to E and F, and from
      G to A and B. On the left, a dashed outline surrounds each half. On the right,
      dashed outlines surround A with B, E with F, C alone, and G alone.
tags: [remove-input]
---
draw(
    "Two circuits",
    {
        "The paper's units: two halves": ["ABCD", "EFGH"],
        "The units that PyPhi finds": ["AB", "EF", "C", "G"],
    },
    on=True,
    inches=0.535,
)
```

```{code-cell} python
def half(state, other_output):
    a, b, c, d = state
    return [
        0.01 + 0.01 * a + 0.05 * b + 0.10 * d + 0.80 * other_output,  # A
        0.01 + 0.05 * a + 0.01 * b + 0.10 * d + 0.80 * other_output,  # B
        0.01 + 0.01 * c + 0.85 * (a or b) + 0.10 * (a and b),  # C
        0.01 + 0.01 * d + 0.05 * (a + b) + 0.85 * c,  # D
    ]


def circuits(state):
    left, right = state[:4], state[4:]
    return half(left, right[2]) + half(right, left[2])


two_circuits = network(circuits, "ABCDEFGH")
all_on = (1, 1, 1, 1, 1, 1, 1, 1)
```

The paper takes each half as one unit. From outside, only its output matters, so this unit is a
black box that reads C or G. A signal needs two steps from one output to the other, so one step
of the unit is two steps of the network. PyPhi confirms that this system has a higher $\varphi_s$
than any set of single units. But another system does better, with A and B as one unit, E and F as
another, and C and G as single units. D and H are excluded from it:

```{code-cell} python
half_as_unit = pyphi.macro.blackbox(4, update_grain=2, output_constituents=(2,))
halves = [
    MacroUnit(constituents=members, update_grain=2, mapping=half_as_unit)
    for members in [(0, 1, 2, 3), (4, 5, 6, 7)]
]
smaller_units = [
    MacroUnit(constituents=members, update_grain=1, mapping=at_least_one)
    for members in [(0, 1), (4, 5)]
] + [MacroUnit(constituents=(i,), update_grain=1, mapping=(0, 1)) for i in (2, 6)]

circuit_systems = {
    # None of the 255 sets of single units has a higher φₛ than this one
    "Single units A, C, E and G": pyphi.System(
        two_circuits, all_on, subset=("A", "C", "E", "G")
    ),
    "Two halves": MacroSystem.from_micro(two_circuits, halves, [all_on, all_on]),
    "AB, EF, C and G": MacroSystem.from_micro(two_circuits, smaller_units, all_on),
}
phi_s(circuit_systems).to_frame()
```

The two halves also fail the first comparison. If a group fails, {func}`~pyphi.macro.is_intrinsic_unit`
returns the best other system that can be built from its members as the `witness`:

```{code-cell} python
bounds = pyphi.macro.SearchBounds(max_update_grain=2)
verdict = pyphi.macro.is_intrinsic_unit(
    two_circuits, halves[0], [all_on, all_on], bounds=bounds
)
print("May count as one unit:", verdict.valid)
print("As separate units:", round(verdict.phi, 4))
print("Best other system:", round(verdict.witness_phi, 4))
print([unit.constituents for unit in verdict.witness.macro_units])
```

As separate units, A, B, C, and D have a $\varphi_s$ of 0.03. With A and B as one unit, next to C
and D, it is 0.05, so the half may not count as a unit. The paper compares the four members only
with smaller sets of *single* units, which all have a lower $\varphi_s$. But its rule (Eq. 17) also
covers systems with larger units.

A and B play the same role: both receive the output of the other half, and C turns ON if either of
them was ON. That is why they make a good unit, and so do E and F. PyPhi's own search finds this
system too. With the default limits, it compares 15,171 systems, which takes almost a minute on
one core, so this page does not run it. Some of them have a higher $\varphi_s$, up to 0.34, but
they tie with each other, as in the network with two pairs.

### The values in the paper

The paper uses the definition of $\varphi_s$ from 2023 (Albantakis et al.), and this page uses PyPhi's
default, the one from 2026 (Mayner et al.). They differ in one respect: under the 2023 definition,
$\varphi_s$ is always equal to the first of the {ref}`two limits <coupling-strength>`, regardless of
how few alternatives a system has ({doc}`../howto/earlier-versions`). With `formalism="IIT_4_0_2023"`,
PyPhi gives the values in the paper:

```{code-cell} python
:tags: [hide-input]


def rarely_on(state):
    """The paper's first network: almost always OFF, unless both units were ON."""
    a, b = state
    return [0.95, 0.95] if a and b else [0.05 + 0.01 * b, 0.05 + 0.01 * a]


def pairs_as_units(mapping):
    """The network with two pairs, with each pair as one unit."""
    units = [
        MacroUnit(constituents=members, update_grain=1, mapping=mapping)
        for members in [(0, 1), (2, 3)]
    ]
    return MacroSystem.from_micro(two_pairs, units, all_off)


def by_definition(systems):
    """φₛ of each system by both definitions."""
    return pd.DataFrame({
        f"Definition of {year}": {
            name: float(system.sia(formalism=f"IIT_4_0_{year}").phi)
            for name, system in systems.items()
        }
        for year in (2023, 2026)
    }).round(4)


paper_pair, both_off = network(rarely_on, "AB"), (0, 0)
examples = {
    "One pair (Fig. 4)": {
        "A and B": pyphi.System(paper_pair, both_off),
        **{
            f"AB, {rule}": as_one_unit(paper_pair, mapping, both_off)
            for rule, mapping in mappings.items()
        },
    },
    "Two pairs (Fig. 5)": {
        "A and B": pyphi.System(two_pairs, all_off, subset=("A", "B")),
        "AB and CD, ON if both are ON": pairs_as_units(both),
        "AB and CD, ON if at least one is ON": pairs_as_units(at_least_one),
        "AB and CD, ON if the first is ON": pairs_as_units(first),
    },
    "Two circuits (Fig. 6)": {
        **circuit_systems,
        "Members of a half: A, B, C and D": pyphi.System(
            two_circuits, all_on, subset=("A", "B", "C", "D")
        ),
        "Members of a half: AB, C and D": verdict.witness,
    },
    "One slow unit": {"One step": over(1), "Three steps": over(3)},
}
pd.concat({name: by_definition(systems) for name, systems in examples.items()})
```

The paper reports 0.005 and 0.788 for the first network (two units, and one that is ON if both
are), 0.044 and 1.004 for the second, and 0.135 and 1.118 for the third (single units, and two
halves).

In three of the four examples, the best system depends on the definition:

- In the first two networks, "ON if both are ON" is the best mapping under the 2023 definition.
  Under the current one, it is the worst of the three. A unit that is OFF and needs both of its
  members will almost certainly stay OFF, so it has almost no alternatives.
- The slow unit is not from the paper, which states that a single unit always achieves its highest
  $\varphi_s$ over a single step. That holds under the 2023 definition, but not under the current
  one.
- In the third network, both definitions give the same answer. A half may not count as a unit, and
  PyPhi's search finds the units AB, EF, C, and G.

## References

- Albantakis L, Barbosa L, Findlay G, et al. (2023). Integrated information theory (IIT)
  4.0. *PLOS Computational Biology* 19(10): e1011465.
  <https://doi.org/10.1371/journal.pcbi.1011465>
- Marshall W, Findlay G, Albantakis L, Tononi G (2026). Intrinsic units: identifying a
  system's causal grain. *Neuroscience of Consciousness* 2026(1): niag013.
  <https://doi.org/10.1093/nc/niag013>
- Mayner WGP, Marshall W, Tononi G (2026). Intrinsic cause–effect power: the tradeoff between
  differentiation and specification. *Entropy* 28(4): 410. <https://doi.org/10.3390/e28040410>
