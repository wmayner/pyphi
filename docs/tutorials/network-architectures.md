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

# How connections shape a complex

{download}`Download this page as a Jupyter notebook <network-architectures.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/network-architectures.ipynb)

Take six units that all follow the same rule. Switch A ON, leave the other five OFF, and
connect the units in five different ways. In some of these networks all six units form one
{doc}`complex <recursive-exclusion>`. Others divide into several.

This page shows what makes the difference. It analyzes five networks from the IIT 4.0 paper
({doc}`Albantakis et al. 2023 <../reference/papers>`, Figure 6), and then changes a single
connection until one of them divides. The last part keeps the connections and changes the
state: what if a unit is OFF, or is taken out of action altogether? All values follow the
current definition of $\varphi_s$, from 2026.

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

## Five networks

```{code-cell} python
import numpy as np
import pandas as pd
import pyphi

pyphi.config.progress_bars = False

networks = {
    "Bottleneck": pyphi.examples.iit4_2023_fig6a_substrate(),
    "Modules": pyphi.examples.iit4_2023_fig6b_substrate(),
    "Ring": pyphi.examples.iit4_2023_fig6c_substrate(),
    "Specialized": pyphi.examples.iit4_2023_fig6d_substrate(),
    "Near miss": pyphi.examples.iit4_2023_fig6e_substrate(),
}
state = (1, 0, 0, 0, 0, 0)  # as in the paper: A is ON, B to F are OFF
```

Each unit adds up the weights of its inputs, counting an input that is OFF as negative. The
larger the sum, the more likely the unit is to turn ON:

$$
P(\text{ON}) = \frac{1}{1 + e^{-4 \sum_i w_i x_i}}
$$

Here $w_i$ is the weight of the connection from unit $i$, and $x_i$ is 1 if unit $i$ is ON and
−1 if it is OFF. A sum of 0 gives a probability of 0.5, and a sum of 0.7 gives 0.94. The five
networks differ only in their weights.

{meth}`~pyphi.substrate.Substrate.complexes` finds the complexes of each network:

```{code-cell} python
complexes = {
    name: network.complexes(state) for name, network in networks.items()
}
```

```{code-cell} python
---
mystnb:
  image:
    alt: 'The five networks with their complexes shaded. Bottleneck: A with B, and
      each of the other four units alone. Modules: three pairs, A with B, C with D,
      and E with F. Ring and Specialized: all six units. Near miss: A, B, E and F,
      and C with D.'
tags: [hide-input]
---
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from scipy.spatial import ConvexHull

GREY, DARK, COMPLEX = "#80858c", "#33383d", "#1a9e96"


def influence(network, i, j):
    """How much turning unit i ON changes the probability that j turns ON."""
    p_on = network.factored_tpm.factor(j)[..., 1]
    p_on = p_on.mean(axis=tuple(k for k in network.unit_indices if k != i))
    return abs(p_on[-1] - p_on[0])


def draw(ax, network, state, complexes, center=None):
    """Draw a network with its complexes shaded.

    The units are placed around a circle, except for the one given as `center`.
    """
    ring = [u for u in network.unit_indices if u != center]
    angles = np.radians(180 - np.arange(len(ring)) * 360 / len(ring))
    place = {u: np.array([np.cos(a), np.sin(a)]) for u, a in zip(ring, angles)}
    if center is not None:
        place[center] = np.zeros(2)

    # Each complex: an outline around its units
    turn = np.linspace(0, 2 * np.pi, 60)
    disc = 0.36 * np.column_stack([np.cos(turn), np.sin(turn)])
    for found in complexes:
        points = np.concatenate([place[u] + disc for u in found.unit_indices])
        outline = points[ConvexHull(points).vertices]
        ax.add_patch(Polygon(outline, facecolor=COMPLEX, alpha=0.2, lw=0))
        ax.add_patch(Polygon(outline, facecolor="none", edgecolor=COMPLEX, lw=1.5))

    # Connections: thicker if they are stronger. An inactivated unit has none.
    for i, j in np.argwhere(network.cm):
        if i != j and network.cm[j].any():
            strength = influence(network, i, j)
            ax.add_patch(FancyArrowPatch(
                place[i], place[j], arrowstyle="-|>", mutation_scale=7,
                shrinkA=9, shrinkB=9, connectionstyle="arc3,rad=0.12",
                color=GREY, lw=0.4 + 1.8 * strength, alpha=min(1, 0.2 + strength),
            ))

    # Units: dark if they are ON
    for u, xy in place.items():
        fill, text = (DARK, "white") if state[u] else ("white", DARK)
        ax.add_patch(Circle(xy, 0.2, facecolor=fill, edgecolor=GREY, lw=1.2, zorder=3))
        ax.text(*xy, network.unit_labels[u], color=text, fontsize=9, zorder=4,
                ha="center", va="center_baseline")
    ax.set(xlim=(-1.42, 1.42), ylim=(-1.42, 1.42), aspect="equal")
    ax.axis("off")


fig, axes = plt.subplots(1, 5, figsize=(11, 2.7))
for ax, (name, network) in zip(axes, networks.items()):
    center = 0 if name == "Bottleneck" else None
    draw(ax, network, state, complexes[name], center)
    ax.set_title(name)
fig.tight_layout(w_pad=0)
plt.show()
```

Each shaded area is a complex. Thicker arrows are stronger connections. A, the dark circle, is
ON, and the white ones are OFF. (Except in the ring, most units also have a weak connection to
themselves, which isn't drawn.)

The table compares the $\varphi_s$ of the complexes with that of all six units together. With
`compute="sia"`, `analyze` stops after the *system irreducibility analysis*, which gives
$\varphi_s$:

```{code-cell} python
def letters(network, complex_):
    """The names of the units in a complex, such as "ABEF"."""
    return "".join(network.unit_labels[i] for i in complex_.unit_indices)


def describe(network, complexes):
    """The complexes and their φₛ, such as "ABEF 0.247, CD 0.061"."""
    return ", ".join(f"{letters(network, c)} {c.phi:.3f}" for c in complexes)


rows = []
for name, network in networks.items():
    whole = pyphi.analyze(network, state, compute="sia")
    rows.append({
        "network": name,
        "φₛ of all six units": round(float(whole.phi), 3),
        "complexes and their φₛ": describe(network, complexes[name]),
    })
pd.DataFrame(rows).set_index("network")
```

Bottleneck
: B to F all get their input from A, and A gets its input from all of them. Many combinations of
  their states can turn A ON. So the more of them a set includes, the less its state says about
  what came before, and all six units together have a $\varphi_s$ close to zero. Small sets do
  better. A forms a complex with B, whose connection to A is slightly stronger than the
  others. C to F have no connections with each other. Each is a complex by itself, though a
  weak one, because it has a weak connection to itself.

Modules
: Strong connections join the units in pairs, and weak ones join the pairs. In the most likely
  next state of the network, only B is ON. The weak connections between {A, B} and the other four
  units do nothing to bring it about: it has a probability of 0.49, and without them it would
  even have 0.59. So cutting them loses nothing, $\varphi_s$ of all six units is zero, and each
  pair is a complex.

Ring
: Each unit copies the one before it, and has no other input. The connections form a single
  loop, and no smaller set of units contains a loop. So no smaller set is integrated, and all
  six units form one complex.

Specialized
: Each unit has a different strong input and several weaker ones. The strong connections form a
  loop through all six units again, and the weaker ones run across it. All six units form one
  complex, with the highest $\varphi_s$ of the five networks.

Near miss
: A variant of the specialized network. F is also connected straight to E, and the connections
  between {C, D} and the other units are weaker. From outside, the network looks like one
  highly connected whole, and all six units together do have a positive $\varphi_s$. They miss
  being a complex because A, B, E and F have a higher one. These four form a complex, and C and
  D form another.

## Compare their structures

For each complex, compute the structure that it specifies:

```{code-cell} python
rows = []
for name, network in networks.items():
    for complex_ in complexes[name]:
        analysis = pyphi.analyze(network, state, subset=complex_.unit_indices)
        phi_d = [float(distinction.phi) for distinction in analysis.distinctions]
        rows.append({
            "network": name,
            "complex": letters(network, complex_),
            "φₛ": round(float(analysis.phi), 3),
            "distinctions": len(phi_d),
            "their mean φ": round(np.mean(phi_d), 2),
            "relations": analysis.relations.num_relations(),
            "Φ": round(float(analysis.big_phi), 2),
        })
pd.DataFrame(rows).set_index(["network", "complex"])
```

A higher $\varphi_s$ doesn't mean a higher $\Phi$. Of the three pairs in the modular network, {A, B}
has the highest $\varphi_s$ and the smallest structure.

$\Phi$ alone doesn't show how many distinctions and relations a structure has, either. In the
near miss, A, B, E and F specify more distinctions than the ring and many more relations. But
these are weaker, and their $\Phi$ is less than half that of the ring.

The ring and the specialized network are both complexes of six units, and their structures
could hardly be more different. In the ring there are no connections across the loop. Only
single units specify distinctions, and few of these overlap. In the specialized network, units
have different inputs that partly overlap, and groups of units specify distinctions of their
own. Any set of distinctions that overlap makes a relation, and 27 distinctions can be combined
in more than a hundred million ways. More than a million of these sets do overlap. $\Phi$ adds
them all up, so nearly all of its 12,395 ibits come from relations. The distinctions add only 6.

## Change one connection

In the near miss, activity can go from F straight to E, past C and D. That isn't its only
difference from the specialized network. Is this shortcut alone enough to divide a network? To
find out, build the specialized network from its weights and strengthen only the connection from
F to E:

```{code-cell} python
from pyphi.substrate_generator import build_substrate

units = list("ABCDEF")
weights = pd.DataFrame(  # row: from this unit, column: to this unit
    [
        [0.09, 0.70, 0.03, 0.03, 0.03, 0.12],
        [0.03, 0.03, 0.12, 0.09, 0.03, 0.70],
        [0.03, 0.09, 0.03, 0.70, 0.12, 0.03],
        [0.12, 0.03, 0.09, 0.03, 0.70, 0.03],
        [0.70, 0.12, 0.03, 0.03, 0.09, 0.03],
        [0.03, 0.03, 0.70, 0.12, 0.03, 0.09],
    ],
    index=units,
    columns=units,
)


def specialized(f_to_e=0.03):
    """The specialized network, with this weight from F to E."""
    changed = weights.copy()
    changed.loc["F", "E"] = f_to_e
    return build_substrate(
        "sigmoid", changed.to_numpy(), determinism=4, unit_labels=units
    )
```

`"sigmoid"` is the rule from the beginning of this page, and `determinism` is the factor 4 in
its formula. The larger this factor is, the less noise there is in what the units do. For a
network of your own, choose it to match {ref}`how reliable your units are <faq-noise>`.
{doc}`../howto/build-substrate` describes this rule and others.

Here are the complexes with the original weight, and with a connection as strong as those in
the loop:

```{code-cell} python
for f_to_e in [0.03, 0.70]:
    network = specialized(f_to_e)
    print(f"{f_to_e:.2f}:", describe(network, network.complexes(state)))
```

The shortcut is enough. It divides the network into the same two complexes as in the near miss.
The strong connections form the loop A→B→F→C→D→E→A. The one from F to E is a shortcut, which
gives A, B, F and E a loop of their own.

{func}`pyphi.landscape_section` shows where this happens. It computes the $\varphi_s$ of a set of
units for each value of a parameter, which its table calls `theta`:

```{code-cell} python
---
mystnb:
  image:
    alt: Line plot of φₛ against the weight of the connection from F to E. The curve
      of all six units starts at 0.49, falls slowly, drops to 0.37 at a weight of
      0.35 and then falls to 0.04. The curve of A, B, E and F starts at zero and rises
      to 0.37. The curves cross at a weight of about 0.67.
---
import matplotlib.pyplot as plt
import seaborn as sns

strengths = np.linspace(0.03, 0.93, 31)
curves = pd.concat(
    pyphi.landscape_section(specialized, state, strengths, subset=tuple(subset))
    .df.assign(units=subset)
    for subset in ["ABCDEF", "ABEF"]
)

fig, ax = plt.subplots(figsize=(6, 3.2))
sns.lineplot(curves, x="theta", y="phi", hue="units", ax=ax)
ax.set(xlabel="Weight of the connection from F to E", ylabel=r"$\varphi_s$ (ibits)")
plt.show()
```

As the shortcut gets stronger, $\varphi_s$ of all six units falls, and that of A, B, E and F
rises. The stronger E's input from F is, the more certain it is what E will do next, even
without D. So cutting the connection from D to E makes less and less of a difference. (The
first curve drops at about 0.35 because a different partition becomes the minimum one there: it
cuts the connections from C and D to the other four units. {doc}`../howto/landscape` explains
such jumps.)

The curves cross at a weight of about 0.67. But they are only two of the 63 sets of units in
this network. `complexes` compares them all, and shows that the network divides at this point:

```{code-cell} python
for f_to_e in [0.66, 0.67]:
    network = specialized(f_to_e)
    print(f"{f_to_e:.2f}:", describe(network, network.complexes(state)))
```

## The same connections, other states

All three pairs in the modular network are connected in the same way, but {A, B} has more than
twice the $\varphi_s$ of the others. The difference comes from their states. With A ON and B OFF,
it is less certain what the pair will do next: its most likely next state has a probability of
0.57, and that of each other pair 0.92. So {A, B} has more {doc}`alternatives
<../theory/intrinsic-information>`. When all six units are OFF, the three pairs are equal:

```{code-cell} python
modules = networks["Modules"]
print(describe(modules, modules.complexes((0, 0, 0, 0, 0, 0))))
```

### OFF, or out of action?

A unit that is OFF is not the same as one that has been taken out of action. Figure 7 of the
paper shows this with a network of five units. Its strong connections form the loop
A→B→C→D→E→A, there is a weaker one from D to A, and the rest are very weak. Compare three
conditions: unit E is ON, E is OFF, or E is *inactivated*. The other units then behave as if E
were always OFF, whatever happens to it.
{meth}`~pyphi.substrate.Substrate.inactivate` returns the changed network:

```{code-cell} python
network = pyphi.examples.iit4_2023_fig7_substrate()
conditions = {
    "E ON": (network, (1, 1, 0, 0, 1)),
    "E OFF": (network, (1, 1, 0, 0, 0)),
    "E inactivated": (network.inactivate({"E": 0}), (1, 1, 0, 0, 0)),
}
```

```{code-cell} python
---
mystnb:
  image:
    alt: The network of five units in the three conditions, with A and B ON. When
      E is ON and when it is OFF, the complex is all five units. When E is inactivated,
      the complex is A, B, C and D, and E has no connections.
tags: [hide-input]
---
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6))
for ax, (condition, (substrate, now)) in zip(axes, conditions.items()):
    draw(ax, substrate, now, substrate.complexes(now))
    ax.set_title(condition)
fig.tight_layout(w_pad=0)
plt.show()
```

```{code-cell} python
rows = []
for condition, (substrate, now) in conditions.items():
    complex_ = substrate.maximal_complex(now)  # the one with the highest φₛ
    analysis = pyphi.analyze(substrate, now, subset=complex_.unit_indices)
    rows.append({
        "condition": condition,
        "complex": letters(substrate, complex_),
        "φₛ": round(float(analysis.phi), 3),
        "distinctions": len(analysis.distinctions),
        "relations": analysis.relations.num_relations(),
        "Φ": round(float(analysis.big_phi), 2),
    })
pd.DataFrame(rows).set_index("condition")
```

In the last two conditions, the units are in exactly the same state. When E is OFF, it is still
part of the complex. $\varphi_s$ is only about half as high as with E ON, but the structure has as
many distinctions, and almost as many relations. When E is inactivated, the complex can't include
it, and every distinction and relation that involved E is gone. In IIT, a unit that is OFF still
contributes to the structure, because it could have been ON.

## What the examples show

These are small networks in a few states, so they illustrate the theory rather than prove
anything about networks in general:

- Bottlenecks and weak links keep complexes small.
- A single loop can hold six units together, but its structure stays simple. A structure with
  many distinctions and relations needs units with different inputs that overlap.
- Stronger connections don't always make a larger whole. Strengthening one shortcut can divide a
  complex.
- Complexes aren't the *communities* that graph analysis finds, which are groups of densely
  connected units. The ring has the fewest connections of the five networks, and it is one complex.
- A positive $\varphi_s$ doesn't make a set of units a complex, because an overlapping set can have a
  higher one.
- The state matters as well as the connections. A unit that is OFF contributes to the
  structure, and an inactivated one doesn't.

The paper relates these networks to parts of the brain: the modules to the cerebellum, and the
ring to the loops that run from the cortex through the basal ganglia and the thalamus and back.
It compares the specialized network to the cortex, above all to its posterior regions, which it
considers a plausible candidate for the substrate of human consciousness.

## With your own network

The same steps show which connections hold a circuit together, and how much one of them can
change before the circuit divides.

- **Start from the weights or from the probabilities.** {doc}`../howto/build-substrate` covers
  both. In a network of up to about twelve units, `complexes` goes through all sets of units in
  a few minutes ({doc}`../howto/estimate-cost`).
- **Compare networks in the same state,** and then in others. A difference can come from the
  state alone, as it does between the three pairs.
- **Draw it.** The function `draw`, in the folded code of the first figure, works for any small
  network of units that are ON or OFF.
- **Vary the connections that you are least sure of.** Plot $\varphi_s$ with `landscape_section`,
  and check what you see with `complexes`.
- **Look at $\varphi_s$, the distinctions and relations, and $\Phi$ together.** None of them
  describes a network by itself.

## The published values

The complexes are the ones that the paper reports, and so are the values of $\Phi$, with two
exceptions: 12,395 instead of 11,452 for the specialized network, and 19.32 instead of 18.55 for
the network of Figure 7 with E OFF. In these two, some distinctions have several equally good
causes or effects, and PyPhi {ref}`chooses among them differently <published-values>`. The paper's values of $\varphi_s$ follow the definition of 2023. To get
those, pass `formalism="IIT_4_0_2023"` to {func}`~pyphi.analyze`
({doc}`../howto/earlier-versions`).

## Next steps

- {doc}`../howto/compare-results` compares two structures piece by piece.
- {doc}`../howto/landscape` varies one or more parameters of a network, and searches for the
  highest $\varphi_s$.
- {doc}`macro` asks when a group of units counts as a single one.

## Reference

- Albantakis L, Barbosa L, Findlay G, et al. (2023). Integrated information theory (IIT)
  4.0. *PLOS Computational Biology* 19(10): e1011465.
  <https://doi.org/10.1371/journal.pcbi.1011465>. See Figures 6 and 7.
