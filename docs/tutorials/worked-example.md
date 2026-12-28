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

# Reproduce the example of the IIT 4.0 paper

{download}`Download this page as a Jupyter notebook <worked-example.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/worked-example.ipynb)

The IIT 4.0 paper (Albantakis et al., 2023) introduces the theory with one small network,
and works it through in Figures 1, 2 and 4. This page computes every value of φ in those
figures. It's meant to be read with the paper beside you. If you'd rather have the same
example explained from the start, read the {doc}`theory pages <../theory/index>`.

The paper uses the 2023 definition of $\varphi_s$, and so does this page. The
{ref}`last section <worked-example-current>` shows what is different today.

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
version = "IIT_4_0_2023"
```

## The network (Figure 1A)

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
```

```{code-cell} python
---
mystnb:
  image:
    alt: 'Network of three units with the weight of each connection: A to B and B
      to A 0.7, A to C 0.2, C to B −0.8, A to itself −0.2, B to itself −0.2, C to
      itself 0.2. A is OFF, and B and C are ON.'
tags: [remove-input]
---
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch

GREY = "#80858c"
place = {"A": np.array([-1.3, 0.7]), "B": np.array([1.3, 0.7]), "C": np.array([0, -0.8])}
weights = {"AB": 0.7, "BA": 0.7, "AC": 0.2, "CB": -0.8, "AA": -0.2, "BB": -0.2, "CC": 0.2}
# Where to write each weight, and the side on which a unit's connection to itself is drawn
labels = {"AB": (0, 1.03), "BA": (0, 0.37), "AC": (-0.95, -0.2), "CB": (1, -0.2),
          "AA": (-2.3, 0.7), "BB": (2.3, 0.7), "CC": (0.62, -1.4)}
loops = {"A": 180, "B": 0, "C": 270}

fig, ax = plt.subplots(figsize=(5, 3))
for (i, j), weight in weights.items():
    style = dict(
        color=GREY, lw=0.8 + 2 * abs(weight), mutation_scale=11, arrowstyle="-|>",
        linestyle="-" if weight > 0 else (0, (3, 1.5)),
    )
    if i == j:
        start, end = (
            place[i] + 0.34 * np.array([np.cos(angle), np.sin(angle)])
            for angle in np.radians([loops[i] - 35, loops[i] + 35])
        )
        arrow = FancyArrowPatch(start, end, connectionstyle="arc3,rad=1.6", **style)
    else:
        bend = "arc3,rad=-0.12" if i + j in ("AB", "BA") else "arc3"
        arrow = FancyArrowPatch(place[i], place[j], shrinkA=16, shrinkB=17,
                                connectionstyle=bend, **style)
    ax.add_patch(arrow)
    ax.text(*labels[i + j], f"{weight:+}".replace("-", "−"), color=GREY, fontsize=9,
            ha="center", va="center")
for unit, on in zip("ABC", state):
    ax.add_patch(Circle(place[unit], 0.29, facecolor="#33383d" if on else "white",
                        edgecolor=GREY, lw=1.2, zorder=3))
    ax.text(*place[unit], unit, ha="center", va="center_baseline", zorder=4,
            color="white" if on else "#33383d")
ax.set(xlim=(-2.6, 2.6), ylim=(-1.75, 1.25), aspect="equal")
ax.axis("off")
plt.show()
```

A is OFF, and B and C are ON. The paper writes this state as *aBC*, with a lowercase letter
for a unit that is OFF. A and B excite each other, and C inhibits B (dashed lines are
inhibitory).

The weights determine how likely each unit is to turn ON (Eq. 60). Each unit adds up the
weights of its inputs, but an input that is OFF counts with the opposite sign. The higher the
sum, the more likely the unit turns ON. When all three units are OFF, for example, A gets −0.7
from B and +0.2 from itself, which makes −0.5, and it turns ON with a probability of 0.12.

These probabilities are all that PyPhi needs. The table has a row for each current state of
the three units (0 is OFF and 1 is ON), and gives each unit's probability of being ON one
step later:

```{code-cell} python
substrate.tpm.to_pandas().rename_axis(index=list("ABC")).round(2)
```

## What the pair specifies (Figure 1B and C)

The paper takes A and B as a candidate system, with C as background: C influences the pair,
but its own causes and effects don't count ({doc}`../theory/substrate-and-system`). This
computes everything about the pair:

```{code-cell} python
pair = pyphi.analyze(substrate, state, subset=("A", "B"), formalism=version)
```

In its current state, the pair makes some of its own past and next states more likely than
they would be by chance. It specifies the one that it picks out most strongly in each
direction, its cause state and its effect state:

```{code-cell} python
for specified in (pair.sia.system_state.cause, pair.sia.system_state.effect):
    print(specified.direction.name, specified.purview_label,
          round(specified.intrinsic_specification, 2))
```

Both are *Ab*, A ON and B OFF, with 0.84 ibits for the cause and 1.1 for the effect, as in
Figure 1C. (Ibits are bits weighted by a probability.) The paper calls this quantity
intrinsic information. PyPhi calls it *intrinsic specification*, as later papers do.

## How integrated the pair is (Figure 1D)

Next, the system is divided in every possible way. $\varphi_c$ and $\varphi_e$ measure how
much its cause and its effect lose over the partition that makes the least difference:

```{code-cell} python
print("φ_c", round(pair.sia.cause.phi, 2))
print("φ_e", round(pair.sia.effect.phi, 2))
print("φₛ ", round(pair.phi, 2))
pair.sia.partition
```

$\varphi_s$ is the smaller one of the two. The minimum partition cuts the connection from A
to B.

## Which systems exist (Figure 1E)

The figure compares four of the seven candidate systems: A has 0.04, the whole network
0.13, the pair 0.17 and C 0.21. Here are all of them:

```{code-cell} python
from itertools import combinations

for size in (1, 2, 3):
    for units in combinations("ABC", size):
        sia = substrate.sia(state, subset=units, formalism=version)
        print("".join(units), round(sia.phi, 2))
```

C has the highest $\varphi_s$, so it is a complex, and the whole network is excluded because
it contains C. Of the systems that are left, the pair has the highest, so it is a complex too.
{doc}`recursive-exclusion` explains this procedure, which is what `complexes` does:

```{code-cell} python
def name(system):
    """The units of a system as one word, such as AB."""
    return "".join("ABC"[i] for i in system.unit_indices)


for complex_ in substrate.complexes(state, formalism=version):
    print(name(complex_), round(float(complex_.phi), 2))
```

## The distinctions of the pair (Figure 2)

Within the pair, A, B and the two together can each have a cause and an effect. All three of
these mechanisms do:

```{code-cell} python
for distinction in pair.distinctions:
    print(
        distinction.mechanism_label,
        "| cause", distinction.cause_purview_label,
        "| effect", distinction.effect_purview_label,
        "| φ_d", round(distinction.phi, 2),
    )
```

The second line, for example, says that B being ON specifies that A was ON, and that A will
be ON and B OFF.

## A relation between two distinctions (Figure 4)

Distinctions are related when their causes or effects have a unit in common, in the same
state. The figure shows the relation between *a* and *aB*. Both of their causes and both of
their effects contain *b*, which is unit B being OFF:

```{code-cell} python
relations = pair.relations.materialize()
relation = next(r for r in relations if set(r.labeled_mechanisms) == {"a", "aB"})

print("φ_r  ", round(relation.phi, 4))
print("Faces", relation.num_faces)
```

The distinction that contributes less to what they share sets the value of a relation. Here
it is *aB*. Its cause and effect contain two units, A and B, and only B is shared, so it
contributes half of its $\varphi_d$ of 0.0714. (The paper prints 0.035, half of the rounded
0.07.)

The relation has nine **faces**, one for each way in which the two causes and two effects can
be combined so that both distinctions take part.

## The structure as a whole

There are seven relations in total. $\Phi$ is the sum of φ over the distinctions and the
relations:

```{code-cell} python
print("Distinctions", round(pair.ces.sum_phi_distinctions, 2))
print("Relations   ", round(pair.ces.sum_phi_relations, 2))
print("Φ           ", round(pair.big_phi, 2))
```

$\Phi$ and $\varphi_s$ answer different questions. $\varphi_s$ says how strong a candidate the
pair is for existing as one whole, and $\Phi$ how much structure it specifies.

(worked-example-current)=
## What the current version changes

Since 2026, $\varphi_s$ also depends on whether a system has alternatives to the states that
it specifies. This pair is almost certain to go to *Ab* next, so it has hardly any, and its
$\varphi_s$ is lower. The complexes are the same, and so are the distinctions, the relations
and $\Phi$:

```{code-cell} python
for complex_ in substrate.complexes(state):
    print(name(complex_), round(float(complex_.phi), 2))
```

{doc}`../theory/intrinsic-information` explains the new definition.

## Next steps

- The {doc}`theory pages <../theory/index>` go through the same example and explain each
  quantity.
- {doc}`../examples/IIT_4.0_demo` is the notebook that was published with the paper. It
  derives these numbers step by step from the probabilities.
- {doc}`network-architectures` continues with Figures 6 and 7.

## Reference

- Albantakis L, Barbosa L, Findlay G, et al. (2023). Integrated information theory (IIT)
  4.0: formulating the properties of phenomenal existence in physical terms. *PLOS
  Computational Biology* 19(10): e1011465.
  <https://doi.org/10.1371/journal.pcbi.1011465>
