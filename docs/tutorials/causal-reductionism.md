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

# Causal reductionism: does a group have causes of its own?

{download}`Download this page as a Jupyter notebook <causal-reductionism.ipynb>`
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/wmayner/pyphi/blob/main/docs/tutorials/causal-reductionism.ipynb)

Suppose you know what caused each neuron in a brain to fire. Is anything left to explain?
*Causal reductionism* answers no. On this view, whatever a group of neurons does is already
accounted for by what its members do.

Grasso et al. (2021) argue that this view is wrong, with three simulated frogs that escape
from the same predator but have different brains. In one of them, two neurons *together*
detect the predator, although neither does so alone. This page reproduces their analysis. If
you haven't used {mod}`pyphi.actual` before, start with {doc}`actual-causation`.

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

## Three frogs, one escape

The frogs eat small bugs. They jump to the left when a bug appears there, and to the right
when it appears on the right. Their predator is the *super-bug*, which looks like a left and a
right bug joined together. To escape it, the left and the right motor neuron, ML and MR, have
to fire together, which makes the frog jump over it.

A frog sees with a row of sensors: SL on the left, SC in the center, and SR on the right. A bug
on the left turns SL ON, and one on the right SR. A super-bug turns both of them ON, and SC
stays OFF. The frogs are named after the number of their central neurons:

- **F3** has three. CL fires for a bug on the left, CR for a bug on the right, and CC for a
  super-bug.
- **F2** has only CL and CR, and each of them drives both motor neurons.
- **F1** is only half a frog, with two sensors, one central neuron, and one motor neuron. Here,
  two of them happen to be side by side, with no connection between them.

A neuron adds up the weights of its inputs that are ON. It fires with certainty if the sum is
exactly 1. The further the sum is from 1, on either side, the less likely the neuron is to
fire. CL, for example, receives 1 from SL and 0.5 from SC. A bug on the left turns only SL ON, so
CL fires. If SC is ON as well, the sum is 1.5, and CL fires with a probability of only 0.25. In
front of a super-bug, both motor neurons fire with certainty in all three cases.

{func}`~pyphi.examples.frog_transition` describes one moment of the escape for each frog. The
super-bug has been in view for a few steps, so all units except the sensors in the center are ON,
both before and after. A signal takes one step from the sensors to the central neurons, and
another one to the motor neurons. This single transition shows both at once, because the central
neurons are among the possible effects *and* among the possible causes:

```{code-cell} python
import pandas as pd
import pyphi
from pyphi import actual

pyphi.config.progress_bars = False

frogs = ("F3", "F2", "F1")
transitions = {frog: pyphi.examples.frog_transition(frog) for frog in frogs}
print(transitions["F2"])
```

{func}`~pyphi.actual.account` finds what caused what. The paper measures the strength of a cause
or an effect with `WPMI`, the *weighted pointwise mutual information*. It is PyPhi's default
measure, multiplied by the probability that the neurons give to this cause or effect.
{ref}`A later section <frogs-default-measure>` repeats the analysis with the default:

```{code-cell} python
with pyphi.config.override(actual_causation_measure="WPMI"):
    accounts = {frog: actual.account(transitions[frog]) for frog in frogs}
```

```{code-cell} python
---
mystnb:
  image:
    alt: Wiring of the three frogs, from sensors at the top through central neurons
      to motor neurons at the bottom. The super-bug is detected by the neuron CC in
      F3, by CL and CR together in F2, and by nothing in F1, which consists of two
      half-frogs.
tags: [remove-input]
---
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

GREY, DETECTOR = "#80858c", "#1a9e96"
titles = {"F3": "F3", "F2": "F2", "F1": "F1, two half-frogs"}
columns = {
    "F3": dict(SL=-1, SC=0, SR=1, CL=-1, CC=0, CR=1, ML=-0.55, MR=0.55),
    "F2": dict(SL=-1, SC=0, SR=1, CL=-0.75, CR=0.75, ML=-0.55, MR=0.55),
    "F1": dict(S1=-1.3, S2=-0.5, S3=0.5, S4=1.3, CL=-0.9, CR=0.9, ML=-0.9, MR=0.9),
}
rows = {"S": 1.35, "C": 0, "M": -1.35}


def super_bug_detector(account, sensors):
    """The smallest set of neurons that all sensors caused and that drives both motors."""
    caused = {
        link.mechanism_label
        for link in account
        if link.direction is pyphi.Direction.CAUSE and link.purview_label == sensors
    }
    drives = {
        link.mechanism_label
        for link in account
        if link.direction is pyphi.Direction.EFFECT and link.purview_label == "ML,MR"
    }
    return min((name.split(",") for name in caused & drives), key=len, default=[])


fig, axes = plt.subplots(1, 3, figsize=(7.5, 3.1))
for ax, frog in zip(axes, frogs):
    substrate = transitions[frog].substrate
    labels = list(substrate.unit_labels)
    place = {unit: (x, rows[unit[0]]) for unit, x in columns[frog].items()}
    sensors = ",".join(unit for unit in labels if unit[0] == "S")
    detector = super_bug_detector(accounts[frog], sensors)
    for i, source in enumerate(labels):
        for j, target in enumerate(labels):
            if substrate.cm[i, j]:
                part = source in detector or target in detector
                ax.add_patch(FancyArrowPatch(
                    place[source], place[target], arrowstyle="-|>", mutation_scale=9,
                    shrinkA=11, shrinkB=11, lw=1.8 if part else 0.9,
                    color=DETECTOR if part else GREY,
                ))
    for unit, on in zip(labels, transitions[frog].before_state):
        color = DETECTOR if unit in detector else GREY
        x, y = place[unit]
        ax.plot(x, y, "o", ms=20, mew=1.2, mec=color, mfc=color if on else "none")
        ax.text(x, y - 0.02, unit, color="white" if on else color, fontsize=8,
                ha="center", va="center_baseline")
    if len(detector) == 2:
        left, right = (place[unit][0] for unit in detector)
        ax.add_patch(FancyBboxPatch(
            (left - 0.2, -0.2), right - left + 0.4, 0.4, boxstyle="round,pad=0.2",
            fill=False, color=DETECTOR, lw=1.8,
        ))
    ax.text(0, 2.1, titles[frog], color=GREY, ha="center", va="center", fontsize=10)
    names = {0: "nothing", 1: "CC", 2: "CL and CR together"}[len(detector)]
    ax.text(0, -2.15, names, color=DETECTOR if detector else GREY, ha="center",
            va="center", fontsize=10, weight="bold" if detector else "normal")
    ax.set(xlim=(-1.65, 1.65), ylim=(-2.4, 2.35))
    ax.axis("off")
for y, name in {
    1.35: "sensors", 0: "central\nneurons", -1.35: "motor\nneurons",
    -2.15: "super-bug\ndetected by",
}.items():
    axes[0].text(-1.5, y, name, color=GREY, ha="right", va="center", fontsize=8)
fig.tight_layout(w_pad=0.2)
plt.show()
```

Filled circles are units that are ON. What detected the super-bug is shown in green. Its cause
is the state of all the sensors, and its effect is that both motor neurons fire. In F3 it is the
neuron CC. In F2 it is the *pair* CL and CR. The half-frogs have nothing like it. Each of them
jumped toward what looked like a small bug on its own side, and they escaped by luck. (The arrows
show which units are connected, not how strong a cause or an effect is.)

## What single neurons show

Suppose you consider only single neurons. These are the cause and the effect of each, with
their strength α:

```{code-cell} python
def links(accounts, mechanisms):
    """The cause and the effect of each set of neurons, in each frog."""
    rows = [
        {
            "frog": frog,
            "direction": str(link.direction),
            "neurons": link.mechanism_label,
            "link": f"{link.purview_label} ({link.alpha:.2f})",
        }
        for frog, account in accounts.items()
        for link in account
        if link.mechanism_label in mechanisms
    ]
    table = pd.DataFrame(rows).pivot(
        index=["direction", "neurons"], columns="frog", values="link"
    )
    return table.reindex(columns=list(accounts)).fillna("–")


links(accounts, ["CL", "CC", "CR", "ML", "MR"])
```

In F3, the cause of CC is the state of all three sensors, which is the super-bug as a whole. No
single neuron of F2 or F1 has such a cause. CL fired because of the sensors on the left and in the
center, CR because of those on the right and in the center, and each of them made the motor neuron
on its own side fire. So if you look at single neurons only, F2 differs from the half-frogs in the
strength of a few links, and nothing in it responded to the super-bug as a whole.

You can trace these numbers back to the way a neuron responds. If CL fired, SL was ON and SC was
OFF with a probability of 0.666. Without knowing about CL, this state of the two sensors has a
probability of 1/4. The strength of the cause is 0.666 × log₂(0.666 ÷ 0.25) = 0.94. The effect of
CC is much weaker, 0.09, because CC adds only 0.2 to the input of each motor neuron. But in this
table, CC is the only neuron with an effect on both.

## What the pair adds

Now consider the pair CL and CR too, and compare it with CC:

```{code-cell} python
links(accounts, ["CC", "CL,CR"])
```

In F2, the pair has the cause and the effect that CC has in F3: the super-bug, and a jump with
both motor neurons. In the half-frogs, the pair has no cause and no effect of its own. There,
the causes of the single neurons are the whole story.

In F3, the pair has a cause too, because CL and CR both read the sensor in the center. But each
of them drives a different motor neuron, so the pair has no effect of its own.

## Why the pair counts in F2 but not in the half-frogs

A set of neurons has a cause or an effect of its own only if something is lost when the set is
divided. PyPhi tries every way of dividing the pair and keeps the one that loses the least.
Here it separates CL from CR, each with the neurons on its own side. The table shows how
likely the pair makes the observed state of the sensors (`CAUSE`) and of the motor neurons
(`EFFECT`), first together and then divided:

```{code-cell} python
CAUSE, EFFECT = pyphi.Direction.CAUSE, pyphi.Direction.EFFECT
sensors = {"F2": ("SL", "SC", "SR"), "F1": ("S1", "S2", "S3", "S4")}
pair = ("CL", "CR")

table = []
for frog in ("F2", "F1"):
    transition = transitions[frog]
    for direction, purview in ((CAUSE, sensors[frog]), (EFFECT, ("ML", "MR"))):
        partition = transition.find_mip(direction, pair, purview).partition
        table.append({
            "frog": frog,
            "direction": str(direction),
            "together": transition.probability(direction, pair, purview),
            "divided": transition.partitioned_probability(direction, partition),
        })
pd.DataFrame(table).round(3)
```

- **Cause:** in F2, both neurons read the sensor in the center, SC, and dividing the pair disconnects
  one of them from it. Divided, they specify less about what the sensors detected. In the half-frogs,
  each neuron reads two sensors of its own, and nothing is lost.
- **Effect:** in F2, each motor neuron is driven by both central neurons. Dividing the pair cuts
  two of these four connections, and the jump becomes less likely. In the half-frogs there is
  nothing to cut.

α compares the two probabilities. For the pair in F2, the paper's measure gives
0.796 × log₂(0.796 ÷ 0.553) = 0.42 for the cause and 1 × log₂(1 ÷ 0.811) = 0.30 for the effect.

(frogs-default-measure)=
## Does the result depend on the measure?

PyPhi's default measure, `PMI`, leaves out the first factor of these products. Here are the single
neurons and the pair again:

```{code-cell} python
default = {frog: actual.account(transitions[frog]) for frog in frogs}
links(default, ["CL", "CC", "CR", "ML", "MR", "CL,CR"])
```

What the single neurons show does depend on it. Each central neuron of F2 now has an effect on
both motor neurons, and that sets F2 apart from the half-frogs. What the pair shows does not. It
has a cause and an effect of its own in F2 and neither in the half-frogs, and the pair, but no
single neuron of F2, has the state of all the sensors as its cause.

## Isn't the pair already explained?

If you know how each neuron reacts to its inputs, you can predict what the whole network will
do. That is why causal reductionism seems right: once you have accounted for the firing of CL
and of CR, you have accounted for both. The paper's answer is that predicting what happens does
not yet establish what caused what. In front of a super-bug, F2 and the half-frogs are equally
predictable: CL, CR, and both motor neurons fire in all of them. But divide the pair, and the
jump becomes less likely in F2, with a probability of 0.81 instead of 1, while in the half-frogs
nothing changes. The prediction does not reveal this difference between them. A causal analysis
does.

The frogs are synthetic examples, so they do not indicate how common such pairs are in real
brains. What they show is that you can test for them in any circuit whose transition
probabilities you know.

## With your own network

Specify what happened, which units can be causes, and which can be effects. This is what
`frog_transition` does for F2:

```{code-cell} python
f2 = pyphi.examples.frog_substrate("F2")
state = (1, 0, 1, 1, 1, 1, 1)  # SL, SC, SR, CL, CR, ML, MR
causes = ("SL", "SC", "SR", "CL", "CR")
effects = ("CL", "CR", "ML", "MR")
transition = actual.Transition(f2, state, state, causes, effects)
```

You don't have to know in advance which groups to look at. The account has every set of units
with a cause or an effect of its own. These are the ones with more than one unit:

```{code-cell} python
account = actual.account(transition).to_pandas()
account[account["mechanism"].map(len) > 1].round(3)
```

The pair CL and CR is there twice, once with a cause and once with an effect. No other group in
this frog could be, because nothing in the network acts on the sensors, and the motor neurons act
on nothing. A strength close to zero, like that of the cause of ML and MR, means that the group
adds almost nothing beyond its individual members. (If several causes tie, `extended_purview`
lists them all.)

A group can have both a cause and an effect only if its units are among the possible effects and
among the possible causes, like CL and CR here. {doc}`actual-causation` explains how to choose the
causes, which can change every strength. Keep the default measure, unless you want to compare
your values with those of the paper.

## Next steps

- IIT addresses the same question for the units within a system. There, each set of units with a
  cause and an effect of its own specifies a *distinction* (see
  {doc}`../theory/distinctions-and-relations`).
- Box 3 of the paper compares causes between small units and the larger ones they form. For
  IIT's treatment of that question, see {doc}`macro`.

## Reference

Grasso M, Albantakis L, Lang JP, Tononi G (2021). Causal reductionism and causal structures.
*Nature Neuroscience*, 24, 1348–1355. <https://doi.org/10.1038/s41593-021-00911-8>. The frogs
are in Figure 2, and the divided mechanisms in Figure 3. The paper's code also divides sets of
neurons in another way, the setting `WEDGE_TRIPARTITION` of
`actual_causation_partition_scheme`. With it, all values on this page stay the same.
