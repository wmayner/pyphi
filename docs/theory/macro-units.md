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

# Macro units and grains

Any physical system can be described in finer or coarser units: synapses, neurons, or
groups of neurons, over milliseconds or tenths of a second. In most of science, the
choice is a matter of convenience. IIT holds that there is a fact of the matter. A system is
*definite*, so it exists at one grain and no other: the one at which its $\varphi_s$ is
highest ([Marshall et al., 2026](https://doi.org/10.1093/nc/niag013)). The units at that
grain are the system's **intrinsic units**. The equation numbers on this page are those of
this paper.

This page explains what a coarser unit is and when a group of units counts as one. The
{doc}`tutorial <../tutorials/macro>` applies the rules step by step to a pair of units and to the
examples of the paper, and {doc}`../howto/grain-search` shows how to search for the grain of your
own network.

## A coarser unit

The units of a substrate, as you describe it, are its **micro units**. A **macro unit** is
built from them and is defined by four things (Eqs. 12–14):

Constituents
: The units that compose it. They can be micro units, or macro units themselves.

Update grain
: How many steps of the constituents make up one step of the macro unit.

Mapping
: A rule that maps the states of the constituents, over those steps, to one state of the
  macro unit: ON or OFF.

Background units
: Units outside the system that are assigned to this macro unit, because they relay its
  effects between steps. This matters only if the update grain is longer than one step.

Two kinds of mapping are common. A **coarse-graining** counts how many constituents are
ON, regardless of which ones. For example, a macro unit could be ON when at least two of
three neurons fire. A **black box** reads the state of one or more output units at the last
step, and ignores the internal workings.

## Why a coarser grain can win

It may seem that grouping units can only lose information. It does, but it can also raise
$\varphi_s$, for several reasons:

- **Less noise.** Several states of the constituents count as one state of the macro unit,
  so noise in individual constituents matters less.
- **More alternatives.** What is nearly deterministic in detail can leave the larger unit
  with real alternatives
  ([Mayner, Marshall & Tononi, 2026](https://doi.org/10.3390/e28040410)). In the same way, a
  unit that rarely changes has more alternatives over several steps than over one.
- **Fewer weak links.** A system is cut between its units, and never inside one. A weak
  connection within a group no longer limits $\varphi_s$ once the group is a single unit.

The simplest example in the paper has two units, A and B. Each is almost always OFF,
unless both were ON in the previous step:

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False

p_on = [
    [0.05, 0.05],  # after A OFF, B OFF
    [0.05, 0.06],  # after A ON,  B OFF
    [0.06, 0.05],  # after A OFF, B ON
    [0.95, 0.95],  # after A ON,  B ON
]
substrate = pyphi.Substrate(p_on, unit_labels=("A", "B"))
state = (0, 0)

pair = pyphi.analyze(substrate, state, compute="sia")
print("φₛ    =", round(float(pair.phi), 4))
print("ii(s) =", round(float(pair.intrinsic_information), 4))
```

As two units, the pair has a good deal of intrinsic information, but it is hardly
integrated. Now let PyPhi look for the best grain:

```{code-cell} python
result = pyphi.analyze(substrate, state, grains=True)
best = result.maximal_complex
unit, = best.macro_units

print("Constituents:", unit.constituents)
print("State for constituent states 00, 10, 01, 11:", unit.mapping)
print("φₛ =", round(float(best.phi), 4))
```

The best system found is a single unit composed of A and B, which is ON when at least
one of them is ON. Its $\varphi_s$ is about thirty times higher, and the third reason
explains nearly all of this. The link between A and B is weak, and a single unit has
{doc}`nothing to cut <system-integration>`. Its $\varphi_s$ is its intrinsic information,
which is only slightly larger than that of the pair.

Grouping does not always raise $\varphi_s$, and the mapping matters. In the paper, this unit
is ON only if both A and B are ON. When it is OFF, it then almost certainly stays OFF. It has
so few alternatives that its $\varphi_s$ is lower than that of the pair. The last part of the
{doc}`tutorial <../tutorials/macro>` compares the two mappings.

## When a group counts as one unit

You can draw a circle around any units and call them one. This one unit can even have a higher
$\varphi_s$ than each of its members, although they do not interact with each other
({ref}`an example <coupling-strength>`). For a macro unit to exist, its constituents must hold
together as a system. A group can be one of a system's intrinsic units only if it meets two
conditions (Eqs. 16 and 17):

1. **It is integrated.** Its constituents, taken as a system, have $\varphi_s > 0$.
2. **Its φₛ is higher than that of any alternative** that could be built from the same micro
   units, with units that are no slower than itself.

The mapping plays no part in this. Another single unit composed of the same micro units,
with another mapping or another number of steps, is not one of the alternatives. Which of
these units is best is settled later, when the systems built from them are compared. Micro
units are exempt from both conditions, because they are where the construction starts.

This departs from the wording of Eq. 17, which allows any alternative with units that are no
slower. A single unit composed of the same micro units is one, and so is the macro unit
itself. But in the first example of the paper, the macro unit has a $\varphi_s$ of 0.788 and
its constituents have 0.005, and it still counts as a unit. Thus, the paper cannot mean the
macro unit itself. PyPhi also excludes single units that take fewer steps, a case that the
example does not settle. This matters only for units that take more than one step.

The same unit can often be constructed in several ways, for example directly from four micro
units, or from two pairs of them. PyPhi counts it once, and it qualifies if one of these ways
meets both conditions.

```{code-cell} python
verdict = pyphi.macro.is_intrinsic_unit(substrate, unit, state)
print("Meets both conditions:", verdict.valid)
print("φₛ of the group:", round(verdict.phi, 4))
print("Alternatives:", verdict.num_competitors)
```

The group of A and B has a small $\varphi_s$, but the two alternatives, A alone and B alone,
have none. Therefore, the group qualifies as a macro unit.

## Systems at different grains compete

A system can be made of micro units, of macro units, or of both. Two systems overlap if
they share any micro units, at whatever grain, and then at most one of them is a complex
(Eq. 20). The competition works in the same way as
{doc}`among systems of micro units <system-integration>`: the system with the highest
$\varphi_s$ is a complex, everything that overlaps it is excluded, and the search continues
with the remaining candidates.

Thus, the grain of a system is not determined first and its boundary second. The same
comparison settles which micro units belong to a complex, how they are grouped into units,
and over how many steps.

## How far a search can go

The number of possible macro units grows extremely fast. Four micro units have 32,767
possible mappings at update grain 1 alone, excluding those that merely relabel the two
states. A search must therefore be limited. By default, PyPhi considers groups of
up to four units, an update grain of 1, and the two common kinds of mapping. Its answer is
the best system *within those limits*, and different limits can find a better one.
{doc}`../howto/grain-search` explains how to set them and how to estimate the cost.
