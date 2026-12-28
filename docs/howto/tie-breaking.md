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

# Check for ties and near-ties

An analysis chooses one cause and effect state for the system, one minimum partition, and
one cause and one effect for each mechanism. If two candidates were equally good, or
almost, a tiny change to the network could give a different answer. This guide shows how
to find out, and what to do about it. For the rules that IIT uses to resolve ties, see
{doc}`../theory/ties`.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## Was anything tied?

Small, symmetric networks often have ties, such as this grid of three identical units:

```{code-cell} python
analysis = pyphi.analyze(pyphi.examples.grid3_substrate(), (0, 0, 0))

print("System:    ", analysis.sia.tied_selections)
print("Mechanisms:", analysis.ces.reading_status)
```

Two partitions of the system are tied, because the grid is symmetric. The causes and
effects of the mechanisms are not.

| Check | What it tells you |
| --- | --- |
| `sia.tied_selections` | Which of the system's choices were tied: `"partition"`, `"cause_state"`, `"effect_state"`. Empty if none. |
| `sia.ties` | The analyses for each of the tied states of the system. Tied partitions are {ref}`not listed <list-tied-partitions>`. |
| `ces.reading_status` | `"unique"` if only one combination of causes and effects gives the largest $\Phi$, `"tied"` if several do, `"indeterminate"` if they also give different structures, and `"unknown"` if PyPhi couldn't tell. |
| `complex_.effectively_tied` | Whether another system that shares units had the same $\varphi_s$. |
| `mice.purview_ties` | The tied purviews of one mechanism, where `mice` is a distinction's `cause` or `effect`. |

A tie between partitions is harmless, because IIT takes the largest $\varphi_s$ among them.
A tie between states is harmless if PyPhi resolved it, which it does by comparing first
$\varphi_s$ and then $\Phi$. If `ces.reading_status` is `"tied"` or `"indeterminate"`,
$\Phi$ is reliable, but the purviews and relations of individual distinctions are one
choice among several. Say so if you interpret them.

(check-missed-ties)=
## Was a tie missed?

If the units of a network are equally strong, PyPhi can {ref}`miss a tie between partitions
<missed-partition-ties>`, and $\varphi_s$ is then too small. To find out, repeat the
analysis with probabilities that a computer can store exactly, such as multiples of
$2^{-20}$. These two units copy each other, with 30% noise:

```{code-cell} python
import numpy as np

p_on = np.array([[0.3, 0.3], [0.3, 0.7], [0.7, 0.3], [0.7, 0.7]])
rounded = np.round(p_on * 2**20) / 2**20

for probabilities in (p_on, rounded):
    sia = pyphi.analyze(pyphi.Substrate(probabilities), (1, 0), compute="sia")
    print("φₛ =", round(float(sia.phi), 4))
```

Rounding changes the probabilities by less than a millionth. If $\varphi_s$ changes much more
than that, as it does here, PyPhi missed a tie, and the second value is the right one.

## Was anything nearly tied?

A **margin** is the distance between the winner and the best other candidate. Compare it
with how well you know the transition probabilities.

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
sia = pyphi.analyze(substrate, (0, 1, 1), compute="sia")

print("Partition:", round(sia.partition_margin, 4))
print("States:   ", {str(d): round(m, 4) for d, m in sia.state_margins.items()})
```

The network's cause state won by only 0.0035 ibits. If these probabilities had been
measured, with an error of a percent or so, another state could just as well have won.

| Margin | Compares | In units of |
| --- | --- | --- |
| `sia.partition_margin` | Partitions of the system | $\varphi$ divided by the {ref}`capacity <partition-capacity>` of the partition |
| `sia.state_margins` | Cause and effect states of the system | Intrinsic specification |
| `complex_.exclusion_margin` | Overlapping systems | $\varphi_s$ |
| `mice.purview_margin`, `mice.state_margin`, `mice.partition_margin` | The candidates for one mechanism | $\varphi$, intrinsic specification, normalized $\varphi$ |

`explain()` lists the margins of a result, and `sia.to_pandas()` has them as columns. (An
`Analysis` has more to show, so its own table leaves them out.)

To see what would have been chosen instead, look at the next best state and the next best
partition, `sia.runner_up`:

```{code-cell} python
print("Cause state:", sia.system_state.cause.runner_up_state)
print("φ over the partition:", round(float(sia.runner_up.phi), 4))
sia.runner_up.partition
```

To see whether a small margin matters, change the probabilities by about as much as they are
uncertain, and repeat the analysis:

```{code-cell} python
rng = np.random.default_rng(0)
p_on = np.asarray(substrate.tpm)

for _ in range(6):
    changed = np.clip(p_on + rng.normal(0, 0.01, p_on.shape), 0, 1)
    result = pyphi.analyze(pyphi.Substrate(changed), (0, 1, 1), compute="sia")
    specified = result.system_state
    print(
        "cause", specified.cause.state,
        "effect", specified.effect.state,
        "φₛ =", round(float(result.phi), 3),
    )
```

In the last two, the network specifies a different effect or cause state. It isn't
integrated with respect to that state, so $\varphi_s$ drops to zero.

{doc}`estimate-from-data` does this properly for probabilities that were estimated from
recordings, and {doc}`landscape` finds the exact point at which a choice changes.

(missing-margins)=
## A margin is missing or too large

`partition_margin` is `None` if there was only one partition, or if PyPhi stopped before it
had looked at all of them. By default it stops as soon as it finds a partition that makes
no difference, because $\varphi$ is then zero whatever the others do. To get the margin
anyway, turn this off. PyPhi then looks at every partition, and may report another one of those
that make no difference:

```{code-cell} python
stopped = pyphi.analyze(substrate, (1, 1, 0), compute="sia")
with pyphi.config.override(shortcircuit_sia=False):
    complete = pyphi.analyze(substrate, (1, 1, 0), compute="sia")

for sia in (stopped, complete):
    print("φₛ =", float(sia.phi), " margin =", sia.partition_margin)
```

Don't combine this with the `formalism=` argument, which resets the option to its default.
To use another version of IIT as well, pass its preset to `override`, as in
`override(**pyphi.iit4_2023, shortcircuit_sia=False)`.

The option applies to mechanisms as well. If a mechanism has no cause, PyPhi also doesn't
look for its effect, unless you set `shortcircuit_distinctions=False`. The faster search,
`mip_search="UPPER_BOUND"`, gives no margin for partitions of the system or for purviews.

`purview_margin` compares only purviews whose units are all connected with the mechanism. A
purview with an unconnected unit is never the best, but it can be the second best. If you
gave the network's connections with `cm=`, the margin can therefore be too large or missing.
For the exact margin, repeat the analysis without `cm=`.

## Choose how ties are resolved

If you need results that follow a different convention, for example that of another
implementation, you can change how PyPhi chooses. In this network, the unit C has two
effects that are equally strong, one over B and one over A and B:

```{code-cell} python
system = pyphi.examples.basic_system()
effect = system.mie(("C",))
[(tied.purview, float(tied.phi)) for tied in effect.purview_ties]
```

PyPhi reports the first one. To prefer larger purviews, add a second criterion, which is
used only when the first is tied:

```{code-cell} python
with pyphi.config.override(purview_tie_resolution=["PHI", "PURVIEW_SIZE"]):
    print(system.mie(("C",)).purview)
```

There are four options, under `pyphi.config.formalism.iit`. Each takes one criterion or a
list of them.

| Option | For ties between | Chooses the | Default |
| --- | --- | --- | --- |
| `state_tie_resolution` | States of a purview | largest | `"PHI"` |
| `purview_tie_resolution` | Purviews of a mechanism | largest | `"PHI"` |
| `mip_tie_resolution` | Partitions of a mechanism | smallest | `["NORMALIZED_PHI", "NEGATIVE_PHI"]` |
| `sia_tie_resolution` | Partitions of a system | smallest | see below |

If the criteria leave several candidates, PyPhi takes the first in its fixed order. When
it assembles the structure, it still chooses among tied causes and effects of a
mechanism by the largest $\Phi$. The states of a system are always resolved as described
in {doc}`../theory/ties`, and this can't be changed.

The default for the partitions of a system prefers the smallest normalized $\varphi$, and
then the largest $\varphi$, as in the 2023 paper:

```{code-cell} python
pyphi.config.formalism.iit.sia_tie_resolution
```

(list-tied-partitions)=
The last criterion, `PARTITION_LEX`, tells any two partitions apart, so PyPhi reports only
one. To see all partitions that are tied, leave it out:

```{code-cell} python
grid = pyphi.examples.grid3_substrate()
criteria = ["NORMALIZED_PHI", "NEGATIVE_PHI"]
with pyphi.config.override(sia_tie_resolution=criteria):
    sia = pyphi.analyze(grid, (0, 0, 0), compute="sia")

len(sia.ties)
```

The presets for {doc}`earlier versions of IIT <earlier-versions>` set these options to match
their papers. `iit3`, for example, prefers larger purviews.

:::{dropdown} All criteria

| Name | Compares |
| --- | --- |
| `PHI` | $\varphi$ |
| `NEGATIVE_PHI` | $\varphi$, with the sign reversed |
| `NORMALIZED_PHI` | $\varphi$ divided by the {ref}`capacity of the partition <partition-capacity>` |
| `NEGATIVE_NORMALIZED_PHI` | The same, with the sign reversed |
| `SIGNED_NORMALIZED_PHI` | Normalized $\varphi$ before negative values are set to zero |
| `PURVIEW_SIZE` | The number of units in the purview |
| `NEGATIVE_PURVIEW_SIZE` | The same, with the sign reversed |
| `PARTITION_LEX` | The partitions themselves, in lexicographic order |
| `NONE` | Nothing. As the only criterion, it also turns off the choice of the best candidate, so don't use it alone. |

A name says what is compared. Whether the largest or the smallest value wins depends on
the option, so use the `NEGATIVE_` version to prefer the opposite.
:::

## See how a structure was chosen

When the causes or effects of several mechanisms are tied, PyPhi looks for the combination
with the largest $\Phi$. `ces.distinctions.resolution_method` says how it did that.

| Method | Meaning |
| --- | --- |
| `"unique"` | There was only one combination, or the structure is empty. |
| `"equivalent"` | All combinations give the same relations. |
| `"exhaustive"` | PyPhi compared every combination. |
| `"exact"` | There were too many to compare. PyPhi proved which one is best without comparing them all. |
| `"greedy"` | PyPhi chose the best option for one mechanism after another. The result can fall short of the largest $\Phi$. This happens only if you allow it. |
| `None` | Not recorded, for example in an old file. |

If there are too many combinations and no proof is found within the search budget, PyPhi
raises an `UnresolvedCompositionError`. {doc}`../reference/errors` explains what to do then.

### List the tied combinations

`ces.distinctions.composition` records the choices. In this example, the second unit has
two effects to choose from. Both give the same $\Phi$, but different structures:

```{code-cell} python
p_on = 1 - np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
with pyphi.config.override(**pyphi.iit4_2023):
    ces = pyphi.Substrate(p_on).ces((0, 0))

print("Status:", ces.reading_status)
for choice in ces.distinctions.composition.options:
    for group in choice.groups:
        for (cause, cause_state), (effect, effect_state) in group:
            print("mechanism", choice.mechanism, "cause", cause, cause_state,
                  "effect", effect, effect_state)
```

Causes and effects in the same group contribute equally to $\Phi$ whatever the other
mechanisms do. Each row of `composition.maximizers` picks one group per mechanism, and
`composition.selected` is the row that is reported. `composition.complete` says whether
all maximizing combinations are listed.
