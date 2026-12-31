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

# Check for ties and choose how they are resolved

An analysis makes several choices: the cause and effect state of the system, its minimum
partition, the cause and effect of each mechanism, and which of several overlapping systems
are complexes. When candidates tie, or nearly tie, a small change to the network can alter
the selection. This guide shows how to find ties and margins, what to report, and how to change
the rules by which PyPhi resolves ties. For the rules of IIT 4.0, see {doc}`../theory/ties`.

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

(what-to-report)=
## What a tie means, and what to report

In the first column, `sia` is `analysis.sia` and `ces` is `analysis.ces`.

| What you see | What it means | What to report |
| --- | --- | --- |
| `sia.tied_selections` contains `"partition"` | Several partitions have the same normalized $\varphi$. The one with the largest $\varphi$ counts, so $\varphi_s$ is unique. If that leaves several, PyPhi shows one of them. | $\varphi_s$. If you report the partition, note that others tie with it. |
| `sia.tied_selections` contains `"cause_state"` or `"effect_state"` | Several states have the same intrinsic specification. If `sia.state_tie` is `None`, $\varphi_s$ decided between them. Otherwise, one of the next four rows applies. | $\varphi_s$, and the selected state |
| `sia.state_tie.status` is `"resolved"` | One of the states gives the largest $\Phi$. | $\varphi_s$, $\Phi$, the state, and the fact that $\Phi$ broke the tie |
| … `"extrinsic"` | The states give structures that are identical except for the names of units and states. | $\varphi_s$ and $\Phi$. If you report the state or structure, note that it has an identical counterpart up to relabeling. |
| … `"nonunique"` | The states give different structures with the same $\Phi$, so the system is not a complex. $\varphi_s$ is 0. If it was positive for each of the states, `sia.reasons` contains `NONUNIQUE_SYSTEM_STATE`. | $\varphi_s = 0$, the reason, and `sia.pre_specificity_phi`, the value that the states have in common. If you report the structure, note that it is one of several. |
| … `"inapplicable"` | $\varphi_s$ is 0 for all of the states, and $\Phi$ was not compared (as with `compute="sia"`). | $\varphi_s = 0$ |
| `ces.reading_status` is `"unique"` | Only one combination of causes and effects gives the largest $\Phi$. | $\Phi$, distinctions, and relations |
| … `"tied"` | Several combinations do. PyPhi found no difference between their structures, but this does not prove that there is none. | $\Phi$. The cause, effect, and relations of a single distinction can be one choice among several. |
| … `"unknown"` | This combination gives the largest $\Phi$. PyPhi could not determine whether others also achieve it. | The same as for `"tied"` |
| … `"indeterminate"` | Several combinations give the largest $\Phi$, and their structures differ in more than the names of units and states. | $\Phi$, and that the distinctions and relations belong to one structure among several |
| … `"uncertified"` | Another combination may give a larger $\Phi$. This occurs only with `allow_greedy_composition=True` when unfolding a single structure (never when an exact $\Phi$ is required to resolve tied system states or candidate complexes). | $\Phi$ as a lower bound, and that the search was approximate |
| `substrate.complexes(state).ties` is not empty | Overlapping systems tied in $\varphi_s$ and $\Phi$, so none of them is a complex. | The complexes, and the systems that tied |
| `complex_.is_maximal` is `True` for several complexes | They share no units and have the same $\varphi_s$, so all of them exist. `substrate.maximal_complex(state)` returns only the first. | All of them |
| `complex_.effectively_tied` is `True` for one of the complexes | An overlapping system has the same $\varphi_s$, up to rounding. | The complex, and `complex_.exclusion_margin` |

## Was anything tied?

Look at the analysis of the system, `analysis.sia`, and at the structure, `analysis.ces`:

```{code-cell} python
grid = pyphi.examples.grid3_substrate()
analysis = pyphi.analyze(grid, (0, 0, 0))

print("System ties:", analysis.sia.tied_selections)
print("State tie:  ", analysis.sia.state_tie)
print("Readings:   ", analysis.ces.reading_status)
```

In this grid of three units, two partitions of the system tie. The states of the system
do not, and only one combination of causes and effects gives the largest $\Phi$. (A
{term}`mechanism reading` is one of several causes or effects that a mechanism specifies
equally well.) `sia.ties` contains the analyses for the tied *states* of a system, even when
they reduce $\varphi_s$ to zero because their structures differ. Tied partitions
{ref}`are not listed there <list-tied-partitions>`.

For overlapping systems, {meth}`~pyphi.substrate.Substrate.complexes` returns the complexes.
Its attribute `ties` lists every group of systems that tied, even when no complex is left.
Take three units, each of which turns ON when at least one of the others is ON, with 10%
noise:

```{code-cell} python
or3_tpm = np.array(
    [
        [
            0.9 if (b or c) else 0.1,
            0.9 if (a or c) else 0.1,
            0.9 if (a or b) else 0.1,
        ]
        for a, b, c in pyphi.utils.all_states(3)
    ]
)
or3 = pyphi.Substrate(or3_tpm, unit_labels=("A", "B", "C"))
or3.complexes((1, 0, 0))
```

The card calls such a group an *unresolved tie*. Here two pairs tie, {A, B} and {A, C}, and
no complex is left.

If a complex exists, it also has an exclusion margin, which measures how close the strongest
overlapping system came:

```{code-cell} python
fig1a = pyphi.examples.iit4_2023_fig1a_substrate()
complex_ = fig1a.complexes((0, 1, 1))[0]
margin = round(float(complex_.exclusion_margin), 4)
complex_.unit_indices, margin, complex_.effectively_tied
```

For a single mechanism, `distinction.cause.purview_ties` and
`distinction.effect.purview_ties` list the purviews that tied.

## Was anything nearly tied?

A **margin** is the gap between the best candidate and the next one. A result is flagged as
*effectively tied* if a margin is zero, up to rounding.

| Margin | Compares | In units of |
| --- | --- | --- |
| `sia.partition_margin` | Partitions of the system | Normalized $\varphi$: $\varphi$ divided by the {ref}`capacity <partition-capacity>` of the partition |
| `sia.state_margins` | Cause and effect states of the system | Intrinsic specification |
| `complex_.exclusion_margin` | Overlapping systems | $\varphi_s$ |
| `mice.purview_margin`, `mice.state_margin`, `mice.partition_margin` | Candidates for one mechanism, where `mice` is the `cause` or the `effect` of a distinction | $\varphi$, intrinsic specification, and normalized $\varphi$, respectively |

```{code-cell} python
sia = pyphi.analyze(fig1a, (0, 1, 1), compute="sia")

print("φₛ:       ", round(float(sia.phi), 4))
print("Partition:", round(sia.partition_margin, 4))
print("States:   ", {str(d): round(m, 4) for d, m in sia.state_margins.items()})
```

The cause state of this network won by only 0.0035 ibits. `explain()` lists every margin of
a result, and `sia.to_pandas()` includes them as columns. To see what would have been chosen
next, inspect `runner_up_state` and `sia.runner_up`:

```{code-cell} python
print("Next best cause state:", sia.system_state.cause.runner_up_state)
for name, result in (("minimum", sia), ("next best", sia.runner_up)):
    print(
        f"{name} partition: φ = {float(result.phi):.4f},",
        result.partition.num_connections_cut(), "connections cut",
    )

sia.runner_up.partition
```

Partitions are compared by $\varphi$ divided by the number of connections that they cut, here
0.1339 / 2 = 0.067 and 0.3755 / 4 = 0.094. Two partitions can therefore be close in this
comparison although one of them has almost three times the $\varphi$ of the other.

If your probabilities come from a theoretical model, a small margin indicates that the model
lies near a boundary where the selection changes ({doc}`landscape` locates that boundary). If
they were estimated from data, perturb them within their uncertainty and check whether a
different state or partition is selected:

```{code-cell} python
rng = np.random.default_rng(0)
p_on = np.asarray(fig1a.tpm)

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

In the last two runs, perturbations of about 0.01 are enough to switch the specified effect or
cause state. The network is not integrated with respect to that state, so $\varphi_s$ drops to
zero. {doc}`estimate-from-data` shows how to do this with the uncertainty of an estimate.

(missing-margins)=
## A margin is missing

`partition_margin` is `None` if there was only one partition or if PyPhi stopped before
identifying the second-best one. By default, it stops at the first partition that yields
$\varphi = 0$, because $\varphi$ is then zero regardless of the remaining partitions
({ref}`tie-early-stop`). To obtain the margin anyway, set `shortcircuit_partitions=False`.
PyPhi then finds the partition with the lowest value and may report a different partition that
yields $\varphi = 0$:

```{code-cell} python
stopped = pyphi.analyze(fig1a, (1, 1, 0), compute="sia")
with pyphi.config.override(shortcircuit_partitions=False):
    complete = pyphi.analyze(fig1a, (1, 1, 0), compute="sia")

for sia in (stopped, complete):
    print("φₛ =", float(sia.phi), " margin =", sia.partition_margin)
```

Do not combine this with the `formalism=` argument, which resets the option to its default.
To use another version of IIT as well, pass its preset to `override`, as in
`override(pyphi.iit4_2023, shortcircuit_partitions=False)`.

Even with this option, there is no margin when $\varphi_s$ is zero regardless of the
partitions: when the system is not {ref}`connected as a whole or has no cause or no effect
<zero-system-phi>`. PyPhi then does not evaluate any partitions.

This option also provides mechanism partition margins, though not always the partition with
the lowest value ({ref}`tie-early-stop`). If a mechanism has no cause or no effect, PyPhi
likewise skips evaluating the other direction unless you set `shortcircuit_distinctions=False`.
The approximate search for very large systems, `mip_search="UPPER_BOUND"`, does not provide a
partition margin for the system.

`purview_margin` compares only the purviews that {meth}`System.potential_purviews
<pyphi.system.System.potential_purviews>` returns, and is `None` if there is only one. The
others are those for which missing connections make $\varphi$ zero, and those with a unit
that has no connection with the mechanism ({ref}`skipped-purviews`). Such a unit never
increases $\varphi$, but a purview with it can be the second best. To compare with it, compute
its $\varphi$ with {meth}`System.find_mip <pyphi.system.System.find_mip>`.
PyPhi infers the connections from the transition probabilities, so whether you pass them
explicitly via `cm=` does not affect this.

## See how a structure was chosen

When the causes or effects of several mechanisms tie, PyPhi searches for the combination with
the largest $\Phi$ ({doc}`../theory/algorithms`). `ces.distinctions.resolution_method` reports
how it was found:

| `resolution_method` | Meaning |
| --- | --- |
| `"unique"` | There was only one combination, or the structure is empty. |
| `"equivalent"` | All combinations give the same $\Phi$. |
| `"exhaustive"` | PyPhi compared every combination, up to 4,096. |
| `"exact"` | There were more. PyPhi proved which one is best without comparing them all. |
| `"greedy"` | The search reached its limit, and this is the best combination found. $\Phi$ can fall short of the largest value. This occurs only with `allow_greedy_composition=True` when unfolding a single structure (never when an exact $\Phi$ is required to resolve tied system states or candidate complexes). |
| `None` | Not recorded, for example in an old file. |

Whether other combinations give the same $\Phi$ is a different question, which
`ces.reading_status` answers.

`ces.distinctions.composition` records the choices. In this example, the second unit has two
effects to choose from. Both give the same $\Phi$, but different structures:

```{code-cell} python
off = np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
with pyphi.config.override(pyphi.iit4_2023):
    ces = pyphi.Substrate(1 - off).ces((0, 0))

choices = ces.distinctions.composition
print("status:", ces.reading_status)
print("largest Φ:", choices.maximizers, " shown:", choices.selected)
for option in choices.options:
    for number, group in enumerate(option.groups):
        for (cause, cause_state), (effect, effect_state) in group:
            print(
                f"mechanism {option.mechanism}, group {number}:",
                "cause", cause, cause_state, "effect", effect, effect_state,
            )
```

Causes and effects in the same group contribute equally to $\Phi$, regardless of the other
mechanisms. Each row of `maximizers` selects one group per mechanism, and `selected` is the
row displayed by the structure. `distinct_witness` holds a combination whose structure differs
from the one shown, if PyPhi found one.

If there are too many combinations, PyPhi may reach its search limit without a proof of
optimality. It then raises an `UnresolvedCompositionError`
({ref}`what you can do about it <unresolved-composition>`). With
`allow_greedy_composition=True`, PyPhi instead returns the best combination found, and
`composition.gap_upper_bound` gives an upper bound on how much larger $\Phi$ could be. Greedy
fallback does not apply when selection requires an exact answer (such as deciding between tied
system states or overlapping candidate complexes); in those cases, PyPhi still raises
`UnresolvedCompositionError`.

## Choose how ties are resolved

Four options of `pyphi.config` set the rules. Each takes the name of a rule, or a list of names
that are applied in order:

| Option | For ties between | Chooses the | Default in IIT 4.0 |
| --- | --- | --- | --- |
| `purview_state_tie_resolution` | States of a purview | largest | `"PHI"` |
| `purview_tie_resolution` | Purviews of a mechanism | largest | `"PHI"` |
| `mechanism_partition_tie_resolution` | Partitions of a mechanism | smallest | `("NORMALIZED_PHI", "NEGATIVE_PHI")` |
| `system_partition_tie_resolution` | Partitions of a system | smallest | `("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")` |

The $\varphi$ of a mechanism or a system is that over the partition with the smallest value.
Accordingly, the first rule for partitions must be `NORMALIZED_PHI`, `SIGNED_NORMALIZED_PHI`,
or `PHI`. The tie-breaking rules for system states and for overlapping systems cannot be
changed ({doc}`../theory/ties`).

As an example, unit C in this network has two equally strong effects. A second rule, applied
only when the first is tied, determines which one it specifies:

```{code-cell} python
system = pyphi.examples.basic_system()
with pyphi.config.override(purview_tie_resolution=["PHI", "PURVIEW_SIZE"]):
    large = system.mie(("C",)).purview
with pyphi.config.override(purview_tie_resolution=["PHI", "NEGATIVE_PURVIEW_SIZE"]):
    small = system.mie(("C",)).purview
large, small
```

Such a rule can change the $\Phi$ of a structure, because only the causes and effects that are
still tied after it are compared by $\Phi$. With the default, these are all that have the
largest $\varphi$, as IIT 4.0 requires.

(list-tied-partitions)=
The last rule for the partitions of a system, `PARTITION_LEX`, picks one of those that are
still tied. How the units are numbered matters for this only if the partitions are mirror
images of each other. To see every partition that is still tied, omit this rule.
`sia.ties` then contains an analysis for each:

```{code-cell} python
criteria = ["NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI"]
with pyphi.config.override(system_partition_tie_resolution=criteria):
    sia = pyphi.analyze(grid, (0, 0, 0), compute="sia")

for tied in sia.ties:
    print(tied.to_pandas()["partition"][0])
```

A result with $\varphi = 0$ lists only one partition, even after a complete search: a single
partition yielding $\varphi = 0$ already establishes that the system or mechanism is
reducible, and there can be hundreds of millions of others. If more than 65,536 partitions
tie, {ref}`not all of them are listed <too-many-ties>`.

:::{dropdown} All rules

| Name | Compares |
| --- | --- |
| `PHI` | $\varphi$ |
| `NEGATIVE_PHI` | $\varphi$, with the sign reversed |
| `NORMALIZED_PHI` | $\varphi$ divided by the {ref}`capacity of the partition <partition-capacity>` |
| `NEGATIVE_NORMALIZED_PHI` | The same, with the sign reversed |
| `SIGNED_NORMALIZED_PHI` | Normalized $\varphi$ before negative values are set to zero |
| `PURVIEW_SIZE` | The number of units in the purview (not for the partitions of a system) |
| `NEGATIVE_PURVIEW_SIZE` | The same, with the sign reversed |
| `PARTITION_LEX` | The connections that the partitions cut, in a fixed order |

Each rule name specifies the quantity being compared. Whether the largest or smallest value
wins depends on the option, so use the `NEGATIVE_` variant to reverse the preference.
:::

The presets for {doc}`earlier versions of IIT <earlier-versions>` set these options to match
their papers. `pyphi.iit3`, for example, prefers larger purviews. The
{doc}`list of settings </reference/configuration>` describes each option.
