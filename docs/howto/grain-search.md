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

# Search across grains

A system can have a higher $\varphi_s$ when its units are grouped together or evaluated over
longer time steps than when each unit is considered individually. With `grains=True`,
{func}`pyphi.analyze` also considers these macro units and finds the complexes among all
systems they can form. {doc}`../theory/macro-units` explains the idea, and the
{doc}`tutorial <../tutorials/macro>` shows step by step how PyPhi selects among candidate
systems.

## Run a search

The example has four units in two pairs: A and B, and C and D. The units of a pair are
likely to turn ON when both units of the other pair are ON:

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/plotly_html.py
```

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False


def probability_on(state):
    a, b, c, d = state
    return [
        0.05 + 0.10 * b + 0.80 * (c and d),  # A
        0.05 + 0.05 * a + 0.80 * (c and d),  # B
        0.05 + 0.10 * d + 0.80 * (a and b),  # C
        0.05 + 0.05 * c + 0.80 * (a and b),  # D
    ]


p_on = np.array([probability_on(state) for state in pyphi.utils.all_states(4)])
substrate = pyphi.Substrate(p_on, unit_labels=("A", "B", "C", "D"))
state = (0, 0, 0, 0)

result = pyphi.analyze(substrate, state, grains=True)
result
```

PyPhi compared 80 systems and found one complex. It contains all four units, grouped into
two **macro units**, one for each pair.

Taken separately, the four units form two complexes, and their $\varphi_s$ is almost
thirty times lower:

```{code-cell} python
for complex_ in substrate.complexes(state):
    print(complex_.unit_indices, round(float(complex_.phi), 4))
```

## Read the result

The result is a sequence of complexes, ordered from the highest $\varphi_s$ to the lowest.
`macro_units` gives the macro units that compose a complex:

```{code-cell} python
best = result.maximal_complex

for unit in best.macro_units:
    print(unit.constituents, unit.update_grain, unit.mapping)
```

`constituents`
: The micro units that make up the macro unit, indexed by their position in the network (0 and
  1 are A and B).

`update_grain`
: The number of micro time steps that make up one step of the macro unit.

`mapping`
: The state of the macro unit for each state of its constituents, in the order 00, 10, 01,
  11. `(0, 1, 0, 1)` is ON whenever the first constituent is ON.

To assess how decisive the outcome is, compare the complex with the systems it excluded.
`exclusion_margin` is the difference in $\varphi_s$ between the complex and the best excluded
system:

```{code-cell} python
print("Margin:", round(best.exclusion_margin, 4))

others = sorted(best.excluded, key=lambda system: system.phi, reverse=True)
for system in others[:3]:
    units = [(unit.constituents, unit.mapping) for unit in system.macro_units]
    print(round(float(system.phi), 4), units)
```

The next best systems consist of the same two groups, but with other mappings. A plot shows
the 25 best, with the mapping of each group in parentheses:

```{code-cell} python
result.plot()
```

The result card also counts **unresolved ties**: groups of overlapping systems that tie in
both $\varphi_s$ and $\Phi$. None of them is a complex, even if their $\varphi_s$ is the
highest. They are listed in `result.ties`.

## Get the structure of a complex

The search computes only $\varphi_s$. For all other quantities, build the system from its macro
units. You can use it like any other {class}`pyphi.System`:

```{code-cell} python
system = pyphi.macro.MacroSystem.from_micro(substrate, best.macro_units, state)
system.ces()
```

Each macro unit is named after its constituents.

## Choose what to search

By default, a search considers groups of up to four units over a single time step. Pass
{class}`pyphi.macro.SearchBounds` to change that:

| To consider | Set | Default |
| --- | --- | --- |
| Larger groups, or only small ones | `max_micro_units`, the maximum number of units in one group | 4 |
| Units over several time steps | `max_update_grain`, the maximum number of steps | 1 |
| Macro units composed of macro units | `max_depth=2` | 1 |
| Every possible mapping | `mappings="EXHAUSTIVE"`, for groups of up to three units | Only {func}`coarse-grainings <pyphi.macro.coarse_grain>` and {func}`black boxes <pyphi.macro.blackbox>` |

```{code-cell} python
bounds = pyphi.macro.SearchBounds(max_micro_units=2, mappings="EXHAUSTIVE")
exhaustive = pyphi.analyze(substrate, state, grains=bounds).maximal_complex
exhaustive.macro_units == best.macro_units
```

A complex is the best system *within these limits*. Wider limits can yield a different complex,
so report the search bounds alongside your result.

### Restrict candidates to a subset

Pass `subset` to limit candidate systems to a subset of micro units (by index or label) while
keeping every other unit of the substrate in the universe as background:

```{code-cell} python
restricted = pyphi.analyze(substrate, state, subset=("A", "B"), grains=True)
restricted
```

Units outside `subset` still condition causes and effects and remain available for background
apportionment when `apportionment="ENUMERATE"`.

Because recursive exclusion compares overlapping candidates, a restricted search returns the
complexes *among candidates within `subset`*, which can differ from a full search whenever a
better candidate includes units outside `subset` (as above, where the full complex spans all
four units). When every unit outside `subset` has no inputs or no outputs in the substrate—for
instance, feedforward sensory or readout units—no candidate containing one can have
$\varphi_s > 0$, so restricting `subset` to the remaining units matches the full search while
evaluating far fewer candidates. `result.subset` records the restricted indices, and
`pyphi.estimate_analysis(substrate, subset=..., grains=...)` counts the reduced search space.

(cost-of-a-grain-search)=
### Estimate the cost first

The number of possible systems grows rapidly with network size. Estimate the bound before
starting:

```{code-cell} python
pyphi.macro.SearchBounds().estimate(substrate).distinct_systems_upper_bound
```

| Units in the network | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- |
| Systems, at most | 50 | 343 | 2,641 | 23,123 | 222,167 |

These are upper bounds. A group qualifies as a macro unit only if it forms an intrinsic unit,
so most searches compare far fewer systems (80 in the example above). We tested ten random
networks of six units and ten of seven. On one core, a search took 0.4 to 1.3 seconds with six
units and 1 to 5 seconds with seven. {doc}`Four cores <parallel>` save more time in longer
searches: one that compared 6,560 systems in a network of eight units took 10 seconds instead
of 28. A smaller `max_micro_units` saved time in only four of the 20 networks, because in the
others no group of more than two units formed an intrinsic unit.

### Include longer time steps

The state of a unit with an update grain of 2 depends on the last two states of its
constituents, so the search requires both of them. Provide the earliest state first and the
current state last:

```{code-cell} python
history = [(0, 0, 0, 0), (0, 0, 0, 0)]
bounds = pyphi.macro.SearchBounds(max_update_grain=2)

longer = pyphi.analyze(substrate, history, grains=bounds)
print(len(longer.records), "systems compared")
print([unit.update_grain for unit in longer.maximal_complex.macro_units])
```

Here the best units still take a single step. Different units within the same system can also
have different update grains. `bounds.max_micro_grain` gives the number of states that a search
requires.

## Test a grouping of your own

If you already have a candidate grouping in mind (for example, neurons in a minicolumn acting
as a single unit), describe the group as a macro unit and validate it:

```{code-cell} python
from pyphi.macro import MacroUnit, coarse_grain, is_intrinsic_unit

pair = MacroUnit(
    constituents=(0, 1),
    update_grain=1,
    mapping=coarse_grain(2, on_counts={1, 2}),  # ON if one or both are ON
)
is_intrinsic_unit(substrate, pair, state).valid
```

A and B can form a single macro unit: as a system, they are integrated, and more so than any
alternative grouping of the same constituents. Whether they belong to the complex depends on
the full search, which compares all candidate systems. A and C cannot form a macro unit, and
`reason` indicates why:

```{code-cell} python
mixed = MacroUnit((0, 2), update_grain=1, mapping=pair.mapping)
is_intrinsic_unit(substrate, mixed, state).reason.name
```

`MacroSystem.from_micro` also accepts groups that do not qualify as intrinsic units, so
validate your macro units before interpreting the system they form.

## If something goes wrong

`WorkLimitExceeded`
: The units of this network can form more than a million systems, which would require more than
  15 GB of memory. This happens when almost any group of units qualifies as a macro unit, for
  example when all units follow the average of the others. Set a lower `max_micro_units`. If
  you have the memory and time, set a higher `max_systems` instead.

A warning states that systems "were dropped from the search"
: No earlier state could have led to the current state of these systems, so they have no
  $\varphi_s$. If all of them have longer update grains, the search compared only the shorter
  ones.

There are no complexes
: In a network {ref}`without any noise <deterministic-systems>`, $\varphi_s$ is zero for
  every group of units, so no group qualifies as an intrinsic unit and there is no complex at
  any grain.

A `ValueError` indicates that the search is not defined
: Grain search requires binary units and IIT 4.0, with the default background conditioning
  (`background_conditioning="CAUSAL_MARGINALIZATION"`).

## References

- Marshall W, Findlay G, Albantakis L, Tononi G (2026). Intrinsic units: identifying a
  system's causal grain. *Neuroscience of Consciousness* 2026(1): niag013.
  <https://doi.org/10.1093/nc/niag013>
