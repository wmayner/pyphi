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

# Estimate the cost before you run

PyPhi computes exact values, and the work this takes grows faster than exponentially with
the number of units. One more unit can turn minutes into hours, and three more can put an
analysis out of reach. An estimate takes a moment and indicates what to expect.

## How large can a system be?

On a single processor core with default settings, these analyses typically finish within a
few minutes. {doc}`/theory/computational-complexity` reports measured runtimes and shows how
widely they vary.

| Analysis | Practical size |
| --- | --- |
| $\varphi_s$ of one system (`compute="sia"`) | 18 units |
| Φ-structure of one system (distinctions, relations, and Φ) | 8 units |
| All complexes of a network ({meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>`) | 12 units |

What matters is the number of units in the *system*. The surrounding network can be much
larger, unless its units have many inputs ({ref}`many-inputs`). For systems beyond these
sizes, see {doc}`large-systems`.

## Estimate an analysis

Pass {func}`pyphi.estimate_analysis <pyphi.cost.estimate_analysis>` the same arguments as
{func}`pyphi.analyze`. It counts the required operations without computing any $\varphi$. The
state is optional; provide it if your network has equivalent units, because symmetric units in
the same state eliminate much of the work ({ref}`symmetric-networks`).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig6d_substrate()
estimate = pyphi.estimate_analysis(substrate)
estimate
```

`estimated_seconds` converts the counts into an estimated single-core runtime. `walk_capped`
indicates whether PyPhi stopped before finishing the count. Always check both, because the
estimate is incomplete and too low when `walk_capped` is `True`
({ref}`what to do then <capped-estimate>`):

```{code-cell} python
estimate.estimated_seconds, estimate.walk_capped
```

The time is for one state. For several states or systems, multiply it by their number.

Use it to distinguish minutes from days, not to predict exact completion times. In our
measurements, it was almost always accurate within a factor of four for networks with random
probabilities. For the Φ-structures of mixed logic-gate networks, it was up to 7 times too
high, and for a ring of 8 parity gates, 66 times too high. Under IIT 3.0, it was up to 10 times
too high for sparsely connected networks. This example takes about 5 seconds.

Now compare the Φ-structure with $\varphi_s$ alone:

```{code-cell} python
round(pyphi.estimate_analysis(substrate, compute="sia").estimated_seconds, 3)
```

Starting at 8 units, the runtime for $\varphi_s$ varies more widely across networks. The
search for the minimum partition ends as soon as it finds a partition with φ = 0, and it takes
longer if many partitions come close to the minimum. In our measurements with up to 17 units,
the estimate was up to 25 times too high for networks of logic gates. It was up to 23 times
too low for rings of parity gates, and up to 10 times too low for fully connected networks
with random probabilities.

### Plan for a network you have not built yet

The counts depend only on which units influence one another, so any network with the same
connections will suffice. This table is for fully connected networks:

```{code-cell} python
import numpy as np
import pandas as pd
from pyphi.substrate_generator import build_substrate


def fully_connected(n):
    return build_substrate("sigmoid", np.ones((n, n)))


pd.DataFrame(
    [
        {
            "units": n,
            "φₛ (s)": pyphi.estimate_analysis(
                fully_connected(n), compute="sia"
            ).estimated_seconds,
            "Φ-structure (s)": pyphi.estimate_analysis(
                fully_connected(n)
            ).estimated_seconds,
        }
        for n in range(4, 11, 2)
    ]
).round(2).set_index("units")
```

(capped-estimate)=
## If the count is incomplete

Counting takes longest for large systems in which each unit is connected to only a few
others. PyPhi stops after `limit` steps, one million by default, which takes about five
seconds. The card then has the row *Counting stopped early*, and `estimate.walk_capped` is
`True`. The counts and the time include only what PyPhi had counted up to that point. Raise
`limit` to get the full count. Consider a ring of ten units, each connected to itself and its
two neighbors, for which 10,000 steps are too few:

```{code-cell} python
ring = np.eye(10) + np.roll(np.eye(10), 1, axis=1) + np.roll(np.eye(10), -1, axis=1)
network = build_substrate("sigmoid", ring)

for limit in (10_000, 1_000_000):
    estimate = pyphi.estimate_analysis(network, limit=limit)
    print(estimate.walk_capped, round(estimate.estimated_seconds), "s")
```

## Reduce the work

- **Compute less.** `compute="sia"` gives $\varphi_s$ without the Φ-structure, and
  `compute="distinctions"` gives the distinctions alone.
- **Analyze fewer units.** Choose a system with `subset=`. The other units become
  {term}`background units`.
- **Use more cores**, on one computer ({doc}`parallel`) or on a cluster ({doc}`campaigns`).
- **Compute a partial or approximate answer.** A scope restricts the mechanisms and purviews,
  and a faster search finds $\varphi_s$ of a larger system without guaranteeing exactness.
  {doc}`large-systems` explains both.

Keep the default partition schemes. The restricted ones are slower, and they compute a
different quantity.

(estimate-state-tie)=
## What the estimate leaves out

- **Ties between specified states.** If a system specifies several states equally well,
  PyPhi searches for a minimum partition for each. If they also have the same positive
  $\varphi_s$, it compares their Φ, which requires computing the system's distinctions even
  with `compute="sia"`. To see how much work that could be, estimate
  `compute="all_distinctions"`. Ties are common in symmetric networks
  ({doc}`/theory/ties`). They can make $\varphi_s$ take hundreds of times longer than
  estimated: 9 seconds instead of 0.07 for a ring of 12 parity gates, for example.
- **Ties between causes or effects.** If units are symmetric, a mechanism can have dozens of
  tied causes and effects and hundreds of tied partitions. PyPhi enumerates them and selects
  among them. For 8 identical, fully connected units, tie resolution takes about 40 seconds,
  compared with 6 seconds for the rest of the Φ-structure.
- **The search for complexes.** This takes roughly as long as computing $\varphi_s$ for all
  subsystems combined. Symmetry makes it much faster, because PyPhi analyzes only one
  representative from each group of equivalent subsystems. If overlapping systems tie for the
  highest $\varphi_s$, PyPhi also compares their Φ, which requires computing the Φ-structure of
  each non-equivalent tied system.
- **Memory.** {doc}`cache` explains how to limit memory usage, which matters most when running
  several processes simultaneously.

## Where to go next

- {doc}`large-systems` for what to do when the estimate is too high.
- {doc}`grain-search` for estimating a search over grains (`grains=True`).
- {doc}`/theory/computational-complexity` for why the computational cost grows so rapidly.
