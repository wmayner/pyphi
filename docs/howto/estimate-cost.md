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
analysis out of reach. An estimate takes a moment and tells you which of these applies.

## How large can a system be?

One processor core usually finishes these within a few minutes, with the default settings.
{doc}`/theory/computational-complexity` has the measured times, and shows how much they vary.

| Analysis | Practical size |
| --- | --- |
| $\varphi_s$ of one system (`compute="sia"`) | 18 units |
| Φ-structure of one system (distinctions, relations and Φ) | 8 units |
| All complexes of a network ({meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>`) | 12 units |

What counts is the number of units in the *system*. The network around it can be much
larger, unless its units have many inputs ({ref}`many-inputs`). For systems beyond these
sizes, see {doc}`large-systems`.

## Estimate an analysis

Give {func}`pyphi.estimate_analysis <pyphi.cost.estimate_analysis>` the same arguments as
{func}`pyphi.analyze`. It counts the work without computing any $\varphi$. The state is
optional. Give it if some units of your network are alike, because equal units in the same state
save much of the work ({ref}`symmetric-networks`).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig6d_substrate()
estimate = pyphi.estimate_analysis(substrate)
estimate
```

`estimated_seconds` turns the counts into a running time on one core. `walk_capped` says
whether PyPhi stopped before it had counted everything. Always look at both, because the time
is too low if this is `True` ({ref}`what to do then <capped-estimate>`):

```{code-cell} python
estimate.estimated_seconds, estimate.walk_capped
```

The time is for one state. For several states or systems, multiply it by their number.

Use it to tell minutes from days, not to predict when a run will finish. In our
measurements, it was almost always right within a factor of four for networks with random
probabilities. For the Φ-structures of networks of mixed logic gates it was up to seven times
too high, and for a ring of 8 parity gates 66 times. Under IIT 3.0 it was up to ten times too
high for networks with few connections. This example takes about 5 seconds.

Now compare the Φ-structure with $\varphi_s$ alone:

```{code-cell} python
round(pyphi.estimate_analysis(substrate, compute="sia").estimated_seconds, 3)
```

From 8 units on, the time for $\varphi_s$ varies more from network to network. The search for
the minimum partition ends as soon as it finds a partition with φ = 0, and it takes longer if
many partitions come close to the minimum. In our measurements with up to 17 units, the
estimate was up to 25 times too high for networks of logic gates. It was up to 23 times too
low for rings of parity gates, and up to 10 times for fully connected networks with random
probabilities.

### Plan for a network that you haven't built yet

The counts depend only on which units influence each other, so any network with the same
connections will do. This table is for fully connected networks:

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

Counting takes longest for large systems in which each unit is connected with only a few
others. PyPhi stops after `limit` steps, one million by default, which takes about five
seconds. The card then has the row *Counting stopped early*, and `estimate.walk_capped` is
`True`. The counts and the time include only what PyPhi had counted until then. Raise `limit`
to get the full count. Take a ring of ten units, each connected to its two neighbors and to
itself, for which ten thousand steps are too few:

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
- **Settle for part of the answer.** A scope restricts the mechanisms and purviews, and a
  faster search finds $\varphi_s$ of a larger system without a guarantee that it is exact.
  {doc}`large-systems` explains both.

Keep the default partition schemes. The restricted ones are slower, and they compute a
different quantity.

(estimate-state-tie)=
## What the estimate leaves out

- **Ties between specified states.** If a system specifies several states equally well,
  PyPhi searches for a minimum partition for each. If they also have the same positive
  $\varphi_s$, it compares their Φ, and this takes the distinctions of the system even with
  `compute="sia"`. To see how much work that could be, estimate
  `compute="all_distinctions"`. Ties are common in symmetric networks
  ({doc}`/theory/ties`). They can make $\varphi_s$ take hundreds of times longer than
  estimated: 13 seconds instead of 0.07 for a ring of 12 parity gates, for example.
- **Ties between causes or effects.** If units are alike, a mechanism can have dozens of tied
  causes and effects, and hundreds of tied partitions. PyPhi lists them and chooses among them.
  For 8 equal units that are all connected, this takes about 40 seconds, and the rest of the
  Φ-structure 6 seconds.
- **The search for complexes.** It takes about as long as $\varphi_s$ of all systems of the
  network together. If units are alike, it is much faster, because PyPhi analyzes only one of
  the systems that differ only in which of the equal units they have. If overlapping systems
  tie for the highest $\varphi_s$, PyPhi also compares their Φ, which takes the Φ-structure of
  each of them that isn't equivalent to another one.
- **Memory.** {doc}`cache` explains how to limit it, which matters most when several
  processes run at once.

## Where to go next

- {doc}`large-systems` for what to do when the estimate is too high.
- {doc}`grain-search` for the estimate of a search over grains (`grains=True`).
- {doc}`/theory/computational-complexity` for the reasons behind the growth.
