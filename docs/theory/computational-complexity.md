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

# Computational cost

An exact analysis has to deal with a number of candidates that grows faster than
exponentially with the number of units. This page shows how long analyses take, why, and
what makes them faster or slower. To find out in advance what your own analysis will cost,
see {doc}`/howto/estimate-cost`.

(complexity-scaling)=
## How long analyses take

These times are for one processor core and the default settings.

```{code-cell} python
:tags: [remove-input]

import json
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path("../../benchmarks/complexity/results")
# A later run replaces the values of an earlier one for the same networks.
RUNS = [
    "scaling_beta4_trials3_2.0_symmetric_sia",
    *(
        f"scaling_{family}_trials3_2.0_{stage}"
        for family in ("sparse", "random")
        for stage in ("sia", "ces", "complexes")
    ),
    "scaling_sparse_trials12_2.0_structures",
    "scaling_random_trials12_2.0_phi_s",
    "scaling_random_trials12_2.0_sia_18",
    "scaling_random_trials3_2.0_sia_19",
]
QUANTITIES = {
    "zero": "φₛ, if it is 0",
    "positive": "φₛ, if it is above 0",
    "complexes": "All complexes of a network",
    "ces": "Φ-structure of one system",
}
KINDS = {"zero": ["sparse", "random"], "positive": ["ring", "random"]}


COLUMNS = ["formalism", "family", "stage", "n", "seconds", "phi"]


def read(run):
    results = json.loads((RESULTS / f"{run}.raw.json").read_text())["trials"]
    return pd.DataFrame(results, columns=COLUMNS).astype({"phi": float}).assign(run=run)


trials = pd.concat(map(read, RUNS))
last = trials.groupby(["family", "stage", "n"]).run.transform("last")
trials = trials[trials.run == last]
by_result = np.where(trials.phi > 0, "positive", "zero")
quantity = trials.stage.where(trials.stage != "sia", by_result)
medians = trials.groupby([quantity, "family", "n"]).seconds.median()


def limits(name):
    """The faster and the slower kind, for the sizes that were measured for both."""
    kinds = medians[name].unstack("family")
    return kinds[KINDS.get(name, kinds.columns)].dropna().agg(["min", "max"], axis=1)


def readable(seconds):
    if seconds < 0.1:
        return "< 0.1 s"
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 100:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"


def cell(times, n):
    if n not in times.index:
        return "–"
    low, high = map(readable, times.loc[n])
    if low == high:
        return low
    if low.split()[-1] == high.split()[-1] and "<" not in low:
        low = low.split()[0]
    return f"{low} – {high}"


spread = {name: limits(name) for name in QUANTITIES}
table = pd.DataFrame(
    {
        label: {n: cell(spread[name], n) for n in range(4, 20)}
        for name, label in QUANTITIES.items()
    }
).rename_axis(columns="Units")
table
```

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Line chart of the time on one core, on a logarithmic scale, for 2 to 19 units. All
      lines rise steadily. The structure of one system takes about 40 seconds for 8 units,
      and all complexes of a network about 20 seconds for 12 units. For 17 units, φₛ of one
      system takes about 20 seconds if it is above 0, and about 1 second if it is 0.
tags: [remove-input]
---
import matplotlib.pyplot as plt

ticks = {0.01: "0.01 s", 0.1: "0.1 s", 1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min"}
looks = {
    "ces": ("Φ-structure", "#80858c", 1.6),
    "complexes": ("All complexes", "#80858c", 1.6),
    "positive": ("φₛ > 0", "#1098ad", 2.4),
    "zero": ("φₛ = 0", "#1098ad", 1.2),
}

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for name, (label, color, width) in looks.items():
    low, high = spread[name]["min"], spread[name]["max"]
    middle = np.sqrt(low * high)  # halfway on the logarithmic axis
    ax.fill_between(low.index, low, high, color=color, alpha=0.2, lw=0)
    ax.plot(middle.index, middle, color=color, lw=width)
    ax.annotate(
        label,
        (middle.index[-1], middle.iloc[-1]),
        xytext=(5, 12 if name == "complexes" else 0),  # clear of the next band
        textcoords="offset points",
        color=color,
        va="center",
    )
ax.set(yscale="log", xlabel="Units in the system or network", ylabel="Time on one core")
ax.set_yticks(list(ticks), list(ticks.values()))
ax.minorticks_off()
ax.set_xticks(range(2, 20, 2))
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(2, 21.5)
plt.show()
```

Each range goes from the faster to the slower of two kinds of random networks: those with three
inputs per unit, and those in which every unit is an input to every other. The values are medians
of up to twelve networks of each kind, and single networks can take longer. A dash means that one
of the kinds wasn't measured, because a smaller size already took more than two minutes.

The time for $\varphi_s$ depends on the result. If some partition makes no difference,
$\varphi_s$ is 0, and the search ends when it has found one. In the large networks with three
random inputs per unit, $\varphi_s$ was always 0. The column for $\varphi_s$ above 0 therefore has
a ring instead, in which each unit has three inputs and follows the same rule.

The processor was an Intel Xeon Gold 6138 with 2 GHz, in a server that was also doing other
work. The [benchmark script](https://github.com/wmayner/pyphi/blob/main/benchmarks/complexity/scaling.py)
and [all measurements](https://github.com/wmayner/pyphi/tree/main/benchmarks/complexity/results)
are in the repository.

## Why the cost grows

A complete analysis is a search within a search:

1. For every system of the network,
2. PyPhi compares the partitions of the system to find $\varphi_s$.
3. For every mechanism in the system,
4. it goes through the purviews for a cause and an effect,
5. and compares the partitions of each mechanism and purview to find $\varphi$.
6. Finally, sets of distinctions can be related.

Every step multiplies the work of the ones inside it. These are the numbers for a fully
connected system:

```{code-cell} python
:tags: [remove-input]

from math import comb, log10

from pyphi.combinatorics import directed_set_partition_count, joint_partition_count


def big(value):
    if value < 10**7:
        return f"{value:,}"
    exponent = int(log10(value))
    superscript = str(exponent).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{value / 10**exponent:.1f} × 10{superscript}"


def mechanism_partitions(n):
    return 2 * sum(
        comb(n, m) * comb(n, p) * joint_partition_count(m, p)
        for m in range(1, n + 1)
        for p in range(1, n + 1)
    )


sizes = [2, 4, 6, 8, 10]
pd.DataFrame(
    {
        "Mechanisms": [big(2**n - 1) for n in sizes],
        "Partitions of the system": [big(directed_set_partition_count(n)) for n in sizes],
        "Partitions of all mechanisms and purviews": [
            big(mechanism_partitions(n)) for n in sizes
        ],
        "Possible relations": [big(2 ** (2**n - 1) - 1) for n in sizes],
    },
    index=sizes,
).rename_axis(columns="Units")
```

PyPhi doesn't go through all of these one by one. It rules out most partitions without
evaluating them, and it sums over the relations without listing them. {doc}`algorithms`
explains how. The results are the same as those of a complete search.

## What changes the cost

**What you ask for.** $\varphi_s$ alone is far cheaper than the structure. Use
`compute="sia"` if you don't need distinctions and relations.

**The size of the system.** The size of the network around it hardly matters if each unit has
few inputs. Eight neighboring units in a ring of 100 take no longer than in a ring of ten. With
many inputs per unit, the average over the previous states of the other units can take longer
than the rest of the analysis ({ref}`many-inputs`).

**Connections.** If a unit is not an input to another, many mechanisms and purviews can be
left out, and fewer systems can be complexes. Random networks with three inputs per unit took
about an eighth of the time of fully connected ones for all complexes of 12 units, and about a
third for the structure of 8.

(complexity-dependence)=
**Probabilities.** Connections that make no difference can be left out as well. In a network of
XOR gates, for example, knowing one input of a gate tells nothing about its output if the
other input is unknown, and PyPhi skips the purviews to which this applies.

**A result of zero.** PyPhi stops as soon as it finds a partition that makes no difference.
In fully connected random networks of 16 units, $\varphi_s$ took about 20 seconds if it was
above 0, and about 1 second if it was 0.

**Symmetry.** If units are alike and in the same state, PyPhi computes only one of the
mechanisms and systems that differ only in which of these units they have
({ref}`symmetric-networks`). In the ring, where all units are alike, the structure of 8 units
took 4 seconds and all complexes of 12 units less than 1 second, much less than for the random
networks in the table. But many causes and effects of such units are tied, and PyPhi has to
compare the combinations of them, which can take longer than everything else. The structure of
the ring can't be completed for ten units for this reason: PyPhi raises an
{ref}`UnresolvedCompositionError <unresolved-composition>`. Networks with irregular
probabilities don't have this problem.

**Processor cores.** The mechanisms of a structure, the systems of a network and the states
of a series can be divided among cores ({doc}`/howto/parallel`) or machines
({doc}`/howto/campaigns`). The $\varphi_s$ of one system is computed on a single core. Ten
times as many cores allow one or two more units.

**Settings.** The defaults are the fastest exact settings. In particular,
`relation_computation="CONCRETE"` lists all relations, which is much slower and often
impossible. For approximations, see {doc}`/howto/large-systems`.

## Searching for macro units

{func}`pyphi.macro.complexes` analyzes many systems, each at a different grain. The number
of candidates depends on how many micro units can form a group. A state of a group has to
be assigned to one of two states of the macro unit, and there are 7 ways to do this
for a group of two units, 127 for three and 32,767 for four, counting those that differ
only by exchanging the names of the two states once. This is why the default search
considers only a few of these mappings. {doc}`/howto/grain-search` shows how to count
the candidates before you start.

## IIT 3.0 and actual causation

These are much slower than IIT 4.0. For the ring of units that are alike:

```{code-cell} python
:tags: [remove-input]

older = read("scaling_beta4_trials3_2.0_older")
rows = {
    ("IIT_3_0", "sia"): "IIT 3.0: Φ of one system",
    ("IIT_3_0", "complexes"): "IIT 3.0: all complexes",
    ("AC_2019", "account"): "Actual causation: account",
}
medians = older.groupby(["formalism", "stage", "n"]).seconds.median()
pd.DataFrame(
    {
        label: {
            n: readable(medians[*key, n]) if (*key, n) in medians.index else "–"
            for n in range(3, 7)
        }
        for key, label in rows.items()
    }
).T.rename_axis(columns="Units")
```

For IIT 3.0, PyPhi has to compute the concepts again for each of the $2^n - 2$ partitions of
the system, and much of the time goes into the earth mover's distance, whose cost grows
exponentially with the size of the purview. There are three ways to make it faster:

- Use several cores ({doc}`/howto/parallel`). With five cores, the ring of five units takes
  about a quarter of the time.
- If you don't need $\Phi$, `compute="distinctions"` gives only the concepts. For the ring of
  five units, that takes about 3 seconds instead of 2 minutes.
- `system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"` considers only the $2n$ partitions
  that cut off a single unit. The result is an upper bound on $\Phi$.

Actual causation considers all partitions of each candidate cause and effect, as IIT 4.0
does, but it uses a general search rather than the faster methods.

## Where to go next

- {doc}`/howto/estimate-cost` to count the work of your own analysis.
- {doc}`/howto/large-systems` for systems that are too large.
- {doc}`algorithms` for how PyPhi avoids most of the work.
