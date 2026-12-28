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

import pandas as pd

RESULTS = Path("../../benchmarks/complexity/results")
FAMILIES = ("ring", "sparse", "random")
# A later run replaces the values of an earlier one for the same networks.
RUNS = (
    "scaling_beta4_trials3_docs_2.0",
    "scaling_beta4_trials3_docs_2.0_complexes",
    "scaling_random_trials3_docs_2.0",
    "scaling_sparse_trials3_docs_2.0",
    "scaling_sparse_trials12_docs_2.0_structures",
)
STAGES = {
    "sia": "φₛ of one system",
    "complexes": "All complexes of a network",
    "ces": "Φ-structure of one system",
}

timings = pd.concat(pd.read_csv(RESULTS / f"{run}.agg.csv") for run in RUNS)
timings = timings.drop_duplicates(["family", "stage", "n"], keep="last")
grouped = timings.groupby(["stage", "n"]).seconds_median
spread = grouped.agg(["min", "max", "size"]).unstack("stage")


def readable(seconds):
    if seconds < 0.1:
        return "< 0.1 s"
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 100:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min"


def cell(n, stage):
    if not spread["size"][stage].get(n, 0) >= len(FAMILIES):
        return "–"
    low, high = readable(spread["min"][stage][n]), readable(spread["max"][stage][n])
    if low == high:
        return low
    if low.split()[-1] == high.split()[-1] and "<" not in low:
        low = low.split()[0]
    return f"{low} – {high}"


table = pd.DataFrame(
    {label: [cell(n, stage) for n in range(4, 20)] for stage, label in STAGES.items()},
    index=range(4, 20),
).rename_axis(columns="Units")
table
```

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Line chart of the time on one core, on a logarithmic scale, for 2 to 19 units. All
      three lines rise steadily. The structure of one system takes about 40 seconds for 8
      units, all complexes of a network about 7 seconds for 12 units, and φₛ of one system
      about 10 seconds for 18 units.
tags: [remove-input]
---
import matplotlib.pyplot as plt

ticks = {0.01: "0.01 s", 0.1: "0.1 s", 1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min"}
looks = {"sia": ("#1098ad", 2.4), "complexes": ("#80858c", 1.6), "ces": ("#80858c", 1.6)}
names = {"sia": "φₛ", "complexes": "All complexes", "ces": "Φ-structure"}
raised = {"complexes": 9}  # points, to keep the name clear of the next band

fig, ax = plt.subplots(figsize=(6.2, 3.4))
for stage, (color, width) in looks.items():
    complete = spread["size"][stage] == len(FAMILIES)
    low, high = spread["min"][stage][complete], spread["max"][stage][complete]
    middle = grouped.median().unstack("stage")[stage][complete]
    ax.fill_between(low.index, low, high, color=color, alpha=0.2, lw=0)
    ax.plot(middle.index, middle, color=color, lw=width)
    ax.annotate(
        names[stage],
        (middle.index[-1], middle.iloc[-1]),
        xytext=(5, raised.get(stage, 0)),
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

Each range goes from the fastest to the slowest of three kinds of networks: a ring in which
each unit has three inputs, random networks with three inputs per unit, and random networks
in which every unit is an input to every other. A dash means that not all three were
measured, because the next smaller size already took more than two minutes for one of them.

```{code-cell} python
:tags: [remove-input]

from IPython.display import Markdown

connected = timings[(timings.family == "random") & (timings.stage == "sia")]
largest = connected.set_index("n").loc[19]
cpu = json.loads((RESULTS / f"{RUNS[0]}.raw.json").read_text())["meta"]["cpu"]
script = "https://github.com/wmayner/pyphi/blob/main/benchmarks/complexity/scaling.py"
Markdown(
    "These are medians, and single networks can take much longer. For example, "
    "φₛ of one random network of 19 units, all connected, took "
    f"{readable(largest.seconds_min)}, and that of another "
    f"{readable(largest.seconds_max)}.\n\n"
    f"The processor was an {cpu.replace('(R)', '')}, in a server that was busy with other "
    "work. On a quiet computer, the largest systems can take less than half as long. The "
    f"[benchmark script]({script}) and all measurements are in the repository."
)
```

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
few inputs. Eight neighboring units in a ring of 100 take no longer than a ring of eight. With
many inputs per unit, the average over the previous states of the other units can take longer
than the rest of the analysis ({ref}`many-inputs`).

**Connections.** If a unit is not an input to another, many mechanisms and purviews can be
left out, and fewer systems can be complexes. Random networks with three inputs per unit took
about a tenth of the time of fully connected ones for $\varphi_s$ of 16 units and for all
complexes of 12, and about a third for the structure of 8.

(complexity-dependence)=
**Probabilities.** Connections that make no difference can be left out as well. In a network of
XOR gates, for example, knowing one input of a gate tells nothing about its output if the
other input is unknown, and PyPhi skips the purviews to which this applies.

**A result of zero.** PyPhi stops as soon as it finds a partition that makes no difference,
so systems with $\varphi_s = 0$ are often finished quickly.

**Symmetry.** If all units are alike, many causes and effects are tied, and PyPhi has to
compare the combinations of them. A system of nine units that are all the same and all
connected, for example, can specify 126 causes and 9 effects equally well. PyPhi then looks
for a minimum partition 1,134 times instead of once. The structure of the ring in the table
can't be completed for ten units because of ties: PyPhi raises an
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

These are much slower than IIT 4.0. For the same ring of units:

```{code-cell} python
:tags: [remove-input]

older = pd.read_csv(RESULTS / "scaling_beta4_trials3_docs_iit3_ac.agg.csv")
rows = {
    ("IIT_3_0", "sia"): "IIT 3.0: Φ of one system",
    ("IIT_3_0", "complexes"): "IIT 3.0: all complexes",
    ("AC_2019", "account"): "Actual causation: account",
}
medians = older.set_index(["formalism", "stage", "n"]).seconds_median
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
  five units, that takes about 10 seconds instead of 3 minutes.
- `system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"` considers only the $2n$ partitions
  that cut off a single unit. The result is an upper bound on $\Phi$.

Actual causation considers all partitions of each candidate cause and effect, as IIT 4.0
does, but it uses a general search rather than the faster methods.

## Where to go next

- {doc}`/howto/estimate-cost` to count the work of your own analysis.
- {doc}`/howto/large-systems` for systems that are too large.
- {doc}`algorithms` for how PyPhi avoids most of the work.
