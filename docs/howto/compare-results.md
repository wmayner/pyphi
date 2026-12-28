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

# Compare results

What happens to a complex when the network changes state, loses a connection,
or loses a unit? This page compares two results in detail, runs a small lesion
study, and shows how to ask a single result why it came out as it did.

```{code-cell} python
import pandas as pd
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
before = pyphi.analyze(substrate, state, subset=("A", "B"))
```

## Compare two results

`a.diff(b)` reports what changed from `a` to `b`. Here is the same pair of
units after A and B have both turned OFF:

```{code-cell} python
after = pyphi.analyze(substrate, (0, 0, 1), subset=("A", "B"))
delta = before.diff(after)
delta
```

The summary has the change in $\Phi$ and in $\varphi_s$. In this example they go
in opposite directions: the pair's $\varphi_s$ is higher, but it specifies less
structure.

"MIP changed" says whether the system now divides most easily in a different
place. It stays `False` when the new partition was already tied for the minimum
before, or when $\varphi_s$ is zero in both results. The rows under "Changes" compare
the specified states and the structures piece by piece:

| Change | What it means |
| --- | --- |
| specified state changed | The system specifies another cause state or effect state. |
| distinction gained, distinction lost | A mechanism specifies a distinction in only one of the two results. |
| distinction changed | The mechanism specifies one in both, with a different φ, purview or state. |
| number of relations, Σφ{sub}`r` | How many relations there are, and the sum of their φ. |
| relations of degree | The same two numbers for relations among that many distinctions. |

For a distinction, the columns `a` and `b` give its φ. `delta.plot()` draws its change
as a bar, with one bar for each distinction.

You can also compare two distinctions, causes or effects. The changes are then
"purview changed", "specified state changed" (another state of the same purview)
or "repertoire changed" (other probabilities for the same purview and state).

Mechanisms are matched by unit index, and shown by their labels if these are the same in
both results. For the values in code, use `delta.delta_phi` ($\varphi_s$),
`delta.delta_big_phi` ($\Phi$), and `delta.to_pandas()` for the whole list. In code, the
changes are called `distinction_lost` and so on, and mechanisms have their unit indices.

## Change the network

Three methods return a changed copy of a substrate. They correspond to
different experiments:

```{table}
:widths: 45 55

| Method | What it does |
| --- | --- |
| `substrate.lesion([("A", "B")])` | Cuts the connection from A to B. B responds as if each state of A were equally likely. |
| `substrate.inactivate({"C": 0})` | Freezes C in a state, so it can no longer make a difference to anything. Its influence becomes a constant. |
| `substrate.intervene({"C": 0})` | Sets C to a state at every step, whatever its inputs are. C still influences the other units. |
```

A unit that is merely OFF is different again. It is *inactive*, but it could have
been ON, so it still contributes to the structure. Albantakis et al. (2023,
Fig. 7) compare the same network with a unit inactive and with that unit
inactivated.

### A small lesion study

Cut each connection between two different units in turn, and see which units
form the complex with the highest $\varphi_s$:

```{code-cell} python
def strongest_complex(network):
    found = network.maximal_complex(state)
    units = "".join(network.unit_labels[i] for i in found.unit_indices)
    return {"complex": units, "φ_s": round(found.phi, 4)}

rows = [{"cut": "none", **strongest_complex(substrate)}]
for source, target in [("A", "B"), ("A", "C"), ("B", "A"), ("C", "B")]:
    lesioned = substrate.lesion([(source, target)])
    rows.append({"cut": f"{source} → {target}", **strongest_complex(lesioned)})

pd.DataFrame(rows)
```

In the intact network, C forms a complex on its own. Cutting the connection
from A to B makes all three units into a single complex with more than twice
the $\varphi_s$. Removing a connection does not have to reduce integration, so a
change like this has to be computed rather than guessed.

To see what a lesion does to one particular system, compare it before and
after. The note reminds you that the two results come from different networks:

```{code-cell} python
lesioned = substrate.lesion([("C", "B")])
before.diff(pyphi.analyze(lesioned, state, subset=("A", "B")))
```

## Compare two versions of the theory

When two results were computed with different settings, `diff` lists the
settings as well. This is the quickest way to find out why your number differs
from a published one:

```{code-cell} python
published = pyphi.analyze(
    substrate, state, subset=("A", "B"), formalism="IIT_4_0_2023"
)
published.diff(before)
```

$\Phi$ is identical, and $\varphi_s$ is lower under the 2026 definition because it
also requires intrinsic information. See {doc}`earlier-versions`.

## Ask why a result is what it is

`explain()` lists what determined one result. On a full analysis it covers the
system; on a distinction, or on its cause or effect, it covers that part:

```{code-cell} python
before.explain()
```

```{code-cell} python
before.distinctions[0].explain()
```

The rows to look at first:

- **Binding direction** says whether the partition makes the smaller difference
  to the system's causes or to its effects. Integrated information is always
  taken from that side.
- **Intrinsic-information requirement binds** appears when $\varphi_s$ is limited
  by the system's intrinsic information instead of by its weakest partition, as
  it is here. {doc}`../theory/intrinsic-information` explains the requirement.
- **Runner-up** and **margin** say how close another partition, state or purview
  came to being selected. When a margin is zero or tiny, a small change to the
  network can change which one is reported; see {doc}`tie-breaking`.

Every row is also available in code, through `before.explain().to_pandas()` or as
a list in `.findings`.

## Compare many results

For more than a few comparisons, collect the numbers in a table and compare
columns. {func}`pyphi.sweep` does this for every combination of states and
subsets:

```{code-cell} python
sweep = pyphi.sweep(substrate, states="all", subsets=[("A", "B")], compute=None)
sweep.df[["state", "phi", "big_phi", "n_distinctions"]].round(4)
```

`compute=None` asks for the full analysis; by default a sweep computes only
$\varphi_s$. {doc}`sweep` explains the other options, and {doc}`landscape` varies a
parameter of the network continuously.

## Where to go next

- {doc}`visualize` draws a difference with `delta.plot()`.
- {doc}`query-relations` finds the strongest relations and the distinctions that matter most.
- {doc}`save-load` keeps results, so that they can be compared later.
