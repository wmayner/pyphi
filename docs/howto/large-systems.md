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

# Analyze large systems

A complete, exact analysis is practical for about 8 units, and $\varphi_s$ alone for about 18
({doc}`estimate-cost`). For larger systems, you must relax one of these requirements. This
page shows the three options and what each result means.

| You want | Use | What you get |
| --- | --- | --- |
| A small system in a large network | `subset=` | The complete, exact analysis of that system |
| Part of the structure of a system | `scope=` | The distinctions of the mechanisms you choose, and the relations among them |
| $\varphi_s$ of a system with more than about 18 units | `mip_search="UPPER_BOUND"` | $\varphi_s$ over the best partition that a faster search finds, which may not be the minimum partition |

## Describe a large network

A table of all states is impossible for a large network: 100 units have 2¹⁰⁰ states.
{meth}`Substrate.from_factors <pyphi.substrate.Substrate.from_factors>` takes one small
table for each unit instead, over that unit's own inputs.

In this example, the units form a ring. Each unit usually keeps its state, and is more
likely to change it if its neighbors disagree.

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False


def ring(n, flip=0.002):
    left, own, right = np.indices((2, 2, 2))
    disagreeing = (left != own).astype(int) + (right != own)
    p_flip = flip * (1 + 2 * disagreeing)
    p_on = np.where(own == 1, 1 - p_flip, p_flip)
    table = np.stack([1 - p_on, p_on], axis=-1)
    inputs = [((i - 1) % n, i, (i + 1) % n) for i in range(n)]
    return pyphi.Substrate.from_factors([table] * n, parents=inputs)


network = ring(100)
state = (1,) * 100
```

## Analyze a small system in it

If each unit has few inputs, the size of the network hardly matters. What counts is the
size of the system:

```{code-cell} python
local = pyphi.analyze(network, state, subset=(0, 1, 2, 3))
local.phi, local.big_phi
```

IIT 3.0 can do this in networks of up to 63 units. In a larger network, first remove the
units outside the system, which IIT 3.0 holds in their current states:

```python
others = range(4, 100)
smaller = pyphi.Substrate(network.tpm.subtpm(others, [state[i] for i in others]))
pyphi.analyze(smaller, state[:4], formalism="IIT_3_0")
```

Do not do this for IIT 4.0. It would change the causes, for which IIT 4.0 averages over the
previous states of the other units.

(many-inputs)=
### If the units have many inputs

This average can take longer than everything else. PyPhi sums over units sequentially,
and the more densely units are connected, the larger the intermediate tables become. In our
tests with 12 networks of each kind, in which every unit had the same number of randomly chosen
inputs, the average always succeeded up to these sizes and took at most 15 seconds:

| Units in the network | Inputs per unit |
| --- | --- |
| 30 | 9 |
| 40 | 5 |
| 50 | 4 |
| 100 | 3 |

It is easier when units are connected only to nearby units. Rings and chains can have any
length. On a square grid in which each unit receives inputs from itself and its four nearest
neighbors, the average took 1 second for 100 units and 17 seconds for 144.
{func}`pyphi.estimate_analysis` includes this marginalization in its time estimate as
`background_seconds`. If a table would take more than 1 GiB, both the estimate and the analysis
raise an {class}`~pyphi.exceptions.IntractableCauseInversionError`.

You then need a simpler model of what surrounds the system:

- **Fewer units.** Omit units that have the least influence on the system.
- **Fewer inputs per unit.** To omit a weak input, average the unit's table over the
  states of that input and remove it from `parents`.

Either simplification changes $\varphi$. Test different choices to assess the effect, and
document what you omitted when reporting the result.

## Compute part of a structure

A scope limits the mechanisms, the purviews, or both. Most often you will want the
mechanisms up to a certain size. This is a 12-unit ring with mechanisms of one and two
units:

```{code-cell} python
scope = pyphi.CESScope.up_to_order(2)

part = pyphi.analyze(ring(12), (1,) * 12, scope=scope)
len(part.distinctions), part.big_phi
```

The scope does not affect $\varphi_s$. Apart from ties, the distinctions are the same as in
the complete structure, while other distinctions and their relations are omitted. This is
therefore the Φ of only part of the structure. When you display the result, the card labels it
`Φ (scoped)`. It is guaranteed not to exceed the Φ of the complete structure when the
following flag is `True`:

```{code-cell} python
part.ces.big_phi_is_lower_bound
```

The label is then `Φ (scoped LB)`, for lower bound.

It is `False` if you limit the purviews too, since a distinction may then have a different
cause or effect than in the complete structure. It is also `False` if tied causes and
effects could be chosen differently in the complete structure.

To inspect one region of the system or the mechanisms that include a specific unit, construct
the scope from an {class}`~pyphi.scope.AxisScope`:

```{code-cell} python
region = pyphi.AxisScope(within=(0, 1, 2, 3), max_order=3)
in_region = pyphi.CESScope(mechanisms=region)
pyphi.estimate_analysis(ring(12), scope=in_region).mechanisms
```

## Estimate φₛ of a very large system

The exact search for the minimum partition is supported up to 20 units. In our tests with 19
and 20 units, it took between a few seconds and half an hour, and up to 2 GB of memory. Fully
connected systems of 20 units with $\varphi_s > 0$ can take longer; we have not timed one. The
runtime depends on how many partitions are nearly as low as the minimum partition, so it is
hard to predict.

With `mip_search="UPPER_BOUND"`, PyPhi searches for a low-$\varphi$ partition by starting from
promising candidates and improving them iteratively. It scales to networks of 100 or more units
when each unit has few inputs. Systems of up to 12 units are always searched exactly, because
exact search takes no longer at that size.

```{code-cell} python
sia = pyphi.analyze(network, state, compute="sia", mip_search="UPPER_BOUND")

sia.phi
```

To apply `mip_search="UPPER_BOUND"` across several calls, or to combine it with an earlier
version of IIT, pass both arguments to `pyphi.analyze` or apply `mip_search` after the preset
(passing `formalism=` applies the complete preset, which resets `mip_search` to `"EXACT"`):

```python
with pyphi.config.override(pyphi.iit4_2023, mip_search="UPPER_BOUND"):
    sia = pyphi.analyze(network, state, compute="sia")
```

```{warning}
This search can miss the minimum partition, and it does not indicate when it does. Report
the resulting value as an approximation. A positive value does not prove that the system is
integrated, because $\varphi_s$ could be zero over a partition that the search missed.
```

We compared it with the exact search on random systems of 8 to 16 units with
$\varphi_s > 0$
([script](https://github.com/wmayner/pyphi/blob/main/benchmarks/complexity/search_accuracy.py),
[results](https://github.com/wmayner/pyphi/blob/main/benchmarks/complexity/results/search_accuracy_networks250_states20.json)):

| Network | Minimum partition found |
| --- | --- |
| Every unit is an input to every unit | in 1,246 of 1,247 systems |
| Three inputs per unit | in 246 of 247 systems |

In the two remaining cases, the normalized $\varphi$ of the partition was at most 3% higher
than that of the minimum partition, but $\varphi_s$ was 0.45 and 1.8 times as high. The
connections in these networks are random, without groups of strongly connected units. In
networks with such groups, and in larger systems, the search may miss the minimum more often.

For the state that it reports, `sia.partition_score` is an upper bound on the smallest
normalized $\varphi$ of any partition, before the intrinsic-information requirement is applied.
`sia.phi` itself is not a bound in either direction.

A system of more than 20 binary units also has too many states to enumerate exhaustively. PyPhi
then searches for the specified state without full enumeration and reports whether that state
is certified:

```{code-cell} python
sia.specified_state_certified
```

### Add part of the structure

Pass the result to {meth}`System.ces <pyphi.system.System.ces>` with a scope. The search over
partitions of the *mechanisms* is always exact:

```{code-cell} python
ces = pyphi.System(network, state).ces(sia=sia, scope=scope)
len(ces.distinctions), ces.big_phi
```

:::{dropdown} If PyPhi cannot find the specified state
The search for the specified state works well for rings, chains, and narrow strips, and for
square grids of up to about 8 × 8 units. In larger networks with many loops, its tables can
become too large, causing an error. You can still compute all distinctions, including those
that are not {term}`congruent` with the specified state and therefore do not belong to the
structure:

```python
pyphi.analyze(network, state, compute="all_distinctions", scope=scope)
```
:::

## Where to go next

- {doc}`estimate-cost`: pass the same `scope=` or `mip_search` to the estimator.
- {doc}`parallel` and {doc}`campaigns` to use many processor cores.
- {doc}`/theory/algorithms` for how the searches work.
