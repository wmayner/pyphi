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

# Explore the relations of a structure

A relation binds distinctions that specify the same units in the same state
({doc}`/theory/distinctions-and-relations`). A structure can have millions of relations, so
PyPhi does not enumerate them explicitly. Instead, it computes their count and total φ directly
from the distinctions, and materializes individual relations on demand.

The example is the network in Figure 6D of the IIT 4.0 paper. Its six units specify 27
distinctions and more than 1.5 million relations:

```{code-cell} python
import pandas as pd
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig6d_substrate()
analysis = pyphi.analyze(substrate, (1, 0, 0, 0, 0, 0))

relations = analysis.relations
relations
```

After the analysis, every call on this page takes less than a second.

## Get totals

| You want to know | Use |
| --- | --- |
| how many relations there are | `relations.num_relations()` |
| the sum of their φ, $\sum\varphi_r$ | `relations.sum_phi()` |
| both, for each degree | `relations.to_pandas()` |
| the mean and standard deviation of $\varphi_r$ | `relations.phi_mean_std()` |
| how often each value of $\varphi_r$ occurs | `relations.phi_histogram()` |
| which relations are not part of a larger one | `relations.maximal_relations()` |

The *degree* of a relation is the number of distinctions that it binds. In this structure,
most relations bind between 7 and 12 of them:

```{code-cell} python
---
mystnb:
  image:
    alt: >-
      Bar chart of the number of relations of each degree, from 1 to 20. The numbers rise
      to about 266,000 at degree 10 and fall again, with few relations at either end.
---
axes = relations.to_pandas().plot.bar(
    x="degree", y="num_relations", legend=False, rot=0
)
axes.set(xlabel="Degree", ylabel="Number of relations")
axes.yaxis.set_major_formatter("{x:,.0f}")
```

## Find the strongest relations

`strongest` returns relations in descending order of $\varphi_r$ without enumerating the rest:

```{code-cell} python
pd.DataFrame(
    {
        "distinctions": ", ".join(relation.labeled_mechanisms),
        "purview": ", ".join(sorted(map(str, relation.purview))),
        "φ_r": round(relation.phi, 4),
    }
    for relation in relations.strongest(k=6)
)
```

A lowercase letter means that the unit is OFF. The *purview* contains the units on which the
distinctions agree. For all relations above a threshold, use
`relations.strongest(min_phi=0.05)`.

## See which units bind the structure

`binding_matrix` divides the φ of each relation equally among the units in its purview. Each
entry is the sum over the relations whose purview contains both units:

```{code-cell} python
relations.binding_matrix().round(0)
```

The diagonal shows how much each unit contributes. Two-thirds of the total belongs to unit C:
most of the relations' φ comes from distinctions that agree on C being OFF.

## Find the distinctions that matter most

A distinction contributes to Φ through its own φ and through its share of each relation that
it belongs to. The contributions of all distinctions sum to Φ:

```{code-cell} python
importance = analysis.ces.distinction_importance()

pd.DataFrame(
    {
        "distinction": distinction.mechanism_label,
        "φ_d": round(distinction.phi, 3),
        "contribution to Φ": round(contribution, 1),
    }
    for distinction, contribution in importance[:5]
)
```

The *fold* of a distinction is the part of the structure that depends on it: the distinction and
all of its relations. `fold.relations` has the same methods as above:

```{code-cell} python
fold = analysis.ces.fold(["B"])
print(f"{fold.relations.num_relations():,} relations")
print(f"Φ of the structure:         {analysis.big_phi:,.0f}")
print(f"Φ without this distinction: {analysis.big_phi - fold.big_phi:,.0f}")
```

## Filter relations

`materialize` returns a collection of relations that you can iterate over or filter. If there
are many, limit their degree with `max_degree` or their $\varphi_r$ with `min_phi`.
Materializing all relations of this structure would take half a minute and more than 1 GB of
memory. If there are more than 10 million relations, `materialize` raises a
`WorkLimitExceeded` error unless you set one of these limits:

```{code-cell} python
pairs = relations.materialize(max_degree=2)
on_several_units = pairs.filter(lambda relation: len(relation.purview) >= 2)

len(pairs), len(on_several_units)
```

## Estimate anything else

If no method answers your question, draw a random sample. For example, how many of *all*
relations agree on two or more units?

```{code-cell} python
sample = relations.sample(20_000, seed=0)
estimate, standard_error = sample.estimate(
    lambda relation: len(relation.purview) >= 2
)

print(f"{estimate:,.0f} ± {standard_error:,.0f}")
```

The exact number is 63,385. Self-relations, which bind only the cause and the effect of a single
distinction, are excluded. The same seed reproduces the same sample. If none of the relations in
the sample has the property, the estimate is 0 ± 0. This only means that such relations are
rare.

## Where to go next

- {doc}`visualize` to plot a structure with its relations.
- {doc}`export` for tables of distinctions and relations.
- {doc}`compare-results` to see how relations change with the state or the network.
