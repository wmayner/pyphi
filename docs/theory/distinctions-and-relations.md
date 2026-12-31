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

# Distinctions and relations

System integrated information decides which sets of units exist as one whole. The
**composition** postulate asks how such a system is structured. Subsets of its units
have causes and effects of their own within the system, called **distinctions**, and
these overlap in specific ways, called **relations**. The equation numbers on this page are
those of [Albantakis et al. (2023)](https://doi.org/10.1371/journal.pcbi.1011465).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))
```

## Distinctions

A subset of the system's units in its current state is a **mechanism**. The units
whose state it constrains are its **purview**. Each mechanism is evaluated by much the same
steps as the system, once for its cause and once for its effect:

1. **Which state?** For each possible purview, the mechanism specifies the state for which
   its {doc}`intrinsic specification <intrinsic-information>` is largest (Eq. 36). Only
   what the mechanism itself contributes should count, so the other units of the system are
   treated as noise: their states are averaged, each counted equally (Eq. 28).
2. **As a whole?** The mechanism and its purview are divided into parts, and the connections
   between different parts are cut. A mechanism of one unit has no parts, so it is cut off
   from its purview altogether (Eq. 38). The minimum partition is found as for a system
   (Eq. 43), and its loss is the integrated information over this purview.
3. **Which purview?** Of all purviews, the one with the most integrated information is
   chosen (Eq. 45).

The result is a distinction: a mechanism, the cause and effect it specifies, and an
integrated information $\varphi_d$, which is the smaller of the values for the cause and
the effect (Eq. 47). A mechanism whose cause or effect can be reduced to that of its
parts has $\varphi_d = 0$ and specifies no distinction. Mechanisms do not need to have
alternatives to the states they specify. That requirement applies only to $\varphi_s$.

```{code-cell} python
analysis.distinctions.to_pandas()
```

The mechanism B, which is ON, specifies that A was ON (its cause), and that A will be ON
and B OFF (its effect). In PyPhi's output, a capital letter is a unit that is ON and a
lowercase letter is a unit that is OFF, as in the papers.

```{code-cell} python
analysis.distinctions[1]
```

There is one more condition. The cause and effect of a distinction must agree with
the cause and effect state that the system as a whole specifies (Eq. 48). A mechanism
that picks out a different state is not part of the system's structure. Distinctions that
meet the condition are called *congruent*. All three are congruent here, because the
system specifies A ON and B OFF in both directions. To see the distinctions of a system
before this condition is applied, use
{meth}`System.all_distinctions <pyphi.system.System.all_distinctions>`.

## Relations

Two distinctions are related if their causes or effects overlap: they specify the same
unit, and the same state for it. Here the mechanism A specifies B OFF as its cause and
as its effect, and the mechanism B specifies B OFF as part of its effect. They are
related over the unit B.

A relation can bind any number of distinctions, as long as they all overlap on at least
one unit. It can also bind the cause and the effect of a single distinction, which is
called a self-relation. The number of distinctions in a relation is its **degree**. In
this table, the *relata* are the distinctions that a relation binds:

```{code-cell} python
relations = analysis.relations.materialize()
relations
```

A relation is as irreducible as its weakest member allows. To find its integrated
information $\varphi_r$ (Eq. 55), distribute the $\varphi_d$ of each distinction evenly over
the units in its cause and effect, multiply by the number of units in the overlap, and
take the minimum. A unit counts twice if the cause and the effect specify
different states for it.

$$
\varphi_r = \min_{d} \;
\frac{\varphi_d}{\text{units specified by } d} \times \text{units in the overlap}.
$$

For the relation between A and B:

- A specifies one unit, with $\varphi_d$ = 0.333, so it contributes 0.333.
- B specifies two, with $\varphi_d$ = 0.324, so it contributes 0.162.

The smaller of the two is $\varphi_r$ = 0.162, as in the table.

### Relations are rarely enumerated explicitly

A structure with $n$ distinctions can have up to $2^n - 1$ relations. A six-unit
network in the 2023 paper has 1.5 million of them. But relations are determined entirely
by the distinctions, so their number and their total $\varphi_r$ can be calculated without
listing them (S3 Text of the paper). PyPhi does this by default:

```{code-cell} python
analysis.relations.num_relations(), analysis.relations.sum_phi()
```

{meth}`~pyphi.relations.Relations.materialize` enumerates them, as above, when their number
is sufficiently small. {doc}`../howto/query-relations` shows how to ask for the strongest
relations, or for those of one distinction, in a structure of any size.

Together, the distinctions and the relations make up the
{doc}`cause-effect structure <phi-structure>` of the system.
