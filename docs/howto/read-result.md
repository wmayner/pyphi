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

# Read a result

{func}`pyphi.analyze` returns an {class}`~pyphi.Analysis`. Displaying it
prints a card with the main quantities. The first two sections of this page explain its rows
and what you can conclude from them. The remaining sections serve as a reference, for example
when $\varphi_s$ is zero.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
analysis = pyphi.analyze(substrate, (0, 1, 1), subset=("A", "B"))
analysis
```

## The analysis card

The letter φ stands for integrated information: φₛ is that of the system, φ{sub}`d` that of a
distinction, and φ{sub}`r` that of a relation. A *mechanism* is a unit or a group of units in
its current state. The units over which its cause or effect is specified form the *purview*.

```{table}
:widths: 22 78

| Row | Meaning and attribute name |
| --- | --- |
| **Φ** | Structure integrated information: the size of the structure within the system. It is the sum of φ over all distinctions and relations. `analysis.big_phi` |
| **φₛ** | System integrated information: how strong a candidate the system is for existing as one whole. {ref}`The smallest of three quantities <what-determines-phi-s>`. `analysis.phi` |
| **Distinctions, Σφ{sub}`d`** | The number of mechanisms that have a cause and an effect of their own, and their total φ. `analysis.distinctions` |
| **Relations, Σφ{sub}`r`** | The number of overlaps between those causes and effects, and their total φ. `analysis.relations` |
| **Distinction table** | Each mechanism with its $\varphi_d$, its cause, and its effect. `analysis.distinctions.to_pandas()` |
| **Units, current state** | The system that was analyzed, and its state. `analysis.system` |
| **Specified cause and effect state** | The past and the next state that the system as a whole {term}`specifies <specify>`. `analysis.sia.system_state` |
| **MIP** | The minimum information partition: of all ways to divide the system, the one that makes the least difference. (Each difference is first divided by the largest one that this way of dividing could make.) Vertical bars separate the parts, and *cut* gives the connections that are cut. `analysis.sia.partition` |
| **ii(s)** | Intrinsic information: the smaller of how strongly the system specifies the two states and the extent of its alternatives to them. $\varphi_s$ cannot exceed it. `analysis.sia.intrinsic_information` |
| **Requirement binds** | Shown when ii(s) limits $\varphi_s$. Indicates which component of ii(s) is lowest: *differentiation* (the alternatives) or *specification* (how strongly the states are specified), on the cause or effect side. If several tie, all are listed. `analysis.explain()` |
```

Letters show states. Uppercase is a unit that is ON and lowercase is OFF. The state is a
subscript if a unit has more than two states (`A₂`) or a label without letters (`7₀`). Labels
of several letters are separated by commas (`Ret,V1`). A cause purview `b` therefore means
that the mechanism specifies unit B having been OFF. The mechanism's current state points to
this cause. It is not a record of what happened, and B may in fact have been ON.

The MIP cuts connections in one direction or in both. For example, `cut C→AB` stands for
those from C to A and from C to B. PyPhi lists every connection from one part to the other,
even if the network does not contain it.

:::{dropdown} Rows that appear only on some results
- **Formalism**: the version of IIT that was used, if it is an earlier one
  ({doc}`earlier-versions`).
- **Search: UPPER_BOUND** and **Normalized φ before the ii(s) requirement**: PyPhi
  used the faster search, so the partition may not be the minimum one. The second row is
  what the search compares: the partition's normalized $\varphi$ before the
  intrinsic-information requirement ({doc}`large-systems`).
- **Φ (scoped LB)** and **Φ (scoped)**: only some mechanisms were evaluated.
  The full Φ for the same specified state cannot be smaller than the first. The
  second is the value for the evaluated mechanisms, with no such guarantee
  ({doc}`large-systems`).
- **Pre-specificity φₛ**: the value before it was set to zero because the
  system does not specify a unique state ({ref}`specificity-zero`).
- **Why φₛ = 0**: the reason, when $\varphi_s = 0$ is not due to reducibility
  across the MIP ({ref}`zero-system-phi`).
- **System state**, such as "2 states tie; this one gives the largest Φ": several cause
  or effect states are equally good, and $\varphi_s$ is the same for each of them. The
  structure is that of a state with the largest Φ ({ref}`what-to-report`).
- **Tied causes or effects**, such as "one of several different structures with the same
  Φ": some mechanism has several equally good causes or effects, and PyPhi had to choose
  among them ({ref}`what-to-report`).

A table with more than 50 rows is shortened. To see more, set
`pyphi.config.repr_max_table_rows` to a larger number, or use `to_pandas()`.
:::

## What you can conclude

- **$\varphi_s > 0$** means that every partition of the system affects the cause
  and the effect that it specifies, and that it has alternatives to them. That alone
  does not make these units a {term}`complex`. It also depends on the sets of units
  that overlap them, which `analyze` does not evaluate. To find out, use
  {meth}`substrate.complexes(state) <pyphi.substrate.Substrate.complexes>`. It compares all
  sets of the units that you described; {doc}`grain-search` also considers groups of units
  as single, larger ones.
- **$\varphi_s = 0$** means that these units do not exist as one whole in this
  state. {ref}`There are several reasons <zero-system-phi>`. That the system can be divided
  without a loss (that it is *reducible*) is only one of them.
- **Φ can be large when $\varphi_s$ is zero**, because PyPhi computes distinctions and
  relations for any set of units. According to IIT, only the structure of a complex
  corresponds to an experience.
- **There is no threshold for a large value.** Values of φ are in
  {term}`ibits <ibit>`, and how large they can be depends on the size of the system.
  $\varphi_s$ cannot exceed 0.75 for two binary units and 1.21 for four
  ({ref}`upper-bounds`).
- **You can compare systems, states, and networks**, including those of different sizes,
  provided the version of IIT and the settings are the same. `analysis.formalism` and
  `analysis.config` record them. IIT itself compares systems of different sizes when
  determining which subset forms a complex. Part of the difference may then come from size,
  because a larger system can reach a larger value. To isolate the effect of the connections,
  compare networks with the same number of units.
- **The result is about the model.** It holds for a real system only to the extent that the
  probabilities describe how that system's physical units interact. {doc}`faq`
  has more on this, for example on consciousness, neural networks, and recordings.

(what-determines-phi-s)=
## What determines φₛ

$\varphi_s$ is the smallest of three terms: the integration on the cause side,
$\varphi_c$, the integration on the effect side, $\varphi_e$, and the intrinsic
information, ii(s). $\varphi_c$ and $\varphi_e$ measure how much less probable the specified
cause and effect states become when the system is divided by the MIP
({doc}`../theory/system-integration`):

```{code-cell} python
sia = analysis.sia
print("φ_c   =", round(float(sia.cause.phi), 4))
print("φ_e   =", round(float(sia.effect.phi), 4))
print("ii(s) =", round(float(sia.intrinsic_information), 4))
```

In this example, both sides are integrated, but the next state is almost certain. That makes
ii(s) low, and ii(s) sets $\varphi_s$.

ii(s) is itself the smaller of two values: *differentiation*, which measures the
alternatives, and *specification*, which measures how strongly the system specifies its cause
and effect states. Each is evaluated for the cause and for the effect, and the smallest value
counts. {doc}`../getting-started/index` omits specification, because it is seldom the lowest
value in a system of several units.

(zero-system-phi)=
## When φₛ is zero

There are five cases; the second column indicates how to identify each:

| Why | How it shows | What it means |
| --- | --- | --- |
| **Not connected as a whole** | `sia.reasons` contains `NO_STRONG_CONNECTIVITY` or a similar structural reason | Some unit cannot both affect and be affected by the rest, so a partition causes no loss of information. No partitions needed to be evaluated. |
| **No cause or no effect** | `sia.reasons` contains `NO_CAUSE` or `NO_EFFECT` | The current state is equally probable after every past state, or it does not change the probability of any next state. Such a system has no causal power. No partitions needed to be evaluated. |
| **Reducible** | $\varphi_c$ or $\varphi_e$ is 0 (`sia.cause.phi`, `sia.effect.phi`) | Some partition leaves the specified cause or effect at least as probable as before. |
| **No alternatives** | $\varphi_c$ and $\varphi_e$ are positive and ii(s) is 0; `explain()` has "requirement binds: differentiation" | The system is integrated, but its state leaves only one possible effect (or cause). |
| **No unique state** | `sia.reasons` contains `NONUNIQUE_SYSTEM_STATE` | Two specified states tie all the way through, and give different structures ({ref}`example <specificity-zero>`). |

By the current definition, $\varphi_s$ is always zero in a **deterministic** network: because
of the fourth reason, if not already one of the first three. Logic gates without noise are an
example:

```{code-cell} python
gates = pyphi.analyze(pyphi.examples.basic_substrate(), (1, 1, 0), compute="sia")
print("φ_c =", round(float(gates.cause.phi), 3))
print("φ_e =", round(float(gates.effect.phi), 3))
print("ii(s) =", gates.intrinsic_information)
```

The 2023 definition did not require alternatives, so papers using it can report positive
values for deterministic networks. {ref}`deterministic-systems` explains why IIT now requires
them and what options you have.

## The details behind φₛ

You can skip this section unless a value surprises you, or you want to know how close a
decision was. `analysis.sia` is the *system irreducibility analysis*, and holds everything
that $\varphi_s$ was computed from. It has a card of its own:

```{code-cell} python
sia
```

:::{dropdown} The rows of this card
| Row | Meaning |
| --- | --- |
| **Normalized φₛ** | $\varphi_s$ divided by the {ref}`capacity of the minimum partition <partition-capacity>`. Partitions are compared by a normalized score; systems are compared by $\varphi_s$ itself. |
| **ii(s)**, **Requirement binds**, **Why φₛ = 0** | The same as on the card of the analysis. |
| **φ_c**, **φ_e** | The integration of the cause and of the effect ({ref}`above <what-determines-phi-s>`). |
| **Intrinsic specification** | How strongly and selectively the system specifies its state. |
| **Intrinsic differentiation** | The extent of alternatives the system has to that state. Zero for a deterministic effect. |
| **Partition** and grid | The parts, and the connections (✕) that the partition cuts. They go from the unit of the row to the unit of the column. |
| **Tied specified states**, **Tied MIPs** | Shown if there are any: how many other states tie with the specified one, and how many other minimum partitions those states have. Partitions that tie for the same state are not counted. For them, see the margin of the MIP below. |
:::

`explain()` identifies which term determined $\varphi_s$ and how close the partition and state
selections were:

```{code-cell} python
sia.explain()
```

:::{dropdown} The rows of the explanation
| Row | Meaning |
| --- | --- |
| **Runner-up partition** and gap | The next best partition, and how much higher its normalized $\varphi$ is. If partitions tie with the minimum, they are skipped, and the label reads *after the tie*. |
| **Selection margins** | How far another partition or state was from being chosen instead. Zero means a tie, and a small margin means that a slightly different model could give another answer ({doc}`tie-breaking`). |
| **Selection effectively tied** | Whether one of these margins is zero. For the cause or effect of a mechanism, this includes the margin of the purview. |
| **Binding direction** | The direction with the smaller integration: `CAUSE` for $\varphi_c$, `EFFECT` for $\varphi_e$. It provides no information about ii(s). |
| **Intrinsic-information requirement binds** | Shown when ii(s) determines $\varphi_s$. `differentiation` means that the system has few alternatives, and `specification` means that it only weakly specifies a state. |
:::

If you need only these quantities, `pyphi.analyze(..., compute="sia")` is faster. It
returns the `sia` itself.

## Use the numbers

`to_pandas()` gives one row per system, ready to combine with other rows or to
export.

```{code-cell} python
row = analysis.to_pandas()
row[["formalism", "subset", "state", "phi", "big_phi", "n_distinctions"]]
```

Additional columns record the provenance and reliability of each value. Check them before
comparing rows from different runs:

| Column | Check that |
| --- | --- |
| `formalism`, `precision` | they agree between the rows |
| `mip_search` | it is `EXACT`; with `UPPER_BOUND` the partition may not be the minimum one |
| `scope`, `big_phi_is_lower_bound` | `scope` is empty; otherwise Φ covers only part of the structure |
| `reading_status` | it is `unique`; otherwise some mechanism has several equally good causes or effects, and the result shows one of them ({doc}`tie-breaking`) |

The margins are in the table of the `sia`: `analysis.sia.to_pandas()`.

## Where to go next

- {doc}`compare-results` to see what changed between two results.
- {doc}`query-relations` to ask about the relations.
- {doc}`export` and {doc}`save-load` to keep the result.
- The {doc}`theory pages <../theory/index>` for the definitions of these quantities.
