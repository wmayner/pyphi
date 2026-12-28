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

# Control tie-breaking

At several points in an IIT analysis, PyPhi compares $\varphi$ values to pick a
single winner: the candidate state of a mechanism, the minimum-information
partition of a mechanism, the purview that a mechanism specifies, and the system
partition that defines $\varphi_s$. When multiple candidates attain the
same score, PyPhi applies an ordered list of tie breakers. For fixed-state
IIT 4.0 partitions the exact search refines close scores using the
underlying probabilities. Other comparisons, including positive state and
purview scores, use the configured numerical `precision`.

In theoretical research on IIT, we often use deterministic systems with
symmetric inputs and outputs. These are especially prone to ties, and different
tie-resolution rules can change which object is returned — and therefore the
reported purviews and, in some cases, the composition of the cause-effect
structure. They can also change reported values. Candidates tie on the
quantity being compared, but can differ in others: two system partitions can
tie on normalized $\varphi$ while one has twice the raw $\varphi$ of the
other, and IIT 4.0 then reports the larger raw value as $\varphi_s$. Tied
specified states of a system can give different $\varphi_s$, and tied
purviews can support different relations and so give different $\Phi$. The
sections below describe how each kind of tie is resolved.

```{note}
A search can stop as soon as it finds a cut with zero clamped loss.
A full sweep may choose a different zero cut or report a different
signed loss. See {ref}`tie-early-stop`.
```

For treatments of ties in the formalism, see Krohn & Ostwald (2017), Moon
(2019), and Hanson & Walker (2021).

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## The four tie-resolution options

Tie resolution is governed by four options under
`pyphi.config.formalism.iit`, one for each place a tie can arise:

```{code-cell} python
iit = pyphi.config.formalism.iit
{
    "state_tie_resolution": iit.state_tie_resolution,
    "mip_tie_resolution": iit.mip_tie_resolution,
    "purview_tie_resolution": iit.purview_tie_resolution,
    "sia_tie_resolution": iit.sia_tie_resolution,
}
```

| Option | Resolves ties between | Selects |
| --- | --- | --- |
| `state_tie_resolution` | candidate states of a mechanism | maximum |
| `mip_tie_resolution` | mechanism partitions (the MIP) | minimum |
| `purview_tie_resolution` | purviews a mechanism could specify | maximum |
| `sia_tie_resolution` | system partitions (the system MIP) | minimum |

Each value is a **strategy**: either a single strategy name (a string) or a
list of names forming a *cascade*. A cascade is applied left to right — the
first strategy narrows the field, the next breaks any remaining ties among the
survivors, and so on. At each numerical step, candidates must tie the
best remaining value. A chain of pairwise ties does not suffice. The
default for `sia_tie_resolution` prefers the
smallest normalized $\varphi$, then the smallest signed normalized
$\varphi$, then the largest raw $\varphi$ (the rule IIT 4.0 states after
Eq. 23). A later comparison applies only to genuine ties. The final
step chooses the lexicographically first remaining partition.

```{code-cell} python
pyphi.config.formalism.iit.sia_tie_resolution
```

Even with every partition considered, `signed_phi` can depend on unit
order. For example, two cuts of weights two and four can have the same
negative `signed_normalized_phi`. Both have clamped $\varphi_s=0$, so
the order of the units can decide the tie. The second cut's `signed_phi`
is twice the first's.

## Available strategies

The following strategy names can appear in any of the four options. A name
stands for a comparison key, not for a direction: the option applies its own
operation (the maximum or the minimum, from the table above) to that key. The
`NEGATIVE_` keys are the negatives of the plain ones, so they reverse the
preference. For `mip_tie_resolution` and `sia_tie_resolution`, which select the
minimum, `PHI` prefers the smallest raw $\varphi$ and `NEGATIVE_PHI` the
largest; for the two options that select the maximum, the reverse holds.

| Name | Comparison key |
| --- | --- |
| `PHI` | raw $\varphi$ |
| `NEGATIVE_PHI` | raw $\varphi$ with its sign reversed |
| `NORMALIZED_PHI` | $\varphi$ divided by the {ref}`capacity of the cut <partition-capacity>` |
| `SIGNED_NORMALIZED_PHI` | normalized $\varphi$ before the positive-part clamp |
| `NEGATIVE_NORMALIZED_PHI` | normalized $\varphi$ with its sign reversed |
| `PURVIEW_SIZE` | number of units in the purview |
| `NEGATIVE_PURVIEW_SIZE` | number of units in the purview, with its sign reversed |
| `PARTITION_LEX` | lexicographic ordering of the partition |
| `NONE` | leave ties unresolved (no preference applied) |

```{code-cell} python
from pyphi.resolve_ties import phi_object_tie_resolution_strategies

sorted(phi_object_tie_resolution_strategies)
```

When a cascade does not fully resolve a tie, PyPhi falls back to a stable choice:
the first candidate encountered in its fixed evaluation order (purviews and
partitions are enumerated in a deterministic, lexicographic-by-index order). The
choice is therefore always reproducible for a given configuration, even when no
strategy strictly prefers one candidate over another.

## A worked example: a purview tie

The basic example system has an exact tie in the effect purview of one of its
mechanisms. Mechanism `C` (index `2`) specifies its effect over two different
purviews that are exactly tied at $\varphi = 1$: the single unit `(1,)` and the
pair `(0, 1)`. Which one PyPhi reports depends entirely on
`purview_tie_resolution`.

```{code-cell} python
system = pyphi.examples.basic_system()
system.state, list(system.unit_labels)
```

Under the default (`"PHI"` alone), the two purviews are tied on $\varphi$ and
nothing further distinguishes them, so PyPhi returns the first in its evaluation
order:

```{code-cell} python
mie = system.mie((2,))
mie.purview, round(mie.phi, 6)
```

Adding `PURVIEW_SIZE` to the cascade breaks the tie in favor of the larger
purview:

```{code-cell} python
with pyphi.config.override(purview_tie_resolution=["PHI", "PURVIEW_SIZE"]):
    mie_large = system.mie((2,))

mie_large.purview, round(mie_large.phi, 6)
```

Using `NEGATIVE_PURVIEW_SIZE` instead prefers the smaller purview:

```{code-cell} python
with pyphi.config.override(purview_tie_resolution=["PHI", "NEGATIVE_PURVIEW_SIZE"]):
    mie_small = system.mie((2,))

mie_small.purview, round(mie_small.phi, 6)
```

The $\varphi$ value is `1.0` in every case; only the selected purview changes.
Within a cause–effect structure, the purview a distinction uses can still
change $\Phi$ through the relations it supports; see the section on
distinction ties below.

## System-state ties: the postulate ladder

The specified cause and effect states of a *system* are selected by maximal
intrinsic specification (Mayner et al. 2026, Eq. 12), and symmetric
substrates routinely tie. These
ties are not resolved by a configurable cascade: they follow the postulate
ladder of the S1 tie-resolution supplement (Albantakis et al. 2023, S1),
applied to $\varphi_s$ including its intrinsic-information term.

1. **Integration.** Each tied $(\text{cause}, \text{effect})$ reading gets
   its own MIP search, and the readings are compared on $\varphi_s$. A unique
   maximum wins.
2. **Composition.** Readings still tied at $\varphi_s > 0$ are compared on
   the structure integrated information $\Phi$ of the cause–effect structure
   each reading resolves (the mechanism sweep is shared; each reading pays
   congruence resolution plus the closed-form relation sum). The
   $\Phi$-maximal reading wins — "it is the integrated information
   $\varphi_s$ that determines in which cause-effect state the system exists
   the most", and past $\varphi_s$, the structure does.
3. **A $\Phi$ tie** is *extrinsic* when the tied readings' structures are
   intrinsically identical (isomorphic up to a relabeling of the units): the
   system still qualifies, PyPhi reports a canonical representative, and the
   full tied set is surfaced on ``sia.ties``. A $\Phi$ tie between genuinely
   *distinct* structures violates the information postulate: the system does
   not qualify as a complex, and the SIA is null with reason
   ``NONUNIQUE_SYSTEM_STATE`` (the common tied $\varphi_s$ before specificity
   failure is preserved on ``sia.pre_specificity_phi`` and reported by
   ``sia.explain()``).

When every tied reading has $\varphi_s = 0$, as in every deterministic
system, the system is not a complex under any reading,
so nothing remains for $\Phi$ to adjudicate. The ladder stops: no
cause–effect structure is computed, and the reported state is a canonical
representative whose choice is presentational. Exact invariance under unit
order holds while at most 5,040 relabelings of the units are equivalent.
If more than 5,040 relabelings tie, as with many interchangeable units,
PyPhi compares only the sorted per-unit states. When those fallback
invariants still distinguish the remaining candidates, the choice remains
independent of unit order. When they do not, PyPhi warns and takes the
first remaining state in input order. That index-order choice can still
change $\Phi$.

A noisy XOR loop shows the Composition step live. At $(0, 0, 0)$ its two
specified cause readings tie at a positive $\varphi_s$, and the
congruent reading supports more relation structure, so $\Phi$ selects it:

```{code-cell} python
import numpy as np

p, n = 0.85, 3
tpm = np.zeros((2**n, n))
for i, s in enumerate(pyphi.utils.all_states((2,) * n)):
    for j in range(n):
        tpm[i, j] = p if (sum(s) - s[j]) % 2 == 1 else 1 - p
noisy_xor = pyphi.Substrate(tpm, cm=np.ones((n, n), dtype=int) - np.eye(n, dtype=int))

sia = pyphi.System(noisy_xor, (0, 0, 0)).sia()
{
    "phi": round(float(sia.phi), 6),
    "chosen cause state": sia.system_state.cause.state,
    "tied readings": len(sia.ties),
}
```

## Distinction ties: congruence and the structure

A mechanism's tied readings — tied specified states within a purview, or
tied purviews — are carried along rather than discarded, and the choice
among them is made when the $\Phi$-structure is assembled. Readings whose
specified state is not congruent with the system's own cause–effect state
cannot enter the structure and are excluded first. If more than one
congruent reading remains for some distinctions, PyPhi selects the
combination of readings that maximizes the structure integrated information
$\Phi$, following the S1 supplement's rule for distinction ties. The
selection is joint across distinctions, because how much relation structure
a reading supports depends on which readings the *other* distinctions adopt.
PyPhi computes the relation sum in closed form and displays one deterministic
representative of any residual $\Phi$ tie.

The standard search groups readings with the same purview union of
unit-state pairs, density and self-relation contribution. These readings
give the same relation sum for every choice of the other distinctions.
PyPhi keeps the first reading in deterministic order from each group.

Check `ces.distinctions.resolution_method` to see how PyPhi chose the readings.

| Method | How the choice was made |
| --- | --- |
| `"unique"` | Only one combination was congruent, or the structure was empty. |
| `"equivalent"` | Grouping left one combination. |
| `"exhaustive"` | PyPhi scored every remaining combination, up to 4,096. |
| `"exact"` | Above 4,096, PyPhi proved which reading the exhaustive rule would choose without scoring every combination. |
| `"greedy"` | The exact search could not certify a choice. With best effort enabled, PyPhi selected each distinction’s reading in turn. This can fall short of the maximum. |
| `None` | No method was recorded, for example in an older file. |

A relation cannot be stronger than its weakest member. From this bound,
PyPhi can sometimes certify the first combination in deterministic order or
the first one that maximizes the sum of self-relations at the configured
precision. Otherwise the exact search looks for a reading that performs at
least as well as its alternatives however the other distinctions are read.
When choices conflict, it bounds the best score still possible after fixing
some readings. It can then skip combinations that cannot improve the score.
Finally, PyPhi selects the first combination in deterministic order whose
relation sum ties the global maximum at the configured precision. Even a
reading set aside when finding the maximum can win this last comparison.

Both `"equivalent"` and `"exact"` can describe a choice among several
maximizers. Even if every relation has the same strength across two
choices, their cause and effect purviews can overlap differently and
produce different numbers of relation faces. Keep the selected readings
and unit order if those details matter to your analysis.

Check `ces.big_phi_is_lower_bound` before using scoped $\Phi$ as a lower
bound for the same specified state.

### Inspecting a tie after Composition

`sia.state_tie` records system state pairs that survived Integration, the
Φ-maximizing subset, the selected pair and the outcome. The status is
`resolved` when one pair wins, `extrinsic` for isomorphic maximizers and
`nonunique` when distinct tied structures disqualify the system. A tie at
zero or in a single direction has status `inapplicable` because there is
no appeal to Φ. The record is absent if no tie reached that stage.

`ces.distinctions.composition` records the appeal for mechanisms.
Its `options` are grouped by mechanism and then by equal contribution to
the objective. Each entry records a cause and effect with their purviews
and specified states. Each row in `maximizers` indexes those groups jointly.
Combining choices from different rows can yield a losing combination.
`complete` says whether the record covers every maximizing combination.
`selected` names the groups used for the displayed representative.

For example, the following substrate has two choices of effect for the
second mechanism. The choices give the same Φ. One has 41 relation faces
and the other has 57, so a permutation of the units cannot identify them.

```{code-cell} python
import numpy as np

off = np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
with pyphi.config.override(**pyphi.iit4_2023, parallel=False):
    ces = pyphi.Substrate(1 - off).ces((0, 0))
evidence = ces.distinctions.composition
assert ces.reading_status == "indeterminate"
evidence.options, evidence.selected, evidence.distinct_witness
```

A different profile of unit participation proves a structural difference.
PyPhi looks for a witness among at most eight alternatives. In the absence
of such a witness, `tied` means that multiple readings reached the maximum
and their intrinsic identity remains open. `unknown` means that the search
certified the selected reading but did not establish uniqueness.
`unique` means only one reading survived.

The system-state rule in Albantakis et al. (2023), S1 Text, pp. 2–3,
addresses intrinsically different structures specified by tied **system
states**. For a **mechanism** the text specifies the appeal to Φ and leaves
the consequence of a further tie open. The question for the IIT authors
is whether intrinsically different maximizing readings should exclude
the affected mechanism, invalidate the structure or leave the maximum
and alternatives available. PyPhi retains the computed maximum
and evidence. It applies no additional exclusion rule to these mechanisms.
Report the ambiguity when interpreting the faces or purviews of such a
structure.

### When the budget runs out

A search that cannot certify a maximum raises
`pyphi.exceptions.UnresolvedCompositionError`. Its `distinctions` attribute
contains a feasible representative. Its `composition.status` is
`"uncertified"`. For exploratory reporting, use
`with pyphi.config.override(allow_greedy_composition=True):` around the
analysis. A warning accompanies that result. Even with that setting,
system-state selection and exclusion stop if a comparison would depend
on an uncertified score.

For the bounded exact search, `composition.search_nodes` counts branches
visited and `composition.search_work` counts the work units charged by
the solver across both selection passes. These counters exclude repertoire
construction and any subsequent greedy pass.

When a finite ceiling is available, `composition.gap_upper_bound` bounds
how much the analytical relation sum of a greedy choice could improve over
the same set of eligible readings. The ceiling can be loose. Even a zero
gap leaves open whether the displayed choice is first among tied winners.
`None` means no gap was reported. The corresponding table and MCP fields
are `composition_search_nodes`, `composition_search_work` and
`composition_gap_upper_bound`.

## Changing the rules

Set a tie-resolution option globally like any other configuration value. The
flat write is routed to the `formalism.iit` layer automatically:

```{code-cell} python
pyphi.config.purview_tie_resolution = ["PHI", "PURVIEW_SIZE"]
pyphi.config.formalism.iit.purview_tie_resolution
```

```{code-cell} python
# restore the default
pyphi.config.purview_tie_resolution = "PHI"
pyphi.config.formalism.iit.purview_tie_resolution
```

For a temporary change scoped to a single computation, prefer
`config.override`, as in the example above — it restores the previous value
even if the block raises.

## Selection margins: how close was the call?

The **margin** measures how far the selected candidate is from its best
competitor in the units of the selection's comparison key. Under the
default partition rule a zero margin means at least one other partition
attains the same clamped normalized loss, even if a later rule selects
one of them uniquely. A small positive margin can trigger a sensitivity
flag such as `effectively_tied`. The flag has no role in selecting a cut.

At the system level, the SIA reports the margin of the system-partition
selection (in normalized $\varphi$) and of the specified cause and effect
states (in intrinsic specification), along with which selections are
effectively tied at the configured `precision`:

```{code-cell} python
sia = pyphi.examples.basic_system().sia()
{
    "partition_margin": round(float(sia.partition_margin), 6),
    "cause_state_margin": round(float(sia.state_margins[pyphi.Direction.CAUSE]), 6),
    "effect_state_margin": round(float(sia.state_margins[pyphi.Direction.EFFECT]), 6),
    "tied_selections": sia.tied_selections,
    "effectively_tied": sia.effectively_tied,
}
```

A symmetric substrate produces an exact tie: the two best system partitions
of the 3-unit grid are symmetry-related and tie exactly in normalized
$\varphi$:

```{code-cell} python
grid_sia = pyphi.examples.grid3_system().sia()
grid_sia.tied_selections, float(grid_sia.partition_margin)
```

Mechanism-level analyses report margins the same way. The purview tie from
the worked example above is a purview margin of exactly zero:

```{code-cell} python
mie = system.mie((2,))
float(mie.purview_margin), mie.effectively_tied
```

Margins also appear in `explain()` findings and, at `FULL` repr verbosity
(`pyphi.config.repr_verbosity = 3`), as rows on the result cards:

```{code-cell} python
[
    (finding.label, finding.value)
    for finding in grid_sia.explain().findings
    if "margin" in finding.kind or finding.kind == "effectively_tied"
]
```

A truncated partition sweep has no `partition_margin` (the value is
`None`). The same holds if there is no competitor. At the mechanism
level, `shortcircuit_distinctions` (on by default) can skip the remaining
search for a maximally irreducible cause or effect when the other
direction is reducible. The skipped direction carries no margins or
ties and reports `OTHER_DIRECTION_REDUCIBLE`. Set this option to
`False` to request both directions. The early stop within each
partition sweep is controlled separately.

Under both IIT 4.0 presets, the search skips purviews that the
transition probabilities prove reducible in every state. These purviews
still count as rivals with φ = 0 when computing the exact purview margin.
If the winner has φ = 0, its ties include only the purviews actually
searched. If the probabilities rule out every candidate, the cause or
effect has φ = 0, an empty purview, no margins or ties, and the reason
`TPM_REDUCIBLE`. To inspect a specific pair, use `System.find_mip`.

In IIT 4.0, `mip_search="UPPER_BOUND"` leaves `purview_margin` unset.
Two upper bounds can differ even when the exact scores tie.

To move from margins in value units to distances in *parameter* units — how
far a connection weight can move before a selection switches — see
{doc}`Explore substrate parameter landscapes <landscape>`.

(tie-early-stop)=
## When a cut counts as zero

For a fixed state, a valid cut has positive capacity. Its normalized
loss is zero precisely when its signed loss is nonpositive. In both
IIT 4.0 presets the first such cut can stop an exact search. A positive
loss, however small, cannot end the search or tie zero.

For example, suppose a cut loses $1.5\times10^{-13}$ and severs two
binary connections. Its normalized loss is $7.5\times10^{-14}$. A cut
losing zero always wins against it. If every other cut has a larger
normalized loss, the two-link cut wins and its positive raw loss counts.

For signed loss $L$ and capacity $K > 0$, the score is $\max(0,L)/K$.
A negative signed loss therefore rules out irreducibility for that
specified state too. The same argument applies to a mechanism in a
fixed direction over a given purview. Evaluate other states separately.
The preference for larger raw loss applies only after a true normalized
tie. Systems also compare signed normalized losses among tied cuts
([Albantakis et al. 2023, Eqs. 19–23 and 41–44](https://doi.org/10.1371/journal.pcbi.1011465)).
The 2026 preset can further limit the system value by intrinsic information.

Try this three-unit substrate. The rows give ON probabilities in little-endian order.

```{code-cell} python
import numpy as np

a, b, e = 0.25, 0.875, 3 * 2.0**-44
tpm = np.array(
    [
        [a, a, a],
        [a + e, a, a],
        [a, a, a + 4 * e],
        [a + e, a, b],
        [a + 4 * e, a, a],
        [a + 5 * e, b, a],
        [b, a, a + 4 * e],
        [b + e, b, b],
    ]
)
with pyphi.config.override(**pyphi.iit4_2026, precision=13, parallel=False):
    substrate = pyphi.Substrate(tpm)
    for stop in (True, False):
        with pyphi.config.override(shortcircuit_sia=stop):
            result = pyphi.analyze(substrate, (0, 0, 0), compute="sia")
            print(stop, result.phi, result.partition_margin)
```

Both runs give $\varphi_s=0$. The stopped sweep gives `None` for the
partition margin. The full sweep gives a positive margin of about
$7.28\times10^{-14}$. Only A qualifies as a complex in all six unit
orders at this precision. Reordering can still change which zero cut
appears first, or which representative of a tied state or purview is
reported.

A result with $\varphi=0$ reports one minimum partition and lists no
other as tied, even after a full sweep. One partition that makes no
difference already shows that the system or mechanism is reducible, and
there can be hundreds of millions of others. When $\varphi>0$, the result
lists every partition that is still tied after the last rule.

Use `shortcircuit_sia=False` when the lowest signed value or a margin
matters. Pass the preset to `config.override` as above. Passing
`formalism=` directly to `analyze` reapplies its preset, including the
early-stop setting.

The [partition score tests](https://github.com/wmayner/pyphi/blob/main/test/formalism/test_partition_scores.py)
and [tests of reducible pairs](https://github.com/wmayner/pyphi/blob/main/test/formalism/test_zero_tie_certificate.py)
cover the following boundaries.

| Example | Result |
| --- | --- |
| Zero versus a positive two-link cut | The two-unit system has zero loss. Only B qualifies as a complex. |
| Three-unit example above | Only A qualifies in all six orders at precision 13. |
| Two small positive losses | Both label orders select φₛ ≈ 9.22587 × 10⁻¹⁴. |
| 16 sources and four targets | One of the 348,524,008 partitions with zero loss suffices, at precision 6 as at 13. |
| Weak three-unit cycle | All 22 cuts have positive loss. ABC qualifies with φₛ ≈ 8.68317 × 10⁻¹⁴. |

## Interaction with precision and presets

For IIT 4.0, `precision` affects the selection of states, purviews and
systems and the interpretation of small margins. A positive candidate
is always preferred to a reducible one when maximizing φ. Apart from
that boundary, tolerant comparisons accept agreement to
$10^{-\text{precision}}$ relatively or absolutely. Changing the selected
state can change the minimum partition indirectly.

The exact partition search uses floating-point arithmetic to locate
candidates. Near a decision boundary it recomputes uniform averages and
products from the stored probability cells as rational numbers. It
compares likelihood ratios directly or bounds their logarithms at
increasing precision. The input probabilities and reported results
are still floating-point values. For a large background contraction, the
stored conditioned factors define the inputs. PyPhi raises an arithmetic
error if it cannot resolve the ordering or if a refined nonzero loss or
gap would round to zero on output. The optional `UPPER_BOUND` search
remains a heuristic. IIT 3.0 retains its tolerance for
partition comparisons, including when computing EMD.

The presets for earlier versions of IIT (see {doc}`earlier-versions`) set
tie-resolution options to match their respective papers. Applying the `iit3` preset, for instance, switches
`purview_tie_resolution` to the two-step cascade `["PHI", "PURVIEW_SIZE"]` used
by PyPhi 1.x, and sets the MIP and system-partition options to break remaining
ties lexicographically:

```{code-cell} python
from pyphi import iit3

with pyphi.config.override(**iit3):
    print("purview:", pyphi.config.formalism.iit.purview_tie_resolution)
    print("mip:    ", pyphi.config.formalism.iit.mip_tie_resolution)
    print("sia:    ", pyphi.config.formalism.iit.sia_tie_resolution)
```

For the full list of configuration options, see the configuration classes in
the {doc}`API reference </reference/index>`; for how to read, set, and load
configuration in general, see {doc}`Configure PyPhi <configure>`.
