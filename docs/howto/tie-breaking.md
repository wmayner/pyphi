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

# Check for ties and control tie-breaking

An IIT analysis makes several discrete choices: the system's specified cause
and effect states, its minimum partition (MIP), each mechanism's cause and
effect **reading** (purview and specified state) in the cause–effect structure
(`ces`), and which overlapping candidate subsets qualify as complexes. When
candidates tie — or nearly tie — small perturbations can switch the choice.
This guide shows how to inspect ties and margins, what to report, and how to
configure PyPhi's tie-resolution options. For the IIT 4.0 rules behind these
outcomes, see {doc}`../theory/ties`.

```{code-cell} python
import numpy as np
import pyphi

pyphi.config.progress_bars = False
```

## Quick reference: what tied, and what to report

| What you see | Are $\varphi_s$ and $\Phi$ unique? | What to report |
| --- | --- | --- |
| `"partition"` in `sia.tied_selections` | $\varphi_s$ is unique; the displayed MIP is one of several tied cuts (chosen canonically, independent of unit numbering up to exact automorphisms). | Report $\varphi_s$; if you display the MIP, note that other cuts tie it. |
| `"cause_state"` or `"effect_state"` in `sia.tied_selections`, and `sia.state_tie.status == "resolved"` | Both $\varphi_s$ and $\Phi$ are unique (IIT's Composition rule selected one state). | Report $\varphi_s$, $\Phi$, the selected state, and that Composition resolved the state tie. |
| `sia.state_tie.status == "extrinsic"` | Both $\varphi_s$ and $\Phi$ are unique; tied states give mirror-image structures (identical up to unit and per-unit state relabelings). | Report $\varphi_s$ and $\Phi$; note that tied specified states yield intrinsically identical structures and a canonical representative is shown. |
| `sia.state_tie.status == "nonunique"` ($\varphi_s = 0$, reason `NONUNIQUE_SYSTEM_STATE`) | No state qualifies; the system does not qualify as a complex. | Report $\varphi_s = 0$, the `NONUNIQUE_SYSTEM_STATE` reason, and `sia.pre_specificity_phi` (the tied value before disqualification). |
| `sia.state_tie.status == "inapplicable"` ($\varphi_s = 0$ and specified states tied) | $\varphi_s = 0$ is unique; $\Phi$ is **diagnostic** and conditional on the canonical tie-break state (Composition does not adjudicate when $\varphi_s = 0$). | Report $\varphi_s = 0$; if you show $\Phi$ for diagnostics, note that specified states tied at $\varphi_s = 0$. |
| `ces.reading_status` is `"unique"` | $\Phi$ and the mechanism readings are unique (including when Composition uniquely resolved mechanism ties). | Report $\Phi$ and individual distinctions/relations normally. |
| `ces.reading_status` is `"tied"` or `"unknown"` | $\Phi$ is unique (certified maximum); individual mechanism readings may not be unique. | Report $\Phi$; avoid over-interpreting a single distinction's purview or relations without checking `ces.distinctions.composition`. |
| `ces.reading_status` is `"indeterminate"` | $\Phi$ is unique; PyPhi proved structurally distinct reading combinations tie at $\Phi$. | Report $\Phi$; explicitly note that single distinctions and relations are one representative among structurally distinct maximizers. |
| `ces.reading_status` is `"uncertified"` (requires `allow_greedy_composition=True`) | $\Phi$ may be suboptimal (greedy fallback). | Treat $\Phi$ as an uncertified lower bound and note the greedy fallback. |
| `complexes.ties` is non-empty (from `substrate.complexes(state)`) | Overlapping candidates tied in $\varphi_s$ and $\Phi$ and failed exclusion (even if mirror images). | Report the accepted complexes together with the dropped cliques in `complexes.ties`. |
| `complex_.effectively_tied` is `True` (on an element `complex_` of `substrate.complexes(state)`) | An overlapping rival had $\varphi_s$ within `precision` of this complex's $\varphi_s$. | Report `complex_.exclusion_margin` alongside the complex. |

## Was anything tied?

Check the system analysis (`analysis.sia`), the cause–effect structure
(`analysis.ces`), and substrate exclusion (`substrate.complexes(state)`):

```{code-cell} python
grid = pyphi.examples.grid3_substrate()
analysis = pyphi.analyze(grid, (0, 0, 0))

print("System ties:", analysis.sia.tied_selections)
print("State tie:  ", analysis.sia.state_tie)
print("Readings:   ", analysis.ces.reading_status)
```

On the 3-unit grid, two system partitions tie (`"partition"` in
`tied_selections`, `partition_margin == 0.0`), while no system states tie
(`state_tie is None`) and the mechanism readings are `"unique"`. Note that
`sia.ties` lists analyses for tied **system states**; tied partitions are
suppressed by default because `PARTITION_LEX` selects one canonical cut
({ref}`see below <list-tied-partitions>`).

For overlapping candidate systems, `substrate.complexes(state)` returns a
{class}`~pyphi.models.complex.Complexes` tuple whose `.ties` attribute lists
every clique that failed exclusion — even when no complex survives:

```{code-cell} python
or3_tpm = np.array(
    [
        [
            0.9 if (b or c) else 0.1,
            0.9 if (a or c) else 0.1,
            0.9 if (a or b) else 0.1,
        ]
        for a, b, c in pyphi.utils.all_states(3)
    ]
)
or3 = pyphi.Substrate(or3_tpm, unit_labels=("A", "B", "C"))
complexes = or3.complexes((1, 0, 0), parallel=False)
complexes
```

When a complex *is* accepted, each element `complex_` of `complexes` also
carries `complex_.exclusion_margin` and `complex_.effectively_tied`:

```{code-cell} python
fig1a = pyphi.examples.iit4_2023_fig1a_substrate()
fig1a_complexes = fig1a.complexes((0, 1, 1), parallel=False)
complex_ = fig1a_complexes[0]
complex_.unit_indices, round(float(complex_.exclusion_margin), 4), complex_.effectively_tied
```

For individual mechanisms, inspect `distinction.cause.purview_ties` and
`distinction.effect.purview_ties` (each is a `MaximallyIrreducibleCause` or
`MaximallyIrreducibleEffect`, collectively `mice`).

## Was anything nearly tied?

A **margin** is the gap between the winning candidate and the best competitor,
measured in the units of the comparison key. A result is flagged
**effectively tied** (`effectively_tied`) when a margin is within
`config.numerics.precision` of zero (or within the storage-noise tie band for
partitions).

| Margin | Compares | In units of |
| --- | --- | --- |
| `sia.partition_margin` | Partitions of the system | Normalized $\varphi$ ($\varphi$ divided by cut capacity, in bits of severed connections) |
| `sia.state_margins` | Cause and effect states of the system | Intrinsic specification |
| `complex_.exclusion_margin` | Overlapping candidate systems | $\varphi_s$ |
| `mice.purview_margin`, `mice.state_margin`, `mice.partition_margin` | Candidates for one mechanism | $\varphi$, intrinsic specification, normalized $\varphi$ |

```{code-cell} python
sia = pyphi.analyze(fig1a, (0, 1, 1), compute="sia")

print("φₛ:       ", round(float(sia.phi), 4))
print("Partition:", round(sia.partition_margin, 4))
print("States:   ", {str(d): round(m, 4) for d, m in sia.state_margins.items()})
```

`explain()` reports every margin on a result, and `sia.to_pandas()` includes
them as columns. Look at `sia.runner_up` and `sia.system_state.*.runner_up_state`
to see what would have won next:

```{code-cell} python
print("Runner-up cause state:", sia.system_state.cause.runner_up_state)
print("Winner cut φ / capacity:", round(float(sia.phi), 4), "/", sia.partition.num_connections_cut())
print("Runner-up cut φ / capacity:", round(float(sia.runner_up.phi), 4), "/", sia.runner_up.partition.num_connections_cut())
sia.runner_up.partition
```

Notice why normalized margins matter: here the winning 2-link cut has raw
$\varphi \approx 0.1339$ (normalized $0.1339 / 2 \approx 0.0670$) while the
runner-up 4-link cut has raw $\varphi \approx 0.3755$ (normalized
$0.3755 / 4 \approx 0.0939$). Two partitions can be only $0.0269$ apart after
normalization while differing nearly threefold in raw $\varphi$.

If your transition probabilities come from an exact theoretical model, small
margins tell you how close the model sits to a discrete boundary; if they were
estimated from data, perturb the probabilities by their measurement
uncertainty to see whether the winning state or partition flips:

```{code-cell} python
rng = np.random.default_rng(0)
p_on = np.asarray(fig1a.tpm)

for _ in range(6):
    perturbed = np.clip(p_on + rng.normal(0, 0.01, p_on.shape), 0, 1)
    result = pyphi.analyze(pyphi.Substrate(perturbed), (0, 1, 1), compute="sia")
    specified = result.system_state
    print(
        "cause", specified.cause.state,
        "effect", specified.effect.state,
        "φₛ =", round(float(result.phi), 3),
    )
```

In the last two draws, a 1% perturbation flips the specified effect or cause
state and drops $\varphi_s$ to zero. To measure exact distances to selection
boundaries in parameter space, see {doc}`Explore substrate parameter landscapes <landscape>`.

(missing-margins)=
## Missing margins and when a cut counts as zero

`partition_margin` is `None` when only one partition existed or when the
partition search stopped early. For a fixed state, a valid cut has positive
capacity $K > 0$, so its clamped normalized loss $\max(0, L) / K$ is zero
precisely when its signed loss $L \le 0$. Under both IIT 4.0 presets,
`shortcircuit_sia=True` (the default) stops as soon as it finds a cut with
zero clamped loss; a positive loss, however small, can never stop the search
or tie zero.

Set `shortcircuit_sia=False` when you need the complete partition sweep, the
signed loss of the full-search winner, or the partition margin at $\varphi_s = 0$.
Pass the formalism preset into `config.override` rather than passing
`formalism=` to `analyze` (because `formalism=` reapplies the preset's
defaults, including `shortcircuit_sia=True`):

```{code-cell} python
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
    tiny_sub = pyphi.Substrate(tpm)
    for stop in (True, False):
        with pyphi.config.override(shortcircuit_sia=stop):
            res = pyphi.analyze(tiny_sub, (0, 0, 0), compute="sia")
            print("shortcircuit=", stop, " φₛ=", float(res.phi), " margin=", res.partition_margin)
```

The same option stops mechanism partition sweeps at zero. Separately,
`shortcircuit_distinctions=True` (the default) skips searching the other
direction of a distinction when one direction is already reducible
(`OTHER_DIRECTION_REDUCIBLE`). The heuristic search `mip_search="UPPER_BOUND"`
leaves system `partition_margin` and `purview_margin` unset.

Under IIT 4.0, purview eligibility uses the **effective connectivity** implied
by the TPM (intersected with any cuts or restrictions in `cm`), so passing
`cm=None` versus the true connectivity matrix gives identical purviews,
identical `purview_margin`, and identical $\Phi$ (even at $\varphi_s = 0$).
Purviews that are effectively connected yet proven reducible in every state by
the transition probabilities (such as averaged-out XOR inputs) are skipped
before partition evaluation, still count as zero rivals for exact
`purview_margin`, and report `TPM_REDUCIBLE` when none remain; use
`System.find_mip` to inspect a specific pair directly.

A result with $\varphi=0$ reports one minimum partition and lists no
other as tied, even after a full sweep. One partition that makes no
difference already shows that the system or mechanism is reducible, and
there can be hundreds of millions of others. When $\varphi>0$, the result
lists every partition that is still tied after the last rule.

## How PyPhi compares scores and handles storage noise

For states, purviews, $\Phi$, and overlapping systems, PyPhi compares positive
values up to `config.numerics.precision` decimal places (13 by default) while
never letting zero tie a positive value.

For fixed-state IIT 4.0 partitions, PyPhi refines close candidates from the
stored probability cells using rational arithmetic and enclosed logarithms,
keeps exact zero strictly separate from every nonzero loss, and treats nonzero
same-sign partition scores (including `SIGNED_NORMALIZED_PHI`) within a fixed
storage-noise band of
$\max\bigl(10^{-14}|m|,\; \min(5\times 10^{-16}\,s,\; 10^{-6}|m|)\bigr)$
of the minimum $m$ (where $s$ is the selectivity) as tied — independent of
`precision`. As a result, binary64 representation noise in decimal
probabilities (such as `0.3` versus `1 - 0.7`, equal ratios like
$0.2 \times 0.8 = 0.4 \times 0.4$, or weak couplings $0.5 \pm c$) does not
split symmetric cuts, and `partition_margin` reports `0.0` whenever another
cut ties within that band:

```{code-cell} python
copy_tpm = np.array([[0.3, 0.3], [0.3, 0.7], [0.7, 0.3], [0.7, 0.7]])
copy_sia = pyphi.analyze(pyphi.Substrate(copy_tpm), (1, 0), compute="sia")
(
    round(float(copy_sia.phi), 6),
    copy_sia.partition.num_connections_cut(),
    copy_sia.partition_margin,
    copy_sia.tied_selections,
)
```

IIT 3.0 retains `config.numerics.precision` tolerance for partition comparisons
(including EMD).

## Inspecting Composition ties and search budgets

When multiple congruent mechanism readings tie, PyPhi maximizes $\Phi$ jointly
across all distinctions and records how the choice was made on
`ces.distinctions.resolution_method`:

| `resolution_method` | Meaning |
| --- | --- |
| `"unique"` | Only one congruent combination existed, or the structure is empty. |
| `"equivalent"` | Grouping readings with identical relation contributions left one combination. |
| `"exhaustive"` | Every remaining combination (up to 4,096) was scored directly. |
| `"exact"` | Above 4,096, the bounded branch-and-bound solver certified the maximum without scoring every combination. |
| `"greedy"` | Best-effort greedy fallback (requires `allow_greedy_composition=True`); $\Phi$ may be suboptimal. |
| `None` | Not recorded (for example, in a legacy file). |

Note that `resolution_method` reports *how* the solver ran, whereas
`ces.reading_status` reports *whether* the maximizing readings are unique
(`"unique"`, `"tied"`, `"indeterminate"`, `"unknown"`, or `"uncertified"`).
For example, `"equivalent"` or `"exact"` can still have multiple maximizing
readings (`"tied"` or `"indeterminate"`).

`ces.distinctions.composition` holds the evidence: each entry of `options`
groups a mechanism's congruent readings by equal contribution to $\Phi$, each
row of `maximizers` selects one group index per mechanism jointly, `selected`
is the displayed row, and `distinct_witness` (when present) witnesses a
structurally different maximizer:

```{code-cell} python
off = np.array([[12, 12], [2, 2], [1, 6], [11, 6]]) / 16
with pyphi.config.override(**pyphi.iit4_2023, parallel=False):
    ces = pyphi.Substrate(1 - off).ces((0, 0))

ev = ces.distinctions.composition
print("status:", ces.reading_status, " selected:", ev.selected, " maximizers:", ev.maximizers)
for opt in ev.options:
    for group_idx, group in enumerate(opt.groups):
        for (cause, cause_state), (effect, effect_state) in group:
            print(
                f"mechanism {opt.mechanism} group {group_idx}:",
                "cause", cause, cause_state, "effect", effect, effect_state,
            )
```

If the bounded exact solver exhausts its budget without certifying a maximum,
PyPhi raises `pyphi.exceptions.UnresolvedCompositionError` (carrying a
feasible representative on `.distinctions` with `status == "uncertified"`).
For exploratory work, pass `allow_greedy_composition=True` via
`config.override`; system-state escalation and complex exclusion still refuse
to decide on an uncertified score. Check `composition.search_nodes`,
`composition.search_work`, and `composition.gap_upper_bound` to inspect solver
effort and any remaining gap bound.

## Configuring tie-resolution strategies

Four options under `pyphi.config.formalism.iit` govern tie-breaking cascades
(each takes one strategy name or an ordered sequence applied left to right):

| Option | Resolves ties between | Selects | IIT 4.0 default |
| --- | --- | --- | --- |
| `state_tie_resolution` | Candidate states of a mechanism | maximum | `"PHI"` |
| `purview_tie_resolution` | Purviews of a mechanism | maximum | `"PHI"` |
| `mip_tie_resolution` | Partitions of a mechanism | minimum | `("NORMALIZED_PHI", "NEGATIVE_PHI")` |
| `sia_tie_resolution` | Partitions of a system | minimum | `("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")` |

System-state ties always follow the S1 postulate ladder described in
{doc}`../theory/ties`, and within a cause–effect structure mechanism ties
always escalate to joint $\Phi$.

For standalone mechanism queries, you can override `purview_tie_resolution` to
prefer larger or smaller purviews:

```{code-cell} python
system = pyphi.examples.basic_system()
with pyphi.config.override(purview_tie_resolution=["PHI", "PURVIEW_SIZE"]):
    large = system.mie(("C",)).purview
with pyphi.config.override(purview_tie_resolution=["PHI", "NEGATIVE_PURVIEW_SIZE"]):
    small = system.mie(("C",)).purview
large, small
```

(list-tied-partitions)=
The final strategy in `sia_tie_resolution`, `PARTITION_LEX`, chooses one
canonical partition in the system's canonical frame (independent of how units
are numbered, up to exact automorphisms of the system and specified states).
Because it selects a single partition, `sia.ties` lists only tied system
states. Omit `PARTITION_LEX` to inspect every partition that tied on the
numeric criteria:

```{code-cell} python
criteria = ["NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI"]
with pyphi.config.override(sia_tie_resolution=criteria):
    all_tied_cuts = pyphi.analyze(grid, (0, 0, 0), compute="sia")

len(all_tied_cuts.ties)
```

All registered strategy keys:

| Name | Comparison key |
| --- | --- |
| `PHI` | raw $\varphi$ |
| `NEGATIVE_PHI` | raw $\varphi$ with sign reversed |
| `NORMALIZED_PHI` | $\varphi$ divided by cut capacity |
| `NEGATIVE_NORMALIZED_PHI` | normalized $\varphi$ with sign reversed |
| `SIGNED_NORMALIZED_PHI` | normalized $\varphi$ before clamping negatives to zero |
| `PURVIEW_SIZE` | number of units in the purview |
| `NEGATIVE_PURVIEW_SIZE` | purview size with sign reversed |
| `PARTITION_LEX` | canonicalized cut matrix in the system's canonical frame |
| `NONE` | leave ties unresolved (do not use alone as the only criterion) |

Presets for {doc}`earlier versions of IIT <earlier-versions>` pin these options
to match their papers (for example, `pyphi.iit3` sets
`purview_tie_resolution=("PHI", "PURVIEW_SIZE")` and
`sia_tie_resolution=("PHI", "PARTITION_LEX")`). See {doc}`configure` and the
{doc}`configuration reference </reference/configuration>` for details.
