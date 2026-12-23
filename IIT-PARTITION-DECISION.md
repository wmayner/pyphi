# When does a partition rule out irreducibility?

**Open decision for the IIT authors.** For a fixed specified state, if any
partition has zero loss, can another partition with positive loss establish
irreducibility? Should the same answer hold when the smallest loss is
strictly positive but within numerical tolerance of zero?

PyPhi currently uses **A** below for both IIT 4.0 presets. The decision
concerns a single system cause–effect state or a single mechanism, purview,
direction and specified state. Other candidate states are evaluated separately.

## Why the answer changes a scientific result

Consider three units ABC in state 000 under `iit4_2026` at precision 13.
The tolerance τ is 10⁻¹³. All 22 system partitions have strictly positive
loss. The smallest raw loss is 8.68317 × 10⁻¹⁴.

| Search in PyPhi | Reported φₛ | Complexes |
| --- | ---: | --- |
| Stop at the first raw loss within tolerance | 8.68317 × 10⁻¹⁴ | None |
| Compare all partitions | 2.60495 × 10⁻¹³ | ABC |

Both cuts sever two connections. Their normalized losses differ by
8.68317 × 10⁻¹⁴, so they tie at this precision. The full search then
prefers the larger raw loss. At precision 14, both searches select the
smaller loss and ABC qualifies in both. A rule covering only literal
zeros leaves the disagreement at precision 13 unresolved.

> To reproduce this case, arrange A → B → C → A in a cycle. Each unit's
> probability of turning on is ¼ if its predecessor is off and ¾ if both
> neighbors are on. If only the predecessor is on, use ¼ + δ, where δ
> is 4 × 2⁻⁴³ for predecessor A and 12 × 2⁻⁴³ for predecessor B or C.

## Which rule should govern eligibility?

Here **raw loss** means φ after clamping negative values to zero and before
normalization. A literal zero therefore includes a negative `signed_phi`
that was clamped to zero. In a binary system, normalized loss is raw loss
divided by the number of severed connections. The comparison with zero
uses τ = 10⁻ᵖ at precision `p`.

In exact arithmetic, dividing a positive loss by a finite positive cut
weight always leaves it above zero. The question is whether to preserve
that ordering when two normalized values tie at the chosen precision.

| Choice | Rule for a fixed specified state | Consequence |
| --- | --- | --- |
| **A. Current rule** | Minimize normalized loss within tolerance. Among surviving ties, prefer larger raw loss. Systems also compare signed normalized loss before raw loss. | A positive loss can win even when a cut loses exactly zero. Stopping early can change eligibility. |
| **B. Literal zero** | Any cut with raw loss exactly zero rules out irreducibility. Otherwise use the current comparisons. | The ABC disagreement persists. Stopping at a small positive loss can also hide a later exact zero. |
| **C. Zero within tolerance** | Any cut with raw loss at or below τ rules out irreducibility. Otherwise use the current comparisons. | Early stopping and full search agree on eligibility for this fixed state. A state can be ineligible even when every cut has positive loss. |

With `shortcircuit_sia=True`, PyPhi currently stops at the first raw loss
at or below τ, then compares **all cuts seen so far**. Even the stopping cut
can lose. In a two-unit example, a cut losing exactly zero competes with a
cut losing 1.62086 × 10⁻¹³ over two connections. The latter wins with
stopping both on and off. At the mechanism level, a 16-source, four-target
example at precision 6 has 348,524,008 exact-zero partitions, yet the full
comparison favors a positive loss.

## Answers needed

1. **Systems and mechanisms.** Which rule should apply to system partitions
   (`sia_tie_resolution`) and which to mechanism partitions
   (`mip_tie_resolution`)? If the rules differ, what justifies the difference?
2. **Reported evidence.** When a state is ineligible, which partition should
   represent it? Should PyPhi report its actual clamped and signed losses,
   including a small positive value under C, or display zero separately
   from the measured loss?
3. **Early stopping.** Must stopping preserve eligibility alone, or also the
   selected partition, its signed value and every tied alternative? Is the
   first disqualifying cut sufficient evidence?

A decision about eligibility alone does not determine the reported
partition or its value. It also leaves the separate question of specificity
among tied, irreducible structures open.

The [counterexample dossier](docs/superpowers/specs/2026-12-22-mask-mip-lazy-ties-and-zero-semantics.md)
gives the transition probabilities and results in Part II. The examples
above are CE5, CE1 and CE4 respectively. CE3 shows how even a full search
can depend on unit order. The [executable example for CE2](docs/howto/tie-breaking.md#when-a-cut-counts-as-zero)
shows how this affects distinctions and relations.
