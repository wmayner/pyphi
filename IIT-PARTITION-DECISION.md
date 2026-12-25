# When does a partition rule out irreducibility?

**Settled for both IIT 4.0 presets.** For a fixed specified state, a
single valid cut with zero clamped loss establishes reducibility. If every
cut has positive loss, the minimum is positive however small it is.
The same rule applies to a system and to a mechanism in a given direction
over a given purview. Other specified states are evaluated separately.

## Why the rule follows from the minimum

Let a cut have signed loss L, raw loss max(0, L) and capacity K. Every
valid cut has K > 0. Dividing by K preserves the distinction between zero
and a positive loss. A negative signed loss therefore rules out
irreducibility just as surely as an unchanged probability does.

Both presets minimize normalized loss. The preference for larger raw loss
applies only after a genuine tie. The system rule also compares signed
normalized losses among tied cuts. See [Albantakis et al. (2023), Eqs.
19–23 and 41–44](https://doi.org/10.1371/journal.pcbi.1011465). For the
2026 preset, the intrinsic-information requirement can further limit the
reported system value after the partition is chosen.

## What PyPhi records

With the default early stop the first disqualifying partition is sufficient
evidence. PyPhi reports that cut's signed loss, a clamped loss of zero and
no margin if the sweep was truncated. Set `shortcircuit_sia=False` to
resolve the full set of partitions. This can change the representative,
its signed loss and the surviving ties. The clamped minimum stays zero.

The exact search screens candidates with floating-point arithmetic.
Close comparisons use the stored conditional probabilities, recomputing
means and products as rational numbers. The sign follows directly from
the likelihood ratio. Weighted log comparisons use exact power identities
and higher-precision bounds where needed. An unresolved ordering raises
an arithmetic error. PyPhi also raises if a refined nonzero loss or gap
would round to zero on output. Information lost before the probabilities reached
PyPhi cannot be recovered. For large background contractions the stored
conditioned factors define the input to this comparison.

`precision` still governs other decisions, including comparisons among
positive state and purview candidates, and flags small margins for
sensitivity analysis. The optional `UPPER_BOUND` search remains a
heuristic. The interpretation of distinct structures that survive every
postulate remains a separate question for the IIT authors.

## Reproducible checks

| Example | Result with the default comparisons |
| --- | --- |
| CE1, a zero versus a positive two-link cut | The two-unit system has zero loss. Only B qualifies as a complex. |
| CE2, the [three-unit example](docs/howto/tie-breaking.md#when-a-cut-counts-as-zero) | Only A qualifies in all six orders at precision 13. |
| CE3, two small positive losses | Both label orders select φₛ ≈ 9.22587 × 10⁻¹⁴. |
| CE4, 16 sources and four targets | One zero witness suffices at precision 6. The full search represents 348,524,008 zero partitions lazily. |
| CE5, a weak three-unit cycle | All 22 cuts have positive loss. ABC qualifies with φₛ ≈ 8.68317 × 10⁻¹⁴. |

The [original dossier](docs/superpowers/specs/2026-12-22-mask-mip-lazy-ties-and-zero-semantics.md)
records the earlier behavior. The regression tests are in
[test_partition_scores.py](test/formalism/test_partition_scores.py) and
[test_lazy_ties.py](test/formalism/test_lazy_ties.py).
