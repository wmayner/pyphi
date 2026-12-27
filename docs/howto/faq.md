# FAQ and troubleshooting

## Why is φₛ zero?

Start with `analysis.sia.explain()` and `analysis.sia.reasons`.

- **Reducibility.** A partition leaves the relevant cause or effect
  probability unchanged or increases it, so the loss on that side is zero.
- **Intrinsic information.** Under IIT 4.0 (2026), a deterministic system
  has only one future from its current state. Effect differentiation is
  zero even if it has several possible pasts. In the three-XOR network,
  both `000` and `111` lead to `000`. See {doc}`../theory/intrinsic-information`.
- **Specificity.** If intrinsically distinct structures still tie after
  comparing system states, `NONUNIQUE_SYSTEM_STATE` can accompany a
  positive `pre_specificity_phi`. See {ref}`specificity-zero`.

## My numbers differ from a paper, or from PyPhi 1.x

Check which version of IIT the paper used. Values published with the IIT 4.0
paper in 2023 need `formalism="IIT_4_0_2023"`; 1.x values need
`formalism="IIT_3_0"` (1.x's Φ is `analysis.phi` under that version, not
`analysis.big_phi`). {doc}`earlier-versions` describes what each version
computes, and {doc}`../migration/migration-2.0` covers 1.x. If the version
matches, use `pyphi.numerics.eq` for comparisons at the configured
precision within PyPhi 2.0. When checking stored 1.x results, allow about
`1e-5` on the published examples. Some differ by more than the IIT 3.0
preset's six-decimal tolerance.

## `StateUnreachableForwardsError`

The state you asked about cannot be produced by the substrate's own
dynamics: no current state leads to it. IIT evaluates a system in a state
it could have reached, so PyPhi refuses rather than assigning a structure
that rests on an impossible past. Deterministic toy networks hit this
often: in the three-XOR network every reachable state has even parity.
Choose a reachable state (`pyphi.sweep(substrate, states="all").skipped`
lists the unreachable ones) or check the matrix's row order
({doc}`build-substrate`).

## `ConditionallyDependentError`

The matrix says two units' next states depend on each other at the same
time step, which a substrate of conditionally independent units cannot
express; it signals a hidden common cause. Add the shared variable as a
unit, or rebuild the matrix from each unit's own input–output function.
{doc}`../theory/conditional-independence`.

## The estimate says `capped=True`

The counting walk stopped at its budget; the counts are lower bounds. Raise
`limit` for an exact count, or read the counts as "at least this much" and
reduce the work: {doc}`estimate-cost`.

## The analysis is taking hours

It is probably past the exact practical ceiling: about 18 units for exact
$\varphi_s$ and 7–9 units for the full Φ-structure (higher when sparse, lower
when densely connected). Stop it, count the work with `pyphi.estimate_analysis`,
and reduce it ({doc}`estimate-cost`). Past the exact ceilings, opt into
`mip_search="UPPER_BOUND"` and `CESScope` ({doc}`large-systems`). PyPhi has no
in-process checkpointing; a killed run loses its progress, so for long sweeps
turn on the disk result cache ({doc}`cache`) or shard across a cluster with
{doc}`campaigns`.

## The result says "effectively tied"

The selection margin is within the recorded precision of zero. A small
positive margin can flag a sensitive choice even when exact partition
scores distinguish the candidates. Check the relevant margin and the tie
evidence separately. See {doc}`tie-breaking`.

## Two calls with the same inputs gave different results

Something in the configuration changed between them: an `override` block
still open, a `pyphi_config.yml` in one working directory and not the
other, or a preset applied in one session. `print(pyphi.config)` shows the
active settings. {doc}`configure`.

## Where is the API reference?

Under {doc}`Reference </reference/index>` on the built site (generated from the docstrings), and in the
interpreter with `help()`.
