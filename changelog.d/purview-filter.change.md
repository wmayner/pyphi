Under IIT 4.0, a mechanism that the transition probabilities make reducible
over every candidate purview now reports an empty purview with the reason
`NullResultReason.TPM_REDUCIBLE`. Purviews skipped this way remain rivals
for the exact margin and are omitted from ties at φ = 0. To inspect both
directions when one has no candidates, set `shortcircuit_distinctions=False`.

In IIT 4.0, `mip_search="UPPER_BOUND"` now leaves `purview_margin` unset
even when purviews are evaluated in parallel or merged across shards.
