Added `pre_specificity_phi` on `SystemIrreducibilityAnalysis` (and
`NullSystemIrreducibilityAnalysis`) to preserve the common positive φₛ shared
by conflicting tied specified states when `NullResultReason.NONUNIQUE_SYSTEM_STATE`
nullifies `phi` to `0.0`. Surfaced it in `sia.explain()`, result cards,
`to_pandas()`, `relabel_sia()`, serialization, and MCP result summaries.
