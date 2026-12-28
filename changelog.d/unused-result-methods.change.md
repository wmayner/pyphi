Removed methods of results that PyPhi did not use: `damaged_by_cut()` of causes and
effects, `mechanism_multiplicities()` and `state_multiplicities()` of `Distinctions`, and
`is_congruent()` and `both_purview_unit_sets` of a distinction. To find out what a
partition cuts, use its methods `splits_mechanism()` and `cuts_connections()`. To find
the distinctions that agree with the state that the system specifies, use
`Distinctions.resolve_congruence()`, which also considers causes and effects that tie.
