Starting from the stored directional factor likelihoods, preserve cause
selectivity and per-unit log-probability cut ratios in the sparse
`mip_search="UPPER_BOUND"` evaluator (`pyphi.formalism.iit4._upper_bound_mip`)
when positive joint likelihoods or cut averages would underflow float64,
sharing the same per-unit log ratios across the heuristic sparse search and
reported scores.
