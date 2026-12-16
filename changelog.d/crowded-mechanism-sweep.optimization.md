Add a bounded repeated-score replay (`pyphi.formalism.iit4._mechanism_sweep`)
for crowded exact binary mechanism-MIP overflows (`TooManyPartitions`) in
direct calls outside the tabulated partition limit under the default
`("NORMALIZED_PHI", "NEGATIVE_PHI")` tie-resolution keys. The replay supports
up to 6 units per side, 8,192 distinct probability products, and 4,096 final
ties (falling back to the general search on subnormal products, deferred MICE
overflows, or exceeded limits) while preserving exact scores, short-circuit
stopping, tie sets, and margins.
