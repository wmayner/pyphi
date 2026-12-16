Consolidate IIT 4.0 cut-weight and subset-weight calculations across
`pyphi.formalism.iit4` (`_kernels`, `_system_mip`, `_system_dp`,
`_separable_mip`, and `_upper_bound_mip`) onto shared `np.bitwise_count` and
linear doubling helpers (`binary_source_weights`, `subset_weights`, and
`mixed_cut_weights`), removing cached `_bit_counts` lookup tables and Python
bit-count loops while preserving exact `math.fsum` summation order across
mixed alphabet sizes.
