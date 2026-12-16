Factor `subset_minima` into `pyphi.formalism.iit4._kernels` and use it in
`_separable_mip.Search` (`n_sources >= 8`) to compute scale-padded per-block
lower bounds across all source partitions, refining only partitions whose block
relaxation admits a nonpositive reduced cost (cutting strict 10×10 full
Dinkelbach steps from 78.48 ms to 7.43 ms on cause and 47.19 ms to 7.12 ms on
effect while preserving exact row bounds on all competitive partitions).
