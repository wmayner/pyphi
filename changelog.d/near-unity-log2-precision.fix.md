Improved floating-point accuracy of near-unity `log2(p / q)` calculations in
`pyphi.measures.distribution` (`_scalar_log2_ratio` and
`pointwise_mutual_information_vector`) and across IIT 4.0 and actual-causation
kernels by using Sterbenz-exact `log1p((p - q) / q) / ln(2)` for ratios in
`(0.5, 2.0)`. This eliminates catastrophic cancellation near `p ≈ q` (where
`log2(p / q)` could lose hundreds to thousands of ULPs or collapse to zero).
