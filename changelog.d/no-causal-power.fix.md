A system that specifies no cause or no effect has φₛ = 0. Under the version of 2023,
PyPhi sometimes went on to compare partitions there and reported a positive φₛ. With the
default settings this happened if probabilities that are equal, such as 0.3 · 0.25 and
0.75 · 0.1, were rounded differently. With `shortcircuit_sia=False`, it could happen in any
such system. `landscape_section`, `perturb` and `optimize` use this setting for some
quantities, so their values can change where the intrinsic information is exactly 0. And for
systems with more than 2²⁴ states, `mip_search="UPPER_BOUND"` no longer takes a very small
intrinsic information for 0.
