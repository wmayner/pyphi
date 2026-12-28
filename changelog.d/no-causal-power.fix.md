A system that specifies no cause or no effect has φₛ = 0 also with
`shortcircuit_sia=False`. Under the version of 2023, PyPhi went on to compare
partitions there and could report a positive φₛ. `landscape_section`, `perturb` and
`optimize` use this setting for some quantities, so their values can change where the
intrinsic information is exactly 0. And for systems with more than 2²⁴ states,
`mip_search="UPPER_BOUND"` no longer takes a very small intrinsic information for 0.
