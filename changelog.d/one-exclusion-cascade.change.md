`pyphi.condensation.exclusion_cascade` now follows the configured version of
IIT, and can compute the φₛ of a candidate when it needs it. It replaces
`iit3_exclusion_cascade` and `gated_exclusion_cascade`, and
`resolve_ties.resolve_iit3_complex_tie`. The new `find_complexes` also returns
what each complex excludes, and replaces `exclusion_records`. The `ties` of an
outcome were called `failed_cliques`. The `records` of a grain search, and the
`excluded` candidates of a complex, are now in the order in which the search
considered them, whether or not their φₛ was computed. A candidate whose upper
bound is 0 has φₛ = 0 there instead of no value.
