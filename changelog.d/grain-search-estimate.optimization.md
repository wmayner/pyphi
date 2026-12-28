`SearchBounds.estimate()` and `pyphi.macro.estimate_search` now count the
candidate systems with formulas instead of listing them. An estimate for 10
units takes a few milliseconds instead of three minutes, and much larger
networks can be estimated too. The counts are therefore always complete, and
the argument `limit` and the attribute `truncated` are gone. So are
`SearchEstimate.assemblies_upper_bound`, which was the same number as
`distinct_systems_upper_bound`, and `construction_keys_upper_bound`, which
counted tables that a search no longer computes.
