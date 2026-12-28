A `CESScope` is now the only way to limit the mechanisms and purviews of a structure. The
options `mechanisms`, `purviews`, `cause_purviews`, `effect_purviews`, `directions` and
`only_positive_phi`, which functions in `pyphi.formalism` accepted as well, are gone.
`System.distinction()` still takes the purviews to consider. In `pyphi.scope`,
`enumerate_scoped_mechanisms_from_cm` and the argument `only_positive_phi` are gone.
