`Substrate.complexes`, `all_sias` and `irreducible_sias` raise a
`StateUnreachableError` for a state that nothing leads to, like `pyphi.analyze` and
`maximal_complex`. The grain search (`analyze(..., grains=...)` and the functions of
`pyphi.macro`) does the same, unless the search includes units with several updates.
They used to return an empty result, which looked as if no system were irreducible.
