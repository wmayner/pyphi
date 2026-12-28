`pyphi.phi_posterior(..., find_complexes=False)` gives φₛ of the system in each draw without
the search for the maximal complex, which takes most of the time. It replaces
`screen_margin`, and the attributes `screened`, `screen_margin`, `reference_complex` and
`reference_margins` are gone. `complex_samples` is `None` without the search.
