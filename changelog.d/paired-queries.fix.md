`pyphi.formalism.phi` and `phi_max` now reuse iterator inputs for both the
cause and effect calculations. Previously the first calculation could exhaust
the mechanism, purview or explicit partitions and silently return zero. A
mechanism and purview can also share an iterator in a mechanism MIP search.
