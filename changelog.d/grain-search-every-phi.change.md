A grain search now computes the φₛ of every candidate system. Before, it computed an
upper bound first, and left φₛ out where the bound was below the φₛ of an overlapping
complex. This took about as long as it saved, and longer if there were many candidates:
a search among 15,171 systems now takes 51 seconds instead of 68 on one core, and 21
instead of 46 with three workers. The complexes, their margins and the ties are the same.

The `phi` of the `records` of a search, and of the `excluded` candidates of a complex, is
now always a number, and no `excluded` candidate has φₛ = 0. The argument `prune` of the
functions of `pyphi.macro` is gone. So are the attribute `ii_ceiling` of
`EvaluationRecord` and `ExcludedCandidate`, the argument `num_gated` of `judge_candidate`,
and the row "Ruled out by a bound on φ_s" on the cards. In `pyphi.condensation`, every
`Candidate` must have its φₛ, and `Candidate.ceiling` and the argument `evaluate` are gone.
