A grain search now computes the φₛ of every candidate system. Before, it computed an
upper bound first, and left φₛ out where the bound was below the φₛ of an overlapping
complex. The complexes, their margins and the ties are the same.

In most networks that we tried, a search takes about as long as before: from 5% less to
14% more with seven or eight units, and up to a fifth more in smaller networks, where it
takes less than a second. The largest differences were in two networks of eight units. A
search among 15,171 systems takes 51 seconds instead of 68 on one core, and 21 instead of
46 with three workers. One among 6,560 systems takes 28 seconds instead of 25 on one core,
and as long as before with four workers.

The `phi` of the `records` of a search, and of the `excluded` candidates of a complex, is
now always a number, and no `excluded` candidate has φₛ = 0. The argument `prune` of the
functions of `pyphi.macro` is gone. So are the attributes `gated` and `ii_ceiling` of
`EvaluationRecord` and `ExcludedCandidate`, the argument `num_gated` of `judge_candidate`,
and the row "Gated" on the cards.
