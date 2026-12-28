PyPhi refuses to list more than 10 million relations at once, instead of filling the memory
of the computer. Five units can have two billion. This applies to `relations.materialize()`
without `max_degree` or `min_phi`, and to `relation_computation="CONCRETE"`. The error, a
`WorkLimitExceeded`, says how many relations there are and what to do instead. The number
of relations, Σφᵣ, Φ and other totals don't need a list.
