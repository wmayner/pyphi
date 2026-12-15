Analytical `distinction_importance()` and `sum_phi_by_distinction()`
compute all contributions in one pass per sorted overlap group.
Concrete rankings share the strengths of the stored relations across all
members together, respecting degree filters. Both backends preserve
ties between symmetric contributions.
Rounding once after summing can change the last bit of a score and
the order of closely ranked distinctions.
