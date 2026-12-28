Removed `Distinctions.purview_inclusion()` and `purview_inclusion_of_intersection()`,
which listed every set of units within the purviews of the distinctions. To find the
distinctions that specify a unit in a given state, test `unit in d.purview_union` for
each distinction `d`.
