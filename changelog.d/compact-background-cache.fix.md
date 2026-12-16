Compact cause repertoires now follow the active background convention
when switching conventions on a partitioned system and when passing
`external_indices=()` for a proper subset. Previously, switching could
reuse the old factors, and the empty override could make the calculation
use uniform averaging instead of causal marginalization.
