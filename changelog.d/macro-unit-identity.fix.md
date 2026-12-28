The grain search no longer misses a complex because it counted the same
system twice. This could happen with `apportionment="ENUMERATE"`, when
background units made no difference, and with `max_depth` and
`max_update_grain` of at least 2, when a macro unit could be built in two
ways. The two copies tied, so neither was a complex, and the units went to
systems with a lower φₛ. Macro units are now the same if they have the same
micro units, micro grain and mapping from micro states. Systems are the
same if they also have the same TPMs, and the one with the fewest
apportioned background units is kept. Results with the default bounds do
not change.
