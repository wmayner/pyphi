Removed the option `cache_potential_purviews`. PyPhi no longer keeps the list of purviews
that each mechanism can have, because finding the purviews takes less time than looking
them up: actual causation takes about 7% less time, and other computations are at least as
fast as before. A configuration file that still contains the option can be loaded.
