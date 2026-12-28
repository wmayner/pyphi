`estimate_analysis` counts the purviews of sparse networks much faster: a ring of
8 units takes 13 ms instead of 390 ms. Systems of up to about 12 units are now
counted exactly. Before, counting stopped at 10 units and covered only the
mechanisms of one unit. For larger sparse networks, `estimate_analysis` counts for a
few seconds, until it reaches `limit`, and returns what it counted until then.
