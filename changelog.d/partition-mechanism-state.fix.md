When `System.partitioned_repertoire` receives a `mechanism_state` for a
composite measure or an effect distribution, each part now uses just its own
entries. Supply one position per unit in `partition.mechanism` order.
Negative, out-of-range, and wrong-length overrides now raise `ValueError`.
