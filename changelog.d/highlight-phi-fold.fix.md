`highlight_phi_fold` and `PhiFold.plot` draw everything once: the Φ-fold in color and the rest in
gray. Relations of the Φ-fold were missing if they were not among the strongest of the whole
structure. They now come first when `max_relations` limits their number. The function also
accepts the result of `CauseEffectStructure.induce` by itself, and raises an error if the Φ-fold
is from another structure.
