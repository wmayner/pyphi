`substrate_canonical_form`, `are_substrates_isomorphic` and `canonical_state`
take about 2 ms instead of 65 ms for a network of six units, because they now
use the same search for networks of every size. The canonical order of some
small networks changes. PyPhi uses this order to choose among tied partitions,
and among tied states when nothing else decides, so in rare cases it reports
another partition with the same φ, or for a system with φₛ = 0 another of its
tied states, with the Φ that follows from it.
