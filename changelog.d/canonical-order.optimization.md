`substrate_canonical_form`, `are_substrates_isomorphic` and `canonical_state`
take about 2 ms instead of 65 ms for a network of six units, because they now
use the same search for networks of every size. Networks of up to six units
get another canonical order than before. PyPhi uses this order to choose
among tied partitions, and among tied states when nothing else decides, so it
can report another partition with the same φ, and for a system with φₛ = 0
another of its tied states, with the Φ that follows from it.
