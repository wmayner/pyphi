`are_substrates_isomorphic` recognizes copies of a network whose
probabilities differ only by floating-point error. It used to round the
probabilities first, so two on either side of a rounding boundary counted
as different, and a copy with its units in another order could be rejected
(22 of 60 random networks with 8 units). `substrate_automorphisms` and
`canonical_state` had the same problem. The order of units given by
`substrate_canonical_form` changes for some networks. PyPhi uses this order
to choose among tied states when nothing else decides, so a system with
φₛ = 0 can now report another of its tied states, and the Φ that follows
from it.
