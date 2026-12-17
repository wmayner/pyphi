Intermediate rounding could make a rare macro state appear reachable
or hide a reachable one, even when all microscopic transition probabilities
were normal numbers. PyPhi now rechecks small probabilities across
successive updates, ignores irrelevant output bits and includes the
first normal exponent in its check. If the temporal calculation exceeds
the integer budget, PyPhi raises `IntractableMacroTransitionError` and
leaves reachability undecided.
