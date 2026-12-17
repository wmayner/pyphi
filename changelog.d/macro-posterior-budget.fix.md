Overlapping background inputs could make a one-step macro transition
appear impossible after rounding. PyPhi now retries the calculation in
smaller groups and restores their relative weights before summing. If
the integer calculation still exceeds its budget, PyPhi raises
`IntractableCauseInversionError` and leaves reachability undecided.
