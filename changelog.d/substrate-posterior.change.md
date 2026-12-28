`pyphi.estimate_substrate` no longer has the argument `model`, whose only value was
`"counts"`. A `SubstratePosterior` is constructed from `alpha`, with one array for each
unit, and no longer from `alpha_on` and `alpha_off`; both can still be read. For binary
units, a seed now gives other draws than before, from the same distribution.
