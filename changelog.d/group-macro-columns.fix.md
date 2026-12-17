Macro transition probabilities now keep a power-of-two scale through
one-step grouping, input averaging and temporal background discounting.
This can preserve a representable transition even when individual terms
would round to zero. Small one-step tables also recompute subnormal
entries from the individual binary64 factors to avoid rounding a
constituent product twice. Building a dense temporal transition now takes work
proportional to the number of entries.
