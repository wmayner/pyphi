`estimate_substrate`, `sweep`, `Campaign.sweep` and `Campaign.ces` raise a
`WorkLimitExceeded` at once if a request would fill the memory. An estimate takes up to
22 binary units. For more, the error also says that each column of the data is a unit,
because a recording with the units in its rows looks like one of very many units. A
sweep takes up to 10 million combinations. `states="all"` with 30 units used to list all
states until no memory was left.
