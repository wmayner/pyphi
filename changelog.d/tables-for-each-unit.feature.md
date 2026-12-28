`Substrate.from_factors` takes one small table for each unit, over that unit's own inputs,
so a network can have hundreds of units. IIT 4.0 can analyze small systems in such a
network exactly. IIT 3.0 and the methods that return repertoires work with at most 63
units. If you give a network as one table over all units instead, PyPhi leaves out the
inputs that make no difference to a unit, so both forms take the same time and give the
same numbers to the last digit. In the tables of `system.cause_marginal` and
`system.effect_marginal`, such an input now has an axis of length 1.
