The functions in `pyphi.dynamics` treat every form of transition probabilities
except a `DataFrame` as the `Substrate` that it describes, so a seed gives the
same trajectory in each of these forms. For arrays of the probability that each
unit is ON, a seed gives another trajectory than before. The probabilities of a
unit's next states must add up to 1, and states given with a `FactoredTPM` are
read by its state labels. State-by-state arrays are accepted too. Long
simulations of a `Substrate` take up to 70% less time.
