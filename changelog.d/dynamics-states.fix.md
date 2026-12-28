The functions in `pyphi.dynamics` now reject a state or a clamp with a unit or a
state that doesn't exist, in whatever form the transition probabilities are
given. With an array or a `FactoredTPM`, a state of -1 or 0.7 or a clamp such as
`{0: -1}` was accepted and gave wrong trajectories.
