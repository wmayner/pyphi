Improved initial Dinkelbach ratio seeding in the exact IIT 4.0 system MIP DP
solver (`pyphi.formalism.iit4._system_dp`) by evaluating both one-way
bipartition orientations (`A → B` and `B → A`) alongside two-way bipartitions
in a single reused buffer, accelerating convergence on asymmetric and dense
systems with identical exact results and zero additional peak memory.
