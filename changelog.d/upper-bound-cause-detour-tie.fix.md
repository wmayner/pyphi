Fix cause-side tie handling in `mip_search="UPPER_BOUND"` mechanism MIP search
(`pyphi.formalism.iit4._upper_bound_mip`) by sharing
`pyphi.formalism.iit4._separable_mip.optimal_slots` across `_optimal_slots_at_ratio`
and `_two_block_mechanism_phase`. Prevents tied reduced costs with unequal cut
weights from repeating a forbidden all-same-block cause assignment, which
previously could return an illegal cause partition (`n=5`) or understate the
true minimum below `EXACT` (`n=9`) under both IIT 4.0 presets.
