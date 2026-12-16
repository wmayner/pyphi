Fix cause-side tie handling and rival lower bounds in
`pyphi.formalism.iit4._separable_mip`: replace `np.argsort`-based detour
selection with explicit exclusion of the shared slot so tied reduced costs with
different cut weights cannot repeat the forbidden all-same-block cause
assignment and prune the true winning purview, mask non-empty cause blocks when
`n_targets == 1`, and compute `_next_step_hint` rival bounds over all remaining
receiver/block detours.
