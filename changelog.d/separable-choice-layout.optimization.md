Optimize batched row-bound gathers and cause-side detour checks in
`pyphi.formalism.iit4._separable_mip`: gather targets contiguously via
`np.take(costs.T, masks.T, axis=0).transpose(1, 2, 0)` and compute cause-side
same-block detours from the first-target minimizer (`alternatives.min(axis=0)`),
cutting the 70-case 10-unit guarded harness by ~13% (`48.3 s → 42.0 s`) with
bit-identical results.
