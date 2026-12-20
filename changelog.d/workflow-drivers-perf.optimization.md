Eliminated redundant work and memory allocations across experimental workflow drivers:

- Reused `maximal_complex` SIA and excluded-candidate results in `phi_posterior` (both per-draw evaluation and reference-complex margin screening), cutting unscreened and screened SIA evaluations by up to ~50% with bit-identical results.
- Eliminated the 3× `(1 - p_on, p_on)` stack allocation in binary `SubstratePosterior.edge_probability`, and streamed sequential `phi_posterior` draws lazily in `O(1)` substrate memory.
- Replaced per-step NumPy allocations in factored `dynamics.simulate` with a direct flat-buffer `O(N + E)` stepper (~3× faster, bit-identical to `joint_tpm`), replaced the 4-D array in `dynamics.mean_dynamics` with an `O(timesteps * n_units)` streaming accumulator with deterministic `parallel=`/`progress=` support via `SeedSequence`, and memoized state coercion plus `.take()` table gathering in `analyze_trajectory` (~6.8× faster on 50k-step trajectories).
- Added ASV benchmark coverage for all workflow drivers in `benchmarks/benchmarks/workflows.py`.
