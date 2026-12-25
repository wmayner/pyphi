# Modeling, matching, macro grains, and research workflows

The MCP tools handle interactive exploration of individual substrates and
analyses (`analyze`, `explain`, `diff_results`, `inspect`, `plot`, and the
campaign tools). For larger modeling pipelines, statistical estimation, grain
search, matching, or multi-run studies, drive these PyPhi 2.0 modules directly
in a reproducible Python script (see `get_iit_reference("reproducible-work")`).

## Building architectures and sparse substrates

- **`pyphi.Substrate.from_factors(factors, parents, *, alphabet=None, unit_labels=None)`** —
  Construct a sparse `FactoredTPM` directly from per-unit conditional tables
  without allocating a dense 2^N TPM (reaches 100–200+ sparse units). Exposed
  in MCP as `build_sparse_substrate`.
- **`pyphi.substrate_generator.build_substrate(unit_functions, weights, unit_labels=None, **params)`** —
  Build a substrate from a square weight matrix and named mechanisms in
  `UNIT_FUNCTIONS` (`"ising"`, `"sigmoid"`, `"majority"`, `"or"`, `"and"`,
  `"xor"`, `"parity"`, `"naka_rushton"`, `"gaussian"`, `"and_gate"`,
  `"or_gate"`, etc.). Sparse weight matrices with local built-in functions
  automatically build a compact `FactoredTPM`. Exposed in MCP as
  `generate_substrate`.
- **`pyphi.substrate_generator.create_substrate(unit_params, unit_labels=None)`** —
  Per-unit declarative specs with `mechanism`, `inputs`, `params`, or
  `composite` sub-mechanisms (the `substrate_modeler` convention).

## Symmetries, timescales, and graph views

- **`pyphi.automorphism`** — `substrate_automorphisms(substrate)` finds exact
  unit permutations preserving the TPM (useful for diagnosing symmetry-induced
  ties); `are_substrates_isomorphic`, `are_structures_isomorphic`, and
  `canonical_state` test equivalence modulo relabeling.
- **`pyphi.timescale.run_tpm(tpm, time_scale)`** — Compose a TPM over
  `time_scale` micro steps.
- **`pyphi.graph`** and **`substrate.to_networkx()`** — Inspect causal
  connectivity and dynamic Bayesian network (DBN) graph representations.

## Explaining and comparing results

Every core result object (`Analysis`, `SystemIrreducibilityAnalysis`,
`CauseEffectStructure`, `Distinction`, `MICE`, `ComplexesResult`) supports:

- **`result.explain()`** — Returns a typed `Explanation` with `findings`
  (winning partition, runner-up and gap, binding direction, intrinsic-information
  requirement binding, ties, null reasons). Exposed in MCP as `explain`.
- **`a.diff(b)`** — Returns a typed `ResultDiff` comparing Δφₛ, ΔΦ, genuine
  MIP changes (ignoring tie reshuffles), gained/lost/changed distinctions and
  relations, and `config_diff`, with `.to_pandas()` and `.plot()`. Exposed in
  MCP as `diff_results` and `plot(diff_ref, kind="diff")`.

## Complexes and macro grain search

- **Micro complexes**: `substrate.complexes(state)` and
  `substrate.maximal_complex(state)` run recursive exclusion over micro
  candidate systems.
- **Macro units and grain search** (`pyphi.macro`): define coarse-grained or
  blackboxed units with `MacroUnit(constituents, update_grain, mapping)` using
  `coarse_grain` / `blackbox`, evaluate a single macro system with
  `MacroSystem.from_micro(substrate, macro_units, history)`, or search across
  spatial/temporal grains with `pyphi.analyze(substrate, state_or_history, grains=SearchBounds(...))`.
  A `PyPhiWarning` counts unreachable candidates omitted from the search by
  their longest micro grain. A gated candidate remains in `records` with an
  upper bound and `phi=None`.
  Macro grain definitions live on `.macro_units` (`MacroSystem.macro_units`,
  `Complex.macro_units`, `ExcludedCandidate.macro_units`); `System.units`
  always holds the `UnitState` objects of the system.

## Matching and perceptual systems

`pyphi.matching` implements intrinsic meaning, perception, and matching
(Mayner, Juel & Tononi 2024):

- Wrap a substrate and stimulus interface in `PerceptualSystem`.
- Build stimulus distributions with `point`, `mixture`, `noise`, `sample`,
  `segment`, and `superpose`.
- Compute triggered `Perception`, `Differentiation`, and `matching` /
  `exact_matching` (with `.plot()` Plotly renderers and `pyphi.save`/`load`
  serialization).

## Research workflow drivers

All workflow drivers accept `parallel=True` (automatically disabling nested
parallelism inside workers) and return result objects with `.to_pandas()`,
`.plot()`, and `pyphi.save` / `pyphi.load` support:

- **`pyphi.estimate`** — `estimate_substrate` (Dirichlet posterior TPM estimation
  with `CoverageReport` and `SubstratePosterior`) and `phi_posterior`
  (propagating TPM uncertainty into a `PhiPosterior`).
- **`pyphi.sweep`** — Evaluate `analyze` across grids of substrates, states,
  subsets, and formalisms into a `SweepResult` (use `pyphi.campaign` when the
  grid needs checkpointing or cluster execution).
- **`pyphi.analyze_trajectory`** — Deduplicate and analyze state time series
  into a `TrajectoryAnalysis`.
- **`pyphi.landscape_section`** — Trace 1-D parameter slices with regime
  boundary detection and selection margins (`LandscapeSection`).
- **`pyphi.optimize`** — Derivative-free optimization of IIT objectives over
  substrate parameters (`OptimizationResult`).
- **`pyphi.dynamics`** — Forward Markov simulation and stationary/mean
  dynamics (`simulate`, `mean_dynamics`).
