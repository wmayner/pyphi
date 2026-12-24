Changelog
=========

<!-- Towncrier will insert release notes here. See changelog.d/ for fragments. -->

2.0.0
-----
_2026-12-23_

PyPhi 2.0 is a comprehensive rework of the library around IIT 4.0 (Albantakis et
al. 2023; Mayner et al. 2026): new core value types, first-class formalism
objects covering IIT 3.0, both IIT 4.0 variants, and actual causation,
multi-valued units, closed-form relations, distributed computation, and
rebuilt configuration, serialization, and display. Changes are described
relative to PyPhi 1.2.0.

**Python 3.13 or later is required.** Start with [What's new in 2.0](docs/whats-new-in-2.0.md)
and the [migration guide](docs/migration/migration-2.0.md). The MCP server
also provides the `migration` topic and the `migrate_code` prompt.

### Upgrading from rc1–rc4

Revisit analyses with weak connections, mixed alphabets, rare transitions
or ambiguous cause and effect readings. A small positive minimum can now
qualify a complex. An indeterminate structure can have several readings
with the same Φ and different relation faces. See [Auditing earlier
analyses](docs/migration/migration-2.0.md#auditing-earlier-analyses) for
the changes that can affect scientific results.

Upgrade readers before sharing new files. PyPhi 2.0.0 writes format 5
and reads formats 1 through 5. Older files cannot supply evidence they
did not record.

### Highlights

- **The intrinsic-units macro framework** of Marshall, Findlay, Albantakis &
  Tononi (2026) is implemented in `pyphi.macro`: macro units defined by
  coarse-graining or blackboxing micro or meso constituents, the four-step
  macro TPM construction, the intrinsic-unit criteria, and the bounded
  cross-grain search — and a `MacroSystem` goes through the standard IIT
  4.0 pipeline exactly like a micro `System`. Both paper examples reproduce
  at the published precision.
- **Multi-valued (k-ary) units** are supported throughout the SIA/CES
  pipeline, with per-node alphabets and a per-node-factored TPM
  (`FactoredTPM`) as the canonical representation.
- **Relations without enumeration.** Analytical relations are the default,
  and many new properties of the relation set are computed in closed form,
  with no enumeration of the exponentially large set: Σφ_r, relation and
  face counts, the full degree spectrum, φ_r moments and the exact φ_r
  histogram, the maximum φ_r, the atom-pair binding matrix, maximal
  relations and faces (the facets of the relation complex), per-fold and
  per-distinction Φ contributions, and each distinction's importance. The
  strongest k relations enumerate lazily in exact descending-φ_r order, and
  seeded sampling gives unbiased coverage-weighted estimates with standard
  errors.
- **Intrinsic meaning and matching.** `pyphi.matching` implements the
  perception and matching framework of Mayner, Juel & Tononi (2024,
  [arXiv:2412.21111](https://arxiv.org/abs/2412.21111)): perceptual systems
  embedded in an environment through a sensory interface, triggered
  Φ-structures and per-stimulus perception, differentiation across stimuli,
  and matching — how much more perceptual differentiation the environment
  evokes than random noise — with composable environment generators and
  seeded paired sampling.
- **The default formalism is IIT 4.0 (2026)**, which applies the
  intrinsic-information requirement φₛ = min{φ_c, φ_e, ii(s)} (Mayner et al.
  2026, Eq. 23). Select `"IIT_4_0_2023"` for system φ without the
  requirement, or `"IIT_3_0"` for IIT 3.0. Under the default, deterministic
  systems compute φₛ = 0.
- **Orders-of-magnitude exact speedups across the stack** (zero approximation;
  fast IIT 4.0 kernels re-evaluate selected partitions through the reference
  `evaluate_partition` with automatic fallback):
  - *Per-unit factor tables, exact O(4ⁿ) Dinkelbach–DP & lower-bound pruning:*
    6-unit SIA drops from 35.5 s to 128 ms (17–44 ms cached), 7-unit from
    5.15 min to 298 ms, and decomposing directed set partitions by emitting
    subset $E$ with certified per-unit lower-bound pruning and `uint32` masks
    reduces 9–20 unit SIA from super-exponential $B_n(3)$ to exact $O(4^n)$ DP
    (10u / 40.1M cuts in 0.45 s, 12u / 3.78B cuts in 1.4 s, 14u / 420B cuts in
    4.3 s, 16u / 54.3T cuts in 20 s, 17u / 650T cuts in 100 s, 18u / 8.05Q
    cuts in 4.5 min at 732 MB RSS on one core, with flat-memory row-budgeted
    streaming as fallback).
  - *Separable Dinkelbach bounds, 2-block pruning, union marginalization & MacroSystem kernels:*
    warm-starts Dinkelbach over 3-column 2-block partitions with lazy full
    set-partition tensors, certified runner-up cutoffs (`BelowCutoff`), and
    bound-filtered candidate enumeration; shares one full-union effect
    repertoire per mechanism and single-pass cause likelihoods; defers
    `intact_factors` behind exact column-0 total-cut upper bounds (49% fewer
    dense-system searches); defers partition/margin materialization on losing
    purviews; scores congruence ties directly over per-atom densities; and
    enables exact factor-table kernels on `MacroSystem` — cutting 6-unit
    Fig. 6D CES from 16.5 min to 4.6 s warm (6.4 s cold), 8-unit ring CES to
    20 s, 9-unit ring CES (373 distinctions) to 71 s, 7-unit dense CES from
    84 s to 14 s, and 6-unit coarse-grained `MacroSystem` SIA / CES to
    63 ms / 2.5 s on one core.
  - *Variable-elimination & closed-form engines:* factor-product/VE forward
    repertoires, compact parent-only `FactoredTPM` (157× faster 63u lookups;
    lifts NumPy's 64-dim storage cap), boolean-VE `validate.state_reachable`
    (26u: 14.8 s → 2.2 ms, 6,680×), closed-form Stirling-sum
    `estimate_analysis` (10u: 67.9 s → 2.8 ms, 24,400×), closed-form
    `Perception.richness` (386×), suffix-table `analytical_differentiation`
    (2,130×), exact analytical `exact_matching` (314 ms at 256 stimuli),
    step-by-step macro sequence contraction (277× faster, 58× less RAM at 10u),
    and lazy/DFS-pruned exact `plot_ces` views (52–54× faster).
  - *Infrastructure:* content-addressed caches, reduced-dimension cause-side
    inversion, removal of per-override config serialization (~60–300×),
    winner-only provenance (108×), and state-deduplicated `analyze_trajectory`.
- **New research tools**: substrate estimation from data with uncertainty
  propagation (`pyphi.estimate`), continuous parameter landscapes and
  optimization (`pyphi.landscape`, `pyphi.optimize`), and certified upper
  bounds on IIT quantities (`pyphi.formalism.iit4.bounds`).
- **Formalisms are first-class objects.** The active formalism is selected by
  name — `"IIT_3_0"`, `"IIT_4_0_2023"`, `"IIT_4_0_2026"` — and owns its
  algorithms, partition schemes, and compatible measures; incompatible
  combinations are rejected at configuration time. Presets (`pyphi.iit3`,
  `pyphi.iit4_2023`, `pyphi.iit4_2026`) switch formalism wholesale in one
  call.
- **Ties are resolved by postulate cascades everywhere.** Tie resolution
  follows the IIT 4.0 S1 tie supplement at every selection point, tied sets
  are carried on results, and outcomes are deterministic across runs,
  backends, and worker scheduling.
- **Actual causation is restored** per Albantakis et al. (2019), with its own
  registered formalism, config namespace, tie cascades, and enforcement of
  the realization principle.
- **IIT 3.0 is restored paper-faithfully**, with canonical reference values,
  its own complete preset, and tie resolution matching the 2014 paper.
- **Paper-aligned naming.** `Network` is now `Substrate`, `Subsystem` is now
  `System`, `Node` is now `Unit` / `UnitState` (`NodeLabels` → `UnitLabels`),
  `Concept` is now `Distinction`, and the partition/cut vocabulary follows
  the IIT 4.0 paper throughout (see the rename tables under API changes).
- **New entry points.** `pyphi.analyze()` runs a single analysis and returns
  a uniform bundle; `pyphi.sweep()` runs batches across substrates, states,
  subsets, and formalisms; `pyphi.estimate_analysis()` prices a computation
  before you run it. Results carry `explain()`, `diff()`, selection margins,
  a config snapshot, and provenance.
- **Rich display.** Every result type renders as a structured card in the
  terminal and as styled HTML in notebooks, and exports labeled data via
  `to_pandas()`.
- **Serialization is rebuilt** on typed schemas — JSON and binary msgpack,
  transparent gzip, `pyphi.save`/`pyphi.load` — with files an order of
  magnitude smaller and every computed field round-tripping.
- **Distributed computation.** A scheduler abstraction with process, thread,
  and Dask backends; free-threaded Python support; and a backend-agnostic
  `pyphi.campaign` engine (Local, HTCondor, Slurm, and Dask backends) for
  sweeps, checkpointed maps, and scoped cause-effect-structure sharding
  with exact tie-preserving reassembly and certified scope reports.
- **An MCP server** (`pyphi-mcp`) exposes PyPhi to AI assistants: building
  substrates, running and inspecting analyses, plotting, cost estimation,
  campaign preparation, and a citation-checked IIT reference.
- **Published worked examples reproduce.** The examples reproduce figures from Albantakis et al. (2023) and (2019), Mayner et al.
  (2026), Marshall et al. (2023), Barbosa et al. (2020), Oizumi et al. (2014),
  and Gómez et al. (2020) to their published values, with every deviation from a quoted value documented alongside it.

### API additions

- Read `analysis.system_phi` for φₛ and `analysis.structure_phi` for Φ.
  Exports include scope, bounds, search settings and reading status.
  Posterior tables record sampling assumptions. Optimization verifies
  the best sampled candidate by replaying its analysis.
- Inspect `sia.state_tie` for system-state alternatives and
  `ces.distinctions.composition` for joint mechanism choices. A displayed
  representative can be one of several maximizing Φ-structures.
- Large families of tied IIT 4.0 mechanism partitions can be lazy sequences.
  Use `partition_ties.size` for the count of a symbolic family and index
  or slice it in enumeration order. JSON and MessagePack retain the winner,
  the chosen partition and the tied states when saving any member.
- Byte-bounded caches report admissions and budget rejections through
  `pyphi.cache.info()`.

**Analysis entry points**

- `pyphi.analyze(substrate, state, *, subset=…, formalism=…, compute=…,
  parallel=…, progress=…)`: analyze one candidate system and get an
  `Analysis` bundle exposing `.sia`, `.ces`, and `.phi` uniformly across
  formalisms. `formalism=` switches formalism per call, by version name
  (`"IIT_3_0"`), by the name a preset is exported under (`"iit3"`), or by the
  preset itself (`pyphi.iit3`); passing the default's name, `"IIT_4_0_2026"`,
  applies its complete preset, which differs from leaving the argument unset
  only when the active configuration has been customized. A modified copy of
  a preset raises a `ValueError`; apply modified settings with
  `pyphi.config.override` and leave `formalism` unset. `compute="sia"`,
  `"ces"` or `"distinctions"` returns the raw result, and a callable returns
  `compute(system)`. `grains=True` runs the bounded intrinsic-unit grain
  search instead (`grains=False` means no grain search). `parallel=True` runs
  the call in parallel at the system-partition, purview and distinction
  levels, or over the candidate systems of a grain search; finer tuning goes
  through the per-level options in `config.infrastructure`. `parallel=` and
  `progress=` must be `True`, `False` or `None` (a NumPy bool is accepted)
  here and everywhere else they appear, and any other value raises a
  `TypeError`. `Analysis.to_pandas()` starts with the `formalism`, `subset`
  and `state` (the substrate's state) columns, filled as in sweep tables,
  followed by `current_state` (the subset's state), so single analyses can be
  concatenated with sweep rows.
- `pyphi.sweep(substrates, states=…, subsets=…, formalisms=…, compute=…)`:
  run the same computation over the cartesian product of axes and get a
  `SweepResult` — a long-format DataFrame plus the aligned raw results.
  `SweepResult.df` always has the columns `substrate`, `formalism`, `subset`
  and `state` and a default `RangeIndex`, however many values each axis has.
  `compute` takes the same values as in `analyze` and defaults to `"sia"`:
  SIA rows carry the selection-margin columns; rows for `compute="ces"` and
  `compute=None` have the columns of `Analysis.to_pandas()`, including
  `big_phi` (Φ) and `sum_phi_d`; and rows for `compute="distinctions"` have
  `n_distinctions`, `sum_phi_d` and `congruence`; with a callable `compute`, a
  scalar return value goes in a `value` column. `sweep` accepts a single
  substrate, a sequence, or a `{label: substrate}` mapping; `"all"`
  enumerates states or subsets, recording dynamically-unreachable states in
  `.skipped`; numpy integer states, 2-D arrays of states, and iterators such
  as `itertools.product(...)` are accepted; a flat sequence of indices or
  labels is one subset, and `subsets=None` means the whole system. The
  `subset` column holds sorted node indices however the subset was given, and
  the `state` column holds unit-state indices. Subsets that name the same
  units, and a formalism named more than once, run once; a state given more
  than once gives one row each time, so states sampled with replacement keep
  their repeats. The axes are validated before anything is computed, so an
  empty axis, an unknown string, or an invalid subset or state (a boolean
  mask, a non-integer number, a nested sequence) raises `ValueError`. Cells
  run in parallel when parallelism is enabled, and a
  `SweepResult` prints as a compact card.
  `sweep` draws no random numbers and takes no seed; record one with
  `pyphi.provenance.save_dataframe(..., seed=…)`.
- `pyphi.estimate_analysis()`: an analytic pre-flight that counts the
  workload of a single-system analysis — system partitions, candidate
  mechanisms, purview evaluations, mechanism-partition sweeps — without
  computing any φ, optionally restricted to a scope. It can be called like
  `analyze(substrate, state)`, takes `formalism=` as `analyze` does, and
  accepts every `compute` value except a callable, whose cost depends on what
  the callable does. The counts do not depend on the state, so the state is
  not checked for reachability, and a substrate that cannot reach the
  all-zeros state can be estimated. `AnalysisEstimate.compute` is `None` for
  an estimate of the full analysis, as the `compute=` argument spells it.
  When the stored partition count for a smaller system already exceeds its
  counting budget, it stops without enumerating and reports that count as a
  lower bound on `system_partitions`. `SearchBounds.estimate()` is the same
  pre-flight for the macro grain search, and
  `pyphi.macro.estimate_search(substrate, *, bounds=None, limit=1_000_000)`
  takes the same arguments (`limit` is keyword-only on both).
- The functions `pyphi.analyze`, `pyphi.sweep` and `pyphi.optimize` are
  defined in the modules `pyphi.analysis`, `pyphi.sweeps` and
  `pyphi.optimization`, which hold the API reference pages for `Analysis`,
  `SweepResult` and `OptimizationResult`.
- A `Complex` result type: `Substrate.complexes()` and `maximal_complex()`
  return `Complex` objects exposing `is_maximal` (labeled "Maximal complex"
  on the card), the excluded overlapping candidates, and `exclusion_margin`
  (the φₛ gap to the best overlapping rival). `Complex.to_pandas()` has a
  `unit_indices` column with the substrate units that form the complex; for
  a complex found by the grain search, `subset` holds indices of the macro
  system's units, so `unit_indices` is the column to use when combining rows
  from both kinds of complex.

**Intrinsic units and macro analysis**

- `pyphi.macro`: the intrinsic-units macro framework of Marshall, Findlay,
  Albantakis & Tononi (2026). `MacroUnit`, `coarse_grain()`, and
  `blackbox()` define macro units over micro or meso constituents;
  `macro_tpms()` implements the four-step macro TPM construction (Eqs.
  26–40); and a `MacroSystem` goes through the standard IIT 4.0 pipeline
  exactly like a micro `System`. Both paper examples are reproduced at the
  published precision. Built by `MacroSystem.from_micro` without
  `unit_labels`, as every complex the grain search finds is, a macro system
  labels each unit by its micro constituents' labels (`"C"` for micro unit C,
  `"AB"` for a unit over A and B), so its partitions print in the
  substrate's labels.
- The intrinsic-unit criteria and bounded grain search (Marshall et al.
  2026): `pyphi.macro.criteria` (Eqs. 16–17 verdicts with witnesses) and
  `pyphi.macro.search` (`SearchBounds`, the intrinsic-unit recursion, the
  valid-system set, and the one-call Eq. 20 `complexes()` driver returning
  winners, ties, and the full evaluation record). As Eq. 17 requires, a
  candidate unit is compared only with competitors whose units have an
  update grain, counted in micro updates, no greater than its own:
  `intrinsic_units` reports one verdict per decomposition and update grain
  (`DecompositionVerdict.micro_grain`), `competing_systems` and
  `is_intrinsic_unit` apply the same bound, and `estimate_search` counts one
  judgment per decomposition and update grain. Candidate systems with
  φₛ = 0 are reducible and are dropped before the exclusion cascade, so a
  substrate whose candidates are all reducible has no complexes, as with
  `Substrate.complexes`, and a complex's `excluded` record lists only
  evaluated rivals with φₛ > 0. Under the certified prune it also lists the
  gated candidates whose intrinsic-information ceiling is positive, with
  `phi=None`: their φₛ was not computed and may be 0, so the `Complex` card
  counts them in a separate "Gated candidates (φₛ not computed)" row. A
  candidate whose ceiling is 0 is certified reducible and is not listed. A
  macro system's state is checked for reachability on its cause TPM, which
  weights the background's past by its posterior (Marshall et al. 2026, Eq.
  34), so candidates reachable only through the background's past are
  evaluated, and with `SearchBounds(max_depth=0)` the search returns the same
  complexes as `Substrate.complexes`. Because the macro cause TPM always
  marginalizes the cause-side background, the search and
  `MacroSystem.from_micro` raise `ValueError` under
  `background_conditioning="CONDITION_CURRENT_STATE"`. The micro history
  may be a 2-D NumPy array or a list of arrays, and the integer fields of
  `SearchBounds` reject floats and booleans with a `TypeError`. The
  `ComplexesResult` the search returns prints as a card (its
  complexes with their φₛ, units and grains, the number of candidate systems
  evaluated, and the number of tied cliques), and its `to_pandas()` has one
  row per complex, with the same columns when no complex was found. Search drivers can parallelize their independent φₛ
  evaluations (`parallel=` and `progress=`, keyword-only like `bounds=` and
  `prune=`), and under the default formalism the search skips partition
  sweeps whose outcome is certified by the intrinsic-information
  requirement (`prune=`), with identical results.

**Multi-valued units and TPMs**

- Multi-valued (k > 2) units are supported throughout the SIA/CES pipeline,
  including heterogeneous per-node alphabets. Substrates are constructed via
  `Substrate(state_space=…)` (a uniform alphabet size or per-node state
  labels) or `alphabet=` (one size for every unit, or one size per unit);
  states may be given as labels. The EMD repertoire
  measure generalizes to k-ary state spaces, so it remains usable as the IIT
  3.0 mechanism measure on non-binary substrates. Actual causation inherits
  k-ary support through the shared `System` machinery.
- `FactoredTPM` is the canonical TPM representation: per-node conditional
  factors, constructed directly via `marginals=` or
  `Substrate.from_factored()`, with joint-array input auto-converted.
  Convenience methods include `is_deterministic()`, `permute_units()`,
  `subtpm()`, `infer_cm()`/`infer_edge()` (TPM-implied connectivity), and
  `to_xarray()`. `JointTPM` is a read-only view of the joint conditional
  (`Substrate.joint_tpm()`), uniform for binary and k-ary substrates. When
  every unit is binary, `np.asarray(substrate.tpm)` gives the state-by-node
  array (one row per input state, little-endian, one column per unit);
  otherwise it raises a `TypeError` that points to `.to_pandas()` and
  `.to_joint()`.

**Relations and structure queries**

- Relation sets answer structural queries without enumeration: φ_r moments,
  per-degree counts and sums, the exact φ_r histogram, the atom-pair binding
  matrix, maximal relations and faces (the facets of the relation complex),
  `strongest(k)` (lazy, in exact descending-φ_r order), and seeded unbiased
  `sample(n)` with standard errors. Every query is closed-form on
  `AnalyticalRelations` and answered by iteration on `ConcreteRelations`;
  `materialize()` explicitly enumerates a bounded concrete set when one is
  needed. `AnalyticalRelations.to_pandas()` returns the degree spectrum, one
  row per degree with the number of relations and their Σφ_r. A relation's
  `purview` is a `frozenset`.
- `PhiFold`: the slice of a cause-effect structure induced by one or more
  distinctions with their incident relations. `big_phi_contribution` gives a
  fold's additive share of Φ, and fold contributions tile: summing over any
  partition of the distinctions recovers `big_phi` exactly.
  `CauseEffectStructure.distinction_importance()` ranks distinctions by that
  contribution.
- Structure algebra: `CauseEffectStructure.induce(distinctions)` (an induced
  substructure view), `.meet(other)` (the induced substructure on the shared
  distinctions), and `.relabel(mapping)` (rewrite a structure through a
  node-index bijection, preserving φ exactly).
  `pyphi.automorphism.structure_signature` and `are_structures_isomorphic`
  compare structures up to unit relabeling, and `substrate_automorphisms` /
  `substrate_canonical_form` canonicalize substrates by exact
  node-permutation enumeration.

**Matching and perception**

- `pyphi.matching`: the cross-stimulus matching layer of Mayner, Juel &
  Tononi (2024, [arXiv:2412.21111](https://arxiv.org/abs/2412.21111)).
  `PerceptualSystem`
  embeds a system in an environment via a sensory interface (it,
  `build_triggered_tpm` and `TriggeredTPM` take `system_indices` and
  `sensory_indices` as keyword-only arguments); `TriggeredTPM`
  captures the fixed-lag response to each stimulus; `Perception` exposes
  per-distinction, per-relation, and per-fold perceptual richness for a
  stimulus; `Differentiation` computes the differentiation of the triggered
  structures (with a closed-form `analytical_differentiation` that needs no
  relation enumeration); and `MatchingAnalysis.matching()` estimates
  matching as the expected world-minus-noise perceptual-differentiation gap,
  with seeded paired sampling and per-trial raw values on the result.
  Environment generators (`segment`, `point`, `noise`, `superpose`,
  `mixture`) build world distributions compositionally. Bjørn Juel's
  `substrate_modeler` mechanism library is ported into
  `pyphi.substrate_generator` (16 unit mechanisms, six composite-combination
  strategies, and a per-node `create_substrate()` factory), so perceptual
  substrates can be built natively. `create_substrate` and
  `substrate_generator.composite` raise a `TypeError`, with a suggestion for
  a near match, for a spec key they do not use (such as `parms`) and for a
  parameter the mechanism or combination does not take (such as
  `determinsm`).

**Estimation and uncertainty**

- `pyphi.estimate`: `estimate_substrate(data, *, regime, prior)` builds a
  `SubstratePosterior` (independent Beta posteriors over TPM cells) from
  perturbational transition pairs or an observational trajectory, with a
  `CoverageReport` recording which states the data constrained.
  `phi_posterior()` (which takes `formalism=` and `progress=` like
  `analyze`) propagates the posterior through the SIA by Monte Carlo and
  keeps the whole mixture: `p_positive` (the probability the system is
  integrated at all), unconditional and conditional quantiles, the raw
  samples of φₛ (`sia.phi`) for the candidate system given by `subset`, and
  the complex-identity categorical — it cannot be coerced to a bare float. A
  `PhiPosterior` prints as a compact card, has `to_pandas()` with one row per
  draw, and compares equal to another posterior with the same draws from the
  same inputs, also after a save and load. `SubstratePosterior.sample` takes
  exactly one of `seed` and `rng` and raises a `TypeError` otherwise.
  `SubstratePosterior.edge_probability` gives a graded
  connectivity estimate for estimated substrates, and margin-gated screening
  (`screen_margin`) reuses the posterior-mean complex identity per draw when
  that identity is decisive. Estimation results serialize, and `Provenance`
  records how an estimated substrate was produced.

**Landscapes and optimization**

- `pyphi.landscape`: continuous-parameter analysis of IIT quantities over
  substrate space. `landscape_section()` evaluates the SIA along a parameter
  axis into a tidy DataFrame tracking φ, every discrete selection identity,
  selection margins, and regime boundaries; `perturb()` estimates local
  derivatives and the linearized distance to each kind of selection switch;
  `weight_axis()` builds axes over connection weights. `LandscapeSection.df`
  holds θ in a `theta` column with a default index, and `landscape_section`
  rejects an empty grid. `LandscapeSection` and `Perturbation` print compact
  cards, compare by value, are unhashable, and save and load with
  `pyphi.save`/`pyphi.load` or `.save()`. `pyphi.optimize()` is a seeded
  population-based black-box optimizer over substrate weights; `quantity=`
  names the quantity to optimize, as in `perturb` (default
  `"signed_normalized_phi"`), or is a callable, and `goal="maximize"` or
  `"minimize"` sets which way it searches (recorded as
  `OptimizationResult.quantity_name` and `OptimizationResult.goal`). If the
  quantity cannot be computed, for example `signed_normalized_phi` on an IIT
  3.0 analysis, its own error is raised. Before searching, it builds the
  substrate at the midpoint of the bounds and the candidate system on it, so
  a wrong number of bounds, a bad state or an out-of-range `subset` raises
  its own error. An `OptimizationResult` prints as a compact card. The
  `partition` column of `LandscapeSection.df` and
  `OptimizationResult.to_pandas()` uses the same string as
  `SystemIrreducibilityAnalysis.to_pandas()` (such as
  `2 parts: {AB,C}; cut C→A, C→B`), so these tables can be joined on it.
  `pyphi.substrate_generator.random_substrate(n, seed=…)` gives exactly
  reproducible random substrates.

**Bounds**

- `pyphi.formalism.iit4.bounds`: the certified upper bounds of Zaeemzadeh &
  Tononi (2024) on distinction, partition, relation, system, and structure
  quantities, each returning an `UpperBound` carrying its certificate;
  `sum_phi_relations_measured_bound()` and `big_phi_measured_bound()`
  evaluate much tighter bounds on the measured per-atom profile of a
  distinction set in O(|D|·n) with no relation enumeration. The
  `validate_phi_bounds` debug check compares every in-domain IIT 4.0 result
  (binary units under the generalized intrinsic difference, where the
  bounds are certified) against the theorem-certified ceilings and raises
  on violation; because the bounds are proven, an in-domain violation can
  only come from a formalism bug.

**Result transparency**

- `result.explain()`: a typed, displayable account of why a Φ/φ/α value came
  out as it did — which short-circuit conditions applied, the winning and
  runner-up partitions and the φ gap between them, the binding direction —
  across IIT 4.0, IIT 3.0, and actual causation. The formalisms'
  short-circuit enums are unified into a single `NullResultReason`. The
  runner-up partition (`sia.runner_up`) is ranked by the quantity that
  selects the minimum partition (the first φ-valued component of
  `sia_tie_resolution`, normalized φ by default) and keeps the values it was
  ranked on, which under the intrinsic-information requirement are the
  values before the requirement applies; its `gap` field is the difference
  `explain()` reports. When the partition sweep stops early at a partition
  with φₛ = 0, `sia.runner_up` is `None`, because the partitions evaluated
  before the stop need not include the true runner-up, and `explain()`
  labels its tie flag "(states only)". `explain()` names the MIP whenever it
  reports a runner-up, a gap, a selection margin or the effectively-tied
  flag, including when φₛ is 0, and gives the reason for a null result in
  plain words, as the result card does (`Explanation.to_pandas()` gives the
  enum name).
- `result.diff(other)`: a typed, displayable comparison — Δφ; whether a MIP
  change is real or a reshuffle among tied partitions; gained, lost, and
  changed distinctions, relations, and links; and attribution of differences
  to configuration changes via `ConfigSnapshot.diff`.
- Selection margins at every selection point: the SIA's `partition_margin`
  and per-direction specified-state margins, the mechanism-level
  `partition_margin`, `purview_margin`, and `state_margin`, complex-level
  `exclusion_margin`, and `effectively_tied` flags — reported in
  `explain()`, the display cards, `to_pandas()`, and sweep DataFrames.
- `SystemIrreducibilityAnalysis.intrinsic_information` (ii(s), Mayner et al.
  2026, Eq. 23) and `integrated_fraction` (φₛ/ii(s)).
- Top-level results carry a `provenance` record (pyphi version, git
  revision, timestamp, wall time, dependency versions) alongside the config
  snapshot, so a saved result is self-describing;
  `result.with_provenance(note=…, seed=…)` records your own context.
- An opt-in disk cache for top-level results (`disk_cache_results`): repeated
  computations load instead of recompute, keyed on the system's mathematical
  identity, the result-affecting configuration, and the pyphi version.

**Tie resolution**

- `pyphi.resolve_ties`: a cascade primitive that walks the postulate
  hierarchy (Existence → Intrinsicality → Information → Integration →
  Exclusion → Composition, plus a determinism canonicalization level) and
  resolves ties at the lowest sufficient level, with escalation budgets and
  memoization. Tied sets are carried on results — `SIA.ties`, partition and
  state ties on repertoire analyses, purview ties on MICE, α ties on actual
  causation results — and round-trip through serialization. The system
  irreducibility analysis card counts other tied partitions in its "Tied
  MIPs" row, and ties that keep the minimum partition and differ only in a
  specified state in a separate "Tied specified states" row.

**Dynamics and graphs**

- `pyphi.dynamics.simulate()` samples state trajectories from a substrate
  TPM; `settle()` iterates the most-probable-transition map to a fixed
  point; both support clamped units. `simulate()` and `mean_dynamics()` take
  `seed` or `rng` as keyword-only arguments for reproducible trajectories
  and raise a `TypeError` when given both. `pyphi.tpm.is_deterministic()`
  is exposed.
- A networkx bridge: `Substrate.to_networkx()`/`from_networkx()`,
  `System.to_networkx()`, `to_graphml()`/`to_adjacency()` export, and
  topology helpers. Exported graphs default to the TPM-inferred causal
  connectivity, so declared edges the dynamics never realize are dropped.
  `Substrate.to_dbn()` exports a 2-timeslice dynamic Bayesian network.

**Display and visualization**

- Every user-facing result type renders as a structured card — grouped
  sections, readable numbers, collections as tables — in the terminal, and
  as a styled HTML card in notebooks, with verbosity levels controlling how
  much is computed and shown. Node labels are used wherever available, with
  k-ary states rendered as Unicode subscripts (`A₂`). Purview labels in
  distinction cards, the distinction table and `plot_ces` are written in
  the state the distinction specifies: uppercase for ON, lowercase for OFF,
  and a subscript for a value above 1 (`P₂`); under IIT 3.0, which has no
  specified states, they are uncased. `to_pandas()` exports
  labeled, analysis-friendly data from every displayable type, including
  TPMs, partitions, and state specifications. A single object, such as a
  system irreducibility analysis, a distinction, a perturbation or an
  estimate, gives a one-row `DataFrame`, so rows from different results
  concatenate with `pd.concat`; the system irreducibility analysis names its
  units column `subset` (sorted unit indices, as in sweep tables). A
  collection gives a table with a default `RangeIndex`:
  `Distinctions.to_pandas()` and `CauseEffectStructure.to_pandas()` have a
  `mechanism` column (use `df.set_index("mechanism")` to index by it). The
  `specified_state` column of a repertoire irreducibility analysis or MICE
  holds the specified state as a tuple, beside an `intrinsic_specification`
  column, so these frames can be written to Parquet.
- `plot_ces` now offers five views sharing one projection layer: the 3-D
  hypergraph (with star-expanded relation faces of every degree, richer
  hover detail, a compositional embedding layout, and a per-degree spectrum
  panel), an inclusion-lattice (Hasse) view, a PCA scatter, a
  distinctions-by-distinctions matrix, and the spectrum summary.
  Analytically-computed structures plot via `max_relations=N` (the N
  strongest relations drawn; node sizes and the spectrum stay exact).
  `highlight_phi_fold()` renders a fold against its parent structure.
  Every Matplotlib plotting helper returns its figure and axes as
  `(fig, ax)`, including `plot_system`, `plot_graph`, `plot_repertoires`,
  `ising.plot`, `ising.plot_sigmoid` and `ising.plot_inputs`.

**Serialization and persistence**

- Path-based saving everywhere: `pyphi.save(obj, path)` / `pyphi.load(path)`
  and `.save()`/`.load()` on result types, with the wire format inferred
  from the extension and transparent gzip for `.gz` paths. `pyphi.save` also
  takes a tuple or list of results, such as the complexes
  `Substrate.complexes` returns, and `pyphi.load` gives back a tuple or list.
  `SweepResult` and `OptimizationResult` serialize with their DataFrames
  embedded as parquet.
  Script-facing provenance writers (`pyphi.provenance.save_json`,
  `save_npz`, `save_dataframe`) encode parameters in filenames, never
  overwrite, and embed a full provenance record readable via
  `read_metadata()`.

**Examples**

- `pyphi.examples` gains the IIT 4.0 paper's worked networks: the Fig. 1A
  introductory network, all five Fig. 6 architectures, and the Fig. 7
  state-dependence example (including the inactivated variant), built from
  the authors' weight matrices and reproduced to the paper's printed
  precision in the test suite. Each paper's examples carry its prefix
  (`iit4_2023_`, `iit3_2014_`, `marshall_2023_`, and so on), in the
  function names and in their names in `pyphi.examples.EXAMPLES`.

**Cluster campaigns**

- `pyphi.campaign`: distribute computations across an HTCondor pool as
  self-contained batch campaigns. `prepare()` writes a campaign directory
  with cost-balanced task packing, per-shard memory requests, and a
  generated submit file; `python -m pyphi.campaign run` executes one task;
  `status()` and `collect()` work purely from output files, so resubmission
  is just `condor_submit` again, and `collect()` reassembles the exact
  result a local run would produce. `prepare()` and `prepare_ces()` read
  their states, subsets and formalisms as `sweep` does, and their tables hold
  subsets and states in the same form; with `formalisms` omitted, a campaign
  runs under the active configuration. They reject `jobs` below 1 or not a
  whole number, and a `units_per_job` that is not a positive number, and
  `prepare_ces()` rejects an `ordering` other than `"bottleneck_first"` or
  `None`. They draw no random numbers and take no seed; record one with the
  `pyphi.provenance` writers.
- Scoped cause-effect-structure sharding: declare which mechanisms and
  purviews are feasible with `CESScope`/`AxisScope` (explicit lists, order
  bounds, unit containment, a per-order purview-order table), let
  `prepare_ces()` plan mechanism, purview-range, and partition-stride shards
  to a per-job budget, and `collect()` reassembles the exact
  `CauseEffectStructure` — tie sets preserved, congruence and relations
  through the standard path — with a certified scope report: within the
  scope every value is exact, and the excluded remainder is covered by a
  Σφ_r lower bound plus measured upper bounds. The system irreducibility
  analysis can be sharded in the campaign, supplied precomputed, or skipped;
  `prepare_ces(sia=...)` and `collect(sia=...)` raise a `ValueError` for an
  analysis of other units or another state, and `prepare_ces` checks before
  writing the campaign directory. Under IIT 3.0 the analysis runs as one task
  over every partition, the scope report leaves the relation bounds empty
  (IIT 3.0 structures have no relations), and `collect(partial=True)` before
  that task finishes returns the distinctions computed so far with a null
  analysis. Multi-cell campaigns sweep substrates × states × subsets ×
  formalisms under one shared scope, with per-cell congruence-resolution
  states; `resolution_state` raises a `ValueError` for a campaign with an
  IIT 3.0 cell, since IIT 3.0 resolves no congruence.
- A Dask parallel backend: with the `cluster` extra installed and a
  `distributed.Client` connected, `config.parallel_backend = "dask"`
  distributes PyPhi's parallel levels across a cluster.

**MCP server**

- A Model Context Protocol server (`pip install pyphi[mcp]`, `pyphi-mcp`)
  exposes PyPhi to AI assistants: tools to build substrates, run analyses,
  inspect and plot results, estimate cost, control parallelism, and
  prepare/monitor/collect cluster campaigns; a bundled citation-checked IIT
  reference (theory topics, gotchas, migration, parallelization,
  visualization, campaigns); and guided prompts for explaining results,
  porting pre-2.0 code, building a substrate from a description, and
  planning a cluster campaign step by step. Running `pyphi-mcp` without the
  `mcp` extra says how to install it. The `analyze` guard refuses an
  analysis that is too large before starting it (a fully connected
  substrate of ten or more units, for example). `estimate_cost` takes
  `subset`, so it prices the system `analyze` will run on, and documents its
  `scope` keys. `inspect` with no path returns the result's summary and the
  paths that can be inspected, and `plot` says which results each kind of
  plot needs. Every tool rejects an argument it does not define (its input
  schema declares `additionalProperties: false`), and an unknown `detail`,
  `compute` or scope key raises instead of being ignored. `analyze`,
  `estimate_cost` and `prepare_ces_campaign` reject JSON booleans in
  `subset` and accept whole-valued numbers such as `1.0` as indices;
  `prepare_campaign` reads a flat list as one state or subset; and
  `prepare_ces_campaign(sia_ref=...)` rejects an analysis of another system
  or state. `list_examples` describes each example by the first paragraph of
  its documentation. `build_substrate` documents its default labels (`u0`, `u1`,
  …) and the joint array that multi-valued units need, and
  `describe_substrate` explains the state order with the substrate's own
  labels. The reference topics, the `pyphi` skill and the MCP how-to list
  every tool and prompt and say which tools write files.
- PyPhi now prints a short note to stderr when it is imported under an AI coding
  agent, naming the two mistakes that most often go wrong unaided — reporting φₛ
  as Φ, and the little-endian state convention — and pointing at the bundled
  reference. It is written to stderr, never stdout, so it cannot corrupt the MCP
  server's JSON-RPC stream. Suppress it with `PYPHI_AGENT_NOTE_OFF=1` or the new
  `agent_note_off` infrastructure option; `welcome_off` controls only the welcome
  message. Any harness can opt in by setting `PYPHI_AGENT`.
- `Analysis` — the type `pyphi.analyze()` returns — is now serializable. It
  round-trips through `pyphi.serialize.dumps`/`loads` under every formalism and
  gains `.save()` / `.load()`, so a whole analysis can be written to disk and read
  back with its system, SIA, and cause-effect structure intact. Previously only
  the `.ces` component could be saved.
- Campaign task outputs now record what the task cost to run.
  `CampaignTaskOutput.metrics` carries wall and CPU seconds, cache
  hit/miss/eviction counts, and the shard's planned units, payload kind, and
  memory request — enough to recalibrate `pyphi.cost` against a campaign's own
  observed runtimes.
- `pyphi.analyze(..., compute="distinctions")` computes a system's distinctions
  without the system-partition search, and the MCP server's `analyze` tool takes
  the same option. Under IIT 4.0 unfolding a cause-effect structure computes a
  system irreducibility analysis first, and over a sparse substrate that search
  is most of the running time; on the nine-unit `propagation_delay` example the
  search is nearly all of it.

  The distinctions come back filtered for congruence with the system's specified
  state, exactly as a cause-effect structure filters them, whenever that state is
  untied — the specified state a system irreducibility analysis would start from
  is available without evaluating a single partition. When the state ties, the
  tie is broken by the φₛ cascade over the tied cause/effect pairs, which does
  need the partition search; the unfiltered distinctions are returned instead, as
  an `UnresolvedDistinctions` rather than a `ResolvedDistinctions`. The two are
  worth telling apart: congruence filtering can remove any number of
  distinctions, including all of them, so an unfiltered count and Σφ_d are upper
  bounds on the structure's rather than estimates of it. The MCP tool reports
  which of the two it has under a `congruence` key, and renames the unfiltered
  counts to `num_distinctions_upper_bound` and `sum_phi_distinctions_upper_bound`
  so they cannot be read as the structure's.

  `System.distinctions()` gains a `congruent` argument for the same thing, and
  `pyphi.cost.estimate_analysis` accepts `compute="distinctions"`.
- Added `pyphi-mcp install`, which sets the MCP server up in a project: it
  registers the server in the client's configuration and writes a short block of
  PyPhi facts — φₛ versus Φ, little-endian states, the cost of an analysis — into
  the project's `AGENTS.md`, with an `@AGENTS.md` import added to `CLAUDE.md`
  because Claude Code reads that name instead. A server's `instructions` reach
  only an assistant that connects to it, while a project's instruction file is
  read before anything else happens. The block sits between markers so a later
  install refreshes it without touching surrounding content, and
  `pyphi-mcp uninstall` removes both halves. `--from`, `--scope`, `--client`,
  `--print` and `--force` cover the variants (`--print` lists every change,
  including the `CLAUDE.md` import, and respects `--no-iit-expert` and
  `--no-skills`); with no subcommand `pyphi-mcp` still runs the server.
- `pyphi-mcp install` offers to install the `pyphi` agent skill into Claude
  Code, Codex and Cursor. `--skills` and `--no-skills` answer the prompt
  without a terminal; `--agent` and `--agent-path` reach agents that were not
  detected. `pyphi-mcp uninstall` removes it. The skill is not written to
  Cursor's skills folder when Claude Code or Codex is also present, since
  Cursor reads theirs.
- `pyphi-mcp install` also offers the IIT Expert plugin, which brings the
  `iit-expert` skill and a connector to IIT's primary literature: for Claude
  Code and Codex it runs the agent's own plugin commands, and for Cursor it
  prints the steps. `--iit-expert` and `--no-iit-expert` answer the prompt
  without a terminal. It removes the `iit` skill that 2.0.0rc1 installed.
- Added `pyphi.numerics.lt()` and `le()`, tolerant order predicates consistent with `eq()`: `lt` requires a difference beyond `config.numerics.precision`, and `le` is `lt` or tolerant equality. The binding-direction selection in `Distinction.explain()` now routes through `le` instead of a hand-rolled composition.
- `pyphi.campaign.prepare_ces()` accepts a `workloads` mapping, planning
  shards against caller-supplied per-mechanism costs instead of the analytic
  counting walk. Useful when measured runtimes describe a workload better than
  the model does.
- `MacroSystem` and `ComplexesResult` (the return type of `macro.complexes()` and
  `analyze(grains=...)`) can now be saved and loaded with `pyphi.serialize`.
  Previously `save()` raised `TypeError: No serializer registered`. The stored
  `MacroSystem` carries the macro construction — units, micro substrate and
  history, and the construction's cause TPM — so a reloaded system reproduces the
  original's repertoires without recomputation.
- `pyphi.cost.estimate_analysis` now counts the specified-state search as its own
  work axis, `specified_state_evaluations`. The search maximizes intrinsic
  specification over the whole system as both mechanism and purview, so it performs
  two forward repertoire evaluations per system state — a cost that grows with
  the size of the system rather than of any mechanism, and one that none of the
  partition or purview axes bound. The MCP server's `analyze` guard checks the
  new axis, so an analysis whose cost is dominated by the search is refused with
  that reason named instead of being admitted on modest partition counts.
  The `performance` reference topic now calls the axis out, since it is the one
  that dominates a large *sparse* system: thinning connectivity shrinks every
  other axis through purview pruning but leaves this one untouched.
- The per-direction value a specified state maximizes is called intrinsic
  specification under every version of IIT, the name Mayner, Marshall &
  Tononi (2026, Sec. 2.3, Eqs. 7 and 9) give the quantity Albantakis et al.
  (2023) call intrinsic information. `StateSpecification` carries
  `intrinsic_specification` and `runner_up_intrinsic_specification`, and the
  IIT 4.0 `SystemIrreducibilityAnalysis` carries it per direction alongside
  `intrinsic_differentiation`, so both terms of the intrinsic-information
  requirement (2026, Eq. 13) are readable by their paper names; `to_pandas()`
  on the SIA has the four per-direction columns. The functions that find a
  specified state are `System.intrinsic_specification()`,
  `pyphi.core.repertoire_algebra.intrinsic_specification()` and
  `pyphi.formalism.iit4.system_intrinsic_specification()`.
  `sia.intrinsic_information` is ii(s), the minimum of intrinsic
  differentiation and intrinsic specification and the third term of φₛ, and
  the `INTRINSIC_INFORMATION` measure computes ii. Result cards label the
  per-direction value "Intrinsic specification", and `explain()` reports the
  specified-state margins as `(i_spec)`. A MICE reports the current state of
  its purview units as `current_state` (also a `to_pandas()` column) and the
  state it specifies as `specified_state.state`.
- `explain()` on an IIT 4.0 system analysis now reports when the
  intrinsic-information requirement (Mayner et al. 2026, Eq. 23) set φₛ, naming
  the direction and the term — intrinsic differentiation or intrinsic
  specification — whose value is the minimum. The finding never fires under
  formalisms without the requirement.
- Added `Substrate.inactivate(fixed)`: returns a copy with the given units (by
  index or label) frozen in a state and conditioned into every other unit's
  dynamics — the lesion Albantakis et al. (2023, Fig 7C) call inactivation,
  distinct from an inactive unit and from a background condition. The Fig 7C
  example substrate is built with it.
- The paper-reproduction acceptance suite now pins Mayner, Marshall & Tononi
  (2026): the monad's φₛ peak (Fig 2), the complex-size and differentiation
  crossovers of the Fig 6D lattice under a determinism sweep (Fig 3), and the
  macro/micro crossover of the intrinsic-units example (Fig 4). New example
  `mayner_2026_monad_substrate`; `iit4_2023_fig6d_substrate` takes the logistic
  slope `k`.
- The paper-reproduction acceptance suite now pins Marshall et al. (2023),
  System Integrated Information: determinism and degeneracy (Fig 1), fault lines
  and integrated fractions (Fig 2), and the eight-unit universe condensing into
  three complexes (Fig 3), with new `marshall_2023_fig1_substrate`,
  `marshall_2023_fig2_substrate`, and `marshall_2023_fig3_substrate` examples.

- The paper-reproduction acceptance suite now pins the causal accounts of
  Albantakis et al. (2019), "What caused what?", Figs 7–16 — including the
  three-candidate election of Fig 11, the suite's first multi-valued
  actual-causation reproduction (new example
  `ac_2019_three_candidate_election_substrate`).
- The intrinsic-difference measure is now pinned against the channel and neuron
  examples of Barbosa et al. (2020), "A measure for intrinsic information", Figs
  2–4.
- `Analysis.formalism` names the formalism that produced a result
  (`"IIT_4_0_2026"`, `"IIT_4_0_2023"`, or `"IIT_3_0"`), and the analysis card
  shows it.
- The MCP `analyze` tool takes a `subset` (node indices or labels) to analyze a
  candidate system inside a larger substrate, and its summary and card now carry
  the minimum information partition, the intrinsic information ii(s), and which
  term of the intrinsic-information requirement set φₛ when it did. For a
  result whose formalism does not use ii(s), the summary leaves out
  `intrinsic_information` and `requirement_binding`, as the analysis card
  does; when the analysis stopped early because φₛ is 0 for a structural
  reason, its `null_reason` key says why.
- The package ships a `py.typed` marker, so type checkers use PyPhi's type hints
  in downstream projects.
- The MCP server has a `documentation` reference topic describing how to read
  the documentation site programmatically (llms.txt, per-page sources, the API
  inventory), and the primer, migration, and visualization topics link to the
  pages they condense.
- MCP substrate summaries (`load_example`, `describe_substrate`) now include the
  transition probability matrix as state-by-node rows for substrates of up to
  256 states. `describe_substrate` also reports the installed PyPhi version, so
  an assistant can tell which release it is talking to.
- Added `congruent=False` support for `compute="distinctions"` on `pyphi.analyze`, `pyphi.sweep`, `pyphi.analyze_trajectory`, and the MCP `analyze` tool, enabling single-call scoped unfiltered distinctions on high-treewidth >63-unit substrates (such as 15×15–20×20 2D grids), and made `congruent_distinctions` fail fast before evaluating distinctions when system-level specified-state search is infeasible.
- Add `bound="BY_ORDER"` to the IIT 4.0 distinction, relation and structure bounds. It uses the common effect transition probabilities to give tighter certified ceilings under exact normalized mechanism partitioning. The bounds report includes these entries when the configuration supports them.
- Overhauled `pyphi.campaign` into a modular, backend-agnostic distributed orchestration system supporting sweeps (`Campaign.sweep`), intra-system sharded CES and unfiltered distinctions (`Campaign.ces`), and general checkpointed Python maps (`Campaign.map`).

  - Added dry-run `CampaignPlan` inspection (`n_tasks`, `n_cells`, `total_units`, `estimated_cpu_seconds`, `memory_summary()`, `task_kinds()`) and live `Campaign` handles (`Campaign.open`, `.status()`, `.sync()`, `.stage()`, `.run()`, `.submit()`, `.errors()`, `.metrics()`, `.calibrate()`, `.collect()`, `.collect_one()`, `.scope_report()`, `.scope_reports()`).
  - Added four pluggable execution backends over the same campaign directory: `LocalBackend` (process/thread/sequential respecting CPU budgets and BLAS threading), `HTCondorBackend` (per-task substrate transfers via 3-column `remaining.txt`, shared `logs/campaign.log`, non-clobbering attempt logs, `code_files`/`extra_files` staging onto `PYTHONPATH`, `retry_request_memory`/`auto_memory_retry`, `extra_submit`), `SlurmBackend` (job-array `pyphi.sbatch` with native or Apptainer execution), and `DaskBackend` (coordinator-checkpointed execution without a shared filesystem).
  - Made `status()` strictly read-only and separated transfer promotion / `remaining.txt` refresh into atomic `sync()`; moved `CESScope`/`AxisScope` to `pyphi.scope` (keeping a compatibility re-export at `pyphi.campaign.scope`); added `pyphi-campaign` CLI (`run`, `run-remaining`, `status`, `sync`, `errors`, `metrics`, `calibrate`, `stage`, `collect`) and MCP tools `campaign_errors` and `campaign_metrics`.
  - Fixed callable `compute=` scalar/container serialization, solver-aware SIA sharding and weighting for DP/`UPPER_BOUND`/IIT 3.0, exact index-bounded pruning for `ordering="bottleneck_first"`, worker setup-error status classification, collect-time SIA override certification and superseded-shard handling, `validate_phi_bounds` in shard merges, distributed `provenance.wall_time`, connected-mechanism pruning in `mechanism_workloads`, compact `StrideSummary` scores, and `DaskScheduler` single-broadcast `map_kwargs` and adaptive 0-worker startup.
- Added `pyphi.formalism.iit4.bounds.system_effect_perturbation_upper_bound()`,
  an `O(m²)` certified upper bound on system integrated information φₛ derived
  from the current and single-bit-flipped rows of the effective effect TPM.
  Integrated the bound into certified pruning (`prune="certified"`) in
  `pyphi.macro` search drivers, tightening ceilings on weakly coupled systems
  under IIT 4.0 (2026) and enabling certified pruning under IIT 4.0 (2023) with
  `DIRECTED_SET_PARTITION`.
- Added structured example discovery helpers `ExampleInfo`, `catalog()`, `example_info()`, and `resolve_example_name()` to `pyphi.examples` (used as the single source of truth by the MCP server), plus unambiguous `logical_and`/`logical_or`/`and_gate`/`or_gate` aliases in `pyphi.substrate_generator.UNIT_FUNCTIONS`.
- Made `pyphi.estimate_analysis`, `pyphi.cost.mechanism_workloads`, campaign sharding (`plan_sia_shards` / `plan_ces_shards`), and the MCP workload guard solver-aware across tabulated IIT 4.0 SIA (`n <= 8`), exact DP (`n >= 9`), `UPPER_BOUND` local/factored search, exact separable/few-targets mechanism kernels, and IIT 3.0 per-cut CES sweeps. Added `pair_work_units`, `AnalysisEstimate.specified_state_units` / `total_units` / `estimated_seconds`, `estimate_analysis(..., grains=...)`, `estimate_search(..., formalism=...)`, exact weakly-connected-component unscoped counting, uncapped closed-form partition counts in `pyphi.macro.estimate`, and `total_estimated_cpu_seconds` in the MCP `estimate_cost` tool.
- Add the opt-in `"JOINT"` certified ceiling profile to
  `pyphi.formalism.iit4.bounds` (`sum_phi_distinctions_upper_bound`,
  `sum_phi_relations_upper_bound`, `big_phi_upper_bound`, and `report()`),
  strictly improving on `"BY_ORDER"` for all `n >= 3` under the same exact
  normalized effect-partition hypotheses (at `n = 4`: `Φ <= 36,352` vs
  `54,410`), with outward integer rounding via a degree-24 rational upper bound
  on `1/e` (`IIT4.PyPhiAudit.Joint.choice_rationalS`, `choice_R`, `choice_Phi`).
- Integrated `pyphi.matching` with the PyPhi 2.0 platform: added serialization (`pyphi.save()`/`pyphi.load()` for JSON and MessagePack), `Displayable` cards, and `ToPandasMixin` across all 8 matching types (`TriggeringCoefficient`, `TriggeredTPM`, `Perception`, `Differentiation`, `MatchingResult`, `ExactMatchingResult`, `PerceptualSystem`, `MatchingAnalysis`). Added `Provenance` + `ConfigSnapshot` stamping on `MatchingResult` and `ExactMatchingResult`, `scope=`/`parallel=`/`progress=` support on `PerceptualSystem.perceptions()`, `PerceptualSystem.matching()`, `PerceptualSystem.exact_matching()`, and `MatchingAnalysis.matching()`, fixed `TriggeredTPM`/`Perception`/`Differentiation` equality and custom `state_space` label handling in `PerceptualSystem.perceptions()`, exported top-level `pyphi.matching.matching`, and added `.plot()` hooks (`plot_perception`, `plot_differentiation`, and `ExactMatchingResult` support in `plot_matching`).
- Decomposed `pyphi/mcp/server.py` into focused `# pyright: strict` internal modules (`_state`, `_guard`, `_summaries`, `_inspect`, `_plot`, `_campaign`) and enabled strict type checking across all `pyphi/mcp/` modules.
- Added four new MCP tools: `explain`, `diff_results` (with `plot(kind="diff")`), `build_sparse_substrate`, and `generate_substrate`, plus a new `workflows` MCP reference topic covering PyPhi 2.0 modeling, matching, macro grains, and workflow drivers.
- Fixed 64-bit integer overflow in `_tpm_rows` / `_substrate_summary` that caused an infinite loop on substrates with ≥ 63 units, fixed an `analyze` cache miss when `formalism` was passed explicitly as the active default, rejected boolean values in `state` consistently with `subset`, ensured Matplotlib figures are always closed on save/render errors, vectorized `_tpm_rows`, and aligned remaining MCP prose with `unit` terminology.
- Added `pre_specificity_phi` on `SystemIrreducibilityAnalysis` (and
  `NullSystemIrreducibilityAnalysis`) to preserve the common positive φₛ shared
  by conflicting tied specified states when `NullResultReason.NONUNIQUE_SYSTEM_STATE`
  nullifies `phi` to `0.0`. Surfaced it in `sia.explain()`, result cards,
  `to_pandas()`, `relabel_sia()`, serialization, and MCP result summaries.
- Certify the existing Bound I value for summed relation φ and Φ in resolved binary structures. The derivation uses one distinction per mechanism, the individual φ ceiling and the minimum over relata. Count relation faces with a single inclusion–exclusion sum.
- Wired `CESScope` / `AxisScope` (exported at top level as `pyphi.CESScope`, `pyphi.AxisScope`, with `CESScope.up_to_order(...)`) into `pyphi.analyze(..., scope=...)`, `System.ces(scope=...)`, `System.distinctions(scope=...)`, `CauseEffectStructure.scope` (display, `.explain()`, relabeling, JSON/msgpack serialization), and the MCP `analyze` tool (which now also accepts `mip_search=`).
- Added exact connected-induced-subgraph mechanism enumeration (`enumerate_scoped_mechanisms`), compact purview-only local repertoires lifting NumPy's 64-axis barrier, compact IIT 4.0 Eq. 4 causal marginalization (`cause_marginal_compact` — unlocking exact `sia()`/`ces()` on `<= 63`-unit subsets of `>63`-unit sparse substrates without manual `subtpm`), certified exact factored `system_intrinsic_specification`, and `UPPER_BOUND`/scoped-aware `estimate_analysis()` and MCP workload guards, enabling exact partial Φ-structures on 200–400+ unit sparse rings and 2D grids.
- Added opt-in certified upper-bound MIP search (`config.iit.mip_search = "UPPER_BOUND"`, IIT 4.0 only) for system SIA (sensitivity-guided min-cut + local search over per-unit factors, reaching 18u dense / 24u sparse with exact dense $s^*$ via split-purview elimination & lifted BLAS sweep limit, and 60–100+ sparse units via log-space factored elimination with exact top-2 cause MAP and best-first A\* effect $s^*$ optimality certificates) and mechanism MIPs (vectorized 2-block Dinkelbach + greedy multi-block refinement up to 16 units per side), with `partition_margin=None`/`purview_margin=None` and explicit provenance in `ConfigSnapshot`, display cards, `.explain()`, and `sia.specified_state_certified`.
- Made `pyphi.visualize` optional dependencies lazy per backend (pure projection helpers `project_ces`, `Theme`, `HypergraphGeometry`, and `state_by_state` now require no plotting packages; Plotly views require only `plotly`; Matplotlib views require only `matplotlib` plus `networkx`/`seaborn` where used). Added Theme-aware Plotly renderers and `.plot()` convenience methods for PyPhi 2.0 result types (`LandscapeSection`, `OptimizationResult`, `PhiPosterior`, `CoverageReport`, `SubstratePosterior`, `SweepResult`, `TrajectoryAnalysis`, `ComplexesResult`, `ResultDiff`, and `MatchingResult`), added `theme=` support and object-oriented Axes handling across Matplotlib helpers, handled non-finite (`+inf`) saturated analytical relation totals safely in `rescale()` and CES views, and exposed `kind="sweep"` in the MCP `plot` tool.
- Added `sum_phi_scaled()` and `log2_sum_phi()` on all relation backends (backed by exact `combinatorics.ScaledSum`) so structure integrated information Φ stays finite and accurate to < 1 ulp past float64 saturation (e.g. 21-unit structures).
- Added sharp IIT 4.0 (2026) intrinsic-information upper bound `intrinsic_information_upper_bound(n)` (solving $N = g(2^g + 1)$, strictly tighter than $\log_2 n$) and multi-valued $k$-ary upper-bound functions in `pyphi.formalism.iit4.bounds`.
- Added `PhiPosterior.p_above(threshold)`, `PhiPosterior.p_unreachable`, `PhiPosterior.reference_complex`, `PhiPosterior.mean_margins`, `PhiPosterior.config`, and graceful `on_unreachable="nan"` handling for unreachable Beta draws in `pyphi.estimate`.
- Added `MatchingResult.standard_error`, `MatchingResult.differences`, `to_dict()`, and `to_pandas()` in `pyphi.matching`, plus `cause_phi`, `effect_phi`, `intrinsic_information`, and `binding` columns in `LandscapeSection`.
- Added `pyphi.matching.exact_matching` (and `PerceptualSystem.exact_matching` / `MatchingAnalysis.exact_matching`) computing exact expected matching over all $m^\ell$ sequences in milliseconds (0.29 s end-to-end for 256 stimuli, $\ell = 2..20$), generalized `TriggeredTPM` and `PerceptualSystem` to $k$-ary units, and generalized `estimate_substrate` / `SubstratePosterior` (including JSON/msgpack serialization) to conjugate Dirichlet posteriors for arbitrary $k$-ary alphabets.
- Exposed `FactoredTPM.compact_factor(i)`, `FactoredTPM.from_factors(tables, parents)`, and vectorized `FactoredTPM.row(state)`.
- Added `pyphi.analyze_trajectory` (and `TrajectoryAnalysis`) for state-deduplicated trajectory-Φ computation, plus immutable chainable `Substrate.intervene(...)` and `Substrate.lesion(...)`.
- Added ergonomic mechanism lookup on `CauseEffectStructure`, `Distinctions`, `DirectedAccount`, and `Account` (`ces["A"]`, `analysis.distinctions["A", "B"]`, `directed_account["A"]`, `account[Direction.CAUSE, "A"]`, `.get(...)`, and `in`), `[Direction.CAUSE]` indexing on `Distinction` and `SystemIrreducibilityAnalysis`, `.distinctions`, `.relations`, `.explain()`, `.diff()`, and `.plot()` on `Analysis`, plus `.plot()` on `CauseEffectStructure`, `PhiFold`, `Substrate`, and `System`.
- Unified `Substrate(tpm, ...)` to accept `FactoredTPM` directly, accepted mixed unit labels/indices uniformly across `UnitLabels`, `Substrate`, `System`, `Transition`, `FactoredTPM`, `JointTPM`, `matching`, and `CauseEffectStructure`, added `System.from_indices` for already-indexed callers, and exposed `parallel=`/`progress=` on `System.ces`/`Substrate.ces`/`System.distinctions`/`System.all_distinctions`, `scope=` on `sweep`/`analyze_trajectory`/`System.all_distinctions`, and uniform `.df`/sequence access (`len`, iteration, indexing) across `TrajectoryAnalysis`, `SweepResult`, `LandscapeSection`, `OptimizationResult`, and `ComplexesResult`.
- Bounded LRU substrate and result registries in the MCP server (configurable via `PYPHI_MCP_MAX_RESULTS` and `PYPHI_MCP_MAX_SUBSTRATES`) with handle reuse, eviction recovery hints, and new `list_results` and `forget` tools.
- Made `CESProjection.faces` and `.edges` lazy on first access and replaced brute-force Cartesian product in `Relation._faces` with DFS intersection pruning (speeding up Figure 7 `plot_ces` views from ~11.8 s to 0.03–0.65 s).
- Unified PyPhi's research and experimental workflow drivers (`pyphi.sweeps`, `pyphi.landscape`, `pyphi.optimization`, `pyphi.estimate`, `pyphi.dynamics`, and `pyphi.analysis.analyze_trajectory`) onto a shared execution and platform layer (`pyphi._workflow`):

  - Attached `HasProvenance`, automatic `Provenance` capture (`wall_time`, `seed`), `PROVENANCE` display-tier (`repr_verbosity=4`) rendering, `ToPandasMixin`, and backward-compatible serialization to `SweepResult`, `TrajectoryAnalysis`, `LandscapeSection`, `Perturbation`, `OptimizationResult`, `SubstratePosterior`, `PhiPosterior`, `CoverageReport`, and `Analysis`.
  - Recorded full `ConfigSnapshot` objects on `TrajectoryAnalysis`, `LandscapeSection`, `Perturbation`, and `OptimizationResult`, made `Perturbation.switch_distances` honor the recorded precision, exported `CoverageReport`, `SubstratePosterior`, and `PhiPosterior` at the top level of `pyphi`, made 1-D `weight_axis` and `weight_axes` interoperable across `landscape_section`, `perturb`, and `optimize`, and added `on_unreachable=` plus eager bounds/budget/`x0`/NaN-objective validation to `optimize`.
  - Fixed one-shot iterator consumption across workflow entry points, preserved built-in quantity columns on all-skipped `sweep` and `analyze_trajectory` tables, silenced inner worker progress bars in parallel `sweep(..., progress=False)`, and added eager state/TPM/argument validation across `phi_posterior`, `simulate`, `settle`, `most_probable_next_state`, and `mean_dynamics`.

### API changes

- If joint selection among tied readings cannot certify its answer,
  PyPhi raises `UnresolvedCompositionError`. Exploratory analyses can set
  `allow_greedy_composition=True`. The result reports search effort and a
  conservative bound on the gap when a finite ceiling is available.
- A binary mask search emits `MechanismFallbackWarning` before falling back
  to exhaustive enumeration. It reports the partition count for the specified
  state. Treat it as an exception to stop before the sweep.
- Reuse checks the system fingerprint and search domain. For restricted
  or unverified inputs, pass `allow_unverified=True`. Known mismatches
  still fail. Resolved distinctions retain precision and parent links.

**Renames to match the IIT 4.0 paper**

- `pyphi.Network` → `pyphi.Substrate`; `pyphi.Subsystem` → `pyphi.System`;
  `pyphi.network_generator` → `pyphi.substrate_generator`. The old names
  (`pyphi.Network`, `pyphi.Subsystem`, `pyphi.compute`, `pyphi.jsonify`, and
  the `examples.*_network` / `*_subsystem` functions) raise an
  `AttributeError` that gives the replacement, as do `System.network` (now
  `System.substrate`), `pyphi.distance` (now `pyphi.measures.distribution`),
  `pyphi.utils.eq`, `is_positive` and `is_nonpositive` (now in
  `pyphi.numerics`), and `pyphi.models.SystemIrreducibilityAnalysis` (now
  `pyphi.formalism.iit4.SystemIrreducibilityAnalysis`, with the IIT 3.0
  result at `pyphi.models.IIT3SystemIrreducibilityAnalysis`).
- The examples from the 2014 IIT 3.0 paper (Oizumi et al., 2014) carry the
  prefix `iit3_2014_`: 1.x `fig1a()` is now `iit3_2014_fig1a_substrate()`,
  and likewise for `fig3a`, `fig3b`, `fig4`, `fig5a`, `fig5b`, `fig6`,
  `fig8`, `fig9`, `fig10`, `fig14` and `fig16`, with the systems
  `iit3_2014_fig4_system()`, `iit3_2014_fig5a_system()` and
  `iit3_2014_fig5b_system()`. Their names in `pyphi.examples.EXAMPLES`, and so
  in the MCP server's `list_examples` and `load_example`, are the same
  (`"iit3_2014_fig4"`). The 1.x names (`fig1a()`, `fig4()`, …,
  `actual_causation()`, `prevention()`) raise an `AttributeError` that gives
  the current name, and `examples.frog_example` raises one that gives
  `frog_substrate`.
- `pyphi.models.Concept` → `pyphi.models.Distinction`, `System.concept()` →
  `System.distinction()`, and `System.null_concept` →
  `System.null_distinction`; the old names raise an `AttributeError` that
  gives the replacement. The canonical query is
  `pyphi.formalism.distinction`, and `System` gains `ces()` mirroring
  `sia()`.
- The argument that picks the units of the candidate system is `subset`
  everywhere, and it is keyword-only: `System(substrate, state, subset=…)`
  replaces 1.x `Subsystem(network, state, nodes)` (`help(System)` and
  `inspect.signature` show these parameters), and `actual.events`,
  `actual.true_events` and `actual.extrinsic_events` take `subset` in place
  of `nodes` and `indices`, as do `Substrate.sia(state, subset=…)`,
  `Substrate.ces(…)`, `pyphi.analyze` and
  `pyphi.substrate.reachable_systems(substrate, state, subset=…)`. An old
  name for it (`indices=`, `nodes=`, `node_indices=`, or a third positional
  argument to `System`) raises a `TypeError` that says to pass `subset=`, and
  a string such as `subset="AB"` raises a `TypeError` instead of being split
  into one-character labels. `system.subset` and
  `system.unit_indices` read back the resolved units, so
  `dataclasses.replace(system, state=…)` keeps a system's units.
  `Transition`'s `partition` (1.x `cut`) and `noise_background` arguments
  are keyword-only. `actual.true_events` and `actual.extrinsic_events` take
  the complex as `maximal_complex=` (1.x `major_complex=`), matching
  `Substrate.maximal_complex`.
- In actual causation, `mechanisms`, `purviews` and `allow_neg` are
  keyword-only on `pyphi.actual.account` and `directed_account`, and
  `allow_neg` is keyword-only on `Transition.find_actual_cause`,
  `find_actual_effect`, `find_causal_link` and `find_mip`.
  `pyphi.actual.sia` takes `parallel=` and `progress=` and no other parallel
  option. These functions, and `pyphi.actual.account`, raise a `TypeError`
  for a keyword they do not use.
- The analysis methods `Substrate.sia`, `ces`, `complexes`,
  `maximal_complex`, `irreducible_sias` and `all_sias`, and `System.sia`,
  `ces`, `distinctions`, `mic`, `mie` and `phi`, raise a `TypeError` on a
  keyword argument they do not use, as do `pyphi.formalism.iit4.sia`,
  `pyphi.formalism.iit3.sia`, and the mechanism-level queries
  `System.find_mice`, `find_mip`, `cause_mip`, `effect_mip`, `phi_cause_mip`,
  `phi_effect_mip`, `all_distinctions`, `cause_info`, `effect_info` and
  `cause_effect_info`; for `Substrate.sia` and `Substrate.ces` the error
  suggests a close match. The mechanism-level queries accept `parallel`,
  `progress`, `chunksize` and `sequential_threshold` as their parallel
  options. The `Substrate` methods, `System.sia` and
  `System.ces` take `formalism=` with the same meaning as on `analyze`, and
  the complex-search methods also take `parallel=` and `progress=`; the
  module functions `pyphi.substrate.complexes`, `maximal_complex`,
  `all_sias` and `irreducible_sias` take `formalism=` too.
  `System.sia()` and `System.ces()` check that the system's state is
  reachable under the formalism in effect for the call, whether selected
  with `formalism=` or `config.override(...)`, and raise
  `StateUnreachableForwardsError` when it is not (unless the system was
  built with `validate_system_states` off). `System.ces(sia=...,
  distinctions=...)` raises a `ValueError` when the precomputed results
  belong to other units or another state.
  `System.distinctions(congruent=…)` is keyword-only, and
  `pyphi.conf.presets.use(formalism)` returns a context manager that applies
  a formalism's preset.
- The complex functions (`Substrate.complexes`, `maximal_complex`,
  `all_sias` and `irreducible_sias`, and the module functions of the same
  names in `pyphi.substrate`) take an optional keyword-only `candidates=`:
  `System` objects or subsets of units, given as indices or labels. A flat
  sequence such as `candidates=(0, 1)` or `candidates=("A", "B")` is one
  candidate, as in `sweep`; a string raises a `TypeError`; a `System` of
  another substrate or state is rejected, and one in a state the formalism
  cannot analyze raises `StateUnreachableForwardsError`. A system given more
  than once (as `(1, 2)` and `(2, 1)`, or as a subset and a `System`) is
  evaluated once, at its first occurrence.
- The cause-effect-structure hierarchy now matches the paper's terms: the
  old distinctions-only `CauseEffectStructure` is now
  `pyphi.models.Distinctions`, and the old `PhiStructure` (distinctions +
  relations + SIA) is now `pyphi.models.CauseEffectStructure`. "Φ-structure"
  remains the conceptual term for the cause-effect structure of a complex.
  `Distinctions` is itself a sequence of distinctions, built with
  `Distinctions(distinctions=...)`: iterate or index it directly. It has no
  `concepts` attribute (1.x `ces.concepts` raises an `AttributeError` that
  says so), and `pyphi.models.PhiStructure` raises one that gives
  `CauseEffectStructure`. `Distinctions.phis` and `.mechanisms` return
  tuples (1.x returned lists), as does the new `.purviews(direction)`.
- `pyphi.metrics` → `pyphi.measures` (most registry entries are divergences,
  and the paper says "measure").
- The IIT 4.0 implementation moved from `pyphi.new_big_phi` to
  `pyphi.formalism.iit4`, with IIT 3.0 at `pyphi.formalism.iit3` and the
  actual-causation algorithms at `pyphi.formalism.actual_causation`.
- "Partition" now always means a vertex partition and "cut" an edge cut.
  `pyphi.models.cuts` is now `pyphi.models.partitions`, and the classes are
  renamed:

  | Old name | New name |
  |---|---|
  | `Cut` / `SystemPartition` | `DirectedBipartition` |
  | `KPartition` | `JointPartition` |
  | `Bipartition` | `JointBipartition` |
  | `Tripartition` | `JointTripartition` |
  | `CompletePartition` | `CompleteJointPartition` |
  | `AtomicPartition` | `AtomicJointPartition` |
  | `KCut` / `ActualCut` | `DirectedJointPartition` |
  | `GeneralKCut` | `EdgeCut` |
  | `CompleteSystemPartition` / `CompleteGeneralKCut` | `TotalCut` |
  | `GeneralSetPartition` | `DirectedSetPartition` |

  Attributes follow (`System.cut` → `.partition`, `.is_cut` →
  `.is_partitioned`, `System.apply_cut(partition)` →
  `System.apply_partition(partition)` (also on `TransitionSystem` and
  `Transition`), `SIA.cut_system` → `SIA.partitioned_system`, and
  siblings); on IIT 3.0 results `sia.cut`, `sia.ces` and
  `sia.partitioned_ces` are `sia.partition`, `sia.distinctions` and
  `sia.partitioned_distinctions`. The 1.x names `pyphi.models.Cut`,
  `Bipartition`, `Tripartition`, `KPartition`, `KCut` and `ActualCut`,
  `System.cut` and `apply_cut` (also on `TransitionSystem`),
  `Transition.apply_cut`, and these SIA attributes (`sia.cut` on IIT 4.0
  and actual-causation results too) raise an `AttributeError` that gives the
  replacement, and the `System` card labels its partition row "Partition".
  The `Cut` replacement takes an explicit `Direction` as its
  first argument; IIT 3.0 callers should pass `Direction.EFFECT` (the IIT
  3.0 φ computation does not read the direction, so values are unchanged).
- The partition-scheme registries are renamed to describe what they yield.
  Mechanism-level: `BI` → `JOINT_BIPARTITION`, `TRI` → `WEDGE_TRIPARTITION`,
  `ALL` → `JOINT_PARTITION_ALL`. System-level: `DIRECTED_BI` →
  `DIRECTED_BIPARTITION` (and its `_CUT_ONE` and `_SEQUENTIAL`
  variants), `GENERAL` → `EDGE_CUT_ALL`,
  `GENERAL_BIDIRECTIONAL` → `EDGE_CUT_BIDIRECTIONAL`, `SET_UNI`/`SET_BI` →
  `DIRECTED_SET_PARTITION`. The generator functions in `pyphi.partition`
  follow suit.
- `System.cause_tpm` / `effect_tpm` (and the `proper_*` variants) are now
  `cause_marginal` / `effect_marginal`. The new names describe what they
  compute — the causal marginals of IIT 4.0 Eqs. 3–4, with the cause side a
  posterior over past states. Both `proper_*` marginals now return a
  `FactoredTPM`, giving multi-valued substrates a meaningful answer. The old
  names, on `System` and on an actual-causation `TransitionSystem`, raise an
  `AttributeError` that gives the replacement.

**Configuration**

- Configuration is layered into three frozen dataclasses:
  `config.formalism` (with nested `iit` and `actual_causation`
  sub-namespaces), `config.infrastructure`, and `config.numerics`. Reads use
  the layered path (`config.formalism.iit.version`) or flat lowercase
  shortcuts (`config.precision`); scoped changes use
  `config.override(...)` (reentrancy-safe, dotted-path keys accepted);
  `pyphi_config.yml` uses the nested format and is validated on load. Every
  top-level result carries a `ConfigSnapshot`, and
  `config.override(**result.config.as_overrides())` reruns the exact
  recorded computation. The config facade implements the Mapping protocol
  (iterate all leaf settings as dotted paths). A 1.x flat uppercase
  `pyphi_config.yml` raises a `ConfigurationError` that lists the 2.0
  location of each of its options, following this map:

  | 1.x flat option | 2.0 layered option |
  |---|---|
  | `IIT_VERSION` | `formalism.iit.version` (`"IIT_3_0"` / `"IIT_4_0_2023"` / `"IIT_4_0_2026"`) |
  | `REPERTOIRE_DISTANCE` | `formalism.iit.mechanism_phi_measure` (with `system_phi_measure` and `specification_measure` siblings) |
  | `CES_DISTANCE` | `formalism.iit.ces_measure` |
  | `PARTITION_TYPE` | `formalism.iit.mechanism_partition_scheme` |
  | `SYSTEM_PARTITION_TYPE` | `formalism.iit.system_partition_scheme` |
  | `RELATION_COMPUTATION` | `formalism.iit.relation_computation` |
  | `ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS` | `formalism.iit.assume_partitions_cannot_create_new_concepts` |
  | `ACTUAL_CAUSATION_MEASURE` | `formalism.actual_causation.alpha_measure` |
  | `PARALLEL_CUT_EVALUATION` | `infrastructure.parallel_partition_evaluation` |
  | `PARALLEL_CONCEPT_EVALUATION` | `infrastructure.parallel_distinction_evaluation` |
  | `CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA` | `infrastructure.clear_system_caches_after_computing_sia` |
  | `PRECISION` | `numerics.precision` |
  | `LOG_FILE` / `LOG_FILE_LEVEL` / `LOG_STDOUT_LEVEL` | removed — use `pyphi.enable_logging()` |
  | other options | same name, lowercase, under `infrastructure` |

  Reading or setting an option on `pyphi.config` by its uppercase 1.x name
  (`pyphi.config.PRECISION`) still works and raises a `FutureWarning` giving
  the lowercase name when the option kept its name. Reading or setting a
  renamed or removed option raises an error that gives what replaced it.
  Writing a misspelt option, by attribute, by dotted path
  (`pyphi.config["iit.mechanism_phi_measur"] = …`), in `config.override`, or
  in `pyphi_config.yml`, raises a `ConfigurationError` that suggests the
  closest real one; reading an unknown dotted path with `pyphi.config[...]`
  raises a `KeyError`. When `import pyphi` fails because of
  `pyphi_config.yml`, the error names the file.

- The default formalism is IIT 4.0 (2026): `formalism.iit.version =
  "IIT_4_0_2026"` with `system_phi_measure = "INTRINSIC_INFORMATION"`, which
  applies the intrinsic-information requirement (Eq. 23). System φ values
  may be lower than under IIT 4.0 (2023) where the requirement binds — in
  particular, deterministic systems compute φₛ = 0.
- Each formalism declares its compatible measures and partition schemes, and
  incompatible configurations (for example IIT 4.0 with `EMD`, or IIT 3.0
  with `JOINT_PARTITION_ALL` or `INTRINSIC_INFORMATION`) are rejected at
  configuration time instead of silently computing a different quantity. If
  you previously combined a distribution measure such as `EMD` with an IIT
  4.0 version, switch to `"IIT_3_0"` to keep the same numerical behavior.
- Every write to `pyphi.config` is checked against the other options, as
  `config.override()` and configuration files are: an item assignment
  (`pyphi.config["iit.version"] = …`), an attribute assignment, or
  replacing a layer or the `iit` sub-namespace raises a
  `ConfigurationError` when the result matches no version of IIT, and
  leaves the configuration unchanged. The message says how to change
  options together, and to switch versions it recommends the version's
  preset or the `formalism=` argument. A value of the wrong type (such as
  `pyphi.config.sia_tie_resolution = 5`) is rejected and undone the same
  way, and a partition scheme name (`mechanism_partition_scheme`,
  `system_partition_scheme`, or the actual-causation
  `mechanism_partition_scheme`) that is not registered raises a
  `ConfigurationError` listing the registered schemes; a measure or
  tie-resolution strategy that is not registered is reported the same way,
  with the closest registered name. Other values rejected when written,
  instead of failing or being ignored at compute time: an
  `actual_causation.version` that is not registered, an
  `actual_causation.alpha_measure` that version does not accept,
  `parallel_workers = 0`, an unknown `parallel_backend`, a
  `memory_ceiling_percentage` outside 0 to 100, a negative
  `memory_ceiling_bytes` (`0` keeps the caches empty), a
  `repr_max_table_rows` that is not a non-negative integer, a boolean
  `repr_verbosity`, an empty tie-resolution list, and a per-level parallel
  mapping whose `parallel` or `progress` is not a bool or whose `chunksize`
  is not a positive integer. NumPy booleans and integers are accepted for
  every scalar infrastructure and numerics option and are stored as Python
  values. Assigning to a layer
  object (`pyphi.config.numerics.precision = 6`) raises a
  `ConfigurationError` that shows the supported write.
- The presets `pyphi.iit3`, `pyphi.iit4_2023` and `pyphi.iit4_2026` (and
  `pyphi.conf.presets.by_name`) are read-only mappings, so editing one cannot
  change what `formalism=` applies for the rest of the process; they can be
  pickled and copied, and the copies are read-only too. `dict(pyphi.iit3)` or
  `{**pyphi.iit3, ...}` gives a mutable copy for `pyphi.config.override`.
  Applying a preset, directly or through `formalism=`, keeps the current
  `relation_computation`, which chooses how relations are computed but not
  their values. An `IITConfig` built with `dataclasses.replace` applies as
  given even when it equals a preset's, and
  `pyphi.config["formalism.iit"] = …` treats a preset the same way as
  `pyphi.config.iit = …`.
- PyPhi produces no log output by default: it attaches a `NullHandler` and
  no longer configures the root logger or writes `pyphi.log`. Enable
  logging explicitly with `pyphi.enable_logging(level=…, file=…)`.

**Relations**

- `relation_computation` defaults to `"ANALYTICAL"`: `ces.relations` is a
  closed-form summary that answers aggregate queries without enumerating
  relations and agrees numerically with the concrete backend. Iterating or
  indexing it raises a guided `TypeError` pointing at `.strongest(k)`,
  `.materialize()`, and the `CONCRETE` setting; use `.num_relations()` for
  the exact count (`len()` is not defined, since the count can exceed
  `len()`'s range). Plotting renders the strongest 1000 relations by
  default when the set is not enumerable.

**Serialization**

- The custom `pyphi.jsonify` layer is replaced by `pyphi.serialize`, built
  on [msgspec](https://jcristharif.com/msgspec/): every result type
  serializes through a typed, tag-discriminated schema to JSON or compact
  binary msgpack, numpy arrays are stored as their exact `.npy` bytes, and
  the cause-effect structure is normalized so distinctions are stored once
  and relations reference them by index (a phi-structure example drops from
  1.3 MB to 56 KB). The per-class `to_json`/`from_json` methods are gone.
  This is a format break: results saved with the old format must be
  recomputed.

**Values and semantics**

- φ, Φ, and α are plain floats with exact comparison semantics. Tolerant
  comparison (up to `config.numerics.precision`) is applied at the decision
  sites: the predicates in `pyphi.numerics` and the tie cascades in
  `pyphi.resolve_ties`, which cluster float keys tolerantly so candidates
  tied up to precision are co-selected regardless of iteration order.
  Structural equality on result objects is precision-aware up to
  `EQUALITY_TOLERANCE = 1e-13`, with hashes structural-only to keep the
  equality/hash contract.
- System-level φ is the paper-faithful non-negative value (the |·|⁺ operator
  of Eqs. 19–20), with the raw signed value preserved as `signed_phi` (and
  `signed_normalized_phi`) for preventative-cause visibility. The
  system-level MIP minimizes |φ|.
- Specified-state, partition, purview, and exclusion ties all follow the IIT
  4.0 S1 tie supplement: state ties escalate through φₛ to structure Φ, a Φ
  tie among relabeling-isomorphic readings reports a canonical
  representative, and a Φ tie among non-isomorphic structures yields a null
  SIA with reason `NONUNIQUE_SYSTEM_STATE`; distinction state ties resolve
  per direction to the congruent MICE and then the largest congruent
  purview; and substrate exclusion applies the recursive cascade of
  Marshall et al. (2023, Algorithm A1), so φₛ-tied candidates that overlap
  only excluded rivals are handled correctly and disjoint tied candidates
  are all accepted. Distinction bags are typed by resolution status
  (`UnresolvedDistinctions` / `ResolvedDistinctions`), so an unresolved
  tied-state pick cannot flow into relation computation unnoticed.
- A direction whose intrinsic specification is zero up to the configured
  precision short-circuits as having no cause or effect instead of
  computing through to a noise-level φₛ.
- Actual causation enforces the realization principle (Albantakis et al.
  2019): `Transition` construction raises for occurrence pairs with zero
  probability, and the analysis entry points reject observed state pairs
  impossible under the substrate dynamics. AC is configured by its own
  namespace (`formalism.actual_causation`: `alpha_measure`,
  `mechanism_partition_scheme`, `partitioned_repertoire_scheme`,
  `background_scheme`, `alpha_aggregation`) with paper-faithful defaults,
  independent of the IIT settings.
- IIT 3.0 is restored paper-faithfully: `analysis.ces` is a
  `CauseEffectStructure` under every version of IIT, so under IIT 3.0
  `System.ces()`, `analyze(..., compute="ces")` and `iit3.ces()` compute the
  SIA it embeds (`.sia`) and hold the distinctions as `.distinctions`, with
  an empty `NullRelations` as `.relations`; `len(ces.distinctions)`,
  iteration and `ces.distinctions.phis` work the same under every version.
  IIT 3.0 has no structure integrated information, so `ces.big_phi` raises
  the same `AttributeError` as `analysis.big_phi`, the structure's card
  shows no relation rows, and `Analysis.to_pandas()` and sweep rows report
  `sum_phi_r` as `NaN`. The IIT 3.0 SIA class is
  `IIT3SystemIrreducibilityAnalysis`, and its `current_state` (and the
  `current_state` column of its `to_pandas()` frame) is the state of the
  system's units, one entry per unit, as under IIT 4.0; the `IIT_3_0` preset is a complete
  formalism specification (including
  `background_conditioning="CONDITION_CURRENT_STATE"`, reproducing
  published PyPhi 1.x results on subset systems, and raw-φ mechanism MIP
  selection per the 2014 paper); and canonical reference values are pinned
  in the test suite. The EMD backend is now POT (`pyemd` is deprecated
  upstream); the two agree to machine epsilon, and the IIT 3.0 CES distance
  is reformulated as a proper non-negative optimal-transport problem that
  reproduces the published golden values exactly.
- `System.cause_info`, `effect_info` and `cause_effect_info` (1.x
  `Subsystem.cause_info` and siblings) with the configured measure are IIT
  3.0 quantities. Under IIT 4.0, the default, they raise a `TypeError` that
  points to the IIT 4.0 quantities: the intrinsic specification of a
  mechanism on `System.mic()`, `System.mie()` and
  `System.intrinsic_specification()`, and of the system on `System.sia()`.
  With an explicit `repertoire_distance=`, given as a measure or a
  registered name such as `"KLD"`, they work under every version.
- Measure arguments accept registered names (such as
  `"GENERALIZED_INTRINSIC_DIFFERENCE"`) as well as measure objects:
  `system_measure` and `specification_measure` on `System.sia`, the measure
  of `System.intrinsic_specification` and `System.partitioned_repertoire`,
  and `mechanism_measure` and `specification_measure` on the mechanism-level
  queries `System.find_mip`, `cause_mip`, `effect_mip`, `phi_cause_mip` and
  `phi_effect_mip`. Any other value raises a `TypeError`. The
  mechanism-level queries raise `MeasureNotCompatibleError` for a measure
  the active version of IIT does not define, and a `TypeError` when
  `state` is not a specified state; `find_mip` and `find_mice` raise a
  `ValueError` for a direction other than `Direction.CAUSE` or
  `Direction.EFFECT` (or their values, 0 and 1); and `System.sia` raises a
  `ValueError` for an unknown `partition_scheme`.

**Removals and smaller changes**

- Removed: `FlatCauseEffectStructure` and `flatten()`/`unflatten()`; the
  concept-style cuts machinery; the legacy `pyphi.macro` module
  (`CoarseGrain`/`Blackbox`/`MacroSubsystem`, replaced by the 2024
  framework); `DistanceResult.__array__` (use the explicit
  `DistanceResult.values_array()`); parent-object back-references on SIA
  result types (the metadata is stored directly, so equivalent results
  compare equal); and the unused Redis cache.
- Dependencies: `graphillion` (concrete relations enumeration is now pure
  Python and free-threading safe), `pyemd` (→ POT), `toolz`, `ordered-set`,
  and `igraph` are dropped. `pyarrow` is needed only for parquet files (saved
  sweep and optimization results, and `save_dataframe`) and comes with the new
  `parquet` extra.
- `import pyphi` imports submodules lazily: imports are faster, optional
  dependencies are only loaded when used, and `from pyphi import *` works
  on a base install. `pyphi.__all__` is an explicit list of the public names
  and modules, so `from pyphi import *` binds no internal modules (such as
  `log`, `cache` and `utils`) and does not rebind the stdlib names
  `warnings` and `types`; `pyphi.models.__all__` lists no private names or
  registries, `pyphi.examples.__all__` lists only the example functions and
  the `EXAMPLES` registry, and `pyphi.actual` declares an `__all__` of its
  documented functions, including `events`, `true_events`,
  `extrinsic_events`, `true_ces` and `nice_true_ces`.
  Importing PyPhi no longer creates `__pyphi_cache__/` in
  the working directory; the directory appears when something is first
  cached to disk.
- A quieter first run: progress bars appear only once a computation has run
  for a second, and the welcome message is five lines. Changing
  `distinction_phi_normalization` no longer warns that `system.clear_caches()`
  is needed, since results on existing systems follow the configuration they
  are computed under. Importing PyPhi in a notebook without ipywidgets
  prints no `TqdmWarning`, and importing POT shows none of its
  `SyntaxWarning`s.
- Errors for common first mistakes say what is wrong and how to fix it.
  Unknown node labels raise a `ValueError` listing the known labels instead
  of a bare `KeyError`, and node labels must be strings. A state-by-state
  TPM is checked for entries outside [0, 1], NaN, and rows that do not sum
  to 1 before the conditional-independence test, and the error gives the
  row and its input state; the conditional-independence error links to the
  page that explains it. An out-of-range TPM entry is reported as entered,
  with its unit and input state. `pyphi.analyze`, `pyphi.estimate_analysis`
  and `pyphi.System` raise a `TypeError` that says what to pass when given a
  `System` or an array instead of a `Substrate`. A state must be a sequence
  with one entry per substrate unit (including the background units outside
  `subset`), and a string, dict, scalar or `None` raises a `TypeError`; a
  subset that is a string or not a sequence, mixes labels with indices, or
  lists a unit twice raises an error. `System.mic`, `mie`, `find_mice` and
  `distinction` accept the mechanism and each candidate purview as node
  indices or labels in any order, as `System` does, and raise a
  `ValueError` for an unknown label, an index outside the substrate or a
  unit named twice. `pyphi.load` raises a `ValueError` that explains a file
  it cannot read (a PyPhi 1.x `jsonify` file, a file not saved by
  `pyphi.save`, a truncated or damaged `.gz` file, damaged or edited
  contents, or a file from a newer version) and gives the path in the
  error's notes. An unknown unit-function name lists the known ones, and
  `build_substrate`, `build_tpm`, `pyphi.weight_axis` and
  `pyphi.weight_axes` raise a `TypeError`, with a suggestion for a near
  match, for a keyword that none of the unit functions takes (unless one of
  them accepts `**kwargs`). The error for an under-specified connectivity
  matrix says to set `pyphi.config.validate_connectivity = False` (or use
  `pyphi.config.override`).
- `Substrate.complexes()` follows the paper's meaning of "complex" (a
  non-overlapping local maximum under exclusion); the previous
  every-irreducible-system semantics is `substrate.irreducible_sias`.

- In-memory caches now evict under memory pressure instead of freezing. Once
  resident memory reaches `memory_ceiling_bytes` (or
  `memory_ceiling_percentage`), a cache used to refuse every new entry for
  the rest of the process, so which results stayed cached was decided by whichever
  happened to be computed first. It now holds its occupancy at the level it had
  reached and admits new entries by discarding the least recently used ones. On a
  scoped cause-effect structure sweep with the ceiling binding over the last 58%
  of the work, that cut the cost of the ceiling from 1.46× the unbounded run to
  1.04×, and raised the hit rate from 72.6% to 95.5% against an unbounded 95.6% —
  while holding fewer entries and less resident memory than freezing did.

  Occupancy is measured in bytes. An entry too large to fit the whole budget is
  skipped rather than allowed to displace everything else, and a ceiling reached
  during a transient spike is re-checked and lifted if memory frees up again.

  Eviction does not lower resident memory — freeing Python objects returns their
  memory to the process allocator, rarely to the operating system. What it changes
  is which entries a fixed allocation is spent on.

  `pyphi.cache.info()` now reports `nbytes` and `evictions` alongside hits, misses,
  and entry count.
- The MCP server's always-loaded instructions now carry the gotchas reference
  alongside the primer, so the mistakes that produce wrong results — reporting φₛ
  as Φ, reading a state as big-endian, treating Φ = 0 as "no structure" — are in
  front of the assistant before its first tool call instead of waiting behind
  `get_iit_reference("gotchas")`. The primer's abbreviated version of the same
  material is removed. The other topics remain on demand.
- `pyphi-mcp install` now registers the Python interpreter it was run with
  (`python -m pyphi.mcp`) instead of a `uvx` command resolving `pyphi[mcp]`. The
  client starts the server from the environment PyPhi was installed into, with no
  `PATH` lookup and no package resolution at startup. Pass `--from
  <specification>` for the `uvx` form. Running `install` from the throwaway
  environment that `uv run --with` or `uvx` builds is refused, since a client
  could not launch it again.
- Removed the `TEMPORAL_DIRECTED_BIPARTITION` and `TEMPORAL_DIRECTED_BIPARTITION_CUT_ONE` system partition schemes. They enumerated every split in both causal directions, but no evaluation path reads a system partition's temporal direction, so the direction pairs computed identical results and the schemes were unused throughout the library.
- Campaign work units now weight their two axes by measured cost. A purview
  evaluation is charged `pyphi.cost.PURVIEW_EVALUATION_UNITS` (12) rather than
  1, which is what it costs relative to one mechanism partition, so a unit
  means the same amount of work whichever rung of the shard-planning ladder
  produced the shard carrying it. `pyphi.cost.SECONDS_PER_UNIT`,
  `units_for_runtime()`, and `runtime_seconds()` convert between units and CPU
  seconds, so `units_per_job` can be set from a per-shard runtime target.
- Renamed the measure and formalism Protocol attribute `applies_ii_cap` (and the
  formalism's `requires_ii_cap`) to `applies_intrinsic_information_requirement`,
  matching the project's terminology for Mayner et al. (2026) Eq. 23.

- `pyphi.cost.estimate_analysis` takes `subset`, `formalism`, `compute`,
  `limit`, and `scope` by keyword only. Its second positional argument is the
  state, which it accepts and does not use, so a state is never read as the
  candidate subset.
- Result cards align every key/value section to one label-column width, so
  values line up down the whole card in both the text and the HTML rendering.

- Numeric columns in display tables, such as TPMs in HTML cards and text output,
  are aligned on the decimal point.
- Result objects print their one-line compact form when nested in a list, tuple,
  or dict under IPython and Jupyter, instead of stacking full cards.
- The Analysis card's System section now names the units, the current state, and
  the specified cause and effect states ahead of the MIP.
- Result-card summary headers render as real two-column tables, so converting a
  card to plain text keeps each label paired with its value.
- The Analysis card shows a `Formalism` row only when the result was computed
  under an earlier version of IIT (`IIT_4_0_2023` or `IIT_3_0`).
  `Analysis.formalism` and serialized results record the version for every
  result. The card shows no ii(s) row for a result computed under a version
  that does not use ii(s) in φₛ.
- The Analysis card adds a "Why φ_s = 0" row when φₛ is 0 for a structural
  reason, such as a system that is not strongly connected, or when both φ_c
  and φ_e are positive but the system has no intrinsic information, as
  every deterministic system does. IIT 4.0 null results record the system's
  current state.
- A MICE whose candidate purviews are all ruled out by connectivity now records `NullResultReason.CONNECTIVITY_REDUCIBLE` instead of `NullResultReason.NO_PURVIEWS`, so its result card and `explain()` say why φ = 0 and why it has no purview. `NO_PURVIEWS` now means only an empty mechanism or an explicit purview list with no valid purview. The Reasons row of every RIA and MICE card gives each reason in plain words instead of its enum name. (#36)
- Added optional `precision` keyword support across all tolerant helpers in `pyphi.numerics` (`lt`, `eq_mask`, `positive_mask`, `round_to_precision`), optional `alphabet_sizes` support to `pyphi.distribution.unflatten`, safer `allow_pickle=False` default in `pyphi.utils.load_data`, defensive copies in measure registry `asymmetric()` methods, and registered all measure-layer caches (including a bounded k-ary Hamming matrix cache) with `pyphi.cache.registry`.
- Aligned library terminology with IIT 4.0's "unit" vocabulary across the public API, configuration, MCP server, and documentation:
  - Retired the heavy stateful `pyphi.node.Node` class into a private per-unit marginal cache on `System` (`pyphi.core._unit_factors`), exposed lightweight `Unit` values via `Substrate.units` and `UnitState` values via `System.units` (uniformly across `System` and `MacroSystem`), and exported `Unit`, `UnitLabels`, and `UnitState` at top level (`pyphi`).
  - Renamed macro grain attributes `MacroSystem.units`, `Complex.units`, `ExcludedCandidate.units`, and `Candidate.units` to `macro_units` (keeping `IntrinsicUnitsResult.units`).
  - Renamed `NodeLabels` → `UnitLabels` (default labels `u0`, `u1`, …), `node_labels` → `unit_labels`, `node_indices` → `unit_indices`, `NodeIndex`/`NodeIndices` → `UnitIndex`/`UnitIndices`, `n_nodes` → `n_units`, `from_nodes`/`to_nodes` → `from_units`/`to_units`, `state_by_node` → `state_by_unit`, `causally_significant_nodes` → `causally_significant_units`, `permute_nodes` → `permute_units`, `fmt_nodes` → `fmt_units`, and config option `single_micro_nodes_with_selfloops_have_phi` → `single_micro_units_with_selfloops_have_phi`.
  - Updated `pyphi.serialize` to write the new `unit_*` / `macro_units` schema fields while continuing to decode format v1–v3 saved files seamlessly.
- Made `pyphi.config.parallel = True` work uniformly as a master switch by defaulting the five recommended parallel levels (`complex`, `distinction`, `partition`, `purview`, `macro_system`) to `{"parallel": True}` (while keeping `parallel=False` off by default).
- Unified `parallel=` and `on_unreachable=` across `sweep`, `analyze_trajectory`, `landscape_section`, `optimize`, and `phi_posterior` (renaming `analyze_trajectory(..., unreachable=)` and `phi_posterior(..., on_unreachable="record")` to `on_unreachable="skip"`).
- Removed `ConfigSnapshot.as_kwargs()` and `FormalismConfig.as_kwargs()` (which dropped colliding fields like `version`); pass `config.override(snapshot)` directly or use `snapshot.as_overrides()`.
- Added `TrajectoryAnalysis` JSON/msgpack/parquet serialization and display cards, plus `config.infrastructure.repr_max_table_rows` (default `50`) to cap large distinction/result tables in display cards.
- Mixed-alphabet $k$-ary partition normalization now weights each severed directed edge $a \to b$ by $\log_2 k_a$ bits (the source/earlier-in-time unit's alphabet capacity, generalizing Marshall et al. 2023 Theorem 1). Binary and uniform-$k$ MIP selections are unchanged.
- Added `SIGNED_NORMALIZED_PHI` after `NORMALIZED_PHI` in IIT 4.0's default `sia_tie_resolution` to distinguish cuts that clamp to zero. `pyphi.landscape` and `pyphi.optimize` (for signed or callable objectives) disable `shortcircuit_sia`. If cuts of different weights still tie, `signed_phi` can depend on unit order.
- Rejected `INTRINSIC_INFORMATION` as `mechanism_phi_measure` at configuration time (`ConfigurationError`); it remains valid as `system_phi_measure` and `specification_measure`.
- Restored smallest-$|\Phi|$ MIP selection for legacy IIT 3.0 while keeping `sum_small_phi` signed, and aligned `SIA.__bool__` / `Complex.__bool__` to `numerics.is_positive(phi)`.
- Canonicalized `potential_purviews` ordering to `(len(p), p)`, matching distinction identity to a transitive structural key without repertoires, and `MatchingResult.subsequence_max` to pool windows of equal length (replacing `subsequence` with `window_length` and `gap_by_length`).
- `MacroSystem.from_micro` and `macro_tpms` now reject micro histories containing zero-probability transitions (`TransitionUnreachableError`), `is_intrinsic_unit` raises `ValueError` when `unit.micro_grain > bounds.max_micro_grain`, `PerceptualSystem` rejects uncovered environment-to-system inputs, and `timescale.run_tpm` explicitly requires binary state-by-node TPMs.
- Froze core IIT models (`SystemIrreducibilityAnalysis`, `Distinction`, `StateSpecification`, and all partition classes) via `pyphi.models.frozen.Frozen` with read-only cut matrices and canonical `EdgeCut` ordering.
- Established a single state-label coercion boundary across `System`, `serialize`, `sweep`, and `campaign` so non-zero-based or reversed integer alphabets like `(1, 2)` and `(1, 0)` never double-decode.
- Harmonized ordering (`<`/`<=`/`>`/`>=` raise `TypeError` across unrelated result types), equality (`ANALYTICAL` == `CONCRETE` structures, unit labels excluded from IIT 3.0 & AC SIA equality/hashing, `-0.0` == `0.0` hashing in `JointTPM` and `np_hashable`), `bool(ces)` (distinction presence), and `CauseEffectStructure.diff()` ΔΦ headlines.
- Removed dead modules, assets, and unused config options: `pyphi/data/partition_lists/` (−1.55 MB raw / −34.7% wheel), `pyphi/compositional_state.py`, `DeepChainMap`/`AttrDeepChainMap`/`ArrayLike`, unused `_factored_backends*.py`, `redis.conf`/`CACHING.rst`/`caching` extra, dead AC `background_scheme`/`alpha_aggregation` config fields and registries, `actual.nice_true_ces`, and `PhiFormalism.partition_scheme`.
- Raised minimum versions of PyPhi's core and optional dependencies to floors verified by the test suite on Python 3.13, added `.git_archival.txt` with `export-subst` for source-archive versioning, and removed deleted files from sdist allowlists.

### Config

- `formalism.iit.background_conditioning`: how background units enter cause
  repertoires — `"CAUSAL_MARGINALIZATION"` (IIT 4.0 Eq. 4, the default) or
  `"CONDITION_CURRENT_STATE"` (background fixed at its observed state, the
  PyPhi 1.x convention). Actual causation is unaffected by this option; its
  background rule is `formalism.actual_causation.background_scheme`.
- `formalism.iit.shortcircuit_distinctions` (default on): skip the remaining
  MICE search when a distinction is already known reducible; set to `False`
  for exact selection margins and complete ties. Likewise
  `shortcircuit_sia=False` now also disables the sweep-level short-circuit,
  so margins are exact everywhere.
- `infrastructure.validate_config` (default on): eager cross-field
  validation of configuration combinations, applied on every write to
  `pyphi.config`, on `override()`, on YAML load, and at import time for
  `pyphi_config.yml`.
- `infrastructure.repr_max_table_rows` (default 50): collection tables in
  result displays truncate with a `… N more` indicator.
- Parallel dispatch thresholds are returned to measured per-item costs:
  `parallel_partition_evaluation` 1024 → 64,
  `parallel_mechanism_partition_evaluation` and
  `parallel_relation_evaluation` 1024 → 8192.

### Optimizations

- The joint search counts fixed readings once, shares work across density
  thresholds and can branch on the number of readings that reach a threshold.
  It certifies the larger relation sum on the shifted seven-unit majority ring
  within the original search budget.
- For large binary mechanism searches, integer likelihoods detect unchanged
  products and remove common per-link losses from near-uniform masks.
  Tied states can share a certified zero selection while retaining their
  own evaluations and diagnostics.
- Small purviews share pointwise intrinsic specification computations within
  a mechanism and direction. Each retains its own states, ties and runner-up.
- Tied states share one immutable family. Large cause families keep
  only the tied scores and raw runner-up from the specification search.
  Identical cause tables can share storage even with dense connectivity.
  Every declared connection still participates in partition search. (#161)
- Close IIT 4.0 partition comparisons reuse exact conditional means and
  repeated likelihood products. Binary TPM conversion sums both letters
  in column order while gathering adjacent columns together. (#143)

- Removed a configuration-write overhead that serialized the entire config
  to disk on every `config.override` and config assignment. Hot paths that
  mutate config — essentially the whole compute pipeline — are ~60–300×
  faster; the full golden suite dropped from ~13 minutes to ~13 seconds.
- The cause-side Bayesian inversion (IIT 4.0 Eq. 4) evaluates as a greedy
  sum-product contraction over the factored TPM's dependence structure
  instead of materializing the joint likelihood over all substrate units,
  making small systems embedded in large sparse substrates tractable on the
  cause side. Densely coupled substrates whose contraction would exceed the
  intermediate-size limit raise `IntractableCauseInversionError` instead of
  exhausting memory.
- The repertoire kernel cache and potential-purview cache are keyed on a
  label-free content fingerprint of the system's mathematics rather than
  object identity: mathematically equivalent systems (reconstructed copies,
  relabelings, same-topology sweeps) reuse each other's results, with
  entries still released when their systems are garbage-collected.
- The specified-state computation no longer materializes the full state
  space: vectorized winner/tie selection and a running-mean unconstrained
  repertoire drop memory from 2ⁿ full repertoires to one, and infeasible
  requests fail immediately with the estimated cost.
- `Substrate.potential_purviews` accepts `max_order`, bounding the purview
  enumeration itself; scoped campaign planning derives the bound from the
  scope, removing the dominant planning cost on large substrates.
- Parallel dispatch now engages whenever the chunker would produce more than
  one chunk, chunk counts are floored at the worker count, and
  heterogeneous sites pack chunks by estimated cost — measured 2.5–4×
  faster partition and purview evaluation in the affected regimes. The
  per-item config-snapshot hash is computed once at dispatch
  (relation-candidate evaluation ~250× faster sequentially).
- Macro TPM construction caches its mapping-independent intermediates per
  substrate (`cache_macro_construction`), so grain-search candidates that
  differ only in their mapping reuse the expensive construction prefix; the
  per-unit loop also hoists its invariants.
- Smaller wins: system-level partition evaluation builds the induced cut
  system once per partition (not per direction) and computes
  `intrinsic_differentiation` once per direction (not per partition);
  measure-shape classification is memoized per measure; `purview_units` is
  cached per analysis; AC `PRODUCT` repertoires share the kernel cache with
  the unpartitioned path; `dynamics.simulate` samples by inverse CDF (~120×
  faster per step); and serialized binary substrates store only the
  on-probability slice of each factor (about half the file size).

- The cache memory check no longer builds a new `psutil.Process` on every call.
  It runs on every cache miss, and constructing the handle cost about ten times as
  much as reading resident memory from an existing one: 14.5 µs per call against
  1.4 µs. On a scoped cause-effect structure sweep making 1.3 million misses, that
  was 19 seconds of a 208-second run, and the share grows the more the cache
  misses. The handle is now reused, and rebuilt after a fork.
- `FrozenMap` now compares itself to another `FrozenMap` by comparing the two
  underlying dicts directly. The equality it inherits from `Mapping` first
  rebuilds a dict from each operand one key at a time, which every cache lookup
  pays for on a hit — 18.4 million times while unfolding the distinctions of a
  6-unit system. Comparison against any other kind of mapping still uses the
  inherited equality, so comparing a `FrozenMap` to a plain dict behaves as
  before. Unfolding the IIT 4.0 Fig 6D distinctions is about 9% faster.
- Non-binary EMD no longer reloads its Hamming ground-distance matrix from the joblib filesystem cache on every call: matrices for small state spaces are memoized in memory, mirroring the precomputed binary path.
- The mechanism-MIP search no longer builds every candidate partition before
  evaluating any of them. The search stops at the first reducible partition, but
  the full set was constructed up front regardless of where it stopped: for a
  fully connected 6-unit system, 31.9 million partitions built to evaluate 4.4
  million, with the full-system pair alone holding a list of 2.2 million
  partition objects. Partitions are now built one at a time as the search
  consumes them. The total, which the search needs in order to tell an
  exhaustive pass from one that stopped early, comes from
  `pyphi.cost.partition_sweep_count`; it is memoized. Unfolding the distinctions
  of the IIT 4.0 Fig 6D system takes 187 s rather than 233 s and peaks at 0.8 GiB
  rather than 2.0 GiB, with every φ, MIP, specified state and partition margin
  unchanged.
- `pyphi.combinatorics.num_subsets_larger_than_one_element` is no longer memoized,
  and so no longer carries `cache_info()` / `cache_clear()`. It evaluates
  `2**n - n - 1` in about 109 ns, against roughly 250 ns for the cache lookup that
  was wrapping it, so caching it cost more than it saved.
- Passing more than one iterable to `map_reduce()` no longer disables cost sampling. Multi-iterable workloads are now sampled on zipped argument tuples, so they get a cost-based chunksize instead of the previous silent fallback to one item per chunk (which dispatched one future per item) and stay sequential when the sampled cost is too small to amortize dispatch.
- The cost sampler that chooses a chunksize for `map_reduce()` no longer discards the results it computes: when collection order is unconstrained (no `ordered=True` and no short-circuit predicate), the sampled items' results are folded into the output instead of being computed a second time.
- The process scheduler now hashes the configuration snapshot only when chunks are actually submitted to worker processes. `map_reduce()` calls that resolve to sequential execution no longer pay the ~1 ms snapshot-hashing cost per call.
- `unconstrained_forward_cause_repertoire` and
  `unconstrained_forward_effect_repertoire` are no longer memoized:
  `intrinsic_specification` requests each `(mechanism, purview)` pair once, so
  their caches stored entries that were never read back. The per-state loop
  that carries the real cost keeps its own caching one level down, in
  `effect_repertoire`. No computed value changes.
- Extend exact separable mechanism MIP search (`pyphi.formalism.iit4._separable_mip`
  and `_mechanism_mip`) via direction-aware routing to support up to 10 source
  units and 16 target units (`MAX_SOURCES = 10`, `MAX_TARGETS = 16`: up to 10
  purview × 16 mechanism on cause, or 10 mechanism × 16 purview on effect),
  cutting 2→11 exact cause/effect searches from `39.7–47.8 s` scalar fallback to
  `14–16 ms` while preserving exact scores, ties, and margins.
- Analytical `distinction_importance()` and `sum_phi_by_distinction()`
  compute all contributions in one pass per sorted overlap group.
  Concrete rankings share the strengths of the stored relations across all
  members together, respecting degree filters. Both backends preserve
  ties between symmetric contributions.
  Rounding once after summing can change the last bit of a score and
  the order of closely ranked distinctions.
- Factor `subset_minima` into `pyphi.formalism.iit4._kernels` and use it in
  `_separable_mip.Search` (`n_sources >= 8`) to compute scale-padded per-block
  lower bounds across all source partitions, refining only partitions whose block
  relaxation admits a nonpositive reduced cost (cutting strict 10×10 full
  Dinkelbach steps from 78.48 ms to 7.43 ms on cause and 47.19 ms to 7.12 ms on
  effect while preserving exact row bounds on all competitive partitions).
- Add keyword-only `max_blocks` pruning to `pyphi.combinatorics.set_partitions`
  (re-exported as `pyphi.partition.partitions`) so `all_joint_partitions` stops
  generating mechanism partitions with more than `len(purview) + 1` blocks
  (cutting an 11-unit mechanism over a 1-unit purview from ~2,150 ms to ~21 ms),
  and deduplicate `JointPartitionTable`'s binary cut-weight reciprocals into a
  single `inv_binary_max_phi` array computed via `np.bitwise_count` without
  allocating `2^n` subset lookup tables.
- One-step macro TPMs keep only the input axes used by each unit's
  constituents. This reduces time and memory on sparse substrates. When
  the units cover the substrate, cause and effect reuse one contraction
  after checking that the observation is reachable.
- Screen and confirm reducible complete cuts before invoking exact mechanism MIP
  search when `shortcircuit=True` (`pyphi.formalism.iit4._mechanism_mip`),
  allowing reducible pairs (such as an all-tied 10×8 `find_mip` on a specified
  state, dropping from ~95 ms to 11 ms on cause and 1,055 ms to 10 ms on effect)
  to return directly without running the partition search or hitting table
  overflow.
- Optimized `pyphi.conf` layer construction, cross-field constraint checks, snapshot diff/export, and multi-field `config.override` coalescing (~2–6.6× faster on overrides and `InfrastructureConfig` init, ~21× faster on `ConfigSnapshot.diff`), added an `O(1)` lookup path for `UnitLabels.__contains__`, and fast-pathed boolean matrices in `pyphi.validate.connectivity_matrix`.
- Composition checks each tied analysis for congruence once, avoiding quadratic
  work when many states tie for one purview. When the only alternatives were
  copies of one reading, `ces.distinctions.resolution_method` now reports
  `"unique"` instead of `"equivalent"`.
- Accelerated `System.apply_partition` by reusing validated immutable fields and skipping redundant full-substrate `state_reachable` checks on every cut (rechecking only if background conditioning changed), and cached `__hash__` on `Substrate`, `System`, and `MacroSystem`.
- Extracted substrate candidate-search and complex condensation helpers into `# pyright: strict` `pyphi/_substrate_search.py`, deduplicated `Substrate.plot()` onto `pyphi.visualize.connectivity.state_by_state`, fixed `Direction.BIDIRECTIONAL.flip()` to raise `ValueError`, fixed nondeterministic mechanism ordering in `iit3.evaluate_partition`, fixed progress-bar totals in `_evaluate_candidates`, simplified `pyphi/deferred/deferred_import.py`, and enabled `# pyright: strict` across `pyphi/formalism/iit3/__init__.py` and root utilities.
- Add a bounded repeated-score replay (`pyphi.formalism.iit4._mechanism_sweep`)
  for crowded exact binary mechanism-MIP overflows (`TooManyPartitions`) in
  direct calls outside the tabulated partition limit under the default
  `("NORMALIZED_PHI", "NEGATIVE_PHI")` tie-resolution keys. The replay supports
  up to 6 units per side, 8,192 distinct probability products, and 4,096 final
  ties (falling back to the general search on subnormal products, deferred MICE
  overflows, or exceeded limits) while preserving exact scores, short-circuit
  stopping, tie sets, and margins.
- Improve system partition search on binary feedback cycles under
  `mip_search="UPPER_BOUND"`. PyPhi tries additional three-block cuts
  and keeps the better normalized score. The search remains approximate.
- Compute ordinary enumeration order for separable mechanism MIP candidates and
  exact system-MIP partitions directly via shared linear partition keys
  (`pyphi.partition._k_partition_key`), removing target-side partition tables
  built solely for ordering, and replace `last_partition` enumeration with a
  closed form. Eliminates major cold-start and peak-memory overhead (3→10 cold
  cause `1,153 ms → 45 ms`, `+40 → 2.5 MiB` peak; 9→7 public cause `87.59 s → 25 ms`),
  preserving exact partition order across all joint and system partitions.
- Keep crowded near-tied exact system-MIP searches in the emitter DP solver (`pyphi.formalism.iit4._system_dp`) by bracketing the runner-up via feasible single-spared-edge cuts, streaming cause-path backtracking, packing candidate rows, and growing the local collection budget up to a hard cap instead of falling back to exhaustive streaming.
- When a full factor contraction would exceed the table size limit, PyPhi
  tries a second elimination order before declining the calculation. The
  new order considers two consecutive products at each step. Existing
  successful orders and the memory limit stay the same.
- Speed up planning for factored repertoire and specified-state calculations
  on sparse systems by updating only the variables affected by each elimination.
- Retuned default parallel thresholds for complexes, distinctions, and purviews, kept `find_mice` on the fast table kernel when a purview sweep stays below its parallel threshold, throttled `LocalProgressBar` redraws, reused `ThreadPoolExecutor` pools per `(pid, workers)` in `LocalThreadScheduler`, cached default cgroup CPU-budget reads per PID, and fixed explicit `backend="auto"` and `parallel=None`/`progress=None` override handling.
- Add an exact subset-complement mechanism MIP search
  (`pyphi.formalism.iit4._few_targets_mip`) for pairs with one or two targets
  (one or two purview units on effect, or two mechanism units on cause) and up to
  16 source units, solving Dinkelbach steps in `O(s 2^s)` time and `O(2^s)` space
  instead of enumerating source set partitions (cutting 11→2 searches from
  `38–41 s` scalar fallback to `18–22 ms` and 16→1 from `36 s` to `62–63 ms`)
  while preserving exact scores, ties, and margins.
- Compute exact mechanism partition margins lazily in
  `pyphi.formalism.iit4._mechanism_mip` using the shared `_kernels.Neighbors`
  view and `_kernels.partition_margin` helper, stopping rival partition
  materialization and evaluation as soon as a zero margin is established while
  preserving all exact tie sets and positive margins.
- Compute the exact system partition margin without constructing every near-tied cut. After selecting the minimum partition and its runner-up, the search stops checking the margin as soon as an evaluated competitor establishes a zero gap.
- Construct macro transition tables faster when the input fixes a single
  micro state. This includes individual binary units with either convention
  for the OFF and ON labels.
- One-step macro units that use no background inputs now check for a
  common predecessor and skip the background average. Unused source
  groups copy a single probability to both rows. This avoids rounding
  in repeated averages and lets compact tables with more than 32 input
  axes use the same construction.
- Accelerated `pyphi.matching` core kernels while preserving bit-identical output: vectorized `build_triggered_tpm` and `TriggeredTPM.to_pandas()`, cached per-mechanism marginals on `TriggeredTPM`, replaced the O(m²) `math.fsum` suffix loop in `accumulate_mean_weighted_minimum_among_subsets` with an O(m) exact Shewchuk reverse sum (~21× faster at m=2000), replaced per-window `frozenset` allocations in `MatchingAnalysis.matching()` with incremental integer stimulus-bitmask scanning, and trimmed active DP slices with warning-free overflow guards in `pyphi.matching._overlap`.
- Vectorized TPM conversions in `pyphi.convert` (`be2le_state_by_state`, `state_by_state2state_by_unit`, and `state_by_unit2state_by_state` — ~100–430× faster at 8 units), cached `utils.np_hashable.__hash__`, simplified `numerics.positive_mask` (~12× faster), and eliminated per-call registry scans in `pyphi.measures.ces.emd_ground_distance`.
- Vectorized `substrate_generator` factored TPM construction, extended the sparse factored fast path to `functools.partial`-wrapped built-in unit functions (including `ising.probability`), and vectorized `weights.potentiate_laterals` and `weights.separate_weights`.
- Accelerated `automorphism` (`substrate_automorphisms`, `substrate_canonical_form`, `are_substrates_isomorphic`) using directed 1-WL color refinement, connected-first shell-maximal backtracking, and representation-independent rounded essential-factor comparison without materializing `2**n` joint arrays; added discrete node-profile bucketing to `are_structures_isomorphic`.
- Vectorized `ac_2019_three_candidate_election_substrate()` using compact per-unit factors (~50× faster, bit-identical TPM and connectivity).
- Replaced quadratic overlap-clique, conflict-detection, and exclusion-record scans in `pyphi.condensation` with linear inverted-index union-find, `Counter`-based conflict partitioning, and pre-filtered inverted lookups, and avoided temporary set allocations in cascade coverage filtering.
- Cached `EdgeCut.__hash__`, added direct `num_connections_cut()`, `cuts_connections()`, and contiguous `lex_key()` fast paths across partition classes, simplified `MICE.damaged_by_cut()` via `cuts_connections()`, and added exact-type fast paths in `cmp.numpy_aware_eq()` and `StateSpecification.is_congruent()`.
- Generate distinct directed system partitions in bounded batches and skip invalid mechanism–purview block assignments before constructing objects. Preserve the order and representatives of cuts.
- Add a certified `O(n 2^n)` receiver-cut direct table in
  `pyphi.formalism.iit4._system_dp` (for 3 to 16 units under default collection
  caps): when a per-receiver lower-bound relaxation certifies in both directions
  that every partition through the runner-up threshold either disconnects whole
  receivers or spares a single external link, score those two families directly
  in exact directed partition order. Solves the crowded noisy maximizer at `n=14`
  (16,565 relevant rows, exceeding the 16,384 DP backtracking cap) in ~0.7 s and
  `n=16` in ~4.0 s with unchanged caps while matching every ordered row, tie, and
  runner-up.
- Accelerated `combinatorics` and `relations` closed-form queries: bitmask-encoded `combinations_with_nonempty_intersection` (with `required_prefix` support), exact incremental `_update_bitmask_closure`, inverted-bit-index Möbius inversion (~5× faster density sweeps), incremental bitmask `AnalyticalRelations.strongest`/`max_phi`, symmetric NumPy `binding_matrix` (~3× faster), multinomial unordered-tuple `sum_phi_moment` (~3× faster at `k=3`), and direct incident-only `AnalyticalFoldRelations.strongest` and `materialize` (eliminating exponential scans of non-incident parent relations).
- Accelerated `partition._cut_matrices` (~10× faster by hoisting triangle indices) and `partition.wedge_tripartitions` (~2.3× faster by filtering compressible/duplicate tuples before model allocation).
- Raise the exact separable mechanism-MIP cap in
  `pyphi.formalism.iit4._separable_mip` from 9 to 10 units per side
  (`MAX_UNITS = 10`, covering up to 115,975 set partitions) by caching interned
  block tuples, reducing terms once per target and mask, gathering rows in
  4,096-row batches (`_BATCH_ROWS = 4096`), releasing per-purview bound arrays
  after ordering, and rejecting source partitions where at least two blocks must
  go unused (`_can_assign`) before descending. The positive-factor,
  tie-resolution strategy, and `MAX_COLLECTED = 4096` candidate limits remain
  unchanged.
- Optimize batched row-bound gathers and cause-side detour checks in
  `pyphi.formalism.iit4._separable_mip`: gather targets contiguously via
  `np.take(costs.T, masks.T, axis=0).transpose(1, 2, 0)` and compute cause-side
  same-block detours from the first-target minimizer (`alternatives.min(axis=0)`),
  cutting the 70-case 10-unit guarded harness by ~13% (`48.3 s → 42.0 s`) with
  bit-identical results.
- Speed up IIT 4.0 cause searches over many binary purviews by sharing
  the input averages for each mechanism unit. The search keeps the same
  order of operations as evaluating each purview separately.
- Consolidate IIT 4.0 cut-weight and subset-weight calculations across
  `pyphi.formalism.iit4` (`_kernels`, `_system_mip`, `_system_dp`,
  `_separable_mip`, and `_upper_bound_mip`) onto shared `np.bitwise_count` and
  linear doubling helpers (`binary_source_weights`, `subset_weights`, and
  `mixed_cut_weights`), removing cached `_bit_counts` lookup tables and Python
  bit-count loops while preserving exact `math.fsum` summation order across
  mixed alphabet sizes.
- Slice large dense-binary padded effect products in
  `pyphi.formalism.iit4._effect_purviews` across leading output coordinates
  whenever the unpadded binary product fits within `_MAX_PRODUCT_ENTRIES`
  (`1 << 22`), and prepend output axes so each inner multiplication operates on
  contiguous rows before transposing back after `mean(axis=0)`. Preserves exact
  bitwise parity with direct per-purview evaluation while speeding dense 8–10
  unit effect purview preparation `3.5×–5.4×`.
- For full contractions of up to twelve variables, PyPhi now finds a
  feasible elimination order whenever one fits the table size limit.
  It searches subsets only after both inexpensive ordering rules fail.
- Reduce temporary memory in sparse cause calculations. Prescribed states
  now require one logarithm per eliminated variable. For binary units, a
  direct comparison finds the top two scores without copying the score table.
- Improved initial Dinkelbach ratio seeding in the exact IIT 4.0 system MIP DP
  solver (`pyphi.formalism.iit4._system_dp`) by evaluating both one-way
  bipartition orientations (`A → B` and `B → A`) alongside two-way bipartitions
  in a single reused buffer, accelerating convergence on asymmetric and dense
  systems with identical exact results and zero additional peak memory.
- Temporal macro units built from one-step units now track the sequences of their constituents' outputs. Reading three successive majorities on five sites requires eight histories per starting state in place of 32,768. Black boxes that read only the final frame can skip storing earlier frames. Both directional TPMs retain the full micro transition law. Temporal construction also delays rounding extremely small probabilities until after grouping outputs and averaging over starting states. This can restore a transition previously rounded to zero. Regrouping can change the final bits of other probabilities, so check close ties when reproducing a result.
- Speed up exact IIT 4.0 mechanism partition searches with three targets
  and ten to sixteen sources. For effects, the targets are purview units.
  For causes, they are mechanism units.
- Exact IIT 4.0 mechanism partition searches with 11 to 16 binary sources and
  4 to 16 binary targets (`pyphi.formalism.iit4._mask_mip`) can now skip most
  cuts via disjoint retained-source bitmask bounding on the second normalized
  score (with a linear-time cause-side early-stop prefix screen and 64-row
  probe) while retaining exact ordinary scoring, ties, and partition margins,
  and falling back cleanly to the general search when too many cuts compete.
- Optimized visualization projection and layout kernels: replaced O(D³) transitive reduction in `_inclusion_order` with bitmask-accelerated O(D²/w) reduction (~10× faster at 255 distinctions), replaced O(m²) per-atom `ScaledSum` loops in `_pair_sums_closed_form` with a bit-identical O(m) single-pass guard-bit prefix sum (~52× faster at m=600, O(1) after saturation), vectorized pairwise Jaccard distances in `_mice_distance`, and vectorized `Substrate.plot()` state-by-state TPM construction.
- **Per-unit factor tables (`System.sia`, `find_mip`):** Precomputing each unit's $2^m$ cut factors lets vectorized table lookups score millions of partitions directly instead of rebuilding repertoires from scratch (6u SIA: `35.5 s → 128 ms` first call / `17–44 ms` warm; 7u: `5.15 min → 298 ms`).
- **Exact $O(4^n)$ Dinkelbach–DP & lower-bound pruning (9–20 unit SIA):** Decomposing directed set partitions by the union $E$ of output-severed parts makes $\varphi_c$, $\varphi_e$, and $K$ additive over blocks, solving exact system MIPs (with ties, runner-up, and partition margin) via Dinkelbach's method and subset-partition DP in $O(4^n)$ worst-case time instead of super-exponential $B_n(3)$ while a certified per-unit lower bound prunes >90% of emitting subsets $E$ upfront and high-bit slice factoring bounds split memory across `uint32` masks (`10u: 0.45 s`, `12u / 3.78B cuts: 1.4 s`, `14u / 420B cuts: 4.3 s`, `16u / 54.3T cuts: 20 s`, `17u / 650T cuts: 100 s`, `18u / 8.05Q cuts: 4.5 min` at 732 MB RSS on a single core, with flat ~40 MB row-budgeted streaming as fallback up to 20 units).
- **Separable Dinkelbach bounds, 2-block pruning, shared effect factors & `MacroSystem` kernels:** Fixing the source-side partition makes φ additive over target units; Dinkelbach fractional programming warm-starts over 3-column 2-block partitions before lazily building the full set-partition tensor, pruning losing purviews early via certified runner-up cutoffs and filtering `collect()` rows from converged Dinkelbach bounds (`(8, 8)` 2.54B-partition pairs in `207–269 ms`), while `find_mice` shares per-unit effect factors in direct arithmetic order (`_effect_purviews`) and single-pass cause likelihoods, defers `intact_factors` behind exact column-0 total-cut upper bounds $\varphi(\theta_{\text{total}})$ (pruning 49% of dense-system searches), caches binary normalizers, defers `JointPartition`/`beyond()`/`evaluate_partition` on losing purviews, scores `resolve_congruence` directly over per-atom densities, and extends all exact factor-table kernels to `MacroSystem` (cutting 8-unit ring CES `177 s → 20 s`, 9-unit ring CES to `71 s`, 7-unit ring `36 s → 6.8 s`, 7-unit dense `84 s → 14 s`, 6-unit Fig. 6D CES `16.5 min → 4.6 s` warm / `6.4 s` cold, and 6-unit coarse-grained `MacroSystem` SIA / CES to `63 ms / 2.5 s`).
- **Factor-product and variable-elimination repertoires:** `forward_cause_repertoire` multiplies per-mechanism factors directly and `unconstrained_forward_effect_repertoire` eliminates mechanism units greedily one by one, replacing the 16-unit state-count ceiling with an array-size guard.
- **Compact parent-only `FactoredTPM`:** Storing each unit's factor strictly over its parents in owned read-only buffers lifts NumPy's 64-dimension storage cap (100-unit build in `10.6 ms`) and speeds 63-unit row lookups `157×`.
- **Boolean variable elimination for reachability & closed-form cost counting:** `validate.state_reachable` contracts boolean support indicators over sparse parent scopes (`26u: 14.8 s → 2.21 ms`, `6,680×`, avoiding underflow); `estimate_analysis` counts built-in partitions via closed-form sums over Stirling numbers (`10u: 67.9 s → 2.79 ms`, `24,400×`).
- **Closed-form matching, richness & differentiation:** Replaced relation enumeration and $2^K$ inclusion–exclusion with distinction algebra, overlap-only corrections, and subset-count tables (`Perception.richness` `386×`, `analytical_differentiation` `2,130×` at $K=16$, plus exact analytical `exact_matching` in `314 ms` at 256 stimuli).
- **Step-by-step macro contraction & hot-path trimming:** Contracting multi-step ($\tau > 1$) macro sequence distributions one step at a time cuts 10-unit runtime `277×` and peak RAM `58×` (with content-fingerprint macro φₛ memoization); cached `Provenance` environment lookups (`108×` per call, captured for winners only), bitmask `block_reducible` (`9.5×`), amortized cache eviction, and hashed campaign stride keys remove constant-factor overhead.
- Avoid large intermediate tables when checking whether a factored TPM can
  produce a state. PyPhi tries constant inputs first and searches partial
  assignments when a Boolean elimination step would exceed 4,194,304 cells.
  Cause marginalization also skips averaging over background inputs that
  cannot affect any retained factor. Impossible observations still raise.
- Eliminated redundant work and memory allocations across experimental workflow drivers:

  - Reused `maximal_complex` SIA and excluded-candidate results in `phi_posterior` (both per-draw evaluation and reference-complex margin screening), cutting unscreened and screened SIA evaluations by up to ~50% with bit-identical results.
  - Eliminated the 3× `(1 - p_on, p_on)` stack allocation in binary `SubstratePosterior.edge_probability`, and streamed sequential `phi_posterior` draws lazily in `O(1)` substrate memory.
  - Replaced per-step NumPy allocations in factored `dynamics.simulate` with a direct flat-buffer `O(N + E)` stepper (~3× faster, bit-identical to `joint_tpm`), replaced the 4-D array in `dynamics.mean_dynamics` with an `O(timesteps * n_units)` streaming accumulator with deterministic `parallel=`/`progress=` support via `SeedSequence`, and memoized state coercion plus `.take()` table gathering in `analyze_trajectory` (~6.8× faster on 50k-step trajectories).
  - Added ASV benchmark coverage for all workflow drivers in `benchmarks/benchmarks/workflows.py`.

### Fixes

- Both IIT 4.0 presets refine close partition comparisons from the underlying
  probabilities. For a fixed state, a positive minimum counts however small
  it is. A single zero cut establishes reducibility. Disable
  `shortcircuit_sia` for the full sweep and a margin when a rival exists.
  If a refined nonzero loss or gap cannot be represented on output,
  PyPhi raises `FloatingPointError`. Ising generation preserves symmetry
  under input permutations. Small macro systems use more accurate averages.
- Preserve rare binary letters and weak causal dependencies in inferred
  connectivity and dynamic Bayesian network exports. Reject changes of
  support during factorization and time iteration.
- Matching validates stimuli, units and parent indices, preserves rare
  responses and uses a relative probability test for triggering. Short
  lags on large state spaces propagate response rows directly.
- Workload checks cover unrestricted Composition when a state tie escalates
  and per-cut work under IIT 3.0. Full structures can reuse the mechanism
  sweep. Campaign weights account for competing specified states. MCP tools
  share search allowances and check concrete relation size before expansion.
- Local process workers divide the percentage-based cache allowance after
  subtracting parent resident memory. Explicit byte thresholds remain per
  process. Working arrays and results can still exceed these thresholds (#161).
- Substrates and systems recompute process-local hashes on unpickling and
  restore read-only connectivity. `np_hash` includes shape and dtype (#153).
- Dynamics accepts two-dimensional binary state-by-unit arrays in
  little-endian order (#154). Transitions and trajectory analyses now
  support pickling and deep copying after computation (#155).
- `relabel_sia` and `relabel_ces` accept index permutations. `relabel_ces`
  also accepts resolved distinctions and preserves composition evidence (#156).

- Fixed the IIT 4.0 (2026) intrinsic-information requirement (Eq. 23) being
  applied per partition inside the system-MIP search, which could change the
  selected MIP and make the reported 2026 system φ exceed the 2023 value.
  The MIP is now selected on the integration value exactly as in IIT 4.0
  (2023) and the requirement is applied once to the chosen MIP, so 2026 φₛ
  ≤ 2023 φₛ always holds.
- Fixed the Eq. 23 differentiation term: `i_diff` is evaluated at the
  specified state (Mayner et al. 2026, Eqs. 4, 6, 12) rather than the
  current state, with the Eq. 11 Bayes normalization applied on the cause
  side. Previously 2026 φₛ was wrong whenever the specified state differed
  from the current state or the dynamics were not doubly stochastic. The
  requirement is also applied consistently across tie candidates, so tie
  sets compare like with like.
- Fixed cause and effect repertoires for multi-valued units: node TPM
  construction used a binary-only rule to choose marginalized dimensions,
  so on k-ary substrates system partitions could fail to sever the
  dependency (under-reporting integrated information) and sparse
  heterogeneous substrates crashed. Verified to machine precision against
  an independent reference and the voting example of Albantakis et al.
  (2019, Fig. 11).
- Fixed the IIT 3.0 SIA/CES parallel dispatch dropping concepts from the
  unpartitioned structure (a truthy options dict was passed as the
  `parallel` boolean), which under-reported φ — e.g. the basic substrate at
  (1,0,0) reported φ = 0.5 instead of the canonical 2.3125.
- Fixed the `EDGE_CUT_ALL` disconnecting-partition filter never being
  installed (a wrong-variable comparison left it unreachable), so edge cuts
  that do not disconnect the system were included in the MIP search,
  violating Eq. 14; and fixed `EDGE_CUT_BIDIRECTIONAL` omitting half of the
  valid bidirectional cuts for systems of 4 or more units.
- Fixed two uninitialized-memory reads: `pointwise_intrinsic_differentiation`
  called `np.log2(p, where=…)` without an output buffer, so leftover memory
  contents in zero-probability slots could corrupt the reported minimum; and
  `forward_cause_repertoire` with an explicit `purview_state` left its
  uncomputed entries as whatever the buffer held (now NaN). Related
  precision fixes: `intrinsic_differentiation` excludes surprisals that are
  zero up to the configured precision (a probability of 1 up to float noise
  previously produced a spurious ~3e-16 minimum), and specified-state tie
  membership is clustered within the precision rather than compared
  exactly.
- Fixed permutation-symmetry breaking from arbitrary tie-breaking among
  specified states: tied states are evaluated and the minimum taken, with
  the resolved state back-propagated to the SIA. More broadly, `sia()`
  results are deterministic across runs, parallel backends, and worker
  scheduling: parallel evaluation restores canonical enumeration order
  before tie resolution, short-circuited sweeps collect in submission
  order, and worker exceptions cancel the remaining chunks.
- Parallel workers now install the parent's config snapshot, so
  computations under `config.override(...)` (for example an IIT 3.0 pin)
  no longer run workers under the default configuration.
- Fixed the exclusion cascade on chain topologies: candidates beaten only by
  rivals that themselves lost to a stronger complex were missing from
  `complexes()` (both the substrate-level and macro drivers now apply the
  recursive cascade), and φₛ-tied candidates overlapping only excluded
  rivals are no longer dropped without record.
- In actual causation, cause-direction background units are conditioned on
  the after-state rather than the before-state, keeping both halves of the
  inversion anchored to the same time; this changes results only for
  partial analyses (whole-network analyses, including the paper's worked
  examples, are unaffected). AC partition enumeration reads its own
  configured scheme instead of inheriting the IIT setting.
- Serialization round-trips every computed field: signed φ values,
  selectivity, short-circuit reasons, tie sets, runner-up partitions,
  config snapshots and provenance, and noised transitions all survive
  save/load, and loading a file written by a newer format version raises
  instead of dropping the unknown fields.
- Caching safety: cached repertoire arrays are read-only (caller mutation
  raises instead of corrupting later computations); `FactoredTPM` copies
  and freezes its factors; the disk result cache keys on every
  result-affecting config field (previously eight hand-picked ones), is
  best-effort on write failures, and decodes hits with the requesting
  system's node labels; and cache eviction is thread-safe under
  free-threaded Python.
- Construction-time validation now catches inputs that previously produced
  wrong results without an error: TPM probabilities are range-checked;
  state-by-state conversions reject non-power-of-two state counts instead
  of truncating; reduced-dimension factors are rejected with a clear error;
  mismatched mechanism/state lengths raise; substrate states with no possible
  predecessor are rejected at construction; and macro, matching, and estimation entry points validate
  their preconditions.
- Fixed `convert.be2le_state_by_state()` / `le2be_state_by_state()` (columns
  were not permuted) and an operator-precedence bug in
  `propagation_delay_substrate` (128 of 512 rows of unit D's XOR were
  wrong).
- Closed-form subset counts share one saturating overflow policy: counts
  stay exact through int64's range and saturate to `inf` beyond float64's,
  so `AnalyticalRelations.sum_phi()` and the measured bounds are correct on
  structures where many distinctions share an atom (previously int64
  wrap-around could corrupt Σφ_r, and the bounds raised `OverflowError`
  past 1023 values).
- `Account` no longer declares itself orderable. It never implemented an ordering, so comparisons raised `NotImplementedError`; they now raise the standard `TypeError` for unorderable types.
- `pyphi.utils.all_states(())` now yields the single empty state instead of
  nothing — the empty product has exactly one assignment — fixing crashes on
  computations over empty unit sets and fully-clamped systems.
- Isomorphism and canonical-form comparisons in `pyphi.automorphism` now
  bucket values at `config.numerics.precision` instead of a hardcoded 12
  decimals, and the canonicalization cache is keyed on the precision.
- The welcome message is written to stderr rather than stdout. The `pyphi-mcp`
  server speaks JSON-RPC over stdout, so importing PyPhi emitted the banner into
  the protocol stream ahead of the first message unless the user had set
  `PYPHI_WELCOME_OFF`. Scripts that captured the banner from stdout will no longer
  see it there.
- The in-memory cache byte bound now charges an `ndarray` view the buffer it keeps alive, instead of zero bytes. The bound previously undercounted memory whenever the cache held a view whose base array was not itself a cache entry.
- `resolve_ties.cascade` now honors its documented contract when the
  escalation budget blocks a level: a lone surviving candidate resolves
  instead of returning unresolved, and `on_unresolved='fail'`/`'warn'` raise
  or warn on a budget-blocked tie just as they do when the cascade exhausts
  its levels. The `"NONE"` tie-resolution strategy is also accepted in list
  form (`["NONE"]`), matching the bare-string form instead of raising
  `NotImplementedError`.
- `pyphi.cost.estimate_analysis(substrate, compute="ces")` counts the
  system-partition axis under every formalism, since unfolding a cause-effect
  structure computes a system irreducibility analysis before it unfolds
  anything (IIT 4.0, Eq. 57; IIT 3.0's structure embeds its SIA as well).

  The MCP server's `analyze` guard inherited the undercount, and refused an
  analysis on whichever single axis matched the requested `compute`. It now
  weighs every axis the analysis walks against that axis's own limit. A sparse
  substrate could be trivial on the distinction axis and enormous on the
  system-partition axis, so a `compute="ces"` request that ran for hours was
  waved through on a count of a few dozen mechanism-partition sweeps. Such a
  request is now refused without `confirm_large`, and the refusal points at
  `compute="distinctions"`, which skips that axis.
- `InducedSubstructure` and `PhiFold` views no longer compare equal to the `CauseEffectStructure` they view (or to views of another kind): equality is exact-type, since views cannot be saved and a fold's relations are incident rather than closed.
- The cache memory limit is now measured against the memory the process is
  actually allowed. `memory_ceiling_percentage` took its denominator from
  total physical memory, which is no bound at all on a process confined to a
  smaller allocation — a scheduler-managed job, a container, a cgroup. It now
  reads the process's cgroup allowance (v2 `memory.max`, falling back to v1
  `memory.limit_in_bytes`, and to the hierarchy root inside a container's cgroup
  namespace, taking the smallest limit along the hierarchy), and uses physical
  memory only when no allowance is reported.

  Because the ceiling follows the memory actually granted, asking a scheduler for
  more memory now grows the caches to match rather than leaving the extra as free
  headroom. Pin `memory_ceiling_bytes` alongside the larger request to buy
  headroom without growing them.

- The conditional-independence check on state-by-state TPMs now runs at the
  configured `numerics.precision` (absolute tolerance) instead of numpy's
  loose defaults, which silently accepted dependence up to ~1e-5.
- `pyphi.cache.clear_all()` no longer deletes the persistent on-disk result cache; it clears only in-memory caches, which is its purpose (recovering memory). Clear the disk store explicitly with `pyphi.cache.clear("disk.results")` or by deleting the `__pyphi_cache__/` directory.
- `CompositionalState` fixes: an empty (no-argument) state is fully usable; a
  purview claimed in only one direction no longer raises KeyError from
  `conflicts_with`; and `resolve_conflicts` ranks candidates by live conflict
  counts as resolution proceeds, keeping mechanisms the stale ranking used to
  discard.
- Loading a `pyphi_config.yml` with an empty layer section no longer crashes,
  a section that is not a mapping raises a `ConfigurationError` instead of an
  `AttributeError`, and the unknown-option error now points at the
  migration guide — naming the replacement when the option was renamed.
- Documented that `config.override()` applies to the whole process, not the
  current thread: while an override is active, every thread reads the
  overridden values, so concurrent computations under different configurations
  must use separate processes (PyPhi's process-based parallel backends already
  give each worker its own configuration copy). Also fixed the one internal
  misuse: the macro grain search opened an override inside each parallel
  worker, which raced on the shared configuration under the thread backend;
  the override is now a single parent-side scope around the dispatch.
- `pyphi.cost.estimate_analysis` now accounts for
  `system_partition_include_total`: the partition-count memo is keyed on the
  option, so estimates are correct (and the memo cannot be cross-poisoned)
  when the total cut is included.
- The one-line display of a `DirectedBipartition` now always points the cut arrow from `from_nodes` to `to_nodes` — the connections the cut severs — and annotates the causal direction textually. Previously a CAUSE-labeled cut drew the arrow reversed relative to the severed-connections grid. A directed set partition prints its parts with the connections it severs (`2 parts: {A,BC}; cut B→A, C→A`), so partitions into the same parts that sever different connections print differently, and an edge cut prints its severed connections.
- Disk-cache writes now use a per-call temporary filename, so two threads writing the same key no longer collide on a shared temp path (which raised `FileNotFoundError`).
- `pyphi.dynamics` now handles explicit-alphabet TPMs (the `(*alphabet_sizes, n_units, max_alphabet)` layout produced by `Substrate.joint_tpm()`): `simulate()`, `settle()`, `mean_dynamics()`, `most_probable_next_state()`, and `number_of_units()` previously misread the layout as a binary state-by-node TPM and returned wrong-length binary states. Random initial states are now drawn from each unit's own alphabet, and `simulate()`/`settle()` reject an `initial_state` of the wrong length.
- Tie-resolution strategy names (`state_tie_resolution`, `mip_tie_resolution`, `purview_tie_resolution`, `sia_tie_resolution`) are now validated against the registered strategies at configuration time, so a typo fails immediately instead of mid-computation.
- The `EDGE_CUT_BIDIRECTIONAL` system partition scheme now applies the same disconnection filter as `EDGE_CUT_ALL`: cuts that leave the system strongly connected are excluded from the MIP search, as required by Eq. 14 of Albantakis et al. (2023). Previously a non-disconnecting cut could win the MIP and report φ_s = 0 for an irreducible system.
- `EdgeCut` hashing now normalizes the cut-matrix dtype, so equal cuts built from matrices of different dtypes hash equally, as required by their dtype-insensitive equality.
- Corrected four figure-citation and content errors in `pyphi/examples.py` example docstrings: `disjunction_conjunction_substrate` now cites Actual Causation Figure 9 (disjunction of two conjunctions), not Figure 7 (which shows separate disjunction/conjunction/biconditional/prevention panels); `prevention_transition` now cites Actual Causation Figure 7D, not Figure 5D (which is the unrelated OR/AND irreducibility example); `iit4_2023_fig6e_substrate` now names the units whose inputs were perturbed relative to Fig 6D as C, D, and E (matching the weight matrix), not C, D, and F; `iit4_2023_fig7_substrate` now describes the perturbed connection as A <- D, not D <- A (matching the weight matrix, which perturbs D's output into A).
- Fixed `FactoredTPM` storing read-only views (e.g. from `numpy.broadcast_to`) without copying: mutating the view's source array after construction could silently change the stored factors, computed results, and the hash. Read-only views are now copied; read-only arrays that own their data are still stored without a copy.
- Actual-causation background conditions now match the paper's causal model in
  both directions: units outside the cause set have their inputs to the
  transition fixed at the observed before-state (Albantakis et al. 2019,
  Section 3.3 — the background U is set to u throughout), for cause repertoires
  as well as effect repertoires. Previously the cause direction integrated the
  background's past states under the posterior implied by the observed present,
  which deviates whenever the background's own dynamics are informative
  (Figure 8B's cause link came out 1.2345 bits instead of 3.0 on such
  backgrounds; every published example has static backgrounds, where the two
  readings coincide). `noise_background=True` now marginalizes background
  inputs uniformly on the cause side too, as documented. `System` gains a
  `background_state` field for conditioning external units at a state other
  than the evaluation state.
- The `JOINT_PARTITION_ALL` mechanism partition scheme now yields each induced edge cut exactly once. Structurally distinct part assignments severing the same edges (e.g. the complete cut written as one mechanism part or several, each over an empty purview) describe the same physical partition; the redundant forms tied exactly in actual causation, exhausting the tie cascade so the MIP search returned `None` and silently dropped the purview from the causal-link search. The AC cascade also gained a backstop that resolves identical-cut survivors instead of returning `None`. Deduplication shrinks mechanism partition sweeps (e.g. 146 → 121 forms at mechanism size 3, purview size 3); .
- `pyphi.actual.account()` now honors `allow_neg=True`; previously the flag was silently dropped on the bidirectional path.
- `Account` equality and hashing are now order-insensitive: two accounts holding the same causal links compare equal regardless of construction order.
- Fixed three thread-safety and accounting defects in the cache layer. The `@cache()` decorator's hit path could raise `KeyError` when worker threads hit the same key concurrently, and a byte-bounded cache's eviction loop could raise `RuntimeError` when a concurrent hit moved an entry during eviction; both paths are now safe under the thread scheduler. Clearing a cache through `pyphi.cache.clear()` or `pyphi.cache.clear_all()` now resets its byte-weight accounting and admission budget along with its entries — previously a cleared cache could report stale occupancy and permanently refuse new entries.
- The configuration validator now checks `ces_measure` against the active formalism: IIT 3.0 accepts `EMD` and `SUM_SMALL_PHI` (the Gómez et al. 2020 multi-valued variant); IIT 4.0 accepts `SUM_SMALL_PHI`. Previously an incompatible pairing was accepted and silently computed a different Φ.
- The complete cut's normalization factor now agrees with the number of
  connections it severs: 1/n² (all connections, self-loops included), by the
  same rule as every other edge cut, instead of the previous 1/n. The complete
  cut represents total unconstraining of the system's cause-effect power and
  is distinct from the all-singletons directional partition (self-loops
  intact), which the default partition family already enumerates with its own
  correct normalization. Single-unit systems are unaffected (the factor is 1
  either way), so default-configuration results do not change; the complete
  cut becomes proportionally more competitive as a MIP candidate under
  `system_partition_include_total` and the edge-cut schemes.
- `Complex` equality now includes `unit_indices` (the micro footprint), so equal complexes hash equal and macro complexes over different micro constituents compare unequal.
- `complexes()` now evaluates candidates in deterministic enumeration order under parallel complex evaluation; previously worker-completion order could report a different major complex run-to-run when candidates tie.
- Loading a saved result now restores its `config` as a `ConfigSnapshot` instead of a plain dict, so `diff()`, `as_overrides()`, and display labels work on loaded results exactly as on fresh ones. Previously a loaded result's `diff()` raised `AttributeError`, the documented rerun recipe `pyphi.config.override(**result.config.as_overrides())` failed, and a loaded IIT 3.0 analysis displayed its Φ value under the φ_s label. The parallel-evaluation mappings in the stored config are now saved losslessly (files written earlier, which stored them as repr strings, still load).
- The `DIRECTED_BIPARTITION_CUT_ONE` system partition scheme (and its temporal variant) no longer yields the same two-node bipartition twice.
- `Distinction` equality and hash now include the specified cause/effect
  purview states. Two readings of the same purview specifying different states
  carry different cause-effect power — they support different relations and
  different structure Φ — but previously compared equal and collapsed in sets,
  so two Φ-structures with different Φ could compare equal.
- PyPhi filters mechanism readings for congruence and maximizes Φ jointly
  across distinctions. A residual Φ tie has a deterministic representative.
  Inspect `ces.reading_status` for evidence that the maximizing structures
  differ intrinsically.

  Two published 2023-paper figure reproductions change under the exact rule:
  Fig 6D's Φ becomes 12395 (published: 11452) and Fig 7B's relation count and Φ
  become 13498 and 19.32 (published: 13111 and 18.55) — φ_s and the distinction
  counts still match the figures exactly. The published values embed the old
  enumeration-order tie resolution, which is relabeling-dependent and
  sub-maximal under the S1 supplement's own rule.
- `iit3_2014_fig5b_substrate` (1.x `fig5b`) now implements gate B as AND(A, C), matching Figure 5B of the 2014 IIT 3.0 paper and the fixture's own diagram (it was transcribed as OR). The example's distinction count is unchanged. `differentiation_macro_tpm` no longer divides the p² term by 3 — the coarse-grained probability is now p² + 2pε/3, which reduces to p² at ε = 0 as the grouping requires.
- Complexes found with the certified intrinsic-information prune (the default
  under the 2026 formalism) could not be saved: gated excluded candidates carry
  `phi=None`, which crashed the serializer. Gated candidates now serialize, and
  the certification record (`ii_ceiling`, `gated`) survives the round-trip.
- `Substrate` fingerprints now include each TPM factor's shape, so substrates with identical flat factor values but different dependence structure no longer collide in the content-addressed repertoire cache.
- Fixed two defects in the `INTRINSIC_INFORMATION` composite measure (reachable
  via `mechanism_phi_measure` / `specification_measure`; the default pipeline
  is unaffected). The cause-side intrinsic differentiation was computed from
  the unnormalized forward likelihoods instead of the Bayes posterior of
  Eq. 11, overstating ii by −log₂ of the normalizer wherever the
  differentiation term binds. And the differentiation operand was squeezed
  while the specification operand kept the repertoire's canonical rank, so the
  elementwise minimum broadcast across singleton axes — producing wrong ii
  values, wrong-length specified states, and an IndexError on the
  config-routed distinction path.
- A `MacroSystem` no longer compares equal to a plain `System` over its macro
  substrate. The two are different analyses (the macro construction overrides
  the cause TPM and yields a different φ), but the fallback comparison saw only
  the shared fields, breaking the equality/hash contract and making set and
  dict membership inconsistent.
- Fixed a save/load defect where a MICE that carries a purview-tie tuple it is not itself a member of (as happens for state- and partition-tied MICE, which share the winner's tie tuple) gained a spurious duplicate member on load, changing its `num_purview_ties` from 0 to 1. The round trip now preserves the tie tuple faithfully.
- Fixed `NullRelations` equality: instances compared by identity, so two identical IIT 3.0 cause-effect structures compared unequal, and a saved and reloaded structure never compared equal to the original. All `NullRelations` instances now compare equal and hash consistently.
- `numpy_aware_eq()` now compares arrays of different shapes as unequal, as documented; previously broadcastable shape pairs (e.g. `(1, n)` vs `(n,)`) compared equal.
- Fixed structural equality on mappings: `numpy_aware_eq` compared dicts by
  zipping their keys positionally, so two dicts with identical keys but
  different values compared equal (and equal dicts with different insertion
  order compared unequal). Mappings now compare by key set with values compared
  recursively.
- Fixed `RelationFace` pickling: pickling, `copy.copy`, and `copy.deepcopy` raised `ValueError: phi keyword argument is required`. Because a `Relation` caches its faces once they are computed (e.g. by `repr()` or `Relations.num_faces()`), this also made any relation — or an entire cause-effect structure containing one — unpicklable afterward, breaking process-based parallelism and saving results with `pickle`.
- `Relation` and `RelationFace` now order by φ: `max()`, `min()`, `sorted()`, and comparisons follow φ instead of accidentally using `frozenset` subset comparison. Equality and hashing keep set semantics.
- Distinction-level normalized φ was not stored on serialization: it was
  recomputed from the ambient `distinction_phi_normalization` option at load
  time, so a result computed under one formalism and loaded under another
  silently changed value (e.g. an IIT 3.0 result reloaded under the 2026
  default: 0.5 → 0.1667). The signed normalized φ is now stored in the schema
  and restored on load; files written before the field existed keep the old
  recompute fallback.
- Fixed a race in the serializer's first-use type registration: a thread that started serializing while another thread was still registering the serializable types could fail with `TypeError: No serializer registered for ...`. Registration is now atomic to concurrent observers.
- Sharded campaign merges are now exact. Campaign strides report every
  specified-state candidate's local minimum — one entry per pin at the
  distinction level, one per (cause, effect) pair at the SIA level — so the
  merge takes the cross-stride minimum per candidate before running the same
  selection the unsharded search runs. Previously each stride reported only its
  local winners, so a sharded campaign could report a reducible distinction as
  real (φ = 0.2075 where the full sweep gives φ = 0), select a different system
  MIP, or resolve congruence against a different specified system state. Under
  IIT 4.0 (2026) the intrinsic-information requirement is now applied at merge time,
  after the global MIP per pair is chosen, matching the unsharded definition.
- `System.sia(system_state=...)` shared the plain `sia()` disk-cache entry, so
  with `disk_cache_results` enabled a caller-supplied (possibly non-canonical)
  state specification could poison — and be served by — the cached canonical
  result, persisting across processes. Forced-state calls now bypass the disk
  result cache entirely.
- `pyphi.dynamics.simulate()` draws its random initial state from the TPM's own state labels for state-by-state TPMs, so non-binary units can start in any state of their alphabet; previously the draw was hardcoded binary.
- `sweep(formalisms=None)` now computes under the active configuration exactly as `pyphi.analyze()` does. Previously it silently replaced the ambient config with the complete version preset, discarding runtime customizations for the duration of the sweep.
- `TransitionSystem` equality and hashing now include `noise_background`, so frozen- and noised-background views of the same transition no longer compare equal.
- `TransitionSystem.save()` previously delegated to the underlying `System`, so
  loading the file silently returned a `System` and lost the transition data
  (before/after states, cause/effect sets, direction). `TransitionSystem` now
  has its own serialization schema and round-trips faithfully.
- Fixed the build configuration so wheels and sdists actually contain the package source: the hatchling `include` allowlists shipped only `pyphi/data/`, producing artifacts with zero `.py` files that still imported as an empty namespace package.
- `AnalyticalFoldRelations.save()` now raises a clear error pointing at the
  parent structure, matching the other view types, instead of an opaque
  serializer TypeError.
- `FrozenMap` now hashes its key–value pairs together rather than hashing the key
  set and the value set separately. The previous hash satisfied the equality
  contract but did not distinguish mappings that differ only in which key holds
  which value, so the 2ⁿ mechanism-state conditions the repertoire cache keys on
  collapsed onto three hashes: every cache operation degenerated to a linear scan
  of the bucket under `Mapping.__eq__`, making the cache quadratic in its own
  size. No computed value changes; the specified-state search over a 10-unit
  system drops from 55 seconds to 0.2, and one over 16 units from days to
  roughly a minute.
- Fixed `JointTPM` views returned by `condition()`: `alphabet_sizes` now reports the true per-unit output alphabets instead of the collapsed input-axis sizes, so `to_pandas()` and the display grid list every next state (probabilities sum to 1 per input state) rather than truncating non-binary units.
- `JointTPM.to_array()` and `numpy.asarray(joint_tpm)` now return a read-only array, so the documented read-only value type can no longer be mutated through its own buffer (which silently changed its hash and equality).
- Fixed `pyphi.parallel.map_reduce` draining generator inputs up front on the process backend: unknown-length workloads are now consumed lazily up to `sequential_threshold`, so a short-circuit predicate that fires early no longer pulls the entire generator before the sequential/parallel decision.
- Capped the `mcp` extra below version 2.0. The 2.0 release removes `mcp.server.fastmcp`, which `pyphi-mcp` is built on, so `pip install "pyphi[mcp]"` resolved to a server that failed at import.
- Fixed nondeterministic mechanism MIP reporting under `shortcircuit_sia=False` with parallel partition evaluation: results were collected in completion order, so tie resolution could select different (φ-equivalent) partitions across identical runs. Partition sweeps now always collect in enumeration order.
- A partial per-level parallelization dict (e.g. `parallel_relation_evaluation={"parallel": True}`) now merges over that level's defaults instead of replacing them wholesale, so omitted keys keep their tuned values (the relation level's `sequential_threshold` of 8192 previously collapsed to 1). Unknown keys are rejected with an error naming the valid keys.
- Null causes and effects produced by distinction short-circuiting now carry the system's node labels and mechanism state, so `repr()`, `.mechanism_label`, and `.to_pandas()` work on reducible distinctions just as they do on fully evaluated ones.
- Null IIT 4.0 system irreducibility analyses no longer fabricate an
  `intrinsic_differentiation` of zero. A null SIA carrying a real
  `system_state` previously reported `intrinsic_information == 0.0` as if it
  had been computed, even when the true ii(s) is nonzero; both fields now
  report `None` when the intrinsic differentiation was not computed.
- The `parallel_kwargs` allowlist now exactly mirrors `map_reduce`'s keyword surface: `inflight_limit` (advertised but rejected by `map_reduce`) is removed, and `size_func`/`backend` (accepted by `map_reduce` but silently dropped by the filter) are allowed through.
- `map_reduce()` now passes `shortcircuit_callback` the same payload on every backend and dispatch path: when `shortcircuit_callback_args` is not given, the callback receives the list of results collected so far, ending with the triggering result. Previously the payload was a partially consumed iterator on the sequential path and a list of executor futures on the process, thread, and dask parallel paths.
- `Part` ordering no longer compares `unit_labels`, matching its equality and hash semantics. Previously, comparing equal `Part`s that differed only in labels raised `TypeError`.
- Registering a partition scheme now validates the callable's signature against the registry's call shape (`(mechanism, purview)` for mechanism schemes, `(nodes,)` for system schemes), so wrong-shape registrations fail at registration instead of at the bottom of a phi computation.
- Result cards no longer label φₛ as Φ under IIT 4.0. A `CauseEffectStructure`,
  `Analysis`, or `Complex` card now shows `φ_s` for the system irreducibility
  value, and the Φ-structure cards additionally show `Φ` — the structure
  integrated information, the sum of `Σφ_d` and `Σφ_r` printed beneath it. Under
  IIT 3.0, whose system-level value is that formalism's Φ, the label is unchanged.
  Added `Analysis.big_phi` (Φ, raising under IIT 3.0) and `big_phi` / `sum_phi_d`
  columns to `Analysis.to_pandas()`. The MCP server's result summary drops its
  ambiguous `phi` key — a duplicate of `system_phi` — adds a `formalism` key, and
  renders the MIP concisely instead of as a full card.
  `SystemIrreducibilityAnalysis.explain()`/`.diff()` and the `PhiFold` summary
  use the same labels.
- `pointwise_mutual_information_vector()` now returns 0 where the log-ratio is undefined (`p = 0` or `q = 0`), as documented, instead of substituting the maximum finite float for infinite ratios.
- Fixed `potential_purviews()` (and `System.mic()`/`mie()` with an explicit `purviews=` argument) silently returning no purviews when given a one-shot iterable such as a generator: the candidates are now materialized before being scanned.
- `System.proper_cause_marginal` and `System.proper_effect_marginal` now derive
  the background from `external_indices` rather than from the complement of
  `unit_indices`. When the two differ — as in actual-causation
  `TransitionSystem`s, where the external set may overlap the system — the
  proper marginals previously conditioned on the wrong units, and with
  `external_indices=()` (`Transition(..., noise_background=True)`)
  `proper_cause_marginal` crashed. External units are conditioned at the
  background reference state; substrate units neither in the system nor
  external are marginalized uniformly. For plain `System`s, where the external
  set is the complement of the system, results are unchanged.
- The provenance writers no longer crash when `params` contains
  `"seed": None`.
- `SweepResult` and `OptimizationResult` equality no longer raises: the generated dataclass `__eq__` compared DataFrame/ndarray fields elementwise, whose truth value is ambiguous. Both now define value equality (`DataFrame.equals`, `np.array_equal`).
- `RepertoireIrreducibilityAnalysis.ties` now preserves co-optimal tied MIPs whose partitions differ. Deduplication keyed on RIA equality alone, which deliberately ignores the partition, so partition-distinct tied MIPs collapsed to one and `diff()` reported a MIP change instead of a tie.
- Fixed TPM row-stochasticity validation admitting relative slack: `numpy.allclose`'s default relative tolerance let row sums off by up to ~1.1e-5 pass while the error message claimed the configured absolute tolerance (1e-13 by default). Row sums are now checked against the absolute tolerance only.
- Fixed `pyphi.timescale.run_tpm` silently discarding conditional dependence for `time_scale >= 2`: the round trip through state-by-node form dropped dependencies introduced by iteration, returning a TPM with the wrong multi-step dynamics. It now raises `ConditionallyDependentError` when the exact iterated dynamics cannot be expressed in state-by-node form, and returns the exact iterated TPM when they can.
- Node labels now survive serialization everywhere they are displayed. Mechanism
  and system partitions (`Part`, `JointPartition` and its variants, `NullCut`,
  `DirectedBipartition`, `DirectedJointPartition`), state specifications, and a
  substrate's factored TPM previously lost their labels on round-trip, so a
  reloaded result rendered its MIP and purviews with bare indices while a fresh
  one showed labels. Conversely, an object saved with no labels no longer
  inherits the document's label frame on load, which could attach another
  object's labels to it.
- A reducible `CausalLink` (α = 0, whose analysis carries no purview, partition,
  or probabilities) now serializes. Previously encoding it raised a `TypeError`.
- A `StateSpecification` whose tie family is just itself no longer loses that
  family on round-trip: `ties` was restored as empty instead of the documented
  self-containing tuple whenever there were no tied peers.
- Campaign shards bound their in-memory caches by the memory they are granted.
  A shard evaluates every mechanism it carries against one long-lived
  `System`, whose cached repertoires are released only when that `System` is
  collected, so without a ceiling a shard packing many mechanisms accumulated
  cache entries. The `memory_ceiling_bytes` option gives an absolute ceiling,
  set automatically during shard execution from the smallest cgroup limit along
  the hierarchy, else the memory the generated submit file requested (the
  `PYPHI_SHARD_MEMORY` environment variable it exports), else the request
  recorded at planning time; `shard_memory_bytes` includes the cache allowance
  it grants, so the request and the enforced ceiling come from the same figure.
- `sia.ties` now contains only the specified-state readings whose φ_s is tied with the winner (up to the configured numerical precision). Previously every evaluated reading was attached as a tie, including readings whose φ_s lost the state-resolution cascade outright.
- Fixed a crash (`ValueError: cascade requires at least one candidate`) in `sia(directions=[...])` when the requested direction's specified state was tied. Single-direction analyses now resolve specified-state ties within that direction alone.
- Fixed a `ZeroDivisionError` when analyzing a single-unit system under the `DIRECTED_BIPARTITION_CUT_ONE` system partition scheme. A single unit has no bipartition with two nonempty parts, so the scheme now yields no partitions and the analysis reports φ_s = 0, matching the other schemes.
- Fixed the thread scheduler ignoring the chunking policy: it submitted one future per item (10,000 submissions for `chunksize=4096`) and never consulted `size_func`. It now submits chunked futures honoring `chunksize` and `size_func`, like the process backend, with unchanged result-order semantics.
- Fixed a thread-backend `map_reduce` permanently disabling config-snapshot installs in its process: the parent-PID latch that suppresses in-thread snapshot application was never reset, so a nested thread dispatch inside a process-pool worker made that worker silently ignore every later configuration snapshot. The latch is now restored when the thread dispatch completes.
- `timescale.run_cm` no longer mutates the caller's connectivity matrix (and
  accepts read-only input), and the `sparse` heuristic is fixed: it was
  inverted (dense matrices took the scipy-sparse branch) and measured on the
  state-by-node TPM rather than the state-by-state matrix actually raised to
  a power. Results are unchanged; only which backend computes them.
- The full-state repertoire sweeps — the unconstrained forward effect repertoire
  and the forward cause repertoire — no longer store their per-state
  intermediates in the kernel cache. Each intermediate is a full repertoire read
  exactly once, so caching them cost the product of the state count and the
  repertoire size (order 4ⁿ cells for an n-unit system) for no hits at all: a
  16-unit specified-state search exhausted memory before finishing. The sweeps
  now run under the new `pyphi.core.repertoire_algebra.transient_repertoires`
  scope, which returns computed repertoires without admitting them. Peak memory
  for a 14-unit search falls from 1.2 GiB to 0.14 GiB, and a 16-unit search
  completes in 0.19 GiB where it previously ran out of memory.

  The size bound on full-state sweeps now covers the cause direction as well as
  the effect one. Only the unconstrained forward effect repertoire checked it,
  and `Direction.both()` walks the cause direction first, so an oversized system
  spent its entire cause sweep before anything refused.
- IIT 3.0 configurations now require `background_conditioning="CONDITION_CURRENT_STATE"`, the convention of the shipped preset and the post-2014 literature. Pairing IIT 3.0 with `CAUSAL_MARGINALIZATION` previously passed validation and silently changed phi on proper-subset systems. A `System` that pins its own convention is checked against the pinned value.
- Configuration validation now covers `formalism.iit.specification_measure`: a measure the active formalism does not accept (e.g. `EMD` under IIT 4.0) is rejected when the configuration is written. Previously such a value was accepted and silently changed Φ and φₛ.
- The shipped `pyphi_config_3.0.yml` reference config failed to load (it used a
  retired field name) and had drifted from the `IIT_3_0` preset. It is now an
  exact mirror of the preset.
- Configuring `version: IIT_3_0` without also setting `sia_tie_resolution`
  left the IIT 4.0 default (`NORMALIZED_PHI`, ...) in place, and `analyze()`
  crashed with an `AttributeError` deep inside tie resolution (IIT 3.0 SIA
  results have no normalized φ). Incompatible SIA tie strategies are now
  rejected with a `ConfigurationError` that gives the field and a fix when the
  configuration is written.
- `IIT3SystemIrreducibilityAnalysis` no longer includes `distinctions` in its hash. The compute path assigns `distinctions` to tie peers after construction, which changed the hash mid-lifetime.
- `formalism.iit.version="IIT_4_0_2026"` now requires a `system_phi_measure` that applies the intrinsic-information requirement (Eq. 23), i.e. `INTRINSIC_INFORMATION`. Previously pairing version 2026 with `GENERALIZED_INTRINSIC_DIFFERENCE` passed validation and computed the 2023 quantity while results reported version 2026.
- `Substrate` now rejects a non-square 2-D `tpm=` array whose row count is not `2**n` for its `n` columns (for example 8 rows with 2 columns), naming the expected row count. Such arrays were previously reshaped into a scrambled substrate over the wrong number of nodes.
- Passing a 2-D transition probability matrix with a multi-valued `alphabet=` or
  `state_space=`, or a state-by-state matrix whose state count is not a power of
  two, now raises an error that says the 2-D forms describe binary units and
  points at the factored form, instead of failing inside a conversion with
  "expected integer".
- A system state is no longer rejected as unreachable when it is reachable
  under IIT 4.0. The subsystem-level reachability check held the background's
  past at its current state, the pre-4.0 convention; it now runs only under
  `background_conditioning="CONDITION_CURRENT_STATE"`. Under the default causal
  marginalization (Albantakis et al. 2023, Eq. 4) a positive substrate-level
  probability is sufficient. `possible_complexes`, `Substrate.complexes`, and
  the macro-unit search now evaluate candidate systems they previously skipped.
- Setting `formalism.iit.version` to an earlier version without the rest of
  its preset raises a `ConfigurationError`, whether by assignment, in
  `config.override(...)`, or in `pyphi_config.yml`, because the version's
  measures would otherwise stay at the default and results would carry a
  label they were not computed under. The error says to select the version
  with `formalism=` or a preset (`pyphi.iit4_2023`); for a configuration
  file, it says to write out every option the preset sets and links the
  complete IIT 3.0 example, `pyphi_config_3.0.yml`.
- The `unit_labels` argument of `plot_ces` relabels distinction mechanisms as
  well as purviews.
- `StateUnreachableError`, `StateUnreachableForwardsError`,
  `StateUnreachableBackwardsError`, and `TransitionUnreachableError` keep
  their class, state, and message when pickled or deep-copied. Raising
  `TransitionUnreachableError` in a `ProcessPoolExecutor` worker no longer
  breaks the pool. (#151)
- Actual causation accounts and explanations show all tied minimal purviews as alternatives. Link and account pandas exports include an `extended_purview` column alongside the representative `purview`, with one row per link.
- Actual causation queries now preserve one-shot inputs, accept the same singleton filters for links and accounts, and count each direction and mechanism once. Constructing an account with conflicting links for the same key raises `ValueError`. Loaded analyses retain positional state indices, including when state labels are integers. Null analyses retain unit labels, and system tables include `cause_indices` and `effect_indices`.
- Tiny positive transition probabilities no longer imply an impossible observation or a zero information ratio. Built-in PMI and weighted PMI preserve the scale through scoring. Below the normal float range the analysis stores probabilities as `decimal.Decimal`, and direct scalar probability queries raise `FloatingPointError`. Transition construction checks each receiver independently and restricted purview searches enumerate only eligible units.
- Actual causation system searches retain every minimum partition, including ties at zero. Inspect `partition_ties` for minimum cuts and `nexus_ties` for transitions with maximal strength. JSON and MessagePack retain each alternative's partition ties, both for the causal nexus and for links with multiple minimal purviews.
- Causal links whose actual cause or effect is indeterminate are compared by all of their tied minimal purviews, not only the representative purview: `CausalLink` equality and hashing, `CausalLink.diff()` and `Account.diff()` now report a change in the tied purviews.
- System analyses now record the effective IIT version, measures, partition
  scheme and background conditioning. Saved results use their recorded
  precision for system-level truth tests, explanations and congruence.

  A one-direction search given both specified states now uses only the
  requested direction. Previously a tie could trigger a two-sided comparison
  and turn a positive result into zero.

  When overlapping candidates tie on φₛ, the complex search compares Φ using
  each supplied system's partition, background settings and completed SIA.
  Reconstructing candidates from their unit indices could change the winner.
  Later rounds reuse the Φ values already computed for surviving candidates.

  `System.ces()` checks precomputed results for incompatible scientific settings
  and rejects distinctions filtered for another specified state. To reuse the
  same mechanisms across tied states, pass the unfiltered collection from
  `system.distinctions()`. Its settings and any filtering state survive saving
  and loading. The lower-level IIT 4.0 structure builder also checks that
  supplied relations refer to the resolved distinctions.

  `Analysis.config` exposes the settings for replay with
  `pyphi.config.override(analysis.config)`. For IIT 4.0, `Analysis.diff()`
  reports both `delta_phi` and `delta_big_phi`. Both `System.distinctions()`
  and `System.all_distinctions()` accept `formalism=`.
- Fixed three edge-case bugs in `pyphi.measures.distribution.approximate_specified_state`: fixed nodes with equal unpartitioned and partitioned marginals now record `Q[node, specified_state]` rather than `Q[node, informative_state[0]]`, tied informativeness on non-fixed nodes no longer raises `ValueError` or `IndexError`, and deterministic `0/0` marginals and large purviews no longer trigger warnings or underflow in intermediate products.
- `pyphi.save` now replaces a checkpoint only after the new file is complete.
  Concurrent experiment writers in `pyphi.provenance` publish distinct files on
  filesystems supporting hard links. Experiment JSON data and metadata reject
  NaN and infinities. Use NPZ or Parquet for nonfinite array or table values.
  NPZ files exclude pickled objects on every supported NumPy version.
- Keep the relative likelihoods of rare causes when marginalizing the
  background or averaging over severed or noisy inputs. Even a correctly
  rounded marginal can lose a possible state before normalization, changing
  the specified cause and system integrated information.
- A stricter event could acquire a positive probability when its superset
  rounded to zero. For small binary probabilities PyPhi now keeps the
  smaller normalized entry and takes its exact complement. Both the system
  cause average and macro construction use that rule for observations
  and transitions. A direct microscopic reading still returns the stored
  entry, including when an unused exterior input repeats it. Macro units
  normalize accepted rows by their sum. A posterior that exceeds the
  integer budget raises
  `IntractableCauseInversionError` and leaves reachability undecided.
- Macro transition construction preserves both stored binary probabilities. A rare OFF outcome can remain reachable even when the ON probability rounds to one.
- Keep the selected cause or effect and its margin consistent with the
  individual partition search. Grouping three or more binary probabilities
  differently could change a state tie or reverse two close purview scores.
- Preserve exact IIT 4.0 counts for NumPy integer sizes and round exact ceilings upward when converting to float. Measured relation and structure bounds stay finite when the weighted sum fits even if the relation count overflows. The intrinsic-information bound now works at 4,096 bits and above within the finite binary64 input range.
- Sharded distinctions now follow local congruence and tie handling. Campaigns
  validate collection inputs, preserve partial map positions with
  `pyphi.campaign.MISSING`, isolate Slurm array submissions and check staged
  files on retries. Dask verifies task inputs and supports clusters starting
  with zero workers. CLI exports support nested results from custom callables.

  Campaign manifest version 2 records the new checksums. Finish existing
  campaigns using the PyPhi revision that created them, or prepare a fresh
  directory with this release.
- Substrate isomorphism and canonical forms recognize unit relabelings that move connectivity or alphabet sizes. For a system with tied specified states and zero φₛ, the selected state and reported structure Φ can change to stay invariant across relabelings.
- Cancel common likelihood scales before comparing mechanism partitions.
  For rare causes, taking logarithms of the intact and cut probabilities
  separately could change the partition selected by `UPPER_BOUND`.
- Tighten the cause partition upper bound by allowing all purview
  inputs to stay together while a subset of mechanism units loses
  its inputs. This includes the case of a single purview unit.
- Compact cause repertoires now follow the active background convention
  when switching conventions on a partitioned system and when passing
  `external_indices=()` for a proper subset. Previously, switching could
  reuse the old factors, and the empty override could make the calculation
  use uniform averaging instead of causal marginalization.
- Average compact transition tables one input at a time. This keeps mechanism ties and zero scores consistent when a substrate is too large for one NumPy axis per unit.
- Resolve more ties among congruent distinction readings exactly. Above 4,096
  distinct combinations, a least-member upper bound and bounded branch-and-bound
  search can recover a larger structure Φ and record
  `ces.distinctions.resolution_method == "exact"`. If the search cannot certify
  the deterministic choice, greedy selection requires explicit opt-in.
- `pyphi.estimate_analysis` and the MCP `estimate_cost` tool now include the IIT 4.0 specified-state search for `compute="distinctions"`. Pass `congruent=False` to estimate unfiltered distinctions. The MCP workload check uses the same choice.
- Dense cause and effect repertoires now raise `ValueError` above 2²⁴
  entries, including expanded and partitioned distributions. This prevents
  large allocations on sparse substrates. To evaluate a single forward
  probability without building the full distribution, use
  `System.forward_probability`.
- `pyphi.formalism.all_distinctions` now rejects unsupported filters and misspelled
  keywords. Use `scope=` to restrict mechanisms and purviews. Previously a call with an
  unrecognized filter could return results for the full system.
- Replace full-union effect repertoire marginalization in `find_mice` with
  shared per-unit conditional factors and identity-padded or axis-aligned
  unconstrained elimination (`pyphi.formalism.iit4._effect_purviews`) matching
  direct per-purview evaluation bit for bit at the same configured precision,
  preventing last-bit rounding differences from adding or dropping purview or
  state ties and changing $\Phi$ on boundary candidates.
- `NotAComplex` and `BoundViolationError` keep their class, message, and
  attributes when pickled, copied, or raised across a `ProcessPoolExecutor`
  worker boundary.
- Replaced global-locked `OrderedDict` reads in `ByteBoundedStore` with lock-free CLOCK eviction and lock-free read fast paths in `@cache()` and `ContentCache`, fixed `entry_weight` to account for `numpy.ndarray` objects nested inside containers and dataclasses, unlatched the memory governor budget when stores are cleared, scoped `ContentCache` invalidation per fingerprint so collecting an unrelated carrier does not drop in-flight entries, honored `cache_repertoires=False` on reads, registered large IIT 4.0 kernel partition tables with `pyphi.cache`, reported `nbytes` on `DiskCache`, and required `__pyphi_cache_id__` on custom measures/normalizations/relations for disk-cache keys.
- Fix false reachability errors for rare but possible events. PyPhi now checks
  for a common predecessor without multiplying tiny probabilities. Bayesian
  marginalization tracks exponents on underflow and delays normalization through
  the weighted sum. Binary background averages near
  the subnormal range can use integer arithmetic on compact or streamed
  factors. The 4,096-entry limit applies to each integer table. An unresolved
  posterior raises `IntractableCauseInversionError`.
- Rescale extreme finite weights before sampling a transition row to prevent overflow and loss of precision near zero. Reuse prepared rows in state-by-state simulations.
- Factored system analysis now preserves ties between histories with tiny
  likelihoods, withholds a uniqueness certificate when no history is possible,
  and includes a certified unique cause or effect in its own `ties` family.
- Compute the reported likelihood of a factored cause from its original
  per-unit probabilities. Reconstructing it from the posterior could report
  a probability slightly above one, even for a certain outcome.
- A sparse IIT 4.0 `UPPER_BOUND` search could wrongly certify a unique
  effect state or overstate its margin when three scores were close.
  PyPhi now retains the strongest competitor when the winner changes.
- Keep upper-bound system analyses sparse when a specified state is supplied.
  If a cause posterior exceeds the elimination limit, raise an error before
  attempting a dense fallback. A forward cause repertoire with one selected
  entry now observes the same size limit as the full repertoire. Supplied
  state ties that still require a full structure or a canonicalized joint
  TPM above that limit raise a size error.
- Fixed floating-point probability-sum drift in macro TPM construction and cause/effect background marginalization on large substrates (14+ units), eliminated the unnecessary `2^n × 2^n` transition matrix at `micro_grain=1` and dense state-weight contraction, and updated `InvalidTPM` non-unit-sum messages so sums close to 1 report the exact value and offset instead of `"sum to 1, not 1"`.
- Use the supplied mechanism state in forward cause repertoires, including
  when units are given out of order. Forward repertoires in both directions
  now interpret Boolean state values as 0 and 1. Passing an unknown keyword
  to the forward cause dispatcher raises `TypeError`.
- Macro transition probabilities now keep a power-of-two scale through
  one-step grouping, input averaging and temporal background discounting.
  This can preserve a representable transition even when individual terms
  would round to zero. Small one-step tables also recompute subnormal
  entries from the individual binary64 factors to avoid rounding a
  constituent product twice. Building a dense temporal transition now takes work
  proportional to the number of entries.
- Fixed collection of campaigns with unit labels in their mechanism or purview scopes. Saved scopes now accept both unit labels and indices in JSON and MessagePack. Existing campaigns with labeled scopes can be collected without rerunning the workers.
- Recursive macro search skips incompatible background assignments. Explicitly constructed hierarchies reject overlapping background assignments among siblings.
- One-step macro units on large binary substrates now keep the joint
  posterior on their own background inputs. This avoids expanding unused
  inputs until after rounding. Adding unrelated macro units no longer
  disables the check for small positive probabilities in cases where
  `MacroSystem.from_micro` could reject a reachable state. Wider one-step
  products can be recomputed in blocks from the stored probabilities.
  The posterior calculation still has a limit on intermediate table sizes.
- Overlapping background inputs could make a one-step macro transition
  appear impossible after rounding. PyPhi now retries the calculation in
  smaller groups and restores their relative weights before summing. If
  the integer calculation still exceeds its budget, PyPhi raises
  `IntractableCauseInversionError` and leaves reachability undecided.
- `pyphi.macro.is_intrinsic_unit` now checks every supplied macro
  constituent. A parent can win its own comparison yet contain an
  ineligible unit. Its verdict then reports `INVALID_CONSTITUENT` with
  the child and its verdict in `failed_constituent`. Both this check and
  `competing_systems` reject malformed background apportionments before
  evaluating a candidate. When excluding the candidate itself, both
  recognize consistent changes of binary labels and constituent order.
  Discovery already uses admitted constituents.
- Intermediate rounding could make a rare macro state appear reachable
  or hide a reachable one, even when all microscopic transition probabilities
  were normal numbers. PyPhi now rechecks small probabilities across
  successive updates, ignores irrelevant output bits and includes the
  first normal exponent in its check. If the temporal calculation exceeds
  the integer budget, PyPhi raises `IntractableMacroTransitionError` and
  leaves reachability undecided.
- The Marshall et al. (2023) Figure 1 examples use the published truth table. The specified states and system integrated information change accordingly.
- The MCP `analyze` tool now limits partition enumeration when the exact
  dynamic program falls back to a sweep. The limit covers all tied specified
  states in the call. Check the partition count before using `confirm_large=true`
  to allow the full fallback.
- Keep mechanism partition ties, stopping points and margins consistent
  with a direct sweep when scores are close to zero.
  This can change the selected partition and its φ, including for rare
  causes whose likelihoods differ by very small amounts.
- Preserve the selected cause and partition margin in exact IIT 4.0
  searches when averaging over large input alphabets. A change in
  summation order could reverse close scores or report a zero margin.
- Fixed `substrate_generator.random_substrate(..., cm=...)` to sample sparse per-unit tables strictly over each unit's declared parents rather than failing connectivity validation or allocating `2**n` states; added domain and input-count validation across `ising`, `unit_functions`, `mechanisms`, and `weights`.
- Fixed `connectivity.block_cm` on 1-row, 1-column, and zero-column matrices to agree with `block_reducible`; vectorized `_connected` bitmask packing and registered `connectivity.row_masks` and `automorphism.canonical` in `pyphi.cache`.
- Decoupled pure topology helpers in `pyphi.graph` (`is_strongly_connected`, `strongly_connected_components`, `is_dag`, `in_degree`, `out_degree`) from optional `networkx`, eliminated throwaway `Substrate` construction in `substrate_from_networkx`, and accepted `os.PathLike` paths in `to_graphml`.
- Fixed `timescale.run_tpm` to reject negative, boolean, and non-integer `time_scale` values with `ValueError`, short-circuit 0- and 1-step runs, and evaluate conditional independence at `config.numerics.precision`.
- Fixed `EdgeCut.normalization_factor()` returning `inf` with a divide-by-zero warning on an all-zero cut matrix; it now returns `1.0`, matching the k-ary `alphabet_sizes` branch and `state_specification.normalization_factor`.
- Fixed `JointBipartition` and `JointTripartition` re-declaring parent `__slots__` (which duplicated slot descriptors on every subclass instance), `MICE.set_purview_ties()` passing unmaterialized iterators to tied peers, `_PartitionBase.cuts_connections()` failing on empty index sets, `cmp.numpy_aware_eq()` treating `bytes`/`bytearray` as integer sequences, `display.numbers.format_column()` exhausting single-use iterators, and `StateSpecification.to_pandas()` omitting attached node labels.
- Validated bijection coverage and injectivity in `relabel_sia()` (matching `relabel_ces()`) and switched `Distinctions.sum_phi()` and `Account._sum_alpha` to compensated summation (`math.fsum`).
- Improved floating-point accuracy of near-unity `log2(p / q)` calculations in
  `pyphi.measures.distribution` (`_scalar_log2_ratio` and
  `pointwise_mutual_information_vector`) and across IIT 4.0 and actual-causation
  kernels by using Sterbenz-exact `log1p((p - q) / q) / ln(2)` for ratios in
  `(0.5, 2.0)`. This eliminates catastrophic cancellation near `p ≈ q` (where
  `log2(p / q)` could lose hundreds to thousands of ULPs or collapse to zero).
- Rejected duplicate `unit_indices` in `validate.unit_labels` and unsized iterables in `validate.state_length`.
- Macro units now use the full history and generate complete truth tables
  when NumPy integers specify grains, dimensions, states or mapping entries.
  Fixed-width arithmetic could shorten the window, select the wrong entry
  or silently omit every candidate in an exhaustive mapping search.
- Save and reload cause-only or effect-only IIT 4.0 analyses in JSON and MessagePack. The missing direction remains `None` on the restored system state.
- `pyphi.formalism.phi` and `phi_max` now reuse iterator inputs for both the
  cause and effect calculations. Previously the first calculation could exhaust
  the mechanism, purview or explicit partitions and silently return zero. A
  mechanism and purview can also share an iterator in a mechanism MIP search.
- When `System.partitioned_repertoire` receives a `mechanism_state` for a
  composite measure or an effect distribution, each part now uses just its own
  entries. Supply one position per unit in `partition.mechanism` order.
  Negative, out-of-range, and wrong-length overrides now raise `ValueError`.
- Near the smallest normal probability, IIT 4.0 mechanism searches now check
  cuts in part order before discarding them. This preserves both early stops and
  the error for positive probabilities that underflow, even when the full cut
  and intact mechanism both have normal probabilities.
- Products of partition probabilities now return zero for impossible events even
  when NumPy raises on underflow and the zero follows a tiny partial product.
  PyPhi still raises `FloatingPointError` for a product of positive probabilities
  below the smallest normal float.
- Partition registries now reject custom schemes that cannot accept the labels passed during analysis. Mechanism schemes receive labels as a third positional argument and system schemes receive a `unit_labels` keyword.
- Preserve factored state certification across save and load. IIT 4.0 system results now expose the normalized score before the intrinsic-information cap as `partition_score`. The upper-bound guarantee applies to the minimum of this score for the reported specified state.
- Fixed `LocalProcessScheduler` prematurely gating generator inputs before checking `sequential_threshold`, wired `System.all_distinctions` through `parallel=`, and sped up greedy congruence tie resolution incrementally.
- Fixed `Transition` repertoire/probability/ratio methods crashing on unit labels and `Transition.state_probability` silently indexing state 0 on unit labels; added missing `MaximallyIrreducibleCauseOrEffect.__bool__` (and `signed_phi`/`signed_normalized_phi` forwarding), `JointTPM.unit_labels`, `PhiFold.plot()`, `pyphi.save()` error forwarding for structure views, and `unit_labels=` on `substrate_generator.create_substrate` (retaining `labels=` as an alias).
- Fixed Windows path formatting and UTF-8 file handling in config/MCP tests, Python 3.14t free-threaded `ContextVar` thread-inheritance isolation in `config.override()` tests, and optional `mcp` / `pytest` compatibility on the lowest-direct CI lane.
- State overrides and restricted states in system queries now use zero-based
  positions in each unit's alphabet. An invalid position raises an error even
  when that input has no effect. Booleans denote 0 and 1, including when
  replaying a specified state. Stateful information distances follow the given
  purview order. System construction still accepts alphabet labels.

  IIT 3.0 partition scores now display and serialize when a distance takes
  a state index. The index selects the distance entry. Only a supplied
  `StateSpecification` is saved as the result's specified state.
- Starting from the stored cause factors, preserve the specified cause and its intrinsic information when averaging
  over inputs or multiplying likelihoods would erase a possible state.
  System cuts retain the likelihood ratio even if both probabilities
  underflow. A mechanism partition that needs a positive likelihood below
  the smallest normal float now reports `FloatingPointError` consistently.
- Macro cause weights retain relative probabilities when different background
  states have extremely unlikely transitions. A reachable state can otherwise
  appear impossible or a valid cause can disappear when units are reordered.
- Merge congruent reading choices with exactly equal contributions to all relation sums before counting combinations for the joint search. This restores exact joint resolution in symmetric systems whose distinct choices fit the existing search budget.
- Record how tied readings were selected and preserve that information when saving a structure. Read `ces.big_phi_is_lower_bound` to check whether a scoped result certifies a lower bound for the same specified state. Structure cards flag greedy resolution.
- Fixed `CauseEffectStructure.relabel()` on disconnected systems and subsystems whose repertoires retain background axes. Relabeling preserves the target labels on state specifications and the absent direction of a cause-only or effect-only analysis.
- `sum_phi_by_distinction()` preserves repeated query positions for concrete
  relations. Apportioned sums and fold contributions keep very small
  densities that would otherwise round to zero before scaling.
- Registered `combinatorics.stirling_second_row`, `combinatorics.joint_partition_count`, and `partition._part_directions` in `pyphi.cache` and added nonnegative-input guards to combinatorial count helpers and `AnalyticalRelations.sample`/`sum_phi_moment`.
- Fixed empty `Relation`/`RelationFace` property guards, `NullRelations._share_totals`, and `partition.complete_joint_partition` on empty or list-returning schemes.
- Fixed `resolve_ties.CascadeLevel`/`ResolutionContext` to reject invalid ops and unknown postulates eagerly (instead of silently falling through to `min`), handled empty survivor sets after `filter` levels in `cascade`, and fixed `resolve_ties.purviews` to read `config.formalism.iit.purview_tie_resolution` at call time rather than lazily during iteration.
- Keep tied purviews in exact IIT 4.0 searches that stop at the first
  reducible partition. A later cut could incorrectly discard a purview
  and change the selected cause or effect.
- Fixed a crash during concurrent first reads, macro history replay with
  reordered labels, and loading under a different IIT preset.
  Saved analyses now share one system analysis, preserve ordered
  ties and nonfinite scientific values, and store shared repertoires and
  distinctions once. Estimator provenance is protected from edits through copies.
  Sweep and campaign exports preserve missing results alongside scalar values.
  The reader warns when an older JSON file cannot distinguish NaN from `None`.
  New files require a reader supporting format version 5. Versions 1 to 4
  remain readable. Missing provenance and normalized repertoire values without
  a recorded rule stay unknown. Recompute older results if you need alternatives
  the original writer omitted.
- Passing an iterator of directions or purviews now gives the same result
  as passing a tuple. Previously, state specification could exhaust the
  directions before partition search, and later mechanisms or directions
  could receive empty or unrestricted purview searches.
- Partition runners-up use the least strictly higher score. Close gaps
  are refined before subtraction, including when both values round to
  the same floating-point number.
- Evaluate a single forward probability from its per-unit factors without
  building the full distribution. Both `System.forward_effect_probability`
  and `System.forward_probability` honor a supplied `mechanism_state` on
  effect queries, including inputs given in a different order.
- Retain the effective scope on collected structures. Separate evaluated mechanisms from resolved distinctions and measured relation sums from lower bounds. The report's upper bounds describe the collected profile. The field `sum_phi_r_lower` may now be `None`, including on legacy reports.
- Count each explicit mechanism and purview once, including reordered sets and references by both label and index. Planning and analysis now check the named sets directly without enumerating unrelated subsets.
- `System.ces(distinctions=...)` keeps the scope of precomputed distinctions
  visible, including after a save and reload. This input alone cannot certify
  a lower bound for the receiving system. Slicing and filtering retain the
  purview limits and record the selected mechanisms.
- Fix cause-side tie handling and rival lower bounds in
  `pyphi.formalism.iit4._separable_mip`: replace `np.argsort`-based detour
  selection with explicit exclusion of the shared slot so tied reduced costs with
  different cut weights cannot repeat the forbidden all-same-block cause
  assignment and prune the true winning purview, mask non-empty cause blocks when
  `n_targets == 1`, and compute `_next_step_hint` rival bounds over all remaining
  receiver/block detours.
- Mechanism and purview searches now read a shared iterator only once, even
  when it appears in separate candidate lists. Reusing the same iterator
  could silently turn a mechanism or purview into the empty set and return
  zero integration.
- Preserve both the mechanism and purview when the same iterator supplies
  their units. Restricted intrinsic specifications now read Boolean values
  and sequences as individual states in the given unit order.
- Starting from the stored directional factor likelihoods, preserve cause
  selectivity and per-unit log-probability cut ratios in the sparse
  `mip_search="UPPER_BOUND"` evaluator (`pyphi.formalism.iit4._upper_bound_mip`)
  when positive joint likelihoods or cut averages would underflow float64,
  sharing the same per-unit log ratios across the heuristic sparse search and
  reported scores.
- `ces.induce()` and `ces.fold()` count each selected distinction once, even
  when it is named by both label and index. Folding an analytical fold keeps
  all relations incident to its selected distinctions.
- Preserve positional states in dynamics, sweeps and campaigns, including when replaying saved trajectories and sweep tables. Pass these states directly to `analyze_trajectory` or `sweep` even when integer labels differ from their positions.
- The Bound III construction profile preserves small positive losses near probability one and favors the largest raw loss on equal normalized scores. Its description clarifies the limits of the profile.
- Keep positional states consistent in actual-causation analyses, partitioned transitions and serialized results when integer state labels differ from their positions.
- Fix cause-side tie handling in `mip_search="UPPER_BOUND"` mechanism MIP search
  (`pyphi.formalism.iit4._upper_bound_mip`) by sharing
  `pyphi.formalism.iit4._separable_mip.optimal_slots` across `_optimal_slots_at_ratio`
  and `_two_block_mechanism_phase`. Prevents tied reduced costs with unequal cut
  weights from repeating a forbidden all-same-block cause assignment, which
  previously could return an illegal cause partition (`n=5`) or understate the
  true minimum below `EXACT` (`n=9`) under both IIT 4.0 presets.
- Fixed per-axis `marginalize_out` rounding drift, `PMI`/`GID` extreme-ratio overflow, `FactoredTPM` sub-tolerance boundary roundoff, `APMI` `+inf` fill, `_tied_with_extremum` int/float comparisons, canonical congruence-tie resolution, `automorphism.StructureSignature` tolerance comparisons, and `bounds.py` `n=1` / `TotalCut` / overflow edge cases.
- Replaced differenced relation fold and per-distinction sums with subtraction-free non-negative formulas, fixed `sample()` integer arithmetic, `phi_mean_std()` scaling, tolerance-clustered `phi_histogram()`, and concrete fold `maximal_relations()`.
- Fixed macro `_derive_units` loop order for `max_depth >= 2`, unified NumPy/trailing-window micro-history validation, aligned eager and gated exclusion cascades in `pyphi.condensation` to Algorithm A1 post-coverage tiers, fixed `timescale.run_cm` int64 overflow via boolean repeated squaring, fixed actual causation `allow_neg=True` (signed α minimization, preventive link retention, zero-probability limits) and bidirectional `account(t, mechanisms=..., purviews=...)`.
- Fixed `triggering_coefficient` numerical stability near $q=1$, deterministic triggered-state tie-breaking, `estimate` margin-gated complex identity and IIT 3.0 `screen_margin`, `Substrate.from_networkx` weighted-graph adjacency, `dynamics` row normalization and `clamp` handling, `landscape` `switch_distances` / `weight_axis` / `perturb` / `optimize` edge cases, and `substrate_generator` per-submechanism weight binding, `expit` overflow, zero-sum normalization, and `compensatory_pareto`.
- Made `config.override()` thread-safe via `contextvars.ContextVar` and propagated caller contexts into `LocalThreadScheduler` workers via `copy_context().run`.
- Made `get_num_processes()` respect `PYPHI_PARALLEL_WORKERS`, Slurm, HTCondor, cgroup v1/v2 quotas, and CPU affinity; pinned BLAS threads to 1 in loky and HTCondor workers; and disabled nested worker pools at all parallel backends (`local`, `thread`, `dask`).
- Hardened distributed campaigns (`pyphi.campaign`): apply task `config_overrides`, verify manifest config/task/substrate digests on `collect()`, preserve exact cross-shard `partition_margin` and full `partition_ties`, preserve completed retries and edited memory requests, enforce `min(cgroup, request)` memory ceiling, and record unreachable `System` construction errors cleanly as task outcomes.
- Fixed `DiskCache` scheme identity and harmless-kwarg cache hits (`progress=False`), unified thread-safe memory-ceiling eviction, and ensured `estimate_analysis` validates `Substrate` input cleanly.
- Fixed eager registry validation for all string-valued configuration options, empty/comment-only `pyphi_config.yml` handling (and skipped startup registry imports when a local YAML file changes no defaults, speeding cold `import pyphi` ~5×), custom registered `distinction_phi_normalization` names, HTML subscript rendering on underscored labels, `ces.relabel()` & `relabel_sia` runner-up partition relabeling, `ces.components` under `ANALYTICAL`, `ces_distance` on structures, `Displayable` dataclass `__repr__` preservation, and strict validation of malformed serialized inputs.
- Fixed `plot_ces` `matrix` and `scatter` views to use exact closed-form relation pair sums independent of `max_relations`.
- Fixed `highlight_phi_fold`, k-ary `plot_dynamics`, `plot_tpm` (`Substrate`/`FactoredTPM`/k-ary/size guard), `plot_repertoires` (cause y-axis label, `Analysis` support, IIT 3.0 error), and `plot_ces` argument validation.
- Hardened the MCP server: restricted `inspect` attribute traversal, capped `repr` size, guarded `plot(kind="tpm")` above 4,096 states, shared a single `plotly.min.js` per process with `atexit` temp-folder cleanup, serialized saturated `sum_phi_relations`/`big_phi` with `log2_sum_phi_relations`, and made `pyphi-mcp install`/`uninstall` atomic and safe against user-text loss or unbalanced markers.
- Fixed `marshall_2023_fig3_substrate` default documentation and variant validation.
- Averaging a large input alphabet could reverse the selected cause.
  PyPhi now pairs terms in the same order whether it computes one output
  probability or the full distribution.

### Documentation

- The documentation toolchain is rebuilt: pydata-sphinx-theme, MyST Markdown
  with build-time-executed code cells, notebook pairing with Colab links
  (each Colab notebook starts with an install cell), an API reference
  generated from the current module layout on every build, and a docs CI
  job that fails on any warning or failed cell.
- The documentation is overhauled for the IIT 4.0 (2026) default: getting
  started and the theory pipeline run on the paper's Fig. 1A network, a
  worked tutorial follows the paper's Figs. 1→2→4, and a theory page
  explains the intrinsic-information requirement and why deterministic
  systems compute φₛ = 0.
- New theory pages and tutorials: computational complexity (per-stage cost
  derivations for every formalism, confirmed empirically, and which
  configuration settings extend the tractable system size), macro units and
  exclusion across grains, recursive exclusion, and the intrinsic-units
  tutorial. The theory pages, the glossary, the `Substrate.complexes`
  docstring and the MCP references define a complex by the recursive
  exclusion rule: accept the candidate with the highest φₛ, exclude every
  candidate that overlaps it, and repeat on the rest.
- New how-to guides: sweeps, selection margins and tie-breaking, substrate
  parameter landscapes, the relations query interface, visualization, the
  grain search, cluster campaigns, and running PyPhi on an HTCondor cluster
  (CHTC). The tie-breaking guide explains which ties can change values
  (system-partition and state ties can change φₛ, and purview ties can
  change Φ), describes the `sia_tie_resolution` default (smallest normalized
  φ, then largest raw φ), and explains how values within `precision` of a
  tie are reported.
- A migration guide for pre-2.0 code ships as an MCP reference topic with a
  matching `migrate_code` prompt.
- Documentation accuracy sweep with an executed build: theory pages, the worked
  example, and the getting-started guide no longer narrate 2023-formalism φₛ
  values over cells executing under the 2026 default (the worked example now
  pins the paper's formalism and reproduces its published numbers); `analyze()`
  is no longer described as searching for the complex; the migration guides'
  IIT 3.0 recipes use complete presets; the README example uses the IIT 4.0
  paper's system and labels φₛ and Φ correctly; and the MCP reference content's
  complexity formulas, tie-resolution description, state-ordering example, and
  configuration recipes are corrected.
- A `reproducible-work` reference topic covering seeding, the `pyphi.provenance`
  writers, the no-clobber filename convention, and saving per-trial values
  alongside summaries. Available through `get_iit_reference` and as the
  `pyphi://theory/reproducible-work` resource.
- Public docstrings, the documentation, and the bundled MCP reference now
  consistently call Mayner et al. (2026) Eq. 23 the intrinsic-information
  requirement ("with" / "without the requirement") rather than a cap.

- A configuration reference page lists every option with its layer and default,
  generated from the configuration classes, followed by their documentation.

- A reference page lists every registered example network with its size and
  source, generated from the registry at build time.
- A FAQ and troubleshooting page: zero φₛ, numbers that differ from a paper or
  from 1.x, unreachable states, conditional dependence, capped estimates, long
  runs, ties, and configuration drift.
- A glossary of the terms the documentation and the IIT 4.0 papers use, each
  entry pointing to the page that treats it.
- New how-to, "Build a substrate": from a transition probability matrix, from a
  weight matrix with logistic units, from a function per unit, and from recorded
  transitions, with the checks to run before analyzing.
- New how-to, "Estimate the cost before you run": the practical ceilings,
  `estimate_analysis` with its counting budget, and what to reduce.

- New how-to, "Read a result": every row of the analysis and system cards, the
  letter-case convention of purview labels, and the two different reasons a
  system's φₛ can be zero.
- The MCP `estimate_cost` tool and the `performance` reference say which axes
  `estimated_cpu_seconds` covers: the distinction axis only, so a system-φ
  estimate reports counts without a time and a full estimate is a lower bound.

- The migration guide gains the example-network renames, a table from every 1.x
  configuration option to its 2.0 location, the renamed option values, a table
  of the quantities (1.x `compute.phi` is `analysis.phi` under IIT 3.0), a
  table of result attributes, rows for `compute.complexes`, `condensed`,
  `all_complexes`, `subsystem.network` and `TransitionSystem.from_substrate`,
  rows for the 4.0-branch names `purview_state` and `intrinsic_information`,
  the modules `new_big_phi`, `network_generator` and `metrics`, and the
  removed 1.x partition classes, a note that a 1.x partition scheme value is
  rejected when written, and a Macro section: 1.x macro values do not
  reproduce, and 1.x IIT 3.0 values agree to about 1e-5. A final section,
  also in the MCP `migration` reference, covers upgrading from a 2.0 release
  candidate: the calls that now return different numbers without an error,
  and every name that changed between rc3 and 2.0.0.
- `PhiPosterior`, `phi_posterior` and the `pyphi.estimate` module describe
  their samples as φₛ (`sia.phi`) of the candidate system. The sweep how-to
  says that IIT 3.0 cells hold `NaN` in the margin columns, and the
  earlier-versions and relational-structure how-to pages name the `emd` and
  `visualize` extras they need. The visualization how-to shows how to save
  the figure a plotting helper returns.
- The IIT 4.0 demo notebook is now rendered in full on its tutorial page from
  stored outputs.
- The documentation site has a new visual design: a palette anchored on the
  result cards' cause and effect colours, IBM Plex type, Selenized code blocks
  in both themes, restyled cards, tables, and admonitions, a landing page that
  leads with the section cards, an announcement bar, a version switcher, and a
  sidebar citation.
- Every configuration option carries a docstring stating what it controls, its
  accepted values, and which preset changes it; the configuration reference
  lists them by layer with their defaults and renders the full descriptions.
- Reference has an executed gallery of the example networks, rendered from the
  objects themselves, and the hand-copied TPM and connectivity-matrix tables
  were removed from the `pyphi.examples` docstrings.
- The conditional-independence theory page now opens with the reasoning behind
  the assumption: a substrate is a complete causal model whose transitions are
  defined by intervention, so units act only across steps and their joint
  transition factors per unit.
- Docs describe an excluded candidate with higher φₛ in plain words instead of a
  coined term, and refer to the default formalism as IIT 4.0 (2026) rather than
  a refinement.
- Docstrings, the bundled MCP reference topics, the documentation pages, the
  changelog, and the demo notebook no longer carry development narrative
  (verification stories, work-item labels, test-suite references, design
  defences); they describe what the code is and does.
- The documentation site now publishes `llms.txt` and `llms-full.txt` (the
  narrative pages as one markdown file) and a sitemap, and the landing page and
  README point AI assistants at the MCP server, the per-page sources, and the
  intersphinx inventory.
- The documentation site is restyled: a teal accent, figures drawn while
  building the docs (and the precomputed complexity figures) on a transparent
  ground in the site palette so they read in both themes, φₛ and the other
  subscripted quantities written as math in prose, page titles of the form "Page
  — PyPhi", Open Graph tags for link previews, an install line and a four-line
  example on the landing page, Ctrl+B (Cmd+B) to toggle the sidebar, and the
  how-to guides and the what's-new page ordered by how soon a reader needs each
  item, the latter with a new part on ergonomics and quality of life.
- Checked the glossary against the IIT wiki glossary: self-relations are now
  covered, "minimum partition" replaces "minimum information partition" in the
  IIT 4.0 docs and docstrings (the actual-causation paper keeps the older name),
  and twelve terms were added (unit, order, cause–effect state, congruent,
  normalized φ, partition scheme, preset, SIA, relation face, degree, unfolding,
  condensation, tie, grain).
- The documentation, the API docstrings, the MCP reference content, and the
  `pyphi` skill describe the theory PyPhi computes as IIT, citing
  Albantakis et al. (2023) and Mayner, Marshall & Tononi (2026) together.
  Earlier versions are covered on one page and in the `configuration` and
  `migration` references; the page gives a session-wide recipe that works
  for every preset and links to the layered `pyphi_config_3.0.yml`.
- Statements about IIT in the MCP reference content, docstrings, and theory
  docs were checked against the published IIT 4.0 paper and its S1 and S2
  Texts: φₛ = 0 under the default can come from ii(s) = 0 as well as from
  reducibility; equation citations use the published numbering (Φ is Eq. 59,
  the Φ-structure Eq. 58, the specified-state search Eqs. 12–13); background
  conditions are described as causally marginalized conditional on the current
  state; and the IIT 3.0 preset's background convention is identified as PyPhi
  1.x's rather than Oizumi et al. (2014)'s.
- The intrinsic-units paper is cited in its published version (Marshall,
  Findlay, Albantakis & Tononi 2026, *Neuroscience of Consciousness*
  2026(1): niag013), with its equation and example numbering, which differs
  from the preprint's: the unit tuple is Eq. 12, the intrinsic-unit criteria
  Eqs. 16–17, the disjointness condition Eq. 19, and exclusion across grains
  Eq. 20; the coarse-graining and black-boxing examples are Examples 2 and 3.
  The documented mapping count gives the published total of
  2^(2^(τ'|V|)) − 2 non-constant mappings, alongside the halved count PyPhi
  enumerates up to complementation of the macro state labels.
- A how-to page, "Use PyPhi with an AI assistant", introduces IIT Expert for
  questions about the theory alongside the PyPhi MCP server for computation.
- The documentation serves its fonts from the site itself and preloads the
  faces used above the fold; "Open in Colab" links open in a new tab.
- The campaign guide explains why `ordering="bottleneck_first"` can increase
  the work on sparse substrates. The IIT 4.0 runner evaluates a reordered
  stride in full so the merge can apply the early stop in the original order.
- Revised the 2.0 documentation: redesigned `whats-new-in-2.0.md` around progressive disclosure and a native two-panel performance figure, updated the computational-complexity page with measured scaling of the exact partition searches, corrected the landscape, visualization, configuration, migration, and MCP-server pages, added IIT 4.0 citations to `CITATION.cff`, and completed `Parameters` sections and types across previously incomplete docstrings.
- The tie-breaking guide now shows how stopping a partition search early can
  change IIT 4.0 results near zero. It explains how to compare settings and
  why a full search can still report different signed values when units are
  reordered.
- Added a reproducible release benchmark harness (`scripts/benchmark_2_0_release.py`) and figure builder (`scripts/build_release_figures.py`) generating the measured metrics dataset (`docs/_static/pyphi-2.0-metrics.json`), native performance plot (`docs/_static/whats-new-performance.{svg,png}`), and refreshed OpenGraph / GitHub social preview card (`docs/_static/pyphi-social-card.png`).
- Clarify when scoped Φ bounds a full structure and how congruence affects workload estimates. The scaling benchmark counts analytical relations without enumerating them.

### Refactor

- Benchmark imports and rendering checks exercise installed wheel extras. Nightly comparisons resume from a baseline compatible with the Unit API ([#143](https://github.com/wmayner/pyphi/issues/143)).
  CI compares measured workload coverage and checks release metadata with
  locked tooling.

- The computational core is layered: stateless repertoire algebra and TPM
  kernels in `pyphi.core`, formalism strategy objects in `pyphi.formalism`
  (IIT 3.0 / IIT 4.0 / actual causation), and frozen `Substrate` / `System`
  value types — with runtime-checkable Protocols and registration-time
  validation at the dispatch points, and an architectural test pinning the
  models tier as pure data.
- The models tier is one concept per file, and heavy parent back-references
  are gone from result types: results store the metadata they need, so
  mathematically equivalent results compare equal and serialize compactly.
- Caching has a single observability interface: `pyphi.cache.info()` reports
  per-cache statistics, `clear_all()`/`clear(name)` reset them, and the
  kernel cache respects the configured memory limit.
- Parallel execution is unified on a typed `Scheduler` Protocol with one
  `map_reduce()` path (process, thread, and Dask backends;
  `parallel_backend="auto"` selects threads on free-threaded runtimes).


1.2.0
-----
_2019-06-21_

### Fixes

- Fixed a bug introduced into `pyphi.utils.load_data()` by a breaking change
  in recent versions of NumPy that caused an error on import.
- Fixed a bug where changing `config.PRECISION` dynamically did not change
  `constants.EPSILON`, causing some comparisons that relied on
  `constants.EPSILON` to not reflect the new precision.
- Changing `config.FS_CACHE_DIRECTORY` and `config.FS_CACHE_VERBOSITY` now
  causes a new `joblib.Memory` cache to be created. Previously, changing these
  options dynamically had no effect.
- Made test suite compatible with stricter usage of `pytest` fixtures
  required by recent versions of `pytest`.

### API additions

- Added `pyphi.tpm.reconstitute_tpm()`.

### API changes

- Renamed `pyphi.partition.partition_registry` to
  `pyphi.partition.partition_types`.
- Renamed `pyphi.distance.bld()` to `pyphi.distance.klm()`.
- Fixed the connectivity matrix of the `disjunction_conjunction_network()`.
- Removed `'expanded_*_reperotire'` attributes of JSON-serialized `Concept`s.

### Config

- Added the `WELCOME_OFF` option to turn off the new welcome message.

### Documentation

- Added documentation for the `partition_types` registry.
- Added documentation for the filesystem and database caches.


1.1.0
-----
_2018-05-30_

### Fixes

- Fixed a memory leaked when concepts returned by parallel CES computations
  were returned with distinct subsystem objects. Now all objects in a CES share
  the same subsystem reference.
- Fixed a race condition caused by newly introduced `tqdm` synchronization.
  Removed the existing `ProgressBar` implementation and pinned `tqdm` to
  version >= 4.20.0.
- Made model hashes deterministic (6b59061). This fixes an issue with the Redis
  MICE cache in which cached values were not shared between processes and
  program invocations.
- Fixed the connectivity matrix in `examples.disjunction_conjunction.network()`.

### API additions

- Added a `NodeLabels` object for managing the labels of network elements. Most
  models now carry a `NodeLabels` instance that is used for string formatting.
- Added the `cut_node_labels` property to `Subsystem` and `MacroSubsystem`.
- Added `utils.time_annotated` decorator to measure execution speed.

### API changes

- Specifying the nodes of a `Subsystem` is now optional. If not provided, the
  subsystem will cover the entire network.
- Removed the `labels2indices`, `indices2labels` and `parse_node_indices`
  methods from `Network`, and the `indices2labels` method from `Subsystem`.
- Renamed `config.load_config_file` to `config.load_file`, and
  `config.load_config_dict` to `config.load_dict`
- Removed backwards-compatible `Direction` import from `constants` module.
- Renamed `macro.coarse_grain` to `coarse_graining`.
- Exposed `coarse_grain`, `blackbox`, `time_scale`, `network_state` and
  `micro_node_indices` as attributes of `MacroSubsystem`.

### Config

- Removed the `LOG_CONFIG_ON_IMPORT` configuration option.


1.0.0 :tada:
------------
_2017-12-21_

### API changes

#### Modules

- Renamed:
  - `compute.big_phi` to `compute.network`
  - `compute.concept` to `compute.subsystem`
  - `models.big_phi` to `models.subsystem`
  - `models.concept` to `models.mechanism`

#### Functions

- Renamed:
  - `compute.main_complex()` to `compute.major_complex()`
  - `compute.big_mip()` to `compute.sia()`
  - `compute.big_phi()` to `compute.phi()`
  - `compute.constellation()` to `compute.ces()`
  - `compute.conceptual_information()` to `compute.conceptual_info()`
  - `subsystem.core_cause()` to `subsystem.mic()`
  - `subsystem.core_effect()` to `subsystem.mie()`
  - `subsystem.mip_past()` to `subsystem.cause_mip()`
  - `subsystem.phi_mip_past()` to `subsystem.phi_cause_mip()`
  - `subsystem.phi_mip_future()` to `subsystem.phi_effect_mip()`
  - `distance.small_phi_measure()` to `distance.repertoire_distance()`
  - `distance.big_phi_measure()` to `distance.system_repertoire_distance()`
  - For all functions in `convert`:
    - `loli` to `le` (little-endian)
    - `holi` to `be` (big-endian)
- Removed `compute.concept()`; use `Subsystem.concept()` instead.

#### Arguments

- Renamed `connectivity_matrix` keyword argument of `Network()` to `cm`

#### Objects

- Renamed `BigMip` to `SystemIrreducibilityAnalysis`
  - Renamed the `unpartitioned_constellation` attribute to `ces`
  - `sia` is used throughout for attributes, variables, and function names
    instead of `big_mip`
- Renamed `Mip` to `RepertoireIrreducibilityAnalysis`
  - Renamed the `unpartitioned_repertoire` attribute to `repertoire`
  - `ria` is used throughout for attributes, variables, and function names
    instead of `mip`
- Renamed `Constellation` to `CauseEffectStructure`
  - `ces` is used throughout for attributes, variables, and function names
    instead of `constellation`
- Renamed `Mice` to `MaximallyIrreducibleCauseOrEffect`
  - `mic` or `mie` are used throughout for attributes, variables, and function
    names instead of `mip`

- Similar changes were made to the `actual` and `models.actual_causation`
modules.

#### Configuration settings

- Changed configuration settings as necessary to use the new object names.

#### Constants

- Renamed `Direction.PAST` to `Direction.CAUSE`
- Renamed `Direction.FUTURE` to `Direction.EFFECT`

### API additions

#### Configuration settings

- Added `CACHE_REPERTOIRES` to control whether cause/effect repertoires are
  cached. Single-node cause/effect repertoires are always cached.
- Added `CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA` to control whether
  subsystem caches are cleared after calling `compute.sia()`.

#### Objects

- Added two new objects, `MaximallyIrreducibleCause` and
  `MaximallyIrreducibleEffect`, that are subclasses of
  `MaximallyIrreducibleCauseOrEffect` with a fixed direction.

### Refactor

- Moved network-level functions in `compute.big_phi` to
  `pyphi.compute.network`
- Moved subsystem-level functions in `compute.big_phi` and `compute.concept` to
  `compute.subsystem`

### Documentation

- Added a description of TPM representations.
- Improved the explanation of conditional independence and updated the example
  to reflect that PyPhi now raises an error if a conditionally-dependent TPM is
  provided.
- Added detailed installation instructions.
- Little-endian and big-endian replace LOLI and HOLI terminology
- Added documentation for the following modules:
  - `distribution`
  - `cache`
  - `compute.parallel`
  - `compute` top-level module
  - `module` top-level module


0.9.1
-----
_2017-12-21_

### Fixes
- Refactored parallel processing support to fix an intermittent deadlock.


0.9.0
-----
_2017-12-04_

### API changes
- Many functions have been refactored to different modules; see the "Refactor"
  section for details.
- `compute.possible_complexes` no longer includes the empty subsystem.
- Made `is_cut` a property.
- Renamed `macro.list_all_partitions` and `macro.list_all_groupings` to
  `all_partitions` and `all_groupings`. Both are now generators and return
  nested tuples instead of lists.
- Moved `macro.make_mapping` to `CoarseGrain.make_mapping`.
- Moved `macro.make_macro_tpm` to `CoarseGrain.macro_tpm`.
- Added blackbox functionality to `macro.emergence`. Blackboxing and coarse-
  graining are now parametrized with the `blackbox` and `coarse_grain`
  arguments.
- Removed `utils.submatrix`.
- Made `Network.tpm` and `Network.cm` immutable properties.
- Removed the `purview` argument from `Subsystem.expand_repertoire`.
- Moved `validate.StateUnreachableError` and `macro.ConditionallyDependentError`
  to the `exceptions` module.
- Removed perturbation vector support.
- Changed `tpm.marginalize_out` to take a list of indices.
- Fixed `macro.effective_info` to use the algorithm from the macro-micro paper.
- Replace `constants.DIRECTIONS`, `constants.PAST`, and `constants.FUTURE` with
  a proper `Enum` class: `constants.Direction`. Past and future are now
  represented by `constants.Direction.PAST` and `constants.Direction.FUTURE`.
- Simplified logging config to use `config.LOG_STDOUT_LEVEL`,
  `config.LOG_FILE_LEVEL` and `config.LOG_FILE`.
- Removed the `location` property of `Concept`.

### API additions
- Added `subsystem.evaluate_partition`. This returns the φ for a particular
  partition.
- Added `config.MEASURE` to choose between EMD, KLD, or L1 for distance
  computations.
- Added `macro.MacroSubsystem`. This subclass of `Subsystem` is used to performs
  macro computations.
- Added `macro.CoarseGrain` to represent coarse-grainings of a system.
- Added `macro.Blackbox` to represent system blackboxes.
- Added `validate.blackbox` and `validate.coarse_grain`.
- Added `macro.all_coarse_grains` and `macro.all_blackboxes` generators.
- Added `Subsystem.cut_indices` property.
- Added `Subsystem.cm` connectivity matrix alias.
- Added `utils.all_states`, a generator over all states of an `n`-element
  system.
- Added `tpm.is_state_by_state` for testing whether a TPM is in state-by-state
  format.
- `Network` now takes an optional `node_labels`  argument, allowing nodes to be
  referenced by a canonical name other than their indices. The nodes of a
  `Subsystem` can now be specified by either their index or their label.
- Added `models.normalize_constellation` for deterministically ordering a
  constellation.
- Added a `Makefile`.
- Added an `exceptions` module.
- Added `distribution.purview` for computing the purview of a repertoire.
- Added `distribution.repertoire_shape`.
- Added `config.PARTITION_TYPE` to control the ways in which φ-partitions are
  generated.
- Added more functions to the `convert` module:
  - `holi2loli` and `loli2holi` convert decimal indices between **HOLI** and
    **LOLI** formats.
  - `holi2loli_state_by_state` and `loli2holi_state_by_state` convert between
    **HOLI** and **LOLI** formats for state-by-state TPMs.
  - Added short aliases for some functions:
    - `h2l` is `holi2loli`
    - `l2h` is `loli2holi`
    - `l2s` is `loli_index2state`
    - `h2s` is `holi_index2state`
    - `s2h` is `state2loli_index`
    - `s2l` is `state2holi_index`
    - `h2l_sbs` is `holi2loli_state_by_state`
    - `l2h_sbs` is `loli2holi_state_by_state`
    - `sbn2sbs` is `state_by_node2state_by_state`
    - `sbs2sbn` is `state_by_state2state_by_node`
- Added the `Constellation.mechanisms`, `Constellation.labeled_mechanisms`, and
  `Constellation.phis` properties.
- Add `BigMip.print` method with optional `constellations` argument that allows
  omitting the constellations.

### Refactor
- Refactored the `utils` module into the `connectivity`, `distance`,
  `distribution`, `partition`, `timescale`, and `tpm` modules.
- Existing macro coarse-grain logic to use `MacroSubsystem` and `CoarseGrain`.
- Improved string representations of PyPhi objects.
- Refactored JSON support. The `jsonify` module now dumps PyPhi models to a
  a format which can be loaded to reproduce the full object graph of PyPhi
  objects. This causes backwards incompatible changes to the JSON format of
  some model representations.
- Refactored `pyphi.config` to be an object. Added validation and callbacks for
  config options.

### Optimizations
- Added an analytic solution for the EMD computation between effect
  repertoires.
- Improved the time complexity of `directed_bipartition_of_one` from
  exponential to linear.

### Documentation
- Updated documentation and examples to reflect changes made to the `macro` API
  and usage.
- Added documentation pages for new modules.


0.8.1
------------------
_2016-02-11_

### Fixes
- Fixed a bug in `setup.py` that prevented installation.


0.8.0
------------------
_2016-02-06_

### API changes
- Mechanisms and purviews are now passed to all functions and methods in node
  index form (e.g. `(0, 1, 3)`). Previously, many functions took these
  arguments as `Node` objects. Since nodes belong to a specific `Subsystem` it
  was possible to pass nodes from one subsystem to another subsystem's methods,
  leading to incorrect results.
- `constellation_distance` no longer takes a `subsystem` argument because
  concepts in a constellation already reference their subsystems.
- Moved `utils.cut_mechanism_indices` and `utils.mechanism_split_by_cut` to
  to `Cut.all_cut_mechanisms` and `Cut.splits_mechanism`, respectively;
  moved `utils.cut_mice` to `Mice.damaged_by_cut`.
- `Concept.__eq__`: when comparing concepts for equality, we no longer directly
  check equality of their subsystems. Concept equality is now defined as
  follows:
    - Same φ
    - Same mechanism node indices cause/effect purview node indices
    - Same mechanism state
    - Same cause/effect repertoires
    - Same networks
  This allows two concepts to be equal when _e.g._ the only difference between
  them is that one's subsystem is a superset of the other's subsystem.
- `Concept.__hash__`: the above notion of concept equality is also implemented
  for concept hashing, so two concepts that differ only in that way will have
  the same hash value.
- Disabled concept caching; removed the `config.CACHE_CONCEPTS` option.

### API Additions
- Added `config.REPR_VERBOSITY` to control whether `__reprs__` of PyPhi models
  use pretty string formatting and control the verbosity of the output.
- Added a `Constellation` object.
- Added `utils.submatrix` and `utils.relevant_connections` functions.
- Added the `macro.effective_info` function.
- Added the `utils.state_of` function.
- Added the `Subsystem.proper_state` attribute. This is the state of the
  subsystem's nodes, rather than the entire network state.
- Added an optional Redis-backed cache for Mice objects. This is enabled with
  `config.REDIS_CACHE` and configured with `config.REDIS_CONFIG`.
- Enabled parallel concept evaluation with `config.PARALLEL_CONCEPT_EVALUATION`.

### Fixes
- `Concept.eq_repertoires` no longer fails when the concept has no cause or
  effect.
- Fixed the `Subsystem.proper_state` attribute.

### Refactor
- Subsystem Mice and cause/effect repertoire caches; Network purview caches.
  Cache logic is now handled by decorators and custom cache objects.
- Block reducibility tests and Mice connection computations.
- Rich object comparisons on phi-objects.

### Documentation
- Updated documentation and examples to reflect node-to-index conversion.


0.7.5 [unreleased]
------------------
_2015-11-02_

### API changes
- Subsystem states are now validated rather than network states. Previously,
  network states were validated, but in some cases there can be a
  globally-impossible network state that is locally possible for a subsystem
  (or vice versa) when considering the subsystem's TPM, which is conditioned
  on the external nodes (i.e., background conditions). It is now impossible to
  create a subsystem in an impossible state (a `StateUnreachableError` is
  thrown), and accordingly no 𝚽 values are calculated for such subsystems; this
  may change results from older versions, since in some cases the calculated
  main complex was in fact in an impossible. This functionality is enabled by
  default but can be disabled via the `VALIDATE_SUBSYSTEM_STATES` option.


0.7.4 [unreleased]
------------------
_2015-10-12_

### Fixes
- Fixed a caching bug where the subsystem's state was not included in its hash
  value, leading to collisions.


0.7.3 [unreleased]
------------------
_2015-09-08_

### API changes
- Heavily refactored the `pyphi.json` module and renamed it to `pyphi.jsonify`.


0.7.2 [unreleased]
------------------
_2015-07-01_

### API additions
- Added `convert.nodes2state` function.
- Added `constrained_nodes` keyword argument to `validate.state_reachable`.

### API changes
- Concept equality is now more permissive. For two concepts to be considered
  equal, they must only have the same φ, the same mechanism and purviews (in
  the same state), and the same repertoires.


0.7.1
------------------
_2015-06-30_

### API additions
- Added `purviews`, `past_purviews`, `future_purviews` keyword arguments to
  various concept-calculating methods. With these, the purviews that are
  considered in the concept calculation can be restricted.

### API changes
- States are now associated with subsystems rather than networks. Functions in
  the `compute` module that operate on networks now also take a state.

### Fixes
- Fixed a bug in `compute._constellation_distance_emd` where partitioned
  concepts were unable to be moved to the null concept for the EMD calculation.
  In some cases, the partitioned system has *greater* ∑φ than the unpartitioned
  system; therefore it must be possible for the φ of partitioned-constellation
  concepts to be moved to the null concept, not just vice versa.
- Fixed a bug in `compute._constellation_distance_emd` where it was possible to
  move concepts around within their own constellation; the distance matrix now
  disallows any such intraconstellation paths. This is important because in
  some cases paths from a concept in one constellation to a concept the other
  can actually be shorter if a detour is taken through a different concept in
  the same constellation.
- Fixed a bug in `validate.state_reachable` where network states were
  incorrectly validated.
- `macro.emergence` now always returns a macro-network, even when 𝚽 = 0.
- Fixed a bug in `repr(Network)` where the perturbation vector and connectivity
  matrix were switched.

### Documentation
- Added example describing “magic cuts” that, counterintuitively, can create
  more concepts.
- Updated existing documentation to the new subsystem-state association.


0.7.0
------------------
_2015-05-08_

### API additions
- `pyphi.macro` provides several functions to analyze networks over different
  spatial scales.
- `convert.conditionally_independent(tpm)` checks if a TPM is conditionally
  independent.

### API changes
- Φ and φ values are now rounded to `config.PRECISION` when stored on objects.

### Fixes
- Tests for `Subsystem_find_mip_parallel` and `Subsystem_find_mip_sequential`.
- Slow tests for `compute.big_mip`.

### Refactor
- Subsystem cause and effect repertoire caching.

### Documentation
- Added XOR and Macro examples.


0.6.0
------------------
_2015-04-20_

### Optimizations
- Pre-compute and cache possible purviews.
- Compute concept distance over least-common-purview rather than whole system.
- Store `relevant_connections` on MICE objects for MICE cache checking.
- Only recheck concepts and cut mechanisms after a system cut.

### API additions
- The new configuration option `CUT_ONE_APPROXIMATION` gives an approximation
  of Φ by only considering cuts that cut off a single node.
- Formerly, the configuration was always printed when PyPhi was imported. Now
  this can be suppressed by setting the `LOG_CONFIG_ON_IMPORT` option to
  `false` in the `pyphi_config.yml` file.

### Fixes
- Bipartition function.
- MICE caching.


0.5.0
------------------
_2015-03-02_

### Optimizations
- Concepts are only recomputed if they could have been changed by a cut.
- Cuts are evaluated individually, rather than in bidirectional pairs, which
  allows for better parallel performance.

### API changes
- Removed the unused `validate.nodelist` function.

### API additions
- The new configuration option `ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS` gives
  an approximation of Φ by only recomputing concepts that exist in the
  unpartitioned constellation. This is much faster in certain cases.
- The methods used in determining whether a cut could effect a concept are
  exposed via the `utils` module as:
    - `utils.cut_mechanism_indices`
    - `utils.cut_concepts`
    - `utils.uncut_concepts`
- Added the `pyphi.Subsystem.connections_relevant_for_concept` method.
- Added the `pyphi.Subsystem.cut_matrix` property.

### Fixes
- `pyphi.compute.main_complex` now returns an empty `BigMip` if there are no
  proper complexes.
- No longer using LRU-caches implemented as a circular, doubly-linked list;
  this was causing a huge number of recursive calls when pickling a `Subsystem`
  object (since caches are stored on subsystems since v0.3.6) as `pickle`
  traversed the (potentially very large) cache.
- `pyphi.json.make_encodable` now properly handles NumPy numeric types.


0.4.0
-----
_2015-02-23_

### Optimizations
- `compute.big_mip` is faster for reducible networks when executed in parallel;
  it returns immediately upon finding a reducible cut, rather than evaluating
  all cuts. **NOTE:** This introduces a race condition in cases where there is
  more than one reducible cut; there is no guarantee as to which cut will be
  found first and returned.
- `compute.complexes` prunes out subsystems that contain nodes without either
  inputs or outputs (any subsystem containing such a node must necessarily have
  zero Φ).

### API changes
- `compute.complexes`: returns only irreducible MIPs; see optimizations.
- `compute.big_mip`
  - New race condition with cuts; see optimizations.
  - The single-node and null `BigMip`'s constellations are now empty tuples
    instead of empty lists and `None`, respectively.
- `models.Concept.eq_repertoires` no longer ensures that the networks of each
  concept are equal; it only checks if the repertoires are the same.

### API additions
- `compute.all_complexes` returns the `BigMip` of every subsystem in the
  network's powerset (including reducible ones).
- `compute.possible_main_complexes` returns the subsystems that survived the
  pruning described above.

### Fixes
- Network tests.

### Refactor
- Network attributes. They're now implemented as properties (with getters and
  setters) to facilitate changing them properly. It should be possible to use
  the same network object with different states.
- Network state validation.
- `utils.phi_eq` is used wherever possible instead of direct comparisons to
  `constants.EPSILON`.
