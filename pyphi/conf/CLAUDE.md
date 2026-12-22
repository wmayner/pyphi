# Configuration options reference

The option-by-option reference for `pyphi.config`, loaded only when working
with this directory. The first two sections describe the mechanism; the user
documentation for it is the `pyphi/conf/__init__.py` module docstring and
`docs/migration/migration-2.0.md` (the 1.x → 2.0 rename map).

## How configuration works

- **Layers.** `config.formalism` (with the sub-namespaces `iit` and
  `actual_causation`), `config.infrastructure` and `config.numerics` are frozen
  dataclasses. An option is read by flat name (`config.precision`), through its
  layer (`config.numerics.precision`), or by dotted path
  (`config["numerics.precision"]`, `config["iit.version"]`).
- **Writes.** `config.precision = 6`, `config["iit.version"] = ...`,
  `config.override(...)` (context manager or decorator, taking keywords or a
  dict of dotted paths), and `config.load_yaml(path)`. The layer objects
  themselves are read-only. `version` and `mechanism_partition_scheme` exist
  in both formalism sub-namespaces, so they are written by dotted path only.
- **Checks on every write.** Each layer's `__post_init__` checks types and
  the options that have a fixed set of values (`background_conditioning`,
  `parallel_backend`). `constraints.py` checks every option whose value names
  an entry of a registry, and the combinations of options that must agree; it
  runs only while `infrastructure.validate_config` is true. A rejected write
  leaves the configuration unchanged.
- **Errors.** `ConfigurationError` (a `ValueError`) naming the option's dotted
  path. A name that nothing is registered under raises its subclass
  `UnregisteredValueError`, which lists the registered names. A value of the
  wrong type written in code (`config.precision = "six"`) raises a plain
  `ValueError` from the layer.
- **Registries are read at the time of the write**, so an entry registered
  after import can be selected. The options and their registries:
  the three φ measures and `ces_measure` (`pyphi.measures`), both partition
  schemes (`pyphi.partition`), the four tie-resolution options
  (`pyphi.resolve_ties`), `version` (`pyphi.formalism.base`),
  `distinction_phi_normalization`
  (`pyphi.models.state_specification.distinction_phi_normalizations`),
  `relation_computation` (`pyphi.relations.relation_computations`), and under
  `actual_causation`: `version`, `alpha_measure`, `mechanism_partition_scheme`
  and `partitioned_repertoire_scheme`
  (`pyphi.formalism.actual_causation.compute.partitioned_repertoire_schemes`).
  The registries live in modules that import `pyphi.conf`, so `constraints.py`
  imports them inside the check, and skips a check whose registry cannot be
  imported yet. A new registry-keyed option goes in
  `constraints._REGISTRY_KEYED_OPTIONS`, not in a hard-coded set on the
  dataclass, and in the table in
  `test/conf/test_config_registry_validation.py`.

## Configuration files

- `pyphi_config.yml` in the working directory is applied when `pyphi` is
  imported. Options are nested under `formalism` (`iit` / `actual_causation`),
  `infrastructure` and `numerics`.
- An empty file, or one with only comments, sets nothing. `config.load_yaml`
  runs the `constraints.py` checks only when the file changed an option, since
  the checks import every module that holds a registry.
- Anything wrong with a file raises `ConfigurationError` naming the file: a
  YAML syntax error (with its line and column), a file that is not a mapping,
  an unknown or misfiled option, and a value an option rejects (with the
  option's dotted path). The configuration is left unchanged.
- `background_scheme` and `alpha_aggregation` under
  `formalism.actual_causation` are ignored when a file or a saved result names
  them (`formalism.REMOVED_ACTUAL_CAUSATION_FIELDS`). Neither is an option:
  each had a single value and did not affect a result. Written through
  `config` in code (`config.override(background_scheme=...)`), they raise the
  "PyPhi 2.0 removed it" `ConfigurationError`.

## Computational Behavior (`config.formalism.iit`)

- **`version`**: `"IIT_3_0"` / `"IIT_4_0_2023"` / `"IIT_4_0_2026"`
  (default: `"IIT_4_0_2026"`)
- **`shortcircuit_sia`** (default true) allows early stopping on raw φ
  within tolerance of zero. Tie resolution uses the partitions visited.
  A larger raw φ can win a normalized tie even against a zero cut.
  Near zero, compare with the option disabled.
- **`shortcircuit_distinctions`**: Skip the remaining MICE search when a
  distinction is already known reducible (default: true)
- **`background_conditioning`**: cause-side background handling —
  `"CAUSAL_MARGINALIZATION"` (IIT 4.0 Eq. 4; default) or
  `"CONDITION_CURRENT_STATE"` (PyPhi 1.x convention; set by
  `presets.iit3`). Only affects proper-subset systems. IIT 3.0 accepts only
  `"CONDITION_CURRENT_STATE"` (enforced eagerly and at dispatch).

## Numerics (`config.numerics`)

- **`precision`**: Numerical precision for phi comparisons (default: 13)

## Performance & Parallelization (`config.infrastructure`)

- **`parallel`**: Master switch for parallelization (default: false). `false`
  forces every level and workflow sequential; `true` runs the enabled
  per-level loops (`partitions`, `purviews`, `distinctions`, `complexes`, and
  `macro_systems` default to `parallel: true`; `mechanism_partitions` and
  `relations` default to `parallel: false`) and workflows (`sweep`, `optimize`,
  `analyze_trajectory`, `landscape_section`, `phi_posterior`) in parallel.
  Workers always execute with nested parallelism disabled.
- **`parallel_workers`**: CPU cores to use (default: -1 = all)
- **`parallel_backend`**: `"local"` (loky process pool), `"thread"`, or
  `"auto"` (threads on free-threaded runtimes, else processes). `"process"`
  and `"dask"` are also accepted; any other value is a `ConfigurationError`.
- **`parallel_*_evaluation`**: Fine-grained per-level dicts with keys
  `parallel` / `chunksize` / `sequential_threshold` / `progress`. A partial
  dict merges over that level's defaults (omitted keys keep their tuned
  values); unknown keys are rejected. Five levels default to `parallel: true`
  (`parallel_distinction_evaluation`, `parallel_complex_evaluation`,
  `parallel_partition_evaluation`, `parallel_purview_evaluation`,
  `parallel_macro_system_evaluation`) and two default to `parallel: false`
  (`parallel_mechanism_partition_evaluation`, `parallel_relation_evaluation`).

## Caching (`config.infrastructure`)

- **`cache_repertoires`**: Cache repertoire computations (default: true)
- **`cache_potential_purviews`**: Cache purviews (default: true)
- **`cache_macro_construction`**: Cache mapping-independent macro-construction intermediates (default: true)
- **`clear_system_caches_after_computing_sia`**: Clear after each SIA (default: false)
- **`memory_ceiling_percentage`**: Memory limit for in-memory caches, as a
  percentage of the memory the process may use (default: 50) — its cgroup
  allowance where it has one, total physical memory otherwise
- **`memory_ceiling_bytes`**: Absolute resident-memory ceiling above which
  the caches hold occupancy steady, evicting least recently used entries to
  admit new ones (default: `None`). Replaces the percentage when set, for an
  allowance no cgroup reports. Campaign shard execution sets it from the memory
  the shard is actually allowed, falling back to its planned request.
  **Despite the name it bounds the whole process, not the caches** — it is
  compared against total RSS, of which the caches are a small part (70–130 MB
  against 2.6 GB resident on a sampled 21-unit CES shard). Size it from the
  process's allowance; the caches get that ceiling less the non-cache baseline.

## Measures (`config.formalism.iit`)

- **`mechanism_phi_measure`**: Mechanism-level repertoire-distance measure
  (default: `"GENERALIZED_INTRINSIC_DIFFERENCE"`). Under IIT 4.0 that is the
  only accepted value: `"INTRINSIC_INFORMATION"` is rejected with a
  `ConfigurationError`, because the minimum with the intrinsic
  differentiation that it takes is the requirement on φₛ (Mayner et al. 2026,
  Eq. 23) and is not defined for a mechanism over a purview. Each IIT 4.0
  formalism declares the two roles separately
  (`compatible_mechanism_measures`, `compatible_system_measures`).
- **`system_phi_measure`**: System-level phi measure
  (default: `"INTRINSIC_INFORMATION"`, which applies the Eq. 23
  intrinsic-information requirement of IIT 4.0 2026;
  `"GENERALIZED_INTRINSIC_DIFFERENCE"` selects the IIT 4.0 2023 system φ,
  without the requirement)
- **`specification_measure`**: Measure that selects the specified state under
  IIT 4.0 (default: `"GENERALIZED_INTRINSIC_DIFFERENCE"`;
  `"INTRINSIC_SPECIFICATION"` and `"INTRINSIC_INFORMATION"` are also accepted)
- **`ces_measure`**: Cause-effect-structure distance measure
  (default: `"SUM_SMALL_PHI"`)
- **`config.formalism.actual_causation.alpha_measure`**: AC alpha measure
  (default: `"PMI"`)
- **`relation_computation`**: How relations are computed (default
  `"ANALYTICAL"`; `"CONCRETE"` enumerates them). Any name registered in
  `pyphi.relations.relation_computations` is accepted.

## Partitioning (`config.formalism.iit`)

- **`mechanism_partition_scheme`**: Default `"JOINT_PARTITION_ALL"`
- **`system_partition_scheme`**: Default `"DIRECTED_SET_PARTITION"`
- **`mip_search`**: Default `"EXACT"` (guaranteed exact over every partition).
  Set to `"UPPER_BOUND"` under IIT 4.0 for heuristic upper-bound MIP search
  (`sia.partition_score` bounds the minimum pre-cap normalized partition score
  for the reported specified state): sensitivity-guided min-cut + greedy local
  search for system $\varphi_s$ (reaching 18u dense / 24u sparse with dense
  exact $s^*$, and 60–200+ sparse units via factored log-space elimination +
  best-first A\* effect $s^*$ with `specified_state_certified` provenance) and
  2-block Dinkelbach + greedy multi-block refinement for mechanism MIPs (lifts
  the 9-unit pair cap to 16u). Leaves `partition_margin=None`; rejected under
  IIT 3.0.
- **`distinction_phi_normalization`**: Default `"NUM_CONNECTIONS_CUT"`: φ over
  a partition is divided by the maximum φ the partition could have. Over
  binary units that is the number of severed connections; in general each
  severed connection counts log₂ of the number of states of the unit at its
  earlier end (the source unit of a system partition, the mechanism unit for
  an effect, the purview unit for a cause). `"NONE"` leaves φ unscaled. Any
  name registered in
  `pyphi.models.state_specification.distinction_phi_normalizations` is
  accepted.
- **`config.formalism.actual_causation.mechanism_partition_scheme`**: AC
  partition family (default `"JOINT_PARTITION_ALL"`, the Albantakis et al. 2019
  Eq. 7 / Fig. 3B family). Read independently of the IIT field above;
  `"JOINT_BIPARTITION"` is a deliberate variant that deviates from the published
  α on first-order occurrences.
- **`config.formalism.actual_causation.partitioned_repertoire_scheme`**: How
  the repertoire of a partitioned occurrence is formed (default `"PRODUCT"`,
  the product of the parts' repertoires). Any name registered in
  `pyphi.formalism.actual_causation.compute.partitioned_repertoire_schemes` is
  accepted. With `version`, `alpha_measure` and `mechanism_partition_scheme`
  these are all the actual-causation options.

## Tie resolution (`config.formalism.iit`)

- **`mip_tie_resolution`**: Default `("NORMALIZED_PHI", "NEGATIVE_PHI")`
- **`sia_tie_resolution`**: IIT 4.0 default
  `("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")`
  (pinned by both IIT 4.0 presets). `SIGNED_NORMALIZED_PHI` is the normalized
  φₛ before the positive-part clamp. It can separate cuts that clamp to
  zero. All numerical stages use the configured tolerance. Scores and
  partitions can depend on unit order near a tie.
  The IIT 3.0 preset uses `("PHI", "PARTITION_LEX")`; under IIT 3.0 the
  minimum information partition is the one with the smallest |Φ|, and the
  reported Φ keeps its sign.

## Composition (`config.infrastructure`)

- `allow_greedy_composition` defaults to `False`. An exhausted joint search
  raises `UnresolvedCompositionError` with the feasible distinctions. Set
  this option only for exploratory reporting. Selecting a system state or
  resolving exclusion still requires certified scores.

## Debugging & Output (`config.infrastructure`)

- **Logging**: PyPhi is silent by default (a `NullHandler` on the `pyphi`
  logger; the root logger is untouched and no log file is written). Opt in with
  `pyphi.enable_logging(level="INFO", file=None)` — console (progress-bar
  safe) when `file` is omitted, or a file path when given. (Not a config
  option; not set through `pyphi_config.yml`.)
- **`progress_bars`**: Show progress bars (default: true)
- **`repr_verbosity`**: Detail level in `repr()` output (default: 2)
- **`welcome_off`**: Suppress the welcome message (default: false). Controls
  only the welcome; the agent note has its own switch.
- **`agent_note_off`**: Suppress the note printed to stderr when PyPhi is
  imported under an AI coding agent — detected via `CLAUDECODE`, or
  `PYPHI_AGENT` for any other harness (default: false). Also settable with the
  `PYPHI_AGENT_NOTE_OFF` environment variable. The note goes to stderr rather
  than stdout because stdout is the MCP server's JSON-RPC channel.
