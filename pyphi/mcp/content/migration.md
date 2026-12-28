# Migrating pre-2.0 PyPhi code to 2.0

PyPhi 2.0 is a breaking release. **There are no deprecation shims:** every
pre-2.0 name below is gone, not aliased, so old code raises `ImportError` or
`AttributeError` until it is updated. When helping someone port their code,
change every occurrence — a partial rename will not run.
If the code was written against a 2.0 release candidate (rc1–rc4), go to
section 8 first: some of its calls now return different numbers without an error.

(This is a condensed copy of two pages of the documentation:
https://pyphi.readthedocs.io/en/latest/migration/migration-2.0.html for code
written for PyPhi 1.x, and
https://pyphi.readthedocs.io/en/latest/migration/from-release-candidates.html
for the 2.0 release candidates. Their markdown sources are under
`_sources/migration/` at the same site root.)

## 1. Renames at a glance

| Old (pre-2.0) | New (2.0) |
| --- | --- |
| `pyphi.Network` | `pyphi.Substrate` |
| `pyphi.Subsystem(network, state, nodes)` | `pyphi.System(substrate, state, subset=nodes)` |
| `pyphi.node.Node`, `subsystem.nodes` | `pyphi.Unit` (`substrate.units`) and `pyphi.UnitState` (`system.units`) |
| `NodeLabels`, `node_labels`, `node_indices` | `UnitLabels`, `unit_labels`, `unit_indices` |
| `node_labels.labels2indices(labels)`, `indices2labels(indices)` | `unit_labels.coerce_to_indices(labels)` (indices in ascending order), `coerce_to_labels(indices)` |
| `network.connectivity_matrix`, `subsystem.connectivity_matrix` | `substrate.cm`, `system.cm` |
| `network.tpm` (an array) | `substrate.tpm` (a `FactoredTPM`; `np.asarray(substrate.tpm)` is the state-by-unit array for binary units) |
| `pyphi.network_generator` (4.0 branch) | `pyphi.substrate_generator`; the gates `"or"`, `"and"`, `"parity"` and their negations now ignore the size of the weights, and the old `"or"` and `"and"` are `"logical_or"` and `"logical_and"` |
| `pyphi.compute.phi(...)` / `pyphi.compute.ces(...)` | `pyphi.analyze(...)` |
| `from pyphi import new_big_phi` (4.0 branch) | `from pyphi.formalism import iit4` |
| `pyphi.new_big_phi.phi_structure` (4.0 branch) | `pyphi.formalism.iit4.ces` |
| `pyphi.new_big_phi.sia` (4.0 branch) | `pyphi.formalism.iit4.sia` |
| `pyphi.metrics` (4.0 branch) | `pyphi.measures` |
| `pyphi.models.Concept` | `pyphi.models.Distinction` |
| `subsystem.null_concept` / `subsystem.apply_cut(cut)` | `system.null_distinction` / `system.apply_partition(partition)` |
| `transition.apply_cut(cut)` | `transition.apply_partition(partition)` |
| `pyphi.actual.events(..., nodes)`; `indices=` on `true_events` / `extrinsic_events` | `subset=nodes`, keyword-only, on all three |
| `pyphi.actual.directed_account(transition, direction)` | `pyphi.actual.account(transition, direction)` |
| `transition.find_mice(...)` | `transition.find_causal_link(...)` |
| `pyphi.convert.b2l`, `sbn2sbs`, and the other short names | the long names (`le_index2state`, `state_by_unit2state_by_state`, ...) |
| `subsystem.cause_tpm` / `effect_tpm` (and `proper_*`) (4.0 branch) | `system.cause_marginal` / `effect_marginal` (and `proper_*_marginal`) |
| `pyphi.jsonify` | `pyphi.serialize` / `pyphi.save` / `pyphi.load` |
| `pyphi.utils.eq` / `is_positive` / `is_nonpositive` | `pyphi.numerics.eq` / `is_positive` / `is_nonpositive` |
| `pyphi.config.IIT_VERSION` (4.0 branch) | `pyphi.config.formalism.iit.version` |
| `ria.purview_state`, `mice.purview_state` (4.0 branch) | `ria.current_state`, `mice.current_state`; the state a mechanism specifies is `mice.specified_state.state` |
| `concept.cause.ria`, `concept.effect.ria` | `distinction.cause`, `distinction.effect`, each of which is itself the analysis |
| `state_specification.intrinsic_information` (4.0 branch) | `state_specification.intrinsic_specification` (`sia.intrinsic_information` is a different quantity, ii(s), and keeps its name) |
| `subsystem.intrinsic_information(direction, mechanism, purview, ...)` (4.0 branch) | `system.intrinsic_specification(direction, mechanism, purview, ...)` |
| `pyphi.models.SystemIrreducibilityAnalysis` | `pyphi.formalism.iit4.SystemIrreducibilityAnalysis` (IIT 4.0) or `pyphi.models.IIT3SystemIrreducibilityAnalysis` (IIT 3.0) |
| `pyphi.models.Bipartition` / `Tripartition` / `KPartition` | `JointBipartition` / `JointTripartition` / `JointPartition` |
| `pyphi.models.KCut` / `ActualCut` | `DirectedJointPartition(direction, partition)` / `DirectedBipartition` |
| `subsystem.cut` | `system.partition` |

Most removed names used as an attribute raise an `AttributeError` that gives
the replacement: `pyphi.Network` and the other 1.x names in the table, the old
modules (`pyphi.compute`, `distance`, `tpm`, `new_big_phi`, `metrics`, ...),
`pyphi.utils.eq`, the removed attributes and methods of a substrate or a
system, `PhiStructure`, and every renamed example, including the release
candidates' unprefixed 2014 names (`fig4_substrate()`). `from pyphi import
Network` raises an `ImportError` with the same text. An import from a module
(`from pyphi.convert import b2l`, `from pyphi.compute import phi`) raises a
plain `ImportError`, because the import statement drops the message. A few
attributes give no replacement: `node_indices`, `node_labels`, `purview_state`
and `intrinsic_information` on a result, `subsystem` on a result other than a
complex, and most names that existed only in a release candidate (section 8).

Two traps in that table:

- **The result-type names were swapped.** The old `CauseEffectStructure` is now
  `pyphi.models.Distinctions`; the old `PhiStructure` is now
  `pyphi.models.CauseEffectStructure`. The same words point at different
  objects, so an unported import can succeed and still be wrong.
- **`phi` and `big_phi` changed kind.** The top-level
  `pyphi.compute.phi(subsystem)` *function* (IIT 3.0's Φ) is gone. `.phi` is
  now the φₛ property of an analysis, and `big_phi` names the **Φ** property
  of an IIT 4.0 cause-effect structure (`ces.big_phi`). Do not translate the
  old function call into a property access blindly; the modern entry point
  is `pyphi.analyze`.

`cause_marginal` / `effect_marginal` (and the `proper_*` variants) replace the
4.0 branch's `cause_tpm` / `effect_tpm`; released 1.x had neither. They hold
the cause and effect TPMs of IIT 4.0, 𝒯_c and 𝒯_e (Albantakis et al. 2023,
Eqs. 3–4), with the background causally marginalized conditional on the current
state: held at its current state for effects, and with its past states weighted
by their probability given the current state for causes. `effect_marginal` is a
factored transition matrix and `cause_marginal` a mapping of per-unit cause
factors.

### Example networks

Every `*_network` example is now `*_substrate` and every `*_subsystem` is
`*_system` (`basic_network()` → `basic_substrate()`, `basic_subsystem()` →
`basic_system()`, and so on for `xor`, `residue`, `grid3`, `rule110`,
`rule154`, `macro`); `frog_example()` split into `frog_substrate()` and
`frog_transition()`. Transitions and bare matrices keep their names. The
networks of the 2014 IIT 3.0 paper carry the prefix `iit3_2014_`: 1.x
`fig1a()` → `iit3_2014_fig1a_substrate()`, `fig4()` →
`iit3_2014_fig4_substrate()`, and so on for `fig3a`, `fig3b`, `fig5a`,
`fig5b`, `fig6`, `fig8`, `fig9`, `fig10`, `fig14` and `fig16`
(`iit3_2014_fig4_system()`, `iit3_2014_fig5a_system()` and
`iit3_2014_fig5b_system()` also exist). The 2.0 release candidates' unprefixed
`fig4_substrate()` names are gone too. 1.x `actual_causation()` →
`actual_causation_substrate()`, `prevention()` → `prevention_transition()`.
`iit3_2014_fig5b_substrate()` follows the paper's Figure 5B (unit B is
AND(A, C)); 1.x `fig5b()` computed OR, so its results differ. The IIT 4.0
paper's networks are new: `iit4_2023_fig1a_substrate()` and the other
`iit4_2023_*` functions.

### Configuration options

| Earlier option | 2.0 option |
| --- | --- |
| `IIT_VERSION` [4.0-branch] | Select a preset with `formalism=` or `config.override`. The selected version is recorded in `formalism.iit.version`. |
| `MEASURE` (1.x), `REPERTOIRE_DISTANCE` (4.0 branch) | `formalism.iit.mechanism_phi_measure` and `formalism.iit.system_phi_measure` |
| `REPERTOIRE_DISTANCE_SPECIFICATION` | `formalism.iit.specification_measure` |
| `REPERTOIRE_DISTANCE_DIFFERENTIATION` | removed: differentiation is the surprisal of the specified state |
| `USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE` | Under IIT 3.0, `True` selects `ces_measure="SUM_SMALL_PHI"` (the signed difference of summed φ). The default is `"EMD"`. |
| `CUT_ONE_APPROXIMATION` | Under IIT 3.0, `True` selects `system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"`. Considering only cuts that isolate one unit can change the winning partition and Φ. |
| `CES_DISTANCE` | `formalism.iit.ces_measure` |
| `ACTUAL_CAUSATION_MEASURE` | `formalism.actual_causation.alpha_measure` |
| `PARTITION_TYPE` / `SYSTEM_PARTITION_TYPE` | `formalism.iit.mechanism_partition_scheme` / `system_partition_scheme`; actual causation reads its own `formalism.actual_causation.mechanism_partition_scheme`, and a bare `config.mechanism_partition_scheme = ...` is ambiguous and raises |
| `SYSTEM_PARTITION_INCLUDE_COMPLETE` | `formalism.iit.system_partition_include_total` |
| `SYSTEM_CUTS` | removed; the `iit3` preset sets `system_partition_scheme="DIRECTED_BIPARTITION"` |
| `PICK_SMALLEST_PURVIEW` (1.x), `*_TIE_RESOLUTION` (4.0 branch) | `formalism.iit.purview_tie_resolution`, `state_tie_resolution`, `mip_tie_resolution`, `sia_tie_resolution` |
| `DISTINCTION_PHI_NORMALIZATION`, `RELATION_COMPUTATION`, `SHORTCIRCUIT_SIA`, `ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS`, `SINGLE_MICRO_NODES_WITH_SELFLOOPS_HAVE_PHI` | the same names, lowercase, under `formalism.iit` (`assume_partitions_cannot_create_new_concepts`, `single_micro_units_with_selfloops_have_phi`) |
| `NUMBER_OF_CORES` | `infrastructure.parallel_workers`. Set `parallel=True` to enable parallelism. Use `-1` for all available cores or a positive worker limit. |
| `CACHE_SIAS` | `infrastructure.disk_cache_results` persists both system analyses and cause-effect structures. |
| `CACHING_BACKEND`, `MONGODB_CONFIG`, `FS_CACHE_DIRECTORY`, `FS_CACHE_VERBOSITY` | removed. The disk result cache uses `__pyphi_cache__` in the working directory. Recompute old cache entries. |
| `PRECISION` | `numerics.precision` |
| `PARALLEL*`, `CACHE_REPERTOIRES`, `PROGRESS_BARS`, `WELCOME_OFF`, `REPR_VERBOSITY`, `PRINT_FRACTIONS`, `LABEL_SEPARATOR`, `VALIDATE_*` | the same names, lowercase, under `infrastructure` (`PARALLEL_CUT_EVALUATION` → `parallel_partition_evaluation`, `PARALLEL_CONCEPT_EVALUATION` → `parallel_distinction_evaluation`, `VALIDATE_SUBSYSTEM_STATES` → `validate_system_states`, `CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA` → `clear_system_caches_after_computing_sia`) |
| `MAXIMUM_CACHE_MEMORY_PERCENTAGE` | `infrastructure.memory_ceiling_percentage` |
| `CACHE_POTENTIAL_PURVIEWS` | removed |
| `REDIS_*`, `RAY_CONFIG`, `VALIDATE_JSON_VERSION` | removed; results persist through `infrastructure.disk_cache_results` |
| `LOG_*` | `pyphi.enable_logging(level, file)` |

Some option values changed with the names. Write the new value: a 1.x value
such as `"TRI"` is rejected when written, with a `ConfigurationError` that
lists the registered scheme names.

| 1.x setting | 2.0 setting |
| --- | --- |
| `PARTITION_TYPE = "BI"` / `"TRI"` / `"ALL"` | `mechanism_partition_scheme = "JOINT_BIPARTITION"` / `"WEDGE_TRIPARTITION"` / `"JOINT_PARTITION_ALL"` |
| `PICK_SMALLEST_PURVIEW = False` (the 1.x default) | `purview_tie_resolution = ["PHI", "PURVIEW_SIZE"]`, which keeps the largest tied purview |
| `PICK_SMALLEST_PURVIEW = True` | `purview_tie_resolution = ["PHI", "NEGATIVE_PURVIEW_SIZE"]`, which keeps the smallest |
| `MEASURE = "PSQ2"`, `"MP2Q"` | the same names; the values are 1.44 times as large, because the logarithm now has base 2. With `"PSQ2"`, the Φ of IIT 3.0 also differs because two concepts are now compared over all the units of the system, not only over their purviews |
| `MEASURE = "KLM"`, `"BLD"` | `"AID"`, the same measure under another name; its values are 1.44 times as large for the same reason |
| `PARALLEL_CUT_EVALUATION = False` and the like | delete the line; PyPhi uses one core unless asked for more |
| `PARALLEL_*_EVALUATION = True` (a boolean) | `pyphi.config.parallel = True` (the five recommended levels already default to `{"parallel": True}`; set `parallel_*_evaluation = {"parallel": False}` only to opt a level out or tune its other keys) |

### The quantities

| 1.x | 2.0 |
| --- | --- |
| `compute.phi(subsystem)`, IIT 3.0's Φ | `analyze(substrate, state, subset=nodes, formalism="IIT_3_0").phi`; `.big_phi` is IIT 4.0's Φ and raises under IIT 3.0 |
| `compute.sia(subsystem).phi` | `analyze(..., subset=nodes, formalism="IIT_3_0").sia.phi` |
| `compute.ces(subsystem)` | `analyze(..., subset=nodes, formalism="IIT_3_0").ces.distinctions`; `.ces` is a `CauseEffectStructure` under every version, with empty `.relations` under IIT 3.0 |
| `ces.phis`, `ces.mechanisms` | `ces.distinctions.phis`, `ces.distinctions.mechanisms` (tuples) |
| `compute.major_complex(network, state)` | `substrate.maximal_complex(state, formalism="IIT_3_0")`: a `Complex` whose `.sia` is the analysis, or a falsy null complex when no candidate is irreducible |
| `compute.complexes(network, state)` (every irreducible subsystem, overlapping included) | `substrate.irreducible_sias(state, formalism="IIT_3_0")` |
| `compute.condensed(network, state)` (the non-overlapping complexes) | `substrate.complexes(state, formalism="IIT_3_0")`, strongest first. It can be empty, as it is under the default formalism for a deterministic network, so check before indexing |
| `compute.all_complexes(network, state)` (every subsystem, reducible included) | `substrate.all_sias(state, formalism="IIT_3_0")` |

The 1.x name `complexes` now belongs to a different set: renaming
`compute.complexes` to `substrate.complexes` gives the smaller non-overlapping
set with no error.

IIT 3.0 values from PyPhi 1.x agree with 2.0's to about 1e-5, not to the
preset's precision of 6 (for example a cause information of 0.214284 in 1.x and
0.214286 in 2.0). Compare ported results with that tolerance, not with
`pyphi.numerics.eq` at the preset's precision.

### Result and system attributes

| 1.x | 2.0 |
| --- | --- |
| `subsystem.concept(mechanism)` | `system.distinction(mechanism)` |
| `subsystem.phi_max(mechanism)` | `system.distinction(mechanism).phi` |
| `subsystem.cause_mip(mechanism, purview)`, `effect_mip` | `system.find_mip(direction, mechanism, purview)`, where `direction` is `pyphi.Direction.CAUSE` or `pyphi.Direction.EFFECT` |
| `subsystem.phi_cause_mip(mechanism, purview)`, `phi_effect_mip` | `system.find_mip(direction, mechanism, purview).phi` |
| `subsystem.phi(mechanism, purview)` | the smaller of these two values |
| `subsystem.unconstrained_cause_repertoire(purview)`, `unconstrained_effect_repertoire` | `system.unconstrained_repertoire(direction, purview)` |
| `subsystem.expand_cause_repertoire(repertoire)`, `expand_effect_repertoire` | `system.expand_repertoire(direction, repertoire)` |
| `subsystem.network` | `system.substrate` |
| `subsystem.is_cut`, `cut_indices`, `cut_node_labels`, `cut_mechanisms` | `system.is_partitioned`, `unit_indices`, `unit_labels`, `partitioned_mechanisms` |
| `concept.expand_cause_repertoire()`, `expand_effect_repertoire()` | `system.expand_repertoire(direction, repertoire)`, with `distinction.cause_repertoire` or `distinction.effect_repertoire` |
| `concept.subsystem`, `sia.subsystem` | removed; keep the `System`, or use `analysis.system` |
| `sia.cut` (IIT 3.0, IIT 4.0 and actual-causation results) | `sia.partition` |
| `sia.ces`, `sia.partitioned_ces` | `sia.distinctions`, `sia.partitioned_distinctions` |
| `major_complex.subsystem`, `.subsystem.nodes` | `complex.sia`, `complex.unit_indices` |
| `causal_nexus(...).transition` | `cause_indices` and `effect_indices` on the result |
| `pyphi.models.Cut(from_nodes, to_nodes)` with `Subsystem(..., cut=)` | `pyphi.models.DirectedBipartition(direction, from_units, to_units)` with `System(..., partition=)` |
| `pyphi.compute.conceptual_info` | `pyphi.formalism.iit3.conceptual_info` |
| `pyphi.distance.hamming_emd` | `pyphi.measures.distribution.hamming_emd` |
| `effect_emd`, `l1`, `kld`, `entropy_difference`, `psq2`, `mp2q` in `pyphi.distance` | the same names in `pyphi.measures.distribution`; the values of `psq2` and `mp2q` are 1.44 times as large |
| `pyphi.partition.mip_partitions`, `mip_bipartitions`, `wedge_partitions`, `all_partitions` | `mechanism_partitions`, `joint_bipartitions`, `wedge_tripartitions`, `all_joint_partitions` |
| `pyphi.distance.directional_emd(direction, r1, r2)` | `pyphi.measures.distribution.emd(r1, r2, direction)` |
| `pyphi.distance.repertoire_distance(direction, r1, r2)` | `pyphi.measures.distribution.repertoire_distance(r1, r2, direction, measure)`, where `measure` is a function such as `emd` |
| `pyphi.distribution.max_entropy_distribution(node_indices, n)`, `repertoire_shape(node_indices, n)` | `max_entropy_distribution(range(n), node_indices)`, `repertoire_shape(range(n), node_indices)`; all units come first |
| `pyphi.tpm.condition_tpm(tpm, fixed_nodes, state)` | `pyphi.Substrate(tpm).tpm.condition({i: state[i] for i in fixed_nodes})` |
| `pyphi.tpm.marginalize_out`, `node.tpm_on` | removed; a substrate's TPM is a `FactoredTPM` |

## 2. Building and analyzing

The two core objects are renamed, and the whole `compute` module is replaced by
one entry point, `pyphi.analyze`.

Before:

```python
import pyphi

network = pyphi.Network(tpm, cm)
subsystem = pyphi.Subsystem(network, state, nodes)
phi = pyphi.compute.phi(subsystem)
ces = pyphi.compute.ces(subsystem)
```

To reproduce the 1.x calculation, keep both the selected units and IIT 3.0.
Install the `emd` extra for Earth mover's distance using the same
PyPhi version and source as the project.

```python
import pyphi

substrate = pyphi.Substrate(tpm, cm=cm)
analysis = pyphi.analyze(substrate, state, subset=nodes, formalism="IIT_3_0")

phi = analysis.phi                  # IIT 3.0 Φ for the selected units
concepts = analysis.ces.distinctions
```

`analysis.system` is the selected system and `analysis.sia` is its system
irreducibility analysis. Omitting `subset` analyzes the whole substrate.
Omitting `formalism` uses the active settings, which default to IIT 4.0
(2026). Under that default, `analysis.phi` is φₛ.

A complex search considers competing subsets. Use `substrate.complexes(state)`
for the non-overlapping complexes or `substrate.maximal_complex(state)` for
the strongest one. Pass `formalism="IIT_3_0"` to either for IIT 3.0.
To include overlapping systems as in 1.x `compute.complexes`, use
`substrate.irreducible_sias(state, formalism="IIT_3_0")`.

### Macro systems

The 1.x macro module (`MacroSubsystem`, `CoarseGrain`, `Blackbox`,
`MacroNetwork`, `all_coarse_grains`, `all_blackboxes`, `all_macro_systems`,
`emergence`, `phi_by_grain`, `effective_info`) is gone, with no replacement
named in the error. Its successor is `pyphi.macro`, built on the intrinsic
units of Marshall et al. (2026): a `MacroUnit(constituents, update_grain,
mapping)` per group, and `MacroSystem.from_micro(substrate, units, state)`.

- A 1.x `CoarseGrain` is one `MacroUnit(constituents=group, update_grain=1,
  mapping=coarse_grain(len(group), on_counts={...}))` per group.
- A 1.x `Blackbox` with `time_scale=t` is one `MacroUnit(constituents=box,
  update_grain=t, mapping=blackbox(len(box), t, output_constituents))` per box,
  with `output_constituents` positions within the box, and a micro history of
  `t` states in place of the single state.
- The search over grains is `pyphi.analyze(substrate, state, grains=True)` or
  `pyphi.macro.complexes`.

**1.x macro values do not reproduce.** The 1.x emergence example (the
`macro_network()` units grouped into the pairs (0, 1) and (2, 3), each ON when
both are ON) printed a macro Φ of 0.597212 under IIT 3.0. The same grouping in
2.0 builds the same macro TPM. But 1.x partitioned the micro units, even within
a macro unit, while 2.0 partitions the macro units (Marshall et al. 2026). φ of
macro units is defined only for IIT 4.0, where this example gives 0;
`macro.sia()` raises a `ValueError` under IIT 3.0. The macro TPM as an ordinary
network, `pyphi.Substrate(macro.substrate.tpm)`, gives 0.86905 under IIT 3.0 in
both versions. The micro value under IIT 3.0, 0.113889, is also the same in
both. Tell the user that macro results computed with 1.x have to be recomputed.

## 3. Choosing a formalism

Released PyPhi 1.2.x implemented IIT 3.0. The `IIT_VERSION` switch
appeared on the IIT 4.0 development branch. In 2.0, select a formalism
per call or apply its complete preset to a block of code.

```python
analysis = pyphi.analyze(substrate, state, subset=nodes, formalism="IIT_3_0")

with pyphi.config.override(**pyphi.iit3):
    analysis = pyphi.analyze(substrate, state, subset=nodes)
```

The available formalisms are `"IIT_3_0"`, `"IIT_4_0_2023"`, and
`"IIT_4_0_2026"`.

**Many methods have no `formalism=` and follow the active settings:**
`system.find_mip`, `find_mice`, `mic`, `mie` and `distinction`, for example. In
a ported 1.x script they compute IIT 4.0 without an error, even if every call of
`analyze` asks for IIT 3.0.
Apply the preset at the start of such a script:

```python
for name, value in pyphi.iit3.items():
    setattr(pyphi.config, name, value)
```

**Actual causation gives other values than 1.x by default.** The default
partitions of 1.x include some that leave the occurrence whole and only cut off
a part of its purview. Albantakis et al. (2019, Fig. 3B) exclude these, and so
does 2.0, so α is often higher.
`pyphi.config["actual_causation.mechanism_partition_scheme"] = "JOINT_BIPARTITION"`
gives the α of 1.x. If a purview has the same α as a part of it, 2.0 reports the
part and 1.x the larger one.

## 4. Configuration

The configuration file moved from a flat format to a layered nested one. A
legacy flat `pyphi_config.yml` is **rejected** on load with an error pointing
each old key to its new location.

Before (`pyphi_config.yml`):

```yaml
PRECISION: 6
PARALLEL: true
```

After (`pyphi_config.yml`):

```yaml
numerics:
  precision: 6
infrastructure:
  parallel: true
```

The three top-level layers are `formalism` (with the sub-namespaces `iit` and
`actual_causation`), `infrastructure` (parallelism, caching, logging), and
`numerics` (precision). At runtime, read a value from its layer
(`pyphi.config.numerics.precision`); a top-level write such as
`pyphi.config.precision = 6` is routed to the correct layer automatically.
The layer objects themselves are read-only.

## 5. Saving and loading results

The custom `pyphi.jsonify` layer (and the per-class `to_json` / `from_json`
hooks) is gone. Results are saved and loaded with a typed `msgspec` serializer.

Before:

```python
import pyphi.jsonify

data = pyphi.jsonify.jsonify(result)
```

After:

```python
ces = analysis.ces

pyphi.save(ces, "ces.json")      # or ces.save("ces.json")
ces = pyphi.load("ces.json")     # or CauseEffectStructure.load("ces.json")
```

The extensions `.json`, `.mpk`, and `.msgpack` select the format. A final
`.gz` adds compression. Use `pyphi.Analysis.load(path)` to check the stored
type. Later versions of PyPhi can load the files of 2.0.

Results saved by PyPhi 1.x (`jsonify`) or by a release candidate of 2.0 can't be
loaded and require recomputation. An rc file can still be read with the rc that
saved it, in a separate environment.
A saved 1.x network holds its TPM and connectivity matrix as plain lists, so it
can be rebuilt from the parsed JSON with
`pyphi.Substrate(data["tpm"], cm=data["cm"])`.

## 6. Comparing φ tolerantly

The φ, Φ, and α values on results are plain Python floats, so `==` and `<`
between them are **exact** floating-point comparisons: two values that differ
only by summation noise below `config.numerics.precision` compare as unequal.
Use the scalar predicates in `pyphi.numerics` for tolerant comparison:

```python
from pyphi import numerics

numerics.eq(a.phi, b.phi)     # tolerant equality at config.numerics.precision
numerics.is_zero(a.phi)       # tolerant test against 0
numerics.is_positive(a.phi)
```

The precision-aware helpers `eq`, `is_positive`, and `is_nonpositive` moved from
`pyphi.utils` to `pyphi.numerics`, joined by `is_zero`, `positive_mask`, and
`round_to_precision`.

## 7. Changed default formalism: φ_s = 0 for deterministic systems

Because the default formalism changed from IIT 3.0 to IIT 4.0 (2026), the same
substrate and state give a **different result** than a 1.x default run unless
`formalism="IIT_3_0"` is requested.

Under the 2026 default, **deterministic networks compute φ_s = 0.** The classic examples (`xor`,
`basic`, the cellular-automaton rules) are all deterministic, so analyses ported
from 1.x or from the literature will show 0 where papers print nonzero values.
This follows from the intrinsic-information requirement of IIT 4.0 (2026). To
reproduce old numbers:

- IIT 3.0 numbers → `formalism="IIT_3_0"`
- IIT 4.0 (2023) system φ, without the requirement → `formalism="IIT_4_0_2023"`

See the `gotchas` and `theory` references for what the requirement is.

## 8. Upgrading from a 2.0 release candidate (rc1 to rc4)

Names that existed only in a release candidate were renamed without aliases,
and most of the old ones fail with a plain `AttributeError` or `TypeError`.
Files saved by an rc can't be loaded (see section 5). If the code to port was
written against an rc, read this section before anything else.

**Results that change without an error — recompute them.**

- Recompute IIT 4.0 results near zero or a partition tie. For a fixed
  specified state, a cut with zero clamped loss wins over every positive
  loss in an exact search. A small positive minimum can qualify a complex.
  `precision` still affects state and purview selection and sensitivity
  flags. Set `shortcircuit_sia=False` to get the lowest value and the margin
  when φ is 0.
- Check for `TPM_REDUCIBLE` when a mechanism has an empty purview. The
  transition probabilities can rule out every candidate.
- Inspect `ces.reading_status` before interpreting a particular Φ-structure.
  Equal Φ can hide intrinsically distinct readings. The reported structure
  is a representative when the status is `"indeterminate"`. If the search
  cannot certify a maximum, it raises `UnresolvedCompositionError` by
  default. Opt in to `allow_greedy_composition=True` only for exploratory use.
- With `shortcircuit_sia=False`, release candidates listed every partition
  with zero loss among the ties of a reducible mechanism. The result now has
  only one, because one is enough to show that φ is 0. Ties with φ > 0 are
  still complete.
- Recompute actual causes and effects. α was rounded before the purviews were
  compared, so a tie could be missed. For a noisy OR gate, an rc could report
  both inputs together, although each input alone has the same α. 2.0.0
  reports one of them, and `extended_purview` lists both.
- Recompute results for networks that `build_substrate` made with `"and"`,
  `"or"`, `"nand"`, `"nor"`, `"parity"` or `"nparity"` and weights other than 1.
  These gates now ignore the size of the weights. In release candidates, `"or"`
  with two weights of 0.5 was ON only if both inputs were ON. `"logical_and"` and
  `"logical_or"` are the old `"and"` and `"or"`. The rule `"sor"` now uses its
  `floor`, which was ignored. `create_substrate` gave the wrong inputs to units
  whose keys start at 1, which is an error now.
- Under IIT 3.0, φ and Φ are no longer rounded to 6 decimal places, so they
  change by about 10⁻⁶ (2.3125 instead of 2.312499 for the basic example).
- For mixed alphabets, each severed link now costs the base-2 logarithm
  of the source unit's alphabet size. Recheck the winner and Φ. Recheck
  rare responses and weak dependencies in inferred connectivity too.
- In rc1 to rc3, `Substrate.sia` / `complexes` / `maximal_complex` /
  `irreducible_sias` / `all_sias` and `System.sia` dropped unknown keywords, so
  `subset=` and `formalism=` were ignored and the whole substrate was analyzed
  under the active configuration. Both are honored now and any other unknown
  keyword raises `TypeError`. (`Substrate.ces` raised in rc3.)
- The grain search (`analyze(..., grains=True)`, `pyphi.macro.complexes`)
  checks reachability on the cause TPM, compares a unit only with competitors
  no slower than itself (Marshall et al. 2026, Eq. 17), drops φₛ = 0
  candidates before exclusion, and counts a unit or a system once even if it
  can be described in several ways (`apportionment="ENUMERATE"`, or
  `max_depth` and `max_update_grain` both above 1; the copies used to tie, so
  none was a complex). It can return different complexes. It raises
  `ValueError` under `background_conditioning="CONDITION_CURRENT_STATE"`: the
  macro cause TPM is defined only with the background causally marginalized,
  and rc3 built it that way whatever the setting, so its values disagreed with
  `Substrate.complexes`.
- rc3 accepted `config["formalism.iit.version"] = ...` (or
  `config["iit.version"]`) on its own: the recorded version changed but the
  measures did not, so results computed after such a write are labelled with
  a version they were not computed under. Recompute them. 2.0.0 raises
  `ConfigurationError`; use `config.override(**pyphi.iit4_2023)` or
  `formalism=`.
- `sia.runner_up` is `None` when the partition sweep stopped early at a
  partition with φₛ = 0 (rc3 reported the best of the partitions evaluated
  before the stop). Under the intrinsic-information requirement the runner-up
  keeps the values it was ranked on, from before the requirement applies
  (rc3 lowered them). `RunnerUp.gap` is new: how far the runner-up's ranking
  value exceeds the MIP's.
- Presets (`pyphi.iit3`, `iit4_2023`, `iit4_2026`, `presets.by_name`) are
  read-only mappings (copy with `dict(...)`); `formalism=<modified preset>`
  raises `ValueError`; presets and `formalism=` keep the current
  `relation_computation`.
- `SweepResult.df` always has a `RangeIndex` and the columns `substrate`,
  `formalism`, `subset`, `state` first (rc3 used a `MultiIndex` for several
  axes, so `df.loc[(...)]` fails and `df.iloc[:, 0]` is `substrate`, not
  `phi`). A flat sequence is one subset: rc3 read `subsets=("A", "B")` as
  the two one-unit subsets `("A",)` and `("B",)`; 2.0.0 runs the one subset
  `(0, 1)`. The `subset` column is sorted unit indices; a subset or
  formalism given more than once, under any spelling, runs once, but a state
  given more than once gives one row each time (as in rc3);
  `subsets=None` is the whole system; a callable `compute` gives a `value`
  column. `LandscapeSection.df` has a `theta` column instead of a θ
  index.
- `to_pandas()` on one object (a SIA, a distinction, an estimate) is a
  one-row `DataFrame`, not a `Series`; the SIA's `system` column is `subset`.
- Purview labels in cards, tables and `plot_ces` are written in the
  specified state, not the current state.
- Writing an unknown dotted config path raises `ConfigurationError` (was
  `KeyError`); more values are rejected when written (`parallel_workers = 0`,
  unknown `parallel_backend`, `memory_ceiling_percentage` outside 0–100, a
  negative `memory_ceiling_bytes`, empty tie lists, unregistered measures and schemes); `parallel=` must be
  `True`/`False`/`None`.
- MCP tools reject arguments they do not define and JSON booleans in
  `subset`; `estimate_cost` takes `subset`.
- `candidates=` on `Substrate.complexes` / `maximal_complex` / `all_sias` /
  `irreducible_sias` evaluates a system named more than once (`(1, 2)` and
  `(2, 1)`, or a subset and a `System`) once, at its first occurrence; rc3's
  copies excluded each other and could drop the true complex. A flat sequence
  such as `candidates=("A", "B")` is one candidate (rc3 read it as two). A
  string raises `TypeError`, as candidates and as a subset.
- Under IIT 3.0, `sia.current_state` is the state of the system's units, as
  under IIT 4.0 (rc3: the whole substrate's state).
- `System.sia()` and `System.ces()` raise `StateUnreachableForwardsError`
  for a state that the formalism in effect for the call (from `formalism=` or
  `config.override`) cannot analyze (rc3 returned Φ = 0). So do the complex
  functions and the grain search, unless its units can have several updates
  (rc3 returned no complexes). The complex functions check a `System` given in
  `candidates=` the same way. A system built with `validate_system_states` off
  is not checked. `System.ces(sia=, distinctions=)` and
  `Campaign.ces(sia=)` raise `ValueError` for results of another system.
- `MacroSystem.from_micro` without `unit_labels` (and every grain-search
  complex) labels units by their micro constituents (`"C"`, `"AB"`), not
  `n0`, `n1`.
- `System.mic` / `mie` / `find_mice` / `distinction` accept labels and any
  order of units and raise `ValueError` for an out-of-range or repeated unit.
  `find_mip` accepts measure names, raises `MeasureNotCompatibleError` for a
  measure the version does not define, and `TypeError` for a `state` that is
  not a specified state. `System.sia(partition_scheme=<unknown>)` raises
  `ValueError` (was `KeyError`).
- A set of units or a state given as an iterator (a generator) raises
  `TypeError`; give a list or a tuple. Integers as names of states
  (`state_space=((1, 2), (1, 2))`) raise an error: an integer in a state is
  always the position of the unit's state in its list, as in results, and names
  are strings (`("OFF", "ON")`).
- `System.cause_info` / `effect_info` / `cause_effect_info` with the
  configured measure are IIT 3.0 quantities; elsewhere they raise `TypeError`
  pointing to `mic`, `mie` and `intrinsic_specification` (rc3 failed on every
  such call). With an explicit `repertoire_distance=` (a measure or a name
  such as `"KLD"`) they work under every version.
- `progress=` must be `True`/`False`/`None`; `SearchBounds` integer fields
  reject floats and booleans; the campaign planners reject `jobs` < 1, a
  non-positive `seconds_per_job` and an unknown `ordering`;
  `config.iit = replace(..., relation_computation=X)` applies as given;
  `create_substrate` and `substrate_generator.composite` raise `TypeError`
  for an unknown spec key or parameter.
- Tables: `Distinctions` / `CauseEffectStructure` `to_pandas()` have a
  `RangeIndex` and a `mechanism` column (`set_index("mechanism")` restores the
  old shape); `specified_state` in RIA / MICE frames is a tuple, with a new
  `intrinsic_specification` column; `Complex.to_pandas()` adds
  `unit_indices`; `Analysis.to_pandas()` starts with `formalism`, `subset`,
  `state` (the substrate's state, as in sweep rows) and `current_state` (the
  subset's); sweep, landscape and optimization tables describe a SIA with the
  same columns, whose `partition` uses the SIA string (`2 parts: AB | C; cut C→AB`,
  `None` for no partition).
  The `Complex` card says "Maximal complex" (was "Is maximal"); "Excluded candidates" no
  longer counts candidates excluded without computing φₛ, which a "Ruled out
  by a bound on φ_s" row counts when there are any. `PhiPosterior` compares by
  value and has a card and `to_pandas()`.

**Renames.**

| rc3 | 2.0.0 |
| --- | --- |
| `System.from_substrate(s, st, nodes)` | `System(s, st, subset=nodes)` |
| `TransitionSystem.from_substrate(substrate, before_state, after_state, cause_indices, effect_indices, direction, partition)` | `cause_system` / `effect_system` of `Transition(substrate, before_state, after_state, cause_indices, effect_indices, partition=...)`; both are `System` objects |
| `MacroSystem.from_substrate(...)` (always raised `TypeError`) | `MacroSystem.from_micro(...)` |
| `node_indices` on `System` and `indices` on `Substrate.sia` / `ces`, positional or by keyword | `subset=`, keyword-only |
| `MacroSystem(substrate, state, node_indices, ...)` | `MacroSystem(substrate, state, macro_units=..., ...)` with `subset=` keyword-only; `MacroSystem.from_micro` is preferred |
| `Node`, `NodeLabels`, `node_labels`, `node_indices`, `n_nodes`, `from_nodes`/`to_nodes`, `state_by_node`, `single_micro_nodes_with_selfloops_have_phi`; `MacroSystem.units`, `Complex.units`, `ExcludedCandidate.units` | `Unit` (`substrate.units`) / `UnitState` (`system.units`), `UnitLabels`, `unit_labels`, `unit_indices`, `n_units`, `from_units`/`to_units`, `state_by_unit`, `single_micro_units_with_selfloops_have_phi`; `macro_units` on `MacroSystem`, `Complex`, and `ExcludedCandidate`. Saved v1–v3 files still load |
| `actual.events(..., nodes)`; `indices=` on `true_events` / `extrinsic_events`; `major_complex=` | `subset=` (keyword-only); `maximal_complex=` |
| `reachable_systems(substrate, indices, state)` | `reachable_systems(substrate, state, subset=...)` |
| `create_substrate(..., labels=)` | `unit_labels=` |
| `"and_gate"`, `"or_gate"` in `build_substrate` | `"and"`, `"or"` |
| `actual.directed_account(transition, direction)`; `Transition.find_mice` | `actual.account(transition, direction)`; `Transition.find_causal_link` |
| positional `partition` / `noise_background` on `Transition`; positional index tuples on `PerceptualSystem`, `TriggeredTPM`, `build_triggered_tpm`; positional `candidates` on `Substrate.complexes` and relatives; positional `allow_neg` on `Transition.find_causal_link` / `find_mip`; positional `mechanisms` / `purviews` / `allow_neg` on `actual.directed_account` | keyword-only, on `actual.account` in place of `directed_account` |
| `pyphi.substrate.complexes(substrate, state)`, `maximal_complex`, `all_sias`, `irreducible_sias` in the same module | the methods: `substrate.complexes(state)`, ... |
| `system.forward_cause_repertoire`, `unconstrained_forward_cause_repertoire`, `forward_cause_probability`, and the same names with `effect` | `forward_repertoire`, `unconstrained_forward_repertoire`, `forward_probability` with a `Direction` first. The `AttributeError` gives the replacement |
| `System.from_indices`, `Substrate.state_from_indices` | not needed: an integer in a state is always a position |
| `parallel_kwargs={...}` on `analyze`, `Substrate.complexes`, `pyphi.macro` search functions | `parallel=True/False/None` and `progress=`; tune with `config.override` on the `infrastructure` per-level options |
| `seed=` on `sweep` | removed; use `pyphi.provenance.save_data(..., seed=)` |
| `pyphi.provenance.save_json`, `save_npz` and `save_dataframe` | `pyphi.provenance.save_data`, which writes JSON; `format="npz"` for arrays, `format="parquet"` for a table |
| `campaign.prepare(..., directory=d)`, `campaign.prepare_ces(..., directory=d)` | `Campaign.sweep(...).write(d, backend="htcondor")`, `Campaign.ces(...).write(d, backend="htcondor")`; `container_image=` and `request_disk=` belong to `HTCondorBackend`; no `seed=` or `ordering=` |
| `campaign.status(d)`, `campaign.collect(d)`, `campaign.scope_report(d)` | methods of `Campaign.open(d)` |
| `units_per_job=` in `campaign.prepare`, `campaign.prepare_ces` and the server's campaign tools; `infeasible_threshold=`; `pyphi.cost.units_for_runtime`, `runtime_seconds`, `SECONDS_PER_UNIT` | `seconds_per_job=`; `warn_above=`, in seconds. Work units are removed, since estimates are in seconds |
| `optimize(direction=)`, `OptimizationResult.direction` | `goal=`, `.goal` |
| `optimize(objective=)`, `OptimizationResult.objective_name` | `quantity=` (a callable still works; `objective=` raises `TypeError`), `quantity_name`; `best_objective` and the trajectory `objective` column keep their names |
| `optimize(...)` with the default `quantity="signed_normalized_phi"` (normalized φₛ) | default `quantity="signed_phi"` (φₛ) |
| `OptimizationResult.config_snapshot`, `settings["selection"]`, `settings["verified_mip_search"]` | `OptimizationResult.config` |
| `pyphi.macro.SearchBounds(max_constituents=...)` | `SearchBounds(max_micro_units=...)`, because it limits the micro units in a macro unit, whose constituents can be macro units too |
| `pyphi.macro.estimate_search(bounds, n, limit)`; `SearchBounds.estimate(substrate, limit)` | `estimate_search(substrate, *, bounds=None)`; `SearchBounds.estimate(substrate)`; no `limit`, since counting takes well under a second |
| `SearchEstimate.assemblies_upper_bound`; `SearchEstimate.truncated` | `distinct_systems_upper_bound`, which was the same number; `truncated` is removed, since the counts are always complete |
| `SearchEstimate.construction_keys_upper_bound` | removed; it counted tables that a search no longer computes |
| `ExcludedCandidate.gated`; `EvaluationRecord.gated` | `candidate.phi is None` |
| `actual.sia(..., **kwargs)` and `System` mechanism queries with `reduce_func`, `shortcircuit_func`, `map_func` or other parallel-map options | `actual.sia` takes `parallel=` and `progress=`; the `System` queries take `parallel`, `progress`, `chunksize`, `sequential_threshold`; anything else is a `TypeError` |
| `SubstratePosterior.sample` with neither or both of `seed` and `rng` raised `ValueError` | raises `TypeError` |
| module `pyphi.estimate` | `pyphi.inference` (or `pyphi.estimate_substrate`, `pyphi.phi_posterior`) |
| modules `pyphi.analyze`, `pyphi.sweep`, `pyphi.optimize` | `pyphi.analysis`, `pyphi.sweeps`, `pyphi.optimization` (or `pyphi.Analysis`, `pyphi.SweepResult`, `pyphi.OptimizationResult`) |
| `StateSpecification.intrinsic_information` / `runner_up_intrinsic_information`; `System.intrinsic_information(...)`; `iit4.system_intrinsic_information` | `intrinsic_specification` / `runner_up_intrinsic_specification`; `System.intrinsic_specification(...)`; `iit4.system_intrinsic_specification` |
| `purview_state` on RIA / MICE and in `to_pandas()` | `current_state` |
| `Distinctions(concepts=)`, `.concepts` | `Distinctions(distinctions=)`; iterate the object |
| IIT 3.0 `analysis.ces` as `ResolvedDistinctions` | always `CauseEffectStructure`; use `analysis.ces.distinctions` |
| unprefixed 2014 examples (`fig4_substrate()`, `fig4_system()`, ...) | `iit3_2014_fig4_substrate()`, `iit3_2014_fig4_system()`, ... |
| `models.Concept`, `System.null_concept`, short `convert` names (kept as aliases in rc3) | removed; see the first table |
| `apply_cut` on `System` and `Transition` (rc3's only name for it) | `apply_partition`; the `AttributeError` gives the new name |
| `system.distinctions(congruent=True)` | `system.distinctions()` |
| `system.distinctions()`, which returned all distinctions, congruent or not | `system.all_distinctions()` |
| `pyphi.condensation.iit3_exclusion_cascade(candidates)`; `gated_exclusion_cascade(pending, evaluate_batch)` with `PendingCandidate` | `exclusion_cascade(candidates, evaluate)`, which follows the configured version of IIT; a `Candidate` whose φₛ isn't known has `phi=None` and can have an upper bound, `ceiling` |
| `pyphi.condensation.exclusion_records(accepted, candidates)`; `CondensationOutcome.failed_cliques` | `find_complexes(...)`, which finds the complexes and lists what each one excludes; `CondensationOutcome.ties` |
| `pyphi.resolve_ties.resolve_iit3_complex_tie(...)` | removed; it only reported that IIT 3.0 has no rule for ties between systems |
| `DecompositionVerdict(constituents, background_apportionment, verdict)` | new required `micro_grain` field (update grain τ) before `verdict`; `intrinsic_units(...).verdicts` has one verdict per decomposition and update grain (rc3: one per decomposition) |
| `from pyphi import *` bound internal modules (`cache`, `combinatorics`, `constants`, `data_structures`, `deferred`, `log`, `node`, `protocols`, `registry`, `relabel`, `serializable`, `utils`) | binds public names only; import those directly (`from pyphi import utils`) |
| `AnalysisEstimate.compute == "full"` | `None` |
| `AnalysisEstimate.distinction_units` | `distinction_seconds`, next to `system_partition_seconds` and `specified_state_seconds` |
| `pyphi.models.pandas.record_to_series` | removed; `to_pandas()` always returns a `DataFrame` |
| Matplotlib plots with mixed return types and options by position | all return `(fig, ax)` and make a new figure unless given `ax=`; options are keyword-only |
| `fig=` in `plot_tpm`, `plot_dynamics`, `plot_distribution` | removed; use `ax=` |
| `plot_distribution(label=, labels=)` | `unit_labels=` (a sequence), `series_labels=` |
| `sweep(compute=)` of `"sia"`, `"ces"` or a callable | also `"distinctions"`, `"all_distinctions"` and `None` (full analysis) |
| `estimate_analysis`, `phi_posterior` without `formalism=` | both take `formalism=`; `phi_posterior` also takes `progress=` |
| `dynamics.simulate` / `mean_dynamics` with positional `seed` or `rng` (`rng` won when both were given) | `seed=` and `rng=` keyword-only; giving both raises `TypeError` |
| `ConfigSnapshot.as_kwargs()` / `FormalismConfig.as_kwargs()` (rc1–rc4) | removed; pass `config.override(snapshot)` directly or use `snapshot.as_overrides()` |
| `landscape_section(...)` skipped unreachable states by default | raises; `on_unreachable="skip"` |
| `analyze_trajectory(..., unreachable=...)` / `phi_posterior(..., on_unreachable="record")` | unified as `on_unreachable="raise"` / `"skip"` |
| per-level `parallel_*_evaluation["parallel"] = False` defaults (rc1–rc4) | five recommended levels default to `True`, so `pyphi.config.parallel = True` works uniformly |
| the tie rule `"NONE"` | removed; leave it out of a list of rules. Results for which it was the only rule can be wrong: compute them again with the default |

The IIT 3.0 and actual-causation methods that dropped unknown keywords
(`Transition.find_*`, `actual.sia`, `actual.account`, `System.find_mice`,
`find_mip`, `mic`, `mie`, `distinctions`) raise `TypeError` for one now, and so
do `build_substrate`, `build_tpm` and `weight_axis` for a unit-function option
no unit function takes. That check is skipped when one of the unit functions is
the user's own and takes `**kwargs`.

## 9. Checklist for migrating a file

1. Rename `Network`→`Substrate`, `Subsystem`→`System`, and the other names in
   the table above; fix every `import`.
2. Preserve the units of each subsystem with `subset=nodes` in `pyphi.analyze`.
   Map complex searches separately using the table above.
3. Convert any `pyphi_config.yml` and `pyphi.config.*` writes to the layered
   form.
4. Replace `pyphi.jsonify` save/load with `pyphi.save` / `pyphi.load`; recompute
   any data stored in the old format.
5. If the code must reproduce pre-2.0 numbers, pass `formalism="IIT_3_0"` (or
   `"IIT_4_0_2023"`) — otherwise it silently runs under the new default.
6. Flag every place where the result changed value, not just the API.
