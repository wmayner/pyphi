# Port code from PyPhi 1.x

PyPhi 2.0 computes IIT 4.0 by default and uses new names for most of the API. Old names
have been removed, so existing code raises an error until updated. A few behavioral
differences do not raise an error; they are listed in the next section.

This guide is for code written for PyPhi 1.x. Names from the IIT 4.0 development branch are
in {ref}`their own section <migrate-development-branch>`, and those from the 2.0 release
candidates on {doc}`their own page <from-release-candidates>`.

(changed-without-error)=
## What changes without an error

- **The version of IIT.** PyPhi 1.x computed IIT 3.0. PyPhi 2.0 computes IIT 4.0 unless you
  specify `formalism="IIT_3_0"`, so the same network gives different numbers.
- **Deterministic networks have $\varphi_s = 0$ by default.** This follows from the
  definition of $\varphi_s$ in the current version of IIT, and it applies to most of the
  classic examples, such as `basic` and `xor`. {doc}`/theory/intrinsic-information`
  explains it.
- **`complexes` has a different meaning.** In 1.x it returned every irreducible subsystem,
  including overlapping ones. Now it returns only the complexes, which never overlap. The
  1.x name for these was `condensed`.
- **`CauseEffectStructure` is a different object.** In 1.x it was the list of concepts,
  which is now called `Distinctions`. The new `CauseEffectStructure` contains the
  distinctions, their relations, and the analysis of the system. An old import still works
  and gives you the new object.
- **Most methods of a system have no `formalism=`.** `system.find_mip`,
  `system.distinction`, and others follow the active configuration and compute IIT 4.0
  unless you change it. {ref}`Change the settings once <port-whole-script>` if your script
  uses such methods.
- **Actual causation uses other partitions.** By default, 1.x also tried partitions that leave
  an occurrence whole and only cut off a part of its purview. Albantakis et al. (2019) exclude
  these (Figure 3B), and so does 2.0. α is therefore often higher than it was in 1.x. To get
  the old values, use two-part partitions:
  `pyphi.config.actual_causation_partition_scheme = "JOINT_BIPARTITION"`.
- **Actual causes and effects can be smaller.** If a purview has the same α as a part of it,
  2.0 reports the part, as the paper does. 1.x reported the larger one.
- **Φ can differ under IIT 3.0 too, if purviews tie.** When several purviews of a mechanism
  have the same φ, both versions choose the largest, as the paper does (Oizumi et al. 2014,
  Figure S1). However, the earth mover's distance of 1.x has errors of about 10⁻⁶, so it
  missed many exact ties and chose a smaller purview. This can be recognized when a concept
  has a larger purview in 2.0. Φ then differs by several percent, and in rare cases by more
  than 20%. In random networks of three units, this happened in 7 of 40 without noise and in
  3 of 120 with noise.
- **`USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE` never gives a negative Φ.** In 1.x, the
  difference in summed φ had a sign. A partition can add φ, so Φ could be negative, and then the
  system could not be a complex. In 2.0, the option is `ces_measure="SUM_SMALL_PHI"`, and Φ is the
  smallest absolute difference (Gomez et al. 2021, Section 5.2). Recompute any negative Φ
  values as well as complex searches, because such a system can now be a complex. Any other Φ
  is unchanged. In random systems of two or three units, Φ was negative in 17 of 333. The
  branch `nonbinary` of PyPhi already looked for the smallest absolute difference, but its Φ
  kept the sign.
- **State-by-state matrices in big-endian order are converted correctly.** `b2l_sbs`, `l2b_sbs`,
  and `be2le_state_by_state` of 1.x changed the order of the rows, but not that of the columns,
  which gave the matrix of another network. 2.0 changes both. Recompute results that depend on
  such a conversion.

## Port an analysis

This is a typical 1.x script:

```python
import pyphi

network = pyphi.Network(tpm, cm)
subsystem = pyphi.Subsystem(network, state, nodes)
phi = pyphi.compute.phi(subsystem)
ces = pyphi.compute.ces(subsystem)
```

This one computes the same values in 2.0. It requires the `emd` extra for the earth mover's
distance ({ref}`installation <install-pyphi>`).

```python
import pyphi

substrate = pyphi.Substrate(tpm, cm=cm)
analysis = pyphi.analyze(substrate, state, subset=nodes, formalism="IIT_3_0")

phi = analysis.phi                  # IIT 3.0 Φ for the selected units
concepts = analysis.ces.distinctions
```

Keep both `subset=` and `formalism=`. Without `subset`, PyPhi analyzes the whole substrate.
Without `formalism`, it computes IIT 4.0, and `analysis.phi` is then $\varphi_s$, which is a
different quantity from the Φ of IIT 3.0.

(port-whole-script)=
To use IIT 3.0 for a whole script, apply its settings at the start. You can then omit
`formalism=`, and methods such as `system.find_mip` also compute IIT 3.0:

```python
pyphi.config.update(pyphi.iit3)
```

The other functions of `pyphi.compute` have these replacements:

| 1.x | 2.0 |
| --- | --- |
| `compute.phi(subsystem)`, IIT 3.0's Φ | `analyze(substrate, state, subset=nodes, formalism="IIT_3_0").phi`. Under IIT 3.0, `.big_phi` raises an error, because it is a quantity of IIT 4.0 |
| `compute.sia(subsystem).phi` | `analyze(..., subset=nodes, formalism="IIT_3_0").sia.phi` |
| `compute.ces(subsystem)`, the concepts | `analyze(..., subset=nodes, formalism="IIT_3_0").ces.distinctions`. The `.ces` is a `CauseEffectStructure`, and under IIT 3.0 its `.relations` are empty |
| `ces.phis`, `ces.mechanisms` | `ces.distinctions.phis`, `ces.distinctions.mechanisms` |
| `concept.phi`, `concept.mechanism` | unchanged on each distinction |
| `compute.major_complex(network, state)` | `substrate.maximal_complex(state, formalism="IIT_3_0")`, a `Complex` whose `.sia` is the analysis. If there is no complex, the result evaluates to `False` |
| `compute.complexes(network, state)`: every irreducible subsystem, overlapping ones included | `substrate.irreducible_sias(state, formalism="IIT_3_0")` |
| `compute.condensed(network, state)`: the complexes, which do not overlap | `substrate.complexes(state, formalism="IIT_3_0")`, with the highest value first. The result can be empty, so check before you take its first item |
| `compute.all_complexes(network, state)`: the analysis of every subsystem, reducible ones included | `substrate.all_sias(state, formalism="IIT_3_0")` |

IIT 3.0 values from 1.x and 2.0 agree to about 10⁻⁵, unless
{ref}`purviews tie <changed-without-error>`. Some differ in the sixth decimal place: a cause
information of 0.214284 in 1.x is 0.214286 in 2.0. Allow for this when you compare ported
results with stored ones.

## Names

These tables list the names that changed. Methods and functions that are not in them have
usually kept their names, except that *node* is now *unit*, *network* is *substrate*,
*subsystem* is *system*, and *cut* is *partition*.

Many optional arguments must now be passed by name, as in
`system.find_mice(direction, mechanism, purviews=purviews)`. Among them are `purviews=`,
`allow_neg=`, `subset=` (formerly `nodes`), and `partition=` (formerly `cut`).

A removed name raises a standard Python error, such as
`AttributeError: module 'pyphi' has no attribute 'Network'`. Use the tables below to find
the replacement.

### Networks, systems, and functions

| 1.x | 2.0 |
| --- | --- |
| `pyphi.Network` | `pyphi.Substrate` |
| `pyphi.Subsystem(network, state, nodes)` | `pyphi.System(substrate, state, subset=nodes)` |
| `pyphi.node.Node`, `subsystem.nodes` | `pyphi.Unit` (`substrate.units`) and `pyphi.UnitState` (`system.units`) |
| `NodeLabels`, `node_labels`, `node_indices` | `UnitLabels`, `unit_labels`, `unit_indices`. The labels of a system or a result are now only those of its own units. `system.substrate.unit_labels` has all of them. |
| `n0`, `n1`, …: the names of units without labels | `u0`, `u1`, … |
| `node_labels.labels2indices(labels)`, `indices2labels(indices)` | `unit_labels.coerce_to_indices(labels)`, which gives the indices in ascending order, and `coerce_to_labels(indices)` |
| `network.connectivity_matrix`, `subsystem.connectivity_matrix` | `substrate.cm`, `system.cm`. They contain the connections implied by the transition probabilities, not the matrix passed to the constructor. |
| `subsystem.tpm_size` | `system.substrate.size` |
| `node.inputs`, `node.outputs` | `np.flatnonzero(system.cm[:, index])`, `np.flatnonzero(system.cm[index])` |
| `subsystem.indices2nodes(indices)`, `pyphi.node.generate_nodes` | `system.indices2units(indices)`, `system.units` |
| `causally_significant_nodes` of a network and in `pyphi.connectivity` | `causally_significant_units` |
| `subsystem.cache_info()`, `network.purview_cache` | `pyphi.cache.info()["repertoires"]`; the purviews are no longer cached |
| `network.tpm` (an array) | `substrate.tpm` (a `FactoredTPM`; `np.asarray(substrate.tpm)` gives the state-by-unit array when every unit is binary) |
| `pyphi.compute.*` | `pyphi.analyze(...)` |
| `pyphi.compute.subsystems(network, state)`, `possible_complexes(network, state)` | `pyphi.substrate.reachable_systems(substrate, state)`, `possible_complexes(substrate, state)` |
| `pyphi.jsonify`; `to_json()` and `from_json()` of an object | `pyphi.save(object, path)` and `pyphi.load(path)`, or `pyphi.serialize.dumps` and `loads`, which use bytes instead of a string |
| `pyphi.network.from_json(path)` | `pyphi.load(path)`. For a file from 1.x, see {ref}`below <files-from-1x>` |
| `pyphi.utils.eq`; `pyphi.utils.is_positive`, `is_nonpositive` (the last two only on the 4.0 branch) | `pyphi.numerics.eq`, `is_positive`, `is_nonpositive` |

### Results

| 1.x | 2.0 |
| --- | --- |
| `pyphi.models.Concept` | `pyphi.models.Distinction` |
| `pyphi.models.CauseEffectStructure`, the concepts | `pyphi.models.Distinctions` |
| `pyphi.models.SystemIrreducibilityAnalysis` | `pyphi.models.SystemIrreducibilityAnalysis` (IIT 4.0) or `pyphi.models.IIT3SystemIrreducibilityAnalysis` (IIT 3.0) |
| `subsystem.cut` | `system.partition` |
| `subsystem.apply_cut(cut)`, `transition.apply_cut(cut)` | `system.apply_partition(partition)`, `transition.apply_partition(partition)` |
| `subsystem.null_concept` | `system.null_distinction` |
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
| `concept.expand_partitioned_cause_repertoire()`, `expand_partitioned_effect_repertoire()` | the same, with `distinction.cause.partitioned_repertoire` or `distinction.effect.partitioned_repertoire` |
| `concept.cause.ria`, `concept.effect.ria` | `distinction.cause`, `distinction.effect`. Each is itself the analysis of the mechanism over its purview |
| `concept.subsystem`, `sia.subsystem` | removed. Keep the `System`, or use `analysis.system` |
| `concept.time`, `sia.time`, `sia.small_phi_time` | removed |
| `concept.cause.damaged_by_cut(subsystem)` | removed. Query the partition with `partition.splits_mechanism(mechanism)` and `partition.cuts_connections(from_units, to_units)` |
| `sia.cut`, on IIT 3.0, IIT 4.0, and actual-causation results | `sia.partition` |
| `sia.ces`, `sia.partitioned_ces` | `sia.distinctions`, `sia.partitioned_distinctions` |
| `sia.cut_subsystem` | `system.apply_partition(sia.partition)` |
| `sia.print()` | `print(sia)` |
| `major_complex.subsystem`, `major_complex.subsystem.nodes` | `complex.sia` and `complex.unit_indices` |
| `causal_nexus(...).transition` | `cause_indices` and `effect_indices` on the result |
| `pyphi.models.Cut(from_nodes, to_nodes)` with `Subsystem(..., cut=)` | `pyphi.models.DirectedBipartition(direction, from_units, to_units)` with `System(..., partition=)` |
| `pyphi.compute.conceptual_info` | `pyphi.formalism.iit3.conceptual_info` |
| `pyphi.compute.evaluate_cut(subsystem, cut, ces)`, `pyphi.compute.subsystem.sia_bipartitions(nodes)` | `pyphi.formalism.iit3.evaluate_partition(partition, system, distinctions)`, `sia_partitions(units)` |
| `pyphi.compute.ces_distance(C1, C2)`, `pyphi.compute.distance.small_phi_ces_distance(C1, C2)` | `pyphi.measures.ces.ces_distance(C1, C2, system=system)`, `sum_small_phi(C1, C2)`. The second is never negative ({ref}`see above <changed-without-error>`) |
| `pyphi.compute.concept_distance` | removed |
| `pyphi.compute.sia_concept_style`, `concept_cuts`, `ConceptStyleSystem` | removed, with the concept-style cuts |
| `pyphi.distance.hamming_emd` | `pyphi.measures.distribution.hamming_emd` |
| `effect_emd`, `l1`, `kld`, `entropy_difference`, `psq2`, `mp2q` in `pyphi.distance` | the same names in `pyphi.measures.distribution`. `psq2` and `mp2q` now use base-2 logarithms, so their values are 1.44 times as large |
| `pyphi.distance.klm` | `pyphi.measures.distribution.absolute_intrinsic_difference`, with values that are 1.44 times as large |
| `pyphi.distance.directional_emd(direction, r1, r2)` | `pyphi.measures.distribution.emd(r1, r2, direction)` |
| `pyphi.distance.repertoire_distance(direction, r1, r2)`, `system_repertoire_distance(r1, r2)` | `pyphi.measures.distribution.repertoire_distance(r1, r2, direction, measure)`. `measure` is a function, such as `emd` in the same module, and `direction` can be `None` |
| `@pyphi.distance.measures.register("NAME")` | `@pyphi.measures.distribution.distribution_measures.register("NAME")` for IIT 3.0. {doc}`/howto/extend` has the registries for the other versions of IIT |
| `pyphi.tpm.marginalize_out`, `node.tpm_on`, `node.tpm_off`, `pyphi.node.expand_node_tpm` | removed. A substrate's TPM is a `FactoredTPM` (`pyphi.FactoredTPM`), with one conditional distribution per unit |
| `pyphi.models.Bipartition`, `Tripartition`, `KPartition` | `JointBipartition`, `JointTripartition`, `JointPartition` |
| `pyphi.models.KCut`, `pyphi.models.ActualCut` | `DirectedJointPartition(direction, partition)`, `DirectedBipartition` (applied with `Transition(..., partition=)` or `transition.apply_partition`) |

### Conversions and actual causation

| 1.x | 2.0 |
| --- | --- |
| `pyphi.convert.l2s`, `s2l` | `le_index2state`, `state2le_index` |
| `pyphi.convert.be_index2state(i, n)` or `b2s`, `state2be_index(state)` or `s2b` | `numpy.unravel_index(i, (2,) * n)`, `numpy.ravel_multi_index(state, (2,) * n)` |
| `pyphi.convert.be2le(i, n)` or `b2l`, `le2be(i, n)` or `l2b`, `reverse_bits(i, n)` | `state2le_index(numpy.unravel_index(i, (2,) * n))`, for all of them |
| `pyphi.convert.b2l_sbs`, `l2b_sbs` | `be2le_state_by_state`, `le2be_state_by_state`, which now also change the order of the columns ({ref}`see above <changed-without-error>`) |
| `pyphi.convert.to_md`, `to_2d` | `to_multidimensional`, `to_2dimensional` |
| `pyphi.convert.sbn2sbs`, `sbs2sbn` | `state_by_unit2state_by_state`, `state_by_state2state_by_unit` |
| `pyphi.convert.state_by_node2state_by_state`, `state_by_state2state_by_node` | `state_by_unit2state_by_state`, `state_by_state2state_by_unit` |
| `pyphi.convert.nodes2indices`, `nodes2state` | `system.unit_indices`, `system.proper_state` |
| `pyphi.partition.mip_partitions`, `mip_bipartitions`, `wedge_partitions`, `all_partitions` | `mechanism_partitions`, `joint_bipartitions`, `wedge_tripartitions`, `all_joint_partitions` |
| `pyphi.partition.partitions(units)`, `k_partitions(units, k)` | `pyphi.combinatorics.set_partitions(units)`, and `[p for p in set_partitions(units, max_blocks=k) if len(p) == k]`. The order is different |
| `pyphi.partition.bipartition_indices(n)`, `directed_bipartition_indices(n)`, `directed_tripartition_indices(n)` | `pyphi.partition.bipartition(range(n))`, `directed_bipartition(range(n))`, `directed_tripartition(range(n))` |
| `pyphi.connectivity.get_inputs_from_cm(i, cm)`, `get_outputs_from_cm(i, cm)` | `np.flatnonzero(cm[:, i])`, `np.flatnonzero(cm[i])` |
| `pyphi.connectivity.is_full(cm, a, b)` | `block = cm[np.ix_(a, b)]`, then `block.any(axis=0).all() and block.any(axis=1).all()`, if neither `a` nor `b` is empty |
| `pyphi.connectivity.block_reducible(cm, mechanism, purview)`, `block_cm(cm)`; `pyphi.network.irreducible_purviews(cm, direction, mechanism, purviews)` | `pyphi.connectivity.irreducibility_test(cm, direction, mechanism)`. It returns a predicate indicating whether φ can be positive for a given purview |
| `pyphi.utils.combs(a, r)`, `comb_indices(n, k)` | `np.array(list(itertools.combinations(a, r)))`, with `range(n)` for the indices |
| `pyphi.tpm.infer_cm(tpm)` | `pyphi.Substrate(tpm).tpm.infer_cm()` |
| `pyphi.tpm.infer_edge(tpm, a, b, contexts)` | `pyphi.Substrate(tpm).tpm.infer_cm()[a, b]` |
| `pyphi.tpm.condition_tpm(tpm, fixed_nodes, state)` | `pyphi.Substrate(tpm).tpm.condition({i: state[i] for i in fixed_nodes})` |
| `pyphi.tpm.reconstitute_tpm(subsystem)` | `system.proper_effect_marginal` |
| `pyphi.tpm.expand_tpm`, `tpm_indices`, `is_state_by_state` | removed. A `FactoredTPM` knows its units, and `np.asarray` always gives its full table |
| `pyphi.distribution.uniform_distribution(n)` | `pyphi.distribution.max_entropy_distribution(range(n), range(n))` |
| `pyphi.distribution.max_entropy_distribution(node_indices, n)`, `repertoire_shape(node_indices, n)` | `max_entropy_distribution(range(n), node_indices)`, `repertoire_shape(range(n), node_indices)`. All units come first |
| `pyphi.distribution.purview_size(repertoire)` | `len(pyphi.distribution.purview(repertoire))` |
| `pyphi.distribution.independent(repertoire)` | removed |
| `pyphi.actual.events(network, previous_state, current_state, next_state, nodes)`; `indices=` on `true_events` and `extrinsic_events` | `pyphi.actual.events(substrate, previous_state, current_state, next_state, subset=nodes)`; `subset=` on all three |
| `pyphi.actual.directed_account(transition, direction)` | `pyphi.actual.account(transition, direction)` |
| `pyphi.actual.account_distance(a1, a2)` | `sum(link.alpha for link in a1) - sum(link.alpha for link in a2)` |
| `major_complex=` of `pyphi.actual.true_events` and `extrinsic_events` | `maximal_complex=` |
| `pyphi.actual.nice_true_ces(links)` | `print(link)` for each of the links |
| `transition.find_mice(direction, mechanism)` | `transition.find_causal_link(direction, mechanism)` |

### Other functions and classes that were removed

| Module | Removed |
| --- | --- |
| `pyphi.cache` | `DictCache`, `DictMICECache`, `MICECache`, `PurviewCache`, `RedisCache`, `RedisMICECache` |
| `pyphi.compute` | the whole module. `MapReduce` in `pyphi.compute.parallel` is {func}`pyphi.parallel.map_reduce` |
| `pyphi.connectivity` | `apply_boundary_conditions_to_cm`, `relevant_connections` |
| `pyphi.constants` | `DATABASE`, `EPSILON`, `FILESYSTEM`, `OFF`, `ON`, `PICKLE_PROTOCOL`, `joblib_memory` |
| `pyphi.db`, `pyphi.memory` | both modules |
| `pyphi.examples` | `LABELS` |
| `pyphi.exceptions` | `JSONVersionError` |
| `pyphi.models` | `cmp.general_eq`, `cmp.numpy_aware_eq`, and the functions `fmt.fmt_...` |
| `pyphi.partition` | `bipartition_of_one`, `reverse_elements` |
| `pyphi.utils` | `load_data`, `np_hashable`, `time_annotated` |
| `pyphi.validate` | `conditionally_independent`, `cut`, `network`, `node_states`, `partition`, `subsystem`, `time_scale`, `tpm`, and those for macro systems. `is_network` is `is_substrate`, and `node_labels` is `unit_labels` |

## Macro systems

The 1.x macro module has been removed, including `MacroSubsystem`, `CoarseGrain`,
`Blackbox`, `MacroNetwork`, and `effective_info`. The new {mod}`pyphi.macro` follows
Marshall et al. (2026). A {class}`~pyphi.macro.MacroUnit` has micro constituents, an update
grain, and a mapping from the states of its constituents to its own state.

| 1.x | 2.0 |
| --- | --- |
| `MacroSubsystem(network, state, coarse_grain=cg)` | `MacroSystem.from_micro(substrate, units, state)` |
| `CoarseGrain(partition, grouping)` | one `MacroUnit(constituents=group, update_grain=1, mapping=coarse_grain(len(group), on_counts={...}))` per group |
| `Blackbox(partition, output_indices)` with `time_scale=t` | one `MacroUnit(constituents=box, update_grain=t, mapping=blackbox(len(box), t, output_constituents))` per box, where `output_constituents` are positions within the box; pass a micro history of `t` states in place of the single state |
| `all_coarse_grains`, `all_blackboxes`, `all_macro_systems`, `emergence`, `phi_by_grain` | `pyphi.analyze(substrate, state, grains=True)` or {func}`pyphi.macro.complexes` ({doc}`/howto/grain-search`) |

For example, 1.x grouped the four units of `macro_network()` into two pairs, each ON when
both of its units are ON. In 2.0:

```python
from pyphi.macro import MacroSystem, MacroUnit, coarse_grain

substrate = pyphi.examples.macro_substrate()
units = [
    MacroUnit(constituents=group, update_grain=1,
              mapping=coarse_grain(2, on_counts={2}))
    for group in [(0, 1), (2, 3)]
]
macro = MacroSystem.from_micro(substrate, units, (0, 0, 0, 0))
macro.substrate.tpm  # the TPM of the macro units
macro.sia().phi
```

**Recompute macro results from 1.x, because the values differ.** For the example above, PyPhi
1.x gave Φ = 0.597 under IIT 3.0. The macro TPM is the same in both versions, but 1.x
partitioned the micro units. The partition that it found cuts the connections from A and D to
B and C, although A and B belong to one macro unit, and so do C and D. In 2.0, the partitions
of a system separate its own units, here the two macro units (Marshall et al. 2026). This is
defined for IIT 4.0, and gives φₛ = 0.

`macro.sia()` raises an error under IIT 3.0. To apply IIT 3.0 to the macro TPM, treat it as an
ordinary network: `pyphi.Substrate(macro.substrate.tpm).sia((0, 0), formalism="IIT_3_0")`
gives Φ = 0.869, and 1.x gives the same if you enter this TPM. The value of the four micro
units under IIT 3.0, 0.114, is also the same in both.

**A search across grains may leave out the grouping that you used.** It considers only
valid macro units, whose own units must form an integrated whole. In the example, the two
units of a pair do not interact with each other, so they do not form an integrated whole.
`MacroSystem` evaluates any grouping.

## Configuration

Option names are now lowercase, both in scripts and in `pyphi_config.yml`. Renamed and
removed options are listed below; using an old name raises an error.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item}
**1.x**
```yaml
PRECISION: 6
PROGRESS_BARS: false
```
:::

:::{grid-item}
**2.0**
```yaml
precision: 6
progress_bars: false
```
:::
::::

For the settings of a version of IIT, use `formalism=` or a preset
({doc}`/howto/earlier-versions`) and do not set the options individually. PyPhi raises a
`ConfigurationError` for combinations that match no version. {doc}`/howto/configure` covers
the remaining options.

| PyPhi 1.2.x option | 2.0 option |
| --- | --- |
| `MEASURE` | `mechanism_phi_measure` and `system_phi_measure`. Start with the `iit3` preset. |
| `USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE` | Under IIT 3.0, `True` selects `ces_measure="SUM_SMALL_PHI"`. The default is `"EMD"`. {ref}`Φ can differ <changed-without-error>`. |
| `CUT_ONE_APPROXIMATION` | Under IIT 3.0, `True` selects `system_partition_scheme="DIRECTED_BIPARTITION_CUT_ONE"`. Considering only cuts that isolate one unit can change the winning partition and Φ. |
| `PARTITION_TYPE` | `mechanism_partition_scheme` for IIT and `actual_causation_partition_scheme` for actual causation. Its values were renamed (see below) |
| `SYSTEM_CUTS` | removed. The `iit3` preset uses `system_partition_scheme="DIRECTED_BIPARTITION"`, and concept-style cuts no longer exist |
| `PICK_SMALLEST_PURVIEW` | `purview_tie_resolution`; the values are given below |
| `ASSUME_CUTS_CANNOT_CREATE_NEW_CONCEPTS` | `assume_partitions_cannot_create_new_concepts` |
| `SINGLE_MICRO_NODES_WITH_SELFLOOPS_HAVE_PHI` | `single_micro_units_with_selfloops_have_phi` |
| `NUMBER_OF_CORES` | `parallel_workers`. Set `parallel=True` to enable parallelism. Use `-1` for all available cores or a positive worker limit. |
| `CACHE_SIAS` | `disk_cache_results` persists both system analyses and cause-effect structures. |
| `CACHING_BACKEND`, `MONGODB_CONFIG`, `FS_CACHE_DIRECTORY`, `FS_CACHE_VERBOSITY` | removed. The disk result cache uses `__pyphi_cache__` in the working directory. Recompute old cache entries. |
| `PRECISION` | `precision` |
| `PARALLEL_COMPLEX_EVALUATION` | `parallel_complex_evaluation`. Replace the boolean with a mapping as shown below. |
| `PARALLEL_CUT_EVALUATION` | `parallel_system_partition_evaluation` |
| `PARALLEL_CONCEPT_EVALUATION` | `parallel_distinction_evaluation`; see {doc}`/howto/parallel` |
| `MAXIMUM_CACHE_MEMORY_PERCENTAGE` | `maximum_cache_memory_percentage` (and `maximum_cache_memory_bytes`) |
| `CACHE_REPERTOIRES` | removed. `maximum_cache_memory_percentage=0` keeps no repertoires; see {doc}`/howto/cache` |
| `CACHE_POTENTIAL_PURVIEWS` | removed, because finding the purviews takes less time than looking them up |
| `CLEAR_SUBSYSTEM_CACHES_AFTER_COMPUTING_SIA` | removed. Call `system.clear_caches()` |
| `REDIS_CACHE`, `REDIS_CONFIG` | removed. `disk_cache_results` stores results on disk |
| `LOG_FILE`, `LOG_FILE_LEVEL`, `LOG_STDOUT_LEVEL` | `pyphi.enable_logging(level, file)` |
| `PROGRESS_BARS` | `progress_bars` |
| `WELCOME_OFF` | `welcome_off` |
| `REPR_VERBOSITY`, `PRINT_FRACTIONS` | `repr_verbosity`, `print_fractions` |
| `VALIDATE_SUBSYSTEM_STATES` | `validate_system_states` |
| `VALIDATE_CONDITIONAL_INDEPENDENCE` | `validate_conditional_independence` |

These values changed as well:

| 1.x setting | 2.0 setting |
| --- | --- |
| `PARTITION_TYPE = "BI"` | `mechanism_partition_scheme = "JOINT_BIPARTITION"` |
| `PARTITION_TYPE = "TRI"` | `mechanism_partition_scheme = "WEDGE_TRIPARTITION"` |
| `PARTITION_TYPE = "ALL"` | `mechanism_partition_scheme = "JOINT_PARTITION_ALL"` |
| `PICK_SMALLEST_PURVIEW = False` (the 1.x default) | `purview_tie_resolution = ["PHI", "PURVIEW_SIZE"]`, which keeps the largest of the tied purviews |
| `PICK_SMALLEST_PURVIEW = True` | `purview_tie_resolution = ["PHI", "NEGATIVE_PURVIEW_SIZE"]`, which keeps the smallest |
| `PARALLEL_COMPLEX_EVALUATION = True` | `pyphi.config.parallel = True` turns on every recommended level. {doc}`/howto/parallel` explains how to configure each level individually |
| `PARALLEL_CUT_EVALUATION = False` and the like | delete the line; PyPhi runs on a single core unless parallelism is enabled |
| `MEASURE = "PSQ2"`, `"MP2Q"` | the same names, but the values are 1.44 times as large, because the logarithm now uses base 2. With `"PSQ2"`, the Φ of IIT 3.0 differs for a second reason: PyPhi now compares two concepts over all the units of the system, as the 2014 paper does, and not only over their purviews |
| `MEASURE = "KLM"`, `"BLD"` | `"AID"`, the same measure under another name. Its values are 1.44 times as large, for the same reason |

Some methods of `pyphi.config` have changed too:

| 1.x | 2.0 |
| --- | --- |
| `pyphi.config.load_file(path)`, `load_dict(values)` | `pyphi.config.load_yaml(path)`, `pyphi.config.update(values)` |
| `pyphi.config.defaults()`, `snapshot()`: dictionaries | `pyphi.conf.Settings().as_dict()`, `pyphi.config.snapshot().as_dict()` |

(files-from-1x)=
## Saved results

PyPhi 2.0 cannot read results saved with `pyphi.jsonify`, so recompute them. A saved 1.x
network holds its TPM, connectivity matrix, and labels as plain lists, and you can rebuild it
from them:

```python
import json

data = json.load(open("network.json"))
substrate = pyphi.Substrate(
    data["tpm"], cm=data["cm"], unit_labels=data["node_labels"]["labels"]
)
```

{func}`pyphi.save` and {func}`pyphi.load` replace `jsonify`
({doc}`/howto/save-load`).

(comparing-phi)=
## Comparing values of φ

PyPhi 1.x rounded φ to `config.PRECISION` decimal places, so `==` also worked for values that
differed only by a rounding error. PyPhi 2.0 does not round them, and `==` is exact. Use
{mod}`pyphi.numerics` to compare within `config.precision`:

```python
from pyphi import numerics

numerics.eq(a.phi, b.phi)
numerics.is_zero(a.phi)
numerics.is_positive(a.phi)
```

## Example networks

`*_network` is now `*_substrate`, and `*_subsystem` is `*_system`. The networks of the 2014
paper on IIT 3.0 start with `iit3_2014_`. {doc}`/reference/examples` lists everything that
is available.

| Old | New |
| --- | --- |
| `examples.basic_network()`; `pqr_network()` (development branch) | `examples.basic_substrate()` |
| `examples.basic_subsystem()`; `pqr_subsystem()` (development branch) | `examples.basic_system()` |
| `examples.basic_noisy_selfloop_network()` / `_subsystem()` | `examples.basic_noisy_selfloop_substrate()` / `_system()` |
| `examples.grid3_network()` / `_subsystem()` | `examples.grid3_substrate()` / `_system()` |
| `examples.residue_network()` / `_subsystem()` | `examples.residue_substrate()` / `_system()` |
| `examples.xor_network()` / `_subsystem()` | `examples.xor_substrate()` / `_system()` |
| `examples.rule110_network()` / `_subsystem()` | `examples.rule110_substrate()` / `_system()` |
| `examples.rule154_network()` / `_subsystem()` | `examples.rule154_substrate()` / `_system()` |
| `examples.macro_network()` / `_subsystem()` | `examples.macro_substrate()` / `_system()` |
| `examples.blackbox_network()` | `examples.blackbox_substrate()` |
| `examples.propagation_delay_network()` | `examples.propagation_delay_substrate()` |
| `examples.fig1a()`, `fig3a()`, `fig3b()`, `fig16()` (1.x); `fig1a_network()` and the like (development branch) | `examples.iit3_2014_fig1a_substrate()`, `iit3_2014_fig3a_substrate()`, `iit3_2014_fig3b_substrate()`, `iit3_2014_fig16_substrate()` |
| `examples.fig4()`, `fig5a()`, `fig5b()` (1.x); `fig4_network()` / `_subsystem()` (development branch) | `examples.iit3_2014_fig4_substrate()` / `iit3_2014_fig4_system()`, `iit3_2014_fig5a_*`, `iit3_2014_fig5b_*` |
| `examples.fig6()`, `fig8()`, `fig9()`, `fig10()` (the Figure 4 network), `fig14()` (the Figure 1A network) | `examples.iit3_2014_fig6_substrate()`, `iit3_2014_fig8_substrate()`, `iit3_2014_fig9_substrate()`, `iit3_2014_fig10_substrate()`, `iit3_2014_fig14_substrate()` |
| `examples.actual_causation()` (1.x); `actual_causation_network()` (development branch) | `examples.actual_causation_substrate()` |
| `examples.prevention()` | `examples.prevention_transition()` |
| `examples.disjunction_conjunction_network()` | `examples.disjunction_conjunction_substrate()` |
| `examples.frog_example()` | `examples.frog_substrate()` and `examples.frog_transition()` |
| `examples.differentiation_micro_1_subsystem()` | `examples.differentiation_micro_1_system()` |

Three networks differ from 1.x:

- `iit3_2014_fig5b_substrate()` follows Figure 5B of the paper, in which unit B is AND(A, C).
  In 1.x, `fig5b()` computed OR(A, C), so its results differ.
- In `propagation_delay_substrate()`, unit D is XOR(B, F). In 1.x, D was erroneously ON only
  when B was ON and F was OFF, so the results differ.
- In `residue_substrate()`, the units C, D, and E have no inputs, and each is ON with
  probability 0.5. In 1.x, each of them kept its state. The cause and effect repertoires are
  the same, but more states of the network can occur.

(migrate-development-branch)=
## From the IIT 4.0 development branch

Before 2.0, IIT 4.0 was available only from the branch `feature/iit-4.0` of the
repository. Everything above applies to this branch as well, along with the following
additional name changes:

| Branch | 2.0 |
| --- | --- |
| `subsystem.cause_tpm`, `proper_cause_tpm` | `system.cause_marginal`, `proper_cause_marginal` |
| `subsystem.effect_tpm`, `proper_effect_tpm` | `system.effect_marginal`, `proper_effect_marginal` |
| `pyphi.config.IIT_VERSION` | `pyphi.config.iit_version` |
| `PhiStructure` | `pyphi.models.CauseEffectStructure` |
| `FlatCauseEffectStructure` | `pyphi.models.Distinctions` |
| `pyphi.new_big_phi` (`phi_structure`, `sia`) | `pyphi.formalism.iit4` (`ces`, `sia`) |
| `pyphi.new_big_phi.all_complexes(network, state)`, `irreducible_complexes`, `maximal_complex` | `substrate.all_sias(state)`, `substrate.irreducible_sias(state)`, `substrate.maximal_complex(state)` |
| `pyphi.compute.network.reachable_subsystems(network, indices, state)` | `pyphi.substrate.reachable_systems(substrate, state, subset=indices)` |
| `pyphi.relations.all_relations(distinctions)` | `pyphi.relations.concrete_relations(distinctions)` |
| `pyphi.visualize.plot_phi_structure(phi_structure)`, `highlight_phi_fold(phi_fold, phi_structure)` | `pyphi.visualize.plot_ces(ces)`, `highlight_phi_fold(phi_fold)` |
| `SystemPartition`, `GeneralKCut`, `GeneralSetPartition`, `CompleteGeneralKCut` in `pyphi.models.cuts` | `DirectedBipartition`, `EdgeCut`, `DirectedSetPartition`, `TotalCut` in `pyphi.models` |
| `pyphi.tpm.ExplicitTPM` | `pyphi.FactoredTPM` |
| `PyPhiFloat`, for which `==` compared within `PRECISION` | ordinary numbers. Use {mod}`pyphi.numerics` to compare them ({ref}`see above <comparing-phi>`) |
| `pyphi.parallel.MapReduce` | {func}`pyphi.parallel.map_reduce` |
| `pyphi.network_generator` | `pyphi.substrate_generator`. The gates `"or"`, `"and"`, `"parity"`, and their negations now ignore weight magnitudes. The old `"or"` and `"and"` are `"logical_or"` and `"logical_and"` |
| `pyphi.metrics` | `pyphi.measures` |
| `ria.purview_state`, `mice.purview_state` (the current state of the purview units) | `ria.current_state`, `mice.current_state`; the state a mechanism specifies is `mice.specified_state.state` |
| `state_specification.intrinsic_information` | `state_specification.intrinsic_specification`. `sia.intrinsic_information` is a different quantity, ii(s), and keeps its name |
| `subsystem.intrinsic_information(direction, mechanism, purview, ...)` | `system.intrinsic_specification(direction, mechanism, purview, ...)` |

The branch computed the $\varphi_s$ of the 2023 paper. Pass `formalism="IIT_4_0_2023"` to
get the same values.

| Development option | 2.0 option |
| --- | --- |
| `IIT_VERSION` | Select a preset with `formalism=` or `config.override`. The selected version is recorded in `iit_version`. |
| `REPERTOIRE_DISTANCE` | `mechanism_phi_measure` (mechanism level) and `system_phi_measure` (system level) |
| `REPERTOIRE_DISTANCE_SPECIFICATION` | `specification_measure` |
| `REPERTOIRE_DISTANCE_DIFFERENTIATION` | removed: intrinsic differentiation is the surprisal of the specified state and has no measure option |
| `CES_DISTANCE` | `ces_measure` |
| `ACTUAL_CAUSATION_MEASURE` | `actual_causation_measure` |
| `SYSTEM_PARTITION_TYPE` | `system_partition_scheme` |
| `SYSTEM_PARTITION_INCLUDE_COMPLETE` | `system_partition_include_total` |
| `DISTINCTION_PHI_NORMALIZATION` | `distinction_phi_normalization` |
| `RELATION_COMPUTATION` | `relation_computation` |
| `STATE_TIE_RESOLUTION`, `MIP_TIE_RESOLUTION`, `PURVIEW_TIE_RESOLUTION` | `purview_state_tie_resolution`, `mechanism_partition_tie_resolution`, `purview_tie_resolution` (plus the new `system_partition_tie_resolution`); see {doc}`/howto/tie-breaking` |
| `SHORTCIRCUIT_SIA` | `shortcircuit_partitions` |
| `PARALLEL`, `PARALLEL_WORKERS`, `PARALLEL_BACKEND` | `parallel`, `parallel_workers`, `parallel_backend` |
| `PARALLEL_PURVIEW_EVALUATION`, `PARALLEL_MECHANISM_PARTITION_EVALUATION` | `parallel_purview_evaluation`, `parallel_mechanism_partition_evaluation`. Each takes a mapping. |
| `PARALLEL_RELATION_EVALUATION` | removed: listing relations in parallel took longer |
| `RAY_CONFIG` | removed |
| `LABEL_SEPARATOR` | `label_separator`. By default, multi-character labels are separated by commas; `""` concatenates them, as before |
| `VALIDATE_JSON_VERSION` | removed |

The values of `SYSTEM_PARTITION_TYPE` have new names:

| Value on the branch | `system_partition_scheme` in 2.0 |
| --- | --- |
| `"SET_UNI/BI"` (the default) | `"DIRECTED_SET_PARTITION"` |
| `"DIRECTED_BI"`, `"DIRECTED_BI_CUT_ONE"` | `"DIRECTED_BIPARTITION"`, `"DIRECTED_BIPARTITION_CUT_ONE"` |
| `"TEMPORAL_DIRECTED_BI"`, `"TEMPORAL_DIRECTED_BI_CUT_ONE"` | the same two. The branch evaluated each partition twice |
| `"DIRECTED_BI_SIMPLE"` | `"DIRECTED_BIPARTITION_SEQUENTIAL"` |
| `"GENERAL"` | `"EDGE_CUT_ALL"` |
| `"GENERAL_BIDIRECTIONAL"` | `"EDGE_CUT_BIDIRECTIONAL"`. For four or more units, the branch cut some connections in only one direction; 2.0 cuts both |
