# Configuring PyPhi

`pyphi.config` holds all settings. The defaults compute the current version of IIT exactly, on one
core.

## Read and change settings

```python
pyphi.config.progress_bars                       # read
pyphi.config.progress_bars = False               # change it for everything that follows

with pyphi.config.override(precision=10):        # change it for one block only
    analysis = pyphi.analyze(substrate, state)
```

Prefer `override`: it restores the old values at the end of the block, even after an error. A
wrong name, or a value that doesn't fit the other settings, raises a `ConfigurationError`, and
nothing changes.

Some settings change results: the version of IIT, its measures, partitions and rules for ties,
and `precision`, the number of decimal places at which two values of φ count as equal. The
others decide how PyPhi computes and what it shows, such as cores, caches and output.

## Settings that people change

| Setting | What it does |
| --- | --- |
| `progress_bars` | Shows progress bars (on by default). |
| `parallel`, `parallel_workers` | Uses several cores (`references/parallelization.md`). |
| `precision` | Decimal places for comparisons: 13 by default, 6 in the preset for IIT 3.0. |
| `disk_cache_results` | Keeps finished results on disk (`references/performance.md`). |
| `maximum_cache_memory_percentage`, `maximum_cache_memory_bytes` | Limits the memory at which the caches stop growing. |
| `repr_verbosity` | Prints shorter or longer results, from 0 to 4. |
| `mip_search` | `"UPPER_BOUND"` searches large systems faster, but can miss the minimum partition. |
| `shortcircuit_partitions` | If `False`, the search for the minimum partition goes on when φ is already known to be 0. Use it to get margins in that case too, and for systems the partition with the lowest value. |

The end of this file lists every setting with its default, in the form of a settings file. To
see what one does, read
<https://pyphi.readthedocs.io/en/latest/reference/configuration.html>.

## Earlier versions of IIT

Use these only to reproduce published values. A value of φₛ or Φ can be compared only with
values from the same version.

| | IIT 3.0 | IIT 4.0 (2023) | IIT 4.0 (2026), the default |
| --- | --- | --- | --- |
| `formalism=` | `"IIT_3_0"` | `"IIT_4_0_2023"` | `"IIT_4_0_2026"` |
| Preset | `pyphi.iit3` | `pyphi.iit4_2023` | `pyphi.iit4_2026` |
| `analysis.phi` | Φ of IIT 3.0: how much the minimum partition changes the set of concepts | φₛ = min(φ_c, φ_e) | φₛ = min(φ_c, φ_e, ii(s)) |
| `analysis.big_phi` | An error | Φ, the sum of φ over distinctions and relations | As in 2023 |
| Paper | Oizumi, Albantakis & Tononi 2014 | Albantakis et al. 2023 | Mayner, Marshall & Tononi 2026 |

- **Between the two versions of IIT 4.0**, only φₛ changed. It is never larger now than in
  2023, and it is 0 for deterministic systems, which could have a positive φₛ in 2023. Φ is the
  same unless specified states of the system are tied.
- **IIT 3.0** has *concepts* instead of distinctions (`analysis.distinctions`), and no
  relations. It measures differences with the earth mover's distance and needs the `emd` extra.
  Units outside the system keep their current state for causes too, as in PyPhi 1.x. For this
  reason, a state can be unreachable under IIT 3.0 that is reachable under IIT 4.0.

Choose a version for one call, or for several with a preset, which contains all settings of the
version:

```python
analysis = pyphi.analyze(substrate, state, formalism="IIT_4_0_2023")

with pyphi.config.override(pyphi.iit4_2023):
    complexes = substrate.complexes(state)
```

Don't set `iit_version` alone. The measures wouldn't match it, so PyPhi raises an error. To use a
version for everything that follows, write `pyphi.config.update(pyphi.iit4_2023)`.

To change one setting of a version, write it after the preset. `formalism=` always applies the
complete preset, so it would undo the change. The result is then no longer the published
version. Say so when you report it.

```python
with pyphi.config.override(pyphi.iit4_2023, mechanism_partition_tie_resolution="PHI"):
    analysis = pyphi.analyze(substrate, state)
```

## Settings of a project

If the folder in which Python starts contains a file `pyphi_config.yml`, PyPhi reads it when it
is imported. The file needs only the settings that differ from the defaults:

```yaml
progress_bars: false
precision: 10
```

Check for such a file if results differ from what you expect.

## Settings of a result

An analysis records its settings. `analysis.config.diff(pyphi.config.snapshot())` shows how they
differ from the current ones, and `with pyphi.config.override(analysis.config):` uses them
again. For a complex, they are in `complex.sia.config`.

## All settings with their defaults

```yaml
iit_version: IIT_4_0_2026
mechanism_phi_measure: GENERALIZED_INTRINSIC_DIFFERENCE
system_phi_measure: INTRINSIC_INFORMATION
specification_measure: GENERALIZED_INTRINSIC_DIFFERENCE
ces_measure: SUM_SMALL_PHI
mechanism_partition_scheme: JOINT_PARTITION_ALL
system_partition_scheme: DIRECTED_SET_PARTITION
system_partition_include_total: false
mip_search: EXACT
distinction_phi_normalization: NUM_CONNECTIONS_CUT
background_conditioning: CAUSAL_MARGINALIZATION
relation_computation: ANALYTICAL
assume_partitions_cannot_create_new_concepts: false
shortcircuit_partitions: true
shortcircuit_distinctions: true
single_micro_units_with_selfloops_have_phi: true
purview_state_tie_resolution: PHI
mechanism_partition_tie_resolution:
- NORMALIZED_PHI
- NEGATIVE_PHI
purview_tie_resolution: PHI
system_partition_tie_resolution:
- NORMALIZED_PHI
- SIGNED_NORMALIZED_PHI
- NEGATIVE_PHI
- PARTITION_LEX
actual_causation_measure: PMI
actual_causation_partition_scheme: JOINT_PARTITION_ALL
actual_causation_partitioned_repertoire_scheme: PRODUCT
precision: 13
parallel: false
parallel_complex_evaluation:
  parallel: true
  sequential_threshold: 32
  chunksize: 64
  progress: true
parallel_system_partition_evaluation:
  parallel: true
  sequential_threshold: 64
  chunksize: 4096
  progress: false
parallel_distinction_evaluation:
  parallel: true
  sequential_threshold: 16
  chunksize: 16
  progress: true
parallel_purview_evaluation:
  parallel: true
  sequential_threshold: 256
  chunksize: 4096
  progress: true
parallel_mechanism_partition_evaluation:
  parallel: false
  sequential_threshold: 8192
  chunksize: 4096
  progress: true
parallel_macro_system_evaluation:
  parallel: true
  sequential_threshold: 16
  chunksize: 16
  progress: true
parallel_workers: -1
parallel_backend: local
maximum_cache_memory_percentage: 50
maximum_cache_memory_bytes: null
disk_cache_results: false
progress_bars: true
repr_verbosity: 2
repr_max_table_rows: 50
print_fractions: true
label_separator: null
welcome_off: false
agent_note_off: false
validate_system_states: true
validate_conditional_independence: true
validate_connectivity: true
allow_greedy_composition: false
validate_phi_bounds: false
validate_config: true
```
