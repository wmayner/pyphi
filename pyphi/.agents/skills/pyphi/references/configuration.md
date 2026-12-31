# Configuring PyPhi

`pyphi.config` holds all settings. The defaults compute the current version of IIT exactly on a
single core.

## Reading and modifying settings

```python
pyphi.config.progress_bars                       # read
pyphi.config.progress_bars = False               # change it for everything that follows

with pyphi.config.override(precision=10):        # change it for one block only
    analysis = pyphi.analyze(substrate, state)
```

Prefer `override`: it restores the previous values at the end of the block, even if an error is
raised. An unknown option name or a value incompatible with other settings raises a
`ConfigurationError` and leaves the configuration unchanged.

Some settings affect numerical results: the IIT version, its measures, partition schemes,
tie-resolution rules, and `precision` (the number of decimal places at which two values of φ are
treated as equal). The remaining settings control execution and display, such as worker cores,
caches, and output formatting.

## Commonly adjusted settings

| Setting | What it does |
| --- | --- |
| `progress_bars` | Displays progress bars (enabled by default). |
| `parallel`, `parallel_workers` | Enables multiprocessing across multiple cores (`references/parallelization.md`). |
| `precision` | Decimal places used for equality comparisons: 13 by default, 6 in the IIT 3.0 preset. |
| `disk_cache_results` | Persists completed results to disk (`references/performance.md`). |
| `maximum_cache_memory_percentage`, `maximum_cache_memory_bytes` | Caps the memory usage at which caches stop growing. |
| `repr_verbosity` | Controls output verbosity, from 0 (brief) to 4 (detailed). |
| `mip_search` | `"UPPER_BOUND"` accelerates partition search on large systems, but may miss the true minimum partition. |
| `shortcircuit_partitions` | If `False`, partition search continues even after φ is known to be 0. Enable this to obtain margins in zero-φ cases and, for systems, the lowest-scoring partition. |

The end of this file lists every setting with its default value in valid YAML format. For
descriptions of individual settings, see
<https://pyphi.readthedocs.io/en/latest/reference/configuration.html>.

## Earlier versions of IIT

Use earlier formalisms only to reproduce published values. Values of φₛ or Φ are comparable only
within the same version.

| | IIT 3.0 | IIT 4.0 (2023) | IIT 4.0 (2026), default |
| --- | --- | --- | --- |
| `formalism=` | `"IIT_3_0"` | `"IIT_4_0_2023"` | `"IIT_4_0_2026"` |
| Preset | `pyphi.iit3` | `pyphi.iit4_2023` | `pyphi.iit4_2026` |
| `analysis.phi` | Φ of IIT 3.0: how much the minimum partition changes the set of concepts | φₛ = min(φ_c, φ_e) | φₛ = min(φ_c, φ_e, ii(s)) |
| `analysis.big_phi` | Raises an error | Φ, the sum of φ over distinctions and relations | Same as 2023 |
| Paper | Oizumi, Albantakis & Tononi 2014 | Albantakis et al. 2023 | Mayner, Marshall & Tononi 2026 |

- **Between the two versions of IIT 4.0**, only φₛ changed: it is never larger in 2026 than in
  2023, and it is 0 for deterministic systems (which can have positive φₛ in 2023). Φ is identical
  unless the system's specified states tie.
- **IIT 3.0** defines *concepts* instead of distinctions (`analysis.distinctions`) and has no
  relations. It measures differences with the earth mover's distance and requires the `emd` extra.
  Background units remain fixed in their current state for causes as well as effects, matching
  PyPhi 1.x; consequently, a state that is reachable under IIT 4.0 may be unreachable under
  IIT 3.0.

Select a version for a single call using `formalism=`, or for multiple calls using a preset
containing all settings for that version:

```python
analysis = pyphi.analyze(substrate, state, formalism="IIT_4_0_2023")

with pyphi.config.override(pyphi.iit4_2023):
    complexes = substrate.complexes(state)
```

Do not set `iit_version` alone: the remaining measures will not match it, and PyPhi raises an
error. To switch versions for all subsequent calls, call `pyphi.config.update(pyphi.iit4_2023)`.

To override a single setting on top of a version preset, pass it after the preset. Because
`formalism=` always applies the complete preset, passing it would overwrite the custom setting.
Any modified preset no longer matches the published formalism; note this when reporting results.

```python
with pyphi.config.override(pyphi.iit4_2023, mechanism_partition_tie_resolution="PHI"):
    analysis = pyphi.analyze(substrate, state)
```

## Project-level configuration

If the working directory from which Python starts contains a `pyphi_config.yml` file, PyPhi loads
it on import. The file need only list settings that differ from the defaults:

```yaml
progress_bars: false
precision: 10
```

Check for a local `pyphi_config.yml` if results differ from expectations.

## Configuration of a result

Every analysis records the settings used to produce it.
`analysis.config.diff(pyphi.config.snapshot())` shows how those settings differ from the current
configuration, and `with pyphi.config.override(analysis.config):` restores them. For a complex,
the settings are stored in `complex.sia.config`.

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
