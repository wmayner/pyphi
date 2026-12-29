# Configuring PyPhi

`pyphi.config` holds all settings. The tools of this server take the important ones as
arguments. In Python, the defaults compute the current version of IIT exactly, on one core.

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

There are three groups:

- **`formalism`**: what is computed. These settings change results.
- **`numerics`**: `precision`, the number of decimal places at which two values of φ count as
  equal. It matters for ties.
- **`infrastructure`**: how it is computed and shown, such as cores, caches and output. These
  settings don't change results.

You can leave the group out, except for two names that exist both for IIT and for actual
causation: `version` and `mechanism_partition_scheme`. Write
`pyphi.config.mechanism_partition_scheme = ...` for these. The groups themselves are
read-only, so `pyphi.config.precision = 6` is an error.

## Settings that people change

| Setting | What it does |
| --- | --- |
| `progress_bars` | Shows progress bars (on by default). |
| `parallel`, `parallel_workers` | Uses several cores (`get_iit_reference("parallelization")`). |
| `precision` | Decimal places for comparisons: 13 by default, 6 in the preset for IIT 3.0. |
| `disk_cache_results` | Keeps finished results on disk (`get_iit_reference("performance")`). |
| `maximum_cache_memory_percentage`, `maximum_cache_memory_bytes` | Limits the memory at which the caches stop growing. |
| `repr_verbosity` | Prints shorter or longer results, from 0 to 4. |
| `mip_search` | `"UPPER_BOUND"` searches large systems faster, but can miss the minimum partition. |
| `shortcircuit_partitions` | If `False`, the search for the minimum partition goes on when φ is already known to be 0. Use it to get margins in that case too, and for systems the partition with the lowest value. |

The end of this topic lists every setting with its default, in the form of a settings file. To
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

Don't set `version` alone. The measures wouldn't match it, so PyPhi raises an error.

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
infrastructure:
  progress_bars: false
numerics:
  precision: 10
```

Check for such a file if results differ from what you expect.

## Settings of a result

An analysis records its settings. `analysis.config.diff(pyphi.config.snapshot())` shows how they
differ from the current ones, and `with pyphi.config.override(analysis.config):` uses them
again. For a complex, they are in `complex.sia.config`.
