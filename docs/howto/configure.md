---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Configure PyPhi

`pyphi.config` holds all settings. With the defaults, PyPhi computes the current version of
IIT exactly, on one core. These are the settings that people change most:

| To… | Change |
| --- | --- |
| hide the progress bars | `progress_bars = False` |
| use several cores | `parallel = True`, `parallel_workers` ({doc}`parallel`) |
| compute an earlier version of IIT | the `formalism` argument ({ref}`below <configure-version>`) |
| print shorter or longer results | `repr_verbosity`, from 0 to 4; `repr_max_table_rows` |
| keep results on disk and reuse them | `disk_cache_results = True` ({doc}`cache`) |
| limit the memory for caches | `maximum_cache_memory_percentage` ({doc}`cache`) |
| search large systems faster, without a guarantee | `mip_search = "UPPER_BOUND"` ({doc}`large-systems`) |

{doc}`/reference/configuration` describes every setting.

## Read and change a setting

```{code-cell} python
import pyphi

pyphi.config.progress_bars
```

```{code-cell} python
pyphi.config.progress_bars = False
```

The change applies to everything that follows. If a name is misspelled or a value doesn't fit
the other settings, you get an error, and nothing changes.

## Change a setting for one calculation

`override` restores the previous value at the end of the block, even after an error:

```{code-cell} python
with pyphi.config.override(repr_verbosity=1):
    print(pyphi.examples.iit4_2023_fig1a_substrate())

pyphi.config.repr_verbosity
```

## Keep settings for a project

Put a file with the name `pyphi_config.yml` in the folder where you start Python. PyPhi reads
it when it is imported. List only what you want to change, under the group that the setting
belongs to:

```yaml
infrastructure:
  progress_bars: false
  parallel_workers: 8
numerics:
  precision: 10
```

There are three groups. They tell you what a setting can affect:

`formalism`
: What is computed: the version of IIT, its measures, its partitions and its rules for ties.
  **These settings change results.**

`numerics`
: `precision`, the number of decimal places at which two values of $\varphi$ count as equal.
  This matters for {doc}`ties <tie-breaking>`.

`infrastructure`
: How it is computed and shown: cores, caches, checks and output.

To read a file from somewhere else, call `pyphi.config.load_yaml(path)`.

(configure-version)=
## Choose a version of IIT

Give the name of the version to {func}`pyphi.analyze`:

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

earlier = pyphi.analyze(substrate, state, formalism="IIT_4_0_2023")
print(earlier.formalism, round(earlier.phi, 4))
```

For several calculations, use a preset, which contains all the settings of a version:

```{code-cell} python
with pyphi.config.override(pyphi.iit4_2023):
    complexes = substrate.complexes(state)
```

The presets are `pyphi.iit4_2026` (the default), `pyphi.iit4_2023` and `pyphi.iit3`.
{doc}`earlier-versions` explains what they compute.

To use a version until you choose another one, or until Python ends, assign the values of its
preset:

```python
for name, value in pyphi.iit4_2023.items():
    setattr(pyphi.config, name, value)
```

### Change one setting of a version

A preset has every setting that affects results, and replaces what comes before it. So write your
change after it:

```{code-cell} python
with pyphi.config.override(pyphi.iit4_2023, mechanism_partition_tie_resolution="PHI"):
    changed = pyphi.analyze(substrate, state)
```

The presets also set `precision`: to 6 for IIT 3.0, and to 13 for the others. To change that, leave
out the asterisks: `pyphi.config.override(pyphi.iit3, precision=8)`.

The `formalism` argument also applies the complete preset, so it would undo the change. The
result is no longer the version that was published. If you report it, say what you changed.

## See which settings a result used

An analysis records its settings in `config`. (For a complex, they are in `sia.config`.) `diff`
shows how they differ from those of another analysis, or from the current ones:

```{code-cell} python
earlier.config.diff(pyphi.config.snapshot())
```

To compute something else with the same settings, use them in an override:

```{code-cell} python
with pyphi.config.override(earlier.config):
    again = pyphi.analyze(substrate, state)

again.phi == earlier.phi
```

:::{dropdown} Settings and threads
An override applies only to the thread that opened it. If you start threads yourself, open the
override inside each of them. A plain assignment, such as `pyphi.config.precision = 10`, applies
to all threads. PyPhi's own worker processes and threads get the settings of the call that
started them, and so do `asyncio` tasks that you create inside the block.

In a generator function, end the block before each `yield`. Otherwise the settings also apply to
the code that uses the generator.
:::

## Where to go next

- {doc}`/reference/configuration` for all settings, with their defaults.
- {doc}`earlier-versions` to reproduce published values.
- {doc}`extend` to add a measure, a partition scheme or a tie rule of your own.
