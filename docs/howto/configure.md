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
IIT exactly, on one core. These are the most commonly changed settings:

| To… | Change |
| --- | --- |
| hide the progress bars | `progress_bars = False` |
| use several cores | `parallel = True`, `parallel_workers` ({doc}`parallel`) |
| compute an earlier version of IIT | the `formalism` argument ({ref}`below <configure-version>`) |
| print shorter or longer results | `repr_verbosity`, from 0 to 4; `repr_max_table_rows` |
| keep results on disk and reuse them | `disk_cache_results = True` ({doc}`cache`) |
| limit the memory for caches | `maximum_cache_memory_percentage` ({doc}`cache`) |
| search large systems faster, without an exactness guarantee | `mip_search = "UPPER_BOUND"` ({doc}`large-systems`) |

{doc}`/reference/configuration` describes every setting.

## Read and change a setting

```{code-cell} python
import pyphi

pyphi.config.progress_bars
```

```{code-cell} python
pyphi.config.progress_bars = False
```

The change applies to everything that follows. If a setting name is misspelled or a value is
incompatible with other settings, PyPhi raises an error and leaves the configuration unchanged.

## Change a setting for one calculation

`override` restores the previous value at the end of the block, even after an error:

```{code-cell} python
with pyphi.config.override(repr_verbosity=1):
    print(pyphi.examples.iit4_2023_fig1a_substrate())

pyphi.config.repr_verbosity
```

## Keep settings for a project

Place a file named `pyphi_config.yml` in the working directory where you start Python. PyPhi
loads it on import. List only the settings you want to change:

```yaml
progress_bars: false
parallel_workers: 8
precision: 10
```

To load a configuration file from another location, call `pyphi.config.load_yaml(path)`.

## Settings that change results

Some settings determine what is computed: the version of IIT, its measures, its partitions, and
its tie-breaking rules. `precision` also belongs to this group: it sets the number of decimal
places at which two values of $\varphi$ are treated as equal, which affects
{doc}`ties <tie-breaking>`.

The remaining settings control how the computation is executed and displayed, such as worker
cores, caches, and output formatting. {doc}`/reference/configuration` lists the two categories
separately.

(configure-version)=
## Choose a version of IIT

Pass the version name to {func}`pyphi.analyze`:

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

The presets are `pyphi.iit4_2026` (the default), `pyphi.iit4_2023`, and `pyphi.iit3`.
{doc}`earlier-versions` explains what they compute.

To apply a version for the remainder of the session (or until you select another), use `update`:

```python
pyphi.config.update(pyphi.iit4_2023)
```

### Change one setting of a version

A preset includes every setting that affects results and overrides any preceding arguments, so
specify your changes after it:

```{code-cell} python
with pyphi.config.override(pyphi.iit4_2023, mechanism_partition_tie_resolution="PHI"):
    changed = pyphi.analyze(substrate, state)
```

The presets also set `precision` to 6 for IIT 3.0 and to 13 for the IIT 4.0 presets.

The `formalism` argument also applies the complete preset and would overwrite your change.
Because the resulting calculation no longer matches the published version, document any
modified settings when reporting it.

## See which settings a result used

An analysis records its settings in `config`. (For a complex, they are in `sia.config`.) `diff`
shows how they differ from those of another analysis or from the current configuration:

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
to all threads. PyPhi's own worker processes and threads inherit the settings active when they
were started, as do `asyncio` tasks created inside the block.

In a generator function, end the block before each `yield`; otherwise, the overridden settings
also apply to the code consuming the generator.
:::

## Where to go next

- {doc}`/reference/configuration` for all settings, with their defaults.
- {doc}`earlier-versions` to reproduce published values.
- {doc}`extend` to add a custom measure, partition scheme, or tie-breaking rule.
