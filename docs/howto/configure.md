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

PyPhi's behavior is controlled by a single configuration object,
`pyphi.config`. This page shows how to read options, change them (globally
or temporarily), and load a configuration file.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## The three layers

Configuration is split into three namespaces, grouped by what the options
affect:

- **`formalism`** — the theory itself: the distance measures, partition
  schemes, and tie-resolution rules that define what is computed.
- **`infrastructure`** — how the computation is carried out: parallelization,
  caching, progress bars, and output verbosity. Changing this layer never
  changes a result, only how fast you get it and what you see.
- **`numerics`** — floating-point behavior, principally `precision`, the
  number of decimal places used when comparing $\varphi$ values.

The `formalism` layer has sub-namespaces of its own: `formalism.iit` for
integrated-information options and `formalism.actual_causation` for actual
causation.

## Reading options

Every option can be read through its full layered path:

```{code-cell} python
pyphi.config.numerics.precision
```

```{code-cell} python
pyphi.config.formalism.iit.relation_computation
```

```{code-cell} python
pyphi.config.infrastructure.parallel
```

For convenience, a read on `config` directly is routed to whichever layer
owns the option, so the layer name is optional:

```{code-cell} python
pyphi.config.precision
```

## Setting options

Writes use the flat form. The write is routed to the correct layer
automatically:

```{code-cell} python
pyphi.config.precision = 6
pyphi.config.numerics.precision  # the write was routed to the numerics layer
```

```{code-cell} python
# restore the default
pyphi.config.precision = 13
pyphi.config.precision
```

A change made this way is global and persists until you change it again.
Use `precision` to trade speed for accuracy: lower precision makes $\varphi$
comparisons coarser and computations faster; higher precision is stricter.

Each write is checked against the other options. A combination that matches
no version of IIT, such as a version with measures it does not define, raises
a `ConfigurationError` and leaves the configuration as it was. Options that
must agree are changed together, in one `override` call (below) or with a
preset (see {doc}`earlier-versions`). The layer objects are read-only, so
write `pyphi.config.precision = 6` rather than
`pyphi.config.numerics.precision = 6`.

## Temporary changes with `override`

To change one or more options for the duration of a block and have them
automatically restored afterward, use `config.override` as a context
manager:

```{code-cell} python
with pyphi.config.override(precision=10):
    print("inside: ", pyphi.config.precision)

print("outside:", pyphi.config.precision)
```

This is the safest way to run a computation under non-default settings: the
previous configuration is restored even if the block raises. It nests, and
it accepts any number of options at once.

```{note}
An override belongs to the execution context that opened it, not to the whole
process. A thread that you start yourself, with `threading.Thread` or a
`ThreadPoolExecutor`, does not see it, whether the thread started before the
block or inside it; it reads the configuration that plain assignments have
set. So two threads can each compute under their own `override` at the same
time without affecting one another, and a thread that should use an override
has to open it itself. An `asyncio` task created inside the block, and a call
made with `asyncio.to_thread`, do see it, because `asyncio` copies the current
context. A plain assignment such as `pyphi.config.precision = 6` is different:
it changes the defaults that every thread reads. PyPhi's own parallel backends
pass the active configuration, overrides included, to their workers.
```

## Presets

The default `formalism` settings compute IIT. Earlier versions of the theory,
which are needed to reproduce some published results, are each defined by a
complete set of `formalism` settings, packaged as a preset.
{doc}`earlier-versions` describes them and how to apply one. A preset sets
every `formalism` option except `relation_computation`, which chooses how
relations are computed but not their values, so your choice of it survives a
preset or a `formalism=` argument. The presets are read-only; to adjust one,
apply a copy, such as `pyphi.config.override(**{**pyphi.iit3, "precision": 8})`.

### Combining a preset with other settings

The `formalism=` argument of {func}`pyphi.analyze` applies the whole preset for
the duration of the call. That replaces every `formalism` setting an enclosing
`override` made, apart from `relation_computation`, and not only the version
and the measures. In the block below, the override of `background_conditioning`
has no effect on the call, which computes with the preset's value:

```{code-cell} python
fig1a = pyphi.examples.iit4_2023_fig1a_substrate()
arguments = dict(subset=(0, 1), compute="sia")

with pyphi.config.override(background_conditioning="CONDITION_CURRENT_STATE"):
    replaced = pyphi.analyze(fig1a, (0, 1, 0), formalism="IIT_4_0_2023", **arguments)

round(float(replaced.phi), 4), replaced.config.formalism.iit.background_conditioning
```

The same holds for `shortcircuit_sia`, `mip_search`, and the tie-resolution
options. Settings outside the `formalism` group, such as `parallel` and
`progress_bars`, are kept, as is `precision` except under `"IIT_3_0"`, whose
preset sets it to 6.

To compute under a version with one of its settings changed, leave `formalism`
unset and apply the preset and the change in a single `override`, with the
change written after the preset:

```{code-cell} python
with pyphi.config.override(
    **pyphi.iit4_2023, background_conditioning="CONDITION_CURRENT_STATE"
):
    combined = pyphi.analyze(fig1a, (0, 1, 0), **arguments)

round(float(combined.phi), 4), combined.config.formalism.iit.background_conditioning
```

The order matters. `override` applies its settings in the order they are
written, so a change written before `**pyphi.iit4_2023` is replaced by the
preset, without an error. A second `override` nested inside the preset's block
works as well. A result computed this way is no longer the published version
that the preset describes, so report the changed setting along with the version.

### Inspect the settings a call actually used

`System.sia()`, `System.ces()`, `System.distinctions()` and
`System.all_distinctions()` also accept `formalism=`. An explicit
`background_conditioning` on the system takes precedence over the
selected preset. Under IIT 4.0, passing `system_measure=` to `System.sia()`
selects the corresponding version for this call.
`GENERALIZED_INTRINSIC_DIFFERENCE` selects the 2023 definition and
`INTRINSIC_INFORMATION` selects the 2026 definition. Other settings,
including an explicit partition scheme, stay in effect.

```{code-cell} python
system = pyphi.System(fig1a, (0, 1, 1), subset=(0, 1))
sia = system.sia(system_measure="GENERALIZED_INTRINSIC_DIFFERENCE")
print(sia.config.formalism.iit.version, sia.config.formalism.iit.system_phi_measure)

with pyphi.config.override(sia.config):
    assert system.sia() == sia
```

A snapshot records configuration options. Keep any explicit partition
list, direction selection or supplied state separately to repeat a
restricted search. See {doc}`save-load` for reusing results.

## Loading a configuration file

If a file named `pyphi_config.yml` exists in the directory where you start
Python, PyPhi reads it automatically at import time. It uses the nested
format, with one top-level key per layer:

```yaml
formalism:
  iit: {}
infrastructure:
  parallel: false
  progress_bars: true
numerics:
  precision: 13
```

The file is only consulted from the working directory at import time. If you
change directories before importing PyPhi, or run from a directory without
the file, the built-in defaults apply. To load a YAML file explicitly after
import, call `pyphi.config.load_yaml(path)`; to change individual options at
runtime, use the assignment and `override` forms shown above.

The `formalism` layer takes its settings as a complete set. To reproduce an
earlier version of IIT from a configuration file, write out every field its
preset sets; see {doc}`earlier-versions`.

## A few options worth knowing

| Option | Layer | Effect |
| --- | --- | --- |
| `precision` | numerics | Decimal places used to compare $\varphi$ values. |
| `mip_search` | formalism.iit | `"EXACT"` (default) or `"UPPER_BOUND"` for large IIT 4.0 systems ({doc}`large-systems`). |
| `parallel` | infrastructure | Global switch for parallel computation. |
| `cache_repertoires` | infrastructure | Cache repertoire computations. |
| `progress_bars` | infrastructure | Show progress bars during long computations. |
| `repr_verbosity` | infrastructure | Detail level of `repr()` output for result objects. |
| `repr_max_table_rows` | infrastructure | Row cap for large distinction/result tables in cards (`50` by default; `None` for all rows). |

For every option with its layer, default, and meaning, see the
{doc}`configuration reference </reference/configuration>`.
