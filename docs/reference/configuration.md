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

# Configuration options

Every option of `pyphi.config`, with its default and what it does. To learn how to set
options, and which ones people change most often, see {doc}`../howto/configure`.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/option_reference.py
```

## IIT

Group: `pyphi.config.formalism.iit`, {class}`~pyphi.conf.formalism.IITConfig`

These options choose the version of the theory, its measures and partitions, and how ties
are resolved. Each version needs its own values for several of them, so change the version
with a preset, which sets them together ({doc}`../howto/earlier-versions`).

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(IITConfig)
```

## Actual causation

Group: `pyphi.config.formalism.actual_causation`,
{class}`~pyphi.conf.formalism.ActualCausationConfig`

The defaults are the definitions of Albantakis et al. (2019). These options do not affect
φ or Φ.

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(ActualCausationConfig)
```

## Precision

Group: `pyphi.config.numerics`, {class}`~pyphi.conf.numerics.NumericsConfig`

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(NumericsConfig)
```

## Parallel computation

This group and the ones below are in `pyphi.config.infrastructure`,
{class}`~pyphi.conf.infrastructure.InfrastructureConfig`. They control how PyPhi runs and
what it prints, not the values that it computes.

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    InfrastructureConfig,
    "parallel",
    "parallel_workers",
    "parallel_backend",
    "parallel_complex_evaluation",
    "parallel_partition_evaluation",
    "parallel_distinction_evaluation",
    "parallel_purview_evaluation",
    "parallel_mechanism_partition_evaluation",
    "parallel_relation_evaluation",
    "parallel_macro_system_evaluation",
)
```

## Memory and caches

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    InfrastructureConfig,
    "memory_ceiling_percentage",
    "memory_ceiling_bytes",
    "cache_repertoires",
    "cache_potential_purviews",
    "cache_macro_construction",
    "clear_system_caches_after_computing_sia",
    "disk_cache_results",
)
```

## Printed output

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    InfrastructureConfig,
    "progress_bars",
    "repr_verbosity",
    "repr_max_table_rows",
    "print_fractions",
    "label_separator",
    "welcome_off",
    "agent_note_off",
)
```

## Checks

These decide which problems raise an error. `allow_greedy_composition` is the one option in
this part of the configuration that can change a result: it accepts an approximate one
where PyPhi would otherwise stop.

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    InfrastructureConfig,
    "validate_config",
    "validate_system_states",
    "validate_connectivity",
    "validate_conditional_independence",
    "allow_greedy_composition",
    "validate_phi_bounds",
)
```

```{code-cell} python
:tags: [remove-cell]

check_complete()
```
