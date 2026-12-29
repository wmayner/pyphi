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

Every option of `pyphi.config`, with its default and what it does. The options in the first
three sections can change results. Those in the other sections control how PyPhi runs and what
it prints. To learn how to set options, and which ones people change most often, see
{doc}`../howto/configure`.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/option_reference.py
```

## IIT

These options choose the version of the theory, its measures and partitions, and how ties
are resolved. Each version needs its own values for several of them, so change the version
with a preset, which sets them together ({doc}`../howto/earlier-versions`).

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    "iit_version",
    "mechanism_phi_measure",
    "system_phi_measure",
    "specification_measure",
    "ces_measure",
    "mechanism_partition_scheme",
    "system_partition_scheme",
    "system_partition_include_total",
    "mip_search",
    "distinction_phi_normalization",
    "background_conditioning",
    "relation_computation",
    "assume_partitions_cannot_create_new_concepts",
    "shortcircuit_partitions",
    "shortcircuit_distinctions",
    "single_micro_units_with_selfloops_have_phi",
    "purview_state_tie_resolution",
    "mechanism_partition_tie_resolution",
    "purview_tie_resolution",
    "system_partition_tie_resolution",
)
```

## Actual causation

The defaults are the definitions of Albantakis et al. (2019). These options do not affect
φ or Φ.

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    "actual_causation_measure",
    "actual_causation_partition_scheme",
    "actual_causation_partitioned_repertoire_scheme",
)
```

## Precision

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options("precision")
```

## Parallel computation

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
    "parallel",
    "parallel_workers",
    "parallel_backend",
    "parallel_complex_evaluation",
    "parallel_system_partition_evaluation",
    "parallel_distinction_evaluation",
    "parallel_purview_evaluation",
    "parallel_mechanism_partition_evaluation",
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
    "maximum_cache_memory_percentage",
    "maximum_cache_memory_bytes",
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

These decide which problems raise an error. With `allow_greedy_composition`, PyPhi accepts an
approximate result where it would otherwise stop, and the result says so.

```{code-cell} python
---
mystnb:
  markdown_format: myst
tags: [remove-input, options]
---
options(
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
