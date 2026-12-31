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

Every option of `pyphi.config`, with its default value and effect. The options in the first
three sections can change analysis results; those in the remaining sections control
execution, caching, printed output, and validation. For instructions on setting options and
a summary of the most frequently adjusted ones, see {doc}`../howto/configure`.

```{code-cell} python
:tags: [remove-cell]

%run ../_ext/option_reference.py
```

## IIT

These options select the version of IIT, its measures and partition schemes, and
tie-resolution rules. Because each version requires coordinated values across several
options, change the version with a preset rather than individually
({doc}`../howto/earlier-versions`).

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

These options control validation checks and error handling. With
`allow_greedy_composition`, PyPhi accepts an approximate result where heuristic fallback is
permitted instead of raising an error, and marks the result accordingly.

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
