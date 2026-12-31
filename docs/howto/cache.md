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

# Reuse results and limit memory

While PyPhi runs, it keeps intermediate results in memory so that nothing is computed twice.
No configuration is needed for this. This page covers two optional settings: saving completed
results to disk and limiting the memory PyPhi uses.

```{code-cell} python
import pandas as pd
import pyphi

pyphi.config.progress_bars = False
```

## Keep finished results on disk

```python
pyphi.config.disk_cache_results = True
```

PyPhi then saves every $\varphi_s$ analysis and every cause-effect structure in a
`__pyphi_cache__` folder inside the current working directory. If you request the same
analysis again, even in a new session, PyPhi loads it from disk. You can stop and restart a
long {doc}`sweep <sweep>` without recomputing completed rows.

A cached result is reused only if the system, its state, the settings, and the PyPhi version
are all identical. To clear the saved results, delete the folder.

If a result depends on {doc}`a custom function <extend>`, such as a measure or a tie-breaking
rule, PyPhi cannot detect whether the function has changed. It issues a warning and skips
caching the result unless you assign the function a version string. Update the version string
whenever you modify the function:

```python
my_measure.__pyphi_cache_id__ = "version 1"
```

This works for {func}`pyphi.analyze` and {func}`pyphi.sweep`. It has no effect on
{meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>` or when computing only
distinctions. If you are developing PyPhi itself, nothing is cached while your copy of the
code has uncommitted changes.

The folder is only a cache. To keep a result permanently, {doc}`save it <save-load>`.

## Limit the memory

When PyPhi uses half of the available memory, its caches stop growing. In a container, a cluster
job, or a Dask worker, the available memory is what the container, job, or worker is permitted to
use. To leave more memory for other processes, lower the percentage or specify a byte limit per
process:

```{code-cell} python
pyphi.config.maximum_cache_memory_percentage = 25
pyphi.config.maximum_cache_memory_bytes = 8 * 1024**3
```

```{code-cell} python
:tags: [remove-cell]

pyphi.config.maximum_cache_memory_percentage = 50
pyphi.config.maximum_cache_memory_bytes = None
```

This limits only the caches, not the calculation itself, so PyPhi can still exceed the limit.
If it runs out of memory:

- **Use fewer worker processes** (`pyphi.config.parallel_workers`). Each process maintains its
  own caches.
- **Give each unit its own table.** If each unit has only a few inputs, tables over those
  inputs are much smaller than a single table over all units ({doc}`large-systems`).
- **Clear a system's caches** with `system.clear_caches()` when you are finished with it, if
  you create and retain many {class}`~pyphi.system.System` objects. {func}`pyphi.analyze` and
  {func}`pyphi.sweep` do this automatically.

## See what the caches contain

`hits` counts reused results, and `misses` counts results that had to be computed:

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
pyphi.analyze(substrate, (0, 1, 1))

caches = {name: stats._asdict() for name, stats in pyphi.cache.info().items()}
table = pd.DataFrame.from_dict(caches, orient="index")
table[["hits", "misses"]].nlargest(5, "hits")
```

`pyphi.cache.clear_all()` clears the in-memory caches. Call this before timing a calculation;
otherwise, a second run can be up to 10% faster than the first.

## Where to go next

- {doc}`/reference/configuration` describes all settings for caches and memory.
- {doc}`save-load` for storing results permanently.
- {doc}`estimate-cost` for estimating analysis runtime.
