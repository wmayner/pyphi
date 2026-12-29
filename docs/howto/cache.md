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
You don't need to do anything for that. This page is about two things that you may want to
change: keeping finished results on disk, and limiting the memory that PyPhi uses.

```{code-cell} python
import pandas as pd
import pyphi

pyphi.config.progress_bars = False
```

## Keep finished results on disk

```python
pyphi.config.disk_cache_results = True
```

PyPhi then saves every $\varphi_s$ analysis and every cause-effect structure in the folder
`__pyphi_cache__`, inside the folder where you run Python. If you ask for the same one again,
even in a new session, it is loaded from there. You can stop a long {doc}`sweep <sweep>` and
start it again, and the finished rows are not computed a second time.

A saved result is used only if the system, its state, the settings and the version of PyPhi are
all the same. To delete the saved results, delete the folder.

If a result depends on {doc}`a function of your own <extend>`, such as a measure or a tie rule,
PyPhi can't see whether the function has changed. It warns you and doesn't save the result,
unless you give the function a version. Change the version whenever you change the function:

```python
my_measure.__pyphi_cache_id__ = "version 1"
```

This works for {func}`pyphi.analyze` and {func}`pyphi.sweep`. It has no effect on
{meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>` or if you compute only the
distinctions. If you work on PyPhi itself, nothing is saved while your copy of the code has
uncommitted changes.

The folder is only a cache. To keep a result that matters to you, {doc}`save it <save-load>`.

## Limit the memory

When PyPhi uses half of the available memory, its caches stop growing. In a container, a cluster
job or a Dask worker, the available memory is what the container, job or worker may use. To leave
more for others, lower the percentage, or give a number of bytes for each process:

```{code-cell} python
pyphi.config.maximum_cache_memory_percentage = 25
pyphi.config.maximum_cache_memory_bytes = 8 * 1024**3
```

```{code-cell} python
:tags: [remove-cell]

pyphi.config.maximum_cache_memory_percentage = 50
pyphi.config.maximum_cache_memory_bytes = None
```

This limits the caches and not the calculation itself, so PyPhi can still use more. If it runs
out of memory:

- **Use fewer worker processes** (`pyphi.config.parallel_workers`). Each has its own caches.
- **Give each unit its own table.** If each unit has only a few inputs, tables over these
  inputs are much smaller than one over all units ({doc}`large-systems`).
- **Empty the caches of a system** with `system.clear_caches()` when you are done with it, if you
  create many {class}`~pyphi.system.System` objects and keep them. {func}`pyphi.analyze` and
  {func}`pyphi.sweep` do this for you.

## See what the caches contain

`hits` counts the results that were reused, and `misses` those that had to be computed:

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
pyphi.analyze(substrate, (0, 1, 1))

caches = {name: stats._asdict() for name, stats in pyphi.cache.info().items()}
table = pd.DataFrame.from_dict(caches, orient="index")
table[["hits", "misses"]].nlargest(5, "hits")
```

`pyphi.cache.clear_all()` empties the caches in memory. Do this before you measure how long
a calculation takes. Otherwise a second run can be up to 10% faster than the first.

## Where to go next

- {doc}`/reference/configuration` describes all settings for caches and memory.
- {doc}`save-load` for files that you want to keep.
- {doc}`estimate-cost` for the time that an analysis takes.
