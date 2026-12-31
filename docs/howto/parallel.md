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

# Use several cores

PyPhi runs on a single core by default. Using multiple cores speeds up long analyses without
ever changing the result.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
```

## Turn it on

For one call, use the `parallel` argument:

```{code-cell} python
analysis = pyphi.analyze(substrate, state, parallel=True)
```

These functions have the same argument: {func}`pyphi.sweep`,
{func}`pyphi.analyze_trajectory`, {func}`pyphi.optimize`, {func}`pyphi.landscape_section`,
{func}`pyphi.phi_posterior`, and
{meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>`.

To enable parallel execution for all subsequent calls, change the setting:

```{code-cell} python
pyphi.config.parallel = True
```

PyPhi then uses all available cores. On a shared machine, set a limit:

```{code-cell} python
pyphi.config.parallel_workers = 4
```

```{code-cell} python
:tags: [remove-cell]

pyphi.config.parallel = False
pyphi.config.parallel_workers = -1
```

This works in notebooks and in scripts. A script does not need an
`if __name__ == "__main__":` guard.

## When it helps

It depends on what can be divided:

| Computation | What is divided |
| --- | --- |
| Cause-effect structure of a system | Its mechanisms |
| Cause or effect of a single mechanism | Its purviews, in a system of at least 9 units, or 7 under IIT 3.0 |
| All complexes of a network | The candidate systems |
| A sweep, trajectory, landscape, optimization, or posterior | The states, parameters, or networks |
| Search over grains | The candidate macro systems |
| $\varphi_s$ of a single system | Nothing: it is computed on one core |
| $\Phi$ of a single system under IIT 3.0 | Its partitions |

In our tests, the structure of a system of seven units took 4 seconds with eight cores instead
of 18, and $\Phi$ of a system of five units under IIT 3.0 took 34 seconds with five cores
instead of 156. Only the outermost level is parallelized. In a parallel sweep, for example,
each analysis runs on a single core.

Starting worker processes takes longer than a small analysis, so PyPhi does not use them when
there are only a few items to distribute.

:::{dropdown} Change when PyPhi divides the work
Each part of the computation has its own setting, with the keys `parallel`,
`sequential_threshold` (with fewer items than this, one core does everything), `chunksize` (the
maximum number of items a worker receives at a time), and `progress`. The keys you omit keep
their defaults:

```python
pyphi.config.parallel_distinction_evaluation = {"sequential_threshold": 32}
```

| Setting | What is divided | On by default | Threshold |
| --- | --- | --- | --- |
| `parallel_distinction_evaluation` | Mechanisms | yes | 16 |
| `parallel_complex_evaluation` | Candidate systems | yes | 32 |
| `parallel_macro_system_evaluation` | Candidate macro systems | yes | 16 |
| `parallel_system_partition_evaluation` | Partitions of a system, when evaluated individually | yes | 64, or 8 under IIT 3.0 |
| `parallel_purview_evaluation` | Purviews of a mechanism | yes | 256, or 64 under IIT 3.0 |
| `parallel_mechanism_partition_evaluation` | Partitions of a mechanism | no | 8192 |

The last one is off because sending such small tasks to other processes usually takes longer
than computing them locally.
:::

## Apply your own function to many items

{func}`~pyphi.parallel.map_reduce` calls a function for each item of a list and returns the
results. It uses the same workers and settings as the rest of PyPhi:

```{code-cell} python
from pyphi.parallel import map_reduce


def phi_without(unit):
    """Return φₛ of the network's other units."""
    others = [label for label in substrate.unit_labels if label != unit]
    return pyphi.analyze(substrate, state, subset=others, compute="sia").phi


map_reduce(phi_without, ["A", "B", "C"])
```

For states and subsets, {doc}`sweep` is simpler and returns a table directly. If there are too
many results to keep in memory, use {func}`~pyphi.parallel.map_fold`, which combines them as
they arrive.

If you edit a module of your own, restart Python before using it in parallel again.
Reloading the module is not enough: worker processes remain idle for a minute waiting for
further work, and any worker that has already imported the module retains the old version. This
does not affect functions defined directly in the notebook or script.

## Use more than one computer

- {doc}`campaigns` divides a computation into jobs for HTCondor or Slurm, or for several
  computers that share a folder. You can stop and resume a campaign.
- If you have a [Dask](https://www.dask.org) cluster, connect to it and select it. You need the
  `cluster` extra ({doc}`/platforms`):

  ```python
  from distributed import Client

  client = Client("tcp://address-of-the-scheduler:8786")
  pyphi.config.parallel = True
  pyphi.config.parallel_backend = "dask"
  ```
