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

PyPhi uses one core unless you tell it to use more. More cores make long analyses faster.
They never change a result.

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
{func}`pyphi.phi_posterior` and
{meth}`Substrate.complexes <pyphi.substrate.Substrate.complexes>`.

To use several cores for everything that follows, change the setting:

```{code-cell} python
pyphi.config.parallel = True
```

PyPhi then uses all cores that it is allowed to use. On a shared computer, set a limit:

```{code-cell} python
pyphi.config.parallel_workers = 4
```

```{code-cell} python
:tags: [remove-cell]

pyphi.config.parallel = False
pyphi.config.parallel_workers = -1
```

This works in notebooks and in scripts. A script doesn't need an
`if __name__ == "__main__":` line.

## When it helps

It depends on what can be divided:

| Computation | What is divided |
| --- | --- |
| Cause-effect structure of a system | Its mechanisms |
| All complexes of a network | The candidate systems |
| A sweep, a trajectory, a landscape, an optimization, a posterior | The states, parameters or networks |
| Search over grains | The candidate macro systems |
| $\varphi_s$ of a single system | Nothing: it is computed on one core |
| $\Phi$ of a single system under IIT 3.0 | Its partitions, after you change {ref}`a setting <parallel-iit3>` |

With eight cores, the structure of a system of seven units took 4 seconds instead of 18 in our
test. Only the outermost part is divided. In a parallel sweep, for example, each analysis runs
on a single core.

Starting the workers takes longer than a small analysis, so PyPhi doesn't use them if there
are only a few items to divide.

(parallel-iit3)=

### IIT 3.0

Under IIT 3.0, PyPhi has to compute a system's concepts again for each of its partitions. A
system of five units has only 30 partitions, which is too few for PyPhi to divide them by
default, but each one takes seconds. Lower the threshold for partitions, and give each worker
one at a time:

```{code-cell} python
with pyphi.config.override(
    parallel=True,
    parallel_partition_evaluation={"sequential_threshold": 2, "chunksize": 1},
):
    analysis = pyphi.analyze(substrate, state, formalism="IIT_3_0")
```

In our test with eight cores, $\Phi$ of a system of five units took 30 seconds with this
setting and 71 seconds without it. A single core took 199 seconds.

:::{dropdown} Change when PyPhi divides the work
Each part of the computation has its own setting, with the keys `parallel`,
`sequential_threshold` (with fewer items than this, one core does everything), `chunksize` (how
many items a worker gets at a time) and `progress`. The keys that you leave out keep their
defaults:

```python
pyphi.config.parallel_distinction_evaluation = {"sequential_threshold": 32}
```

| Setting | What is divided | On by default | Threshold |
| --- | --- | --- | --- |
| `parallel_distinction_evaluation` | Mechanisms | yes | 16 |
| `parallel_complex_evaluation` | Candidate systems | yes | 32 |
| `parallel_macro_system_evaluation` | Candidate macro systems | yes | 16 |
| `parallel_partition_evaluation` | Partitions of a system, where they are evaluated one by one | yes | 64 |
| `parallel_purview_evaluation` | Purviews of a mechanism | yes | 512 |
| `parallel_mechanism_partition_evaluation` | Partitions of a mechanism | no | 8192 |
| `parallel_relation_evaluation` | Relations, if they are listed | no | 8192 |

The last two are off because sending such small tasks to other processes takes longer than
doing them.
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


map_reduce(phi_without, ["A", "B", "C"], ordered=True)
```

For states and subsets, {doc}`sweep` is simpler and gives you a table. If the results are too
many to keep in memory, use {func}`~pyphi.parallel.map_fold`, which combines them as they
arrive.

## Use more than one computer

- {doc}`campaigns` divides a computation into jobs for HTCondor or Slurm, or for several
  computers that share a folder. You can stop and continue it.
- If you have a [Dask](https://www.dask.org) cluster, connect to it and select it. You need the
  `cluster` extra ({doc}`/platforms`):

  ```python
  from distributed import Client

  client = Client("tcp://address-of-the-scheduler:8786")
  pyphi.config.parallel = True
  pyphi.config.parallel_backend = "dask"
  ```
