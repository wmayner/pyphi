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

# Run computations in parallel

PyPhi's core computations are combinatorially expensive: finding the minimum
information partition means evaluating many candidate partitions, purviews,
concepts, and relations. These evaluations are independent of one another, so
PyPhi can distribute them across CPU cores. Parallelism is off by default;
this page shows how to turn it on and how to tune it.

```{code-cell} python
import pyphi

pyphi.config.progress_bars = False
```

## The global switch

`pyphi.config.parallel` is the master switch for parallelism. When it is
`False` (the default), analysis workflows run sequentially unless
you explicitly request parallel execution on a call. Setting it to `True` enables parallel execution uniformly across
workflows (`sweep`, `optimize`, `analyze_trajectory`, `landscape_section`,
`phi_posterior`) and across the five recommended computation levels
(`partitions`, `purviews`, `distinctions`, `complexes`, `macro_systems`),
while leaving `mechanism_partitions` and `relations` off unless explicitly
enabled. Workers automatically run with nested parallelism disabled, so
outer levels never oversubscribe CPU cores.

Read the switch from the infrastructure layer. The layer itself is read-only.

```{code-cell} python
pyphi.config.infrastructure.parallel
```

Set it through the flat name. The change is visible in the layer.

```{code-cell} python
pyphi.config.parallel = True
pyphi.config.infrastructure.parallel
```

```{code-cell} python
pyphi.config.parallel = False  # back to the default
```

## Number of workers

`parallel_workers` sets how many CPU cores to use. The default of `-1` means
"all available cores".

```{code-cell} python
pyphi.config.infrastructure.parallel_workers
```

Set it to a positive integer to cap the worker count, for example to leave
cores free for other work:

```{code-cell} python
pyphi.config.parallel_workers = 4
pyphi.config.infrastructure.parallel_workers
```

```{code-cell} python
pyphi.config.parallel_workers = -1  # back to the default
```

## Enabling parallelism for a single computation

`analyze` takes a `parallel` argument. `parallel=True` runs that one call
in parallel at the levels a single analysis benefits from (the
system-partition search, each mechanism's purview search, and the
distinctions), and switches every other level off; `parallel=False` runs
it sequentially; `None`, the default, follows the configuration. `sweep`,
`analyze_trajectory`, `optimize`, `landscape_section`, `phi_posterior`, and
`Substrate.complexes` take the same argument and parallelize over their
cells, states, candidate substrates, parameter points, posterior draws, and
candidate systems.

```{code-cell} python
substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)

analysis = pyphi.analyze(substrate, state, parallel=True)
round(float(analysis.sia.phi), 6)
```

For scoped control across multiple calls, or to tune worker counts and
per-level options without leaving the global configuration changed, use the
`override` context manager. Everything inside the `with` block sees the
overridden settings; outside, the previous values are restored:

```{code-cell} python
with pyphi.config.override(parallel=True, parallel_workers=2):
    analysis = pyphi.analyze(substrate, state)

round(float(analysis.sia.phi), 6)
```

(This small example has fewer partitions than the level's
`sequential_threshold`, so it runs sequentially anyway — the threshold
exists because dispatching tiny workloads to workers costs more than it
saves. The configuration is what matters here; a larger system fans out
automatically.)

Parallelism changes only how the work is scheduled, never the result. The same
computation run sequentially gives the identical value:

```{code-cell} python
sequential = pyphi.analyze(substrate, state)
round(float(sequential.sia.phi), 6)
```

## Per-level options

Beyond the global gate, PyPhi parallelizes at several distinct levels of the
computation, each with its own option. Each is a dictionary with the keys
`parallel`, `sequential_threshold`, `chunksize`, and `progress`:

```{code-cell} python
dict(pyphi.config.infrastructure.parallel_distinction_evaluation)
```

The keys mean:

- **`parallel`** — whether to parallelize this level at all.
- **`sequential_threshold`** — workloads with fewer than this many items run
  sequentially, because for small counts the overhead of spawning workers and
  sending data to them costs more than it saves.
- **`chunksize`** — how many items each worker receives per batch. This
  governs granularity only, not the result.
- **`progress`** — whether to show a progress bar for this level.

The available levels are:

| Config option | Parallelizes over | Default `parallel` |
| --- | --- | --- |
| `parallel_complex_evaluation` | Candidate systems (complexes) within a substrate | `True` |
| `parallel_distinction_evaluation` | Distinctions within a cause-effect structure | `True` |
| `parallel_partition_evaluation` | System partitions when searching for the minimum partition | `True` |
| `parallel_purview_evaluation` | Candidate purviews for a mechanism | `True` |
| `parallel_macro_system_evaluation` | Macro (coarse-grained) systems | `True` |
| `parallel_mechanism_partition_evaluation` | Partitions of a single mechanism | `False` |
| `parallel_relation_evaluation` | Relations between distinctions | `False` |

To tune one level, assign a partial dictionary — omitted keys keep their
defaults:

```{code-cell} python
pyphi.config.parallel_distinction_evaluation = {"sequential_threshold": 32}
dict(pyphi.config.infrastructure.parallel_distinction_evaluation)
```

```{code-cell} python
# Restore the default (parallel on when master switch is on, threshold 64)
pyphi.config.parallel_distinction_evaluation = {
    "parallel": True,
    "sequential_threshold": 64,
    "chunksize": 256,
    "progress": True,
}
```

## When parallelism helps

Parallelism is not free: starting worker processes and sending data to and
from them takes time, and that cost is fixed regardless of how much real work
is being done. It pays off only when the work per level is large enough to
dwarf that overhead. This is exactly what the `sequential_threshold` on each
level encodes.

As a rule of thumb:

- **Small networks** (a handful of units) usually run *faster* sequentially.
  The default `sequential_threshold` on each level already runs these
  workloads sequentially, so turning on `pyphi.config.parallel`
  costs little for small problems.
- **Larger networks** — where there are many mechanisms, purviews, or
  partitions to evaluate — benefit the most.
- Parallelism needs no extra installation: the process-pool backend is part
  of PyPhi's core dependencies.

When in doubt, benchmark both. Because the result is identical either way, you
can compare wall-clock time directly and pick whichever is faster for your
network size.

## Process results in bounded windows

{func}`pyphi.parallel.map_fold` consumes an iterable in chunks. A
{class}`~pyphi.parallel.fold.Fold` combines the mapped values as they
arrive. For example, keep the states whose systems have positive φₛ
with {class}`~pyphi.parallel.fold.FilterFold`.

```{code-cell} python
from itertools import product
from pyphi.parallel import map_fold
from pyphi.parallel.fold import FilterFold

def analyze_state(bits):
    return pyphi.analyze(substrate, bits, compute="sia")

states = product((0, 1), repeat=substrate.size)
with pyphi.config.override(parallel_workers=2):
    irreducible = map_fold(
        analyze_state, states, folder=FilterFold(), backend="thread", ordered=True
    )
[float(sia.phi) for sia in irreducible]
```

`map_fold` has its own `parallel` switch, which defaults to `True`.
`ordered=True` preserves input order. `FilterFold` keeps truthy results by
default. Workers can discard rejected
results before sending each chunk back. The retained list still needs
space for every match. For a count or a sum, implement a fold that keeps
only the running total.

## Running on a cluster

The `dask` backend distributes the same parallel levels across a
`dask.distributed` cluster — a laptop `LocalCluster`, lab workstations, or
an HTCondor/Slurm pool via `dask-jobqueue`. Install the `cluster` extra
(see {doc}`/getting-started/index`), connect a `distributed.Client`, and set
`pyphi.config.parallel_backend = "dask"`. See {doc}`chtc` for cluster
deployment, including UW–Madison's CHTC. For batch sweeps on an HTCondor
pool with no live worker connection, use a campaign instead — see
{doc}`campaigns`.
