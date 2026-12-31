# Parallelization across multiple cores

PyPhi runs on a single core unless parallelism is enabled. Additional cores speed up long analyses
without altering results, and no extra packages are required.

## Enabling parallelism

- **Single analysis:** `pyphi.analyze(..., parallel=True)`.
- **Subsequent calls:** set the master switch `pyphi.config.parallel = True`, or scope it to a
  single block with `with pyphi.config.override(parallel=True):`.

By default, PyPhi uses all available cores. On a shared machine, cap the worker count with a
setting such as `pyphi.config.parallel_workers = 8`.

`sweep`, `analyze_trajectory`, `optimize`, `landscape_section`, `phi_posterior`, and
`substrate.complexes` also accept `parallel=True`. Scripts do not require an
`if __name__ == "__main__":` guard because PyPhi spawns worker processes via `loky`.

## When it helps

| Computation | What is divided |
| --- | --- |
| Structure of one system | Its mechanisms |
| Cause or effect of one mechanism | Its purviews, in a system of at least 9 units, or 7 under IIT 3.0 |
| All complexes of a network | The candidate systems |
| A sweep, trajectory, landscape, optimization, or posterior | States, parameters, or networks |
| Search over grains | The candidate systems |
| φₛ of one system under IIT 4.0 | None (always computed on a single core) |
| Φ of one system under IIT 3.0 | Its partitions |

In benchmarks, eight cores computed the complete structure of a 7-unit system in 4 seconds instead
of 18, and five cores computed IIT 3.0 Φ for 5 units in 34 seconds instead of 156. Parallelization
applies only to the outermost loop: in a parallel sweep, each individual analysis runs on a single
core.

Small computations do not benefit because process startup overhead dominates; PyPhi therefore
parallelizes work only above a configurable threshold. Additional cores do not substantially
extend tractable system size: ten times as many cores allow only one or two additional units.

## Parallelization levels

Each parallelizable stage is called a level and has both a name (for example,
`pyphi.analyze(..., parallel=["distinctions"])`) and a configuration setting.

| Level | Setting | Divides | On by default | Threshold |
| --- | --- | --- | --- | --- |
| `distinctions` | `parallel_distinction_evaluation` | Mechanisms | yes | 16 |
| `complexes` | `parallel_complex_evaluation` | Candidate systems | yes | 32 |
| `macro_systems` | `parallel_macro_system_evaluation` | Candidate macro systems | yes | 16 |
| `system_partitions` | `parallel_system_partition_evaluation` | Partitions of a system, when evaluated sequentially | yes | 64, or 8 under IIT 3.0 |
| `purviews` | `parallel_purview_evaluation` | Purviews of a mechanism | yes | 256, or 64 under IIT 3.0 |
| `mechanism_partitions` | `parallel_mechanism_partition_evaluation` | Partitions of a mechanism | no | 8192 |

"On by default" applies once `parallel=True` is enabled. Leave `mechanism_partitions` disabled:
individual items are so small that inter-process communication overhead typically exceeds the
computation time.

Each level setting is a dictionary with keys `parallel`, `sequential_threshold` (below which
execution stays on a single core), `chunksize` (maximum items dispatched per worker batch), and
`progress`. Omitted keys retain their defaults.

## Custom functions

`pyphi.parallel.map_reduce(function, items)` evaluates `function` over `items` in parallel and
returns results in the original order. `pyphi.parallel.map_fold` reduces results incrementally as
they arrive, avoiding storing all outputs in memory. For sweeps over states and subsets, prefer
`pyphi.sweep`.

## Multiple machines

For multi-node runs, use a campaign (`references/campaigns.md`). Alternatively, on a Dask cluster,
instantiate a `distributed.Client` and set `pyphi.config.parallel_backend = "dask"` (requires the
`cluster` extra).
