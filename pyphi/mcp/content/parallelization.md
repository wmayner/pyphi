# Parallelizing PyPhi computations

PyPhi can distribute its expensive inner loops across CPU cores. Parallelism
changes only how work is scheduled, never a result — the same computation
returns the identical value sequentially and in parallel, so wall-clock time
is the only thing at stake. The default backend is a local process pool
(loky, via joblib, a core dependency): **nothing extra needs to be
installed**.

## The rule: master switch, per-level flags, and threshold

Work at a given level runs in parallel when **all three** conditions hold:

1. **The master switch is on**: `pyphi.config.parallel = True` (default
   `False`). A per-call `parallel=` argument can override it. When
   `True`, all recommended levels and workflows (`sweep`, `optimize`,
   `analyze_trajectory`, `landscape_section`, `phi_posterior`,
   `dynamics.mean_dynamics`) parallelize
   automatically — workers inherit a snapshot with nested parallelism
   disabled, so outer levels never oversubscribe CPU cores.
2. **The level's own flag is on**: each level has a config option that is a
   dict with keys `parallel`, `sequential_threshold`, `chunksize`, and
   `progress`. The five recommended levels (`partitions`, `purviews`,
   `distinctions`, `complexes`, `macro_systems`) default to `parallel: True`;
   the two fine-grained levels (`mechanism_partitions`, `relations`) default
   to `parallel: False` and must be opted in explicitly.
3. **The workload is big enough**: an enabled level still runs sequentially
   when it has fewer items than its `sequential_threshold`. Dispatching to
   workers only pays once there is roughly 0.5–1 s of total work; the
   thresholds encode each level's measured per-item cost.

## The seven levels

| Level | Config option | Parallelizes over | Default `parallel` | Threshold | When it pays |
| --- | --- | --- | --- | --- | --- |
| partitions | `parallel_partition_evaluation` | System partitions in the SIA's search for the minimum partition | `True` | 64 | A large single SIA |
| purviews | `parallel_purview_evaluation` | Candidate purviews for one mechanism | `True` | 512 | Mechanisms with many candidate purviews (smaller sets stay on the vectorized table kernel) |
| distinctions | `parallel_distinction_evaluation` | Mechanisms, when unfolding the distinctions of a cause-effect structure | `True` | 16 | A CES over many mechanisms |
| complexes | `parallel_complex_evaluation` | Candidate systems within a substrate | `True` | 32 | Complex searches over many candidate systems |
| macro_systems | `parallel_macro_system_evaluation` | Coarse-grained candidate systems in a macro search | `True` | 16 | Macro searches |
| mechanism_partitions | `parallel_mechanism_partition_evaluation` | Partitions of a single mechanism | `False` | 8192 | Almost never: items cost about 50 µs, so dispatch only pays past the threshold |
| relations | `parallel_relation_evaluation` | Relations among distinctions | `False` | 8192 | **Never.** Relation objects are lazy, so the mapped work is microseconds and the cost is dominated by pickling results back to the parent. Leave it off. |

`chunksize` governs how many items each worker receives per batch (it never
affects results), and `progress` controls that level's progress bar (also
gated by the global `progress_bars` option).

## Which levels to enable for which job

- **One big system irreducibility analysis (SIA)** — enable `partitions` and
  `purviews`.
- **A full Φ-structure or cause-effect structure** — enable `distinctions`
  and `purviews` (plus `partitions` for the embedded SIA).
- **Many systems** (a complex search, sweep, optimization, parameter
  landscape, posterior propagation, or your own loop over substrates or
  states) — `pyphi.config.parallel = True` (or passing `parallel=True` to
  `sweep`, `analyze_trajectory`, `optimize`, `landscape_section`,
  `phi_posterior`, or `Substrate.complexes`) parallelizes at the *outer*
  level and automatically disables nested parallelism inside workers so
  cores are never oversubscribed.
- **Relations** — leave sequential (see the table).

## Workers and backend

- `parallel_workers` — how many workers to use. The default `-1` means all
  cores; `-2` means all but one; a positive integer caps the count.
- `parallel_backend` — `"local"` (the default; a loky process pool),
  `"thread"` (a thread pool), or `"auto"` (threads on a free-threaded
  Python, processes otherwise). `"dask"` distributes across a
  user-connected `dask.distributed` cluster (requires the `cluster` extra
  and an active `distributed.Client`). For batch sweeps on an HTCondor
  pool with no live worker connection, use a campaign instead — see the
  `campaigns` reference topic.

For a custom Python workflow, `pyphi.parallel.map_fold` reduces results in
bounded windows. It defaults to `parallel=True` and accepts a `folder=`
such as `pyphi.parallel.FilterFold`. Use `ordered=True` to preserve input
order. The retained results still need space in memory.

## Recipes

One analysis, at the recommended levels (`partitions`, `purviews`,
`distinctions`; every other level off) for that call only:

```python
analysis = pyphi.analyze(substrate, state, parallel=True)
```

With `grains=`, `parallel=True` parallelizes the grain search over its
candidate systems instead. `parallel=False` forces the call sequential, and
`None` (the default) follows the configuration.

Scoped, for one run (the safe default — settings are restored on exit).
Setting `parallel=True` engages the five default levels; pass a partial
per-level dict only when overriding a level's flag or threshold (omitted
keys keep their values; unknown keys are rejected):

```python
with pyphi.config.override(parallel=True):
    analysis = pyphi.analyze(substrate, state)
```

Or restrict to one level explicitly:

```python
with pyphi.config.override(
    parallel=True,
    parallel_distinction_evaluation={"parallel": False},
    parallel_purview_evaluation={"parallel": False},
):
    analysis = pyphi.analyze(substrate, state)
```

Persistent, via `pyphi_config.yml` in the working directory (read at import
time; nested format):

```yaml
infrastructure:
  parallel: true
  parallel_workers: -1
```

## Through this server's tools

- `analyze(..., parallel=true)` runs that one call on multiple cores at the
  recommended levels (`partitions`, `purviews`, `distinctions`). Pass a list
  to pick levels explicitly (e.g. `parallel=["partitions"]`), `false` to
  force the call fully sequential, and `workers` to cap the worker count.
  The setting is scoped to the call.
- `configure_parallel(...)` sets the server's parallelization configuration
  persistently: `configure_parallel()` alone reports the current state,
  `enable`/`levels`/`workers` change it, and `reset=true` restores the
  defaults. A per-call `analyze` setting takes precedence over it.
- Parallelism divides the constants, not the exponents — the `confirm_large`
  guardrail on `analyze` applies regardless.
