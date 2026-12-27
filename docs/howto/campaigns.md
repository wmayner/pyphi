# Run distributed campaigns (local, HTCondor/CHTC, Slurm, Dask)

A **campaign** turns a sweep, a sharded cause-effect analysis, or an arbitrary
Python `map` into a self-contained, checkpointed directory of serialized tasks
and atomic per-task outputs. Every task is a file and every completed result is
a file, so progress is resumable across crashes, preemptions, laptops, and
clusters — and the exact same campaign directory can run on any backend:

- **Local** ({class}`~pyphi.campaign.LocalBackend`) — process pool, thread pool,
  or sequential execution out of the box with zero cluster setup.
- **HTCondor / CHTC** ({class}`~pyphi.campaign.HTCondorBackend`) — generates
  `pyphi.sub`, portable `run_task.sh`, and per-task `remaining.txt` for
  containerized HTC pools.
- **Slurm** ({class}`~pyphi.campaign.SlurmBackend`) — generates a `pyphi.sbatch`
  job-array script for HPC clusters (native Python or Apptainer container).
- **Dask Distributed** ({class}`~pyphi.campaign.DaskBackend`) — scatters shared
  inputs once across an active Dask cluster and checkpoints outputs atomically
  on the coordinator without needing a shared filesystem.

Campaign directories use manifest version 2. Finish older campaigns with
the PyPhi revision that prepared them, including collection and any retries.
To run the same analysis with this version, prepare it in a new directory.
Editing the version field would leave out the recorded checksums for
collection inputs.

The lifecycle is **plan → write → execute (run / stage / submit) → monitor /
sync → collect**:

1. Build a dry-run {class}`~pyphi.campaign.CampaignPlan` with
   `Campaign.sweep(...)`, `Campaign.ces(...)`, or `Campaign.map(...)` and
   inspect task counts, memory classes, and estimated CPU time before writing
   anything to disk.
2. Materialize the directory with `plan.write(directory, backend=...)` (or use
   the one-step convenience wrappers `campaign.prepare`, `campaign.prepare_ces`,
   and `campaign.prepare_map`).
3. Execute locally (`camp.run()`), on Dask (`camp.run(DaskBackend(client))`),
   or stage/submit for a batch cluster (`camp.stage(HTCondorBackend(...))`,
   `camp.submit(...)`, or `condor_submit pyphi.sub` / `sbatch pyphi.sbatch`).
4. Inspect progress read-only with `camp.status()`, promote completed cluster
   transfers and refresh `remaining.txt` with `camp.sync()`, inspect failures
   with `camp.errors()`, and derive hardware calibration with `camp.metrics()`
   and `camp.calibrate()`.
5. Reassemble results in a single pass with `camp.collect()` (always a
   {class}`~pyphi.SweepResult` for sweep/CES campaigns, or `list` for `map`
   campaigns) or unwrap a single-cell result with `camp.collect_one()`.

Cluster-specific CHTC setup — accounts, choosing the HTC system, and building
the `pyphi.sif` container image — is in {doc}`chtc`.

## Plan and materialize a sweep campaign

`Campaign.sweep` mirrors {func}`~pyphi.sweep` — supporting `substrates`,
`states`, `subsets`, `formalisms`, `compute`, `scope`, `congruent`, and
`on_unreachable` — and returns an immutable dry-run
{class}`~pyphi.campaign.CampaignPlan`:

```python
import pyphi
from pyphi import examples
from pyphi.campaign import Campaign, HTCondorBackend

plan = Campaign.sweep(
    {
        "grid": examples.iit3_2014_fig4_substrate(),
        "basic": examples.basic_substrate(),
    },
    states="all",
    compute="sia",
    units_per_job=1e6,
)
print(plan)                  # dry-run summary: n_tasks, total_units, memory classes
print(plan.memory_summary())

# Materialize a scheduler-agnostic directory (runnable locally or on any backend):
camp = plan.write("my-campaign")

# To stage a separate copy directly for CHTC / HTCondor:
chtc = plan.write(
    "my-chtc-campaign",
    backend=HTCondorBackend(
        container_image="pyphi.sif",
        retry_request_memory="16GB",
        batch_name="grid-sweep",
    ),
)
```

Alternatively, `pyphi.campaign.prepare` plans and writes a campaign in one
step. It stages HTCondor files by default. Use `backend=None` to defer
staging, or pass a scheduler backend. This independent example uses a
different directory and requests four jobs.

```python
from pyphi import campaign, examples

quick = campaign.prepare(
    examples.basic_substrate(),
    states="all",
    compute="sia",
    directory="quick-campaign",
    jobs=4,
)
```

Every campaign directory has a clean, self-contained layout:

```
my-campaign/
  manifest.json       typed, versioned manifest (axes, estimates, task digests)
  substrates/         each substrate serialized once
  tasks/              one task-NNNN.json.gz per job
  outputs/            canonical task outputs (+ outputs/.locks/ and incoming/)
  logs/               scheduler logs (campaign.log, per-attempt stdout/stderr)
  remaining.txt       task_id, memory, input_files for batch schedulers
  staged-inputs.json  checksums for code and data included in batch jobs
  slurm-<digest>.txt  task list for one Slurm array
  run_task.sh         POSIX worker wrapper (HTCondor)
  pyphi.sub           generated HTCondor submit file (when staged for HTCondor)
  pyphi.sbatch        generated Slurm array script (when staged for Slurm)
```

`write()` never overwrites an existing directory; each campaign gets a fresh
one.

## General distributed Python workflows (`Campaign.map`)

Beyond PyPhi sweeps, `Campaign.map` orchestrates arbitrary checkpointed Python
work over the same store, integrity digests, retries, and backends:

```python
from pyphi.campaign import Campaign, HTCondorBackend
from my_analysis import score_perturbation

plan = Campaign.map(
    score_perturbation,
    items=perturbations,
    shared={"baseline_substrate": substrate, "threshold": 0.1},
    weights=estimated_costs,
    jobs=64,
)
camp = plan.write(
    "perturbation-scan",
    backend=HTCondorBackend(
        container_image="pyphi.sif",
        code_files=["my_analysis.py"],   # staged under code/ and added to PYTHONPATH
    ),
)
```

- Define `fn` in an importable module. Functions defined in `__main__` or
  a notebook cell cannot be imported by a fresh worker. Local helper modules
  or packages can be shipped automatically with `code_files=...`
  on `HTCondorBackend` and `SlurmBackend` (PyPhi warns at stage time if a
  non-installed local module is referenced without `code_files`).
- Items, `shared` keyword arguments, and return values support PyPhi objects,
  scalars (including `NaN`/`inf` and `bytes`), NumPy arrays, pandas DataFrames,
  and arbitrarily nested tuples, lists, and dicts.
- `camp.collect()` returns a list aligned with the original `items`. With
  `partial=True`, each item from a pending or failed task has the value
  `pyphi.campaign.MISSING`. Use `value is MISSING` after importing it from
  `pyphi.campaign`. A completed function can still return `None`.

## Execute locally, on Dask, on HTCondor, or on Slurm

A campaign can move between backends. If jobs need extra code or data,
**stage those files before the first run**. The first staging records
checksums in `staged-inputs.json`. Workers verify their copies. Reuse the
same inputs for retries or prepare a fresh directory to change them.

### Run the sweep locally

The first sweep above fits in one task. Task IDs start at zero. This runs
the first task and finishes any remaining tasks with up to four local
workers. Completed tasks are skipped.

```python
from pyphi.campaign import Campaign, LocalBackend

camp = Campaign.open("my-campaign")
print(camp.n_tasks)
camp.run(task_ids=[0], mode="sequential")
camp.run(LocalBackend(workers=4))
results = camp.collect()
```

### Choose a cluster backend

To run the same sweep on a cluster, choose one of these alternatives
on a fresh or partially completed campaign. The sweep uses built-in
functions, so it needs no `my_analysis.py`. For the custom map above,
include its `code_files` on every staging.

With a connected `distributed.Client` named `client`, Dask distributes
the inputs without a shared filesystem.

```python
from pyphi.campaign import DaskBackend

camp.run(DaskBackend(client))
```

For HTCondor, stage the job files and run `condor_submit pyphi.sub` in
the campaign directory on the access point.

```python
from pyphi.campaign import HTCondorBackend

camp.stage(HTCondorBackend(
    container_image="pyphi.sif",
    auto_memory_retry=True,
    extra_submit={"+LongJob": "true"},
))
```

For a Slurm job array, stage the files and run `sbatch pyphi.sbatch` in
the campaign directory on the login node.

```python
from pyphi.campaign import SlurmBackend

camp.stage(SlurmBackend(partition="shared", time="04:00:00"))
```

Each Slurm submission reads an immutable `slurm-<digest>.txt` task list.
Keep these files alongside `pyphi.sbatch` while any array is active. Calling
`camp.sync()` updates `remaining.txt` for the next submission and leaves
queued array indices unchanged.

On HTCondor, `remaining.txt` carries three columns (`task_id, memory,
input_files`), so each execute node transfers only the task file and the
specific substrate(s) that task reads rather than the whole `substrates/`
directory. All jobs write events to one shared `logs/campaign.log` and write
attempt-stamped stdout/stderr files (`logs/task-NNNN.$(ClusterId).$(ProcId).out`)
so retries never overwrite earlier logs.

## Monitor, sync, inspect errors, and calibrate

Status inspection is **strictly read-only**: `camp.status()` (and
`campaign.status(dir)`) never creates locks, moves files, or rewrites
`remaining.txt`. Unsynced Condor transfers sitting in `outputs/incoming/` are
reported in `status.incoming`.

To atomically promote completed incoming transfers into `outputs/` and refresh
`remaining.txt` for resubmission, call `camp.sync()` (also performed
automatically by `camp.collect()`, `camp.run()`, and `backend.stage()`):

```python
st = camp.status()      # read-only snapshot (done, failed, pending, incoming)
st = camp.sync()        # promote outputs/incoming/ and rewrite remaining.txt

# Inspect failures with structured tracebacks:
for err in camp.errors():
    print(err.task_id, err.summary_line)

# Inspect per-task runtime/memory/cache metrics and re-calibrate SECONDS_PER_UNIT:
df = camp.metrics()
cal = camp.calibrate()
print(cal)
next_budget = cal.units_for_runtime(3600)  # tuned to 1 hour on this hardware
```

Local execution caps `workers` at the available CPU budget. Threaded tasks
record their own thread CPU time. Their cache counters are unavailable
because threads share process-wide caches.

A task is **done** when its output file exists, loads, validates against the
manifest's content and config digests, and every entry succeeded or was
skipped; **failed** when an entry recorded an error (including worker setup
errors); **pending** when no canonical output exists yet. Re-running a task
preserves every previous attempt under an `attempt-N` name, and a failed retry
never overwrites an existing canonical success.

## Command-line interface (`pyphi-campaign`)

All lifecycle operations are available from the shell via `pyphi-campaign` (or
`python -m pyphi.campaign`):

```console
$ pyphi-campaign status my-campaign
$ pyphi-campaign sync my-campaign
$ pyphi-campaign errors my-campaign --full
$ pyphi-campaign metrics my-campaign --csv > metrics.csv
$ pyphi-campaign calibrate my-campaign
$ pyphi-campaign run-remaining my-campaign --workers 4
$ pyphi-campaign stage my-campaign --backend slurm --partition shared --time 04:00:00
$ pyphi-campaign collect my-campaign --output results.json.gz
```

Single-task execution (used by HTCondor/Slurm worker scripts) runs via:

```console
$ pyphi-campaign run my-campaign/tasks/task-0000.json.gz \
    --substrates my-campaign/substrates --outputs my-campaign/outputs
```

## Collect results

```python
result = camp.collect(partial=False)
```

`collect()` validates and loads every task output in a single pass and always
returns a consistent type:

- {class}`~pyphi.SweepResult` for `sweep` and `ces` campaigns (including
  single-cell campaigns — identical DataFrame, raw results, and skip list as
  `pyphi.sweep`).
- `list` (in original item order) for `map` campaigns.

For single-cell or single-item campaigns, call `camp.collect_one()` (or
`campaign.collect_one(dir)`) to unwrap the sole result directly (raises
`ValueError` if the campaign has more than one cell/item). Pass `partial=True`
to collect completed tasks with a warning when some tasks are still pending or
failed.

## Packing and admission control

Each cell is weighted by {func}`~pyphi.cost.estimate_analysis` counts (including
solver-aware system partition units for DP and `UPPER_BOUND` searches). A work
unit is one mechanism partition; a purview evaluation counts for 100
({data}`~pyphi.cost.PURVIEW_EVALUATION_UNITS`). Weighting the two axes this way
means a unit represents the same amount of work across workloads, so units both
balance tasks and — via {data}`~pyphi.cost.SECONDS_PER_UNIT` — estimate CPU
time.

- Default: one cell per task (high-throughput shape).
- `jobs=K`: pack items/cells into exactly `K` cost-balanced tasks.
- `units_per_job=X`: target `X` work units per task (`ceil(total / X)` tasks).

To budget by runtime instead of abstract units:

```python
from pyphi.cost import units_for_runtime

plan = Campaign.ces(..., units_per_job=units_for_runtime(3600))  # ~1 h per shard
```

After a pilot run, call `camp.calibrate().units_for_runtime(3600)` to refine
the budget for your actual cluster hardware.

If any cell or shard exceeds `infeasible_threshold` (default $10^9$), planning
emits a warning naming it (or raises `ValueError` with `strict=True`).

## Declare the feasible surface (scope)

For large systems a **scope** ({class}`~pyphi.scope.CESScope`, also exported at
top-level as `pyphi.CESScope`) declares which mechanisms and purviews to
compute. Restricting purviews can change the winning distinction, and even when
all purviews are allowed, adding mechanisms can change joint resolution among
tied readings. Check the scope report before claiming a bound. The same
{class}`~pyphi.scope.CESScope` runs directly in-process via
`pyphi.analyze(..., scope=...)` and `System.ces(scope=...)` (see
{doc}`large-systems`); use a campaign when the scoped structure needs multiple
machines or checkpointed execution.

```python
# Convenience helper for all mechanisms up to a fixed order:
low_order = pyphi.CESScope.up_to_order(2)

# Or compose per-axis constraints explicitly:
scope = pyphi.CESScope(
    mechanisms=pyphi.AxisScope(containing=("A",), max_order=3),
    cause_purviews=pyphi.AxisScope(within=("A", "B", "C")),
)
```

Each axis (`mechanisms`, `cause_purviews`, `effect_purviews`) accepts an
explicit list of unit sets (`explicit=...`, exclusive of the other fields) or
any combination of `min_order`, `max_order`, `containing`, and `within`,
combined by intersection. Units may be labels or indices.

## Distribute scoped cause-effect structures and distinctions

`Campaign.ces` (and `campaign.prepare_ces`) turns a scoped cause-effect
structure or distinctions computation into a sharded campaign over one or many
states/substrates:

```python
plan = Campaign.ces(
    substrate,
    states=(1, 0, 0),
    scope=scope,
    units_per_job=1e6,
)
camp = plan.write("ces-campaign", backend="htcondor")
```

To shard **unfiltered distinctions** on large substrates where system-level
specified-state search is infeasible, pass `compute="distinctions",
congruent=False` — no SIA shards or congruence resolution are planned or run:

```python
plan = Campaign.ces(
    large_substrate,
    states=state,
    scope=pyphi.CESScope.up_to_order(2),
    compute="distinctions",
    congruent=False,
    units_per_job=1e6,
)
```

Key properties of `Campaign.ces`:

- **Connected-mechanism pruning**: disconnected mechanisms (mathematically
  proven $\varphi = 0$) are pruned at planning time without ever creating empty
  shards, while `ScopeReport` tracks both `mechanisms_admitted` (exact
  combinatorial count matching the scope) and `mechanisms_connected` (the
  connected subset scheduled into shards).
- **Plan once per `(substrate, formalism, subset)` group**: multi-state sweeps
  plan once and replicate shard specs across states.
- **Hierarchical budget sharding**: whole mechanisms → purview ranges →
  partition strides, descending only as deep as `units_per_job` requires.
- **Solver-aware SIA planning**: DP, `UPPER_BOUND`, and IIT 3.0 system searches
  run as single whole-SIA tasks rather than forcing exponential partition
  strides; enumerated IIT 4.0 searches stride cleanly when over budget.
- With `compute="distinctions"`, collection uses the intrinsic specification
  without a partition search. A tied specification stays unresolved under
  IIT 4.0. Under IIT 3.0, congruent distinctions are already resolved.
  Set `congruent=False` for unfiltered distinctions.
- A custom `workloads` mapping defines which mechanisms run. Omitting mechanisms
  narrows the recorded scope. Entries outside the requested scope are rejected.
- **Precomputed SIA or `resolution_state`**: pass `sia=` (single-cell) or
  `resolution_state=` (single specification, state-keyed mapping, cell-keyed
  mapping, or callable) at plan or collect time to skip SIA shards.
- **Memory stratification**: every shard requests memory sized to its largest
  purview repertoire (floored by `request_memory`), keeping small work in
  small-memory slots.
- With `ordering="bottleneck_first"`, each stride tries partitions severing
  the fewest present connections first. After a zero, it can skip partitions
  later in the original enumeration. Earlier ones still need evaluation so
  the merge can apply the {ref}`early stop <tie-early-stop>` in the original
  order. Reordering can increase the work even on sparse substrates.
- Each stride stores two minimum scores for the margin. Output size also
  depends on the retained ties, prefix contenders and runner-up candidates.
  If every partition ties, the number of retained ties grows linearly with
  the number of partitions.

Collection merges shards with exact tie preservation and writes
`scope_report.json`:

```python
ces = camp.collect_one()           # single-cell unwrap
report = camp.scope_report()       # single-cell ScopeReport

# For multi-cell CES campaigns:
sweep_result = camp.collect()      # SweepResult
reports = camp.scope_reports()     # dict[CellKey, ScopeReport]
```

The **scope report** ({class}`~pyphi.campaign.ScopeReport`) records
`mechanisms_computed`, `mechanisms_admitted`, `mechanisms_connected`,
`mechanisms_possible`, `resolved_distinctions`, `missing_groups`, and
`sia_mode`. Use `sum_phi_r_observed` for the measured $\Sigma\varphi_r$.
`sum_phi_r_lower` is populated only when the campaign certifies a valid lower
bound for the full result at the same exact specified state (e.g., `UPPER_BOUND`
SIAs withhold `sum_phi_r_lower`). The measured upper bounds `sum_phi_r_upper`
and `big_phi_upper` apply only to the collected distinctions (`upper_target`).

## When one fat node beats a sharded campaign

For a sparse, scoped, mid-size system (tens of units, mechanism order capped),
the alternative to sharding is one job per state running the whole scoped
analysis with native parallelism (`request_cpus = 32`, `pyphi.config.parallel =
True`). Prefer the fat-node pattern when:

- the shard count at your budget is large (thousands) while one state's whole
  analysis fits comfortably inside one slot's memory and wall-time window; or
- most shards' memory requests approach the whole-analysis footprint anyway.

Prefer sharding when a single state cannot finish in one slot, when big-memory
slots are scarce (stratified shard requests keep small work in small slots), or
when you want per-shard retry granularity on a busy pool.
