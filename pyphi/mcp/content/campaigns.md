# Campaigns: checkpointed distributed workflows (local, HTCondor/CHTC, Slurm, Dask)

A **campaign** turns a sweep, a sharded cause-effect / distinctions analysis, or
a general Python `map` into a self-contained, checkpointed directory of
serialized tasks and atomic per-task outputs. Every task is a file and every
result is a file, so progress survives preemptions and restarts and the exact
same campaign directory runs locally (`LocalBackend`), on HTCondor / CHTC
(`HTCondorBackend`), on Slurm (`SlurmBackend`), or on Dask Distributed
(`DaskBackend`).

## Workflow

1. **Plan & Prepare**:
   - In Python: build a dry-run `CampaignPlan` via `Campaign.sweep(...)`,
     `Campaign.ces(...)`, or `Campaign.map(...)`, inspect `plan.n_tasks`,
     `plan.total_units`, `plan.estimated_cpu_seconds`, and
     `plan.memory_summary()`, then call `plan.write(directory, backend=...)`
     (or use `pyphi.campaign.prepare`, `prepare_ces`, `prepare_map`).
   - Via MCP: `prepare_campaign` and `prepare_ces_campaign`.
   - Directory layout:
     - `manifest.json` — typed, versioned manifest (axes, estimates, digests)
     - `substrates/` — each substrate serialized once
     - `tasks/task-NNNN.json.gz` — one file per worker task
     - `outputs/` — canonical outputs (`outputs/incoming/` for Condor transfers)
     - `logs/` — shared `campaign.log` and attempt-stamped `.out`/`.err`
     - `pyphi.sub` + `run_task.sh` + 3-column `remaining.txt` (`task_id, memory, input_files`) for HTCondor, or `pyphi.sbatch` for Slurm.

2. **Execute**:
   - **Local**: `camp.run(workers=4)` or `pyphi-campaign run-remaining <dir> --workers 4`.
   - **HTCondor / CHTC**: copy directory to access point and run
     `condor_submit pyphi.sub` (or `camp.submit(HTCondorBackend(...))`). Each
     job transfers only its own task file and substrate(s) via `remaining.txt`.
     Pass `code_files=[...]` to stage local Python modules on `PYTHONPATH`, and
     `retry_request_memory="16GB"` / `auto_memory_retry=True` for automatic OOM
     retries.
   - **Slurm**: `camp.stage(SlurmBackend(...))` and `sbatch pyphi.sbatch`.
   - **Dask**: `camp.run(DaskBackend(client))` scatters substrates/shared once
     and checkpoints outputs on the coordinator without a shared filesystem.

3. **Monitor, sync, and diagnose**:
   - `campaign_status` / `camp.status()` is **strictly read-only** (no locks or
     file rewrites) and reports `done`, `failed`, `pending`, and unsynced
     `incoming` transfers.
   - `camp.sync()` (or `campaign_status(..., sync=True)` / `pyphi-campaign sync`)
     atomically promotes completed incoming transfers and refreshes
     `remaining.txt` so resubmission is simply `condor_submit pyphi.sub` again.
   - `campaign_errors` / `camp.errors()` returns structured `TaskError` records
     with tracebacks; `campaign_metrics` / `camp.metrics()` and
     `camp.calibrate()` report per-task timing/cache telemetry and empirical
     `seconds_per_unit` for your hardware.

4. **Collect**:
   - `camp.collect()` validates and loads every output in one pass, always
     returning `SweepResult` for `sweep` and `ces` campaigns, or `list` for
     `map` campaigns. Use `camp.collect_one()` to unwrap a single-cell /
     single-item result directly. Pass `partial=True` to collect completed
     tasks when others are still pending or failed.
   - Via MCP: `collect_campaign` registers the result handle for `inspect` and
     returns `scope_report` (single-cell CES) or `scope_reports` (multi-cell
     CES).

## Packing and admission control

Cells are weighted by solver-aware `estimate_analysis` counts (including
`system_partition_units` for DP and `UPPER_BOUND` searches). Pass `jobs=K` to
pack into `K` cost-balanced tasks, or `units_per_job=X` to target `X` work
units per task; with neither, each cell is its own job. A work unit is one
mechanism partition, and a purview evaluation counts for 100
(`pyphi.cost.PURVIEW_EVALUATION_UNITS`). `pyphi.cost.units_for_runtime(seconds)`
converts a runtime target to units at reference `SECONDS_PER_UNIT`; after a
pilot run, `camp.calibrate().units_for_runtime(seconds)` re-derives the budget
for your actual hardware. Any cell or shard exceeding `infeasible_threshold`
triggers a warning (or error with `strict=True`).

## Failure model

Each task writes one output document with per-entry outcomes (`ok`, `skipped`,
or `error` with full traceback), including pre-execution setup errors so a
single broken node never breaks monitoring. Outputs are published atomically
with locks under `outputs/.locks/`, every replaced attempt is preserved under
`attempt-N`, and a failed retry never overwrites an existing canonical success.

## Scoped CES and distinctions campaigns

`Campaign.ces` (`prepare_ces` / `prepare_ces_campaign`) shards a scoped
cause-effect structure — or unfiltered distinctions (`compute="distinctions",
congruent=False`) — across mechanisms → purview ranges → partition strides to
meet `units_per_job`. Scopes (`pyphi.CESScope`, also usable as JSON dicts in
MCP tools) constrain mechanisms and purviews without changing partition sweeps.
Disconnected mechanisms (mathematically proven φ = 0) are pruned at planning
time; DP, `UPPER_BOUND`, and IIT 3.0 SIAs run as whole tasks rather than
strided sweeps; every shard requests memory sized to its largest purview
repertoire; and `ordering="bottleneck_first"` uses exact index-bounded pruning
to cut evaluations on sparse substrates without altering results.

Collection writes `scope_report.json` (`camp.scope_report()` for single-cell,
`camp.scope_reports()` for multi-cell). `mechanisms_admitted` is the exact
combinatorial count matching the scope, `mechanisms_connected` is the
connectivity-pruned subset scheduled into shards, `mechanisms_computed` is the
resolved count, and `resolved_distinctions` is the retained distinction count.
Use `sum_phi_r_observed` for the measured Σφ_r; `sum_phi_r_lower` is populated
only when the campaign certifies a valid lower bound for the full exact result
at the same specified state. Upper bounds on Σφ_r and Φ cover only the
collected distinctions.
