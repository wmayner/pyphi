# Campaigns: dividing a computation into jobs

A **campaign** is a directory containing a computation split into independent tasks. Each task
writes its own result file, so the run can be paused, resumed, and moved across machines. Use a
campaign when a computation takes longer than a single process should run, or when the user has
access to a cluster. For shorter runs, local multiprocessing is simpler
(`references/parallelization.md`).

| To divide | Use |
| --- | --- |
| Many states, systems, or networks | `Campaign.sweep` |
| One large structure | `Campaign.ces` |
| Any function over a list | `Campaign.map` |

## Plan, run, collect

1. **Plan.** Estimate the work first (`pyphi.estimate_analysis`). You can inspect the plan before
   writing anything to disk:

   ```python
   from pyphi.campaign import Campaign, LocalBackend

   plan = Campaign.sweep(substrate, states="all", jobs=20)
   print(plan)                       # tasks, CPU time and memory
   camp = plan.write("my-campaign")  # the folder must not exist
   ```

2. **Run.** Test a single task first.
   - On a single machine: `camp.run(task_ids=[0])`, then `camp.run(LocalBackend(workers=4))`, or
     run `pyphi-campaign run-remaining my-campaign --workers 4` from the shell.
   - On HTCondor: `camp.stage(HTCondorBackend(container_image="pyphi.sif",
     auto_memory_retry=True))` writes the submit file. Copy the directory to the access point and
     run `condor_submit pyphi.sub` inside it.
   - On Slurm: `camp.stage(SlurmBackend(partition="shared", time="04:00:00"))`, then run
     `sbatch pyphi.sbatch` (or the commands printed by `stage` if there are more than 1,000
     tasks). Compute nodes must have access to the campaign directory. With `cpus_per_task=8`,
     each task uses eight processes.
3. **Check.** `camp.status()` counts completed, failed, and pending tasks. `camp.errors()`
   reports why tasks failed, and `camp.metrics()` reports execution times.
4. **Retry failed tasks.** On HTCondor, call `camp.sync()` and resubmit. On Slurm, call
   `camp.stage(...)` again. Completed tasks are skipped.
5. **Collect.** `Campaign.open("my-campaign").collect()` returns a `SweepResult`, and
   `collect_one()` returns the structure of a single system. With `partial=True`, both work before
   all tasks complete.

The user submits the jobs; do not connect to a cluster yourself unless explicitly asked. The guide
<https://pyphi.readthedocs.io/en/latest/howto/chtc.html> provides a complete example for the
Center for High Throughput Computing at UW–Madison, including container setup.

## Task sizing

By default, each analysis is a separate task. If individual analyses take only seconds, group them
to amortize job startup overhead; aim for tasks lasting roughly one hour.

- `jobs=100` creates at most 100 tasks of roughly equal runtime.
- `seconds_per_job=3600` targets roughly one hour per task on a single core. Because this is an
  estimate, call `camp.calibrate()` after several tasks finish to obtain the `ratio` of actual
  runtime to estimated runtime. Divide your target by this ratio: if the ratio is 2, use
  `seconds_per_job=1800` for the next campaign on the same hardware.

PyPhi cannot estimate the runtime of an arbitrary function in `Campaign.map`. Specify `jobs`, or
pass per-item runtimes in seconds via `weights`.

Each task requests 4 GB of memory by default unless `request_memory` is set.

## Dividing a single large structure

A sweep cannot split the analysis of a single system, whereas `Campaign.ces` distributes its
mechanisms and, if necessary, their purviews and partitions. With a `scope`, it computes a partial
structure (`references/performance.md`). Adding more jobs does not make arbitrarily large
structures tractable: each additional unit multiplies the computational cost.

Before interpreting a partial structure, inspect the `scope_report`:

- `resolved_distinctions` is the number of resolved distinctions, and `sum_phi_r_observed` is the
  sum of φ over the relations found.
- `sum_phi_r_lower`, when present, is a lower bound on the relation sum for the complete structure
  in the same specified state.
- Upper bounds apply only to the collected distinctions, not to the complete structure.

## Common pitfalls

- **Mismatched PyPhi versions.** Worker jobs and result collection must use the same PyPhi version
  that planned the campaign.
- **Unimportable functions.** `Campaign.map` requires a function defined in an importable module,
  not a notebook cell. Ship local modules via `code_files=["my_analysis.py"]`.
- **Jobs terminated without output.** If a job is killed before writing output, `camp.errors()`
  does not list its tasks; `camp.status()` reports them under `pending`.
- **Changes after planning.** If the code or settings change, create a new campaign so that all
  results come from identical code and configuration.
