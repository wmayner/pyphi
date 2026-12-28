# Campaigns: dividing a computation into jobs

A **campaign** is a folder that contains a computation divided into tasks. Each task writes a
result file of its own, so the work can be stopped, continued and moved. Use a campaign if a
computation takes longer than one program should run, or if the user has a cluster. For
anything shorter, several cores are simpler (`get_iit_reference("parallelization")`).

| | Tool | Python |
| --- | --- | --- |
| Many states, systems or networks | `prepare_campaign` | `Campaign.sweep` |
| One large structure | `prepare_ces_campaign` | `Campaign.ces` |
| Any function over a list | – | `Campaign.map` |

## Plan, run, collect

1. **Plan.** Estimate the work first (`estimate_cost`). The tools then write the folder. In
   Python, you can look at the plan before anything is written:

   ```python
   from pyphi.campaign import Campaign, LocalBackend

   plan = Campaign.sweep(substrate, states="all", jobs=20)
   print(plan)                       # tasks, CPU time and memory
   camp = plan.write("my-campaign")  # the folder must not exist
   ```

2. **Run.** Try one task first.
   - On one computer: `camp.run(task_ids=[0])`, then `camp.run(LocalBackend(workers=4))`, or
     `pyphi-campaign run-remaining my-campaign --workers 4` in a shell.
   - On HTCondor: the folder that the tools write contains the job file. In Python,
     `camp.stage(HTCondorBackend(container_image="pyphi.sif", auto_memory_retry=True))` writes
     it. Copy the folder to the access point and run `condor_submit pyphi.sub` in it.
   - On Slurm: `camp.stage(SlurmBackend(partition="shared", time="04:00:00"))`, then
     `sbatch pyphi.sbatch`, or the commands that `stage` prints if there are more than 1,000
     tasks. The compute nodes need access to the folder. With `cpus_per_task=8`, each task uses
     eight processes.
3. **Check.** `campaign_status` counts the tasks that are done, failed and pending.
   `campaign_errors` shows why tasks failed, and `campaign_metrics` how long they took. In
   Python: `camp.status()`, `camp.errors()`, `camp.metrics()`.
4. **Repeat what failed.** On HTCondor, call `campaign_status` with `sync=true` (or
   `camp.sync()`), then submit again. On Slurm, call `camp.stage(...)` again. Finished tasks are
   skipped.
5. **Collect.** `collect_campaign` returns a handle for `inspect` and `plot`. In Python,
   `Campaign.open("my-campaign").collect()` returns a `SweepResult`, and `collect_one()` the
   structure of a single system. With `partial=True`, both work before all tasks are finished.

The user submits the jobs. Don't connect to a cluster yourself unless you are asked to. The
guide <https://pyphi.readthedocs.io/en/latest/howto/chtc.html> has a complete example for the
Center for High Throughput Computing at UW–Madison, including the container.

## The size of the tasks

By default, each analysis is one task. If each takes only seconds, combine them, because
starting a job takes time too. Aim for tasks of about an hour.

- `jobs=100` makes at most 100 tasks that take about equally long.
- `seconds_per_job=3600` makes tasks of about an hour on one core. This is only an estimate.
  After a few tasks have finished, `campaign_metrics` or `camp.calibrate()` gives the `ratio` of
  the time that they took to the estimate. Divide by it: if the ratio is 2, use
  `seconds_per_job=1800` for the next campaign on the same machines.

PyPhi can't estimate the time of a function in `Campaign.map`. Use `jobs`, or give the seconds
for each item as `weights`.

A task asks for 4 GB of memory unless you set `request_memory`.

## One large structure

A sweep can't divide the analysis of a single system. `prepare_ces_campaign` can: it
distributes the mechanisms and, if necessary, their purviews and partitions. With a `scope`, it
computes a part of the structure (`get_iit_reference("performance")`). More jobs don't make
every structure possible: each additional unit multiplies the work.

When you explain a part of a structure, read the `scope_report` first:

- `resolved_distinctions` is the number of distinctions, and `sum_phi_r_observed` the sum of φ
  of the relations that were found.
- `sum_phi_r_lower` is a lower bound for the complete structure in the same specified state, if
  it has a value.
- The upper bounds are for the distinctions that were collected, not for the complete
  structure.

## What often goes wrong

- **Different versions of PyPhi.** The jobs need the version that planned the campaign.
  Collect the results with that version too.
- **Functions that the jobs can't import.** `Campaign.map` needs a function from a module, not
  from a notebook. Send your own file along with `code_files=["my_analysis.py"]`.
- **A job that leaves no output**, for example because it was stopped. `camp.errors()` doesn't
  list its tasks. `camp.status()` has them under `pending`.
- **Changes after planning.** If the code or the settings change, write a new campaign, so
  that all results come from the same ones.
