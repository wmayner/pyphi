# Divide a computation into jobs

A **campaign** is a folder that contains a computation divided into tasks. Each task writes
its own result file. You can stop and resume at any time, run the tasks on your computer or
on a cluster, and combine the results at the end.

Use a campaign if a computation takes longer than you want to keep a single process running, or
if you have access to a cluster. For shorter runs, `parallel=True` is sufficient
({doc}`parallel`).

## Plan, run, and collect

This example analyzes all states of two small networks:

```python
from pyphi import examples
from pyphi.campaign import Campaign

plan = Campaign.sweep(
    {
        "grid": examples.iit3_2014_fig4_substrate(),
        "basic": examples.basic_substrate(),
    },
    states="all",
    jobs=3,
)
print(plan)

camp = plan.write("my-campaign")
```

{meth}`Campaign.sweep <pyphi.campaign.Campaign.sweep>` takes the same arguments as
{func}`pyphi.sweep` ({doc}`sweep`). `print(plan)` shows the number of tasks, how much CPU time
they need, and how much memory they request. Nothing has been computed yet, so you can adjust
the plan until it looks right. `write` then creates the folder.

Now run the tasks and collect the results. You can do this later or in a separate process:

```python
from pyphi.campaign import Campaign, LocalBackend

camp = Campaign.open("my-campaign")
camp.run(task_ids=[0])             # one task, as a test
camp.run(LocalBackend(workers=4))  # all others, four at a time
results = camp.collect()
```

`collect` returns the same {class}`~pyphi.SweepResult` as `pyphi.sweep`. If the program is
interrupted, run it again; completed tasks are skipped.

## Choose the size of the tasks

By default, each system and state is one task. That is too fine-grained if each takes only a
few seconds, because starting a job adds overhead. There are two ways to group them:

- `jobs=100` creates at most 100 tasks of roughly equal estimated duration.
- `seconds_per_job=3600` creates tasks of roughly one hour on a single core:

```python
plan = Campaign.sweep(substrate, states="all", compute=None, seconds_per_job=3600)
```

The times are estimates ({doc}`estimate-cost`). Once a few tasks have finished,
`camp.calibrate()` compares the estimates with the actual runtimes. If its `ratio` is 2, the
tasks took twice as long as estimated. To target one-hour tasks on the same machines, divide by
the ratio when planning the next campaign:

```python
ratio = camp.calibrate().ratio
plan = Campaign.sweep(substrate, states="all", compute=None, seconds_per_job=3600 / ratio)
```

Each task requests 4 GB of memory unless you set `request_memory`. The plan warns you about
analyses estimated to take longer than a day. You can change this threshold with `warn_above`,
specified in seconds.

## Run on a cluster

Write the job files into the campaign folder and submit them from there. The jobs require the
version of PyPhi that planned the campaign, and you should collect the results with that
version as well.

### HTCondor

```python
from pyphi.campaign import HTCondorBackend

camp.stage(HTCondorBackend(container_image="pyphi.sif", auto_memory_retry=True))
```

Then run `condor_submit pyphi.sub` in the folder. The jobs run in a container. {doc}`chtc`
shows how to build it, with a complete example. `auto_memory_retry` automatically retries a job
with more memory if it runs out.

### Slurm

```python
from pyphi.campaign import SlurmBackend

camp.stage(SlurmBackend(partition="shared", time="04:00:00"))
```

Then run `sbatch pyphi.sbatch` in the folder. The compute nodes need access to this folder.
If there are more than 1,000 tasks, `camp.stage` prints the commands to run instead, because
Slurm limits the size of a job array.

If your cluster allocates only whole nodes, pass a setting such as `cpus_per_task=32`. Each
task then uses that many worker processes.

### Dask

If you have a Dask cluster, pass its client. You need the `cluster` extra
({doc}`/platforms`):

```python
from pyphi.campaign import DaskBackend

camp.run(DaskBackend(client))
```

### Check progress and retry failed tasks

| Call | What it does |
| --- | --- |
| `camp.status()` | Counts completed, failed, and pending tasks. |
| `camp.errors()` | Returns the error message of each failure. |
| `camp.metrics()` | Returns a table with the runtime and memory usage of each task. |
| `camp.collect(partial=True)` | Collects completed results. In a divided structure, $\varphi_s$ is NaN until its search finishes. |

To retry failed or missing tasks, submit again. On HTCondor, call `camp.sync()` first to
update the task list. On Slurm, call `camp.stage(...)` again.

The same commands are available from the command line, such as `pyphi-campaign status my-campaign`.
Run `pyphi-campaign --help` to list them.

## Run your own function

{meth}`Campaign.map <pyphi.campaign.Campaign.map>` applies any function to a list of items:

```python
from pyphi.campaign import Campaign
from my_analysis import score_perturbation

plan = Campaign.map(
    score_perturbation,
    items=perturbations,
    shared={"substrate": substrate},
    jobs=64,
)
```

This calls `score_perturbation(item, substrate=substrate)` for each item. `collect` returns
the values in the order of the items.

PyPhi does not know how long your function takes, so each task receives roughly the same number
of items. If some items take longer than others, pass the estimated runtime in seconds for each
item as `weights`. The tasks will then have roughly equal duration, and you can use
`seconds_per_job` instead of `jobs`.

The function must live in a module that the jobs can import, not in a notebook. If the module
is a local file, include it with `HTCondorBackend(code_files=["my_analysis.py"])` or
`SlurmBackend(code_files=["my_analysis.py"])`. If you modify the file later, create a new
campaign so that all results come from the same code.

Running a campaign invokes the function named in its folder, so run only campaigns from sources
you trust. Opening a campaign and collecting its results executes no code from the folder.

## Divide one large structure

A sweep cannot divide the analysis of a single system, whereas
{meth}`Campaign.ces <pyphi.campaign.Campaign.ces>` can. It distributes the system's mechanisms
and, if necessary, their purviews and partitions:

```python
plan = Campaign.ces(
    substrate,
    states=(1, 0, 0),
    scope=pyphi.CESScope.up_to_order(2),
    seconds_per_job=3600,
)
camp = plan.write("structure")
camp.run()

ces = camp.collect_one()
```

The `scope` is optional and limits the analysis to part of the structure
({doc}`large-systems`). `camp.scope_report()` then reports how much of the structure was
computed and what bounds on Φ follow from it.

If a single machine with many cores can finish the structure in time, using `parallel=True` is
simpler.

:::{dropdown} What the folder contains

| File or folder | Contents |
| --- | --- |
| `manifest.json` | The plan: all tasks, their estimated runtimes, the settings, and the PyPhi version |
| `substrates/`, `tasks/` | Input files for each task |
| `outputs/` | One result file per completed task |
| `logs/` | Output from the cluster scheduler and tasks |
| `remaining.txt` | Tasks to run in the next submission, along with their requested memory. You can edit the memory values here. |
| `pyphi.sub`, `pyphi.sbatch` | The job files for HTCondor and Slurm |

An existing folder is never overwritten.
:::

## Where to go next

- {doc}`chtc`: a complete example with HTCondor.
- {doc}`estimate-cost`: find out how long an analysis takes before you plan it.
- {mod}`pyphi.campaign`: all methods and options.
