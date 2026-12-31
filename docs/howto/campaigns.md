# Divide a computation into jobs

A **campaign** is a folder that contains a computation divided into tasks. Each task writes
its own result file. You can stop and continue at any time, run the tasks on your computer or
on a cluster, and put the results together at the end.

Use a campaign if a computation takes longer than you want to keep one program running, or if
you have a cluster. For shorter ones, `parallel=True` is enough ({doc}`parallel`).

## Plan, run and collect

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
they need and how much memory they request. Up to here nothing has been computed, so you can
change the plan until it looks right. `write` then creates the folder.

Now run the tasks and collect the results. You can do this later, or in another program:

```python
from pyphi.campaign import Campaign, LocalBackend

camp = Campaign.open("my-campaign")
camp.run(task_ids=[0])             # one task, as a test
camp.run(LocalBackend(workers=4))  # all others, four at a time
results = camp.collect()
```

`collect` returns the same {class}`~pyphi.SweepResult` as `pyphi.sweep`. If the program is
interrupted, run it again. Tasks that are finished are skipped.

## Choose the size of the tasks

By default, each system and state is one task. That is too fine if each takes only seconds,
because starting a job takes time as well. There are two ways to combine them:

- `jobs=100` makes at most 100 tasks that take about equally long.
- `seconds_per_job=3600` makes tasks of about an hour on one core:

```python
plan = Campaign.sweep(substrate, states="all", compute=None, seconds_per_job=3600)
```

The times are estimates ({doc}`estimate-cost`). Once a few tasks have finished,
`camp.calibrate()` compares them with the time that these tasks took. If its `ratio` is 2, they
took twice as long as estimated. To get tasks of about an hour on the same machines, divide by
the ratio when you plan the next campaign:

```python
ratio = camp.calibrate().ratio
plan = Campaign.sweep(substrate, states="all", compute=None, seconds_per_job=3600 / ratio)
```

Each task requests 4 GB of memory unless you set `request_memory`. The plan warns you about
analyses that are estimated to take longer than a day. You can change this limit with
`warn_above`, also in seconds.

## Run on a cluster

Write the job files into the campaign's folder, and submit them from there. The jobs need the
version of PyPhi that planned the campaign. Collect the results with that version too.

### HTCondor

```python
from pyphi.campaign import HTCondorBackend

camp.stage(HTCondorBackend(container_image="pyphi.sif", auto_memory_retry=True))
```

Then run `condor_submit pyphi.sub` in the folder. The jobs run in a container. {doc}`chtc`
shows how to build it, with a complete example. `auto_memory_retry` gives a job more memory if
it ran out.

### Slurm

```python
from pyphi.campaign import SlurmBackend

camp.stage(SlurmBackend(partition="shared", time="04:00:00"))
```

Then run `sbatch pyphi.sbatch` in the folder. The compute nodes need access to this folder.
If there are more than 1,000 tasks, `camp.stage` prints the commands to run instead, because
Slurm limits the size of a job array.

If your cluster only gives out whole nodes, add for example `cpus_per_task=32`. Each task then
uses that many processes.

### Dask

If you have a Dask cluster, pass its client. You need the `cluster` extra
({doc}`/platforms`):

```python
from pyphi.campaign import DaskBackend

camp.run(DaskBackend(client))
```

### Check progress and repeat failed tasks

| Call | What it does |
| --- | --- |
| `camp.status()` | Counts the tasks that are done, failed and pending. |
| `camp.errors()` | Returns the error message of each failure. |
| `camp.metrics()` | Returns a table with the time and memory of each task. |
| `camp.collect(partial=True)` | Collects what is finished. In a divided structure, $\varphi_s$ is NaN until the search for it has finished. |

To run the tasks that failed or are missing, submit again. On HTCondor, call `camp.sync()`
first, which updates the list of tasks. On Slurm, call `camp.stage(...)` again.

The same commands exist for the shell, such as `pyphi-campaign status my-campaign`.
`pyphi-campaign --help` lists them.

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

PyPhi doesn't know how long your function takes, so each task gets about the same number of
items. If some items take longer than others, give the seconds for each as `weights`. The tasks
then take about equally long, and you can use `seconds_per_job` instead of `jobs`.

The function must be in a module that the jobs can import, not in a notebook. If the module is
your own file, send it along with `HTCondorBackend(code_files=["my_analysis.py"])` or
`SlurmBackend(code_files=["my_analysis.py"])`. If you change the file later, write a new
campaign, so that all results come from the same code.

Running a campaign calls the function that its folder names, so run only campaigns of people
you trust. Opening a campaign and collecting its results runs no code from the folder.

## Divide one large structure

A sweep can't divide the analysis of a single system.
{meth}`Campaign.ces <pyphi.campaign.Campaign.ces>` can. It distributes the mechanisms of the
system, and if necessary their purviews and partitions:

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

The `scope` is optional, and limits the analysis to a part of the structure
({doc}`large-systems`). `camp.scope_report()` then says how much of the structure was computed
and which limits on Φ follow from it.

If one computer with many cores can finish the structure in time, use `parallel=True` there
instead, which is simpler.

:::{dropdown} What the folder contains

| File or folder | Contents |
| --- | --- |
| `manifest.json` | The plan: all tasks, their estimated time, the settings and the version of PyPhi |
| `substrates/`, `tasks/` | The input of the tasks |
| `outputs/` | One result file for each finished task |
| `logs/` | What the cluster's scheduler and the tasks printed |
| `remaining.txt` | The tasks that the next submission runs, with the memory they request. You can change the memory here. |
| `pyphi.sub`, `pyphi.sbatch` | The job files for HTCondor and Slurm |

An existing folder is never overwritten.
:::

## Where to go next

- {doc}`chtc`: a complete example with HTCondor.
- {doc}`estimate-cost`: find out how long an analysis takes before you plan it.
- {mod}`pyphi.campaign`: all methods and options.
