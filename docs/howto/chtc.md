# Run PyPhi at CHTC

This guide is for the HTC system of UW–Madison's
[Center for High Throughput Computing](https://chtc.cs.wisc.edu) (CHTC), which runs jobs with
HTCondor. You need a CHTC account with a folder in `/staging`, and PyPhi on your own computer
({doc}`/getting-started/index`). If you haven't submitted jobs at CHTC before, begin with
[CHTC's introduction](https://chtc.cs.wisc.edu/uw-research-computing/htc-roadmap).

There are two ways to compute there:

- **A campaign** divides the work into many jobs. Use it for many analyses, or for one that
  takes longer than three days.
- **One job with several cores** is simpler, if the analysis finishes within three days.

Both need a container image with PyPhi, which you build once. In the commands below, replace
`netid` with your NetID, `n` with its first letter, and `ap2001` with your access point.

## Build the container image

Save this as `pyphi.def` on the access point:

```
Bootstrap: docker
From: python:3.13-trixie

%post
    python -m pip install --no-cache-dir "pyphi @ git+https://github.com/wmayner/pyphi.git@main"
```

Install the same version on your own computer. A campaign only accepts results from the version
that planned it. The branch `main` changes often. To be sure that both versions are the same,
write a commit in place of `main` in both commands.

CHTC asks you to build images in a special job, not on the access point. Save this as
`build.sub`:

```
log = build.log
transfer_input_files = pyphi.def
+IsBuildJob = True
request_cpus = 4
request_memory = 8GB
request_disk = 20GB
queue
```

Start the job with `condor_submit -i build.sub`. When it gives you a prompt, build the image,
test it and move it to `/staging`:

```bash
apptainer build pyphi.sif pyphi.def
apptainer exec -e pyphi.sif python -c "import pyphi; print(pyphi.__version__)"
mv pyphi.sif /staging/n/netid/
exit
```

:::{dropdown} Use a version of PyPhi that you changed
In your copy of the repository, run `uv build --wheel`. Copy the file that this writes to
`dist/` next to `pyphi.def`, and add its name to `transfer_input_files`. Change the definition
file like this, with the name of your file under `%files`:

```
Bootstrap: docker
From: python:3.13-trixie

%files
    pyphi-2.0.0-py3-none-any.whl /opt/

%post
    python -m pip install --no-cache-dir /opt/pyphi-*.whl
```

Install the same file on your own computer.
:::

## Run a campaign

**1. Plan it on your own computer.** This example computes the cause-effect structure of a
network of six units in each of its 64 states, in at most 20 jobs ({doc}`campaigns` explains
the options):

```python
from pyphi import examples
from pyphi.campaign import Campaign, HTCondorBackend

# Replace this example with your network
substrate = examples.iit4_2023_fig6c_substrate()

plan = Campaign.sweep(substrate, states="all", compute=None, jobs=20)
print(plan)

chtc = HTCondorBackend(
    container_image="osdf:///chtc/staging/n/netid/pyphi.sif",
    request_disk="10GB",
    auto_memory_retry=True,
    extra_submit={"requirements": "(HasCHTCStaging == true)"},
)
camp = plan.write("all-states")
camp.stage(chtc)
```

**2. Copy the folder to CHTC and submit it.**

```bash
scp -r all-states netid@ap2001.chtc.wisc.edu:
ssh netid@ap2001.chtc.wisc.edu
cd all-states
condor_submit pyphi.sub
```

`condor_watch_q` shows the progress.

**3. Copy the folder back and collect the results.**

```bash
rsync -a netid@ap2001.chtc.wisc.edu:all-states .
```

```python
camp = Campaign.open("all-states")
results = camp.collect()
```

If results are missing, `collect()` says which tasks they belong to. `camp.errors()` returns the
errors that PyPhi recorded, and the files in `logs/` show why HTCondor held or stopped a job. To
repeat these tasks, call `camp.stage(chtc)` again, which writes job files for them alone. Then
copy the folder to CHTC with `rsync -a` and submit it again.

### Choose the size of the jobs

- CHTC puts jobs on hold after 72 hours.
- If you submit more than 1,000 jobs, they should take at least five minutes each on average.
- Jobs that request little memory start sooner. Each task requests 4 GB unless you set
  `request_memory` in `Campaign.sweep`.

Begin with a small campaign, for example with two states. It shows whether the container works,
and `camp.calibrate()` then compares the time on CHTC's machines with PyPhi's estimate
({doc}`campaigns`).

## Use one job with several cores

This suits a single large structure. Save three files on the access point. `analyze.py` runs
the analysis and saves the result:

```python
import pyphi

# Replace this example with your network
substrate = pyphi.examples.iit4_2023_fig6c_substrate()
analysis = pyphi.analyze(substrate, (1, 0, 0, 0, 0, 0), parallel=True)
analysis.save("analysis.json.gz")
```

`analyze.sh` starts it:

```bash
#!/bin/bash
python analyze.py
```

`analyze.sub` describes the job:

```
container_image = osdf:///chtc/staging/n/netid/pyphi.sif
requirements = (HasCHTCStaging == true)

executable = analyze.sh
transfer_input_files = analyze.py

request_cpus = 3
request_memory = 16GB
request_disk = 10GB

log = analyze.log
error = analyze.err
output = analyze.out
queue
```

Submit it with `condor_submit analyze.sub`. PyPhi uses the cores that the job requested. When
the job is done, HTCondor copies `analysis.json.gz` back to the folder from which you submitted
it, and `pyphi.load("analysis.json.gz")` opens it.

The more cores and memory you request, the longer the job waits. CHTC
[recommends](https://chtc.cs.wisc.edu/uw-research-computing/high-memory-jobs/) fewer than 4 cores
for jobs with up to 100 GB of memory, and fewer than 8 for jobs with up to 500 GB. {doc}`parallel`
shows where more cores help.

:::{note}
PyPhi can also use a Dask cluster ({doc}`parallel`), but we don't recommend it at CHTC. The jobs
would need network connections to each other, and CHTC's documentation doesn't cover Dask.
:::

## On another HTCondor pool

The same steps work with small changes. Ask your administrators where to build the image and
where to store it. `container_image` can be a file in the campaign's folder or a URL. Leave out
`extra_submit`, which is specific to CHTC.

## Where to go next

- {doc}`campaigns`: other kinds of campaigns, and running your own functions.
- {doc}`estimate-cost`: find out how long an analysis takes before you submit it.
- {doc}`save-load`: save results and open them again.
