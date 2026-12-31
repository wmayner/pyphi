# Run PyPhi at CHTC

This guide is for the HTC system of UW–Madison's
[Center for High Throughput Computing](https://chtc.cs.wisc.edu) (CHTC), which runs jobs with
HTCondor. You need a CHTC account with a folder in `/staging`, and PyPhi installed on your
local computer ({doc}`/getting-started/index`). If you have not submitted jobs at CHTC before,
begin with [CHTC's introduction](https://chtc.cs.wisc.edu/uw-research-computing/htc-roadmap).

There are two ways to compute there:

- **A campaign** divides the work into many jobs. Use it for multiple analyses or for one that
  takes longer than three days.
- **One job with several cores** is simpler if the analysis finishes within three days.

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

Install the same version on your local computer. A campaign accepts results only from the
version that planned it. Because the `main` branch changes frequently, specify a commit hash in
place of `main` in both commands to ensure both versions match.

CHTC requires building images in a dedicated build job rather than on the access point. Save
this as `build.sub`:

```
log = build.log
transfer_input_files = pyphi.def
+IsBuildJob = True
request_cpus = 4
request_memory = 8GB
request_disk = 20GB
queue
```

Start the job with `condor_submit -i build.sub`. When the interactive prompt appears, build the
image, test it, and move it to `/staging`:

```bash
apptainer build pyphi.sif pyphi.def
apptainer exec -e pyphi.sif python -c "import pyphi; print(pyphi.__version__)"
mv pyphi.sif /staging/n/netid/
exit
```

:::{dropdown} Use a modified version of PyPhi
In your copy of the repository, run `uv build --wheel`. Copy the wheel written to `dist/` into
the same folder as `pyphi.def`, and add its filename to `transfer_input_files`. Update the
definition file as follows, listing your wheel filename under `%files`:

```
Bootstrap: docker
From: python:3.13-trixie

%files
    pyphi-2.0.0-py3-none-any.whl /opt/

%post
    python -m pip install --no-cache-dir /opt/pyphi-*.whl
```

Install the same wheel on your local computer.
:::

## Run a campaign

**1. Plan the campaign on your local computer.** This example computes the cause-effect
structure of a six-unit network across all 64 states in at most 20 jobs ({doc}`campaigns`
explains the options):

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

If results are missing, `collect()` identifies the missing tasks. `camp.errors()` returns the
errors that PyPhi recorded, and the files in `logs/` show why HTCondor held or stopped a job.
To retry these tasks, call `camp.stage(chtc)` again, which writes job files only for the
remaining tasks. Then copy the folder to CHTC with `rsync -a` and resubmit.

### Choose the size of the jobs

- CHTC puts jobs on hold after 72 hours.
- If you submit more than 1,000 jobs, they should take at least five minutes each on average.
- Jobs that request little memory start sooner. Each task requests 4 GB unless you set
  `request_memory` in `Campaign.sweep`.

Start with a small test campaign, such as two states. This verifies that the container works,
and `camp.calibrate()` then compares actual runtimes on CHTC machines against PyPhi's estimate
({doc}`campaigns`).

## Use one job with several cores

This approach suits a single large structure. Save three files on the access point.
`analyze.py` runs the analysis and saves the result:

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
the job completes, HTCondor transfers `analysis.json.gz` back to your submission folder, where
you can open it with `pyphi.load("analysis.json.gz")`.

The more cores and memory you request, the longer the job waits. CHTC
[recommends](https://chtc.cs.wisc.edu/uw-research-computing/high-memory-jobs/) fewer than 4 cores
for jobs with up to 100 GB of memory, and fewer than 8 for jobs with up to 500 GB. {doc}`parallel`
shows where more cores help.

:::{note}
PyPhi can also use a Dask cluster ({doc}`parallel`), but we do not recommend it at CHTC. The
jobs would require network connections to one another, and CHTC's documentation does not cover
Dask.
:::

## On another HTCondor pool

The same steps apply with minor adjustments. Ask your administrators where to build the image
and where to store it. `container_image` can be a file in the campaign folder or a URL. Omit
`extra_submit`, which is specific to CHTC.

## Where to go next

- {doc}`campaigns`: other campaign types and custom functions.
- {doc}`estimate-cost`: estimate analysis runtime before submitting.
- {doc}`save-load`: save and reload results.
