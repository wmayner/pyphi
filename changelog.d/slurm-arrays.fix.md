A campaign with more than 1,000 tasks can run on Slurm. It allows 1,000 tasks in a
job array by default, so `Campaign.submit` now submits several arrays, and
`Campaign.stage` gives a warning with the commands for this. `pyphi.sbatch` lists
its tasks itself, without a separate `slurm-<digest>.txt`. The name of the campaign
directory can have spaces. If `sbatch` or `condor_submit` fails, the error includes
the reason that they give. The jobs call `python3` unless you set
`python_executable`, and no longer try `python` as well.
