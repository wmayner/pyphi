In a Slurm or HTCondor job, `memory_ceiling_percentage` now refers to the memory of
the job, and on a Dask worker to the limit of the worker, even if the system
enforces no limit. This replaces a rule for the caches of campaign tasks that did
not apply to sweeps and maps. With it, a Slurm task could be told another amount
than its job had. The processes of a local campaign share the memory of the
computer.

`SlurmBackend` requests the memory given in `remaining.txt`, also if you have
changed it there, and accepts sizes such as `"1.5GB"`. The function
`pyphi.cost.shard_cache_budget_bytes` is gone.
