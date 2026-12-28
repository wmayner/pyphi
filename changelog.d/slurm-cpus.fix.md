With `SlurmBackend(cpus_per_task=8)`, each task now uses eight processes. The
processors were reserved, but only one was used. `pyphi-campaign run --workers 8`
does the same for a single task.
