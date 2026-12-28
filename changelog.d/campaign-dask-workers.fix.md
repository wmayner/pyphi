If a Dask worker stops during a campaign, for example because its memory ran
out, only the task that it was computing can fail. Before, the network could be
lost with the worker, and all the remaining tasks failed. Results that were
saved are no longer kept in the memory of the workers.
