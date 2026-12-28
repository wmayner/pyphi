A task of a campaign whose input files are damaged or changed counts as failed,
with the reason in `Campaign.errors()`, and the other tasks run. Before, a local
run or a run on Dask stopped with an exception.
