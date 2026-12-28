A grain search with `parallel=True` now also builds the candidate systems in the
worker processes, which usually takes longer than computing φₛ. With four workers, a
search that takes more than a few seconds in one process takes about half as long,
where the workers used to save less than a sixth of the time. The default `chunksize`
of `parallel_macro_system_evaluation` is now 16 instead of 64.
