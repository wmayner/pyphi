Use `pyphi.parallel.map_fold` with a `Fold` to process an iterable in bounded
windows on sequential, thread, process and Dask backends. Each worker combines
its results and sends back only the combination. `FilterFold` keeps only
matching results.
