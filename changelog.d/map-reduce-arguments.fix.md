`map_reduce` and `map_fold` refuse a `parallel` that isn't a bool, such as `"no"`, which turned
parallel processing on, and a `chunksize` that isn't an integer.
