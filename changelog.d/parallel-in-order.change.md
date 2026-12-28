`pyphi.parallel.map_reduce` and `pyphi.parallel.map_fold` always keep the order of the
items, so the option `ordered` is gone. The options `shortcircuit_callback` and
`shortcircuit_callback_args` and the functions `pyphi.parallel.get`, `shortcircuit` and
`false` are gone too. To see whether a computation stopped early, look at the last result.

`chunksize` is now the largest number of items that a worker gets at a time. It is usually
less, because the items are divided into about 16 chunks for each worker. `map_reduce` used
to time the first items in the calling process to choose a size.

With `parallel=True`, `Substrate.all_sias` sends every candidate system to the workers. It
used to evaluate the first 32 in the calling process, and its progress bar left them out.

Functions such as `pyphi.formalism.iit4.sia` that take options of parallel computation accept
`parallel`, `progress`, `chunksize` and `sequential_threshold`, and no other arguments of
`map_reduce`.
