Raise the exact separable mechanism-MIP cap in
`pyphi.formalism.iit4._separable_mip` from 9 to 10 units per side
(`MAX_UNITS = 10`, covering up to 115,975 set partitions) by caching interned
block tuples, reducing terms once per target and mask, gathering rows in
4,096-row batches (`_BATCH_ROWS = 4096`), releasing per-purview bound arrays
after ordering, and rejecting source partitions where at least two blocks must
go unused (`_can_assign`) before descending. The positive-factor,
tie-resolution strategy, and `MAX_COLLECTED = 4096` candidate limits remain
unchanged.
