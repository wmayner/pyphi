Compute exact mechanism partition margins lazily in
`pyphi.formalism.iit4._mechanism_mip` using the shared `_kernels.Neighbors`
view and `_kernels.partition_margin` helper, stopping rival partition
materialization and evaluation as soon as a zero margin is established while
preserving all exact tie sets and positive margins.
