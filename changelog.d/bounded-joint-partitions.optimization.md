Add keyword-only `max_blocks` pruning to `pyphi.combinatorics.set_partitions`
(re-exported as `pyphi.partition.partitions`) so `all_joint_partitions` stops
generating mechanism partitions with more than `len(purview) + 1` blocks
(cutting an 11-unit mechanism over a 1-unit purview from ~2,150 ms to ~21 ms),
and deduplicate `JointPartitionTable`'s binary cut-weight reciprocals into a
single `inv_binary_max_phi` array computed via `np.bitwise_count` without
allocating `2^n` subset lookup tables.
