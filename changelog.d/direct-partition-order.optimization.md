Compute ordinary enumeration order for separable mechanism MIP candidates and
exact system-MIP partitions directly via shared linear partition keys
(`pyphi.partition._k_partition_key`), removing target-side partition tables
built solely for ordering, and replace `last_partition` enumeration with a
closed form. Eliminates major cold-start and peak-memory overhead (3→10 cold
cause `1,153 ms → 45 ms`, `+40 → 2.5 MiB` peak; 9→7 public cause `87.59 s → 25 ms`),
preserving exact partition order across all joint and system partitions.
