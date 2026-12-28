PyPhi goes through the partitions of a mechanism in another order. If several of them tie
for the minimum, or if φ is 0, a result can therefore show another one than before.
`partition_ties` lists all that tie. φ is the same.

`pyphi.partition` no longer has `k_partitions` (use `pyphi.combinatorics.set_partitions`),
`bipartition_indices`, `directed_bipartition_indices`, `directed_tripartition_indices`,
`bipartition_of_one` and `reverse_elements`. The functions that split a sequence itself, such as
`bipartition` and `directed_bipartition`, stay.
