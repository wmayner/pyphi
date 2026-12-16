Add an exact subset-complement mechanism MIP search
(`pyphi.formalism.iit4._few_targets_mip`) for pairs with one or two targets
(one or two purview units on effect, or two mechanism units on cause) and up to
16 source units, solving Dinkelbach steps in `O(s 2^s)` time and `O(2^s)` space
instead of enumerating source set partitions (cutting 11→2 searches from
`38–41 s` scalar fallback to `18–22 ms` and 16→1 from `36 s` to `62–63 ms`)
while preserving exact scores, ties, and margins.
