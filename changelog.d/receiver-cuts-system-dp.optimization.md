Add a certified `O(n 2^n)` receiver-cut direct table in
`pyphi.formalism.iit4._system_dp` (for 3 to 16 units under default collection
caps): when a per-receiver lower-bound relaxation certifies in both directions
that every partition through the runner-up threshold either disconnects whole
receivers or spares a single external link, score those two families directly
in exact directed partition order. Solves the crowded noisy maximizer at `n=14`
(16,565 relevant rows, exceeding the 16,384 DP backtracking cap) in ~0.7 s and
`n=16` in ~4.0 s with unchanged caps while matching every ordered row, tie, and
runner-up.
