Several threads can start their first computations, or load their first results, at the same
time. Until now, one of them could fail with a `_DeadlockError`, or with an error such as
`"IIT_4_0_2026" not found`, because PyPhi imported most of its modules only when they were
first used. `import pyphi` now takes about 0.2 seconds longer, and the first analysis is faster
by at least as much.
