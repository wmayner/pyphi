`StateUnreachableError`, `StateUnreachableForwardsError`,
`StateUnreachableBackwardsError`, and `TransitionUnreachableError` keep
their class, state, and message when pickled or deep-copied. Raising
`TransitionUnreachableError` in a `ProcessPoolExecutor` worker no longer
breaks the pool.
