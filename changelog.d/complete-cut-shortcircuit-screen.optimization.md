Screen and confirm reducible complete cuts before invoking exact mechanism MIP
search when `shortcircuit=True` (`pyphi.formalism.iit4._mechanism_mip`),
allowing reducible pairs (such as an all-tied 10×8 `find_mip` on a specified
state, dropping from ~95 ms to 11 ms on cause and 1,055 ms to 10 ms on effect)
to return directly without running the partition search or hitting table
overflow.
