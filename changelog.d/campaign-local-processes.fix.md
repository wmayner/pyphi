A local campaign goes on if the process of a task is killed, for example because
memory ran out. The task counts as failed, and `Campaign.errors()` gives the exit
code. Before, `run()` raised an error and stopped at the same task again each
time. If only one task was left, it ran in your own session and could end it.

An interrupted run now stops its other tasks, and `joblib.Parallel` works after a
local campaign.

`Campaign.run` raises an error if `workers`, `mode` or `progress` is combined with
a backend object. They were ignored. `progress` also applies to `"dask"`.
