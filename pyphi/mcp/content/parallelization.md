# Using several cores

PyPhi uses one core unless you tell it to use more. More cores make long analyses faster. They
never change a result. Nothing extra has to be installed.

## Turn it on

- **For one analysis:** `analyze(..., parallel=true)` in the tools, or
  `pyphi.analyze(..., parallel=True)` in Python.
- **For everything that follows:** the tool `configure_parallel(enable=true)`, or
  `pyphi.config.parallel = True`, which is the master switch. For one block of code, use
  `with pyphi.config.override(parallel=True):`.

PyPhi then uses all cores that it may use. On a shared computer, set a limit: `workers=8` in the
tools, `pyphi.config.parallel_workers = 8` in Python.

`sweep`, `analyze_trajectory`, `optimize`, `landscape_section`, `phi_posterior` and
`substrate.complexes` accept `parallel=True` too. A script doesn't need an
`if __name__ == "__main__":` line, because PyPhi starts its processes with loky.

## When it helps

| Computation | What is divided |
| --- | --- |
| Structure of one system | Its mechanisms |
| Cause or effect of one mechanism | Its purviews, in a system of at least 9 units, or 7 under IIT 3.0 |
| All complexes of a network | The candidate systems |
| A sweep, trajectory, landscape, optimization or posterior | The states, parameters or networks |
| Search over grains | The candidate systems |
| φₛ of one system under IIT 4.0 | Nothing. It is computed on one core. |
| Φ of one system under IIT 3.0 | Its partitions |

In our tests, eight cores computed the structure of 7 units in 4 seconds instead of 18, and five
cores computed Φ of 5 units under IIT 3.0 in 34 seconds instead of 156. Only the outermost part is
divided. In a parallel sweep, each analysis runs on one core.

A small computation isn't faster, because starting the processes takes longer. PyPhi therefore
divides the work only above a threshold. More cores don't make a much larger system possible:
ten times as many allow one or two more units. The limits of `analyze` don't change either.

## The levels

A level is a part of the computation that can be divided. It has a name for the tools
(`parallel=["distinctions"]`, `configure_parallel(levels=[...])`) and a setting in Python.

| Level | Setting | Divides | On by default | Threshold |
| --- | --- | --- | --- | --- |
| `distinctions` | `parallel_distinction_evaluation` | Mechanisms | yes | 16 |
| `complexes` | `parallel_complex_evaluation` | Candidate systems | yes | 32 |
| `macro_systems` | `parallel_macro_system_evaluation` | Candidate macro systems | yes | 16 |
| `partitions` | `parallel_partition_evaluation` | Partitions of a system, where they are evaluated one by one | yes | 64, or 8 under IIT 3.0 |
| `purviews` | `parallel_purview_evaluation` | Purviews of a mechanism | yes | 256, or 64 under IIT 3.0 |
| `mechanism_partitions` | `parallel_mechanism_partition_evaluation` | Partitions of a mechanism | no | 8192 |
| `relations` | `parallel_relation_evaluation` | Relations, if they are listed | no | 8192 |

"On by default" applies once parallel work is turned on. Leave the last two off: their items are
so small that sending them to other processes takes longer than doing them.

Each setting is a dictionary with the keys `parallel`, `sequential_threshold` (with fewer items,
one core does everything), `chunksize` (how many items a process gets at a time, at most) and
`progress`. Keys that you leave out keep their values.

## Your own functions

`pyphi.parallel.map_reduce(function, items)` calls a function for each item and returns the
list of results in the same order. `pyphi.parallel.map_fold` combines the results as they
arrive, for when they are too many to keep. For states and subsets, use `pyphi.sweep`.

## Several computers

Use a campaign (`get_iit_reference("campaigns")`). With a Dask cluster, create a
`distributed.Client` and set `pyphi.config.parallel_backend = "dask"`. This needs the `cluster`
extra.
