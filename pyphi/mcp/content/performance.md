# Large and long analyses

PyPhi computes exact values, and the work grows faster than exponentially with the number of
units. Find out whether an analysis is practical before you start it.

## What is practical

One processor core finishes these within minutes, with the default settings:

| Analysis | Units |
| --- | --- |
| φₛ of one system (`compute="sia"`) | 16 |
| The complete structure of one system: distinctions, relations and Φ | 8 |
| All complexes of a network (`substrate.complexes(state)`) | 12 |
| Φ of one system under IIT 3.0 | 5 |

What counts is the size of the *system*. The network around it can be much larger. Each
additional unit makes an analysis two to four times longer, and under IIT 3.0 about 15 times.

## Estimate first

Use `estimate_cost`, or `pyphi.estimate_analysis` in Python, with the same arguments as the
analysis. It takes a few seconds and computes no φ. Then tell the user what to expect.

- `total_estimated_cpu_seconds` (in Python, `estimated_seconds`) is the time on one core. For
  φₛ it is usually right within a factor of three. For a structure it is usually too high,
  often by a factor of ten or more, because PyPhi can skip many purviews that the estimate
  counts. Use it to tell seconds from days.
- If `walk_capped` is true, the counting stopped early, and the numbers are lower bounds that
  can be far too low. In Python, raise `limit`.
- Ties are not included. If a symmetric system specifies several states equally well, even
  φₛ can take longer than estimated.

`analyze` refuses work that could take hours: a complete analysis from about 7 binary units,
and φₛ alone from 17. Pass `confirm_large=true` only if the user agrees after seeing the
estimate. IIT 3.0 for 5 or 6 units isn't refused, although it takes minutes or hours.

## Make it faster

These keep the result exact:

- **Compute less.** `compute="sia"` gives φₛ alone, and `compute="distinctions"` the
  distinctions alone.
- **Analyze fewer units** with `subset`.
- **Give the connections** (`cm=`). Without them, PyPhi treats every unit as a possible input
  to every other.
- **Use several cores** (`get_iit_reference("parallelization")`), or a cluster
  (`get_iit_reference("campaigns")`). Ten times as many cores allow one or two more units.

Keep the default settings for partitions and relations. The other ones are slower, and other
partitions define a different quantity.

## Larger systems

For a system beyond these sizes, something has to be given up. Say so when you report the
result.

- **A part of the structure.** `scope` limits the mechanisms and purviews, for example to
  mechanisms of at most two units: `pyphi.CESScope.up_to_order(2)`, or
  `{"mechanisms": {"max_order": 2}}` in the tools. φₛ is unaffected. Φ is then the Φ of the
  part that was computed. It is a lower bound on the complete Φ only if
  `ces.big_phi_is_lower_bound` is true. If the network has a `cm`, limit purviews only with
  `max_order` or `within`: with the other limits, PyPhi can miss distinctions.
- **An approximate φₛ.** `mip_search="UPPER_BOUND"` looks for a good partition instead of
  going through all of them. It works for 100 units and more if each has few inputs. **It can
  miss the minimum partition, and it doesn't say when.** In our tests on systems with φₛ > 0,
  that happened in 4% of fully connected systems and in 14% of systems with three inputs per
  unit. Report such a value as an approximation. `sia.phi` is not a bound in either direction.
- **A large network.** With `build_sparse_substrate`, or `pyphi.Substrate.from_factors` in
  Python, each unit needs a table over its own inputs only. A small system in a network of 100
  units takes about as long as the same system on its own.

## Memory

PyPhi's caches stop growing when the process uses half of the available memory. In a container
or a cluster job, that is the memory of the job. If memory runs out anyway, use fewer worker
processes, lower `memory_ceiling_percentage`, set `memory_ceiling_bytes`, or, for many systems
in a row, set `clear_system_caches_after_computing_sia = True`. `pyphi.cache.info()` shows what
the caches contain, and `pyphi.cache.clear_all()` empties them.

## Keep what is finished

An analysis that is stopped can't be continued. So divide long work into parts, and save each
one when it is finished.

- **Many analyses:** `pyphi.config.disk_cache_results = True` saves the results of `analyze`,
  `sweep`, `system.sia()` and `system.ces()` in the folder `__pyphi_cache__`. If the script is
  started again, the finished ones are loaded from there. This has no effect on
  `substrate.complexes` and `compute="distinctions"`. Ask the user first, because it writes
  files.
- **Your own loop:** save each result to a file of its own, and skip those that exist:

  ```python
  folder = pathlib.Path("results")
  folder.mkdir(exist_ok=True)

  for state in states:
      path = folder / f"state-{''.join(map(str, state))}.json"
      if not path.exists():
          pyphi.save(pyphi.analyze(substrate, state), path)
  ```

- **One large structure, or a cluster:** a campaign divides the work into tasks that each
  write a file (`get_iit_reference("campaigns")`).
