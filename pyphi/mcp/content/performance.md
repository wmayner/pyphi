# Large and long analyses

PyPhi computes exact values, and the work grows faster than exponentially with the number of
units. Find out whether an analysis is practical before you start it.

## What is practical

One processor core finishes these within minutes, with the default settings:

| Analysis | Units |
| --- | --- |
| φₛ of one system (`compute="sia"`) | 18 |
| The complete structure of one system: distinctions, relations and Φ | 8 |
| All complexes of a network (`substrate.complexes(state)`) | 12 |
| Φ of one system under IIT 3.0 | 5 |

What counts is the size of the *system*. The network around it can be much larger if its units
have few inputs. Each additional unit in the system makes an analysis two to five times longer,
and under IIT 3.0 about 20 times.

## Estimate first

Use `estimate_cost`, or `pyphi.estimate_analysis` in Python, with the same arguments as the
analysis. It takes a few seconds and computes no φ. Then tell the user what to expect. Give it
the state too if some units are alike: of the mechanisms that differ only in which of the equal
units they have, PyPhi computes only one.

- `estimated_seconds` is the time on one core. It is usually right within a factor of three.
  The time for φₛ alone varies more. For some networks, the estimate is sixty times too high or
  twenty times too low.
- If `walk_capped` is true, the counting stopped early, and the numbers are lower bounds that
  can be far too low. In Python, raise `limit`.
- Ties are not included. If a symmetric system specifies several states equally well, even
  φₛ can take hundreds of times longer than estimated. The structure of a system of equal
  units, whose causes and effects tie, can take ten times longer.

`analyze` refuses an analysis that is estimated to take more than five minutes on one core. If
all units are connected, that is a complete analysis of 9 binary units or more, or one of 6
under IIT 3.0. Pass `confirm_large=true` only if the user agrees after seeing the estimate.

## Make it faster

These keep the result exact:

- **Compute less.** `compute="sia"` gives φₛ alone, and `compute="distinctions"` the
  distinctions alone.
- **Analyze fewer units** with `subset`.
- **Use several cores** (`get_iit_reference("parallelization")`), or a cluster
  (`get_iit_reference("campaigns")`). Ten times as many cores allow one or two more units.
- **Call `analyze` several times at once** for several states or systems. The server runs up
  to four analyses at the same time.

Keep the default settings for partitions and relations. The other ones are slower, and other
partitions define a different quantity.

## Larger systems

For a system beyond these sizes, something has to be given up. Say so when you report the
result.

- **A part of the structure.** `scope` limits the mechanisms and purviews, for example to
  mechanisms of at most two units: `pyphi.CESScope.up_to_order(2)`, or
  `{"mechanisms": {"max_order": 2}}` in the tools. φₛ is unaffected. Φ is then the Φ of the
  part that was computed. It is a lower bound on the complete Φ only if
  `ces.big_phi_is_lower_bound` is true.
- **An approximate φₛ.** `mip_search="UPPER_BOUND"` looks for a good partition instead of
  proving that none is better. It works for 100 units and more if each has few inputs. **It can
  miss the minimum partition, and it doesn't say when.** In our tests on about 1,500 random
  systems of 8 to 16 units with φₛ > 0, that happened in fewer than 1 of 100. It may happen more
  often in larger ones. Report such a value as an approximation. `sia.phi` is not a bound in
  either direction.
- **A large network.** With `build_sparse_substrate`, or `pyphi.Substrate.from_factors` in
  Python, each unit needs a table over its own inputs only. A small system in a network of 100
  units with up to three inputs each takes about as long as the same system on its own. With
  more connections, the average over the other units' previous states takes longer, and
  `estimate_cost` includes it. If the network is too densely connected, the estimate and the
  analysis fail with the same error. The network then has to be simplified, which changes φ.

## Memory

PyPhi's caches stop growing when the process uses half of the available memory. In a container
or a cluster job, that is the memory of the job. If memory runs out anyway, use fewer worker
processes, lower `maximum_cache_memory_percentage` or set `maximum_cache_memory_bytes`. If your code
keeps many `System` objects, call `system.clear_caches()` on each when it is done. `analyze` and
`sweep` do this themselves. `pyphi.cache.info()` shows what the caches contain, and
`pyphi.cache.clear_all()` empties them.

## Keep what is finished

An analysis that is stopped can't be continued. So divide long work into parts, and save each
one when it is finished.

- **Many analyses:** `pyphi.config.disk_cache_results = True` saves the results of `analyze`,
  `sweep`, `system.sia()` and `system.ces()` in the folder `__pyphi_cache__`. If the script is
  started again, the finished ones are loaded from there. A result that depends on the user's own
  function, such as a measure, is saved only if the function has a `__pyphi_cache_id__`, a text
  that has to change whenever the function does. The option has no effect on
  `substrate.complexes` and `compute="distinctions"`. Ask the user first, because it writes
  files.
- **Your own loop:** save each result to a file of its own, and skip those that exist:

  ```python
  import pathlib

  folder = pathlib.Path("results")
  folder.mkdir(exist_ok=True)

  for state in states:
      path = folder / f"state-{''.join(map(str, state))}.json"
      if not path.exists():
          pyphi.save(pyphi.analyze(substrate, state), path)
  ```

- **One large structure, or a cluster:** a campaign divides the work into tasks that each
  write a file (`get_iit_reference("campaigns")`).
