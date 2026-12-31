# Large and long analyses

PyPhi computes exact quantities, and computational cost grows superexponentially with the number
of units. Assess tractability before launching an analysis.

## Practical limits

On a single processor core with default settings, the following complete within minutes:

| Analysis | Units |
| --- | --- |
| φₛ of one system (`compute="sia"`) | 18 |
| The complete structure of one system: distinctions, relations, and Φ | 8 |
| All complexes of a network (`substrate.complexes(state)`) | 12 |
| Φ of one system under IIT 3.0 | 5 |

Runtime is governed by the size of the *system*; the surrounding network can be much larger when
its units have few inputs. Each additional unit in the system increases runtime by roughly a
factor of 2 to 5 under IIT 4.0, and by roughly a factor of 20 under IIT 3.0.

## Estimating runtime first

Call `pyphi.estimate_analysis` with the same arguments planned for the analysis. It takes a few
seconds without computing any φ; report the estimate to the user before running. Include the state
when units are symmetric: among mechanisms that differ only by permuting identical units, PyPhi
evaluates only one representative.

- `estimated_seconds` estimates single-core runtime and is typically accurate within a factor of
  three. Runtime for φₛ alone varies more widely: on some networks the estimate can be up to 60
  times too high or 20 times too low.
- If `walk_capped` is `True`, enumeration stopped early and the counts are lower bounds that may
  substantially underestimate the true cost; increase `limit` to obtain a full count.
- Ties are excluded from the estimate. If a symmetric system has tied specified states, even φₛ
  alone can take hundreds of times longer than estimated, and the full structure of a system with
  tied causes and effects can take ten times longer.

`pyphi.analyze` launches any analysis regardless of cost. If the estimate exceeds roughly five
minutes, confirm with the user first. For densely connected binary networks, this threshold
corresponds to a complete analysis of 9 or more units under IIT 4.0, or 6 or more under IIT 3.0.

## Speeding up exact analyses

The following options reduce runtime while preserving exact results:

- **Compute less.** Pass `compute="sia"` for φₛ alone, or `compute="distinctions"` for
  distinctions alone.
- **Restrict the system** with `subset`.
- **Parallelize** across multiple cores (`references/parallelization.md`) or a cluster
  (`references/campaigns.md`). Ten times as many cores accommodate one or two additional units.
- **Batch states or systems** with `pyphi.sweep(..., parallel=True)`.

Retain the default partition and relation settings: alternative options are slower, and
alternative partition schemes define different quantities.

## Larger systems

Beyond these sizes, an exact full analysis requires trade-offs; state any approximation or
restriction explicitly when reporting results.

- **Partial structure.** `scope` restricts the evaluated mechanisms and purviews, for example to
  mechanisms of at most two units (`scope=pyphi.CESScope.up_to_order(2)`). φₛ is unaffected, and Φ
  reflects only the evaluated subset; it is a guaranteed lower bound on the complete Φ only when
  `ces.big_phi_is_lower_bound` is `True`.
- **Approximate φₛ.** With `pyphi.config.override(mip_search="UPPER_BOUND")`, PyPhi searches
  heuristically for a low-scoring partition without proving optimality. This scales to 100 or more
  sparsely connected units. **It can miss the true minimum partition without warning.** In
  benchmarks on roughly 1,500 random 8- to 16-unit systems with φₛ > 0, misses occurred in fewer
  than 1% of cases, though miss rates may increase in larger systems. Report the resulting value
  as an approximation; `sia.phi` is not a bound in either direction.
- **Large sparse networks.** With `pyphi.Substrate.from_factors`, each unit requires a conditional
  table over its own inputs only. Analyzing a small system embedded in a 100-unit network with at
  most three inputs per unit takes roughly as long as analyzing the system in isolation. Higher
  connectivity increases the cost of marginalizing over background states (reflected in the
  estimate). If the network is too dense, both estimation and analysis raise the same error, and
  the network must be simplified (which alters φ).

## Memory

PyPhi's caches stop growing once process memory usage reaches half of available memory (in a
container or cluster job, this respects the job's memory limit). If memory is still exhausted,
reduce the number of worker processes, lower `maximum_cache_memory_percentage`, or set
`maximum_cache_memory_bytes`. When retaining many `System` objects, call `system.clear_caches()`
once each is no longer needed (`analyze` and `sweep` do this automatically). `pyphi.cache.info()`
inspects cache contents, and `pyphi.cache.clear_all()` clears them.

## Preserving completed work

An interrupted analysis cannot be resumed; partition long computations into smaller parts and
persist each completed result.

- **Multiple analyses:** `pyphi.config.disk_cache_results = True` caches results of `analyze`,
  `sweep`, `system.sia()`, and `system.ces()` in `__pyphi_cache__`, reloading completed entries on
  subsequent runs. Results depending on a user-defined function (such as a custom measure) are
  cached only if the function defines a `__pyphi_cache_id__` string updated whenever the
  implementation changes. This option does not apply to `substrate.complexes` or
  `compute="distinctions"`. Ask the user before enabling it because it writes files to disk.
- **Custom loop:** save each result to its own file and skip files that already exist:

  ```python
  import pathlib

  folder = pathlib.Path("results")
  folder.mkdir(exist_ok=True)

  for state in states:
      path = folder / f"state-{''.join(map(str, state))}.json"
      if not path.exists():
          pyphi.save(pyphi.analyze(substrate, state), path)
  ```

- **Single large structure or cluster run:** use a campaign to split the computation into tasks
  that each write a separate output file (`references/campaigns.md`).
