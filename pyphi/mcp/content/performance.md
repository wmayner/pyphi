# Running expensive analyses: caching and checkpointing

Computing Φ is combinatorially expensive. Under IIT 4.0 on one core, exact
system φₛ is practical up to **18 units** (~20 s at 16u / 54.3T cuts, ~4.5 min
at 18u / 8.05Q cuts via O(4ⁿ) Dinkelbach–DP; fast kernel up to 20 units) and a
full cause–effect structure up to **~8 units** densely connected (higher when
sparse, or ~10–12 units under IIT 3.0); beyond that a full analysis can exhaust
memory and thrash or hang the machine. The `analyze`
tool guards a large substrate behind `confirm_large` for this reason. When you
write PyPhi code in a shell, the responsibility is yours — plan for cost
*before* starting a run, not after it hangs.

Use `estimate_cost` (Python `pyphi.estimate_analysis`) to check the system
partitions, specified-state search, purview evaluations and mechanism
partitions for the same request you plan to give `analyze`. These counts
also drive the server's decision to ask for `confirm_large`.

The exact dynamic program can fall back to enumeration when many
partitions tie. Unless you confirm the analysis, the server limits that
fallback to 510,313 system partitions across all tied specified states.
It can return an exact early result within this allowance. Otherwise it
stops without saving a partial result. Before confirming, check the full
`system_partitions` count in `estimate_cost`, since the fallback can
require substantially more time and memory than the dynamic program.

Under IIT 4.0, `compute="distinctions"` skips the partition search for the
system. By default it still finds the system's specified cause and effect
states to filter for congruence. Narrowing the mechanisms in `scope` leaves
this work unchanged. Use `congruent=false` in both tools to count and run
the unfiltered distinctions only.

Dense specified-state search scores each state in both directions. Sparse
systems past the dense limit can use factored elimination for congruence.
The estimate then uses elimination table entries. If elimination exceeds
its budget, the dense count indicates the size of the infeasible search.

`estimated_cpu_seconds` converts only the distinction axis (mechanisms,
purviews, mechanism partitions) to time. The system-partition axis is not
calibrated to seconds, so a `compute="sia"` estimate reports counts but no
time, and a full estimate (`compute="full"` in MCP, `compute=None` in Python)
leaves that work out. Compare axes by their counts:
the system-partition count grows fastest with the number of units.

The distinction counts can also be far too high. Under IIT 4.0, the analysis
skips purviews over which the transition probabilities make φ zero in every
state, and the estimate does not test for them. Units that compute parity are
the clearest case: on a 12-unit XOR ring, 99.7% of the mechanism–purview pairs
are skipped.

Besides the caching and checkpointing covered here, the other levers for
expensive work are running on multiple cores (`pyphi.config.parallel = True`;
see `get_iit_reference("parallelization")`) and scoping or upper-bounding large
IIT 4.0 systems (below).

## Scaling past exact limits

Three opt-in tools scale well beyond the default exact ceilings while keeping
explicit formal guarantees:

- **`mip_search="UPPER_BOUND"` (IIT 4.0 only):** sensitivity-guided local search
  for system φₛ plus 2-block Dinkelbach + greedy multi-block mechanism MIPs up
  to 16 units per side. Every selected partition is re-evaluated through the
  exact reference evaluator. For a fixed specified state, `sia.partition_score`
  bounds the minimum normalized partition score before the cap from above.
  The guarantee does not extend to φₛ or capped normalized φₛ. Purview
  margins are unavailable because the difference of two upper bounds
  cannot certify the gap.
  Reaches **18u dense** / **24u sparse** with dense
  exact s*, and switches automatically to log-space factored elimination past
  2²⁴ states to reach **64u `8×8` square grids and 100–200+ sparse rings
  and strips** (recording `sia.specified_state_certified`). Available via
  `with pyphi.config.override(mip_search="UPPER_BOUND"):` or the MCP
  `analyze(..., mip_search="UPPER_BOUND")` / `estimate_cost(..., mip_search="UPPER_BOUND")`
  parameters.
- **Scoped partial Φ-structures (`pyphi.CESScope.up_to_order(k)`):** pass
  `scope=` to `pyphi.analyze`, `System.ces`, `System.distinctions`, or the MCP
  `analyze` tool. Enumerates only connected candidate mechanisms and uses
  compact purview-only local repertoires past NumPy's 64-axis cap. For
  the same specified state, `ces.big_phi_is_lower_bound` requires exact
  mechanism MIPs, unrestricted purviews and readings whose contributions
  stay fixed as mechanisms are added. Scoped analysis reaches **200u rings
  and 204u strips**. The **225–400u grids** use unfiltered distinctions
  via `pyphi.analyze(..., compute="distinctions", scope=..., congruent=False)`
  or MCP `analyze(..., compute="distinctions", scope=..., congruent=False)`.
  Resolve congruence before interpreting these as a Φ-structure.
- **Small subsets inside >63-unit sparse substrates:** passing `subset=` with
  `<= 63` units on a `>63`-unit sparse `FactoredTPM` runs exact Eq. 4 causal
  marginalization directly over compact factors — no manual `subtpm()` call
  required.

## Caching

PyPhi caches at two levels.

**In-memory (on by default).** Repertoire and potential-purview computations are
memoized within a process, so work is reused within a single analysis. The
combined footprint is bounded by `memory_ceiling_percentage` (default 50%
of the memory the process may use — its cgroup allowance under a scheduler or
container, total RAM otherwise); past that, occupancy holds steady and new
entries displace the least recently used ones. Inspect with `pyphi.cache.info()`, which reports hits,
misses, entry count, bytes, and evictions per cache, and clear with
`pyphi.cache.clear_all()`. Analyzing many systems in a loop and
watching memory climb? Set `clear_system_caches_after_computing_sia = True` to
trade recomputation for a lower ceiling. Under a batch scheduler, a container,
or a cgroup, the allowance is detected from the cgroup; set
`memory_ceiling_bytes` explicitly where none is reported.

Both options bound **total resident memory**, not the caches alone, so size
them from what the process may use rather than from how big you expect the
caches to get. In a large analysis the caches are a small part of the
footprint; the interpreter, the substrate TPM, and numpy working space make up
the rest, so the allowance the caches actually receive is the ceiling less
that baseline.

Note also what the ceiling means for a scheduled job: because it follows the
memory actually granted, asking the scheduler for more memory grows the caches
to match rather than leaving the extra as free headroom. To buy headroom
without growing them, raise the request *and* pin
`memory_ceiling_bytes` to the ceiling you want.

**Disk-backed result cache (opt-in, off by default).** This is the one to reach
for on expensive work:

```python
pyphi.config.disk_cache_results = True
```

It persists whole SIA and cause-effect-structure results to a `__pyphi_cache__/`
directory in the working directory, keyed by the substrate, the state, the
relevant configuration, and a code-version component. A repeated analysis of the
same system returns the stored result instead of recomputing — and, crucially,
**a completed result survives a crash, a kill, or a restart**. Two conditions
must hold for a result to be cached:

- The working tree must be clean when running from a git checkout of PyPhi
  (the key uses the commit hash; an installed release uses the package version
  and always caches).
- No argument other than `formalism` is passed to `System.sia()` or
  `System.ces()`; even `parallel` or `progress` turns the disk cache off for
  that call.

These files are durable results rather than reclaimable memory, so
`pyphi.cache.clear_all()` leaves them alone. Remove them with
`pyphi.cache.clear("disk.results")` or by deleting the `__pyphi_cache__/`
directory.

## Surviving a crash

**PyPhi has no built-in checkpointing.** A long computation that hangs or is
killed loses everything in progress. Whenever a run is large enough to
plausibly thrash or hang, build recovery into the script *before* launching it.
The right mechanism depends on the shape of the work — use judgment rather than a
fixed recipe:

- **A sweep you control** — many systems, states, or parameter settings in a
  loop — is the case where saving progress as you go pays off. Persist completed
  results and, on restart, skip inputs already done, so the run resumes instead
  of recomputing. Match the granularity to the work: one file per system is
  natural for a moderate sweep, but if each unit of work is itself large or
  numerous, a single appended file or a periodic flush may be better than one
  file each. Save the inputs (state, and the `seed` if any randomization is
  used) alongside each result so the run is reproducible.
- **A single expensive analysis** — one `sia()` or `ces()` on a large substrate.
  In this case, it may be necessary to store intermediate objects incrementally.
  PyPhi's API exposes every level of the computation, so intermediate results can
  be composed and assembled into a final structure; however, care must be taken to
  do so properly. Make sure you understand the code before attempting this if you
  deem it necessary for performance reasons.

A sketch of the sweep case, to adapt rather than copy verbatim:

```python
import json
import pathlib

import pyphi

pyphi.config.disk_cache_results = True  # completed results survive a crash
out = pathlib.Path("phi_results")
out.mkdir(exist_ok=True)

for label, (substrate, state) in systems.items():
    path = out / f"{label}.json"
    if path.exists():          # done in an earlier run — skip
        continue
    sia = pyphi.System(substrate, state).sia()
    path.write_text(json.dumps({"label": label, "state": list(state), "phi": sia.phi}))
```
