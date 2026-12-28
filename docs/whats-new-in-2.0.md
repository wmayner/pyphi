# What's new in PyPhi 2.0

PyPhi 2.0 rebuilds the library around **IIT 4.0** (Albantakis et al. 2023;
Mayner, Marshall & Tononi 2026): multi-scale intrinsic units, multi-valued
substrates, closed-form relations, exact matching, actual causation, and exact
partition-search kernels.

Coming from PyPhi 1.x? See the [migration guide](migration/migration-2.0.md)
for breaking changes (`Network` → `Substrate`, `Subsystem` → `System`,
`Concept` → `Distinction`). The full record is in the
[changelog](https://github.com/wmayner/pyphi/blob/main/CHANGELOG.md).

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} IIT 4.0 & formalisms
:link: whats-new-formalisms
:link-type: ref
IIT 4.0 (2026) default, plus IIT 4.0 (2023), IIT 3.0, and actual causation.
:::

:::{grid-item-card} Intrinsic units
:link: whats-new-macro
:link-type: ref
Coarse-graining, blackboxing, unithood criteria, and bounded cross-grain search.
:::

:::{grid-item-card} Closed-form relations & matching
:link: whats-new-relations-matching
:link-type: ref
Exact relation sums, spectra, and `exact_matching` without relation enumeration.
:::

:::{grid-item-card} Multi-valued & research tools
:link: whats-new-estimate
:link-type: ref
$k$-ary units, compact `FactoredTPM`, landscapes, posteriors, upper bounds, and campaigns.
:::

:::{grid-item-card} Rebuilt API & AI tooling
:link: whats-new-api
:link-type: ref
One-call `pyphi.analyze`, frozen results, five plot views, and `pyphi-mcp`.
:::

:::{grid-item-card} Exact speedups & scale
:link: whats-new-exact-searches
:link-type: ref
Compare exact searches on rings of 3–16 units and explore opt-in `UPPER_BOUND` and `CESScope` calculations on larger sparse systems.
:::
::::

## PyPhi 2.0 in code

The IIT 3.0 examples require the `emd` extra. In the
{ref}`preview installation command <install-pyphi>`,
use `pyphi[emd]` before the `@`.

::::{tab-set}

:::{tab-item} 1.x → 2.0
```python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
state = (0, 1, 1)
nodes = ("A", "B")

# Reproduce a 1.x subsystem calculation under IIT 3.0.
port = pyphi.analyze(substrate, state, subset=nodes, formalism="IIT_3_0")
port.phi          # IIT 3.0 Φ ≈ 0.4648

# Ask the IIT 4.0 (2026) questions about the same two units.
analysis = pyphi.analyze(substrate, state, subset=nodes)
analysis.phi      # φₛ ≈ 0.0405 (system integrated information)
analysis.big_phi  # Φ  ≈ 1.5627 (structure integrated information)
analysis.explain()
```
:::

:::{tab-item} Multi-valued & TPM
```python
import numpy as np
import pyphi

# Heterogeneous k-ary substrate
substrate = pyphi.examples.gomez_p53_mdm2_substrate()
res = pyphi.analyze(substrate, (0, 0, 1), formalism="IIT_3_0")

# Sparse FactoredTPM scales past NumPy's 64-dimension cap
factors = [np.array([[0.8, 0.2], [0.2, 0.8]]) for _ in range(100)]
parents = [(i,) for i in range(100)]
tpm = pyphi.FactoredTPM.from_factors(factors, parents=parents)
```
:::

:::{tab-item} Macro grains
```python
import pyphi
from pyphi.macro import SearchBounds

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
bounds = SearchBounds(max_constituents=2, max_update_grain=1)
result = pyphi.analyze(substrate, (0, 1, 1), grains=bounds)

result.complexes  # winning complexes across micro & macro grains
```
:::

:::{tab-item} Exact matching
```python
import pyphi
from pyphi.matching import PerceptualSystem

substrate = pyphi.examples.iit4_2023_fig1a_substrate()
system = PerceptualSystem(substrate, system_indices=(1, 2), sensory_indices=(0,))
world = {(0,): 0.8, (1,): 0.2}

# Compare expected differentiation with uniform stimulation over sequences of length 3.
system.exact_matching(world, tau=2, tau_clamp=1, k=3)
```
:::

:::{tab-item} Large systems
```python
import pyphi

# Try the large-system workflow on a small ring first.
ring = pyphi.examples.iit4_2023_fig7_substrate()
state = (1,) * ring.size
with pyphi.config.override(mip_search="UPPER_BOUND"):
    sia = pyphi.analyze(ring, state, compute="sia")

sia.phi                        # φₛ for the selected partition
sia.partition_score            # upper bound on the minimum score before the cap at fixed s*
sia.specified_state_certified  # True when factored s* is proved exact

# Unfold a partial Φ-structure using exact mechanism MIPs.
ces = pyphi.System(ring, state).ces(
    sia=sia, scope=pyphi.CESScope.up_to_order(2)
)
ces.big_phi                    # Φ of the scoped structure
ces.big_phi_is_lower_bound     # whether this bounds full Φ at the same s*
```
:::

:::{tab-item} Sweeps
```python
import pyphi

substrate = pyphi.examples.iit4_2023_fig1a_substrate()

sweep = pyphi.sweep(substrate, states="all", compute="sia")
sweep.df  # tidy DataFrame aligned 1:1 with raw SIA results

traj = pyphi.analyze_trajectory(substrate, [(0, 1, 1)] * 1000)
# Evaluates each unique state once and aligns results to the run
```
:::
::::

## What's new across the library

(whats-new-formalisms)=
### IIT 4.0 (2026) default & earlier formalisms

The default formalism is now **IIT 4.0 (2026)**, which adds the intrinsic
information requirement $\varphi_s = \min(\varphi_c, \varphi_e, \mathit{ii}(s))$
(Mayner, Marshall & Tononi 2026)—so **deterministic systems compute
$\varphi_s = 0$**. Pass `formalism="IIT_4_0_2023"` or
`formalism="IIT_3_0"` to `pyphi.analyze` to reproduce earlier work.
For **actual causation**, construct a transition and compute its account
with `pyphi.actual`.

→ [The intrinsic-information requirement](theory/intrinsic-information.md) ·
[Reproduce earlier versions](howto/earlier-versions.md) ·
[Actual causation](tutorials/actual-causation.md)

(whats-new-macro)=
### Intrinsic units across scales

`pyphi.macro` implements coarse-graining and blackboxing over space and time,
the four-step `MacroSystem` TPM construction, unithood criteria, certified cost
pre-flight (`SearchBounds.estimate`), and bounded cross-grain search via
`pyphi.analyze(..., grains=True)` (Marshall, Findlay, Albantakis & Tononi 2026).

→ [Macro units](theory/macro-units.md) ·
[Search across grains](howto/grain-search.md) ·
[Macro tutorial](tutorials/macro.md)

(whats-new-relations-matching)=
### Closed-form relations & exact matching

`AnalyticalRelations` is now the default: relation counts, $\Sigma\varphi_r$,
degree spectra, moments, binding matrices, and log-scaled sums (`log2_sum_phi`)
are computed without enumerating relations. `pyphi.matching` adds closed-form
`Perception.richness`, `analytical_differentiation`, environment generators,
and `exact_matching` (Mayner, Juel & Tononi 2024).

→ [Distinctions and relations](theory/distinctions-and-relations.md) ·
[API reference](reference/api.md)

(whats-new-estimate)=
### Estimation, landscapes, and upper bounds

- **`pyphi.estimate`**: Bayesian substrate estimation (`estimate_substrate`)
  and uncertainty propagation (`phi_posterior`) for binary and $k$-ary units.
- **`pyphi.landscape` & `pyphi.optimize`**: 1-D parameter sections,
  perturbation derivatives, selection-regime boundaries, and black-box search.
- **`pyphi.formalism.iit4.bounds`**: certified upper bounds on distinction,
  relation, and system quantities (Zaeemzadeh & Tononi 2024).

→ [Explore parameter landscapes](howto/landscape.md) ·
[Estimate computational cost](howto/estimate-cost.md)

(whats-new-api)=
### Rebuilt API, display, serialization, parallelism & AI tooling

- **Inspect results.** Analyses, structures, SIAs and distinctions have
  `.explain()`, `.diff()` and `.to_pandas()`. Analyses and structures
  also have `.plot()`. Inspect `.config` and `.provenance` on the analysis,
  structure or SIA to check how a result was computed.
- **Typed serialization:** `pyphi.save` / `pyphi.load` (JSON, msgpack, `.gz`).
- **Parallel and distributed work.** `pyphi.parallel.map_fold` reduces
  results in bounded windows. `pyphi.campaign` stages resumable sweeps and
  sharded structures for local, Dask, HTCondor and Slurm execution.
- **AI-assistant integration:** the `mcp` extra (see {doc}`/getting-started/index`) ships `pyphi-mcp`
  with cost guardrails and plots, alongside the hosted
  [IIT Expert](https://learniit.org/) primary-source literature connector.

→ [Read a result](howto/read-result.md) ·
[Visualize Φ-structures](howto/visualize.md) ·
[Parallelize](howto/parallel.md) ·
[Campaigns](howto/campaigns.md) ·
[MCP server](howto/mcp-server.md)

### Correctness, rigor & reliability

- **Minimum partitions.** For a fixed state in either IIT 4.0 preset, a
  single cut with zero clamped loss establishes reducibility. A positive
  minimum counts however small it is. The exact search refines close
  comparisons from the underlying probabilities, keeping exact zero
  separate from every nonzero loss and treating nonzero scores within a
  fixed storage-noise band ($\max(10^{-14}\lvert m\rvert, \min(5\times 10^{-16}\,s, 10^{-6}\lvert m\rvert))$)
  as tied so binary64 decimal rounding does not break symmetry. A full sweep can select
  a different zero cut and report a different signed value.
- **Ambiguous structures.** More than one set of cause and effect purviews
  can maximize Φ. Inspect `ces.reading_status` and
  `ces.distinctions.composition` before interpreting individual relations.
  An indeterminate result displays one representative and preserves the
  evidence of different readings. An uncertified search raises
  `UnresolvedCompositionError` by default. See [Tie-breaking](howto/tie-breaking.md).
- **Rechecking earlier results.** An empty purview with reason
  `TPM_REDUCIBLE` means the transition probabilities rule out all candidates.
  Under `UPPER_BOUND`, `purview_margin` is unset. See
  [selection margins](howto/tie-breaking.md). Check [grain search](howto/grain-search.md)
  warnings for dropped candidates and `StateTieFallbackWarning` for a choice
  of representative that can depend on unit order. See the
  {ref}`migration checklist <audit-earlier-analyses>`.
- **Large mechanism searches.** Symbolic families let you count and
  index tied cuts without building them all. PyPhi emits
  `MechanismFallbackWarning` before a binary mask search falls back
  to exhaustive enumeration.
- **Fail-fast configuration & formalism integrity:** incompatible measure,
  scheme, and formalism combinations are rejected at configuration time, and
  mixed-alphabet $k$-ary normalization weights severed edges by
  $\log_2 k_{\text{source}}$.
- **Numerical stability at scale:** log-space arithmetic, subtraction-free
  relation fold sums, and `log2_sum_phi()` keep $\Phi$ accurate past `float64`
  overflow alongside sharp IIT 4.0 (2026) bounds.
- **Reproducible, concurrency-safe runs:** frozen hashable result models carry
  `ConfigSnapshot` and `Provenance`, `config.override()` is thread-safe via
  `ContextVar`, and parallel/HTCondor backends enforce worker caps and exact
  cross-shard margins and ties.

(whats-new-exact-searches)=
## Performance

PyPhi 2.0 uses factor tables and combinatorial searches to find minimum
partitions. The exact IIT 4.0 kernels check selected partitions against
`evaluate_partition` and fall back to the general search on disagreement.
The separate `UPPER_BOUND` option is a heuristic.

The figure illustrates how runtime scales on specific benchmark inputs.
The measurements combine different source revisions. They cannot establish
a speedup for the release build. See the methodology below for the hardware,
estimated points and limits of the comparison.

```{figure} _static/whats-new-performance.svg
:alt: Single-core system analysis from 3 to 16 units, speedups on ten workloads, and opt-in upper bounds and scoped computations on systems of 64 to 225 units.
:class: dark-light
:width: 100%

On a noisy-majority ring the development build reached 16 units in
97 seconds. The dashed line estimates baseline times for 8–10 units
from sampled partitions. The ten speedups in the middle panel compare
measured times. Two workloads also changed their outputs. The capped cost
estimate stops at a different lower bound, and the matrix plot includes all
relations where the baseline used only the strongest 1,000. The bottom panel
shows the scope and certificates for the larger, opt-in analyses.
```

Expand any item below for the intuition behind each speedup (see
[Computational complexity](theory/computational-complexity.md) for scaling
tables):

::::{dropdown} Per-unit factor tables (`System.sia`, `find_mip`) — up to 1,009×
Any partitioned repertoire factors into one term per unit depending only on
which of that unit's inputs are cut. Precomputing each unit's $2^m$ factors
once lets vectorized table lookups score millions of partitions instead of
rebuilding repertoires from scratch. In the recorded benchmark, the first
call for Fig. 6D took 182 ms, down from 35.4 s. Subsequent calls took
about 15 ms. The seven-unit ring took 306 ms, down from 5.15 min. See
`pyphi.formalism.iit4._kernels` and `_system_mip`.
::::

::::{dropdown} Exact $O(4^n)$ Dinkelbach–DP & lower-bound pruning (9–20 unit SIA) — 8.05Q cuts in 4.5 min to about an hour
Above 8 units, enumerating $B_n(3)$ directed set partitions hits a
super-exponential wall (40.1M at 10 units, 54.3 trillion at 16, 8.05
quadrillion at 18). Decomposing every directed partition by the union $E$ of
its output-severed parts makes $\varphi_c$, $\varphi_e$, and $K$ additive over
blocks, reducing exact system MIP search via Dinkelbach's method and
subset-partition dynamic programming to purely exponential $O(4^n)$ worst-case
time — while a certified per-unit lower bound prunes over 90% of emitting
subsets $E$ upfront and high-bit slice factoring bounds split memory across
`uint32` masks up to 20 units (with flat ~40 MB row-budgeted streaming as
fallback). On the three-neighbor noisy-majority ring in the figure,
the search took 0.69 s at 10 units, 2.05 s at 12 units, 10.4 s at 14 units
and 1.6 min at 16 units. Separate development runs outside this dataset
illustrate how the substrate affects cost. At 18 units an exact single-core
search took 4.5 min on a sparse ring and about an hour on a sparse random
network of Ising units with three inputs each, one quarter inhibitory,
at temperature 1/4.
Implemented in `pyphi.formalism.iit4._system_dp` and `_system_mip`.
::::

::::{dropdown} Separable Dinkelbach bounds, 2-block pruning & deferred CES
Above 10,000 joint partitions, fixing the source-side partition makes $\varphi$
additive over target units. Dinkelbach's fractional-programming method
warm-starts over the $2^{S-1}-1$ three-column 2-block partitions before
lazily constructing the full set-partition tensor, pruning losing purviews
early via certified runner-up cutoffs and filtering `collect()` rows from the
converged Dinkelbach bounds. In the recorded eight-by-eight examples the
first call took 113 ms for causes and 126 ms for effects.
Inside `find_mice`, purviews share per-unit effect factors with bounded
sliced/padded or axis-aligned elimination in direct arithmetic order
(`_effect_purviews`) and single-pass cause likelihoods, defer `intact_factors`
behind exact column-0 total-cut upper bounds (pruning 49% of dense-system
searches upfront), cache binary normalizers,
defer `JointPartition`/`beyond()`/`evaluate_partition` on losing purviews, and
score congruence ties directly over per-atom densities. In the recorded
comparison the six-unit Fig. 6D CES took 5.15 s on the first call, down
from 16.5 min. Both `System` and `MacroSystem` use these exact kernels.
Implemented in
`pyphi.formalism.iit4._separable_mip`, `_mechanism_mip`, `_effect_purviews`,
`_kernels`, `pyphi.models.distinctions`, and `pyphi.core.repertoire_algebra`.
::::

::::{dropdown} Factor-product & variable-elimination repertoires — lifts 16-unit cap
Forward cause repertoires now multiply directly over per-mechanism factors, and
unconstrained forward effect repertoires eliminate mechanism units greedily one
by one rather than averaging over all $2^n$ states—replacing the former 16-unit
state-count limit with an array-size guard. Implemented in
`pyphi.core.repertoire_algebra`.
::::

::::{dropdown} Heuristic upper-bound MIP search (`mip_search="UPPER_BOUND"`) — 18u dense, 100–200u sparse
Inside `with pyphi.config.override(mip_search="UPPER_BOUND"):`,
PyPhi uses sensitivity-guided seeding and $O(\text{deg})$
incremental-delta local search for system $\varphi_s$, plus vectorized 2-block
Dinkelbach and greedy multi-block refinement for mechanism MIPs up to 16 units
per side. Every selected partition is re-evaluated through the exact reference
evaluator. For the reported $s^*$, `sia.partition_score` bounds the minimum
normalized partition score before the intrinsic-information cap. The
resulting $\varphi_s$ and its capped normalized value can be smaller than
their values under exact search. `partition_margin` stays unset.
Up to $2^{24}$ states (~18 dense units, ~24
sparse units) specified states $s^*$ are computed densely; above $2^{24}$ states,
sparse systems switch automatically to log-space factored elimination (exact
top-2 max-sum on cause and best-first A\* with the exact
$p_e(s'\mid s)\log_2|\Omega|$ optimality certificate on effect), reaching
**64-unit 2D square grids (`8×8`) and 100–200+ unit sparse rings and grid
strips** with explicit `sia.specified_state_certified` provenance. See
{doc}`howto/large-systems`. Implemented in
`pyphi.formalism.iit4._upper_bound_mip`.
::::

::::{dropdown} Scoped partial $\Phi$-structures and compact repertoires past 63 units
`pyphi.CESScope` (with `CESScope.up_to_order(...)`) is wired directly into
`pyphi.analyze(..., scope=...)`, `System.ces(scope=...)`,
`System.distinctions(scope=...)`, serialization, display, `.explain()`, and the
MCP `analyze` tool. Exact connected-induced-subgraph mechanism enumeration
(`enumerate_scoped_mechanisms`) visits only mechanisms capable of specifying a
distinction, compact purview-only local repertoires bypass NumPy's 64-axis
limit, and compact Eq. 4 causal marginalization (`cause_marginal_compact`)
unlocks exact `sia()` and `ces()` on small subsets of arbitrarily large
substrates without manual `subtpm` calls. Combined with `AnalyticalRelations`,
scoped structures reach **200-unit rings in 14.0 s on 1 core (~4.6 s on
8 cores)** and **204-unit (`6×34`) grid strips in ~47 s**. A lower bound
on full $\Phi$ at the same specified state requires exact mechanism MIPs,
unrestricted purviews and readings whose contributions stay fixed as
mechanisms are added. For **`15×15`–`20×20` (225–400u) grids**, the
measured runs computed unfiltered distinctions via
`pyphi.analyze(..., compute="distinctions", scope=..., congruent=False)`.
See
{doc}`howto/large-systems`.
::::

::::{dropdown} Compact parent-only `FactoredTPM` — 158× lookups, 100–400+ unit substrates
Previously every unit's factor sat in an $n$-dimensional array padded with
singleton axes, hitting NumPy's 64-dimension limit and bloating indexing.
Storing each unit strictly over its parents in owned read-only buffers lifts
the 64-unit storage cap (100-unit build in 10.7 ms; 63-unit row lookups $158\times$
faster, 6.65 ms → 42.0 µs) and pairs with compact local repertoires and compact
Eq. 4 causal marginalization to analyze `<= 63`-unit subsets, factored
`UPPER_BOUND` SIAs, and scoped partial $\Phi$-structures well past 63 units.
::::

::::{dropdown} Boolean variable elimination (`state_reachable`) — 6,950× at 26 units
Checking whether a state has a positive-probability predecessor no longer
expands an $O(2^n)$ joint distribution. Contracting boolean support indicators
over sparse parent scopes solves 26-unit reachability in 2.12 ms instead of
14.8 s while avoiding floating-point underflow.
::::

::::{dropdown} Closed-form partition counting (`estimate_analysis`) — 30,200×
Instead of enumerating `all_joint_partitions` just to count them, built-in
schemes now compute exact partition counts via closed-form sums over Stirling
numbers and stop early with certified lower bounds when a connectivity walk
reaches its budget (10-unit ring with `compute="distinctions"`, `limit=10_000`:
67.9 s → 2.25 ms).
::::

::::{dropdown} Closed-form matching, richness & differentiation — up to 2,290×
`Perception.richness` and `analytical_differentiation` previously enumerated
relations or ran $2^K$ inclusion–exclusion. Closed-form distinction algebra,
overlap-only $D_p$ corrections, and cancellation-free subset-count tables speed
differentiation $2{,}290\times$ (20.1 s → 8.77 ms at $K=16$) and richness
$468\times$ (799 ms → 1.71 ms), and unlock closed-form `exact_matching`
(306 ms at 256 stimuli).
::::

::::{dropdown} Step-by-step macro contraction & memoization — 659×, 58× less RAM
Computing multi-step ($\tau > 1$) macro sequence distributions previously
formed large joint trajectory arrays. Contracting one timestep at a time cuts
10-unit contraction from 17.6 s / 554 MB to 26.7 ms / 9.5 MB, while
content-fingerprint memoization avoids recomputing identical macro kernels.
::::

::::{dropdown} Lazy projection & DFS relation faces (`visualize`) — 43×, exact views
`CESProjection` previously materialized faces of the top 1,000 relations via
brute-force $3^k$ Cartesian products even for edge-free views. Making faces
lazy, pruning empty purview intersections depth-first in `Relation._faces`, and
computing `matrix`/`scatter` pair sums in closed form makes Figure 7 matrix
plots $43\times$ faster (12.3 s → 283 ms) and exact regardless of
`max_relations`.
::::

::::{dropdown} Cached provenance & hot-path trimming — 106× capture
Caching `Provenance` environment lookups (1.12 ms → 10.6 µs per call) and
capturing provenance only for winners, deduplicating repeated states in
`pyphi.analyze_trajectory`, replacing graph checks in `block_reducible` with
bitmasks, amortizing cache eviction checks, and skipping startup registry
imports on unchanged YAML removed constant-factor drag across the codebase.
::::

::::{dropdown} Benchmark methodology & reproducibility
The figure uses one thread per process (`OMP_NUM_THREADS=1`,
`parallel=False`) on a shared Intel Xeon Gold 6138. The headline time is
the median of up to three fresh processes. Longer baseline runs and
sampled sweeps ran once. On the three- through seven-unit rings both
versions completed, $\varphi_s$ agreed within $2.2 \times 10^{-16}$.

The [benchmark archive](https://github.com/wmayner/pyphi/blob/main/docs/_static/pyphi-2.0-metrics.json)
contains raw runs from 8 December 2026, based on `d92c60a0` with
25 modified source files. The figure uses the [13 December summaries](https://github.com/wmayner/pyphi/commit/4d7154c0c651843e692d5761682c87b4f5665eb6)
for baseline `134a8f31` and candidate `63c499f0`. The raw data cannot
independently verify those summaries or reconstruct the candidate tree.

`scripts/build_release_figures.py --only performance` redraws the chart
from the summaries. For a new comparison, run
`scripts/benchmark_2_0_release.py --long-baselines` with separate baseline
and candidate checkouts and their own Python environments. The standard
harness covers rings through ten units. The larger examples in the archive
come from additional measurements.
::::

## Papers & verification

PyPhi 2.0 implements ten IIT papers across four formalisms. The table
reports the paper checks recorded with the benchmark. The release suite
also exercises the source doctests, exact searches, numerical boundaries
and supported dependency versions. See the
[release checks](https://github.com/wmayner/pyphi/blob/main/RELEASING.md).

::::{dropdown} Implemented papers (December 2026 benchmark, 231 passing test cases)
| Year | Paper | Topic | Passing tests |
|---:|---|---|---:|
| 2014 | Oizumi, Albantakis & Tononi | IIT 3.0 formalism | 2 of 2 |
| 2018 | Mayner et al. | PyPhi toolbox | 2 of 2 |
| 2019 | Albantakis, Marshall, Hoel & Tononi | Actual causation formalism | 16 of 16 |
| 2020 | Barbosa et al. | Intrinsic difference measure | 8 of 8 |
| 2021 | Barbosa, Marshall, Albantakis & Tononi | Mechanism integrated information | *no dedicated pin* |
| 2023 | Albantakis et al. | IIT 4.0 (2023) formalism | 6 of 6 |
| 2023 | Marshall et al. | System integrated information | 7 of 7 |
| 2024 | Mayner, Juel & Tononi | Perception and matching | 116 of 116 |
| 2026 | Marshall, Findlay, Albantakis & Tononi | Intrinsic units and macro grains | 66 of 66 |
| 2026 | Mayner, Marshall & Tononi | IIT 4.0 (2026): intrinsic information | 9 of 9 |

*(231 distinct test cases pass; one test is shared by two papers. Two published
IIT 4.0 (2023) $\Phi$ values — Fig. 6D and Fig. 7B — reflect ordering-dependent
resolution of tied distinction states; resolving those ties by the paper's S1
maximum-$\Phi$ rule gives strictly larger structures, $\Phi = 12{,}395$ and
$\Phi = 19.32$, with $\varphi_s$ and distinction counts matching exactly.)*
::::
