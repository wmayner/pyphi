# What's new in PyPhi 2.0

PyPhi 2.0 is a comprehensive rework of the library around IIT 4.0: new core
value types; multi-valued units; closed-form relations; analysis across
spatiotemporal scales; actual causation; and rebuilt configuration,
serialization, display, and parallel execution. This page tours the
highlights, most broadly useful first; the complete list of changes is in the
[changelog](https://github.com/wmayner/pyphi/blob/main/CHANGELOG.md).

If you are coming from PyPhi 1.x, the
[migration guide](migration/migration-2.0.md) covers the breaking changes,
such as `Network` becoming `Substrate` and `Subsystem` becoming `System`, with
before-and-after examples.

:::{admonition} At a glance
:class: tip

- **Exact partition searches, far faster.** The minimum partition of a system
  and of each mechanism is read from tables of per-unit factors instead of
  being recomputed for every partition, with no approximation. For the 6-unit
  system of the IIT 4.0 paper's Fig. 6D, the system analysis went from 35 s to
  0.10 s (17 ms once the tables are built) and the cause–effect structure
  from 16.5 minutes to 13 s. An integrated 10-unit system, with 40 million
  partitions, takes about half a minute.
  {ref}`More below. <whats-new-exact-searches>`
- **Analysis across scales.** Macro units, the intrinsic-unit criteria and a
  bounded search over grains, as in Marshall et al. (2026).
- **Relations in closed form.** The number of relations, their summed φ, their
  degree spectrum and the plots built on them are exact without enumerating
  a single relation.
- **Beyond binary, beyond a single state.** Multi-valued units, a factored TPM
  that stores each unit over its inputs alone, trajectories analyzed once per
  distinct state, and matching computed exactly.
- **Results built to be kept.** Result objects are immutable and hashable,
  and they explain, display, save and export themselves.
- **An interface for AI assistants**, with a local MCP server whose memory use
  is bounded.

```{button-link} _static/pyphi-2.0-showcase.html
:color: primary
:outline:

Open the interactive release showcase
```
:::

```{figure} _static/pyphi-2.0-overview.svg
:alt: Overview of PyPhi 2.0 in three panels. Left: wall time of exact system integrated information against number of units (3 to 10) for PyPhi 2.0 and 2.0.0rc4. Top right: measured speedups across 10 workloads (7.8x to 24,400x). Bottom right: release summary across formalisms, scale, quality, and ecosystem.
:width: 100%

**PyPhi 2.0 computes the exact system integrated information of a 10-unit ring in
31 s; the previous release candidate needed 36 s for 6 units.** Left: wall time
of one `System.sia()` call against the number of units (with exact partition
counts along the top; dashed line extrapolates rc4 past 7 units to ~3.7 days at
10 units). Top right: measured speedup across 10 of 14 workloads timed live on
both versions (7.8× to 24,400×). Bottom right: the release at a glance. Open the
interactive showcase above for every measurement, paper-to-API map, and code
comparison.
```

## The essentials

### One call from substrate to answer

The common workflows are one call each:

```python
analysis = pyphi.analyze(substrate, state)    # SIA, CES, and Φ in one bundle

result = pyphi.sweep(                         # batch across axes
    {"grid": grid, "ring": ring},
    states="all",
    compute="sia",
)
result.df                                     # long-format DataFrame
```

`sweep()` enumerates the cartesian product of substrates, states, and
candidate subsystems, runs cells in parallel, records
dynamically-unreachable states instead of aborting, and returns both a
long-format DataFrame, with one column per axis, and the aligned raw result
objects. `analyze`, `sweep`, `optimize` and the other entry points share
their argument names: `subset`, `formalism`, `compute`, `parallel` and
`progress` mean the same thing wherever they appear. See
[Sweep states and subsystems](howto/sweep.md).

A simulated or recorded trajectory usually visits the same states many times.
`pyphi.analyze_trajectory(substrate, states)` analyzes each distinct state
once and returns the results in the order of the trajectory, as a table with
one row per time step; a trajectory of 10,000 steps that visits two states
costs two analyses.

### System integrated information requires intrinsic information

PyPhi 2.0 defines system integrated information as
$\varphi_s = \min(\varphi_c, \varphi_e, \mathit{ii}(s))$: the system's
intrinsic information enters the minimum (Mayner, Marshall, Tononi 2026), so a
system must both provide itself a repertoire of alternatives and specify one
of them. One consequence to know before comparing against published numbers:
**deterministic systems compute $\varphi_s = 0$**. See the theory page
[The intrinsic-information requirement](theory/intrinsic-information.md).

## New capabilities

```{figure} _static/pyphi-2.0-capabilities.svg
:alt: Overview of PyPhi 2.0 capabilities and formalisms: four formalisms and ten implemented papers on the left, six capability pillars and 1.2-to-2.0 engineering growth on the right.
:width: 100%

PyPhi 1.2 to 2.0 at a glance: four first-class formalisms implementing ten
published papers (231 distinct paper-reproduction test cases passing), six
capability pillars across micro, intrinsic units, matching, estimation,
campaigns, and AI-assistant tooling, and the test and typing expansion behind
the release.
```

### Intrinsic units: analysis across scales

What is the right spatiotemporal grain at which to analyze the causal powers of
a system? IIT provides a principled answer to this question. PyPhi 2.0
implements the macro-unit framework of Marshall, Findlay, Albantakis & Tononi
(2026) in `pyphi.macro`: macro units are defined by coarse-graining or
blackboxing constituents at a finer grain — over space, over update steps, or
both — and the four-step macro TPM construction turns a set of macro units into
a `MacroSystem` that behaves exactly like a micro `System` in the standard IIT
4.0 pipeline. The paper's coarse-graining and black-boxing examples
(Examples 2 and 3) are reproduced at the published precision.

The framework includes the criteria for unithood. The intrinsic unit
criteria (`pyphi.macro.criteria`) decide whether a candidate unit has the
cause-effect power to count as a unit at all, returning verdicts with
witnesses. The bounded grain search (`pyphi.macro.search`) enumerates
candidate mappings within explicit `SearchBounds` and answers the top-level
question — which systems, at which grains, are complexes? — with
`pyphi.macro.complexes()`, returning winners, ties, and the full evaluation
record. The search is also reachable from the main entry point:
`pyphi.analyze(substrate, state, grains=True)`. The search skips partition
sweeps whose outcome is already certified by
[the intrinsic-information requirement](theory/intrinsic-information.md),
with identical results.

See the theory page [Macro units](theory/macro-units.md), the how-to
[Search across grains](howto/grain-search.md), and the
[macro tutorial](tutorials/macro.md).

### Actual causation

Actual causation (Albantakis et al. 2019) asks which past events caused a
given present event, and which effects it will cause. PyPhi 2.0 implements it
in `pyphi.actual` with its own configuration namespace, paper-faithful
defaults, tie cascades, and enforcement of the realization principle:
transitions that cannot occur under the substrate dynamics are rejected up
front. See the [actual-causation tutorial](tutorials/actual-causation.md).

### Multi-valued units

Units are no longer required to be binary. The whole pipeline —
repertoires, partitions, the system irreducibility analysis, cause-effect
structures, relations, display, and serialization — supports units with any
number of states, including substrates that mix alphabets. Pass
`state_space=` (a uniform alphabet size or per-node state labels) or
`alphabet=k` when constructing a `Substrate`, and states can be given as
labels rather than integers. The TPM is stored in per-node-factored form
(`FactoredTPM`), which is what makes heterogeneous alphabets natural to
represent; the joint conditional is available on demand as a read-only view.

Each unit's factor is stored over that unit's inputs alone, so the size of a
TPM grows with the number of connections and not with $2^n$:
`FactoredTPM.from_factors(tables, parents)` builds the TPM of a 100-unit
substrate in which every unit has two inputs in about 15 ms. Building such a
TPM, reading the distribution over next states that follows a given state,
and testing whether a state is reachable all work at that size. Analyzing a
system still needs a substrate of at most 63 units, however few of them the
system contains.

Multi-valued support extends to the measures and to actual causation: the
EMD repertoire measure counts differing states over the actual state space,
so it remains usable as the IIT 3.0 mechanism measure on non-binary
substrates, and the actual-causation pipeline inherits k-ary support through
the shared `System` machinery. The three-candidate voting example of Albantakis et al. (2019) is among the
multi-valued examples supported end to end.

### Query the relational structure without enumerating it

Relations dominate a cause-effect structure at any interesting scale. The
IIT 4.0 paper's specialized-lattice example (Fig. 6D) has 27 distinctions
and 1,537,080 relations; enumerating them takes about a minute and more
than a gigabyte of memory, and past roughly 35 distinctions enumeration
stops fitting in memory at all. But the relation set is fully determined
by the distinctions, so most questions about it can be answered exactly
without ever building it.

PyPhi 2.0 turns that fact into an interface — and makes it the default.
Computed structures now carry analytical relations: a closed-form summary
that answers structural questions in milliseconds, at any scale:

```python
relations = ces.relations

relations.sum_phi()           # exact Σφ_r
relations.num_relations()     # exact count
relations.degree_spectrum()   # exact count and Σφ_r at every degree
relations.phi_histogram()     # exact histogram of φ_r values
relations.phi_mean_std()      # exact mean and std of φ_r
relations.max_phi()           # the strongest relation's φ_r
relations.binding_matrix()    # how strongly each pair of unit-states is
                              # bound by relations (as a DataFrame)
relations.maximal_relations() # the inclusion-maximal relations — the
                              # facets of the relation complex
relations.maximal_faces()     # the inclusion-maximal relation faces
```

Three more tools cover what closed forms can't:

- `relations.strongest(k)` yields relations one at a time in exact
  descending $\varphi_r$ order, so the top ten of a million-relation structure
  cost about a millisecond — useful for plots and reports that only ever
  show the strongest few.
- `relations.sample(n, seed=...)` draws an unbiased sample of relations
  and returns estimates with standard errors for any per-relation
  quantity you define — including questions with no closed form.
- `relations.materialize(max_degree=..., min_phi=...)` builds concrete
  `Relation` objects again when you need them, with bounds so you
  can't accidentally ask for all 2^27 of them.

The same queries work on Φ-folds (restricted to the relations touching a
set of distinctions), and
`ces.distinction_importance()` ranks each distinction by its additive
contribution to Φ — the contributions sum to Φ exactly, so the ranking is
a true decomposition of the structure's integrated information. Fold
contributions are share-weighted, so the same decomposition generalizes:
the Φ-folds of *any* partition of the distinctions — not just singletons —
tile Φ exactly.

The structures compose as objects in their own right:
`ces.distinctions.filter(...)` selects distinctions by predicate,
`ces.induce(...)` and `ces.meet(other)` produce relation-closed
substructures that the same queries and plots accept, `ces.relabel(...)`
carries a structure through a node relabeling, and
`pyphi.automorphism.are_structures_isomorphic()` decides whether two
structures are identical up to a relabeling of the units.

Enumerated relation sets remain available: set
`pyphi.config.relation_computation = "CONCRETE"` to compute them for every
structure, or call `materialize()` on one. See the how-to guide
[Query relational structure](howto/query-relations.md).

### Finding complexes

Complex-finding follows the exclusion postulate exactly. `Substrate.complexes()`
returns `Complex` objects — the non-overlapping local maxima of integrated
information — resolving overlaps by the recursive exclusion cascade
(Marshall et al. 2023, Algorithm A1). Each
`Complex` records the
overlapping candidates excluded in its favor and its `exclusion_margin`,
the $\varphi_s$ gap to the best rival it beat. The
[recursive exclusion tutorial](tutorials/recursive-exclusion.md) walks
through how complexes carve up a substrate.

### Ties are resolved by the postulates

Whenever candidates tie — specified states, mechanism partitions, purviews,
system partitions, or overlapping candidate systems — PyPhi 2.0 resolves
the tie the way the theory says to: by escalating through the postulates
(the IIT 4.0 S1 tie supplement), at every selection point. A tie that survives the cascade is reported as a tie: the tied
set is carried on the result (`sia.ties`, partition and state ties on
repertoire analyses, purview ties on MICE), survives serialization, and a
tie the postulates cannot adjudicate at all yields a null result with an
explicit reason. Outcomes are deterministic — across runs, across parallel
backends, and regardless of worker scheduling. See
[Break ties deliberately](howto/tie-breaking.md).

### Intrinsic meaning and matching

`pyphi.matching` implements the perception and matching framework of
Mayner, Juel & Tononi (2024,
[arXiv:2412.21111](https://arxiv.org/abs/2412.21111)). A
`PerceptualSystem` embeds a complex in an environment through a sensory
interface; each stimulus triggers a state of the complex, and the portion
of the Φ-structure that stimulus evokes is the *perception* — its intrinsic
meaning for the system. `Perception` decomposes perceptual richness by
distinction, relation, and Φ-fold; `Differentiation` measures how much the
triggered structures differ across a set of stimuli (with a closed-form
variant that needs no relation enumeration); and
`MatchingAnalysis.matching()` estimates *matching* — how much more
perceptual differentiation the environment evokes than random noise — with
seeded paired sampling and the per-trial raw values kept on the result.
Composable environment generators (`segment`, `point`, `noise`,
`superpose`, `mixture`) build world distributions over the sensory
interface, and the paper's mechanism library is ported into
`pyphi.substrate_generator`, so perceptual substrates can be built natively.

Matching can also be computed without sampling.
`MatchingAnalysis.exact_matching()` evaluates the expectation over every
stimulus sequence of a given length in closed form, so the value has no
sampling error and needs no seed; for 256 stimuli it takes about 0.3 s to
cover every sequence length from 2 to 20.

(whats-new-estimate)=
### Estimate substrates from data

When the TPM is measured rather than known, `pyphi.estimate` keeps the
uncertainty attached. `estimate_substrate(data, regime=...)` builds a
`SubstratePosterior` from perturbational transition pairs or an
observational trajectory, with a `CoverageReport` recording which states
the data actually constrained. Any existing computation applies to
posterior samples unchanged, and `phi_posterior()` propagates the posterior
through the analysis by Monte Carlo, reporting the full mixture — the
probability the system is integrated at all, conditional and unconditional
quantiles, raw φₛ samples, and which unit set is maximal per sample.
Coercing the result to a bare float raises, pointing at the summaries that
respect the uncertainty.

### Explore the substrate landscape

IIT quantities are functions of the substrate's parameters, and PyPhi 2.0
treats them that way. `pyphi.landscape` evaluates the analysis along
continuous parameter axes: `landscape_section()` tracks φ, the identity of
every discrete selection (MIP, specified states), the selection margins,
and the boundaries where a selection switches; `perturb()` estimates local
derivatives and the parameter distance to the nearest selection switch.
`pyphi.optimize()` searches over connection weights for maximizers of
signed normalized $\varphi_s$ (or any other objective), seeded and with the full
evaluation trajectory saved. See
[Explore substrate parameter landscapes](howto/landscape.md).

### Know the bounds, and the cost, before you run

`pyphi.formalism.iit4.bounds` implements the certified upper bounds of
Zaeemzadeh & Tononi (2024) on distinction, relation, system, and structure
quantities, each returned with its certificate and assumptions; measured
bounds evaluated on a distinction set's per-atom profile are typically
orders of magnitude tighter and still require no relation enumeration. A
debug check (`validate_phi_bounds`) compares every in-domain result against
the theorem-certified ceilings.

Costs are countable before anything runs: `pyphi.estimate_analysis()`
counts the workload of a single-system analysis — system partitions,
mechanisms, purview evaluations, mechanism-partition sweeps — without
computing any φ, and `SearchBounds.estimate()` does the same for the grain
search. These pre-flights power admission checks in the MCP server and the
cluster-campaign planner, so an intractable run is refused with numbers
instead of discovered by timeout.

## An interface for AI assistants

Two tools help an AI assistant work with IIT, and they are meant to be used
together. **IIT Expert** answers questions about the theory from its primary
literature: the IIT wiki, the papers, and a glossary of the axioms, postulates
and measures, citing the paper, section or equation each claim comes from. It
is hosted, so there is nothing to run locally. **The PyPhi MCP server** does
the computing: it runs locally, in the Python environment where PyPhi is
installed.

The server (`pip install pyphi[mcp]`, then `pyphi-mcp`) has tools to build
substrates, run and inspect analyses, render the built-in visualizations,
estimate costs, and prepare and collect cluster campaigns. It also bundles a
citation-checked IIT reference and guided prompts for explaining a result in
plain language, porting pre-2.0 code, turning a natural-language description
into a valid substrate, and planning a cluster campaign step by step.

The server is built to stay up through a long session. It keeps the 64 most
recently used results and 128 substrates (both limits can be changed) and
drops the least recently used beyond that, so its memory use is bounded. An
identical request returns the result it already holds, `list_results` and
`forget` show and release what it is holding, and a request that names a
dropped result is told how to compute it again.

`pyphi-mcp install` registers the server with Claude Code or Claude Desktop.
It also offers a `pyphi` skill, which teaches an assistant the 2.0 API, for
Claude Code, Codex and Cursor, and offers to install the IIT Expert plugin.
See
[Use PyPhi with an AI assistant](howto/ai-assistants.md) and
[The PyPhi MCP server](howto/mcp-server.md).

## Performance and scale

(whats-new-exact-searches)=
### Exact partition searches from per-unit tables

Finding a minimum partition used to mean building a partitioned system for
every candidate partition and computing its probabilities from scratch. The
units of a substrate are conditionally independent given the previous state,
so the probability under any partition is a product of one factor per unit,
and a unit's factor depends on the partition only through which of that
unit's inputs the partition replaces with noise. A unit with $m$ inputs
therefore has $2^m$ possible factors, however many partitions there are.
PyPhi 2.0 tabulates those factors once per system and reads the value of
every partition from the table.

Nothing is approximated: the searches return the partition, the ties and the
margins that an evaluation of every partition returns, which the test suite
checks by running both.

- **System partitions.** Every directed set partition is evaluated: all at
  once for up to 8 units, and in a stream for 9 and 10. The system analysis
  of the Fig. 6D system of Albantakis et al. (2023), which has 6 units, went
  from 35.4 s to 0.10 s on the first call (17 ms once cached). An
  integrated 10-unit system, with 40,124,922 partitions, takes about 31 s. A
  system of 11 or more units is searched as before.
- **Mechanism partitions.** A mechanism and purview of five units each have
  48,001 joint partitions, and eight units each have 2.5 billion. Pairs with
  at most 10,000 partitions are tabulated. Larger ones, up to nine units on
  each side, are searched with a bound that rules out most groups of
  partitions without visiting them, and the partitions that remain are
  evaluated exactly. An irreducible pair of eight units each takes under
  half a second, and the cause–effect structure of the Fig. 6D system went
  from 16.5 minutes to 13.2 s.

These searches apply under the default settings: directed set partitions of
the system, all joint partitions of each mechanism and purview, and the
generalized intrinsic difference. Under another partition scheme or measure
PyPhi evaluates each partition as before. On the ring systems of the
complexity benchmarks, this makes the default scheme of all joint partitions
faster than the bipartition and wedge-tripartition schemes that used to be
the cheaper choice. The
[computational complexity](theory/computational-complexity.md) page has the
measurements.

### How it got so fast: 11 exact algorithmic breakthroughs

Every speedup below is mathematically exact—the fast IIT 4.0 partition kernels
only *select* the winning, tied, and runner-up partitions, then re-evaluate
them through the reference `evaluate_partition` (falling back automatically on
any discrepancy above $10^{-11}$):

1. **Per-unit factor tables (`System.sia`, `find_mip`):** Any partitioned
   repertoire is a product of per-unit factors depending only on which inputs
   are cut. Precomputing each unit's $2^m$ factors once lets vectorized table
   lookups score millions of partitions instead of rebuilding repertoires from
   scratch (up to $1{,}040\times$ faster at 7 units).
2. **Streamed exact pruning (9–10 unit SIA):** Materializing all 40M partitions
   at 10 units at once would require huge arrays. Streaming blocks of 1,024
   set partitions and discarding any whose normalized $\varphi$ exceeds the
   running cutoff keeps memory tiny while evaluating every partition exactly
   (31.4 s for 10 units).
3. **Separable Dinkelbach bounds (large mechanism MIPs):** Above 10,000
   partitions, fixing the source-side partition makes $\varphi$ additive over
   target units. Dinkelbach's fractional-programming method yields an exact
   lower bound per source partition, pruning almost all of billions of cuts
   before exact tie-preserving evaluation (an 8-over-8 pair with 2.54 billion
   partitions in 207–269 ms).
4. **Factor-product and variable-elimination repertoires (`repertoire_algebra`):**
   Forward cause repertoires multiply directly over per-mechanism factors, and
   unconstrained effect repertoires eliminate mechanism units greedily one by
   one instead of averaging over all $2^n$ states—keeping intermediate arrays
   small and slashing inner-loop overhead.
5. **Compact parent-only `FactoredTPM`:** Previously every unit's factor lived
   in an $n$-dimensional array with singleton axes, hitting NumPy's 64-dimension
   wall and bloating indexing. Storing each unit strictly over its parents
   lifts the 64-unit storage cap (100-unit build in 10.6 ms) and accelerates
   63-unit row lookups $157\times$.
6. **Boolean variable elimination for reachability (`validate.state_reachable`):**
   Checking whether a state has a reachable predecessor no longer builds an
   $O(2^n)$ joint distribution. Contracting boolean support indicators over
   sparse parent scopes solves 26-unit reachability in 2.2 ms ($6{,}680\times$
   faster, avoiding floating-point underflow).
7. **Closed-form partition counting (`estimate_analysis`):** Instead of
   enumerating `all_joint_partitions` just to count them (minutes on 10–12
   units), built-in schemes compute exact partition counts via closed-form
   sums over Stirling numbers, dropping 10-unit pre-flight estimates from
   67.9 s to 2.8 ms ($24{,}400\times$).
8. **Closed-form matching, richness, and differentiation:**
   `Perception.richness` and `analytical_differentiation` previously enumerated
   relations or ran $2^K$ inclusion–exclusion. Closed-form distinction algebra,
   overlap-only corrections, and subset-count tables eliminate cancellation,
   accelerate differentiation $2{,}130\times$ and richness $386\times$, and
   unlock exact analytical `exact_matching` (314 ms at 256 stimuli).
9. **Step-by-step macro contraction and kernel memoization:** Computing
   multi-step ($\tau > 1$) macro sequence distributions previously formed huge
   joint trajectory arrays. Contracting one timestep at a time cuts 10-unit
   contraction $277\times$ in time and $58\times$ in RAM, while
   content-fingerprint memoization avoids recomputing identical macro kernels.
10. **Lazy projection and DFS-pruned relation faces (`visualize`):**
    `CESProjection` eagerly computed faces via brute-force $3^k$ Cartesian
    products even for edge-free views. Making faces lazy, pruning empty
    purview intersections depth-first in `Relation._faces`, and using
    closed-form pair sums makes Figure 7 plots $52\times$ faster and exact.
11. **Cached provenance and hot-path trimming:** Caching `Provenance`
    environment metadata ($108\times$ faster per call) and capturing it only
    for winners, deduplicating states in `analyze_trajectory`, using bitmasks
    for `block_reducible`, amortizing memory-governor checks, and skipping
    startup registry imports on unchanged YAML eliminated constant-factor drag
    across the codebase.

### Faster across the board

Several changes compound into orders-of-magnitude speedups:

- Every configuration change used to serialize the entire config to disk —
  including the scoped overrides the compute pipeline makes internally.
  Removing that overhead made hot paths ~60–300× faster.
- The repertoire computations were rewritten as a stateless kernel;
  evaluating a system partition is roughly 18–20× faster than in the
  pre-2.0 implementation.
- The cause-side Bayesian inversion evaluates as a sum-product contraction
  over the factored TPM's dependence structure instead of materializing the
  joint likelihood over all substrate units, so a small system embedded in
  a large, sparsely connected substrate is now tractable on the cause side.
- Caches are keyed on the mathematics rather than object identity:
  reconstructed systems, relabelings, and same-topology parameter sweeps
  reuse each other's results.
- The specified-state computation no longer materializes the full state
  space — memory drops from 2ⁿ repertoires to one — and parallel dispatch
  decisions were retuned against measured per-item costs.

These are per-partition and per-structure gains; end-to-end wall time also
depends on how many partitions the configured scheme sweeps, and the
default system partition scheme changed in 2.0 to the paper-faithful
`DIRECTED_SET_PARTITION`, which evaluates a larger partition family than
the 1.x default. So a run under default settings is not directly comparable
to a 1.x timing, and can even take longer despite the faster kernel.

The [computational complexity](theory/computational-complexity.md) page
derives where the time goes and measures which
configuration choices extend the tractable system size.

### Parallelism, overhauled

Parallel execution runs on a single scheduler abstraction with process,
thread, and Dask backends; on free-threaded Python builds the thread
backend is selected automatically. Work is packed into cost-balanced
chunks using cheap per-item cost estimates, dispatch thresholds are tuned
to measured per-item costs, and workers install the caller's exact
configuration — so `config.override(...)` scopes apply on every backend,
and parallel results are identical to sequential ones, including tie
resolution. See [Parallelize computations](howto/parallel.md).

### From laptop to cluster

`pyphi.campaign` turns a computation into a directory of self-contained
batch jobs for an HTCondor pool: `prepare()` packs the work into
cost-balanced tasks and writes a submit file, `status()` and `collect()`
work purely from output files, and resubmitting failures is just running
`condor_submit` again. For a single system too large to analyze whole,
`prepare_ces()` distributes the cause-effect structure computation itself:
a `CESScope` declares which mechanisms and purviews are feasible, shards
are planned to a per-job budget, and `collect()` reassembles the exact
structure — tie sets preserved — with a certified scope report bounding
what the scope excluded. Within the scope every value is exact: a scope
narrows the computation, it never approximates it. A Dask backend covers
the interactive path: connect a `distributed.Client`, set
`config.parallel_backend = "dask"`, and PyPhi's parallel levels spread over
the cluster. See [Run campaigns](howto/campaigns.md) and
[PyPhi on CHTC](howto/chtc.md).

## Ergonomics and quality of life

### Results explain themselves

Every result can account for itself:

- `result.explain()` reports why a Φ/φ/α value came out as it did: which
  short-circuit conditions applied, the winning and runner-up partitions
  and the φ gap between them, and the binding direction.
- `result.diff(other)` compares two results: Δφ, whether a MIP change is
  real or a reshuffle among tied partitions, gained and lost distinctions
  and relations, and which configuration differences could account for the
  change.
- Selection margins quantify how decisively each choice was made — the gap
  to the runner-up partition, purview, and specified state — at the system,
  mechanism, and complex levels, with an `effectively_tied` flag when a
  margin is within numerical precision of zero.
- Computed result objects (`sia`, `ces`, and other analysis results) carry the
  exact configuration snapshot that produced them (`.config`) and a provenance
  record (pyphi version, git revision, timestamp, dependency versions), so a
  saved result is self-describing and
  `pyphi.config.override(**sia.config.as_overrides())` reruns it
  exactly.

### Every result displays itself

Every result type renders as a structured card — grouped sections, readable
numbers, collections as tables — in the terminal, and as styled HTML in
notebooks, with node labels used throughout and multi-valued states written
as subscripts (`A₂`). Verbosity levels control how much is computed and
shown, large tables truncate rather than flood the terminal, and
`to_pandas()` exports labeled, analysis-friendly data from every
displayable type. The visualization module gains five views of a
cause-effect structure on one projection layer — the 3-D hypergraph, an
inclusion lattice, a composition scatter, a shared-φ matrix, and a
per-degree spectrum. All five render analytically-computed structures, and
four of them are exact however many relations there are: the lattice,
scatter, matrix and spectrum take their relation quantities from closed
forms. Only the hypergraph draws individual relations, the strongest
`max_relations` of them, and says in its title how many it left out.
Individual relations are materialized only when a view first needs them.

The value types also bridge to the graph ecosystem: `Substrate.to_networkx()`
and `from_networkx()` convert to and from labeled directed graphs,
`to_graphml()` and `to_adjacency()` export for graph tools, and
`Substrate.to_dbn()` unrolls the substrate into a two-timeslice dynamic
Bayesian network — all built on the TPM-inferred causal connectivity by
default, so the exported graph reflects the actual dynamics rather than the
declared connectivity matrix.

See [Visualize results](howto/visualize.md) and
[Export results](howto/export.md).

### Save anything, load it anywhere

`pyphi.save(obj, path)` and `pyphi.load(path)` (and `.save()`/`.load()` on
result objects) serialize every result type through typed schemas, as JSON
or compact binary msgpack, with transparent gzip for `.gz` paths. Files are
an order of magnitude smaller — a phi-structure that was 1.3 MB is now
56 KB — numpy arrays are stored exactly, and every computed field
round-trips, including tie sets, margins, the config snapshot, and
provenance. An opt-in disk cache (`disk_cache_results`) makes repeated
top-level computations load instead of recompute, keyed on the system's
mathematical content, the result-affecting configuration, and the pyphi
version. See [Save and load results](howto/save-load.md) and
[Caching](howto/cache.md).

### Smaller conveniences

Many changes are small on their own and add up to a library that is easier to
live with:

- **Every displayable object exports to pandas.** `to_pandas()` returns a
  labeled DataFrame: one row for a single result, so rows from different
  results concatenate, and one row per element for a collection, on
  analyses, structures, distinctions, relations, TPMs, partitions, and
  state specifications alike. `sweep()` returns its results the same way.
- **Results cannot change after they are computed.** Analyses, cause-effect
  structures, distinctions, partitions and state specifications are
  immutable: assigning to a field raises, and the cut matrix of a partition
  is read-only. They are also hashable, so results can be dictionary keys,
  set members and cache keys.
- **Results print well in a list.** Under IPython and Jupyter, a result
  nested in a list, tuple, or dict prints its one-line compact form instead
  of stacking full cards; on its own it still prints the card. Long tables
  truncate at `repr_max_table_rows` (default 50) with a count of what was
  left out.
- **φₛ and Φ are labelled distinctly everywhere.** A result computed under
  an earlier version of IIT also says so on its card and in
  `Analysis.formalism`.
- **Cheaper partial computations.** `pyphi.analyze(..., compute="sia")` or
  `compute="distinctions"` computes only what you asked for; the latter
  skips the system-partition search, which dominates on sparse substrates.
- **Configuration mistakes fail early and say why.** An option whose name
  only changed case still works under its 1.x uppercase spelling, with a
  `FutureWarning` giving the new name. Any other 1.x name raises a
  `ConfigurationError` that gives its replacement, a misspelt option gets the
  closest real one, and an incompatible combination names both fields and a
  fix, whether it comes from an assignment, an `override` or a configuration
  file. Flat writes like `pyphi.config.precision = 6` are routed to the right
  layer. Logging is off unless you call `pyphi.enable_logging()`.
- **The examples are a registry.** `pyphi.examples.EXAMPLES` maps each
  category to its builders, the
  [example networks](reference/examples.md) page renders every substrate's
  card and connectivity graph from the object itself, and
  `Substrate.inactivate()` builds a lesioned substrate in one call.
- **Files that describe themselves.** `pyphi.provenance.save_json`,
  `save_npz`, and `save_dataframe` put the parameters in the filename,
  refuse to overwrite, and embed a provenance record that
  `read_metadata()` reads back without loading the payload.
- **Guided errors.** Iterating an analytical relation set raises a
  `TypeError` that points at `strongest(k)`, `materialize()`, or the
  `CONCRETE` setting; coercing a φₛ posterior to a float points at the
  summaries that respect the uncertainty; an intractable request fails at
  once with its estimated cost instead of by timeout.
- **Faster, lighter imports.** Submodules and optional dependencies load on
  first use, `from pyphi import *` works on a base install, and the welcome
  banner goes to stderr where it cannot corrupt captured output.
- **Caches you can see.** `pyphi.cache.info()` reports hits, misses, bytes,
  and evictions per cache; `clear(name)` and `clear_all()` reset them.
- **Type hints for your editor.** The package ships a `py.typed` marker, so
  type checkers and completions use PyPhi's annotations in your own code.
- **Reference pages generated from the code.** The configuration reference
  lists every option with its layer, default, and description; the FAQ,
  the glossary, and the [Read a result](howto/read-result.md) how-to cover
  the questions that come up first, including the letter-case convention
  for purview states.

## Reproduction and correctness

### Published results reproduce

Every published worked example is reproduced at its published precision: the IIT 4.0 paper's Figs. 1, 2, and
4, all five Fig. 6 architectures, and the three Fig. 7 panels (Albantakis
et al. 2023) — with the authors' exact weight matrices, previously
available only as figure graphics, now shipping in `pyphi.examples`; the
coarse-graining and black-boxing examples of the macro-unit paper
(Marshall et al. 2026); the Fig. 12
constellation and Φ of the IIT 3.0 paper (Oizumi et al. 2014); the
canonical OR-AND account and the three-candidate voting example of the
actual-causation paper (Albantakis et al. 2019); the multi-valued p53-Mdm2
network (Gómez et al. 2020); and the matching manuscript's environment
distributions (Mayner et al. 2024). Where a paper publishes a number, PyPhi
2.0 computes it — with two documented exceptions. The structure integrated
information of the IIT 4.0 paper's Fig. 6D, and the relation count and Φ of
its Fig. 7B, embed an ordering-dependent resolution of tied distinction
states; resolving those ties by the rule of the paper's own S1 supplement
(the state that maximizes Φ) yields strictly larger structures, and PyPhi
2.0 computes those values instead (Φ = 12395 for Fig. 6D; 13498 relations
and Φ = 19.32 for Fig. 7B). $\varphi_s$ and the distinction counts match the
figures exactly in both cases.

### Earlier versions of IIT

The earlier versions of the theory are implemented in full, so results
published under them reproduce: IIT 4.0 as first published in 2023
(Albantakis et al. 2023), and IIT 3.0 (Oizumi et al. 2014), with tie
resolution matching the 2014 paper and the PyPhi 1.x background convention on
subset systems, so published 1.x results reproduce too. Each version is
selected as a whole, by name or preset, and a configuration that mixes
versions incoherently (a distribution distance with an IIT 4.0 version, say)
is rejected when you set it rather than computing a quantity no paper
defines. See
[Reproduce results from earlier versions of IIT](howto/earlier-versions.md).

### Correctness and development

Beyond the features, 2.0 closes a long list of correctness gaps; the
[changelog](https://github.com/wmayner/pyphi/blob/main/CHANGELOG.md)
has the full accounting. The themes: formalism equations validated against
the papers (including two fixes to the Eq. 23 intrinsic-information
requirement); parallel results made
deterministic and identical to sequential ones; serialization made
complete; construction-time validation added where malformed input
previously produced wrong numbers without an error; and multi-valued
repertoires verified to machine precision against an independent reference.

Packaging is modernized: a single
`pyproject.toml`, `uv`-based development, wheels built from a clean
`hatchling` backend, and Python 3.13+. The minimum version declared for each
direct dependency is one the test suite passes with on Python 3.13, a
combination that continuous integration now runs, and the built wheel is about
21% smaller net (1.25 MB → 0.99 MB after removing unused binary partition
tables).
