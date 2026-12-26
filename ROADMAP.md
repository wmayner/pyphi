# PyPhi Strategic Refactoring Roadmap

> **⚠️ This document has ONE source of truth for status: the [Status Dashboard](#status-dashboard) below.**
> When an item lands or changes status, update its dashboard row **in the same change**. The detailed
> prose under [Design rationale & history (archive)](#design-rationale--history-archive) is historical
> context, not a status record — it has drifted before (items implemented but left described as
> upcoming), so **trust the dashboard, and verify against the code, `changelog.d/`, and git history —
> not the archive prose.** Last full audit: **2026-12-08** (pre-2.0.0 release overhaul).
>
> *Archived 2.0 development notes (`docs/superpowers/`, `experiments/`, and the 2026 audit logs) are
> preserved in git history under the annotated tag `archive/2.0-dev-notes` (`git show archive/2.0-dev-notes:<path>`).*

## Status Dashboard

**Legend:** ✅ landed · 🟡 partial (some sub-parts open) · ⬜ open (in 2.0) · ⛔ deferred — out of 2.0 (genuine blocker) · ✖️ dropped / moot.

### ✅ Landed (verified 2026-06-13)

P0 · P1 · P2 · P3 · P4 · P5 · P6 · **P6a** (free-threaded 3.14t CI lane + content-cache thread-safety: eviction/refcount bookkeeping locked, hot path lock-free) · **P6b** (graphillion removed; pure-Python relations enumeration) · P7 · **P8** (incl. `PhiFold`) · P9 · P10 · P10b · P10c · **P11 core** (Scheduler Protocol + Process/Thread schedulers + cost-sampling chunking + config-snapshot propagation) · P11.5 · P11.6 · P11.7 · **P11.8 Tier 1** · P11.9 · P11.85 · P11.86 · P11.87 · P11.88 · P11.95a · P11.95b · P11.95d · P11.95e · **P12** (factored TPM + multivalued units, incl. AC k-ary) · P14 · **P14b core** (sub-projects 1–4) · P14d (sub-projects B + A-1..A-4) · **Macro / Marshall-2024 intrinsic units** (SP1 + SP2 + SP3 + search parallelization) · **N2** (parallel≡sequential invariant) · **P11 loky-flake** (root-caused to the P9 cache-registry leak; confirmed resolved, N2 guards it) · **B1** (runtime bound-certificate assertions; `validate_phi_bounds`, on suite-wide) · **P13 SP2** (bite-rate study: bounds don't prune in the certified domain → no pruning built, SP1 is the deliverable) · **Eq-23 cap MIP-selection fix** (cap no longer shifts the system MIP; 2026 φ ≤ 2023 φ restored — found via B5) · **B9** (decimal precision oracle: GID/information-density primitives well-conditioned to ≤1 ULP — no catastrophic cancellation, no guard needed) · **B4** (Eq-23 cap differential oracle; cap-biting network = `logistic3_k8`, asserted to strictly bind — the network N1/P17 need) · **B5** (cross-formalism differential testing — all four invariants: `2026≤2023`, 3.0/4.0-reducibility refutation, `b3aaa3e5` 4.0 non-regression oracle, AC/IIT sign agreement) · **CES-completeness search** (settles P11.95c case (b)'s open theory: the CES is **not** a complete substrate invariant — neither in general nor on *complexes*; deterministic n=2 exhaustive has no non-isomorphic collisions among the 130 nonempty-CES irreducible cases, but n=3 admits explicit non-isomorphic sole complexes with identical CES under both 2023 and 2026 rules; `test/integration/test_ces_completeness.py`) · **P11.95c (a)+(c)** (substrate canonicalization — `pyphi/automorphism.py` with `substrate_automorphisms` / `substrate_canonical_form` / `are_substrates_isomorphic` / `canonical_state`, by exact behavior-aware node-permutation enumeration; **pynauty rejected** — it canonicalizes wiring not behavior, and Φ caps n below where n! matters. The per-direction φ asymmetry was confirmed a **reducible-system-only tie-break determinism issue** (the per-pair φ table is permutation-symmetric; the system MIP is non-unique when φ_s=0), fixed via a `canonical_state` Determinism tie-break in the IIT 4.0 SIA fallback; un-xfails `test_sia_per_direction_phi_multiset_symmetric`; `test/test_automorphism.py`) · **B16** (first-class `Complex` marker type: `complexes()` → `tuple[Complex, ...]`, null-object `maximal_complex()`, exclusion postulate as `validate.non_overlapping()`; advances ship-criterion #1) · **B20** (substrate ↔ networkx bridge; inferred-connectivity default) · **P14b env-gen** (matching environment generators: segment/point/noise + superpose/mixture/sample in `pyphi/matching/environment.py`; world distribution comes from stimulus generators, not a substrate stationary distribution) · **B13 scheme-constraint** (eager reject of IIT 3.0 + a non-bipartition system partition scheme, mirroring the reactive `sia_partitions` raise; EMD-precision deferral closed — POT is numerically clean; IIT 4.0 left open) · **P14b analytical-projection** (closed-form differentiation D via inclusion-exclusion over unique triggered structures; the only path to D when relations are analytical; perception-max D_p stays research) · **P14d A-5** (higher-degree relation viz: degree-≥4 faces drawn as star expansions, projection carries all degrees, `higher_faces`/`degrees=` controls, `view="spectrum"` φ-by-degree panel) · **Hypergraph view** (renamed from `simplicial_complex`; relation-as-star default + opacity fade + mechanism-anchored coincident-purview placement + rich relation/distinction hovers; `layout="embedding"` MDS/PCA composition embedding; + embedding block-weight/planar knobs and shared scatter/embedding PCA helper) · **P11.8 Tier 2** (benchmark suite rebuilt on the golden harness + nightly ASV wall-time trend; deterministic cProfile call-count gate blocks PRs; `test/integration/test_perf_counters.py`, `.github/workflows/benchmark.yml`) · **ASV nightly build fix** (the managed-env ASV path the nightly workflow depends on never ran; fixed three breakages — hatch-vcs `fallback_version` for git-less builds, `python -m build` so the wheel lands in asv's cache, and the `emd` extra in the managed install) · **Parallel engine unification** (two coexisting map-reduce implementations collapsed to one: `MapReduce` class → `pyphi.parallel.map_reduce()` function over the Scheduler Protocol, all 10 call-sites migrated, vestigial execution tree deleted, helpers deduped, backend selection now honored; ~900 lines removed, result-preserving; prerequisite for B18) · **B18 adaptive chunking** (activated `size_func`: pure `cost_balanced_partition` LPT packing + a `num_workers` chunk-count floor — de-risked at 2.8–3× with no overhead penalty; cheap cost proxies wired at relations/purview/concept; result-preserving) · **logging rework** (silent by default — a `NullHandler` on the `pyphi` logger, the root logger untouched, no auto-written `pyphi.log`; `pyphi.enable_logging(level, file)` is the opt-in; the three `log_*` config options + the `configure_logging` callback removed) · **substrate_modeler mechanism library** (ported Bjørn Juel's `substrate_modeler` into `pyphi.substrate_generator`: 16 unit mechanisms in `mechanisms.py` incl. the state-dependent endorsement `resonator`, the 6 composite-combination strategies + `composite()` in `mechanism_combinations.py`, and a `create_substrate(node_params)` factory; the stateless self-loop mapping reproduces the original's `dynamic_tpm` byte-for-byte — golden fixtures from the original, the matching-paper perceptual substrate built natively and run through the P14b `PerceptualSystem`; lets the matching repo drop `substrate_modeler`. Excluded: `stabilized_sigmoid` reproduces the documented intent not the original's swapped-axis bug; the original `mismatch_pattern_detector` is broken and asserted to intent instead)

### ⬜🟡 Remaining 2.0 work — *the schedule lives in [Remaining 2.0 Work](#remaining-20-work)*

| Item | Status | Wave | One-line |
|---|---|---|---|
| Actual causation | ✅ landed | 1 | Transition support and scalar ratios, directional candidate generation, one link per mechanism and direction, complete system cut ties, separate nexus ties, and replayable results. The AC resolver also handles repeated representations of an identical cut. |
| Single-formalism presentation | ✅ landed | 1 | Docs, README, MCP content and skills present the default as IIT (no "IIT 4.0 (2026)" labels; φₛ defined directly as min(φ_c, φ_e, ii)); earlier versions documented once in `docs/howto/earlier-versions.md`; card shows the Formalism row only for non-default results; MCP `formalism="iit3"` example fixed |
| IIT Expert distribution | ✅ landed | 1 | IIT Expert (learniit.org) published as one plugin for Claude Code, Codex and Cursor (`wmayner/iit-expert-plugin`, bundling the `iit-expert` skill and the `mcp.learniit.org` connector); `pyphi-mcp install` retires the `iit` skill (removing copies earlier versions wrote) and offers the plugin through each agent's own plugin commands (`--iit-expert`/`--no-iit-expert`); Cursor no longer gets a duplicate `pyphi` skill; new docs hub `docs/howto/ai-assistants.md` with a landing-page card each for IIT Expert and the MCP server. Spec/plan: `docs/superpowers/{specs,plans}/2026-09-26-iit-expert-distribution*` |
| Version-only override mislabels results | ✅ landed | 1 | `config.override({"iit.version": "IIT_4_0_2023"})` (or `version:` alone in `pyphi_config.yml`) was accepted and kept the default measure, labeling a current-definition value (Fig 1A aB φₛ 0.0405, not 0.1719) as 2023. The `system_measure_matches_requirement` constraint (`pyphi/conf/constraints.py`) now requires the system measure to apply the Eq. 23 requirement exactly when the version is defined by it, in both directions |
| Cache-key hash collisions | ✅ landed | 1 | `FrozenMap.__hash__` hashed the key set and the value set separately, so the 2ⁿ mechanism-state conditions the repertoire cache keys on collapsed onto three hashes and every cache operation became a linear scan under `Mapping.__eq__` — quadratic in cache size, present since the class was written (`f99b6694`, 2022-11-21) and reported externally. No value changes; a 10-unit specified-state search drops 55 s → 0.2 s, a 16-unit one from days to ~1 min. The same call also cached one full repertoire per system state and read each back once (order 4ⁿ cells, zero hits), exhausting memory at 16 units; the full-state sweeps now run under a `transient_repertoires` scope (14 units: 1.2 GiB → 0.14 GiB). **Harness gaps closed in the same change**, since neither the φ goldens nor the call-count gate could see a cost-per-operation regression: a declared registry of every cache-key type with a hash-separation assertion plus an instrumented discovery test that fails on an undeclared key type; collision-handling frames added to the perf-counter pins (they move on the 3-unit fixtures, so this was catchable in 2022); a `specified_state` perf grain with 10- and 12-unit ring fixtures, above the golden zoo's 4-unit ceiling; a cache-occupancy assertion at 10 units (11 vs 11,264 admissions); and a `specified_state_evaluations` axis in `estimate_analysis` + the MCP guard, which previously reported the state space as a decorative weight and charged the search to no axis (limit pinned to the kernel's own sweep bound, 16 binary units). Calibrating that limit exposed a third defect: the sweep bound was checked only on the effect direction while `Direction.both()` walks cause first, so an oversized system spent its entire cause sweep before anything refused — both directions now share one check. Every guard verified to fail against the reverted bug. **Follow-up 2026-08-15:** profiling the suite's slowest test (`fig6d_specialized`, 290 s, ~40% of the slow lane) found the mechanism-MIP sweep materializing its partitions before evaluating any — 31.9 M built to evaluate 4.4 M, the short-circuit stopping evaluation but not construction. Consuming them lazily (completeness now read from the memoized `partition_sweep_count` instead of `len()`) is 20% faster and 61% lighter, bit-identical across every φ, MIP, specified state and partition margin. The same profile reversed the `FrozenMap.__eq__` rejection: that workload calls `Mapping.__eq__` 18.4 M times rather than 76, where the fast path is worth 8.6%; `frozen_map.py:__eq__` joins the pinned frames so the sentinel still fails the same 11 tests against the reverted hash. |
| p53-Mdm2 golden | ✅ landed | 1 | Multi-valued p53-Mdm2 (ternary p53 + binary Mdm2; `examples.gomez_p53_mdm2_substrate`) reproduces Gómez 2020 Fig 3A — `Φ(001)=0.44` over 3 mechanisms — under the paper's exact config (`AID` + wedge tripartition + `SUM_SMALL_PHI`). **First k>2 golden under IIT 3.0** (`gomez_p53_mdm2_iit3_aid`) + an N1 paper-reproduction test. (Paper used `MEASURE='AID'`, **not** EMD — EMD is unavailable for non-binary; this needed only the IIT_3_0 AID/ID measure-name fix, not k-ary EMD. k-ary EMD also landed separately — EMD now works on multi-valued substrates; see below.) |
| N1 paper-reproduction suite | ✅ landed | 1 | Acceptance suite (`test/integration/test_paper_reproduction.py`) reproduces every published worked example with paper-sourced pins: **IIT 4.0 (2023) Figs 1/2/4, all of Fig 6 (A–E), all of Fig 7 (A/B/C)**; IIT 3.0 (2014) Fig 12; AC 2019 Fig 6; Gómez 2020 Fig 3A. **2026-09 (2.0.0 release pass):** Mayner et al. 2026 Figs 2/3/4, Marshall et al. 2023 Figs 1/2/3, AC 2019 Figs 7–16 (`test_paper_reproduction_ac.py`, incl. the first multi-valued AC reproduction), Barbosa 2020 Figs 2–4 (with documented deviations where PyPhi's thresholds differ from the papers' quoted values). The previously-blocking **Fig 6 A/B/D/E + Fig 7 weight matrices (graphical-only in the paper) were supplied by the authors** and ship as `examples.iit4_2023_fig6{a..e}_substrate` / `iit4_2023_fig7_substrate` / `iit4_2023_fig7_inactivated_substrate` (+ `*_system`); 2.0 reproduces the **published** φ_s/Φ/distinction-relation counts to 2-dp (6A bottleneck, 6B modular, 6C copy-ring, 6D specialized Φ=12395 via analytical relations [documented S1 tie-resolution exception vs published 11452], 6E exclusion; Fig 7 A/B with 13740/13498 relations, Φ=22.26/19.32 [Fig 7B documented S1 tie-resolution exception vs published 13111/18.55]; **Fig 7C** E-*inactivated* φ_s=0.11, 14 distinctions, 363 relations, Φ=3.35). **Fig 7C resolution:** "inactivation" is a *lesion* — E's state frozen into the dynamics (`fig7_substrate().inactivate({"E": 0})`, the `Substrate.inactivate` lesion), a **distinct** operation from a background-conditioned subsystem; built that way 2.0 reproduces the panel exactly. The discrepancy localized to mechanism {A} (the unit most coupled to E, weight 0.8) and was verified **byte-identical to the pre-refactor `b3aaa3e5`** (no regression). For **Fig 6**, the authors' *working notebooks* carry pre-final φ magnitudes differing from their own published figures (a scheme sweep over all 8 system schemes reproduces none); 2.0 matches the published *figures* — so only the notebooks' weights + structure are reused. |
| B5 cross-formalism diff testing | ✅ landed | 1 | All invariants landed: `2026≤2023` (caught+fixed an Eq-23 cap MIP-selection bug); "3.0/4.0 agree on reducibility" **refuted** (witness pinned); `b3aaa3e5` 4.0 non-regression oracle (4.0 `signed_phi` reproduces pre-refactor raw φ to machine epsilon, clamped φ = `max(0,raw)`); **AC/IIT sign agreement** (AC α and IIT GID share sign — both `log2(p/q)` of the same repertoire primitive, GID = selectivity·α with selectivity ≥ 0) |
| cause/effect rename | ✅ landed | 2 | `cause_tpm`/`effect_tpm` → `cause_marginal`/`effect_marginal` (+ `proper_*` variants, module funcs, internal helpers); they are causal marginals (Eq. 3/4), not TPMs. No value change |
| N8 provenance stamp | ✅ landed | 2 | `Provenance` record (`pyphi/provenance.py`: pyphi version, git sha + dirty flag, ISO-UTC timestamp, wall-time, optional seed, Python/numpy/scipy versions, platform) auto-stamped as a sibling `provenance` field alongside the P10 `config` snapshot on the four top-level result types (IIT4 SIA, IIT3 SIA, CES, AcSIA). Wall-time filled at the IIT `sia`/`ces` compute entry points (`AcSIA` carries provenance without wall-time); equality stays φ-based so provenance never pollutes comparisons, diffs, or goldens; `pyphi.serialize` round-trips it. Renders at a new top display tier `PROVENANCE` (`repr_verbosity=4`). Users can re-stamp their own `note`/`seed` via `result.with_provenance(...)`. Estimator metadata is a read-only snapshot with independent nested values. Absent provenance stays unknown on load. |
| P14b env-generation | ✅ landed | 2 | Environment generators in `pyphi/matching/environment.py`: `segment`/`point`/`noise` produce world distributions over a sensory interface, composed via `superpose` (independent OR — the paper's overlay-on-noise) and `mixture`; seeded `sample` for inspection. `MatchingAnalysis` now runs without a hand-coded world distribution; reproduces the manuscript's E1/E2/E1b/E3. **Scope correction:** the paper defines the world distribution via stimulus generators, *not* a substrate stationary distribution — so `stationary_distribution`/Metropolis-Ising (substrate construction) stay out of scope (deferred; would live in `substrate_generator`). |
| P14b analytical projection | ✅ landed | 2 | Closed-form differentiation D (`Differentiation.analytical_differentiation`): inclusion-exclusion over unique triggered structures, `Σ_T (-1)^(|T|+1) AnalyticalRelations(∩ D_k).sum_phi()` (`2^K-1` analytical calls, no concrete relation enumeration). Equals the concrete `differentiation` where that runs, and is the only path to D when relations are `AnalyticalRelations` (not iterable). The perception-maximized projection (D_p; weight has a mean-of-triggering factor that breaks the pure-min algebra) stays open research. |
| P14d `to_pandas` consolidation | ✅ landed | 2 | One labeled-export convention: scalar-record→Series, `Distinctions`→mechanism-indexed DataFrame, state specs→tidy long-format, `TriggeredTPM`→wide matrix (reconciled byte-identical); units-as-labels (k-ary aware); `json_normalize` heuristic removed |
| P14d A-5 | ✅ landed | 2 | Degree-≥4 relation faces are drawn as star expansions (hub at the face centroid, sized/colored by φ, spokes to each endpoint) in the hypergraph view (then named `simplicial_complex`) — previously dropped. Projection carries all face degrees; `higher_faces` show element (default-on) + `degrees=` knob; new `view="spectrum"` φ-by-degree panel (count + Σφ). Convex-hull blobs deferred; skeleton expansion rejected. |
| Hypergraph view overhaul | ✅ landed | 2 | Post-A-5 refinement of the relational 3-D view, **renamed `view="simplicial_complex"` → `view="hypergraph"`** (it draws a hypergraph — MICE vertices, relations as hyperedges of any arity — not a downward-closed simplicial complex). Every relation is a star expansion by default; `star_min_degree` restores degree-2 lines / degree-3 triangles. Faces fade by opacity on a fixed hue (low-φ recede); coincident purviews separated by leaning each toward its mechanism (deterministic, collision-free; `endpoint_placement`); rich hovers for relations and distinctions; one shared `relation φ` colorbar. New `layout="embedding"` positions each MICE by a deterministic composition embedding — `embedding_method` `"mds"` (default, classical MDS of a purview-overlap distance) or `"pca"` (`render/embedding.py`). `SimplicialComplexGeometry`→`HypergraphGeometry`; theme knobs for hue/spokes/hub-size. Follow-ups landed (2026-06-22): embedding block weights exposed as `HypergraphGeometry` knobs (`embed_purview_weight`/`embed_mechanism_weight`/`embed_direction_weight`); flat 2-D embedding toggle (`embed_planar`); the sign-fixed PCA SVD and coincident-spread are now shared between the scatter and embedding renderers (`render/common.py` `spread_coincident` + `render/embedding.py` `pca_embed`, byte-identical scatter output). Deferred: convex-hull blobs. |
| P11.95c (a)+(c) | ✅ landed | 2 | Substrate canonicalization (`pyphi/automorphism.py`, exact behavior-aware enumeration — pynauty rejected); canonical-state tie-break un-xfails the strict permutation invariant. At φₛ = 0, whole systems, subsets and null analyses now use the current state and the effective TPM to choose among tied readings (#163). Campaign collection shares the diagnostic choice. A warning flags any remaining dependence on input order after the bounded search. |
| P6b | ✅ landed | 2 | graphillion **removed** (not ported to OxiDD). A pre-design spike showed the ZDD is not load-bearing: the relations candidate family equals `combinations_with_nonempty_intersection` over distinction purview-unions (byte-identical on real networks; pure-Python is faster in the concrete-relations regime, and the >10⁶ regime uses `AnalyticalRelations` rather than concrete enumeration). Concrete relations enumeration is now a lazy pure-Python DFS (`pyphi/combinatorics.py`, prunes on empty running intersection); the `powerset_family`/`union_powerset_family` ZDD wrappers are gone. Closes the last no-GIL gap (no C extension on the relations path) and drops the macOS libomp source-build. OxiDD rejected: its Python ZBDD bindings lack enumeration/`set_size`/list-construction, so a port would swap one C-ext dep for a younger one to preserve a structure the spike proved unnecessary. |
| B7 unified PartitionAlgebra | ✅ landed | 2 | Total `removed_edges()`/`num_connections_cut()` on every partition type (efficient structural overrides validated vs `cut_matrix`), `refines()`/`coarsens()` refinement partial order + `lex_key` total-ordering dunders; replaced the `except AttributeError: return None` φ-norm hack with explicit None handling. No value change |
| B13 config validator | ✅ landed | 2 | Eager rejection of cross-field config conflicts (`pyphi/conf/constraints.py`): measure↔version combos, and now `IIT_3_0` + a `system_partition_scheme` outside `{DIRECTED_BIPARTITION, DIRECTED_BIPARTITION_CUT_ONE}` (mirrors the reactive `sia_partitions` raise eagerly via a shared `compatible_system_partition_schemes` source of truth on the formalisms). Two-field error + fix; `validate_config` opt-out; failed apply restores state. Confirmed `2023+II` is *valid* (cap follows the measure, not the version) — so no `II⟹2026` rule. **Both deferrals closed by confirmation experiment (seed 20260618):** EMD under POT is numerically clean (noise floor machine-epsilon; IIT 3.0 phi stable across precision 6–13, identical MIP) → no precision constraint; IIT 4.0 computes a well-defined per-scheme phi for any system scheme → left open (`compatible_system_partition_schemes = None`). **2026-10-11:** the check now runs on every write (attribute and item assignment, layer and sub-namespace replacement), not only `override`/`load_yaml`; a rejected write is undone; worker `install_snapshot` stays unchecked. |
| B16 `Complex` marker type | ✅ landed | 2 | First-class `Complex` (exclusion as a checkable invariant); advances ship-criterion #1 |
| B19 CM/TPM consistency check | ✅ landed | 2 | Default-on `validate_connectivity` rejects an under-specified CM (omits a TPM-implied edge → silent φ under-count); over-specification stays legal. New k-ary-correct `FactoredTPM.infer_cm`/`infer_edge` (per-factor, precision-aware, `rtol=0`); the legacy `JointTPM.infer_cm` was **not** reused — it is binary-only and unsound for k-ary. `validate.connectivity` wired into `validate.substrate`; sibling to B13 |
| B20 substrate graph bridge | ✅ landed | 2 | `Substrate.to_networkx()`/`from_networkx()`, `System.to_networkx()` (state + membership node attrs), GraphML/adjacency export, and IIT-relevant topology helpers (`pyphi/graph.py`). Defaults to the **TPM-inferred** causal connectivity (B19 `infer_cm`) so over-specified-`cm` phantom edges are dropped; `connectivity="declared"` uses `cm` verbatim. `from_networkx` inherits B19's under-specified-topology rejection (the inverse footgun — silently marginalizing a real edge — is a `ConfigurationError` by default). networkx stays optional (deferred import, `visualize` extra; never loaded at `import pyphi`). Excludes weights and BN/CPD semantics (→ N11). |
| B21 unified display model | ✅ landed | 2 | Unified `_describe()` model in `pyphi.display` + pluggable ASCII (boxed-card) and styled-HTML backends; every result type migrated (full `_repr_html_` coverage); `repr_verbosity` read in one place; dead `fmt.py` composers removed (1168→530 lines). Vertical cards, full readable labels, decimal-consistent numbers, collections→tables, leaf rendering for embedded values; `rich` deferred behind the backend seam. Coverage invariant + SIA golden in `test/test_display.py`. Foundational for B8/B15. |
| B8 `result.explain()` | ✅ landed | 2 | `.explain()` on every top-level result (4.0/3.0 SIA, RIA/MICE/Distinction, AcSIA/AcRIA/CausalLink/Account) returns a typed, `Displayable`, `to_pandas`-able `Explanation` of why a Φ/φ/α came out as it did (fired null reasons; winning + runner-up partition + φ-gap on the system SIAs — RIA/MICE/Distinction explanations carry findings but no runner-up; binding cause/effect direction). Partition runner-up ties use the minimum eligible score at the configured precision across the general, table, streamed, DP and campaign paths. Unified the two divergent `ShortCircuitConditions` enums into one flat `NullResultReason` (+ `.level`); a confirmation experiment split out `NO_WEAK_CONNECTIVITY` for AC (its `is_weak` is strictly weaker than IIT's `is_strong`). Runner-up retained at the IIT MIP-selection sites (AC reduces with a streaming min, so no AC α-gap); no φ/α value change. `pyphi/models/explanation.py`; `test/models/test_explanation.py` (coverage invariant over every result type) |
| B15 `result.diff()` | ✅ landed | 2 | `a.diff(b)` on every top-level result (4.0/3.0 SIA, CES, RIA/MICE/Distinction, AcSIA/Account) returns a typed, `Displayable`, `to_pandas`-able `ResultDiff`: the signed Δφ (Δα for AC), whether the MIP genuinely changed vs a co-optimal tie-reshuffle (via `lex_key` over the tie set, which already encodes `EQUALITY_TOLERANCE`), distinctions/relations/account-links gained/lost/changed (keyed by mechanism/relata/direction+mechanism+purview), and config-diff attribution composing the landed `ConfigSnapshot.diff`. Cross-substrate diffs are allowed with a `substrate_note`; type mismatch raises `TypeError`; mechanism-level results and `Account` carry no `ConfigSnapshot` so their `config_diff` is `{}` by design. Pure comparison — no recompute, no φ/α change. `pyphi/models/diff.py`; `test/models/test_result_diff.py` (coverage invariant over every result type + MIP-reshuffle invariant). Pairs with B8 |
| P11.8 Tier 2 | ✅ landed | 3 | Benchmark suite rebuilt on the golden harness (24 fixtures × {repertoires, mechanism_mips, phi_structure, sia} + parallel/cache/EMD/AC) driving an ASV nightly wall-time trend (results cached across runs; `asv continuous` compares the previous successfully benchmarked wheel with HEAD on one runner, including the one-step macro, 64-unit scope and near-tie cases shared with CI; issue alert, never blocks); a deterministic cProfile call-count gate (`test/integration/test_perf_counters.py`, exact pins in `test/data/perf/call_counts.json`, regen `scripts/gen_perf_counts.py`) **blocks PRs**; full-zoo counts tracked nightly as ASV `track_*`. Shared harness `test/golden/perf.py`; `.github/workflows/benchmark.yml`. Supersedes P15 "Layer D". |
| Numerical performance (#143) | ✅ closed | 7 | Near-tie search meets the 1.5× ASV limit. Eight-unit conversion improved by [28%](https://github.com/wmayner/pyphi/actions/runs/51724606994). We [accepted the remaining cost](https://github.com/wmayner/pyphi/issues/143#issuecomment-8057260363) of preserving rare OFF probabilities, [2.20×](https://github.com/wmayner/pyphi/actions/runs/51723563327) and [2.41×](https://github.com/wmayner/pyphi/actions/runs/51726783417) the historical time in two comparisons. The benchmark and its threshold remain in place. Manual comparisons with an ancestor or filter stay separate from nightly history and alerts. |
| P9.5 | ✅ landed | 4 | Math-fingerprint cache keys: label-free `blake2b-256` content fingerprints (`System`/`Substrate`/`MacroSystem`) key a refcounted `ContentCache` (`pyphi/cache/content.py`); the repertoire kernel cache keys on the System fingerprint and `potential_purviews` on the cm fingerprint, so equivalent/relabeled systems and same-topology weight sweeps reuse results. Refcounted GC eviction preserves prompt release. Surfaced + fixed a latent `MacroSystem` collision (overridden cause marginal was not in the inherited key). Byte-identical goldens; unblocks N4 |
| P11 cluster backends | ✅ landed | 4 | Both halves shipped. **Dask backend** (2026-07-20): `DaskScheduler` distributes map-reduce over a user-connected `distributed.Client` (snapshot propagation, cost-balanced chunks, deterministic short-circuit prefixes; nested dispatch runs in-task); `cluster` extra; `docs/howto/chtc.md` covers CHTC (the Dask worker-pool pattern remains documented as a pilot pending CHTC port-access confirmation — an external facilitation question, not code work). **Campaign surface** (cycles 1+2, 2026-07-20/21): `pyphi.campaign` tasks-as-data batch campaigns — sweep cells (substrates axis on `sweep()`, cost-balanced packing, admission control, condor emitter, campaign ≡ local sweep proven end-to-end) and scoped CES sharding for one system: declarative `AxisScope`/`CESScope` (explicit lists, order bounds, unit containment; serialized into tasks and provenance), scope-aware `estimate_analysis` + per-mechanism `mechanism_workloads`, a three-rung planner (mechanism → purview-range → partition-stride, `bottleneck_first` ordering with the original early stop preserved), exact tie-preserving merges (sharded ≡ unsharded verified under both IIT 4.0 presets, winner identity included — per-shard winners restored to global enumeration order), three SIA modes (merged strides / precomputed / intrinsic-state with no Φₛ), version+scheme merge guards, and a certified scope report (exact Σφ_r lower bound + measured upper bounds from `iit4/bounds.py`). MCP: `prepare_campaign`, `prepare_ces_campaign`, `campaign_status`, `collect_campaign`, scope-aware `estimate_cost`, `campaigns` topic; `docs/howto/campaigns.md`. Specs: `docs/superpowers/specs/2026-07-20-htcondor-campaign-design.md` + `2026-07-20-ces-sharding-design.md`. **Follow-ups (2026-07-21, merge `c2229d20`):** `prepare_ces` now sweeps substrates × states × subsets × formalisms under one scope (plan-once-per-group, multi-cell `SweepResult` collection, per-cell scope reports); per-shard `request_memory` estimated from the largest purview repertoire with memory-stratified packing (`request_memory` = floor); order-dependent purview caps (`CESScope.max_purview_order_by_mechanism_order` via the single `purview_axis` selection point); `limit=` threading with a single planning walk; SIA short-circuit handling on weakly-connected subsets; fat-node crossover criteria in the how-tos. Spec: `2026-07-21-scoped-ces-campaign-followups-design.md`. **Production-scale fixes (2026-07-22):** the first 21-unit campaign surfaced four gaps, all landed — purview order caps threaded into the enumeration itself, substrate files at raw-array size (msgpack + verified factor trim, `FORMAT_VERSION` 2), per-cell resolution states for multi-cell campaigns, and specified-state computation scaling past ~14 units; see the 2026-07-22 section below. **Campaign overhaul:** decomposed `pyphi/campaign/` into modular components (`models`, `integrity`, `shards`, `merge`, `store`, `runner`, `plan`, `collect`, `campaign`, `backends/`) with first-class `Campaign` + dry-run `CampaignPlan`, `Campaign.sweep` / `Campaign.ces` (incl. unfiltered distinctions) / `Campaign.map`, four pluggable backends (`LocalBackend`, `HTCondorBackend` with per-task substrate transfer / `code_files` / `retry_request_memory` / shared `logs/campaign.log`, `SlurmBackend`, coordinator-checkpointed `DaskBackend`), read-only `status()` + atomic `sync()`, `errors()`/`metrics()`/`calibrate()`, `pyphi-campaign` CLI, `pyphi.scope` home for `CESScope`/`AxisScope`, tie-preserving `StrideSummary`, connected-mechanism workload planning, solver-aware SIA planning, and exact index-bounded `bottleneck_first` pruning. |
| Parallel engine unification | ✅ landed | 4 | Collapsed the two coexisting map-reduce implementations into one flat path: replaced the one-shot `MapReduce` class with a `pyphi.parallel.map_reduce()` function over the Scheduler Protocol, migrated all 10 call-sites, deleted the vestigial execution tree (`tree.py`/`test_tree.py` + dead `branch_factor`/`max_*` kwargs), and deduped the ~5 copied helpers. Backend selection (`config.parallel_backend`) is now honored from the public entry. Net ~900 lines removed; result-preserving (N2 + goldens + perf gate green). Prerequisite for B18. Spec/plan: `docs/superpowers/{specs,plans}/2026-06-23-unify-parallel-engine*` |
| B18 adaptive chunking | ✅ landed | 4 | Activated `ChunkingPolicy.size_func`: a pure `cost_balanced_partition` LPT-packs items into cost-balanced chunks, and the chunk count is floored at `num_workers` (a general core-utilization win, de-risked empirically — 2.8–3× at every per-item cost, no overhead penalty). Cheap `size_func` proxies wired at the heterogeneous sites — relations (`overlap×degree`), purview eval (`2^|purview|`), concept eval (`2^|mechanism|`). Result-preserving (N2 incl. a forced-chunk concept test, goldens, perf gate). `pyphi/parallel/chunking.py`; spec/plan `docs/superpowers/{specs,plans}/2026-06-23-cost-balanced-chunking*`. **Dispatch-gate follow-up (2026-07-07)**: measured the below-chunksize regime (`benchmarks/b18_dispatch_gate.py` + `benchmarks/b18_dispatch_gate_results/`) and flipped the gate — `sequential_threshold` is now the sole dispatch gate; an explicit `chunksize` governs granularity only (a cost-sampled chunksize still gates, since it estimates ~1 s of work). Wins: purview eval 3–4× at 64–230 purviews, system partitions 2.5–4× at 64–2048, complexes 1.2–1.6× at 16–31 candidates; no regression on reducible short-circuiting systems. Per-level thresholds retuned to measured per-item costs (partition 1024→64, mech-partition & relations 1024→8192). The study also surfaced and fixed a per-item `hash(repr(snapshot))` (~1.3 ms) in the process-scheduler worker wrapper that dominated cheap-item workloads (~250× sequential relations speedup on its own) |
| P15 | ✅ landed | 5 | Import-surface cleanup landed (eager submodule walk → explicit registry imports + PEP-562 lazy `__getattr__`, guarded by a registry-contents test). jsonify→msgspec landed (`pyphi.serialize` replaces `pyphi.jsonify`; the per-class `to_json`/`from_json` hooks removed) **plus its loading surface** (path-based `serialize.save`/`load`, top-level `pyphi.save`/`pyphi.load`, `.save()`/`.load()` on the result types via a delegation-only `Serializable` mixin, deferred type registration, `substrate.from_json` removed, transparent gzip on `.gz` paths). pandas-extend done (display → B21). Project-stage markers stripped from `pyphi/` + a docstring narrative-removal slice landed. PR triage done (audit against `main`: nothing left to absorb; closes pending a maintainer). Test suite reorganized to mirror the `pyphi/` package layout (`test/<subpackage>/` + `test/integration/`). Changelog condensed into curated 2.0.0 release notes (2026-07-23: 355 fragments consumed; hand-edited Highlights + category sections in `CHANGELOG.md`). The final piece, the comprehensive docstring/docs sweep, landed as the [Documentation overhaul](#documentation-overhaul-20--iit-40) project |
| Result persistence (P15 follow-up) | ✅ landed | 5 | Format 3 preserves ordered ties, nonfinite scientific values, one SIA per analysis and positional macro histories. The reader supports formats 1–3 and uses recorded scientific settings. Concurrent first reads safely initialize the shared schema. Path saves replace complete checkpoints atomically. Concurrent experiment writers publish distinct files. [Save and load guide](docs/howto/save-load.md). |
| Analysis settings and result reuse | ✅ landed | 5 | System analyses record effective measures, partition schemes and background conditioning. Reuse checks scientific compatibility and the specified state used to filter distinctions. Complex tie-breaking preserves the supplied systems and reuses their SIAs. [Configuration](docs/howto/configure.md) and [reuse](docs/howto/save-load.md). |
| B17 drop dead deps | ✅ landed | 5 | Removed the declared-but-unused `tblib`; deleted the unused `OrderedSet`/`HashableOrderedSet` types (a sorted tuple is the better unit representation) and dropped `ordered-set`; migrated `toolz` to stdlib `itertools.chain.from_iterable`, `more_itertools.unique_everseen`, and `functools.partial`. Landed with the import-surface cleanup; spec/plan `docs/superpowers/{specs,plans}/2026-06-24-import-surface-cleanup*` |
| MCP server | ✅ landed | — | Local Model Context Protocol server (`pip install pyphi[mcp]`, `pyphi-mcp` console script; `pyphi/mcp/`) exposing PyPhi to AI assistants: tools wrapping `pyphi.analyze`/examples/`Substrate`/`serialize` (build/load/describe substrates, `analyze` with workload limits including runtime checks on DP fallback enumeration and compact or full detail, `estimate_cost` and `pyphi.estimate_analysis` including the IIT 4.0 specified-state search for congruent distinctions, `inspect` into result slices, `plot` surfacing PyPhi's built-in visualizations — ces/repertoires/connectivity/tpm, plotly→interactive HTML + matplotlib→PNG), plus a bundled IIT teaching layer surfaced three ways (always-loaded `instructions`, `pyphi://theory/*` resources, and a `get_iit_reference` tool) with citation-checked reference content authored from `papers/`, and two workflow prompts. Built on the official `mcp` SDK's FastMCP; doctest collection guarded when the extra is absent. `test/mcp/test_server.py` (known-Φ regression; 2026 differentiation-cap and IIT-3.0 cases); how-to `docs/howto/mcp-server.md`. **Parallelization surfaces (2026-07-16):** a `parallelization` reference topic (the conditions under which work actually parallelizes, the seven levels, which levels pay for which workloads), per-call `analyze(parallel=…, workers=…)`, and a persistent `configure_parallel` tool; alongside, the `parallel_concept_evaluation` config option was renamed to `parallel_distinction_evaluation` (it governs the distinctions loop under every formalism) and the parallel how-to's two factual errors were fixed (the global flag is a gate, not a switch; no `pyphi[parallel]` extra exists). **φₛ/Φ labelling fix (2026-08-03):** external testing found assistants reporting φₛ as Φ — the result cards printed the SIA value under a `Φ` row (correct under IIT 3.0, wrong under 4.0, and contradicting the bundled reference), and the MCP summary emitted `phi` and `system_phi` as duplicates with no `big_phi` counterpart in view. Cards now label by formalism and Φ-structure cards show Φ = Σφ_d + Σφ_r alongside φ_s; `Analysis.big_phi` added; the summary drops `phi`, adds `formalism`, and renders the MIP concisely. A gotcha on unreachable states (the XOR odd-parity case) was added to the reference. **Setup command (2026-08-03):** `pyphi-mcp install` registers the server *and* writes a short block of PyPhi facts into the project's `AGENTS.md` (with an `@AGENTS.md` import added to `CLAUDE.md`, which Claude Code reads instead), because a server's `instructions` reach only an assistant that connects to it while a project's instruction file is read first; `uninstall` reverses both halves and preserves surrounding content. The gotchas also now load with the primer as the always-on instructions rather than waiting behind `get_iit_reference`. **Install-flow fixes (2026-08-07):** external setup testing found the shipped launch command dead — `uvx --from "pyphi[mcp]" pyphi-mcp` resolves PyPI's PyPhi 1.2.0, which has neither the `mcp` extra nor the console script, and `uvx` then falls back to whatever `pyphi-mcp` is on `PATH`, so the command appeared to work on a machine with a development checkout while failing everywhere else; installs from `main` separately died at import because the uncapped `mcp>=1.2` resolved the 2.0 SDK, which removes `mcp.server.fastmcp`. The extra is now `mcp>=1.2,<2`, and `pyphi-mcp install` registers the interpreter it was run with (`python -m pyphi.mcp`) instead of a `uvx` specification, so the client starts the environment PyPhi was actually installed into and resolves nothing at startup; `--from` still writes the `uvx` form. `docs/howto/mcp-server.md` rewritten to match, including the `claude mcp add` syntax that prompted the report **Agent skills (2026-08-09):** `pyphi-mcp install` offers to install two skills into every coding agent it detects (`~/.claude`, `~/.codex`, `~/.cursor`, plus `--agent` and `--agent-path` for the rest) — `iit`, which stops an assistant answering about the theory from recollection and routes it to `mcp.learniit.org`, `get_iit_reference`, or the bundled content, and `pyphi`, which covers the 2.0 API, the formalism requirement, state ordering, cost estimation, and reproducible scripts. The skills ship inside the wheel under `pyphi/mcp/skills/`, so they never drift from the installed version; the library skill's `references/` is filled from `pyphi/mcp/content/`, making skills a fourth surface over the same reference documents rather than a copy. `--skills`/`--no-skills` answer the prompt without a terminal, installs are stamped with a `.pyphi-skill` sentinel so `uninstall` never deletes a hand-written skill of the same name, and a new `reproducible-work` reference topic covers seeding, the provenance writers, and the no-clobber convention. Spec/plan: `docs/superpowers/{specs,plans}/2026-08-09-mcp-install-skills*`. |
| EMD backend → POT | ✅ landed | 5 | Swapped deprecated `pyemd` for POT (`ot.emd2`) behind `OptionalEMD`; `pyphi[emd]` extra now installs `pot`. Backends agree to machine epsilon (binary + k-ary, 3600 cases); the IIT 3.0 CES-distance EMD was reformulated to proper non-negative OT (the negative-null-mass / signed-φ case), which **reproduces the existing goldens exactly** — no regen needed. PyPhi supplies native, contiguous doubles to POT and uses a fixed byte order for canonical TPM comparisons. Hamming transport, cause information and φ-max verified on big-endian s390x Linux under QEMU (#41). |
| P17 | ✅ landed (Waves A + C; Wave B deferred) | 6 | Cross-formalism perf characterization (post-freeze, internal-only). Wave A (local) complete: 2026-cap cost closed (cap is free); the IIT 4.0 speedup characterized + the earlier "19–43×" corrected as a scope artifact (real gain ~18–20× per SIA partition, ~2× CES); hot-path config sweep clean (no behavior mismatch; both pre-2.0 config bugs — `PARALLEL=False` still spawning, IIT 3.0 + GID raw crash — confirmed fixed); seeded 6–7 node Ising generator + n=6 sizing (full-search ~24 s/trial profiled; partition count grows ~7.8×/node, so n=7 ≈ minutes). Wave C (optimization) closed — no bounded win, the ~18× gain is already realized by the `core/repertoire_algebra.py` rewrite (the remaining lever is the larger N5 Rust-kernel item). Wave B (6–7 node server matrix) reclassified ⛔ deferred 2026-07-12: measurement-only, no code or φ implications, blocked on lab SSH — see the deferred table. `benchmarks/iit_3_vs_4/README.md` |
| P18 (+B6) | ✅ landed (cause side, 2026-07-06) | 6 | The regime-limited constraint identified by the P18 confirmation is resolved: `System.apply_cut` shares/materializes the partition-independent marginals (one inversion per SIA instead of one per partition — 7,897→1 measured), and `_cause_marginal_factored` is now a greedy sum-product contraction over the factored TPM's dependence structure (no `aᴺ` joint; 40-unit substrates tractable; ceiling = numpy's 64-dim limit). Goldens byte-identical; dense implementation retained as test oracle (`test/core/inversion_oracle.py`) with Hypothesis + independent large-N references. Post-fix shares ~0% in all measured regimes (`results/p18_inversion_share_seed6001_post_reduction_v2.json`). Effect-side junction-tree generalization stays research (B6 residue). Spec/plan `docs/superpowers/{specs,plans}/2026-07-06-reduced-cause-inversion*` |
| Documentation overhaul (2.0 / IIT 4.0) | ✅ landed | 6 | Toolchain & skeleton landed (pydata-sphinx-theme + myst-nb, six-section layout, build-time API reference, docs CI, RTD build fixed). Final-state docstring sweep landed: every `pyphi/**` docstring rewritten to NumPy-style final-state voice (substitution markup → Unicode symbols, Google → NumPy sections uniformly, `napoleon_google_docstring = False` enforcing it), with paper-verified literature citations; surfaced code-level bugs recorded for follow-up in `docstring-sweep-findings.md`. Theory narrative landed: an eight-page IIT 4.0 theory section under `docs/theory/` (postulates → φ-structure, the paper-to-code map, formalism versions, conditional independence, IIT 3.0), computation-driven and grounded in one build-time-executed worked example, with every equation paper-verified. Migration guide landed: `docs/migration/migration-2.0.md`, a topic-organized guide with [1.x]/[4.0-branch]/[both] audience tags (rename table + per-topic before/after for entry point, formalism selection, config, serialization, changed defaults), every 2.0 snippet verified against the code. Tutorials & how-tos landed: a getting-started walkthrough, five tutorial pages (cause-effect structure, a complete XOR worked example, macro, actual causation, and the IIT 4.0 paper-supplement notebook faithfully updated to the 2.0 API in place at its published path `docs/examples/IIT_4.0_demo.ipynb`), and seven how-to guides — all executable MyST verified at build time. The last `.rst` example/config/tie-breaking pages were retired, `conventions.rst` de-substituted, and the `rst_prolog` substitution block deleted, so every page now uses inline math/Unicode. All five sub-projects have landed; the documentation overhaul is complete. Subsumed the scattered P15 docs bullets + ship-criterion #5. See [Documentation overhaul](#documentation-overhaul-20--iit-40). **2026-default rework (2026-07-12):** teaching moved onto the promoted `iit4_2023_fig1a` example (nonzero under the shipping default) — getting-started and the theory pipeline pages run on it, and one worked tutorial follows the paper's Figs 1→2→4 (replacing the XOR worked example and the cause-effect-structure tutorial); determinism ⇒ φₛ = 0 taught explicitly (`docs/theory/intrinsic-information.md`, citation-verified against the 2026 paper); formalism-versions/configure/migration/what's-new/index state the 2026 default; how-tos example-swapped or pin-annotated; demo notebook pinned to 2023; MCP walkthrough + tool docstring + bundled theory reference corrected. Spec/plan: `docs/superpowers/{specs,plans}/2026-07-12-docs-overhaul-2026-default*`. |
| N4 disk-backed result cache | ✅ landed | 6 | Opt-in disk cache (`disk_cache_results`, default off) persisting `System.sia()`/`ces()` under `__pyphi_cache__/results/`, keyed on the P9.5 `_fingerprint` + result-affecting config + result kind + serialization format version + a code-version stamp (git sha, else version). A dirty git tree disables it. A hit equals recomputation. `pyphi/cache/disk.py`. |
| B12 `pyphi.sweep` | ✅ landed | 6 | Cartesian batch driver `pyphi.sweep(substrate, states=, subsets=, formalisms=, compute=)` → `SweepResult` (long-format DataFrame with one column per axis and a `RangeIndex` + raw results aligned 1:1; per-row `ConfigSnapshot`; uncomputable unreachable states under an `"all"` axis recorded in `.skipped`). `compute` takes `analyze`'s vocabulary (`None` / `sia` / `ces` / `distinctions` / callable; default `sia`); `ces`/`None` rows carry `Analysis.to_pandas()`'s columns incl. `big_phi`; axes validated up front; rc1–rc3 files normalized on load (2026-10-12). Outer-loop parallelism across cells (per-formalism batched, inner sequential) via `map_reduce` when parallel. `pyphi/sweeps.py`. |
| N7 `pyphi.analyze()` | ✅ landed | 6 | One high-level `analyze(substrate, state, formalism=…)` entry point. Pulled into 2.0 (no blocker). |
| N9 labeled-export audit | ✅ landed | 6 | Audit and close the unified `to_pandas`/xarray export story — largely delivered by P14d + B21 (`models/pandas.py` base + TPM/diff/explanation coverage); confirm full result-type coverage and fill gaps. Pulled into 2.0. Extended `to_pandas()` to every `Displayable` result type (SIA 3.0/4.0, CES, relations, AC family, `Complex`/`ExcludedCandidate`, `System`/`Substrate`/`Node`/TPMs, partitions/cuts, `UnitState`) with a coverage-invariant test; xarray confirmed TPM-only by design. **2026-10-12:** `AnalyticalRelations.to_pandas()` returns the closed-form degree spectrum (one row per degree: count and Σφ_r) instead of raising; `analysis.ces` is a `CauseEffectStructure` under every version (IIT 3.0: empty `NullRelations`; rc-era IIT 3.0 files load as it); `Distinctions.phis`/`mechanisms`/`purviews()` return tuples; `Relation.purview` is always a frozenset. |
| N11 DBN export (lightweight) | ✅ landed | 6 | `Substrate.to_dbn()` (networkx.DiGraph, acyclic 2-timeslice unroll `nodes_t→nodes_{t+1}`, CPD/parents node attrs) and `Substrate.to_dbn_dict()` (plain dict, no networkx) export the substrate as a 2-TBN: per-node TPM factors become CPDs conditioned on inferred parents. d-separation/pgmpy-adaptable downstream — **no pgmpy dependency**. `pyphi/graph.py`; `test/test_graph.py`. |
| Background-conditioning knob | ✅ landed | — | `formalism.iit.background_conditioning`: cause-side background handling as an explicit axis — `CAUSAL_MARGINALIZATION` (IIT 4.0 Eq. 4, global default) vs `CONDITION_CURRENT_STATE` (PyPhi 1.x; selected by `presets.iit3` for paper-era fidelity on proper-subset systems). Anchored to a genuine PyPhi 1.2.0 oracle (`test/data/iit3-canonical/background_conditioning_oracle.json`) with discriminating goldens under both settings; AC pinned to marginalization. The 2014 paper's past-state convention was never implemented in any PyPhi version and remains documentation-only. |
| Intrinsic units supplied by hand | ✅ landed | 7 | `is_intrinsic_unit` checks each macro constituent recursively with the same bounds and a shared competitor pool. A local winner can still be rejected with `INVALID_CONSTITUENT`. Both single-candidate entry points validate the hierarchy's apportionments and exclude the candidate itself across changes of sibling order and binary labels. Discovery is unchanged. |
| Selection-margin reporting | ✅ landed | 7 | Margins at every IIT 4.0 selection. The exact system search evaluates competitors lazily and stops when a witness fixes the reported margin at zero. System level: `partition_margin` (normalized-φ gap to the best competing system partition; `None` when the sweep short-circuited — no false margins over truncated sweeps), per-direction specified-state margins, `tied_selections` naming the effectively tied selections, `effectively_tied`. Mechanism level: `RIA.partition_margin`, `MICE.purview_margin`, `state_margin`, and `effectively_tied` on RIA/MICE/`Distinction`. Exclusion level (the theory's third selection): `Complex.exclusion_margin` (φₛ gap to the best overlapping rival the complex beat — beaten-rivals semantics; higher-φₛ shadows carried by the recursive cascade never enter) + `Complex.effectively_tied`, derived from exclusion records at both doors (micro `substrate.complexes` and macro grain search); `exclusion_records` identity fix so same-footprint rival grains are recorded. `shortcircuit_sia=False` disables the early stop on system and mechanism partitions. A full search can change the signed representative and ties of a zero minimum. A strictly positive loss cannot stop the search. See the worked example in `docs/howto/tie-breaking.md`. Surfaced via `explain()`, FULL-verbosity cards, `to_pandas`, serialization, relabel; consumed by `pyphi.sweep` rows (near-tied cell flagging) and `phi_posterior`'s margin-gated screening. IIT 3.0/AC deferred (different selection structure). Docs: tie-breaking how-to §Selection margins, theory §Selection margins, `docs/tutorials/recursive-exclusion.md`. Specs: `2026-07-07-substrate-parameter-landscapes.md` §7, `2026-07-09-grain-selection-margin-design.md`. **2026-10-12:** the runner-up partition keeps the values it was ranked on and records its gap to the MIP at selection (`RunnerUp.gap`, serialized), before the intrinsic-information requirement applies, so `explain()`'s gap is never negative; system partitions and edge cuts print the connections they sever, so directed partitions over the same parts print differently. MIP selection and every φ value unchanged. |
| Grain-search cost pre-flight | ✅ landed | — | `SearchBounds.estimate(substrate, limit=…)` → `SearchEstimate`: an analytic pre-flight counting what a `pyphi.macro.complexes` sweep would evaluate — no TPM construction, no φₛ. A counting walk in `pyphi/macro/estimate.py` mirrors `_derive_units`/`complexes` control flow and drives the search's real enumerators with multiplicity-carrying stand-in units; level-1 judgment counts exact, deeper levels + assembly sweep exact worst cases (all-pass), equality pins where the worst case is achieved (min fixture 8/10 = records). Reports per-level judgments/pools, distinct-system and assembly bounds, m-bucket weights with memoized live partition counts (`partition_sweeps_upper_bound`; `partitions_capped` above m=6), construction keys, `is_exact`/`truncated`; requires IIT 4.0 as the drivers do. N18 in miniature; grain-exposure item 2. Spec: `2026-07-10-grain-cost-preflight-design.md` |
| `analyze()` grain axis | ✅ landed | — | The grain search is reachable from the front door: `analyze(substrate, state, grains=True)` (or `grains=SearchBounds(...)`) dispatches to `pyphi.macro.complexes` under the same formalism handling as the single-system path and returns its `ComplexesResult`; `state` doubles as the micro history when the bounds' maximum micro grain exceeds 1. `grains` is mutually exclusive with `subset`/`compute` (non-bounds values raise; `grains=False` means no search); `parallel`/`progress` forward to the driver (2026-10-12: replaced `parallel_kwargs`). Front-door pointers added to the package docstring and the macro tutorial. Grain-exposure item 3. Spec: `2026-07-10-analyze-grain-axis-design.md`. **2026-10-11:** candidates with φₛ = 0 are dropped before the exclusion cascade (every condensation cascade now does this), so a substrate whose candidates are all reducible has no complex, matching `Substrate.complexes`; reducible candidates no longer appear in `Complex.excluded`; `ComplexesResult` prints as a summary card instead of dumping its records. **2026-10-12:** the intrinsic-unit competitor set honors τ_J (Marshall et al. 2026, Eq. 17, f(U^J, W^J, τ_J)): a candidate is compared only with systems whose units have micro grain ≤ its own, so each decomposition is judged once per update grain (`DecompositionVerdict.micro_grain`) and emits variants only at the grains where it is valid. No change under the default `max_update_grain=1`; with `max_update_grain=2`, 5 of 140 random 3-unit substrates changed complexes under the 2026 formalism, none under the 2023 formalism, and none of the documented grain-2 examples (macro tutorial, grain-search how-to) changed. |
| Grain-search documentation | ✅ landed | — | The grain search across the Diátaxis framework: `docs/howto/grain-search.md` (pre-flight → run → micro history for τ>1 → read winners/margins/records/ties → parallelize → bound); `docs/theory/macro-units.md` (unit definition, intrinsic-unit criteria, recursive exclusion across grains, type map — first macro coverage in the theory section; citations verified against the 2024 PDF); blackboxing + temporal-grain tutorial sections in `docs/tutorials/macro.md` — the temporal specimen is a prospected three-unit substrate whose maximal complex is a τ=2 unit (φₛ 0.5083, margin 0.30, excluding the micro universe at 0.2075; provenance in `experiments/grain_tau_experiments/`, seeded, 23/120 hit rate; the exploration's 4-cycle demo does NOT survive the integration criterion and its 32,727 was a digit transposition of 2¹⁵−1); grain cost section in `docs/theory/computational-complexity.md` with a live `estimate()` cell. Also migrated `docs/tutorials/recursive-exclusion.md` off removed `pyphi.utils.eq` (docs builds on main were broken). Grain-exposure item 4. Spec: `2026-07-10-grain-search-docs-design.md` |
| Macro-construction intermediate cache | ✅ landed | — | Temporal maps over one-step constituents retain their joint output histories and the full microscopic transition law. For k constituents on m > k sites, each origin tracks 2^(k·τ) histories in place of 2^(m·τ). Only the transition is cached on this path because the inner maps determine the groups. Final-frame maps, including nested black boxes, share a separate table of endpoint probabilities at the same footprint, grain and apportionment. One-step class tables now store only the input axes the constituents use. Unused groups expand only at the output. Receivers with no background inputs share one contraction between cause and effect after a predecessor check. For a single update on more than eleven binary sites, each receiver keeps the joint posterior only on its own exterior inputs. Disconnected components cancel after a common predecessor check. Subnormal one-step probabilities can replay in blocks using joint integer likelihoods and exact counts of source endpoints. Binary point interventions select their input column directly. Repeated rows enter contiguous storage only after rounding. The macro TPM construction's mapping-independent Steps 1–2 intermediates (the discounted transition matrix and the sequence-class distributions, Marshall et al. 2024 Eqs. 26–31) are cached per substrate content fingerprint, keyed on (footprint, composed micro grain, apportionment structure) — grain-search candidates differing only in their mapping reuse the expensive construction prefix, so Step 1 runs once per distinct key instead of once per construction (the design measurement found 27× key redundancy on the default Example 1 sweep). Result-preserving: byte-identity pinned across the golden constructions with cache off/cold/warm, sweep records and complexes exactly equal, goldens and perf-counter pins unchanged. Module-level `ContentCache` beneath the search's per-run system cache; entries evicted with the substrate via GC; substrate isolation, nested-unit sharing, and thread-safety tested. `cache_macro_construction` infrastructure option (default on; off = no reads or writes). Grain-exposure item 5. Plan: `2026-07-08-grain-construction-cache.md` |
| Complex unification | ✅ landed | 7 | One exclusion semantics, one winner type: the macro driver's literal Eq. 19 predicate computed only the first condensation layer (already-excluded candidates could veto others — complexes on chain topologies were missing), ruled a bug against the recursive reading (Marshall 2023 Alg. A1 / IIT 4.0 "assessed recursively"). Shared recursive cascade in `pyphi/condensation.py` (`Candidate` records: micro-footprint overlap currency + SIA/system providers) consumed by both `substrate.complexes` and `macro.complexes`; macro ties escalate through the S1 Composition cascade with Φ computed once per content fingerprint (single-fingerprint cliques skip CES entirely, certified by bit-identity) and compared as `PyPhiFloat` — fixing a latent raw-float argmax that resolved isomorphic-twin cliques on summation noise; `ComplexesResult.complexes` → `tuple[Complex]` (`units` + micro-footprint `node_indices` + `excluded`), `.ties` → Φ-tied cliques, `.maximal_complex` null-object; `Complex`/`ExcludedCandidate` gained `units` (serialized, recursive `MacroUnitSchema`); macro drivers reject IIT 3.0 eagerly. Chain regression + cross-door Hypothesis equivalence at `max_depth=0` + tie shadow-equality + parallel≡sequential. Fast-lane goldens byte-stable. Spec: `2026-07-09-complex-unification-design.md` |
| `pyphi.landscape` | ✅ landed | — | Continuous-parameter analysis over substrate space (spec §7 item 1): `landscape_section` (1-D SIA sections as tidy DataFrames with selection identities, margins, and regime boundaries), `perturb` (central-difference derivatives, one-sided derivatives, margin derivatives, and `switch_distances` — linearized distance in parameter units to each selection switch; validated to ~1% against a bisected switch on the Fig-1A substrate), `weight_axis` (single-weight axis for `substrate_generator` substrates). Sequential-only. The n=5 roughness replication that gated the black-box optimizer driver has run (`experiments/substrate_landscape_experiments/FINDINGS.md`): signed normalized φₛ stays empirically smooth across MIP switches, so the driver is unblocked and ships population-first — now landed as `pyphi.optimize` (row below). Docs: `docs/howto/landscape.md`. |
| `pyphi.optimize` | ✅ landed | — | Wave-7 item 3 (spec §7 item 3): a seeded, population-first black-box optimizer over substrate weights. `optimize()` runs `scipy.optimize.differential_evolution` (vectorized, `polish=False`, seeded via `rng`) with the objective defaulting to the gate-validated signed normalized φₛ; `weight_axes` builds the vector search space (the N-D analogue of `weight_axis`); each generation's population fans out through `map_reduce`; the returned `OptimizationResult` carries a per-evaluation trajectory (params, objective, reachability, selection identity, margins) and `save()`. The four φₛ variants are selectable by name, plus an opt-in callable escape hatch for objectives the gate did not validate (CES-level Σφ_d, Φ). Reads only the scalar objective, never a selection identity (the gate caveat). Gate passed: `experiments/substrate_landscape_experiments/FINDINGS.md`. Docs: `docs/howto/landscape.md` §Optimizing over weights. Spec/plan: `2026-07-11-landscape-optimizer-driver-design.md`, `2026-07-11-landscape-optimizer-driver.md`. |
| CES algebra operations | ✅ landed | 7 | Views count each selected mechanism once, including mixed labels and indices. Nested folds retain relations to distinctions outside the seed set. Operations over cause-effect structures as first-class objects: `Distinctions.filter`; `CauseEffectStructure.induce`/`meet` (relation-closed `InducedSubstructure` views with a same-frame check; `project_ces`/`plot_ces` accept any relation-closed object); share-weighted fold contributions — `PhiFold.big_phi_contribution` weights each incident relation by the seeds' share `\|r ∩ F\|/\|r\|`, so the folds of **any** partition of the distinctions (multi-seed included) tile Φ exactly, with a closed-form analytical path; `pyphi.automorphism.structure_signature` + `are_structures_isomorphic` (structure equality up to unit relabeling); `CauseEffectStructure.relabel` through node-index bijections, including null analyses and subsystems with singleton background axes. Relabeling a one-direction SIA preserves its missing direction. Spec: `docs/superpowers/specs/2026-07-07-ces-algebra-exploration.md` |
| B22 raw-float φ-comparison audit | ✅ landed | 1 | Eight raw-float φ/α comparison sites found and fixed. `PyPhiFloat` deleted — tolerant comparison (up to `config.numerics.precision`) consolidated at decision sites: the scalar predicates in the new `pyphi.numerics` module and `resolve_ties`' tolerant float-key clustering, so candidates tied up to precision co-select regardless of iteration order. `DistanceResult` is now a plain-float metadata carrier. Actual causation gains a system-level tie cascade (`resolve_ac_sia_tie`/`resolve_ac_nexus_tie`) plus tie bookkeeping (`AcSystemIrreducibilityAnalysis.ties`). An AST lint (`test/test_precision_lint.py`) gates recurrence of raw-float φ/α comparison. Spec: `docs/superpowers/specs/2026-07-10-precision-comparison-architecture-design.md` |
| IIT 4.0 relation ceiling | ✅ landed | 7 | Bound I for summed relation φ and Φ holds for resolved binary structures with conditionally independent transitions and at most one distinction per mechanism. The layer count in `pyphi.formalism.iit4.bounds` uses the per-mechanism ceiling and the smallest φ among a relation's relata. Measured ceilings accumulate the per-atom budgets exactly and round up once, including in campaign reports. |
| Relations query surface | ✅ landed | 7 | Analytical rankings and incident sums sort each overlap group once. Concrete rankings distribute stored strengths to all members together. Equal densities share each increment symmetrically, with one rounding after summation. Tier 1–3 relation queries as a deterministic view over the linear-size relation summary, so the relation set need not be materialized (spec: `docs/superpowers/specs/2026-07-07-relations-without-materialization-design.md`). Tier 1 closed-form on `AnalyticalRelations` — moments (`sum_phi_moment`), degree spectrum (`degree_spectrum`/`num_relations_of_degree`), `phi_histogram`, `binding_matrix`, Möbius `num_faces`, `max_phi`; Tier 2 lazy exact-descending `strongest(k)` (best-first over the antitone φ_r bound); Tier 3 seeded Karp–Luby `sample()` → Horvitz–Thompson `RelationSample.estimate`; bounded `materialize()` escape hatch; fold-restricted overrides on `AnalyticalFoldRelations`; `CauseEffectStructure.distinction_importance`. Concrete/analytical parity tested at Fig-6D scale. Discharges N6 + N24. |
| Uncertainty pipeline (minimal) | ✅ landed | 7 | `pyphi.estimate`: `estimate_substrate(data, regime=…)` fits a per-row Bayesian counts model (Jeffreys `Beta(½,½)` default prior) over the state-by-node `P(on)` matrix; the required `regime` assertion (`"perturbational"`/`"observational"`, no default — the library cannot infer causal access from data) is stamped into a structured `Provenance.estimator` slot. `SubstratePosterior.sample(seed=…)` draws an ordinary `Substrate` and reuses the whole compute stack; `phi_posterior(...)` returns the mixture over Φ (`p_positive`, conditional quantiles, raw per-draw samples, and a categorical `complex_identity`) and **refuses bare-float coercion** (`float()` raises, naming the honest summaries — the posterior is a point mass at zero plus a continuous density, whose mean describes no possible system). First-class `CoverageReport` (headline in the observational regime: unvisited rows are unidentified, not merely unsampled); `SubstratePosterior.edge_probability(...)` replaces the saturating `infer_cm` on estimated TPMs with a graded edge view. The three identifiability demonstrations (twin non-identifiability, `infer_cm` saturation, ε-boundary) and the grid3 mixture end-to-end run ship as reproducible tests (`test/test_estimate.py`); `estimate_substrate`/`phi_posterior` lifted to the package root. **Out of scope (deliberate):** no distribution-valued Φ threaded through existing result types/display/schemas; no GLM/Ising fitting (counts model only — `model="glm"` raises); no ensemble axis on `sweep`. `pyphi/estimate.py`. |
| Formalism-default decoupling | ✅ landed | 7 | The test suite no longer silently rides the ambient default formalism. Every φ-asserting test pins its formalism explicitly, sourced from `pyphi.conf.presets` (a whole `IITConfig` as a unit) rather than a hand-listed subset of `iit.*` fields. Root fix: `test/golden/zoo.py`'s `IIT_4_2023_CONFIG` set `iit.version` + the mechanism measure but **omitted `system_phi_measure`**, silently inheriting it from the ambient default — a leaky pin that looked complete; now `{**presets.iit4_2023, …}`, mirroring `IIT_3_CONFIG`. ~39 previously-unpinned numeric tests pinned at the narrowest correct scope (module autouse / per-class / per-test / **inside module-scoped φ fixtures**, since a function-autouse pin does not wrap module-fixture setup); one intentionally-**unpinned** canonical assertion (`test_default_formalism_is_iit4_2023`) is the single flip signal. Zero φ-value changes, no goldens regenerated; measured flip blast radius is exactly 3 default-dependent tests. Convention + flip recipe documented in CLAUDE.md §"Formalism pinning". Emerged from the ii-gated-grain-scheduling brainstorm; **prerequisite for making 2026 the default**. Spec/plan: `docs/superpowers/{specs,plans}/2026-07-11-formalism-pinning-decoupling*`. |
| Default formalism → IIT 4.0 (2026) | ✅ landed | 7 | The library default formalism is now **IIT 4.0 (2026)**: `pyphi/conf/formalism.py` defaults to `version="IIT_4_0_2026"` + `system_phi_measure="INTRINSIC_INFORMATION"` (mechanism/specification stay GID), applying the Eq. 23 intrinsic-information cap `φ_s = min{φ_c, φ_e, ii(s)}` by default. Enabled by the formalism-default decoupling (row above): the pinned suite is inert to the flip, so it touched only `conf/formalism.py` + the handful of tests that *assert* the default (canonical assertion renamed `test_default_formalism_is_iit4_2026`; facade/snapshot/defaults assertions; `test_2023_omitted_metric_uses_default` now reads the capped default). **Root fix surfaced by the flip:** the `presets` were *diffs from the dataclass default*, so `presets.iit4_2023`/`iit3` silently inherited the new cap measure — made **absolute** (each preset now sets its measures explicitly, independent of the default), which also re-secured `IIT_4_CONFIG`/golden `IIT_4_2023_CONFIG` and the B5 pre-refactor byte-match oracle helper. No golden regenerated. Select `formalism="IIT_4_0_2023"` for uncapped IIT 4.0, `"IIT_3_0"` for IIT 3.0. Changelog: `default-formalism-2026.change.md`; migration guide + config reference updated. |

| Opt-in certified upper-bound MIP search | ✅ landed | 7 | `config.formalism.iit.mip_search = "UPPER_BOUND"` (IIT 4.0 only; `"EXACT"` default): sensitivity-guided min-cut + $O(\text{deg})$ incremental-delta local search for system $\varphi_s$ (18u dense in 25 s via lifted BLAS sweep limit, 24u sparse dense-$s^*$ via split-purview VE, and 64u square grids / 100–200u sparse cycles & strips via log-space factored elimination with exact top-2 cause MAP + best-first A\* exact-certificate effect $s^*$), plus vectorized 2-block Dinkelbach + greedy multi-block mechanism MIPs up to 16u per side (`dense8` mixed CES 13.6 s on 8c; `ring10` CES 72 s on 8c). Exact reference evaluation with `partition_margin=None`. For the reported specified state, `sia.partition_score` bounds the minimum normalized partition score before the intrinsic-information cap. Saving and loading retains both the score and `specified_state_certified`. Binary cycle trials use the strongest inputs to propose three blocks after local refinement. A single rotation suffices for identical one-input channels. All other candidates are scored on their actual factors. |
| Sparse effect uniqueness and margin | ✅ landed | 7 | IIT 4.0 `UPPER_BOUND` retains the strongest alternative when a new effect wins. The factored search checks that alternative and the remaining score bound before certifying uniqueness. Regressions cover exhaustion, early stopping and the search budget. |
| Scoped partial $\Phi$-structure & >63u compact repertoires | ✅ landed | 7 | `CESScope` / `AxisScope` (exported at top level with `CESScope.up_to_order(...)`) wired into `pyphi.analyze(..., scope=...)`, `System.ces(scope=...)`, `System.distinctions(scope=...)`, `CauseEffectStructure.scope` (cards, `.explain()`, relabel, JSON/msgpack), and MCP `analyze`. Exact connected-induced-subgraph mechanism enumeration (`enumerate_scoped_mechanisms`), compact purview-only local repertoires lifting NumPy's 64-axis cap, compact IIT 4.0 Eq. 4 causal marginalization (`cause_marginal_compact` — unlocking `System(sub_100u, state, subset=small).sia()` / `.ces()` without manual `subtpm`), and certified exact factored `system_intrinsic_specification` allow partial structures on 200u rings (4.6 s) and 204u `6×34` grid strips (47 s, certified $s^*$), and unfiltered distinctions on `15×15`–`20×20` grids. Each explicit set counts once. Estimation, analysis and campaign workers visit named sets directly. Collections of distinctions retain scope through reuse and serialization. Reused selections alone cannot certify a bound. Check `ces.big_phi_is_lower_bound` for the same specified state. Joint resolution merges readings with identical contributions before applying the search limit. Campaign reports separate measured relation sums from certified bounds. Whole-system exact `sia()` over >63 units still fails early with the 63-unit `subtpm` guard unless `mip_search="UPPER_BOUND"` takes the factored path. |
| 2.0.0 release preparation | ✅ landed | 7 | Consolidated release notes, migration guidance, citation metadata and installation instructions. The performance figure distinguishes the archived December 8 runs from the December 13 summary update. The generator accepts both the archive and the standard benchmark output. The benchmark harness can reuse untimed samples from compact reports, and figure labels follow the measured baseline revisions. Publication and verification of the public packages and stable documentation are separate steps in [RELEASING.md](RELEASING.md). |
| Installed benchmarks and release checks | ✅ landed | 7 | Each required OS installation check runs the wheel on Python 3.13 and 3.14. Linux checks both source installations as well. ASV exercises the installed wheel with the renderer, MCP and EMD extras and a losslessly reversible TPM conversion. CI checks measured workload coverage and uses the same locked metadata checks as local builds. After the Unit rename, comparisons resume at public `07793e66` because the old baseline cannot import the fixtures ([#143](https://github.com/wmayner/pyphi/issues/143)). |
| Dependency refresh | ✅ landed | 7 | Updated the development, documentation and optional dependency locks, including the Sphinx toolchain. The development group requires graphifyy 0.9.70 or newer. The base install and extras retain their existing requirements. |
| Nightly property tests | ✅ landed | 7 | Hypothesis draws reachable transitions with consistent connectivity and checks search results, ties, bounds, mixed alphabets, TPM conversion, macro reductions and parallel folds. Stateful tests exercise cache scopes and campaign retries. PRs run small samples. The nightly job draws up to 1,000 examples per property even on unchanged commits. |
| Branch coverage | ✅ landed | 7 | Ubuntu 3.14 and `just coverage-report` use coverage.py 7.18 with `sys.monitoring`. CI verifies branch data before upload to Codecov. Both dependency matrices keep the requested interpreter through the test run. The five other platform jobs run the timing budgets. |
| Mutation testing (N3) | ✅ landed | 7 | The required `mutation` check covers numerical comparisons, partition search, ties, repertoires, relations and product certificates. Twelve explicit scientific faults must fail assertions. The advisory survey uses per-test branch coverage, samples changed lines and rotates through the package weekly with extra weight on large scientific modules. Persistent edit history identifies regressions and guides replays. |
| Comparison masks | ✅ landed | 7 | Array predicates preserve scalar precision for float32 inputs. Equality handles zero tolerance, infinities and opposite binary64 extremes without spurious floating-point exceptions. |
| Scaled relation sums (N25) | ✅ landed | 7 | A sparse exact fallback preserves terms through cancellation and rounding ties. Composition uses the same single rounding as direct enumeration. All four boundary cases matched exhaustive selection across 4,608 readings each. |
| Streaming partition evaluation | ✅ landed | 7 | Fold candidate streams in bounded windows and release untied analyses promptly. Memory still scales with retained ties. Large searches can remain slow (#161). |
| Cache observability | ✅ landed | 7 | Byte-bounded caches report successful admissions, budget rejections and evictions separately. |
| Scientific inputs | ✅ landed | 7 | Square binary laws retain both letters. Independence checks preserve support, inferred edges and triggering use relative comparisons, and parent indices and stimuli are validated. Matching batches short-lag response rows. Binary TPM conversion sums both letters from shared, balanced partial sums. Each result depends only on its row, and its relative error is at most about (n − 1)·2⁻⁵³. |
| Purview scoring | ✅ landed | 7 | Small IIT 4.0 purviews share pointwise specification scoring within one mechanism and direction. Tied states share one family. Large cause families retain only the tied scores, indices and raw runner-up from each specification search until scoring. Joint partition tables reuse subset masks. |
| Scientific result reuse | ✅ landed | 7 | Preserve process-local hashing, precision and ownership of readings. Validate reuse with system fingerprints. Format 5 preserves symbolic partition families and their winning rows, including when a peer is saved. Formats 1 through 4 remain readable. |
| Analysis workload | ✅ landed | 7 | Share request validation, charge conditional Composition and per-cut IIT 3.0 work, reserve campaign work and reuse request-local evaluations. |
| Analysis reporting | ✅ landed | 7 | Report scope and posterior assumptions and replay the optimizer's best candidate to check its dynamics and result. |
| Cross-platform verification | ✅ landed | 7 | Exercise Slurm scripts on POSIX, compare permissions as reported by the filesystem and check shard times against controlled clocks. Rule 110 permits the two measured cache-hit counts for equal verified rivals. The notebook prints relation φ to twelve significant digits. |
| Macro tutorial and estimation examples | ✅ landed | 7 | The grain example distinguishes gating from omission. The tutorial identifies the merged unit, and the migration and MCP guides use the supported posterior and estimation APIs (#166, #168). |
| Unreachable grain candidates | ✅ landed | 7 | The grain search warns once when it excludes unreachable candidates and counts distinct systems by their longest micro grain (#165, #167). Gated candidates remain in the result. |
| Issues #153–156 | ✅ landed | 7 | Array hashing includes shape and dtype. Dynamics accepts two-dimensional binary state-by-unit arrays. Transitions and trajectory results support pickle and deepcopy. Relabeling preserves evidence on resolved distinctions and accepts index permutations. |
| Local process cache allowance | ✅ landed | 7 | Local workers split the percentage allowance left after parent RSS. Explicit byte thresholds remain per process. The 12-unit XOR ring in [#161](https://github.com/wmayner/pyphi/issues/161) escalates to Composition in both search modes. Cause tables now share storage across bitwise invariant binary inputs. All 201,326,592 table entries agree with direct computation on the ring. The complete analysis now finishes (see "Purviews ruled out by the transition probabilities"). See [cache settings](docs/howto/cache.md). |
| Zero and positive partition ties | ✅ landed | 7 | Both IIT 4.0 presets refine close partition losses from the probabilities. Stable logarithms handle highly preventative cuts and exact comparisons select the lesser directional loss. Share exact dyadic means, retained masks and multiset products across comparisons, early stops and runner-up selection. Exact zero determines reducibility, positive minima survive, and a truncated sweep records a zero witness. All four small counterexamples pass under every unit order. The 16×4 driver case retains 348,524,008 zero partitions at precision 6. See [decision and reproductions](IIT-PARTITION-DECISION.md). |
| Residual mechanism ties | 🟡 author decision | 7 | Distinct maximizing readings are recorded and displayed as representatives. Whether a remaining intrinsic difference excludes a distinction or its system is open. The S1 system-state rule is unchanged. |
| Exact joint reading selection | ✅ landed | 7 | Congruence filters each tied analysis once, even when several state or purview choices refer to it. Above 4,096 merged combinations, a fast least-member upper bound check followed by dominance and convex branch and bound (`pyphi/models/_composition.py`) can certify the canonical Composition choice at configured precision (`ces.distinctions.resolution_method == "exact"`), checking both adjacent native maxima when integer bounds span at most one binary64 ULP. The search groups identical free rows for maxima and checks canonical prefixes against the global relation maximum. Threshold count splitting and per-atom rank bounds certify additional cases. Evidence records branch and work counts, plus a bound on the possible gain over a greedy result when available. Failure to certify raises by default. Greedy reporting requires explicit opt-in. A scoped exact search alone cannot certify a lower bound. Surfacing updated in cards, `explain()`, MCP summaries, docs, and the `composition` scale workload (`test/golden/scale.py`, `test/models/test_composition.py`). |
| `BY_ORDER` & `JOINT` certified ceilings & 2026 sharpness | ✅ landed | 7 | Opt-in `bound="BY_ORDER"` and `bound="JOINT"` on `sum_phi_distinctions_upper_bound`, `sum_phi_relations_upper_bound`, `big_phi_upper_bound`, and `bounds.report()` (included only when configured for exact normalized mechanism partitioning: `JOINT_PARTITION_ALL`, `NUM_CONNECTIONS_CUT`, `EXACT`, `NORMALIZED_PHI` first). `BY_ORDER` strictly improves on Bound I for every $n \ge 2$ (at $n=4$: `70`, `54,340`, `54,410` vs `128`, `139,384`, `139,512`), and `JOINT` strictly improves on `BY_ORDER` for every $n \ge 3$ (at $n=4$: `60 + 16/e`, `36,292`, `36,352`) using a shared effect-table level `n k / (n - k + 1)`, exact rational `lcm` denominators, and a degree-24 rational upper bound on `1/e` for outward distinction rounding. Backed by separate PyPhi audit proofs (`IIT4.PyPhiAudit.choice_order_bound` and `IIT4.PyPhiAudit.Joint.{choice_rationalS,choice_R,choice_Phi}`) over Graham Findlay's Lean definitions; also documents and pins the noisy complement-permutation witness attaining `intrinsic_information_upper_bound(n)` for scalar $\varphi_s$ (`IIT4.PyPhiAudit.sharp`) at $n=3$ under both presets (`test/integration/test_bounds.py`). |
| System-MIP DP fallback rescue | ✅ landed | 7 | Keeps crowded near-tied exact system-MIP searches in `pyphi/formalism/iit4/_system_dp.py` instead of overflowing `MAX_COLLECTED=4096` to exhaustive streaming: feasible single-spared-edge runner-up bracketing, streaming cause-path backtracking, packed candidate rows, and adaptive local collection growth up to `MAX_COLLECTED_HARD=16384`. Reduces the 12-unit noisy-maximizer exact 2026 SIA from 212 s + streaming fallback to ~7.2 s while preserving exact parity (winner, runner-up, margin, and ties) across all SIA variants (`test/formalism/test_exact_kernels_parity.py`). |
| Exact zero partition families | ✅ landed | 7 | Verify supports against exact counts when factor products round. Early stopping selects the first legal zero cut in enumeration order without constructing every peer. |
| Lazy mechanism partition margin | ✅ landed | 7 | Shares `_kernels.Neighbors` and `_kernels.partition_margin` between system and mechanism MIP selection (`pyphi/formalism/iit4/_kernels.py`, `_mechanism_mip.py`, `_system_mip.py`) so crowded normalized-φ ties materialize and evaluate candidates lazily after checking all winner ties, stopping at the first rival whose evaluated score establishes a zero margin instead of evaluating every tied candidate, while preserving all tie sets and exact positive margins (`test/formalism/test_exact_kernels_parity.py`). |
| Bounded crowded mechanism-MIP replay | ✅ landed | 7 | Adds a bounded repeated-score scalar replay (`pyphi/formalism/iit4/_mechanism_sweep.py`) when exact separable mechanism-MIP search overflows `TooManyPartitions` outside the tabulated limit on direct calls (`values is None`, preserving deferred MICE fallback and direct purview selectivity). Scoped to exact binary factors under the default `("NORMALIZED_PHI", "NEGATIVE_PHI")` tie keys, up to 6 units per side (`_MAX_SIDE = 6`), 8,192 distinct probability products (`_MAX_PROBABILITIES = 8192`), and 4,096 final ties (`_MAX_TIES = 4096`), declining to the general search on subnormal products or exceeded limits (`test/formalism/test_exact_kernels_parity.py`, `test/data_structures/test_hash_quality.py`). |
| Direct-order effect purview parity | ✅ landed | 7 | Replaces full-union effect repertoire marginalization in `find_mice` (`pyphi/formalism/iit4/_mechanism_mip.py`) with `pyphi/formalism/iit4/_effect_purviews.py`: shared per-unit conditional factors plus bounded identity-padded (sliced over leading output coordinates for dense binary tables whose unpadded product fits `_MAX_PRODUCT_ENTRIES = 1 << 22`, with prepended output axes for contiguous inner products) or axis-aligned unconstrained elimination preserving the exact arithmetic order of direct per-purview evaluation (falling back to direct `ra` calls above the budget or on compact >63u substrates). Guarantees bitwise agreement with direct purview evaluation at the same configured precision, preventing last-bit rounding differences from adding or dropping purview/state ties and changing $\Phi$ on boundary candidates (`test/formalism/test_exact_kernels_parity.py`, `test/data/perf/call_counts.json`). |
| 10-unit batched separable mechanism MIP | ✅ landed | 7 | Raises `pyphi/formalism/iit4/_separable_mip` to 10 source units and 16 target units (`MAX_SOURCES = 10`, `MAX_TARGETS = 16`, 115,975 source set partitions) via direction-aware routing in `_mechanism_mip.py`, with bounded memory via interned block tuples, per-target reduced-cost precomputation, 4,096-row batch gathers (`_BATCH_ROWS = 4096`) in contiguous target-first choice layout with direct first-target cause-detour pruning, released per-purview bound caches, and vectorized `_can_assign` row pruning before `_descend` (2→11 exact searches drop from `39.7–47.8 s` scalar fallback to `14–16 ms`). Preserves exact scores, ties, and margins while keeping the existing positive-factor, tie-resolution strategy, and `MAX_COLLECTED = 4096` candidate limits (`test/formalism/test_exact_kernels_parity.py`, `test/formalism/test_upper_bound_mip.py`, `docs/theory/computational-complexity.md`). |
| Separable cause-detour tie & rival-bound fix | ✅ landed | 7 | Fixes `pyphi/formalism/iit4/_separable_mip.Search` cause-side detour selection (`_assignment_and_rival`), single-receiver masking (`neg_logs[:, 1:] = np.inf` when `n_targets == 1`), and `_next_step_hint` rival lower bounds. Eliminates an `np.argsort` tie-permutation bug where tied reduced costs with unequal cut weights could repeat the forbidden all-same-block cause assignment, accept an illegal floor below the cutoff, and prune the true winning purview (`test/formalism/test_exact_kernels_parity.py`, both IIT 4.0 presets plus forced tie-order regression). |
| Upper-bound cause-detour tie & legality fix | ✅ landed | 7 | Factors shared `optimal_slots` out of `pyphi/formalism/iit4/_separable_mip.py` and reuses it across `_optimal_slots_at_ratio` and `_two_block_mechanism_phase` in `pyphi/formalism/iit4/_upper_bound_mip.py` (replacing the duplicate `np.argsort` tie-permutation pattern and handling `n_targets == 1` explicitly). Prevents `mip_search="UPPER_BOUND"` from returning an illegal unsplit cause partition (`n=5`) or violating `exact <= upper_bound` (`n=9`) under either IIT 4.0 preset, and updates the reach regression to `MAX_UNITS + 1` (`11` units) with scalar fallback forbidden (`test/formalism/test_upper_bound_mip.py`). |
| Direct partition ordering & closed-form `last_partition` | ✅ landed | 7 | Replaces target-side partition tables built solely for enumeration order in `pyphi/formalism/iit4/_separable_mip.py` and `pyphi/formalism/iit4/_system_dp.py` with direct shared linear keys (`pyphi.partition._k_partition_key`), and replaces `last_partition` traversal with a closed form (avoiding 214M+ invalid arrangements on 10×8). Delivers major cold-start and memory savings (3→10 cold cause `1,153 → 45 ms`, `+40 → 2.5 MiB` peak; 9→7 public cause `87.59 s → 25 ms`; repeated tiny calls can be slightly slower) while preserving exact enumeration order (`test/formalism/test_exact_kernels_parity.py`, `test/data_structures/test_hash_quality.py`). |
| Bounded `set_partitions` & shared binary table weights | ✅ landed | 7 | Adds keyword-only `max_blocks` pruning to `pyphi.combinatorics.set_partitions` / `pyphi.partition.partitions` so `all_joint_partitions` caps mechanism recursion at `len(purview) + 1` blocks (`11×1` drops from `~2,150 ms` / 678,569 partitions to `~21 ms` / 1,023 calls, guarded by `test_generator_budget[single-purview-unit]`). Also deduplicates `JointPartitionTable` binary weights into a single `inv_binary_max_phi` array computed with `np.bitwise_count` (avoiding `1 << n_purview` subset allocation on single-mechanism tables like `1×65`) (`test/test_partition.py`, `test/formalism/test_exact_kernels_parity.py`, `test/integration/test_perf_budget.py`). |
| Exact 1–3 target subset MIP search up to 16 sources | ✅ landed | 7 | Adds `pyphi/formalism/iit4/_few_targets_mip.py` to solve exact mechanism MIPs and margins for 1–3 targets (1–3 purview units on effect, or 2–3 mechanism units on cause) with up to 16 source units (`MAX_SOURCES = 16`) via Dinkelbach ratio search over $O(s 2^s)$ subset-complement minima instead of enumerating source set partitions (`11→2` drops from `38–41 s` scalar fallback to `18–22 ms`, `16→1` from `36 s` to `62–63 ms`, plus a 3-target budget gate), preserving exact scores, ties, early-stop tied purviews, and margins (`test/formalism/test_exact_kernels_parity.py`, `test/integration/test_perf_budget.py`, `docs/theory/computational-complexity.md`). |
| Subset dynamic programming for large mechanism MIPs | ✅ landed | 7 | For 11–16 sources and 4–16 targets, use Lagrangian bounds on mixed alphabets or after the binary collectors run out of budget. Hypothesis checks both dynamic programs, branching, ties and runner-up certificates against exhaustive small searches. The branching bound admits full-source cause blocks with detached targets. A first zero on the final cut retains the margin, and the rival limit applies across all exclusion cases. See the purview search below for the complete #161 run. |
| Binary mechanism MIP search for 11–16 sources and 4–16 targets | ✅ landed | 7 | The mask search removes a common loss per link for near-geometric probabilities and verifies zero families using exact input supports. For 11×4, the equal-rate table selects the complete cut while the unequal table severs 22 weak inputs. When bounding each target separately leaves too many candidates, `_block_mip.py` branches on the disjoint sets of retained inputs instead, which recovers all six ties for the 12×12 XOR-ring mechanism (5.9 × 10¹⁶ partitions). Unsupported crowded cases warn before exhaustive fallback. Format 5 preserves the selected partition and lazy ties. See `test/formalism/test_lazy_ties.py` and `test/formalism/test_product_bounds.py`. |
| Purviews ruled out by the transition probabilities | ✅ landed | 7 | Both IIT 4.0 presets skip pairs when a disintegrating partition severs only nondependencies. Exact integer tests on the per-system tables eliminate 99.7% of pairs on the 12-unit XOR ring in [#161](https://github.com/wmayner/pyphi/issues/161). Skipped zeros remain competitors for exact margins. A search with every candidate ruled out reports `TPM_REDUCIBLE`. Upper-bound searches omit the purview margin across backends. `estimate_analysis` still counts these candidates. See `test/formalism/test_dependence.py`. |
| Purviews with unlinked units | ✅ landed | 7 | The exact IIT 4.0 search can bound a larger purview from its linked subset when the specified states remain eligible. A fixed-state bound alone fails for near ties, so the search checks the specification gap and retains contenders for the exact margin. Tied causes share a partition search only when their inputs agree. On the 12-unit ring from #161 the exact analysis finished in 439 s dense and 123 s sparse on one core. Both runs returned 109 distinctions, φₛ = 0.318628015381 and Φ ≈ 3.57472 × 10²³. All 84 differing purview margins were verified against the extra eligible rival. See [the bound](docs/theory/computational-complexity.md) and `test/formalism/test_purview_extensions.py`. |
| Shared `bitwise_count` & subset cut-weight kernels | ✅ landed | 7 | Consolidates cut-capacity weight computation across `pyphi/formalism/iit4/_kernels.py`, `_system_mip.py`, `_system_dp.py`, `_separable_mip.py`, and `_upper_bound_mip.py` into `binary_source_weights`, `subset_weights`, and `mixed_cut_weights` using `np.bitwise_count` and doubling subset sums (removing `_system_mip._bit_counts` lookup tables and Python bit-count loops; `n=16` source-weight micro-benchmark drops from `3,819.82 → 107.57 µs` binary and `3,806.75 → 185.16 µs` mixed) while preserving exact `math.fsum` order across alphabet sizes (`test/formalism/test_exact_kernels_parity.py`). |
| Guarded complete-cut early-stop screen | ✅ landed | 7 | Adds `_may_stop_at_complete_cut` in `pyphi/formalism/iit4/_mechanism_mip.py` so short-circuit mechanism MIP search screens and confirms reducible complete cuts before invoking `_few_targets_mip` or `_separable_mip` (`10×8` all-tied public `find_mip` on one already-specified state drops from `~95 → 11 ms` cause and `1,055 → 10 ms` effect while avoiding `TooManyPartitions` overflow; non-reducible `10×8` flat, full 2,046-row B17 exact under both presets) (`test/formalism/test_exact_kernels_parity.py`). |
| Mechanism cuts near underflow | ✅ landed | 7 | IIT 4.0 rechecks unsafe products in part order and keeps weak purviews in the search when a partial cut could underflow. Regressions in `test/formalism/test_exact_kernels_parity.py` cover grouped products, early stops and a normal complete cut with a subnormal partial cut. |
| Certified receiver-cut direct table in system DP | ✅ landed | 7 | Adds `Search.covered_by_receiver_cuts` and `_try_receiver_cuts` in `pyphi/formalism/iit4/_system_dp.py` (`3 <= n <= 16`) using an $O(n 2^n)$ per-receiver relaxation to certify when all winner/runner-up partitions either disconnect whole receivers or spare one external link, scoring those two families directly in exact directed partition order. Solves the crowded noisy maximizer at `n=14` (16,565 relevant rows exceeding the 16,384 DP cap) with unchanged caps in `~0.7 s` (matching every ordered row, tie, and runner-up of the `51 s` doubled-cap reference) and `n=16` in `4.02 s` (`test/formalism/test_exact_kernels_parity.py`). |
| Shared `subset_minima` block-bound pruning (`n >= 8`) | ✅ landed | 7 | Factors `_kernels.subset_minima` out of `_few_targets_mip.py` and adds scale-padded per-block lower-bound screening (`Search._block_bounds`) in `pyphi/formalism/iit4/_separable_mip.py` for `n_sources >= 8`, refining only source partitions whose blocks allow a nonpositive reduced cost. Cuts full-step `10×10` strict searches from `78.48 → 7.43 ms` cause and `47.19 → 7.12 ms` effect (aligned ~1–2% overhead; `-4.1%` across six paired 70-case B17 runs) while preserving exact row bounds on every competitive partition (`test/formalism/test_exact_kernels_parity.py`). |
| Sparse `UPPER_BOUND` subnormal-ratio & selectivity fix | ✅ landed | 7 | Updates `pyphi/formalism/iit4/_upper_bound_mip.py` (`_cause_log_factors`, `_cause_selectivity_factored`, `_SparseDirection`, `_SparseSystemEvaluator`, `factored_sia`) to preserve cause selectivity and per-unit $\log_2(p_j / q_j)$ cut ratios from stored directional factor likelihoods even when joint likelihoods or cut means would underflow binary64 (power-of-two factor peak shifting before log-sum-exp/averaging, finite per-unit ratios shared between the heuristic `UPPER_BOUND` search and reported scores, and sparse input-mask fast path for unaffected/fully-cut inputs) (`test/formalism/test_upper_bound_mip.py`). |
| Shared binary cause purviews | ✅ landed | 7 | Adds `pyphi/formalism/iit4/_cause_purviews.py` to share per-mechanism-unit input averages across candidate binary cause purviews in exact per-purview evaluation order, guarded by parity tests and `test/integration/test_perf_budget.py` (`test/CLAUDE.md`). |
| Dense & background rare-cause fidelity, rounding, and mean parity | ✅ landed | 7 | Starting from stored factors, preserves rare cause specification, cut ratios, and `FloatingPointError` boundaries across dense paths, background marginalization, and compact background caches; aligns exact mechanism MIP rounding, early-stop tied purviews, binary and mixed-input grouping, impossible partition products under `np.errstate(under="raise")`, compact single-axis averaging, and blocked wide-alphabet input means (`test/core/test_repertoire_extremes_and_order.py`, `test/formalism/test_exact_kernels_parity.py`, `test/test_background_conditioning.py`). |
| Factored `UPPER_BOUND` certification, replay, guards, and VE planning | ✅ landed | 7 | Keeps sparse `UPPER_BOUND` replay factored with original per-unit cause likelihoods, common-scale cancellation, tightened single-group cause bounds, tiny-likelihood uniqueness certification, $2^{24}$ dense repertoire guards, scalar per-unit forward probabilities, incremental elimination planning with two-step lookahead and exact $\le 12$-variable fallback, and lower-memory sparse cause conditionals (`test/formalism/test_upper_bound_mip.py`, `test/core/test_forward_repertoire_kernels.py`, `test/formalism/test_sia_regressions.py`, `test/data/perf/call_counts.json`). |
| Query state-index, override, and shared-iterator hardening | ✅ landed | 7 | Enforces zero-based alphabet positions and Boolean handling across system queries, forward overrides, restricted specifications, IIT 3.0 stateful distances, and per-part `partitioned_repertoire` mechanism states, and materializes shared unit and candidate iterators once (`test/test_state_indices.py`, `test/test_unit_order.py`). |
| Extreme-probability reachability & binary reference suite | ✅ landed | 7 | Boolean support checks and per-cell exponents preserve rare predecessors and background contributions. For small binary probabilities, micro cause averages and macro construction preserve the smaller normalized binary64 branch and take its exact complement. This applies to evidence and forward updates. Direct micro readings retain the stored row when unused exterior inputs repeat it. Macro construction normalizes accepted rows. Both can use the compact posterior or stream over exterior blocks. Integer tables have at most 4,096 entries each. Wider one-step macro probabilities can also stream over preimages. Posterior replay can separate independent products conditioned on shared inputs. Macro entries near the subnormal range, including the first normal exponent, can replay across multiple updates. The calculation groups identical continuations, retains exact endpoint counts until rounding and uses a geometric sum for a closed binary chain. A stricter event, reversals of binary labels and agreement between a micro unit and its macro representation are tested in `test/macro/test_binary_replay.py`. If a flagged calculation exceeds its budget, `IntractableCauseInversionError` (posterior) or `IntractableMacroTransitionError` (temporal forward law) leaves reachability undecided. Validation tries constant inputs, uses Boolean elimination and searches partial assignments when a union would exceed 2²² cells. Once a predecessor exists, Eq. 4 skips averaging if the retained factors have no background parents. Pinned permanent binary reference regressions in `test/test_binary_reference_cases.py` and `test/macro/test_macro_tpm.py` covering monad/complement-swap version checks, cap-induced `StateTie` Composition flips, marginalized-background reachability, 3-unit Bound III pair counterexamples, 2/4-unit all-OFF detectors, two-step cross-COPY & background apportionment controls, both 6-unit COPY-cycle exact/upper-bound regressions, and extreme-probability support, intermediate underflow, subnormal averaging, midpoint ties and unused macro inputs. |

### ⛔ Deferred — out of 2.0 (genuine blocker)

| Item | Blocker |
|---|---|
| Approximate inference for high-treewidth $\varphi_s$ (loopy BP / MCMC) | Post-2.0 research: pushing `mip_search="UPPER_BOUND"` past the exact variable-elimination treewidth ceiling (`8×8` square 2D grids / `18u` dense) requires replacing exact log-sum-exp elimination for $Z_c$ and $p_e(s')$ with approximate loopy belief propagation or MCMC, which trades away exact $s^*$ certification and strict one-sided upper-bound guarantees. |
| P14c | Second AC formalism (4.0-style α) — unsettled theory **and** awaiting a collaborator's notes; no reference implementation |
| P11.95c case (b) (impl) | Theory **resolved**: CES is **not** a complete substrate invariant even on *complexes* (explicit n=3 reversible and strictly positive sole-complex counterexamples share an identical CES without substrate isomorphism; `test/integration/test_ces_completeness.py`). Substrate isomorphism is therefore not necessary for equal CES (and residual ties in a selected CES can also split under relabeling); a general CES-isomorphism / `intrinsic_equivalence` solver stays post-2.0 research |
| P16 | Approximation framework — research direction; its one near slice (Zaeemzadeh bounded-exact) is gated on P13 SP2 |
| Generative-relations compression (serialize "Lever 2") | Post-2.0 optimization **research**, not a blocker. Concrete relations are deterministically derivable from the distinctions (P6b: the candidate family is `combinations_with_nonempty_intersection` over distinction purview-unions), so a CES could persist its distinctions plus a generation flag and **regenerate** relations on load, instead of storing them at all. The serialize rewrite's normalization (distinctions stored once, relations referencing them by index) + msgpack already removed the dominant bloat (rule154 1.31 MB → 43 KB), so the remaining payoff is small and it carries **persist-vs-recompute semantics risk** (regeneration must be byte-identical; `AnalyticalRelations` vs `ConcreteRelations`; behavior if `config` differs on reload). Gate: re-measure new-format file sizes on real large structures; open only if they are still large. |
| AC default-flip | `noise_background` default — breaking change + unsettled AC background-condition semantics |
| P17 Wave B | 6–7 node cross-temporal benchmark matrix — measurement-only (no code, API, or φ implications; the informative findings all came out of Waves A/C), blocked on lab-server SSH access. Run opportunistically when access exists; does not gate the 2.0 ship. |

### ✖️ Dropped / moot

| Item | Why |
|---|---|
| P12c (xarray coord labels) | Verified cosmetic — the xarray backend hands plain `.values` to all math, so labels never reach a computation; near-zero value (revisit only if xarray becomes the default backend) |
| "Retire `precision` when 3.0 is dropped" (note) | Premise is counterfactual — IIT 3.0 is **kept**; moot |

---

## Remaining 2.0 Work

> There is no release deadline; the only valid reason to defer is a genuine blocker (unsettled theory,
> missing upstream input, or a hard dependency on unlanded work). Everything below has no such blocker.
> Waves are ordered by dependency; items **within** a wave are independent and can run in parallel. Full
> design detail for each item is in the [archive](#design-rationale--history-archive) under its P-number.

### Release-candidate verification (2026-12-22)

The shifted seven-unit majority ring certifies Φ = 4.558943778569905 × 10²³.
The forced greedy control gives 3.686801013590745 × 10²³ on the same
candidate. Both are covered by `test/models/test_composition.py`. The
two-unit case with 41 versus 57 faces has equal scores and intrinsically
different readings. Preserve the evidence while the IIT authors consider
the residual mechanism tie. Across all 720 orders fixing one ring unit,
the exact solver selected the expected directed purviews. The selected
structures span four face counts. See [tie handling](docs/howto/tie-breaking.md).

Both IIT 4 presets were checked against local main (`985b1a88`) on
3,676 cases each. The 42 changed cases per preset were confined to
impossible joint events, rare-state probabilities and weak connections.
Replaying rc4 with only the two partition normalizers weighted in source
bits accounted for 68 additional mixed-alphabet changes per preset.
The initial release-candidate run used the nightly Hypothesis profile.
Of its 66 properties, 56 reached 1,000 examples and 10 exhausted their
domains sooner. The suite has since expanded beyond those checks.

Small IIT 4.0 purviews share a pointwise calculation within one mechanism
and direction. The search reduces the scores separately in each purview's
original state order. `test/formalism/test_exact_kernels_parity.py` checks
ties, runners-up and pruning bounds against separate evaluations.

The input-law and reuse counterexamples are covered by
`test/integration/test_scientific_boundaries.py`. The MCP guard stops
the unrestricted seven-unit tie search before mechanism evaluation.
Campaigns price competing specified states for up to 4,096 states per
cell and disclose incomplete estimates above that threshold. The
[workload guide](docs/howto/estimate-cost.md) distinguishes work that is
always required from the cost of settling a tie.
[Migration notes](docs/migration/migration-2.0.md) identify analyses
to revisit and explain the new defaults.

### Wave 1 — Confirmation experiments & correctness *(cheap, parallel; several are "don't defer confirmation experiments")*

- **p53-Mdm2 golden — landed (2026-06-14).** The Gómez et al. **2020** ("multi-valued elements") p53-Mdm2 network is reconstructed from **Table 3** (the paper's "Table 1" reference is to the *data-class* table; the evolution function is Table 3), shipped as `pyphi.examples.gomez_p53_mdm2_substrate`, and reproduces **Fig 3A: `Φ(001)=0.44` over 3 mechanisms** ({P},{Mc},{Mn}; PyPhi computes 0.4387). State order **P (ternary), Mc, Mn (binary)**; per-node deterministic functions `P'=2·(1−Mn)` (P←Mn), `Mc'=[P==2]` (Mc←P), `Mn'=Mc ∨ (P==0)` (Mn←P,Mc); all 12 transitions verified, (0,0,1) is the fixed point. Landed both as an **N1 paper-reproduction test** (`test_gomez_2020_p53_mdm2_phi`) and the **first k>2 golden under IIT 3.0** (`gomez_p53_mdm2_iit3_aid` in `test/golden/zoo.py`). **Config is the paper's exact methods block:** `MEASURE='AID'` (absolute intrinsic difference), `PARTITION_TYPE='TRI'` (→ `WEDGE_TRIPARTITION`), `USE_SMALL_PHI_DIFFERENCE_FOR_CES_DISTANCE=True` (→ `ces_measure='SUM_SMALL_PHI'`). **Key correction:** the paper used `AID`, **not** EMD — it explicitly states EMD is *unavailable* for non-binary systems. So no k-ary EMD was needed; the only blocker was a genuine bug — `IIT_3_0.compatible_measures` listed the intrinsic-difference measures under long names (`ABSOLUTE_INTRINSIC_DIFFERENCE`/`INTRINSIC_DIFFERENCE`) the registry doesn't have (it uses `AID`/`ID`), making AID/ID *unselectable* under IIT 3.0 by any spelling. Fixed (one-line rename in `formalism/iit3/formalism.py`). Non-binary IIT 3.0 otherwise already worked end-to-end (P12 pipeline + alphabet-generic measures). *(The p53 reproduction uses AID, not EMD; k-ary EMD landed separately — see below.)*
- **k-ary EMD — landed (2026-06-14).** EMD was the last IIT-3.0 measure still binary-only (`measures/distribution.py` registered it `supports_alphabet=_binary_only`, with `2^N`-Hamming kernels and the `# TODO extend to nonbinary nodes`). Generalized both directions to arbitrary/heterogeneous alphabets: the cause-direction ground metric (`_ground_metric`/`_kary_hamming_matrix`) now counts differing node states over the substrate's actual product state space (states enumerated via `all_states` in `flatten`'s little-endian order), and the effect-direction analytic shortcut (`effect_emd`) generalizes to per-node total variation between k-ary marginals. The binary path is byte-identical (delegates to the cached `_hamming_matrix`; full golden suite passes unchanged). EMD is now `_any_alphabet` and computes a system φ as the IIT-3.0 mechanism measure on the multi-valued p53 net (φ=0.5 under EMD vs 0.44 under the paper's AID). Validated by `test/measures/test_kary_emd.py` — known hand-computed values, metric properties, the analytic effect-EMD matching the full Wasserstein distance to machine epsilon on random k-ary product distributions, and a `multivalued_k3_tiny_iit3_emd` golden. Removed the now-dead `_binary_only` predicate and updated the alphabet-support tests that had enforced the limitation.
- **CES-completeness search — landed (2026-06-13; revised 2026-12-15, `test/integration/test_ces_completeness.py`).** Settled the open theory question gating P11.95c case (b). **Finding:** the CES is **not** a complete invariant of the substrate — neither in general nor on *complexes*. At n=2 deterministic (2023), non-isomorphic reducible substrates can share an identical CES (concrete counterexample pinned), while the 130 nonempty-CES irreducible cases (out of 134 positive-φₛ reachable cases, 4 having empty CES) partition into 70 substrate-state classes (74 fingerprints) with no cross-class CES collisions. At **n=3**, completeness on complexes is **refuted**: both an explicit reversible pair (under 2023) and a strictly positive stochastic pair (under both 2023 and 2026) are non-isomorphic sole complexes (`ABC`) with identical CES fingerprints and structures (pinned in `test/integration/test_ces_completeness.py`). Thus substrate isomorphism is not necessary for equal CES even on complexes (and residual ties in a selected CES can also split under relabeling); a general CES-isomorphism solver remains post-2.0 research. The fingerprint matches the roadmap's case-(b) CES-as-labeled-structure definition and uses specified-state *tie sets* to remove the choice among specified states on each selected purview (it does not remove purview-selection differences).
- **N1 — paper-reproduction acceptance suite (CI gate) — *landed (2026-06-16, `test/integration/test_paper_reproduction.py`)*.** Systematically reproduce every published worked example (IIT 4.0 Figs 1/2/4/6/7, Marshall 2024, AC 2019 Fig. 11, Gómez p53) with pinned expected values, wired into CI (the fast reproductions gate merges in the Tests workflow; the slow-marked heavy panels run nightly with `--slow` via the `slow-tests` workflow). Subsumes the p53-Mdm2 golden above and *yields the network that exercises the 2026 ii-cap with non-zero φ* that P17 (Wave 6) needs. *(Promoted from the wishlist.)* **Landed so far — IIT 4.0 (2023) Figs 1, 2, 4 & 6C.** The Fig 1A logistic substrate (3 units; sigmoid activation Eq 60, k=4; weights read from the causal-model diagram: A↔B=+0.7, A→C=+0.2, C→B=−0.8, A/B self=−0.2, C self=+0.2) is reconstructed and its Fig 1E system-φ values reproduce the paper to two decimals — `φ_s(a)=0.04`, `φ_s(aB)=0.17`, `φ_s(aBC)=0.13`, plus aB's cause/effect split `φ_c=0.24`/`φ_e=0.17` (Fig 1D) — five published values matching to 2 dp, with aB confirmed a complex (maximal φ_s among overlapping systems). The matching values double as a checksum on the weight reading. **Cross-validated against paper-era PyPhi 1.2.0 (commit `75d0c411`):** both versions agree the single unit {C} has the highest φ_s here (~0.21–0.29), so aB is *a* complex, not the global max (the paper's exact claim); and current PyPhi's `DIRECTED_SET_PARTITION` is the paper-faithful scheme — it reproduces `φ_s(a)=0.04` where the old `SET_UNI/BI` scheme gives 0.068. **Fig 2** (distinctions of aB) and **Fig 4** (relations) extend the same complex: the three distinctions reproduce `φ_d(a)=0.33`, `φ_d(B)=0.32`, `φ_d(aB)=0.07` with their cause/effect purviews, and the relation `r({a,aB})` reproduces 9 faces and `φ_r=0.0357` (= `φ_d(aB)/2`; the paper's 0.035 is the same quantity from the rounded `φ_d(aB)=0.07`). The Fig 2/4 φ_d/φ_r values live only in the figure images and were read out by rendering the PDF figure graphics at high resolution. **Fig 6C** (one of five 6-unit nets) is the only Fig 6 panel whose weights are given *exactly in the text* ("a directed cycle… unidirectionally connected with weight w = 1.0 and k = 4. Each unit copies the state of the unit before it"): the copy-ring reproduces `φ_s = 1.7467` (paper's 1.74 is a 2-dp truncation) and `Φ = 7.65`, where Σφ_r is computed with `pyphi.relations.AnalyticalRelations(...).sum_phi()` (Albantakis 2023 S3) — sidestepping concrete-relation enumeration (the recipe for the heavy panels, e.g. 6D's ~1.5M relations / Φ≈11452). The 6-unit `sia()` takes ~27 s, so the test is `@pytest.mark.slow`. *(Method note: the 4.0 paper's worked examples are logistic networks with weights given only graphically — the existing `fig*` examples are from the 2014 3.0 paper, not 4.0 — so each figure must be reconstructed from its diagram and validated by its published φ; networks are built with `pyphi.substrate_generator.ising.probability` at `temperature=1/k`, equivalent to the Fig 1 sigmoid; this is now a working recipe.)* **Fig 6 A/B/D/E + Fig 7 — landed (2026-06-16, unblocked).** The authors supplied the exact weight matrices (previously graphical-only); they now ship as `pyphi.examples.iit4_2023_fig6{a..e}_substrate` / `iit4_2023_fig7_substrate` (+ `*_system`), built with `substrate_generator.ising.probability` at `temperature=1/k`, k=4 — the Fig 6C recipe. Current 2.0 reproduces the **published** figure values to 2-dp display precision: 6A bottleneck (complex Ab φ_s=0.05/Φ=0.48; monad c 0.008/0.02), 6B modular (Ab 0.53/2.74; cd=ef 0.45/3.18), 6D specialized (full-system φ_s=1.05, 27 distinctions, Φ=11452 via `AnalyticalRelations(...).sum_phi()`), 6E exclusion (Abef 0.27/3.24 is the first complex; the full 6-unit system φ_s=0.15 is excluded), and Fig 7 A/B (full system in states ABcdE/ABcde: φ_s=1.1/1.31, 23 distinctions, 13740/13111 relations, Φ=22.26/18.55). **Confirmation experiment (don't-defer):** the authors' working notebooks carry *stale* φ magnitudes from a pre-2.0 system-partition scheme (the removed `SET_UNI/BI`) — a sweep over all 8 system schemes, both φ_d normalizations, and all 3 mechanism schemes reproduces *none* of them, while the distinction/relation **counts match exactly**. So only the weights + structure are reused; 2.0 matches the *paper* (as for Figs 1/2/4/6C; `DIRECTED_SET_PARTITION` is the sole scheme reproducing the Fig 7 A/B published φ_s). **Fig 7C (E "inactivated") — reproduced via the lesion construction.** Inactivation is *not* a background-conditioned subsystem: it freezes E's state into the dynamics (E loses its counterfactuals), realized as `fig7_substrate().factored_tpm.condition({4: 0})` → `iit4_2023_fig7_inactivated_substrate` (E's strong −0.8 input to A becomes a fixed bias). Built that way 2.0 reproduces the panel exactly (φ_s=0.11=`min(cause 0.61, effect 0.11)`, 14 distinctions, 363 relations, Φ=3.35). The investigation: the whole discrepancy localized to mechanism {A} (the unit most coupled to the inactivated E), the 4-unit *subsystem* treatment (`node_indices=ABCD`, E external) gives φ_s≈0.05 / Σφ_d=2.09, and the *inactivation* (E conditioned into the TPM) gives the published 2.90/363/3.35 — confirming the two are distinct IIT operations. Verified **byte-identical to the pre-refactor `b3aaa3e5`** for both the subsystem and the SIA effect direction (no 2.0 regression). The 6D full `sia()` + analytical Φ (~5 min) is `@pytest.mark.slow`; Fig 7 A/B are slow, Fig 7C is fast (4-unit complex). **IIT 3.0 (2014) Fig 12 — landed (2026-06-14).** The 2014 paper's *worked* example (Figs 4/6/8–12/14) is the 3-unit logic-gate net A=OR/B=AND/C=XOR (fully connected; `pyphi.examples.iit3_2014_fig4_substrate`) in state (1,0,0) — note the roadmap's earlier "Fig 1" label was loose: the 2014 Fig 1 is the conceptual *Existence* axiom, not a Φ example, and `iit3_2014_fig4_system` fixes the *different* state (1,0,1). Under the `iit3` preset PyPhi reproduces Fig 12's `Φ^MIP = 1.92` exactly (computes 23/12 = 1.9167) and its six-concept constellation with φ^Max {0.5, 0.33, 0.25, 0.25, 0.17, 0.17} (per-mechanism A=B=1/6, C=AB=1/4, BC=1/3, ABC=1/2; mechanism AC specifies nothing). Two independent published sources agree — the 2014 Fig 12 figure value and the Mayner et al. 2018 "Calculating φ" practical guide's `Φ = 1.917`. (The published value is figure-only in body text, as with the 4.0 figures, so it was read from the rendered Fig 12 and confirmed against both the computation and the 2018 guide.) **Actual Causation (2019) Fig 6 — landed (2026-06-14).** The canonical 2-unit OR-AND example (`pyphi.examples.actual_causation_substrate`); under the `iit3`/PMI preset PyPhi reproduces Fig 6's full causal account of the transition {OR,AND}=10→10 — four first-order links (OR & AND, each as cause and effect) at α = log₂(4/3) = 0.415 bits and one second-order joint *cause* link at α = log₂(9/8) = 0.170 bits (no irreducible joint effect). As with "Fig 1" above, the roadmap's "Fig 11" label was loose: 2019 Fig 11 is the 7-unit "voting" net (weights graphical-only, not in `pyphi.examples`); Fig 6 is the canonical example the library ships. **Gómez 2020 Fig 3A (multi-valued p53-Mdm2) — landed (2026-06-14):** `Φ(001)=0.44` over 3 mechanisms via the paper's `AID`/wedge-tripartition/`SUM_SMALL_PHI` config (see the p53-Mdm2 golden item above), the suite's first k>2 reproduction. **All N1 reproductions are now landed** (Fig 6 A/B/D/E + Fig 7, formerly blocked on the authors' definitions, landed 2026-06-16 — see above). **P11.95e fallout — resolved (2026-06-17).** The IIT 3.0 `rule110`/`grid3` `sia.phi` goldens depend on the `PURVIEW_SIZE` purview tie-break (the audit proved it load-bearing for system φ) and previously lacked an independent reference — only `basic`/`basic_tri` carried canonical values. They are now anchored to a genuine PyPhi 1.2.0 IIT 3.0 SIA (CPython 3.9; `scripts/gen_iit3_emd_oracle.py`), with the oracle's correctness controlled by reproducing the anchored `basic` value (2.3125, exact, with the matching cut and concept set) before it is trusted on the unanchored nets. Under the golden's exact config (EMD mechanism + EMD CES-distance, `PARTITION_TYPE='BI'`, precision 6) and PyPhi 1.x's default larger-purview tie-break (`PICK_SMALLEST_PURVIEW=False`), the oracle reproduces both goldens to 6 dp: `rule110`(1,0,1)=**1.100015**, `grid3`(1,0,0)=**0.020341**. The tie-break sensitivity is real and confirms the audit — resolving toward the *smaller* purview instead gives 1.033765 / 0.044527 — but 2.0's `purview_tie_resolution=['PHI','PURVIEW_SIZE']` (applied with `operation=max` in `resolve_ties.purviews`, i.e. prefer the larger purview) matches the 1.x default, so the goldens are correct, not locked to a tie-break artifact. References: `test/data/iit3-canonical/{rule110,grid3}_sia_phi_canonical.json`; enforced by `test/integration/test_golden_regression.py::test_iit3_emd_sia_phi_matches_pyphi_1x_reference`.
- **B5 — cross-formalism / pre-refactor differential testing (landed in full).** *Landed (2026-06-13, `test/integration/test_cross_formalism_invariants.py`):* the `φ_2026 ≤ φ_2023` Hypothesis invariant — which **caught a real Eq-23 cap MIP-selection bug** (the cap was applied per-partition inside the system-MIP search, shifting the MIP so 2026 φ could exceed 2023 φ; now fixed, MIP selected on uncapped φ and capped once) — plus the **refutation** of the hypothesized "3.0/4.0 agree on reducibility" invariant (they disagree on ~70% of random reachable small substrates; a reachable witness is pinned). *Landed (2026-06-14):* the 4.0-only non-regression oracle against the `b3aaa3e5` pre-refactor commit (`TestPreRefactorByteMatch`; reproducer `scripts/gen_iit4_2023_byte_match_oracle.py`, data `test/data/iit4_2023_byte_match_oracle.json`). A 48-state corpus (45 nonzero: 20 positive complexes and 25 negative "preventative cause" systems, plus 3 zero) is recomputed and matched under the **`DIRECTED_BIPARTITION`** scheme (the oracle's `DIRECTED_BI`, *preserved* across the refactor — **not** the era's default `SET_UNI/BI`, which was intentionally replaced by `DIRECTED_SET_PARTITION`). Two findings made a *literal* `float.hex()` match infeasible, neither a regression: **(1)** the pre-refactor `phi` was the **raw, un-clamped** integration, so it matches HEAD's `signed_phi`, while HEAD's clamped `phi` = `max(0, raw)` (the Eqs. 19-20 `|·|+` correction the refactor added); **(2)** sub-ULP floating-point reassociation (max abs diff **3.3e-16** over the corpus), so the test asserts machine-epsilon equivalence (`atol=1e-12`). Net: the 4.0 directed-bipartition hot path is confirmed numerically non-regressing across the 2.0 refactor. *Landed (2026-06-14):* the **AC/IIT sign-agreement invariant** (`TestAcIitSignAgreement`). The "unsettled" relation resolves cleanly at the primitive level: actual causation's α and IIT's integration are both `log2(p/q)` of the *same* repertoire value at the actual purview state — AC's α (PMI) reads `p = transition.probability(...)` / `q = partitioned_probability(...)`, and `transition.probability` delegates to the very `system.repertoire` IIT's GID uses, where `GID_at_state = selectivity_at_state · log2(forward/partitioned)` with the selectivity repertoire ≥ 0. So the structural identity `GID = selectivity·α` holds *exactly* (verified to 1e-9 across 324 mechanism/purview/partition combos on the OR-gate transition + a Hypothesis property over random small substrates), and the sign-agreement corollary follows: the two formalisms never disagree on the *direction* (excitatory vs "preventative") of a fixed mechanism/purview/partition. **B5 complete.** *(Note: a 3.0 byte-match is **not** viable from `b3aaa3e5` — its `compute.phi` is not a valid IIT 3.0 SIA, `basic` → 0 — so it would need a genuine PyPhi 1.x oracle.)*
- **B22 — raw-float φ-comparison audit.** ✅ **Landed.** The codebase-wide sweep for φ/Φ/α comparisons performed on raw Python floats (equality, ordering, deduplication, or selection decisions that must respect `config.numerics.precision`) found and fixed eight unsafe sites. Rather than wrap every quantity, tolerant comparison is consolidated at the decision sites: the scalar predicates in the new `pyphi.numerics` module (`eq`, `is_zero`, `is_positive`, `is_nonpositive`, `positive_mask`, `round_to_precision` — the `utils.eq`/`is_positive`/`is_nonpositive` helpers moved here) and `resolve_ties`' tolerant float-key clustering, which co-selects candidates tied up to precision regardless of iteration order. The `PyPhiFloat` wrapper is deleted; `DistanceResult` is now a plain-float metadata carrier (serialization schema `PhiSchema = float | DistanceResultSchema`; fixtures regenerated value-identically). Actual causation gained a system-level tie cascade (`resolve_ac_sia_tie`/`resolve_ac_nexus_tie`) with tie bookkeeping (`AcSystemIrreducibilityAnalysis.ties`), and the `INTRINSIC_DIFFERENTIATION` noise-surprisal filter now respects precision. An AST lint (`test/test_precision_lint.py`, with named waivers) gates recurrence. Spec: `docs/superpowers/specs/2026-07-10-precision-comparison-architecture-design.md`. Sibling to the Complex-unification work that surfaced it.

### Wave 2 — Pre-freeze surface-affecting *(must land before the P15 freeze)*

- **`cause_tpm` / `effect_tpm` rename — landed (2026-06-14).** The misnamed public properties (`cause_tpm` returned a posterior over past states — the Bayesian inversion of IIT 4.0 Eq. 4 — not a TPM) are renamed to `cause_marginal` / `effect_marginal` (causal marginals per Eq. 3/4), with the `proper_*` variants (`proper_cause_marginal` / `proper_effect_marginal`), the `core/tpm/marginalization.py` module functions, and the internal `_*_factored` helpers following the same scheme. Mechanically renamed through `system.py`, `protocols.py` (the public-surface registry), `core/tpm/marginalization.py`, `core/repertoire_algebra.py`, `core/tpm/joint_distribution.py`, `node.py`, `validate.py`, `actual.py`, `macro/system.py`, and 9 test files (205 occurrences across 18 source/test files; `docs/superpowers/` history and changelog fragments describing prior work left as records, except the public-name references in three fragments that render into the 2.0 changelog). `TransitionSystem` inherits the rename via its System-surface delegation. No computed value changes. Done pre-freeze (a clean break — 2.0 is breaking, so no deprecation alias).
- **N8 — provenance stamp on results — landed (2026-06-18).** A frozen `Provenance` value type (`pyphi/provenance.py`) records pyphi version, git sha + dirty flag, an ISO-UTC timestamp, wall-time, an optional RNG seed, the Python/numpy/scipy versions, and platform (system/machine). It is auto-stamped at construction as a sibling `provenance` field alongside the P10 `config` snapshot on the four result types that carry one (the IIT 4.0 SIA, IIT 3.0 SIA, `CauseEffectStructure`, and `AcSIA`); the git lookup is cached once per process. Wall-time is filled at the public IIT `sia` / `ces` compute entry points via a frozen-replace helper, so a directly-constructed result (and an `AcSIA`) keeps `wall_time=None`. Provenance never pollutes value comparisons: equality stays φ-based, `diff()` ignores it, and the golden harness extracts named fields, so timestamps and host details never enter a fixture; `pyphi.serialize` round-trips it. It renders only at a new top display tier, `PROVENANCE` (`repr_verbosity=4`, above `FULL`), leaving the default repr unchanged. Users can record their own context on a computed result via `result.with_provenance(note=…, seed=…)` (a free-form `note` field plus the existing `seed`), which updates the frozen record in place and returns the result. Hostname was dropped for privacy. Loading preserves gaps in earlier records, including missing timestamps and settings. Estimator details are copied on capture and protected from edits through nested containers. *(Promoted from the wishlist.)*
- **P14b tail — environment generation (landed 2026-06-18) + analytical projection.** *Env-gen — landed:* `pyphi/matching/environment.py` ships the manuscript's stimulus generators as pure functions producing a world distribution (`dict[tuple[int, ...], float]` over the sensory interface, exact over all `2^n`): `segment`/`point`/`noise`, composed via `superpose` (independent activation combined by elementwise OR — the paper's overlay-on-noise) and `mixture` (weighted choice), with a seeded `sample` (isolated `np.random.default_rng`) for inspection. All six are exported from `pyphi.matching`; `MatchingAnalysis` runs without a hand-supplied world distribution, and the paper's E1/E2/E1b/E3 reproduce to pinned per-stimulus probabilities (`test/matching/test_environment.py`). **Scope correction from reading the manuscript:** the world distribution comes from stimulus generators, *not* a substrate stationary distribution — so `stationary_distribution` / the Metropolis-Ising sampler are substrate-construction tools, out of scope here (deferred; would live in `substrate_generator`). Temporal/sequential stimulus models stay out too (matching samples i.i.d. from the world distribution). *Analytical projection — landed (2026-06-18):* `Differentiation.analytical_differentiation` computes the φ-maximized cross-structure differentiation D (Eq 16) in closed form, by inclusion-exclusion over the unique triggered structures — `Σ_{∅≠T} (-1)^(|T|+1) AnalyticalRelations(∩_{k∈T} D_k).sum_phi()`, `2^K-1` analytical relation-sum calls, K = unique structures. It reads only each structure's distinctions, never enumerates a concrete relation, and is cross-validated against the concrete `differentiation` (grid3 disjoint, single-structure, duplicate, and a partial-overlap sub-CES case that exercises the strict-subset cross term). It is also the *only* path to D when the structures carry `AnalyticalRelations`, which are deliberately non-iterable (the concrete `differentiation` raises trying to walk them) — so this is a functional gap, not merely an optimization. *Perception-maximized projection — open research:* D_p's per-component weight is φ_r · mean-of-triggering, and the mean factor breaks the pure-min algebra, so D_p stays concrete.
- **P14d — `to_pandas` consolidation + A-5 viz — landed.** The per-class `ToPandasMixin` is unified into one convention (`pyphi/models/pandas.py`): a thin `to_pandas()` delegates to a per-class `_to_pandas()`, with pure helpers (`record_to_series`, `records_to_frame`, `state_multiindex`, `distribution_rows`) owning all pandas construction over the existing `NodeLabels` utilities. Shapes are category-determined — scalar-record (RIA/MICE/`Distinction`)→`Series`; `Distinctions`→`DataFrame` indexed by labeled mechanism; `StateSpecification`/`SystemStateSpecification`→tidy long-format (`direction, kind, purview, state, probability`, the pair = `concat`); `TriggeredTPM`→wide labeled matrix rebuilt on the shared `state_multiindex` helper (output byte-identical, guarded by a test). Units render as labels (k-ary aware via `all_states`/`flatten`; integer fallback where state specs carry no `node_labels`); the `json_normalize` heuristic and `Series`-vs-`DataFrame` guessing are removed. `test/models/test_to_pandas.py`. *(Also fixed a latent pre-commit gap: pyright lacked `pandas`, so it resolved `import pandas` in `pyphi/models/` to the sibling `models/pandas.py`.)* A-5 landed (2026-06-18): degree-≥4 relation faces are drawn as star expansions (a hub at each face's centroid, sized/colored by φ, with spokes to its endpoints), the projection carries all face degrees (previously degree ≥4 was dropped), a default-on `higher_faces` show element and a `degrees=` knob control which degrees render, and a new `view="spectrum"` φ-by-degree panel summarizes relation count and Σφ per degree. Convex-hull blobs deferred; skeleton expansion rejected.
- **P11.95c (a)+(c) — substrate canonicalization — landed (2026-06-15).** `pyphi/automorphism.py` ships `substrate_automorphisms`, `substrate_canonical_form`, `are_substrates_isomorphic`, and `canonical_state`, computed by **exact behavior-aware node-permutation enumeration** (preserving connectivity, TPM, and alphabet sizes). **pynauty was rejected** during planning: it canonicalizes a *colored graph* by wiring and cannot see the TPM (so AND/XOR nodes with identical wiring would be wrongly identified), and its only advantage is on graphs far larger than n! enumeration handles — a regime Φ never reaches (Φ is O(2ⁿ), so n ≲ 8 where n! ≤ 40320). **The open principle is resolved:** the per-direction asymmetry is *not* a bug in φ but a **reducible-system-only tie-break determinism issue** — the per-`(cause,effect)`-pair φ table is provably permutation-symmetric, and when every pair ties at φ_s = 0 the system MIP is non-unique, so the state-tie cascade's enumeration-order fallback was label-dependent. Fixed with a `canonical_state` Determinism tie-break at the IIT 4.0 SIA fallback (fires only on the residual φ_s=0 tie, and only for full-substrate systems — proper-subsystem reducible ties keep enumeration order; irreducible-system values are unchanged, and no golden drifted). Un-xfails `test_sia_per_direction_phi_multiset_symmetric`; `test/test_automorphism.py`. Case (b) stays deferred post-2.0 — CES completeness on complexes is refuted at n=3 (see CES-completeness search above), so substrate isomorphism is not necessary for CES equality (and residual ties in a selected CES can split under relabeling); a general CES-isomorphism solver remains post-2.0 research.
- **P6b — graphillion removed (not ported to OxiDD) — landed (2026-06-18).** The plan was to reimplement the `setset` family algebra behind a `ZDDFamily` Protocol with OxiDD as default. A pre-design spike (`experiments/p6b_spike/`) changed the conclusion: the ZDD is **not load-bearing**. graphillion's only use was the *concrete* relations candidate generation (`relations.py::_combinations_with_nonempty_congruent_overlap` via `powerset_family`/`union_powerset_family`), which `all_relations` builds and then *fully enumerates* into a `MapReduce` — so the ZDD's symbolic compression is never exploited. The family it produces is exactly the set of distinction-combinations sharing a common purview unit, i.e. `combinations_with_nonempty_intersection` over each distinction's purview-union. **Spike findings (seed 20260618):** byte-identical candidate families on every real network (basic/xor/residue/grid3) and across a synthetic sweep up to 4.6M combinations; pure-Python is *faster* up to ~10⁵, ties to ~10⁶, and the ZDD pulls ~2.7× ahead only at the maximal dense 5-unit case (4.6M combos, 25s vs 68s) — an irrelevant regime, since there generation time is noise against millions of φ evaluations and the code uses `AnalyticalRelations` instead. **OxiDD rejected:** its Python ZBDD bindings expose the boolean algebra but lack enumeration, `set_size(k)`, and list-construction — the three operations this code needs — so a port would swap one C-extension dependency for a younger one *and* write nontrivial ZDD code, to preserve a structure the spike proved unnecessary. **Landed:** a lazy depth-first `combinations_with_nonempty_intersection` (prunes a subtree the instant the running intersection empties — sound because intersection is monotone; streaming, O(depth) memory) with `_by_order` reimplemented as a thin grouping over it; relations rewired to it; the graphillion wrappers, the `Graphillion>=1.5` dependency + `[tool.uv.sources]` git override, and the graphillion no-GIL deferral test all removed. The property oracle also caught a latent bug in the old enumerator (it ignored `max_size < 2`); the DFS fixes it (no real caller hit it). Closes the last no-GIL gap (no C extension on the relations path — unblocking P6a's full no-GIL CI lane and P11's thread scheduler for relations) and drops the macOS `libomp` source-build, with **no new dependency**. Relation-count goldens (Fig 2/4/6/7) byte-identical. Spec/plan: `docs/superpowers/{specs,plans}/2026-06-18-p6b-remove-graphillion*`.
- **B7 — unified `PartitionAlgebra` — landed (2026-06-15).** P6 had already done the structural consolidation (every type under `_PartitionBase` with a universal `cut_matrix(n)`), so the remaining surface was narrow (and display was already thin functions in `fmt.py`). Added total `removed_edges()` (efficient per-type structural overrides, validated exhaustively against `cut_matrix` nonzeros) and derived `num_connections_cut()` on the base (deleting `JointPartition`'s Eq. 24 override — the derived `len(removed_edges())` reproduces it). Added the refinement **partial** order as named methods `refines()`/`coarsens()` (superset of severed edges) and a deterministic **total** order via `functools.total_ordering` keyed on the existing `lex_key` — kept distinct by design so a partial order never masquerades as `<`. Replaced the `except AttributeError: return None` fragility in distinction-φ normalization with explicit `None`-partition handling: the broad except was masking three cases (no-method — now impossible; `None` partition for null analyses — preserved; a sloppy `()` test placeholder — fixed), and real AttributeErrors are no longer swallowed. No computed value changes. Plan: `docs/superpowers/plans/2026-06-15-b7-unified-partition-edge-set.md`. *(Brainstorm B7.)*
- **B13 — eager config-combination validator — landed (2026-06-14, framework + measure↔version constraints).** A declarative `ConfigConstraint` registry (`pyphi/conf/constraints.py`) evaluated eagerly on `override`/`load_yaml` (gated by the new `infrastructure.validate_config` flag, default on), raising `ConfigurationError` naming the two conflicting fields + a concrete fix. The shipped constraint makes the existing reactive `check_measure_compatible` boundary eager: `mechanism_phi_measure` (all versions) and `system_phi_measure` (4.0 family) must be in the active formalism's `compatible_measures` — catching the headline `IIT_3_0 + INTRINSIC_INFORMATION` and `IIT_4_0 + EMD` cases. An enumeration test classifies every (version × compatible measure) pair. A rejected apply restores prior state (no half-applied config). Ships permissive/overridable (`validate_config=False`). **Two roadmap assumptions corrected by confirmation experiment:** (1) the `INTRINSIC_INFORMATION` cap is **not** inert in 2023 — it is keyed on the measure (`applies_ii_cap`), not the version, so `IIT_4_0_2023 + INTRINSIC_INFORMATION` correctly applies the cap (== 2026, verified) and is a valid config → **no** `II⟹2026` constraint; (2) the `EMD needs precision ≤ 6` and partition-scheme↔version constraints are **deferred** pending confirmation experiments (the preset comment itself hedges on EMD precision; encoding unverified constraints risks false rejections — exactly the hazard CLAUDE.md warns against). *(Brainstorm B13.)* **Both deferrals resolved (2026-06-18, seed 20260618 confirmation experiments, `experiments/b13_experiments/`).** (a) *EMD precision* — no constraint: under the POT backend (`ot.emd2`, exact network-simplex LP) the EMD noise floor is machine epsilon (`EMD(p,p)` exactly 0 over 5000 random pairs; symmetry residual 5.6e-16; deterministic) and IIT 3.0 phi is stable across precision 6–13 with an identical MIP, so the `precision: 6` pin is goldens-calibration, not correctness. (b) *Partition scheme × version* — the `system_partition_scheme_compatible_with_version` constraint landed: under IIT 3.0, 6 of 8 system schemes already raise reactively in `sia_partitions`, so the constraint mirrors that boundary eagerly via a new `compatible_system_partition_schemes` attribute on the formalisms (the single source of truth the reactive raise also reads); an enumeration test pins that the eager accept/reject matches real SIA compute-vs-raise for every scheme. IIT 4.0 computes a well-defined per-scheme phi for any system scheme (only `EDGE_CUT_BIDIRECTIONAL` diverged on the test net, by over-estimating from a restricted partition family), so it is left open (`compatible_system_partition_schemes = None`) — consistent with the version-agnostic mechanism scheme.
- **B16 — first-class `Complex` marker type — landed (2026-06-15).** `pyphi/models/complex.py` adds `Complex` (wraps a SIA + `is_maximal`, the selecting substrate, and `excluded`) and the lightweight `ExcludedCandidate` record `(node_indices, phi)`. `complexes()` returns `tuple[Complex, ...]` and `maximal_complex()` returns a `Complex` — a falsy null-object (`bool(...) is False`, `node_indices == ()`) when no system is irreducible, preserving the `.node_indices`/`.phi` reads `actual.py`'s `major_complex` path depends on. The exclusion postulate is now the named, always-on `validate.non_overlapping(...)` postcondition rather than an emergent property of the condensation loop. The condensation cascades are untouched: exclusion records are computed in an `_exclusion_records` post-pass over the already-materialized `sorted_sias` (each accepted complex records every overlapping non-accepted irreducible candidate; lightweight records avoid retaining the heavy SIA graphs). `Complex` exposes a curated surface (`.sia` escape hatch + delegated `.node_indices`/`.phi`, `OrderableByPhi`) and round-trips through `pyphi.serialize`. Advances ship-criterion #1 (every Greek letter a named type). Macro `complexes()` (its own `ComplexesResult`) is out of scope. *(Brainstorm B16.)*
- **B8 — `result.explain()`.** Unify the two divergent `ShortCircuitConditions` enums and add `.explain()` returning a typed tree of findings (which short-circuit fired and the offending quantity; for φ>0 the winning/runner-up partition, the φ-gap, the binding min direction, the driving mechanism/purview). The data is already computed and discarded; doubles as a stable test handle for asserting *why*, not just the value. Co-design with B15 + P14d `to_pandas`. *(Brainstorm B8.)*
- **B15 — `result.diff()` — landed (2026-06-16).** `a.diff(b)` on every top-level result returns a frozen, `Displayable`, `to_pandas`-able `ResultDiff`: signed Δφ (Δα for AC), a genuine-MIP-change-vs-co-optimal-tie-reshuffle flag (via `lex_key` over the tie set, which already encodes `EQUALITY_TOLERANCE`), distinctions/relations/account-links gained/lost/changed (keyed by mechanism / relata / direction+mechanism+purview), and config-diff attribution composing the landed `ConfigSnapshot.diff`. A shared `_diff_common(a, b)` computes the scalar deltas; per-type `_changes()` hooks contribute the element-level records (mirroring B8's `_findings()`/`explain()`). Comparison is pure — no recompute, no φ/α change. Cross-substrate diffs are allowed with a `substrate_note`; type mismatch raises `TypeError`; mechanism-level results and `Account` carry no `ConfigSnapshot`, so their `config_diff` is `{}` by design. One surprise vs the plan: RIA *does* expose `.ties`, so its MIP-change check uses the (more accurate) tie-set branch rather than the lex-key fallback. `pyphi/models/diff.py`; `test/models/test_result_diff.py` (coverage invariant over every result type + MIP-reshuffle invariant); plan `docs/superpowers/plans/2026-06-16-b15-result-diff.md`. Pairs with B8. *(Brainstorm B15.)*
- **B19 — CM/TPM connectivity-consistency validator (default-on) — landed (2026-06-15).** A directional, k-ary-correct check at substrate construction: `FactoredTPM.infer_cm()` (built on `infer_edge()`) infers the true edge set **per factor** — an edge `a→b` exists iff factor `b` is non-constant along input axis `a` — without materializing the joint, and `validate.connectivity()` rejects an **under-specified** CM (one omitting a real edge, which would be silently marginalized out in `get_inputs_from_cm` / `irreducible_purviews`, under-counting φ), naming the offending edge(s). **Over-specification stays legal.** Added `validate_connectivity: bool = True` to `conf/infrastructure.py` (joining the `validate_*` family), wired into `validate.substrate()`; default-on is a breaking-ish change, `validate_connectivity=False` opts out. **Key correction to the plan:** the legacy `JointTPM.infer_edge`/`infer_cm` (since deleted from `joint_distribution.py`) were **not** reused — they compare only source state 0 vs 1 (binary-only) and use exact `!=`, so they are **unsound for k-ary** substrates (the landed Gómez p53 net is ternary); B19's per-factor inference uses an absolute (`rtol=0`) precision tolerance so a small-but-real dependence is not swallowed. Cost `O(N²·factor_size)`, negligible vs φ. **Fallout — latent inconsistencies the tightened contract surfaced:** the `multivalued_k3k3_k4_sparse` golden fixture declared a 3-cycle CM but built dense random factors (self-inconsistent), so it was rebuilt with genuinely sparse factors honoring the cycle and its golden regenerated. The shipped `residue` example carries self-copying TPM columns on its input units C/D/E while its CM (matching the published diagram) omits those self-loops, marginalizing them to uniform effect repertoires — the intended input-unit behavior; a confirmation experiment showed removing the self-copy changes 896/2048 repertoires (the value depends on it), so the example is preserved exactly via a `@config.override(validate_connectivity=False)` decorator rather than altered. The reference/shape tests that deliberately pair dense factors with reduced/inconsistent CMs (`test_repertoire_reference.py`, `test_repertoire_kary_properties.py`, `test_actual.py::test_state_probability_strict_system`) opt out the same way. `substrate_generator` output stays consistent (its `cm = (weights != 0)` is always a superset of the functional edges). Self-loops are validated like any other edge (the input-unit idiom must opt out). Sibling to B13; advances "make illegal states unrepresentable." *(Brainstorm B19.)*
- **B20 — substrate ↔ networkx graph bridge — landed (2026-06-18).** `pyphi/graph.py` bridges the value types to networkx: `Substrate.to_networkx()` returns a node-labeled `DiGraph` (reusing the `nx.from_numpy_array` pattern from `visualize/connectivity.py`); `System.to_networkx()` adds per-node `state` and `in_system` attributes; `Substrate.from_networkx(graph, tpm)` reconstructs a substrate (topology from the graph, dynamics from the required TPM); `to_graphml()` and `to_adjacency()` (labeled DataFrame, P14d convention) export; and six thin networkx-wrapper topology helpers (`is_strongly_connected`, `strongly_connected_components`, `is_dag`, `simple_cycles`, `in_degree`, `out_degree`) returning node-index results. **The connectivity-inference decision is the central design point:** every graph-producing entry point defaults to `connectivity="inferred"`, using B19's `factored_tpm.infer_cm()` so that causally-inert edges the declared `cm` over-specifies are dropped — which matters because the topology questions (strong-connectivity, cycles → "is this a complex?") are only meaningful on the real causal graph. `connectivity="declared"` returns the declared `cm`. This composes with B19 in both directions: B19 guarantees `cm ⊇ inferred` (the inferred graph is always a clean subset), and `from_networkx` inherits B19's default-on rejection of an under-specified topology (the inverse footgun — silently marginalizing a real TPM edge → φ under-count). networkx loads lazily via a `DeferredNetworkX` (mirroring `DeferredPlotly`), so `import pyphi` never imports it; it stays in the `visualize` extra. Weights are out of scope (the substrate retains none — only a `substrate_generator` does), as are Bayesian-network / CPD / DBN semantics (→ N11) and igraph. `test/test_graph.py` (incl. the inferred-vs-declared phantom-edge test and a k-ary case); a lazy-import guard in `test/integration/test_lazy_imports.py`. Spec/plan: `docs/superpowers/{specs,plans}/2026-06-18-b20-substrate-networkx-bridge*`.
- **B21 — unified object display — landed (2026-06-15).** Shipped the `pyphi.display` package: a per-type `_describe()` returning a declarative description (`Description`/`Section`/`Row`/`Table`/`Inline`/`Nested`), rendered by pluggable ASCII (boxed-card) and styled-HTML backends, with a `Displayable` mixin owning `__repr__`/`__str__`/`_repr_html_`/`_repr_mimebundle_` and the single `repr_verbosity` read site. Every user-facing result type was migrated and `fmt.py` shrank 1168→530 lines (dead composers removed; value-formatters kept). The look — vertical cards, full readable labels, decimal-consistent numbers (6 sig figs, floats keep a decimal), collections as tables, and leaf rendering for embedded values like partitions — was settled with the user at a look-lock checkpoint; the HTML backend is genuinely HTML-native (header, key/value grids, real tables) and the `rich` backend is deferred behind the backend seam. The partition-display change required decoupling the golden harness's `canonical_partition` from `str()` (now the structural `cut_matrix`); no φ values changed. Tests in `test/test_display.py` (incl. a `Displayable`-coverage invariant + an SIA ASCII golden); plan `docs/superpowers/plans/2026-06-15-b21-unified-display.md`. **Post-landing polish (2026-06-15):** configurable collection-table truncation (`repr_max_table_rows`, default 50; `… N more` indicator + scrollable HTML); RIA/MICE label consistency (φ symbol, clean specified-state, probabilities as rows); rich partition cards (a `removed_edges()`-based severed-connections cut grid, concise shorthand retained for embedding via `concise_partition`); and cause/effect color-coding in HTML (`#D55C00`/`#009E73`) across SIAs, distinctions, state specs, RIA/MICE, AC, and directed partitions (ASCII unchanged). **Further polish (2026-06-16):** table tones now apply as inline `color` styles (the class-based tone lost to the more-specific `table.pyphi-table th` rule and to some notebook front-ends' table CSS, so purview-column headers rendered gray) and the account-link table colors its direction cells per-row; and `FactoredTPM`/`JointTPM` gained a rich state-by-node matrix-grid card (scrolling/overflow for large state spaces; binary → one `P(on)` column per unit, k-ary → one column per `(unit, next-state)` pair with the full conditional, columns labeled with node names when the TPM comes from a `Substrate`) plus an optional, lazily-imported `to_xarray()` (a `Dataset` of per-unit conditionals for the factored form, a `DataArray` for the joint) — the matrix display itself pulls in no xarray. `Substrate` and `System` were promoted from one-line leaves to rich cards (Substrate: connectivity grid + embedded TPM grid; System: per-unit state, units, background, applied cut, connectivity grid, and the background-conditioned cause/effect effective TPMs over the system's units — toned cause/effect, genuinely distinct from the substrate TPM for subset systems), the `CauseEffectStructure`/`PhiFold` cards embed a relations table, the SIA cards now embed the MIP as a cut-matrix grid, and the HTML backend renders symbol subscripts (`φ_s`, `φ_d`, `Σφ_r`) as real `<sub>` (ASCII unchanged); the ASCII renderer was fixed to widen a card for section labels longer than its body. Display verbosity now gates consistently across both backends — `LOW` = compact one-liner (leaf in HTML), `MEDIUM` = card without the expensive embedded TPM grids, `HIGH` (default) = everything — so a `System`'s conditioned cause/effect marginals (and a `Substrate`'s TPM grid) are computed only at `HIGH`. The RIA/MICE cards were reorganized into labeled sections (summary, MIP, Ties, Repertoire), the repertoire now renders as a styled distribution table (`Pr`/`Pr (cut)` columns) rather than ASCII, and a new top verbosity level `FULL` (3) adds the partition's cut-matrix grid to those cards and embeds the `SystemIrreducibilityAnalysis` flat into the `CauseEffectStructure` card (its sections appended as CES sections, consistent with how every other card embeds a sub-object — no nested boxes). **Original plan:** Object formatting has accumulated into spaghetti: one 1169-line `pyphi/models/fmt.py` (~50 flat `fmt_*` helpers, Unicode box-drawing, the `align_columns` workhorse), text-only, with `_repr_html_` on just 4 classes (the SIAs, `CauseEffectStructure`, `AcSIA`) via a bare unstyled `html_columns` table — every other result type has no notebook rendering. Delegation is inconsistent (`Relation`/`RelationFace`/`AcSIA` hand-roll their own boxed reprs bypassing `fmt`; some `__str__` return `repr(self)`; some define no `__str__`), and `repr_verbosity` is read in scattered places. Replace this with a **structured-description → multi-backend-renderer** pipeline: (1) each result type implements one `_describe()` hook returning a declarative description from a small layout vocabulary (sections, key-value rows — the generalized P11.87 `fmt_*_columns` pattern — side-by-side panels, tables, nested sub-descriptions), the single source of truth for *what* to show; (2) a renderer with pluggable backends turns it into output — **ASCII/Unicode** (always available; today's `fmt.py` primitives `box`/`header`/`align_columns`/`side_by_side`/`indent` survive as renderer internals), **styled HTML** for notebooks (replacing the bare table), and an **optional, lazy `rich`** backend (a `DeferredRich` mirroring `pyphi/deferred/deferred_import.py`'s `DeferredPlotly`) that renders `rich.Table`/`Panel`/`Tree` for styled terminal *and* notebook HTML in one path, degrading to ASCII/HTML when absent — no mandatory dependency; (3) a shared `Displayable` mixin supplies `__repr__`/`__str__`/`_repr_html_`/`_repr_mimebundle_` dispatching to `_describe()` + the active backend, removing per-class duplication and the `__str__`→`repr(self)` circularity; (4) `repr_verbosity` read in exactly one place. **Coverage:** every user-facing result type (3.0/4.0 SIAs, `CauseEffectStructure`/`PhiFold`, `Distinction`/`Distinctions`, `RIA`, `MICE`, `Relation`/`RelationFace`/`Relations`, partitions & cuts, `Complex`/`ExcludedCandidate`, `System`/`Substrate`/`Node`, `AcRIA`/`AcSIA`/`Account`, repertoires, state specs); the ad-hoc reprs and `DirectedBipartition` special-casing all route through the model. **Out of scope:** `pyphi/visualize/` (matplotlib/plotly *figures*) — a separate heavy-optional-dep concern, not inline object display. **Coordinated with P14d** (`to_pandas` consolidation) — the description model and the pandas export share one labeled-field extraction, though P14d owns the pandas surface. **Foundational for B8** (`result.explain()`) **and B15** (`result.diff()`) — both want `_repr_html_`/display and should plug into B21 rather than grow their own renderers. **Pre-freeze** (Wave 2): it defines the public repr/HTML surface P15 freezes. **Load-bearing risk:** many doctests across `pyphi/` and `docs/` plus `test/models/test_result_protocols.py` assert on repr/HTML content — the ASCII backend must reproduce current text output, or affected doctests/goldens are updated deliberately and reviewed as intended surface changes, not silently. Verify with `uv run pytest` (no path argument, so the `pyphi/` doctest sweep runs). *(Brainstorm B21.)*

### Wave 3 — Regression gate

- **P11.8 Tier 2 — benchmark rewrite + ASV-in-CI — landed (2026-06-22).** The `benchmarks/` suite predated 2.0 and no longer imported (`pyphi.Subsystem`, `pyphi.compute`, `BenchmarkConstellation`); the five museum modules were deleted and the suite rebuilt on the golden harness. A shared `test/golden/perf.py` holds the cProfile counting primitive, the canonical hot-frame list, and the fixture/grain dispatch, imported by the gate, the regen script, and the ASV suite (via a `sys.path` shim in `benchmarks/benchmarks/_fixtures.py`) so they cannot drift. **Wall-time (advisory, nightly):** `layers.py` benchmarks every golden fixture × {repertoires, mechanism_mips, phi_structure, sia}; `edges.py` (parallel-vs-sequential, cold-vs-warm cache), `micro.py` (EMD kernel), `actual_causation.py` (AC account); `asv.conf.json` points at `main`; `.github/workflows/benchmark.yml` caches results across runs via `actions/cache`, compares HEAD with the last distinct successfully benchmarked commit, and opens/updates a tracking issue on a detected regression. A missing or unrelated baseline falls back to the parent — never on PRs. **Counts (deterministic, blocks PRs):** `test/integration/test_perf_counters.py` asserts exact pinned call counts (`test/data/perf/call_counts.json`, regenerated by `scripts/gen_perf_counts.py`) for a bounded subset (each formalism × layer + k-ary + relations-heavy + AC); `counts.py` tracks the full zoo's counts nightly as ASV `track_*` metrics. The cProfile counts are exact and add no production overhead. *Moved ahead of P13 SP2 / P17 / P18* — it is the regression gate those hot-path items need (the class of gate that would have caught the 60–300× YAML-write slowdown). Supersedes P15 "Layer D".

### Wave 4 — Internal cheap wins *(anytime after their deps)*

- **P9.5 — math-fingerprint cache keys — landed (2026-06-27).** Label-free `blake2b-256` content fingerprints replace object identity as the cache key. `System._fingerprint` digests exactly the components `System.__eq__` compares (alphabet sizes + factor bytes + cm + state-as-indices + node/external indices + partition `removed_edges`), omitting `node_labels`/`state_space` labels; `Substrate._cm_fingerprint` digests connectivity alone. A reusable refcounted `ContentCache` (`pyphi/cache/content.py`) keys the repertoire kernel cache on the System fingerprint and `potential_purviews` on the cm fingerprint — so equivalent/relabeled systems and same-topology TPM-weight sweeps reuse results — and evicts a fingerprint's entries when its last live carrier is GC'd (prompt release preserved, plus cross-object reuse). A 256-bit digest (no slower than 128 under blake2b, <0.1% key overhead) keeps the accidental-collision probability below hardware-error rates. Surfaced and fixed a latent `MacroSystem` collision: it overrides `cause_marginal` to a separate field, so the inherited fingerprint conflated distinct groupings — `MacroSystem` now digests both derived marginals the kernel reads. Hypothesis invariants (relabeling collides + agrees; math difference separates), byte-identical goldens, and an unchanged perf-counter gate. Unblocks N4 (the disk cache reuses the digest). Spec/plan: `docs/superpowers/{specs,plans}/2026-06-27-math-fingerprint-cache-keys*`.
- **P6a — free-threaded CI lane + concurrent cache safety — landed (2026-06-27).** A blocking Python 3.14t lane runs the full suite with `PYTHON_GIL=0` (the suite is green free-threaded — 2790 passed — so no xfails; 3.14t is the target because `msgspec` ships free-threaded wheels for `cp314t` only, and the lane installs extras + pytest directly because the dev group's graphify tooling has no free-threaded wheel). The content cache is now thread-safe: `ContentCache.evict` iterated the live dict and crashed under the thread scheduler (`RuntimeError` swallowed in a weakref finalizer, eviction lost) — a reentrant lock now guards eviction and refcount bookkeeping with an atomic key snapshot, while the hot path stays lock-free and the hit/miss counters stay best-effort. A standard-lane guard pins thread-backend SIA ≡ sequential SIA. Spec/plan: `docs/superpowers/{specs,plans}/2026-06-27-p6a-nogil-ci*`.
- **Logging rework — silent by default — landed (2026-06-28).** PyPhi configured the **root** logger on config load and, with `log_file_level` defaulting to `"INFO"`, wrote a growing `pyphi.log` into every working directory — application behavior in a library. It now attaches a single `NullHandler` to the `pyphi` logger at import and does nothing else: no root-logger configuration, no console output, no file. Logging is turned on explicitly with `pyphi.enable_logging(level="INFO", file=None)` (a progress-bar-safe `TqdmHandler` on stderr, or a `FileHandler` when `file` is given; repeat calls replace and close the prior handler; `propagate=False` so records do not also flow into a host application's root handlers). The three `log_file` / `log_file_level` / `log_stdout_level` config options, their validators, and the `configure_logging` callback were removed; logging is no longer set through `pyphi_config.yml` (a breaking change for 2.0). Because the config snapshot and routing derive from the dataclass fields, the options also dropped out of the reproducibility snapshot automatically — correct, since logging is operational, not result-affecting. The `warnings`/`PyPhiWarning` system is independent and untouched. Spec/plan: `docs/superpowers/{specs,plans}/2026-06-28-logging-rework*`.
- **P11 — cluster backends — landed (2026-07-21).** `DaskScheduler` implements
  the full Scheduler Protocol against a user-connected `distributed.Client`
  (spec `docs/superpowers/specs/2026-07-20-dask-cluster-backend-design.md`), and
  the HTCondor-native batch surface landed as `pyphi.campaign` (sweep campaigns
  + scoped CES sharding with exact tie-preserving merges; smoke-tested at
  production scale on CHTC 2026-07-23). See the dashboard row for details.
- **Parallel engine unification — landed (2026-06-23).** Two coexisting map-reduce implementations were collapsed into one flat path: the one-shot `MapReduce` class was replaced by a `pyphi.parallel.map_reduce()` function over the Scheduler Protocol, all 10 call-sites migrated, the vestigial execution tree (`tree.py`/`test_tree.py` + the dead `branch_factor`/`max_*` kwargs and their config allow-list entries) deleted, and the ~5 duplicated helpers deduped. `config.parallel_backend` (thread/dask) is now honored from the public entry, where the class always used the process pool. Net ~900 lines removed; result-preserving (N2 + goldens + perf gate). The Scheduler-facade migration the Protocol was built for in P11 but never finished. Prerequisite for B18. Spec/plan `docs/superpowers/{specs,plans}/2026-06-23-unify-parallel-engine*`.
- **ASV nightly build fix — landed (2026-06-23).** The managed-environment build path the P11.8-T2 nightly workflow depends on had never run and was broken three ways: hatch-vcs failed to derive a version in a git-less build (`fallback_version`), asv's default `pip wheel -w` stranded the wheel in pip's cache (`build_command` → `python -m build -o`), and the managed env omitted the `emd` extra so the EMD microbenchmark failed to import (`install_command` → `[emd]`). All three fixed and verified end-to-end with a persisted local baseline.
- **B18 — adaptive parallel granularity — landed (2026-06-23).** Activated `ChunkingPolicy.size_func`. A pure `cost_balanced_partition` (`pyphi/parallel/chunking.py`) LPT-packs items into cost-balanced chunks by a cheap parent-side `size_func` weight, and the chunk count is floored at `num_workers`. **The floor is a general core-utilization win** (it applies on the default even-count path too): the coarse config chunksizes leave cores idle on medium workloads, and a one-off de-risk experiment confirmed flooring is a 2.8–3× speedup at every per-item cost with no overhead penalty in the realistic range — measured, not assumed. Cheap cost proxies wired at the heterogeneous sites: relations (`overlap×degree`), purview eval (`2^|purview|`), concept eval (`2^|mechanism|`). `size_func` is incompatible with `ordered=True` (it reorders items) and raises. Result-preserving (N2 incl. a forced-tiny-chunk concept test that exercises packing end-to-end, goldens, perf gate); a Hypothesis property test caught and fixed a mismatched-iterable-length bug. ROADMAP cost-formula note: the original `|potential_purviews| × alphabet-product` mechanism estimate was simplified to the cheap `2^|mechanism|` proxy (only relative ordering matters; N2 makes any proxy correctness-safe), and the homogeneous mechanism-partition site (`queries.py:118`) was intentionally skipped. Spec/plan `docs/superpowers/{specs,plans}/2026-06-23-cost-balanced-chunking*`.

- **B18 dispatch-gate follow-up — landed (2026-07-07).** The dispatch gate previously ran any workload at or below one `chunksize` sequentially, so the `num_workers` chunk-count floor never applied below that boundary (with the relations chunksize of 4096, 4,000 candidates ran fully sequential while 4,097 fanned out). A benchmark study (`benchmarks/b18_dispatch_gate.py`, raw results in `benchmarks/b18_dispatch_gate_results/`) measured both gates across the affected regime at six real map sites and found the profitable boundary is total estimated *work*, not item count: warm-pool parallel dispatch wins 3–4× for ~ms-scale items below one chunksize (purview MIPs, system partitions, complex SIAs — including reducible short-circuiting systems) and loses only when total work is tens of ms (µs-scale lazy relation construction, ~50 µs mechanism partitions). The gate now parallelizes whenever the chunker would produce more than one chunk: `sequential_threshold` is the sole dispatch gate, an explicit `chunksize` governs granularity only, and a cost-sampled chunksize still gates dispatch (it estimates the items per ~1 s of work, preserving the cost-aware sampled path). Per-level threshold defaults retuned to measured per-item costs: `parallel_partition_evaluation` 1024→64 (also unblocks IIT 3.0 cut sets, all below 1024 for n≲11), `parallel_mechanism_partition_evaluation` and `parallel_relation_evaluation` 1024→8192. The study's first run was confounded by a per-item `hash(repr(snapshot))` (~1.3 ms/item) in the process-scheduler worker wrapper — now computed once at wrap time, which alone made sequential relation-candidate evaluation ~250× faster; the gate decision rests on the post-fix data.

### Wave 5 — Surface freeze (P15, last surface-affecting work)

**Import-surface cleanup + B17 — landed (2026-06-24).** Retired the eager
`_import_submodules` walk (and its `_skip_import` hand-list): registries are now
populated by explicit imports of the seven registrant modules (the audit
confirmed all 53 decorator registrations are co-located with the registry they
populate), and public submodules resolve through a PEP-562 module-level
`__getattr__` that imports them on first attribute access — so `import pyphi` is
faster, no longer imports the whole tree, and no longer fails when an unrelated
submodule fails to import. A registry-contents test pins every registry's keys
so a dropped registrant fails loudly. **B17** landed in the same pass: removed
the unused `tblib`; deleted the unused `OrderedSet`/`HashableOrderedSet` types
(a sorted tuple is the better representation for units in purviews/mechanisms)
and dropped `ordered-set`; migrated `toolz` to `itertools.chain.from_iterable`,
`more_itertools.unique_everseen`, and `functools.partial`. Spec/plan
`docs/superpowers/{specs,plans}/2026-06-24-import-surface-cleanup*`.

**jsonify → msgspec serialization — landed (2026-06-25).** A typed `msgspec`-based `pyphi.serialize` package replaces the custom `pyphi/jsonify.py` JSON layer, which is **deleted** along with every per-class `to_json`/`from_json` hook (58 methods) and the tie-peer serialization contextvars. The new package: one frozen `msgspec.Struct` per result type in a tag-discriminated union (`serialize/schema.py`), centralized `to_schema`/`from_schema` converters keyed by type (`serialize/convert.py`), numpy arrays stored as their `.npy` bytes (`serialize/arrays.py`; base64 in JSON, raw in msgpack, `allow_pickle=False`), and a `dumps`/`loads` (bytes) plus `save`/`load` (path or file object, format inferred from the extension) API over a single top-level `format_version` with both JSON and msgpack from one schema. The cause-effect-structure schema is **normalized**: distinctions are stored once in a table and each relation references its members by index, removing the dominant redundancy of embedding every distinction in every relation. Tie-peer graphs (RIA, SIA, AcRIA, state-spec, CausalLink) are reconstructed on decode. Validated two ways: ~94 synthetic round-trip tests (every type, JSON + msgpack) and a one-time migration that loaded all 27 jsonify-format reference fixtures the suite consumes with the legacy serializer and asserted the new serializer round-trips each to an equal object in both formats — the migration's output is the committed new-format goldens (the old jsonify format remains recoverable from git history). Measured compaction on the rule154 phi-structure: 1.31 MB → 56 KB JSON (23×), 43 KB msgpack (31×). It is a **format break**: results saved in the old jsonify format must be recomputed (no standalone converter ships). The ergonomic loading surface also landed: path-based `serialize.save`/`load` with format inferred from the extension, top-level `pyphi.save`/`pyphi.load`, and `.save()`/`.load()` methods on the user-facing result types via a delegation-only `Serializable` mixin (`pyphi/serializable.py`); type registration is deferred to first use (`_ensure_registered`) so importing `pyphi.serialize` performs no domain imports; the redundant `substrate.from_json` loader was removed. *(Config-as-Struct and domain-level generative-relations compression stay deferred; the dead `validate_json_version` config option was subsequently removed.)* **`Analysis` registered (2026-08-03):** the type `pyphi.analyze()` returns was never given a schema, so the object a newcomer actually holds could not be saved — only its `.ces` component. It now round-trips under all three formalisms and carries `Serializable`. The reader also recognizes early IIT 3.0 documents with bare distinctions.

**Result persistence (2026-12-17).** Format 3 records one SIA inside the cause-effect structure, rejects contradictory earlier copies and reconstructs analyses under their recorded scientific settings. Local references retain ordered alternatives in IIT and actual causation, shared repertoire arrays in state families and one distinction table in standalone concrete relations. Both encodings support nonfinite result numbers and portable state labels. JSON and MessagePack readers use one lock to initialize their shared schema, then decode independently. Macro history entries retain their positional meaning on replay. The reader accepts format versions 1 and 2, whose omitted alternatives require recomputation. The disk cache includes the format version in its key. Checkpoint saves stage and close a sibling file before replacement. The experiment writers publish complete files under distinct names.

**Analysis settings and result reuse (2026-12-17).** Both IIT 4.0 versions share
evaluation code. The system measure determines which version a per-call override
records. Single-direction searches use only the requested side of a supplied
specified state. System-level readouts use the saved precision. Replaying a
snapshot reuses its frozen layers and validates any edits. Registry membership
checks no longer build missing-name diagnostics. [ASV benchmarks](benchmarks/benchmarks/analysis.py)
cover replay, overrides and structure construction with and without reuse.

Distinctions keep their settings and congruence state through slicing,
relabeling and serialization. In a 999-case check, reusing unfiltered
distinctions reproduced fresh structures across tied alternatives. Reuse
rejects known mismatches in settings, filtering state and relation membership.
Older files remain readable. Complex tie-breaking uses the original candidate
systems and their SIAs and computes each distinct structure's Φ at most once
per tied group. In a seeded check of 80 tied pairs with pinned background
conditioning, direct evaluation and the search now agree on all winners,
correcting 24 discrepancies. See [regression tests](test/test_analysis_settings.py).

**Test suite reorganized (2026-06-26):** `test/` now mirrors the `pyphi/` package layout — subpackage tests under `test/<subpackage>/`, cross-cutting/paper/golden/invariant tests under `test/integration/`, root-module tests at `test/` root, shared infrastructure (conftest, `example_*`, `golden/`, `data/`, `reference/`) unmoved. Pure relocation (four opaque filenames clarified); splitting mixed-formalism files (e.g. `test_big_phi.py`) was intentionally declined — relocation only, no re-carving. **Remaining P15:** the comprehensive **docstring sweep** (rewrite to final-state voice — project-stage markers already stripped and a keyword-driven narrative-removal slice landed; the exhaustive pass is folded into the [Documentation overhaul](#documentation-overhaul-20--iit-40) project); condense changelog fragments to first-encounter voice. `to_pandas` extend = **B21** (done). Open-PR triage **done** (2026-06-26 audit: every fix PR already resolved in 2.0, rest moot/superseded — see [Open PRs to Absorb](#open-prs-to-absorb); GitHub closes pending a maintainer).

**EMD backend → POT — landed (2026-06-14, ahead of the freeze).** Swapped the deprecated in-house `pyemd` for [POT](https://pythonot.github.io) (`ot.emd2`) behind `OptionalEMD`; the `pyphi[emd]` extra now installs `pot`. The exact-EMD cost is the unique optimal-transport optimum, so the backends agree to **machine epsilon** (≤2e-15 across 3600 random binary + k-ary cases; far inside the 1e-13 golden tolerance) — no golden regeneration or tolerance bump needed. Two divergences surfaced and were resolved: (i) POT returns NaN (divide-by-zero) on the empty/zero-mass case where `pyemd` returned 0 — guarded in `OptionalEMD.compute`; and (ii) the IIT 3.0 CES-distance EMD (`ces_measure="EMD"`) put a *negative* mass on the null concept when a partitioned constellation carried more φ than the whole (the signed-φ / "preventative cause" case), which `pyemd` tolerated out-of-spec but a correct OT solver cannot. Reformulated that construction to assign each side's φ deficit to its *own* null concept (both signatures non-negative, distance symmetric, identical to the old formula when `sum(d1) ≥ sum(d2)`); it **reproduces the prior golden value exactly** (`grid3` SIA φ = 0.020341). (scipy is not an option — its Wasserstein helpers don't take a general ground-cost matrix.) *Pre-existing, unrelated:* `test_invariants.py::test_cache_clearing_option` fails under one multi-file batch ordering on `main` too (global-cache test pollution) — not introduced here.

### Wave 6 — Post-freeze internal optimization *(internal-only; do not reopen the frozen surface)*

- **P17 — perf characterization (Wave A complete; Wave C closed; Wave B deferred out of 2.0, 2026-07-12).** Extend the cross-temporal benchmark beyond 5 nodes, find the interactive/batch size thresholds, characterize the mechanism behind the IIT 4.0 speedup, and exercise the 2026 ii-cap with non-zero φ. **Correction (2026-06-26):** the earlier "19–43× IIT 4.0 speedup" was a measurement artifact — it compared pre-refactor `phi_structure` (full structure) against post-refactor `sia` (system-φ only). The de-confounded, like-for-like result is a **~18–20× faster SIA partition evaluation and ~2× faster CES**, driven by the `core/repertoire_algebra.py` kernel rewrite; the cap variant is computationally free. The hot-path config-behavior sweep (`config_sweep.py`) found no documented-versus-actual mismatch and confirmed both pre-2.0 config bugs are fixed (`PARALLEL=False` now truly disables subprocesses via the `parallel_kwargs` global gate; incompatible version/measure combinations raise a clean `ConfigurationError` instead of a raw crash). A seeded 6–7 node Ising generator (`harness._synth_system`, ferromagnetic coupling so the all-off state integrates and the SIA runs the full search rather than short-circuiting) plus committed fixtures land the Part 3 construction; n=6 sizing is ~24 s/trial profiled and the partition count grows ~7.8×/node, so n=7 is batch-only and deferred to the lab server. Wave C (one targeted optimization) is closed with a negative result — no bounded ~1-week win, since the ~18× gain is already realized by the repertoire-algebra rewrite (the remaining lever is the larger N5 Rust-kernel item). The Wave B 6–7 node server matrix is **deferred out of 2.0** (measurement-only, blocked on lab SSH; see the deferred table). `benchmarks/iit_3_vs_4/README.md`.
- **P18 (+B6) — sparse / treewidth-dispatched exact inference — regime-limited negative result, then cause side landed (2026-07-06).** Task 1 (confirm the bottleneck binds) ran on the seeded 6-node sparse ferromagnetic Ising fixture (density 0.35, seed 6001): a **full-substrate** IIT 4.0 SIA spends ~94% of wall time in the partition search (`evaluate_partition` over the full `DIRECTED_SET_PARTITION` set) and ~6% in `_cause_marginal_factored`. The inversion is **recomputed for every partition of the cut system** (7,897 calls for 7,896 partitions) and builds `pr_joint` over the **full substrate** dimensions, which splits the conclusion by regime. (1) *Full-substrate systems* (system = substrate): growing the system multiplies the partition count ~7.8×/node while the joint grows only `aⁿ` (2×/node binary), so the inversion share shrinks as the analysis grows — the bottleneck does not bind, and no junction-tree inference was built for 2.0. (2) *Fixed system in a growing substrate* (the standard workflow): the search size is constant while each per-partition inversion grows `aᴺ` with substrate size `N`; measured shares for a 6-node system are 6.2% (`N=6`) → 8.2% (`N=8`) → 10.3% (`N=10`) → 17.1% (`N=12`), extrapolating to parity with the search near `N≈16`. **Resolution (2026-07-06): the cause side landed** — `apply_cut` shares/materializes the partition-independent marginals (one inversion per SIA) and `_cause_marginal_factored` is a greedy sum-product contraction over the factored dependence structure (no `aᴺ` joint; post-fix shares ~0% in every measured regime). See the dashboard row and `docs/superpowers/specs/2026-07-06-reduced-cause-inversion-design.md`. Runner + raw profiles: `benchmarks/iit_3_vs_4/p18_inversion_share.py`, `results/p18_inversion_share_seed6001.json` (pre-fix), `results/p18_inversion_share_seed6001_post_reduction_v2.json` (post-fix). **Correction (2026-07-06):** an earlier version of this note described the run as `n=7` on `synth_n7_sparse` with a share that "shrinks toward zero as `n` grows"; that fixture was not strongly connected (its SIA short-circuits with `NO_STRONG_CONNECTIVITY` and never enters the partition search — the generator now redraws seeds until strongly connected), and the shrinking-share argument holds only in the full-substrate regime. *(This was the sole "P18"; the cluster-backend deferral that once shared the label is folded into Wave 4 / P11.)*

### Wave 7 — Exploration builds *(2026-07-07 explorations; see `docs/superpowers/specs/2026-07-08-exploration-synthesis.md`)*

The synthesis (§4a) scheduled the exploration builds into 2.0 as one deliberate,
batched reopening of the frozen surface. The Wave-1 builds have landed — see the
dashboard rows for the relations query surface, selection-margin reporting,
complex unification, CES algebra operations, the uncertainty pipeline,
`pyphi.landscape`, and the macro-construction intermediate cache. The open
remainder, each with its gate verdict:

- **Anytime certified Φ bracket** *(resolved negative — not built)*. The
  partial-distinction bracket was designed, built, and confirmed by experiment
  (`experiments/certified_bracket_experiments/FINDINGS.md`): the Approach-A
  bracket is **sound** (0 violations over 5570 truncation points on 624
  systems) but **useless for early-stopping** — median fraction of distinctions
  that must be computed before the interval closes to within 2× of the true Φ
  is 1.000, because a single un-evaluated distinction inflates the width from a
  median 0.21× to 34.7× via the exponential incidence term `g(|𝒵(o)|)`. It
  closes only when the CES is complete, where the exact state-keyed identity
  (`experiments/so_certificate_experiments/FINDINGS.md`; index-keying proven
  unsound, so state-keying is mandatory) already gives Σφ_r in O(|D|·n) and
  supersedes it. Approach B (density-budget LP) is not pursued — the looseness
  is in the incidence count, which a mass budget cannot cap. No
  `bounds.py` change from the bracket itself. *The measured-certificate
  remainder landed 2026-07-19* (spec
  `docs/superpowers/specs/2026-07-19-measured-bound-design.md`):
  `sum_phi_relations_measured_bound(distinctions)` and
  `big_phi_measured_bound(distinctions)` in `formalism/iit4/bounds.py` —
  the Eq 14 linear-program maximum on the measured per-atom profile plus
  the exact Eq 9 self-relation sum, certified with no binary-units or
  measure domain guard (the theorem is combinatorial over the relation
  formula; state-keying mandatory per the index-keying unsoundness
  witness). ~128× tighter than `GENERAL` on grid3; soundness, dominance,
  k-ary, and Hypothesis property tests in
  `test/integration/test_bounds.py`. This also discharges triage item M3.
- **ii-gated grain scheduling** *(landed 2026-07-19; certified arm only)*.
  Built per `docs/superpowers/specs/2026-07-19-ii-gate-design.md`: a lazy
  `gated_exclusion_cascade` in `pyphi/condensation.py` forces exact φₛ only
  when a candidate's intrinsic-information ceiling reaches the tier being
  resolved (certified skips on coverage overlap; ties never gated; runtime
  soundness check), plus the Eq. 16 competitor gate and a `prune` keyword on
  the five evaluating entry points — `"certified"` automatically under a
  measure with the Eq. 23 cap, `ConfigurationError` under GID (the refuted
  arm; the n=2 witness ships in the test suite as a permanent guard). Gated
  candidates appear in `records` and exclusion records with their ceiling
  (`phi=None`). Results are proven identical to full evaluation (equivalence,
  disjoint-complex, tie, determinism, and Hypothesis property tests), with
  one documented sub-tolerance tier-anchoring boundary (spec §4). **Honest
  measured bite** — far below the exploration's scalar-incumbent projection
  (which was unsound in general and used uncapped 2023 values): worked
  example, default bounds 1/80 candidates gated (wall parity, 0.47 s both);
  EXHAUSTIVE mappings 5/120 gated (~15% faster). Most evaluations happen
  during unit derivation where Eqs. 15-16 require exact φ_V, and the 2026 cap
  lowers the winner ceilings are compared against (0.207 vs 1.004), so the
  gate pays only in sweep-heavy regimes; it never costs (ceiling state is
  passed back into `sia`).
- **Landscape optimizer driver** *(landed as `pyphi.optimize`; dashboard row)*.
  Gate **passed**: the n=5 roughness replication ran
  (`experiments/substrate_landscape_experiments/FINDINGS.md`) — signed normalized
  φₛ stays empirically smooth across MIP switches, so the optimizer ships
  population-first (`scipy.optimize.differential_evolution`, seeded, per-evaluation
  trajectory saved). The gate caveat — the smoothness is of the objective value
  only, and selection identity flips between near-tied set partitions at
  single-grid-point frequency — is honored by construction: the driver reads only
  the scalar objective and never branches on a MIP identity.
- **Relations follow-ups** *(a + b landed 2026-07-12; c landed 2026-07-18)*.
  (a) **Landed** —
  `pyphi/visualize/projection/__init__.py` renders `AnalyticalRelations` via
  `strongest(k)`, sizes nodes from the closed-form per-distinction Σφ_r
  (`Relations.sum_phi_by_distinction`, cap-independent), and reads the exact
  closed-form degree spectrum for the spectrum view; a general visualization
  how-to (`docs/howto/visualize.md`) covers the whole `pyphi.visualize` surface
  with interactive figures. (b) **Landed** — `CauseEffectStructure.diff`
  (`pyphi/models/ces.py`) reports relation statistic deltas (Σφ_r, count,
  per-degree) on every backend, keeping per-relation gained/lost where the
  relations are enumerable.
  (c) **Landed (2026-07-18)** — `ANALYTICAL` is the default
  `relation_computation` (`conf/formalism.py`; spec
  `docs/superpowers/specs/2026-07-18-analytical-relations-default-design.md`).
  `ces.relations` is a closed-form summary by default; plotting renders the
  strongest 1000 relations when the set is not enumerable
  (`DEFAULT_MAX_ANALYTICAL_RELATIONS`); matching materializes analytical
  summaries on first use (`Perception._relations`); tests that enumerate
  individual relations pin `CONCRETE` explicitly, with unpinned default-path
  coverage in `test/test_analytical_default.py`. The flip surfaced and fixed a
  latent gap: `AnalyticalRelations`/`AnalyticalFoldRelations` compared by
  identity — they now have value-based `__eq__`/`__hash__` (exact type +
  distinctions, plus order-normalized seeds for folds), restoring CES
  equality, serialize round-trips, and disk-cache hits under the default.
  Presets deliberately carry no `relation_computation` (a computation-strategy
  knob, not formalism-defining), so `analyze`/`sweep` inherit the flip.
- **Theory ledger remainder** *(research / 2.x)*: the TV-distance → φₛ lemma
  (would enable a hard τ-cap in grain search); the macro ceiling extension and
  m=1 singleton correction (the `bounds.py` certificates currently exclude
  `MacroSystem`); fold-content optimization heuristics (supermodular);
  the IIT 3.0 error-certificate decision — a transport-level bound, or an
  explicit ruling that 3.0 gets no certificate (not yet decided);
  distribution-over-structures summaries (label-switching/matching); and the
  quantum-object question (whether the mechanism-level unification extends to
  the quantum object or forks again).

### Documentation overhaul (2.0 / IIT 4.0)

A first-class documentation project, distinct from the minimal docs slice baked
into P15 (which is only "rebuild the Sphinx site + docstring cleanup + an
architecture guide"). The goal is to make the documentation a full-fledged,
comprehensive resource for 2.0 and IIT 4.0, rather than an API dump regenerated
against a renamed surface. Scope:

- **Web-docs tooling overhaul.** ✅ Landed. The Sphinx build itself was
  modernized — pydata-sphinx-theme + myst-nb, a build-time recursive
  autosummary API reference against the 2.0 module layout, executable MyST
  pages, doctest-in-CI, and a fixed readthedocs build — so the site is
  maintainable, not just rebuilt once.
- **Non-docstring narrative content, current for 2.0 and 4.0.** ✅ The IIT 4.0
  **theory narrative landed**: an eight-page section under `docs/theory/`
  (distinctions, relations, system integration, the
  `Substrate → System → formalism → φ-structure` layering, the paper-to-code
  map, formalism versions, conditional independence, IIT 3.0), computation-driven
  and grounded in one build-time-executed worked example, with equation
  citations to Albantakis et al. 2023 and the 2026 ii-cap paper all
  paper-verified. Design/plan:
  `docs/superpowers/specs/2026-07-08-theory-narrative-design.md`,
  `docs/superpowers/plans/2026-07-08-theory-narrative.md`. Task-focused usage
  walkthroughs — the **tutorials & how-tos sub-project** — ✅ landed: a
  getting-started walkthrough, five tutorial pages (cause-effect structure, a
  complete XOR worked example, macro, actual causation, and the paper-supplement
  notebook), and seven how-to guides, all executable MyST verified at build
  time. Design/plan:
  `docs/superpowers/specs/2026-07-08-tutorials-howtos-design.md`,
  `docs/superpowers/plans/2026-07-08-tutorials-howtos.md`.
- **Example notebooks as a curated teaching set.** ✅ Landed.
  `docs/examples/IIT_4.0_demo.ipynb` — the published IIT 4.0 paper supplement —
  is faithfully updated to the 2.0 API in place at its exact path (so the
  paper's Colab link still resolves), reproducing the paper's numbers on the
  paper's own example systems, and is surfaced through the Tutorials section by
  `docs/tutorials/iit-4.0-demo.md`. Retiring the last `.rst` example/config/
  tie-breaking pages, de-substituting `conventions.rst`, and deleting the
  `rst_prolog` block completed the removal of substitution markup from the docs.
  A later addition: the `frog_example` print-demo was refactored into reusable
  `frog_substrate`/`frog_transition` builders plus a `causal-reductionism`
  tutorial reproducing Grasso et al. (2021).
- **Migration guide.** ✅ Landed. `docs/migration/migration-2.0.md` documents
  every API change for existing users (the renames, `compute.*` → `analyze`, the
  formalism dispatch and changed default, the layered config, and the
  serialization format break), topic-organized with [1.x]/[4.0-branch]/[both]
  audience tags and verified 2.0 snippets. Design/plan:
  `docs/superpowers/specs/2026-07-08-migration-guide-design.md`,
  `docs/superpowers/plans/2026-07-08-migration-guide.md`.
- **Final-state docstring sweep.** ✅ Landed. Every `pyphi/**` docstring
  rewritten in final-state voice — what the thing *is*, not what it was or how
  it was built — in uniform NumPy style (Google sections converted,
  `napoleon_google_docstring = False` enforcing it), with substitution markup
  replaced by Unicode symbols and paper-verified literature citations added.
  Ran as a 20-batch two-stage (rewrite + independent accuracy-verify) pass.
  Code-level bugs and unconfirmed docstrings it surfaced are recorded in
  `docstring-sweep-findings.md` for separate follow-up (not fixed in the sweep).
  Design/plan: `docs/superpowers/specs/2026-07-08-docstring-sweep-design.md`,
  `docs/superpowers/plans/2026-07-08-docstring-sweep.md`.

All five sub-projects have landed, so this overhaul is complete. It absorbed the
docs bullets that were scattered through P15 (the "Remaining P15" line, the
archive's "Sphinx site rebuilt" / "docstring cleanup pass" / "migration guide" /
"demo notebook rewrite") and is the home for ship-criterion #5, now discharged.

### Ship criterion for 2.0

The release is gated on completing the roadmap, not a partial ship — every ⬜/🟡 dashboard item lands, with one remaining contingent resolution: P14b's perception-maximized projection may remain open research. (P13 SP2's bite-rate study has run — the certified bounds do not prune in their valid domain — so no search-integration pruning ships; the bounds module + B1 assertions are the P13 deliverable.) Concretely:

1. Every Greek letter in Albantakis et al. 2023 (+ the 2026 ii-cap) maps to a named runtime type (the "mathematician's acceptance test").
2. Goldens (fast + slow) green; Hypothesis suite green at default seed and on the 1000-run nightly; `test_actual.py` **and** `test_macro_system.py` unskipped; perf budget green; **no parallel-only golden left silently skipped** (the loky intermittent resolved or made a loud xfail).
3. Public surface frozen: jsonify retired for msgspec; layered YAML auto-load (legacy flat YAML rejected with a rename map); `_conf_legacy` gone; `cause_tpm`/`effect_tpm` renamed; no `TODO(4.0)` / `TODO(nonbinary)` and **no project-stage markers** (`P`-numbers, "Phase A") surviving in `pyphi/`.
4. `import pyphi; pyphi.examples.basic_system().ces()` runs clean (no internal `DeprecationWarning`); version namespaces are `pyphi.iit4_2023` / `pyphi.iit4_2026` (no bare `pyphi.iit4`).
5. Sphinx site rebuilt ✅; `docs/migration/migration-2.0.md` ships ✅; the tutorials and how-tos ship ✅ — the documentation overhaul is complete (see the dashboard row).

**Out of 2.0** (genuine blockers): P14c, P16, the AC default-flip, and P11.95c case (b) implementation — see the dashboard.

---

## Wishlist / candidate new directions

New ideas surfaced by the 2026-06-13 audit (the roadmap "started as an engineering overhaul and wishlist", so formalism-level and algorithmic ideas are in scope). **Most have since landed (N1, N2, N4, N7, N8, N9, N11 — see the dashboard and the per-item annotations below).** The rest are candidates for 2.x or for folding into the waves above.

*Correctness & rigor:* **(N1)** a comprehensive **paper-reproduction acceptance suite** as a CI gate — every worked example (IIT 4.0 Figs 1/2/4/6/7, Marshall 2024, AC 2019 Fig 11, Gómez p53) with pinned values, *including a network that exercises the 2026 ii-cap with non-zero φ*. **(N2)** a standing **`parallel ≡ sequential` Hypothesis invariant** in CI (the loky bug shows results can silently diverge/crash). **(N3)** Recurring **mutation testing** covers the focused scientific functions and a weekly package survey.

**Follow-up — k-ary support for the matching/triggered-TPM path** *(recorded 2026-07-16 by the precondition-guards fix; open)*. The clamp-then-noise construction (`pyphi/matching/triggered_tpm.py`) is built on the binary state-by-node representation — the ON-probability slice, `(2,)*n` step-TPM shapes, the binary state-by-state conversion, and little-endian state decoding — so non-binary substrates are rejected at the entry points (`build_triggered_tpm`, `PerceptualSystem`) as a current implementation limit, not a theoretical one. Generalizing requires reworking the construction onto explicit-alphabet per-node distributions and mixed-radix state indexing (the k-ary primitives exist in `pyphi.core.tpm` and `pyphi.utils`), plus confirming the matching formalism's definitions carry over unchanged.

*Performance / algorithmic:* **(N4)** a **disk-backed result cache** keyed on the P9.5 math-fingerprint, so notebook re-runs and paper reproductions skip recomputation. **(N5)** elevate the "**Rust/PyO3 kernel**" aside to a concrete, P17-gated item for the partition-enumeration + repertoire inner loops — the one lever that touches the O(2ⁿ) floor caching can't. **(N6 — landed 2026-07-11)** a **lazy / top-K relations mode** (relations are the n≥6 bottleneck that OxiDD + analytical folds only partly address). The 2026-07-07 relations exploration (`docs/superpowers/specs/2026-07-07-relations-without-materialization-design.md`) settled the design — the relation set is a deterministic view of a linear-size summary; exact/top-K/sampling query tiers verified at Fig-6D scale — and its query surface is landed on ``pyphi/relations.py`` (closed-form moments/degrees/histogram/binding/faces, lazy top-K ``strongest()``, seeded sampling, bounded ``materialize()``), discharging this item together with N24.

*API ergonomics / usability:* **(N7 — landed)** one high-level **`pyphi.analyze(substrate, state, formalism=…)`** entry point. **(N8)** a full **provenance stamp** on every result (pyphi version, git sha, seed, wall-time) extending the P10 config snapshot. **(N9 — landed)** the unified labeled-export (`to_pandas`/xarray) story — already a P14d follow-on, elevated because it interlocks with the freeze. **(N11 — landed)** **Bayesian-network / dynamic-BN interop** — render a substrate as a **2-timeslice DBN** (nodes_t → nodes_{t+1}) where the TPM becomes CPDs, enabling pgmpy / d-separation / Markov-blanket workflows. The static-BN view is **unfaithful** — substrates are cyclic by construction (feedback/self-loops); the 2-TBN unrolling is the correct acyclic target. Builds on B20's topology bridge.

*Maintainability:* **(N10)** this restructuring + the AGENTS.md/ROADMAP maintenance protocol — the meta-fix that prevents the drift this audit cleaned up.

### 2026-06-13 brainstorm sweep — ranked candidates (B1–B18)

> Generated by a six-lens idea sweep (formalism / algorithm / dependency / performance / API /
> correctness) + a synthesis pass that deduped against every P-item and N1–N10 (14 near-duplicates
> dropped, each mapped to the roadmap item it overlaps). Ranked by value × leverage × novelty,
> weighted toward formalism/algorithm depth. **Scheduled into the waves (2026-06-13):** B1/B4/B5/B9 → Wave 1; B7/B8/B13/B15/B16 → Wave 2;
> B18 → Wave 4; B17 → Wave 5; B6 folded into P18 (Wave 6). The remaining B-items stay 2.x / research
> candidates (B2/B3/B10 are P17-gated — build only the lever P17's profiling says will pay). Disposition tags: `2.0` (fold-into-2.0 candidate) · `2.x` · `research` · `quick-win`.

**Key insight:** `pyphi/formalism/iit4/bounds.py` (the landed Zaeemzadeh module) is the most
under-exploited asset in the codebase — the roadmap only uses it to *prune* (P13). It can also be a
runtime correctness oracle (B1), a B&B search driver (B2), and a magnitude bracket complementing
precision analysis (B9). Other themes: differential/paired verification across the 5+ formalisms as
the dominant correctness strategy (B1/B4/B5/B9/B14); the 2026 ii-cap as the central un-falsifiable
blind spot (B4); exact algorithmic attacks on the combinatorial floor that caching can't touch
(B2/B3/B6/B10/B11); cut-aware structural reuse keyed on what a cut actually changes (B3/B7/B18);
making implicit theory objects named, checkable runtime types (B7/B8/B16).

- **B1** — Runtime bound-certificate assertions. *`2.0`.* Wire the certified bounds (`|M||Z|`, `N(θ)`, `n(n-1)`, Σφ) as live assertions at the ~4 result-construction sites behind a debug/CI flag; any over-large φ is a proof of a formalism bug (zero false positives in the certified domain). Distinct from P13 (compute/prune) and N1 (pins values).
- **B2** — Branch-and-bound MIP search. *`research`.* Replace the exhaustive min-over-partitions reduction with an incumbent-driven B&B (order by ascending `num_connections_cut`, prune by certified bound), gated by byte-identical shadow-equality. Finer-grained than P13 SP2's candidate-skipping.
- **B3** — Cut-decomposed repertoire reuse. *`research`.* Re-key the kernel cache on `(substrate, base_state, severed-edges-touching-purview, mechanism, purview)` so a repertoire unchanged by a cut is computed once per SIA, not once per partition. Orthogonal to P9.5/N4 (surfaced in 3 lenses).
- **B4** — 2026 ii(s)-cap oracle + cap-biting generator. *`2.0`.* From-scratch differential reimplementation of `min(φ_uncapped, i_diff, i_spec)` + a search constructing the small TPM where the cap strictly binds with non-zero φ (golden asserts 2026 < 2023). Closes the cap's un-falsifiable blind spot; yields P17/N1's cap-biting network.
- **B5** — Cross-formalism / pre-refactor differential testing. *`2.0`.* Paired tests asserting cross-formalism invariants (`2026 ≤ 2023`; 3.0/4.0 agree on reducibility) + a byte-match against the `b3aaa3e5` pre-refactor oracle; elevates the cross-temporal benchmark from perf to a correctness gate.
- **B6** — Junction-tree / treewidth-dispatched exact inference. *`research`; cause side landed 2026-07-06.* The cause-inversion half is done: `_cause_marginal_factored` evaluates IIT 4.0 Eq. 4 as a greedy sum-product contraction (variable elimination) over the factored TPM's dependence structure, restricted to system-unit outputs, with `apply_cut` sharing the partition-independent result across the partition search (see the P18 dashboard row). What remains research is the *general* junction-tree machinery: belief-propagation marginals covering effect repertoires + unconstrained-forward averages, and reuse of a compiled tree across queries. Note the standing ceiling: `FactoredTPM` factors carry all N input axes, so substrates cap at 63 units (numpy's 64-dim limit) — see the reduced-dimension factor storage item below.
- **Reduced-dimension factor storage (lifts the 64-dimension ceiling).** *Landed in `FactoredTPM` (2026-12-08); `Substrate`/`System`/`Node` still cap at 63 units.* `FactoredTPM` now stores each unit's factor compactly over its parent axes in an owned read-only buffer (`compact_factor(i)`, `from_factors(tables, parents)`, vectorized `row(state)`), lifting NumPy's 64-dimension array ceiling for `FactoredTPM` (100-unit sparse TPM builds in 15 ms; 63-unit row lookup 157× faster) and powering boolean-VE `validate.state_reachable` and compact factor tables. Threading compact parent-only factors through `Substrate`/`System`/`Node` and `_sum_product` remains for >63-unit substrates.
- **B7** — Unified `PartitionAlgebra` (directed edge-set `Cut`). *`2.0`.* Canonicalize every scheme's output as a directed bipartite edge-set with total `removed_edges()` / `num_connections_cut()`; kills the `except AttributeError: return None` φ-normalization fragility. Realizes the "unified partitioning" debt; highest refactor surface (pre-freeze).
- **B8** — `result.explain()`. *Landed (2026-06-16); see the dashboard row + archive.* Typed `Explanation` tree of findings (which short-circuit fired; for φ>0 the winning/runner-up partition and φ-gap on system SIAs, the binding min direction, the driving mechanism/purview) on every top-level result.
- **B9** — High-precision (mpmath/Fraction) cancellation oracle + condition-number guard. *`2.x`.* Sidecar exact recompute of `information_density`/GID/`intrinsic_information` + a `condition_number(p,q)` estimator + a Hypothesis battery on `p≈q` / 0–1-boundary pairs; opt-in warn when a φ's input is too ill-conditioned to trust `precision` digits.
- **B10** — Automorphism orbit-pruning of enumeration. *`research`.* Use the substrate's automorphism group (fixing `cm` AND the TPM up to relabeling) to iterate one representative per orbit in mechanism/purview/partition enumeration, expanding φ by the group action. Reduces the *count* of φ computations on symmetric nets; shares the pynauty dep with P11.95c but is a deeper application.
- **B11** — Vectorized / batched repertoire & partition kernels (+ optional JAX). *Partition-cohort kernels landed (2026-12-08); state-axis batching & $n \ge 11$ subset DP remain `2.x`.* Per-unit factor tables (`pyphi/formalism/iit4/_kernels.py`, `_system_mip.py`, `_mechanism_mip.py`, `_separable_mip.py`) evaluate entire IIT 4.0 system (up to 10u) and mechanism partition cohorts in vectorized NumPy with Dinkelbach separable bounds and self-certified fallback (`fig6d` SIA 34 s → 17 ms warm; `fig6d` CES 947 s → 12 s; `(8,8)` pair < 0.4 s; 64k–390k exact oracle checks, 0 mismatches). State-axis batching (`phi_over_states` / optional JAX) and an $O(4^n)$ subset DP for $n \ge 11$ system MIPs remain open sub-items.
- **B12** — `pyphi.Sweep` cartesian batch driver. *Promoted to `2.0` (see dashboard).* `sweep(substrate, states=..., subsets=..., formalisms=[...])` → a `SweepResult` with one tidy MultiIndexed DataFrame (`.df`) (φ, n_distinctions, Σφ_r, version) with raw results in `.results` and a `ConfigSnapshot`/seed per row. Co-design the row schema with P14d `to_pandas`.
- **B13** — Eager config-combination validator. *`2.0`.* A declarative registry of `ConfigConstraints` (EMD needs `precision≤6`; the cap is inert outside 4.0_2026; 3.0 + a 4.0-only system measure) evaluated on override/load + at compute entry, raising `ConfigurationError` with the two conflicting fields + a fix; an enumeration test forces every combo to be classified. Pre-freeze.
- **B14** — Matching analytic oracle + Monte-Carlo convergence/selection-bias cert. *Landed (2026-12-08).* `exact_matching()` computes exact expected matching over all $m^\ell$ sequences via the CDF-power + unique/shared split (0.29 s end-to-end at $m=256, \ell=2..20$; 2.6 ms expectation step), paired with a Monte-Carlo convergence test within 3 standard errors, `MatchingResult.standard_error`, window-pooled `subsequence_max`, and cancellation-free `triggering_coefficient` near $q=1$.
- **B15** — `result.diff(a, b)`. *Landed (2026-06-16); see the dashboard row + archive.* Structured `ResultDiff` (Δφ, genuine-MIP-change vs tie-reshuffle, distinctions gained-lost keyed by mechanism; relations gained/lost by full-object matching, so a φ-only change on a relation shows as one lost + one gained) composing `ConfigSnapshot.diff`; `Displayable` + `to_pandas()` on every top-level result.
- **B16** — First-class `Complex` marker type. *`2.0`.* `models/complex.py` wrapping a SIA + `is_maximal`, its exclusion set, and the selecting substrate; `complexes()` returns `tuple[Complex, ...]` and the exclusion postulate becomes `validate.non_overlapping(...)`. Advances ship-criterion #1 (every Greek letter a named type); pre-freeze (return-contract change).
- **B17** — Drop dead/micro dependencies. *`quick-win`.* Remove the declared-but-unreferenced `tblib`; replace `ordered-set` with a `dict.fromkeys` wrapper; audit the ~8 `toolz` sites onto stdlib/`more_itertools` (already a dep). Shrinks the install closure; fits the P15 import-cleanup wave.
- **B18** — Adaptive parallel granularity (analytic cost model). *`2.x`.* Activate the dormant `ChunkingPolicy.size_func` with an analytic per-item cost signal and bin-pack into equal-predicted-cost chunks instead of uniform timed-sample extrapolation; eliminates the straggler where one worker draws all the expensive items. Chunking doesn't affect results (guarded by N2).
- **Parquet as the convention for DataFrame disk outputs.** *`quick-win`.* The `parquet` extra supplies PyArrow for M12 result serialization. Adopt Parquet for standalone DataFrame outputs — benchmark aggregate tables, experiment scripts, and the provenance writer (M14) — replacing ad-hoc CSV, so dtypes and NaN survive and outputs interoperate with the wider Arrow ecosystem.

*Dropped as duplicates (14):* log-space repertoire algebra, low-rank TPM backend, SCC/modularity factorization, analytic/marginal-polytope specified-state search, four relation-face compaction variants, relation-hypergraph isomorphism, checkpoint/resume ledger, half-precision storage, pyemd→POT swap, numba JIT, `to_xarray()` cube, `config.profile()`, notebook gallery, partition φ-spectrum attribute — each folded under the existing P-item or N-item it overlaps (full mapping in the audit record).

### 2026-07-07 gap-analysis sweep — dimensions outside the engineering frame (N12–N24)

> The 2.0 roadmap is near-exhaustive *inside* its engineering frame (architecture, correctness
> testing, performance, serialization, display, config). The candidates below are whole
> dimensions outside that frame — surfaced by re-reading the roadmap against the codebase and
> the primary papers in `papers/`. Their common theme is **scientific reach**: the roadmap
> perfected the machine and largely did not ask what new science the rebuilt machine should
> enable. Dispositions: `2.x` · `research` · `quick-win`.

*Empirical grounding & rigor:*

- **N12 — Empirical TPM estimation.** *`research`; explored + minimal build landed.* The
  2026-07-07 exploration (`docs/superpowers/specs/2026-07-07-tpm-from-data-and-uncertainty-design.md`)
  settled the design, and the minimal build shipped as `pyphi.estimate` (see the "Uncertainty
  pipeline" dashboard row): per-row Bayesian counts model with a required causal-regime
  assertion. Remaining research: GLM/Ising fitting, state-binning/lag selection. Original scope: a `pyphi.estimate` surface turning an
  observed multivariate time series (binarized/discretized recordings) into a `Substrate` +
  `FactoredTPM`: maximum-likelihood transition counts, regularized / Bayesian estimators,
  state-binning and lag selection, with the inferred connectivity feeding the B19 consistency
  check. PyPhi computes Φ only on a hand-specified TPM; this is the missing path from the data
  a user actually has to a substrate. Interlocks with N13.
- **N13 — Uncertainty quantification on Φ.** *`research`; explored + minimal build landed.*
  Same exploration and build as N12: `phi_posterior(...)` ships the mixture over Φ
  (point mass at zero + conditional density; refuses bare-float coercion). The twin-substrate
  proof pins that observational data cannot identify the needed object — the regime assertion
  is an assumption, not an estimate. Remaining research: distribution-valued Φ threaded
  through result types; distribution-over-structures summaries. Original scope: propagate TPM-estimation error
  (N12) and stochastic-substrate variance into a sampling distribution over Φ/φ/α — a
  bootstrap over transition counts, or a posterior over TPMs mapped to a posterior over Φ — so
  a result carries a confidence interval rather than a bare point value. Extends the N8
  provenance stamp; generalizes B14's matching standard-error beyond matching.
- **N17 — External independent-implementation differential validation.** *`research`.* All
  differential testing today is internal or temporal (2.0 against its own ancestor, formalism
  against formalism). Add agreement against an independent IIT implementation through a shared
  golden-exchange format — the one correctness check self-differential testing structurally
  cannot provide.

*Interactive & dynamical analysis:*

- **N14 — Intervention / counterfactual API.** *Landed (2026-12-08).* `Substrate.intervene(...)`
  and `Substrate.lesion(...)` provide immutable, chainable perturbations preserving labels and
  alphabets, composing cleanly with `result.diff()`.
- **N15 — Dynamics ↔ Φ-structure over trajectories.** *Landed (2026-12-08).*
  `pyphi.analyze_trajectory` evaluates a time-ordered state trajectory with state deduplication
  (e.g. 10,000 steps over 2 unique states computes φ twice) and returns a `TrajectoryAnalysis`
  with `to_pandas()` and full time-indexed results.
- **N16 — Phenomenal-distance analysis surface.** *`2.x`.* Elevate the existing
  `measures/ces.py` CES-distance from an internal metric to a first-class tool: cluster and
  compare cause-effect structures across states and systems, and expose relational hypergraph
  statistics (degree distribution, relation motifs). Treats the Φ-structure, not the scalar Φ,
  as the object of study.

*Scale & operability:*

- **N18 — Tractability pre-flight / cost oracle — landed.** Both slices have landed: the
  grain-search cost pre-flight (`SearchBounds.estimate`, 2026-07-10; see
  `docs/superpowers/specs/2026-07-10-grain-cost-preflight-design.md`) counts what a
  `pyphi.macro.complexes` sweep would evaluate with no TPM construction, and the single-system
  pre-flight (`pyphi.estimate_analysis` in `pyphi/cost.py`, 2026-07-20) counts the full
  φ-structure workload — system partitions, purview evaluations, mechanism partitions — for a
  full, SIA-only, or CES-only analysis, scope-aware and state-independent, with a budget cap on
  the counting walk itself. The MCP `analyze` guard and the campaign admission checks consume it.
- **N19 — Long-horizon scaling narrative.** *`research`.* The relations exploration changes
  this story: the relation set is a deterministic view of a linear-size summary, so the n≥6
  relations bottleneck is a query-surface problem, not an enumeration problem (see
  `docs/superpowers/specs/2026-07-08-exploration-synthesis.md` §3g). The very-large-substrate levers —
  reduced-dimension factor storage (the 63-unit numpy-dimension ceiling), the Rust/PyO3 kernel
  (N5), batched/GPU kernels (B11), and the approximation framework (P16) — are parked
  independently. A single account of which compose, and in what order, to push past ~10 units.
- **N20 — Checkpoint / resume for long distributed runs.** *`2.x`.* A durable ledger of
  completed subproblems so a multi-day φ-structure computation is interruptible and resumable
  — distinct from N4's whole-result disk cache, which caches finished results; this checkpoints
  *within* one computation. (Reconsiders the "checkpoint/resume ledger" dropped above as a
  duplicate of N4; the two are not the same.)

*Formalism frontier (from the primary papers):*

- **N21 — Quantum IIT formalism.** *`research`.* A `formalism/quantum/` strategy under the
  `PhiFormalism` Protocol (Albantakis et al. 2023, "Computing the Integrated Information of a
  Quantum Mechanism"): density-matrix cause/effect repertoires with entanglement-aware causal
  marginalization and partitions, and a quantum intrinsic-difference measure (QID, from the von
  Neumann relative entropy). It reduces to the classical IIT 4.0 measure on classical-basis
  states, so it is a strict generalization, and a two/three-qubit reference implementation
  exists to validate against. Extends IIT's compositional causal analysis from classical TPMs
  to finite-dimensional quantum systems (quantum logic gates, entangled states).
- **N22 — Intrinsic differentiation / specification as first-class quantities.** ✅ **Landed
  (2026-09, 2.0.0 release pass):** `intrinsic_specification` / `intrinsic_differentiation` /
  `intrinsic_information` / `integrated_fraction` on the IIT 4.0 SIA (and the four per-direction
  `to_pandas()` columns); `explain()` names the direction and term that set φ_s when the
  requirement binds (`requirement_binding`); the determinism sweep is pinned as the Mayner et
  al. 2026 Fig 3 reproduction (`iit4_2023_fig6d_substrate(k=...)`), the monad as Fig 2. The
  card labels the per-direction row by the formalism's own name for the quantity. *Earlier
  notes:* the grain exploration's ii-decomposition
  (`docs/superpowers/specs/2026-07-07-grain-discovery.md`) gives this item its concrete
  content; the landed selection margins retain the per-direction second-best ii. Note that the
  inequality `min(ii_c, ii_e) ≥ φ_s` the exploration conjectured (262/262 on a sample of
  structured fixtures) is **refuted** under the 2023/GID measure — a minimal n=2 witness with
  margin −0.054 (`experiments/ii_phi_inequality_experiments/FINDINGS.md`); it holds by construction only
  under the 2026 Eq. 23 requirement, so a suite-wide `φ_s ≤ ii` assertion must not be added.
- **N23 — Φ-explanatory diagnostics.** *`2.x`; partially landed.* The selection-margin
  reporting (dashboard row), `Complex.exclusion_margin`, and the `pyphi.landscape`
  sections/`switch_distances` are landed concrete slices; the substrate-landscape exploration
  (`docs/superpowers/specs/2026-07-07-substrate-parameter-landscapes.md`)
  established margins as the IIT-native sensitivity analysis; the integrated-fraction ratio
  landed as `integrated_fraction` (the Marshall et al. 2023 Fig 2 reproduction pins the
  paper's φ_c / ii_c percentages). Remaining: determinism/degeneracy covariates, the φ_s
  landscape display. Original scope: surface the Marshall et al. 2023 system-φ
  covariates that explain a Φ value: per-(system, state) **determinism** (effect-state
  selectivity) and **degeneracy** (cause-state selectivity), the **integrated-fraction /
  fault-line** ratio (φ_s / ii, the fraction of intrinsic information that is integrated), and
  the **φ_s landscape** over all candidate subsystems with local-maximum detection. Extends the
  landed `result.explain()` (B8) from "which partition won" to "what property of the substrate
  produced this Φ"; the landscape is also a natural display artifact. *(The recursive
  universe-to-complexes carving that paper also describes already landed as B16 `complexes()`.)*
- **N24 — Distinction-importance / relation-removal sensitivity.** *`quick-win`; landed
  2026-07-11.* Landed as ``CauseEffectStructure.distinction_importance()`` plus the
  fold-restricted query surface. Subsumed (with N6) by the relations exploration
  (`docs/superpowers/specs/2026-07-07-relations-without-materialization-design.md`): the
  linear-size relation summary yields exact per-distinction incidence/φ-share in closed form.
  Discharged by the landed relations query surface. Original scope: add
  Zaeemzadeh's counting-relations §2 per-purview relation-incidence count and the closed-form
  `½·|Z|/N` fraction of relations that vanish when a distinction's purview is removed — an exact
  importance ranking over distinctions, computable from `bounds.py` without enumerating
  relations, to back a pruning or "which distinctions carry the relational structure"
  diagnostic.

- **N25 — Scaled and log-space Σφ_r for saturated magnitudes.** *Landed (2026-12-07).*
  `sum_phi_scaled()` returns `(mantissa in [0.5, 1), base-2 exponent)` and `log2_sum_phi()`
  returns a float on every relations backend, backed by `pyphi.combinatorics.ScaledSum`
  (0.14 ulp at 4 atoms × $2^{21}-1$ densities, where `sum_phi()` saturates to `inf`).
  The accumulator bounds omitted terms and uses sparse signed blocks when the bound
  straddles a rounding midpoint. The exact Composition search rounds the same
  integer score once and rescales overflowing maxima to preserve relative ties.

*Two paper-derived validation directions* (tests/invariants, not user features): the S1 tie
cascade's **terminal non-existence branches** (systems tied in both φ_s and Φ yield no complex;
an intrinsic-vs-extrinsic tie must be discriminated) — *landed 2026-09* as
`test/formalism/test_complexes.py::TestS1TerminalTieBranch`, a mirror-symmetric substrate whose
tied pair fails exclusion end to end through `Substrate.complexes`; and Marshall's **Theorem 1**
(φ_s never exceeds the number of connections the partition cuts) is a runtime invariant
extending B1's bound-certificate assertions.

### 2026-07-16 whole-library-review triage — deferred items

> Final triage of the 2026-07-13 whole-library review: every remaining confirmed finding and
> judgment item was re-verified against the current code; items needing a design decision or a
> larger build land here, the rest were fixed directly or rejected with reasons (the local
> triage record carries the per-item detail and the C/A/D/T/O/R/M IDs cited below).

*Correctness & design decisions:*

- **Realization enforcement for actual causation (C01 — high priority). DONE 2026-07-18.**
  `Transition` construction raises `TransitionUnreachableError` for zero-probability effect
  occurrences, and the entry points (`transitions`, `nexus`, `causal_nexus`, `events`,
  `true_events`) reject observed state pairs that are impossible under the substrate dynamics,
  per the Realization requirement of Albantakis et al. 2019. Design spec and plan under
  `docs/superpowers/`.
- **Partial formalism pin leaves the ambient measure active (A1).** Setting `iit.version`
  to `IIT_4_0_2023` alone computes capped φ under the 2023 label (both IIT 4.0 formalisms
  declare both measures compatible, so the constraint layer passes). The blessed paths
  (presets, `analyze(formalism=...)`) are absolute pins and safe. Options: couple
  version→measure defaults, or warn on partial pins; the intrinsic-information measure under
  the 2023 version is deliberately expressible, so this is a design decision.
- **`analyze(formalism=...)` cache-invalidation warnings (A4).** The two per-call warnings are
  baseless for the fresh in-scope System, but the exit warning has a real referent: the
  returned System escapes with MICE cached under the overridden formalism, so later
  recomputation on it silently mixes formalisms. Needs scope-aware design, not blanket muting.
- **Eager validation for registry-keyed config strings (A23). DONE 2026-12-08.** Every
  name-valued config option validates against its registry on override, assignment, and file
  load (`ConfigurationError`), while skipping registry imports on bare import when no option
  is changed from defaults.
- **APMI +inf fill (D6 follow-up). DONE 2026-12-07.** `APMI` is unreachable via any formalism's
  config (so changing it affects no actual-causation values); fixed to return `|log2(p/q)|`,
  `inf` when exactly one probability is zero, and `0.0` when both are (never `1.8e308`).
- **Label-vs-index precedence for integer alphabets (A17). DONE 2026-12-08.** Single
  coercion boundary rejects out-of-alphabet values cleanly and never double-decodes indexed
  tuples; `System.from_indices` is threaded through `serialize`, `sweep`, and `campaign` so
  reversed/non-zero integer alphabets like `(1, 0)` and `(1, 2)` round-trip without inversion.
- **Nested-parallelism guard at the backend (R2). DONE 2026-12-08.** All three parallel backends (`local_process`, `local_thread`, `dask`) enforce `_in_worker` context tracking and force `infrastructure.parallel=False` inside shipped worker config snapshots, preventing nested worker pools uniformly across all drivers.
- **Mixed-update-grain macro anchor test (T15). DONE 2026-12-07.** Verified the per-unit
  trailing-window offset in `pyphi/macro/tpm.py` against a hand-derived mixed-grain anchor and
  pinned it in `test/macro/test_macro_tpm.py`.

*API surface decisions:*

- **Loaded SIA `config` as a `ConfigSnapshot` (A16). DONE 2026-12-08.** Serialized results
  round-trip their recorded `config` as a `ConfigSnapshot` (pinned across 28 round-trip cases
  over 14 result types).
- **MCP registry eviction (A26). DONE 2026-12-08.** Bounded LRU registries (default 64
  results, 128 substrates; `PYPHI_MCP_MAX_RESULTS` / `PYPHI_MCP_MAX_SUBSTRATES`) with handle
  deduplication (`reused: true`), explicit recomputation hints on eviction, and new
  `list_results` / `forget` tools (`pyphi/mcp/registry.py`).
- **`max_relations` demanded by edge-free views (A33). DONE 2026-12-08.** `CESProjection.faces`
  and `.edges` are computed lazily on first read, `Relation._faces` uses DFS intersection
  pruning (`11.68 s -> 0.08 s` on Figure 7), and `matrix`/`scatter` compute exact closed-form
  pair sums independent of `max_relations`.
- **`nice_true_ces` (O1). DONE 2026-12-08.** Deleted unused `nice_true_ces` from
  `pyphi/actual.py`.
- **xarray storage backend (O3).** Requested only by tests; the backend benchmark chose
  ndarray. Removal drops a public `FactoredTPM` constructor option and the `xarray` extra;
  ship decision.
- **`is_nonpositive` (O9).** Dead in-library but public and named in the MCP migration table,
  and not the tolerance-complement of `is_positive` (values in (0, ε] satisfy neither).
  Redefine-or-remove decision.
- **AC dead pluggability (A8/O4). DONE 2026-12-08.** Deleted unused
  `ActualCausationConfig.background_scheme`, `alpha_aggregation`, and their dead registries.
- **Formalism `partition_scheme` ClassVar (D15 follow-up). DONE 2026-12-08.** Deleted unused
  `PhiFormalism.partition_scheme`.

*Capabilities (small builds):*

- **ii(s) accessor and integrated fraction (M2).** *Landed 2026-07-20:*
  `SystemIrreducibilityAnalysis.intrinsic_information` (min over directions of
  min(i_spec, i_diff), from the same state-level terms the Eq. 23 requirement uses — the
  requirement's `_cap_one` now reads through it, so the two cannot disagree) and
  `.integrated_fraction` (φₛ/ii, `None` when ii(s) is unavailable or zero); both are
  `to_pandas()` columns. Tests: `test/formalism/test_sia_accessors.py`.
- **Measured Σφ_r certificate (M3).** *Landed 2026-07-19:*
  `sum_phi_relations_measured_bound(distinctions)` and `big_phi_measured_bound(distinctions)`
  in `formalism/iit4/bounds.py` (see the Wave 7 anytime-bracket entry).
- **Cost pre-flight for analyze/sia/ces (M5).** *Landed 2026-07-20:*
  `pyphi.estimate_analysis` (`pyphi/cost.py`) counts the workload of a single-system
  analysis — scheme-aware system partitions, connectivity-pruned purview evaluations,
  mechanism-partition sweeps — by driving the real enumerators with seeded memos; the
  MCP `analyze` guard now gates on those counts instead of node counts (a sparse
  system above the old node limit passes; a fully connected 7-unit CES,
  ≈1.45 × 10⁹ sweeps, now asks for confirmation), and a new `estimate_cost` MCP tool
  exposes the estimate. Spec:
  `docs/superpowers/specs/2026-07-20-analysis-cost-estimate-design.md`.
  *Corrected 2026-08-07:* `compute="ces"` reported `system_partitions=None` under every
  formalism, but an IIT 4.0 cause-effect structure computes a SIA first (Eq. 57), so the
  estimate — and the MCP guard reading it — undercounted a `ces`/`full` request by the
  whole partition sweep. The guard also weighed only the one axis matching `compute`; it
  now checks every axis the analysis walks against that axis's own limit. Measured on
  `propagation_delay` (9 sparse units): 4,419,572 system partitions and 195 s of a 196 s
  `ces` run were invisible behind a count of 54 mechanism-partition sweeps.
- **Distinctions without the partition search.** *Landed 2026-08-07:*
  `analyze(compute="distinctions")`, `System.distinctions(congruent=True)`,
  `iit4.congruent_distinctions`, and the matching MCP `analyze`/`estimate_cost` option.
  Congruence is filtered against the specified state taken from the system's intrinsic
  information, which equals the SIA's whenever that state is untied (verified exact on
  46/46 untied cells over six substrates × all states × both 4.0 presets); a tied state
  returns `UnresolvedDistinctions`, since the tie is broken by the φₛ cascade over tied
  pairs, which needs the search. Raw unfiltered distinctions differed from the
  structure's in 46 of 78 cells (worst case 7 distinctions, Σφ_d 7.008, against a
  structure with none), so the MCP summary reports the unfiltered counts under
  `_upper_bound` names.
- **`SweepResult`/`OptimizationResult` serialization (M12).** *Landed 2026-07-20:* both are
  registered in `pyphi.serialize` with full-fidelity `save`/`load` (DataFrames embedded as
  Parquet with PyArrow from the optional `parquet` extra). The lossy bespoke `OptimizationResult.save`
  is gone. Spec: `docs/superpowers/specs/2026-07-19-result-serialization-design.md`.
- **Thread-backend progress (M13).** *Landed 2026-07-20:* the thread backend now reports
  through `LocalProgressBar` on both its execution paths (sequential fallback and futures
  loop), matching the process backend; previously it accepted the progress policy but
  discarded it on entry.
- **Script-facing provenance writer (M14).** *Landed 2026-07-20:*
  `provenance.save_json`/`save_npz`/`save_dataframe` (parquet, per the DataFrame-output
  convention) with `format_stem` filename encoding, an embedded `Provenance` record,
  and `read_metadata` to read it back. Writers publish closed files using hard links
  and retry on name collisions. `unique_path` only suggests a name. The three benchmark
  scripts with hand-rolled copies now import the shared helpers (the cross-generation
  harness keeps a fallback for the pre-refactor side). Spec:
  `docs/superpowers/specs/2026-07-20-provenance-writers-design.md`.

Already tracked elsewhere (verified during the triage): the Wave 7 ii-gate (M4), the
intervention/lesion surface (N14 ← M8), the Φ-structure distance surface (N16 ← M6), the
ANALYTICAL relation-computation default flip (M10 — the documentation-overhaul follow-up
item), mutation testing (N3, landed), and the matching exact-oracle/standard-error work
(B14 ← T3).

### 2026-07-21 scoped-CES campaign follow-ups — surfaced by a large scoped-CES port

> Porting a large hand-rolled CES-sharding workload (a mid-sized substrate, several
> mechanism orders, scoped purviews) onto `pyphi.campaign.prepare_ces` exercised the
> scoped-CES surface at a scale the P11 build had not, and surfaced five concrete gaps.
> **All five landed 2026-07-21** (merge `c2229d20`; spec
> `docs/superpowers/specs/2026-07-21-scoped-ces-campaign-followups-design.md`). The
> review pass additionally fixed two latent multi-cell crashes: SIA shards on subsets
> without strong connectivity (the null short-circuit never consults the stride's
> partition slice), and `states="all"` (unreachable states now skip as in `sweep`,
> recorded in the manifest and surfaced in the collected result).

- **✅ Memory-aware shard sizing.** Landed as per-shard `request_memory` plus
  memory-stratified packing (not a hard memory budget — a single purview's repertoire
  is indivisible, so the planner requests what each shard needs instead).
  `mechanism_workloads` returns `MechanismWorkload` records with
  `max_repertoire_cells`; `shard_memory_bytes`/`round_memory_bytes` in `pyphi/cost.py`;
  packing runs within memory classes; the submit file requests `$(memory)` from
  `task id, memory` rows in `remaining.txt` (uniform for whole-cell sweeps);
  `request_memory` is now the floor under the estimates. The first production
  campaign found the estimate structurally incomplete rather than mis-calibrated —
  see the 2026-07-24 section below. The calibration constants
  (`REPERTOIRE_FACTOR`, `BASE_MEMORY_BYTES`, `CACHE_HEADROOM_BYTES`) still want
  validation against Condor's `MemoryUsage`.
- **✅ `limit=` on `prepare_ces`.** Threaded through with default `100_000_000` (10×
  the bare walk default), and the planning walk now runs once — `prepare_ces` passes
  its workloads into `plan_ces_shards` instead of walking twice.
- **✅ Scoped multi-system sweep.** `prepare_ces` adopts the full sweep axis surface
  (substrates × states × subsets × formalisms, shared `pyphi.sweep` helpers) under one
  scope, plans once per (substrate, subset, formalism) group (the plan is
  state-independent), and replicates shard tasks per state; multi-cell campaigns
  collect into the same `SweepResult` a whole-cell CES sweep produces, with per-cell
  scope reports.
- **✅ Order-dependent purview caps.** Landed on `CESScope` (not `AxisScope`, which
  stays mechanism-blind): `max_purview_order_by_mechanism_order`, an explicit
  (mechanism order → max purview order) table; `CESScope.purview_axis(direction,
  mechanism)` is the single selection point used by the planner, the workload walk,
  `estimate_analysis`, execution, and collection, so they cannot disagree.
- **✅ Fat-node vs. campaign crossover note.** Crossover criteria in
  `docs/howto/campaigns.md` (+ pointer in `docs/howto/chtc.md`, mirrored in the MCP
  `campaigns` topic): with per-shard memory requests now accurate, the criterion is
  scheduling overhead, not memory holds.

### 2026-07-22 upstream fixes from the first production-scale campaign

> The first overnight scoped-CES campaign at production scale (a 21-unit dense
> substrate, a 1,372-mechanism binding scope) hit four concrete problems in pyphi.
> **All four landed 2026-07-22** (spec
> `docs/superpowers/specs/2026-07-22-upstream-campaign-fixes-design.md`). Two change
> on-disk campaign formats, so campaigns must be re-prepared (the version guard
> refuses cross-version collects).

- **✅ Purview order cap.** `Substrate.potential_purviews(max_order=...)` bounds the
  enumeration itself (powerset `max_size`) instead of filtering afterward; the purview
  cache key includes the bound so capped and uncapped results never alias. Scoped
  consumers derive the bound via `AxisScope.order_bound()` (single selection point
  preserved), and explicit purview lists bound mechanism-level queries. At 21 units:
  ~2M candidate constructions per (direction, mechanism) → hundreds; planning walks
  that did not finish in 8 minutes complete in seconds, with identical results
  (bounded ≡ unbounded-then-filtered, asserted on dense and sparse connectivity).
- **✅ Substrate serialization at raw-array size.** Campaign substrates are stored as
  `substrate-<label>.msgpack.gz` (raw bytes, no base64), and serialized binary TPM
  factors store only the on-probability slice when the off slice is its exact float
  complement (verified elementwise at encode; `FORMAT_VERSION` 2). A dense sigmoid
  substrate serializes at ~1.0× its raw state-by-node array (~0.94× gzipped) versus
  ~1.95× before — at 21 units, 641 MB → ~330 MB. Round-trips are bit-identical,
  pinned on sigmoid-probability and untrimmable-factor substrates in both wire
  formats.
- **✅ Per-cell resolution states.** Multi-cell `prepare_ces` accepts
  `resolution_state` as a cell-keyed mapping, a state-keyed mapping (singleton other
  axes), or a callable; values are validated at prepare time (wrong types no longer
  fail deep inside collect). SIA shards are suppressed per cell, states are stored
  per cell (`resolution_state-<cell>.json.gz`), and collect resolves each cell
  against its own state — one campaign spanning many states plans once instead of
  once per state. `collect`'s override accepts the same forms; `sia` stays
  single-cell.
- **✅ Specified-state computation scaling.** `intrinsic_information`'s composite path
  finds winner and tie family by vectorized argmax over the measure's array (Fortran
  ravel matches `all_states` enumeration order) with tolerance ties via the new
  `numerics.eq_mask`; semantics pinned against the enumeration-based reference,
  including tolerance ties where the winner precedes the raw argmax.
  `unconstrained_forward_effect_repertoire` accumulates a running mean (memory: one
  repertoire instead of 2ⁿ — hundreds of TB at 21 units), raises with an estimate
  above a feasibility bound, and `collect` warns before computing a missing
  resolution state past ~12 units.

### 2026-07-23 CHTC smoke-test fixes

> The first real condor submission (13 shards on a production pool; the collected
> structure matched the local run exactly) surfaced six bugs. Two were already fixed
> (submit-file task-id padding via `$INT(task_id,%04d)`; the `request_memory` column,
> landed with the 2026-07-21 follow-ups — the report was written against an older
> checkout). **The other four landed 2026-07-23:** `preserve_relative_paths = true` in
> the submit template (HTCondor flattens single transferred files to the scratch root,
> so every job died on `FileNotFoundError`; invisible to the local runner, which
> bypasses the submit file); int64 wraparound in
> `combinatorics.sum_of_minimum_among_subsets` past 63 shared distinctions — silent
> Σφ_r corruption in `AnalyticalRelations.sum_phi()` and the scope report — now exact
> through int64's range and saturating to `inf` beyond float64's, with the same
> saturation in `sum_of_minimum_over_size_among_subsets` (which raised `OverflowError`
> past 1023 values); the measured bounds' `2.0**k` weight saturating to the documented
> `inf` ceiling instead of raising past 1023 shared distinctions (crashed `collect`'s
> scope report at production scale); and a clear `OverflowError` from
> `AnalyticalRelations.__len__` pointing at `.num_relations()` when the closed-form
> count exceeds `sys.maxsize` (the MCP result summary falls back accordingly).
>
> **Follow-ups (same day):** closed-form subset counts share one overflow policy
> (`combinatorics.saturating_pow2`: exact through float64's range, `inf` beyond,
> never raising) across both subset-minimum sums, the fixed-degree variant (which
> still raised on huge binomial counts), and the measured bounds, with Hypothesis
> property tests against exact big-integer oracles; a condor-transfer sandbox test
> emulates HTCondor's file-transfer rules for the generated submit file and runs
> every job end-to-end (it reproduces the flattening failure exactly when
> `preserve_relative_paths` is removed — the submit contract is no longer untested);
> and `AnalyticalRelations` drops `len()` entirely (closed forms hold no relation
> objects; the previous length worked on small systems and raised at scale) — the
> count is `num_relations()`, which the tutorials and MCP summary now use.
> `RelationSample` keeps its uniformly `(estimate, stderr)`-valued API: consistency
> is per abstraction — enumerable containers have lengths, closed forms have
> counts, samples have estimates.

### 2026-07-24 shard cache memory bound

> A production campaign needed a 16 GB `request_memory` floor because real peak
> memory ran roughly ten times over `shard_memory_bytes`. The reported cause — that
> the estimate models only the largest single repertoire, so it degenerates to the
> base overhead at low purview order — was true but secondary. A shard evaluates
> every mechanism it carries against one long-lived `System`, and kernel repertoire
> entries are keyed on that `System`'s fingerprint and evicted only when it is
> collected, so cache occupancy grows with `units_per_job` under a bound that is
> combinatorial in substrate size. The one brake, `cache_utils.memory_full()`,
> compared resident memory to `memory_ceiling_percentage` of *total physical
> memory*: on an execute node far larger than the job's allocation it permits tens
> of GB of cache while the scheduler kills the job at its request. The brake existed
> and was unreachable.

- **✅ Cache ceiling tied to the shard's own request.** New
  `infrastructure.memory_ceiling_bytes` (default `None`) gives an absolute
  resident-memory ceiling and replaces the percentage when set — what any process
  confined to less than the whole machine needs (a scheduler-managed job, a
  container, a cgroup). `shard_memory_bytes` grants `CACHE_HEADROOM_BYTES` on top of
  the working set, `shard_cache_budget_bytes` derives the enforced ceiling from a
  request (less a reserve for allocations in flight), and shard execution installs
  it from `spec.memory_bytes`, deferring to a ceiling configured at preparation
  time. The request and the enforced bound come from one figure, so the estimate
  cannot drift from what the job is actually allowed. An order-3 purview shard goes
  from a 1.5 GB request with no effective ceiling to a 2.5 GB request with caching
  bounded at 2.25 GB, and the 16 GB floor is no longer needed. The 1 GB headroom
  is a design allowance, not yet a measured constant — peak `MemoryUsage` from a
  real shard under this build would settle it.
- **✅ Eviction at the ceiling instead of a permanent freeze.** Reaching the ceiling
  used to stop a cache storing anything for the rest of the process, so its contents
  were fixed by computation order and every later lookup missed. `ContentCache` now
  holds the byte weight it had reached and admits new entries by discarding the
  least recently used, measuring occupancy in bytes because repertoire size varies
  by orders of magnitude with purview order. Measured on a 10-unit substrate,
  order-3 purviews, 175 mechanisms, with the ceiling binding over the last 102:
  freeze cost **1.455×** the unbounded control, eviction **1.037×** (paired per
  mechanism, eviction faster on 81/102, median ratio 1.48); hit rate 72.6% → 95.5%
  against an unbounded 95.6%, on roughly half the entries; peak resident memory
  312 MiB against freeze's 338 MiB. Eviction cannot *lower* resident memory —
  clearing 477 MiB of entries returned none of it to the OS, since freed objects go
  back to the process allocator — so the policy holds occupancy steady rather than
  shrinking it. Ownership was confirmed first: `RepertoireIrreducibilityAnalysis`
  copies its repertoires (`np.array`), so results never alias cached arrays.
  Related: the ceiling check built a fresh `psutil.Process` on every cache miss at
  14.5 µs a call, which was **most of the freeze policy's measured cost** (19 s of a
  208 s run) rather than the recomputation it forced; reusing the handle brings it
  to 1.59 µs. The `@cache` decorator's `maxmem` branch, which the audit began from,
  was dead — all five call sites passed `maxmem=None` and its default bound the
  config at import — and is deleted, along with its unused `cache=` backing-store
  parameter (every call site passed a fresh dict, so no store was ever shared).
  Two kernel caches (`unconstrained_forward_{cause,effect}_repertoire`) took
  **zero hits** across a full 175-mechanism sweep, 11.4% of cache bytes never
  read — structurally, since `intrinsic_information` is called once per
  `(direction, mechanism, purview)`, so a hit needs the same pair evaluated
  twice. Dropping both was measured 2.4% faster and 107 MiB smaller. They split
  on what a hit is worth: the cause version saves a flat ~4 µs against a 0.7 µs
  lookup, because its expensive input `forward_cause_repertoire` is already
  memoized. **Both memoizations are now removed** (the read-only guarantee moves
  into each function body). The effect side was kept at first, on the grounds
  that a hit is worth 10× a lookup at |m|=1 and 99× at |m|=3; a production
  campaign then recorded **100.1 million stores, 54.1 million evictions, and
  zero reads**, so the insurance never paid. Zero reuse is structural, not an
  artifact of the campaign's `purview_max=3`: lifting the cap roughly doubles the
  call count and leaves repeats at exactly zero (n=6 and n=7, capped and
  uncapped), because `intrinsic_information` requests each pair once.
- **✅ Production validation of the eviction policy.** A 1,242-shard scoped-CES
  campaign (21-unit substrate, `purview_max=3`, `k_cross=4`, CHTC) puts the fix
  at **≥9.2×**: four shards that had not finished in 18 h 19 m under the freeze
  completed in 2.0–2.8 h, and the campaign went from unviable to a day of
  wall-clock. The local 1.46× figure understated it roughly sixfold because the
  local workload was too small to reach the regime where the ceiling binds
  continuously. `_effect_repertoire_inner` carries the work at 93.4e9 hits and
  96.9%. Peak memory stayed inside the 256 MB reserve on every shard (overshoot
  median 62 MB, p95 102, max 177), so `CACHE_HEADROOM_BYTES` and
  `_ENTRY_OVERHEAD_BYTES` stand as they are. An apparent 311 MB overshoot in the
  first analysis was an artifact of Condor's `MemoryUsage` ClassAd, which buckets
  to four distinct values where the job log records 195 — size these constants
  against the job log, never against `MemoryUsage`.
- **✅ The ceiling measured against the memory the process is actually allowed.**
  `memory_ceiling_percentage` took its denominator from total physical
  memory, and shard execution took its absolute ceiling from the request
  recorded at *planning* time — so a job granted more memory than planning
  predicted kept the smaller ceiling. That silently defeated the paired control
  behind the "cache starvation is not the constraint" reading: a shard rerun at
  a four-times-larger request plateaued at exactly the same 3907 MiB as the
  original because both enforced the planned figure, not because occupancy had
  saturated. `cache_utils._cgroup_memory_limit()` reads the process's allowance
  (v2 `memory.max`, v1 `memory.limit_in_bytes`, and the hierarchy root inside a
  container's cgroup namespace); `memory_limit_bytes()` falls back to physical
  memory, and `_shard_config` falls back to the planned request. Fixture-driven
  tests cover both cgroup generations, the v1 unlimited sentinel, the
  namespaced-container case, and an unreadable hierarchy.
- **✅ The same bound on the module-level `@cache` caches.** `@cache` holds its
  entries in a shared `ByteBoundedStore` (`cache/cache_utils.py`), which both it
  and `ContentCache` use, so one policy governs every in-process cache. A byte
  bound rather than a count because the two argument spaces fail a count in
  opposite ways: the combinatorial index tables key on a sequence length alone —
  at most one entry per system size, but values growing as 2ᴺ or 3ᴺ
  (`directed_tripartition_indices(12)` is a single 317 MiB entry) — while
  `max_entropy_distribution` keys on a purview, giving 2ⁿ − 1 entries (4,095 and
  6 MiB at n=12; 65,535 and 363 MiB at n=16). The estimator tracks a walk of the
  live objects to within 1.0–1.2× on large values, erring high. Exposure is
  confined to IIT 3.0: measured over `ces()`, `sia()`, and 127 campaign shards,
  **no IIT 4.0 path touches these caches at all** — `max_entropy_distribution` is
  reached only from `cause_repertoire` with an empty mechanism, and IIT 4.0 takes
  the `unconstrained_forward_*` kernel route instead. `num_subsets_larger_than_one_element`
  is no longer memoized: at 109 ns it is cheaper to evaluate than the ~250 ns a
  lookup costs, so its cache was a 2× loss on a function with no callers.

### 2026-07-25 do work units predict shard runtime?

> `units_per_job` is the only budget bounding a scoped-CES shard's runtime, and it
> was calibrated against a raw operation count that had never been regressed
> against time — unlike `shard_memory_bytes`, which carries measured constants. A
> production campaign reported shards of nearly equal units differing several-fold
> in runtime by which rung of the planning ladder produced them: `mechanisms`
> shards at ~99.8 M units had accumulated ≥4 h 55 m CPU and not finished, while a
> `purview_range` shard at 70.4 M units finished in 63 min. The leading hypothesis
> was cache locality — a shard packing many distinct mechanisms reuses nothing,
> trips the memory ceiling, and recomputes from then on. Measurements are in
> `experiments/units_runtime_model/`, on a periodic Ising ring at 14, 16, and 21
> units under `IIT_4_0_2026`, purview order ≤ 3, against the eviction policy of
> the section above.

- **✅ The operation count is exact.** Across 46 (mechanism, purview) pairs over
  mechanism orders 1–6, `evaluate_partition` was called exactly as many times as
  the charged partition count — ratio 1.000, no exceptions. Both ways that could
  have failed stayed inert: the zero-φ short-circuit never fired (every sampled
  mechanism was irreducible), and every pair had a single tied specified state, so
  the per-state repetition of the sweep in `_find_mip_iit4` never multiplied the
  work. On a substrate where either does fire, the charge becomes an upper bound
  and the sign of the error is known.
- **✅ The model's one real error is the relative weight of its two axes, worth
  ~5%.** Per-pair CPU time regresses on partition count as 524 µs per purview
  evaluation plus 41.8 µs per partition: a purview evaluation costs about **12.5
  partitions**, where the model charged 1. It computes the unpartitioned
  repertoire and searches the candidate specified states before any partition is
  swept. Cost per unit therefore runs 105 µs at (|m|=1, |p|=1) against a 41 µs
  asymptote by (|m|=5, |p|=3) — an undercount that only bites where purviews are
  small enough that few partitions amortize the fixed cost.
  `pyphi.cost.PURVIEW_EVALUATION_UNITS = 12` now carries the measured weight, in
  the counting walk and in the planner's rung-2 split alike.
- **✅ `SECONDS_PER_UNIT` closes the loop from a runtime target to a budget.**
  4.4e-5 CPU seconds per unit, with `units_for_runtime()` and `runtime_seconds()`
  either side of it — the units→time calibration the memory model already had and
  the time model did not. Cost per unit held within about 17% of it across both
  payload kinds, 4 to 66 packed mechanisms, 14/16/21-unit substrates, and cache
  ceilings from unlimited to fully binding.
- **❌ Cache locality refuted, in both of its forms.** Neither the payload path nor
  mechanism multiplicity changes cost per unit: at 21 units and matched charges,
  one order-7 mechanism split across purviews cost 44.8 µs/unit against 42.1 for
  21 packed order-4 mechanisms (1.06×, the split form marginally slower); at a
  fixed unit total, shards of 66/24/6/4 distinct mechanisms cost 45.7/41.8/41.2/43.4
  µs/unit. Miss rate does track packing strongly (9.6% at 66 mechanisms against
  2.1% at 4), so the structural claim behind the hypothesis is real — but the
  paired ceiling test settles what it is worth: under a ceiling below the process's
  own baseline resident memory, so that nothing is admitted at all, misses per unit
  rose 13× and 19× for the two forms while cost per unit rose **1.17× and 1.09×**.
  Recomputing a repertoire is cheap beside the sweep it feeds. Units alone predict
  CPU time across these shards to within 5.3%, and adding a per-miss term does not
  improve the fit — its coefficient comes out negative.
- **✅ A fallback for pools that grant memory without enforcing it.** The ceiling
  bug behind the uninformative 4 GB vs. 16 GB control is fixed above, by reading
  the process's cgroup allowance. A pool that does not confine a job to its
  request reports no allowance, and shard execution would fall back to the
  planned figure again — so the generated submit file exports its
  `request_memory` as `PYPHI_SHARD_MEMORY` and the runner consults it between
  the cgroup limit and the planned figure. What the kernel enforces still wins
  over what the scheduler was asked for.
- **✅ Shards now record what they cost.** `CampaignTaskOutput.metrics` carries wall
  and CPU seconds, cache hit/miss/eviction counts, and the shard's planned units,
  payload kind, and memory request. Nothing in the campaign path had ever recorded
  a runtime, which is why a several-fold mispredicton could stand unexplained; a
  campaign's own outputs now recalibrate `pyphi.cost` against its own hardware.
- **✅ `prepare_ces(workloads=…)`.** `plan_ces_shards` already accepted a workload
  override; `prepare_ces` did not expose it, so a caller who knew their workload
  better than the model had no way to say so. Single planning group only, since a
  group's workloads are specific to its substrate and subset.
- **🔴 Open: the production discrepancy is not reproduced.** The production
  `purview_range` shard (53.7 µs/unit) agrees with these measurements to 1.2×; its
  `mechanisms` shards (≥177 µs/unit) do not. Shard size, the one axis production
  ran two orders of magnitude beyond these arms, drifts only mildly: at 21 units
  the same composition at 2.0 M / 5.5 M / 20.1 M units cost 44.00 / 45.02 / 50.65
  µs/unit, about 1.15× per decade (part of which may be memory-bandwidth
  contention — the largest run shared the machine), extrapolating to perhaps 1.25×
  at 100 M. Compounded with cache starvation that is 1.35×, against a ≥4× gap.
  What remains is outside the cost model: the execute nodes the two shard forms
  landed on. The recorded metrics make the next campaign decide it.

## Context

PyPhi is a scientific library implementing Integrated Information Theory (IIT). It has
drifted twice without a corresponding engineering rewrite: **(a)** IIT 3.0 → IIT 4.0,
which changed the formalism in deep ways (state-centric `ii(s,s̄)` replacing distribution
distances, directional partitions `Θ(S)` with `δ ∈ {←,→,↔}`, disintegrating partitions
`Θ(M,Z)` for distinctions with product probabilities `π_c`, normalized MIP per Eq. 23,
relations, Φ-structures); and **(b)** the aspirational move toward multi-valued units
(Gómez et al. 2020 — PyPhi once had a `nonbinary` github branch), which never fully
landed and now manifests as ~12 `# TODO extend to nonbinary nodes` breadcrumbs scattered
across `network.py`, `node.py`, `subsystem.py`, `tpm.py`, `metrics/distribution.py`,
and `repertoire.py`.

The result is a codebase where:

- `subsystem.py` is a 1422-line god-object holding conditioned TPMs, four repertoire
  caches, MIP search, φ computation, and both IIT versions behind a `config.IIT_VERSION`
  branch at `subsystem.py:983-1018`, layered over implicit metric-dispatch via
  `config.REPERTOIRE_DISTANCE` (`subsystem.py:1090-1142`). The author's own
  `TODO(4.0) refactor for consistent API across metrics` at line 1089 and
  `TODO(4.0): compute arraywise once, then find max; requires refactoring state kwarg
  to metrics` at line 1144 name the problem exactly.
- Distance metrics have incompatible signatures: IIT 3.0 is `f(rep, rep) → float`,
  IIT 4.0 is `f(forward, partitioned, selectivity, state=None) → Rep|float`. No type
  enforcement; dispatch is by string name in `metrics/distribution.py`.
- Illegal config combinations (`IIT_VERSION=3` + `REPERTOIRE_DISTANCE=INTRINSIC_INFORMATION`)
  are silently accepted and will run to nonsense.
- `models/subsystem.py:187` vs `:283` — `CauseEffectStructure.purviews(direction)` is a
  method but `FlatCauseEffectStructure.purviews` is a property. Liskov violation silenced
  with `# type: ignore[override]`.
- `partition.py:643`: `TODO(4.0) consolidate Cut and SystemPartition logic` — directional
  system partitions, mechanism bipartitions, k-partitions, and the disintegrating
  partitions that distinction computation actually requires are all loosely coexisting
  under one module. The codebase may in fact use the wrong partition family for distinctions
  (needs verification during Project 6).
- `Concept.subsystem` back-reference (`compute/subsystem.py:89,113`) prevents distinctions
  from being clean value types.
- `_backward_tpm()` in `Subsystem.__init__` is PyPhi's implementation of IIT 4.0
  causal marginalization (Eq. 3, 4) but is called unconditionally and documented nowhere
  as such.
- Parallelization uses `joblib + loky` (PROJECTS.md docs calling out "Ray" are stale);
  `parallel/` has a clean `MapReduce` abstraction but only a local backend, and parallel
  tests are excluded from CI.
- `macro.py` (1094 lines) and `actual.py` (953 lines) are flagged "out of date" and import
  from the unstable core.

The ~50+ `TODO(4.0)` and `TODO(nonbinary)` comments in the code constitute the
author's own backlog — this plan absorbs that backlog and orders it against an
architectural north star.

**Intended outcome:** A PyPhi where (i) every Greek letter in Albantakis et al. 2023
maps to a named, typed runtime object; (ii) IIT 3.0 is preserved as a first-class
`PhiFormalism` strategy rather than a contaminant in the hot path; (iii) multi-valued
units become a parameterization, not an aspiration; (iv) the mathematical objects are
immutable value types flowing through stateless algorithm layers; (v) the golden
numerical results are locked in, so every refactor is provably non-regressing.

There is also significant **prior art in open PRs** that should be absorbed:
- **PR #138 (substrate modeler)** (+3577/-452): Adds a `substrate_modeler/` subpackage
  making substrates stateless, unit states as ints, and removing BaseUnit. The
  value-type half was absorbed by P7/P12; the **mechanism library** half has now
  landed natively in `pyphi.substrate_generator` (see the dashboard's
  "substrate_modeler mechanism library" entry — golden-faithful to the original,
  matching substrate built natively). PR #138 is fully superseded.
- **PR #105 (implicit TPMs)** (+1918/-620, 100 commits): Adds `ImplicitTPM` as a
  factored per-node TPM representation, with `state_space.py` for per-node state
  tracking. Explicitly supports non-binary ("last dimension must contain entries for
  all states"). **Caution:** This branch diverged ~2019 and predates the entire IIT 4.0
  implementation. It should be treated as **design reference**, not ready-to-merge code.
  The ~6 years of divergence means significant reconciliation work is needed.

**Long-term goal:** PyPhi should also become the reference library for *tractable
approximations* to Φ (φ\*, φ_G, geometric integrated information, etc.). This affects
the Protocol design: `PhiFormalism` must be broad enough for both exact and approximate
methods.

**Language:** Python remains the right choice. Users are researchers in
Python/Jupyter/pandas workflows; the bottleneck is algorithmic (O(2^n) partition
enumeration), not linguistic; NumPy/xarray/dask have no equivalent elsewhere; and
rewriting 15k+ lines of mathematical code in another language carries unacceptable
correctness risk. Consider Rust extensions (pyo3) for specific hot loops only after
profiling the refactored codebase, and only if the Zaeemzadeh bounds (P13) don't
already make the bottleneck irrelevant.

**Python version: target 3.13+** (not 3.12+). Key features:
`copy.replace()` for frozen-dataclass functional updates, experimental free-threaded
mode (no GIL — potentially transformative for parallelization), `match/case` (3.10+)
for partition/formalism dispatch, PEP 695 generic syntax `class Foo[T]:`, `@override`
decorator, `itertools.batched()`, `slots=True` on dataclasses. The 2.0 release won't
ship before late 2026, when 3.13 will be well-established.

This plan ignores time and effort costs (per the task brief) and orders by leverage,
path dependence, and correctness risk.

---

## Guiding Principles

1. **Formalism is the source of truth.** Every first-class runtime object corresponds
   to a named mathematical object from the 4.0 paper: `Unit`, `Substrate`,
   `CausalModel`, `CauseTPM`/`EffectTPM`, `Repertoire`, `IntrinsicInformation`,
   `Distinction`, `Relation`, `PhiStructure`, `Complex`. If it isn't in the paper
   and isn't infrastructure, it's a code smell.

2. **State is part of identity.** IIT 4.0 evaluates `ii(s,s̄)` at a single state.
   Every abstraction above `numpy` should accept or carry a state; the array form
   should be an intermediate, not a primitive.

3. **Separate state from computation.** Today `Subsystem` is simultaneously a
   conditioned TPM, a cache, a repertoire algebra, a MIP searcher, a config
   dispatcher, and a formalism selector. The target is frozen value types flowing
   through stateless algorithm modules, with caches as explicit decorators at known
   memoization boundaries.

4. **Make illegal states unrepresentable.** Replace `config.IIT_VERSION` +
   `config.REPERTOIRE_DISTANCE` double-dispatch with a single `PhiFormalism` object
   that bundles its own compatible metrics, partition schemes, and evaluators.
   Protocol-based dispatch catches wrong-shape calls at type-check time.

5. **Correctness safety before architectural purity.** Before touching any numerical
   code, lock in a golden regression oracle that survives every downstream refactor.
   Without this, every later step carries unacceptable silent-wrongness risk.

6. **Correctness risk scales with call-graph reach.** `subsystem.py` touches almost
   everything. Sequence the high-blast-radius refactors while the test net is freshest
   and defer low-blast-radius work (`macro.py`, `actual.py`, docs, Jupyter display).

---

## Target Architecture

> **Target — partially realized (~40–50% as of 2026-06-13).** This is the intended end-state, not
> the current tree. Notable deltas: `System`/`Substrate` are top-level `pyphi/system.py` /
> `pyphi/substrate.py` (not under `core/`); there is no `CausalModel`/`CandidateSystem` type;
> `metric/` shipped as `pyphi/measures/`; `combinatorics` and `partition` stayed single modules
> (not packages); config is the `pyphi/conf/` package (no `io/`); `approx/` and the OxiDD/`ZDDFamily`
> backend are not built (P16 post-2.0; P6b in Wave 2). What did land: the
> `formalism/{iit3,iit4,actual_causation}` split, `iit4/bounds.py`, frozen-value-type `models/`,
> the `parallel/` refresh, and the keep-IIT-3.0 decision.

```
pyphi/
  core/                          # typed kernel — no formalism logic
    unit.py                      # Unit(index, state, alphabet_size)
    substrate.py                 # immutable set of Units + connectivity
    causal_model.py              # CausalModel(substrate, TPM) — the zeroth postulate
    tpm/
      base.py                    # TPM Protocol: effect_marginal(), cause_marginal() (Eq. 3, 4)
      explicit.py                # xarray-backed ExplicitTPM; alphabet_size per axis
      implicit.py                # factored per-node TPM (from PR #105); non-binary native
      marginalization.py         # causal_marginalization() — named, documented against Eq. 3/4
    repertoire.py                # Repertoire = labeled tensor + state selector
    candidate_system.py          # (CausalModel, state, node_subset, cut) — frozen
    protocols.py                 # Metric, PartitionScheme, Formalism, Scheduler

  partition/
    algebra.py                   # Partition sum type
    system.py                    # Θ(S) directional — Eq. 14-18
    disintegrating.py            # Θ(M,Z) — Eq. 29 (currently missing as a type)
    mechanism.py                 # legacy bipartitions (IIT 3.0)

  metric/
    base.py                      # Metric Protocol: (repertoire, state|None) → DistanceResult
    intrinsic_information.py     # Eq. 5, 7
    gid.py                       # generalized intrinsic difference
    specification.py
    legacy/                      # IIT 3.0 distribution distances

  combinatorics/                   # refactored from single combinatorics.py + parts of utils.py
    sets.py                      # powerset, pairs, subset operations, only_nonsubsets
    states.py                    # state enumeration, generalized for multi-valued units
    analytical.py                # closed-form Σφ_r formulas (S3 Text of 4.0 paper)
    zdd_family.py                # ZDDFamily Protocol (powerset_family, set_size_family)
    oxidd_family.py              # default ZDD backend (P6b)
    graphillion_family.py        # legacy fallback, removed in 2.1

  formalism/
    base.py                      # PhiFormalism Protocol
    iit3/                        # frozen legacy: bipartitions + distribution metrics
    iit4/
      distinction.py             # build_distinction() — uses Θ(M,Z) + π_c
      relation.py                # relations.py cleaned; uses graphillion + combinatorics
      phi_structure.py           # C = D ∪ R, Φ = Σφ_d + Σφ_r
      sia.py                     # Θ(S) + Eq. 23 normalization
      bounds.py                  # Zaeemzadeh 2024 upper bounds
    approx/                      # future: tractable approximation methods
      base.py                    # ApproximateFormalism(PhiFormalism) with error_bound()
      # phi_star.py, phi_g.py, geometric.py — added incrementally

  models/                        # frozen value types, no back-references
    distinction.py
    phi_structure.py
    sia.py
    ces.py                       # CES + FlatCES as siblings under AbstractCES

  parallel/                      # joblib+loky local, dask.distributed cluster
    backends/ local.py dask.py htcondor.py
    scheduler.py                 # Scheduler Protocol
    chunking.py                  # dynamic cost-sampled chunking

  io/
    config.py                    # split: FormalismConfig / InfrastructureConfig / NumericsConfig
    serialize.py                 # msgspec-based; no custom registry
    pandas.py

  compute/                       # thin orchestration — one-line API over formalism.evaluate_*
```

**Key dependency changes:**
- **Add `xarray`**: labels every repertoire axis with the unit index and state alphabet.
  Retires ~10 binary-assumption TODOs by construction. **Caveat (from review):**
  xarray has significant per-operation overhead on small arrays (16 floats for 4-node
  systems). Benchmark xarray vs raw ndarray on the actual hot path before committing.
  Consider xarray for external-facing API (construction, display, indexing) with
  raw ndarray for internal computation. If benchmarks show >2x overhead, use plain
  ndarrays with metadata carried separately and xarray only at I/O boundaries.
- **Add `msgspec`**: replaces `jsonify.py`'s custom `CLASS_KEY`/`VERSION_KEY`/`ID_KEY`
  scheme for serializable types.
- **Add `dask.distributed` + `dask-jobqueue`** (optional group): cluster backend for
  SLURM / PBS / LSF / SGE / HTCondor. These are the environments scientific users
  actually have access to.
- **Keep `joblib + loky`** for local. The PROJECTS.md entry claiming PyPhi uses Ray
  is stale; it already uses loky.
- **Consider `attrs`** for the value type migration (replacing hand-rolled
  `__eq__`/`__hash__`/`__repr__`); plain frozen `dataclass` is also sufficient.
- **Do NOT add** pydantic, polars, pgmpy, jax, torch. Each is either premature
  (tensor networks, vectorized phi) or scope creep (polars vs pandas).
- **Drop `graphillion`, add `oxidd`** (P6b). graphillion is bus-factor-1, has no
  PyPI wheels for Python 3.13+, and its `_graphillion` C extension does not declare
  GIL safety (blocks free-threaded mode). OxiDD is multi-contributor, ships wheels
  for cp39-cp314 including cp314t (free-threaded), and provides ZBDD primitives
  with cleaner manager-based state management. PyPhi's high-level `setset` family
  algebra (`powerset_family`, `set_size_family`) is reimplemented behind a
  `ZDDFamily` Protocol with both backends shipping in 2.0 (graphillion as fallback
  for one release, removed in 2.1).

**Decision on IIT 3.0: keep it, behind the `PhiFormalism` Protocol.** Reasons:
(a) 3.0 is in the published literature; reproducing 3.0 results is a scientific
requirement; (b) once 3.0 is behind the Protocol, its marginal maintenance cost is
near zero because it stops contaminating the 4.0 hot path; (c) dropping it
forecloses comparative research; (d) the unification work to clean up 4.0 must happen
anyway, so keeping 3.0 is not extra work. The version that's wrong is
"keep 3.0 in the same file as 4.0 with a config branch"; the version that's right is
"keep 3.0 behind a Protocol that 4.0 also implements."

---

## Design rationale & history (archive)

> **Everything from here down is historical design rationale and per-item detail**, kept for context
> and commit history. It is **not** the status record — the [Status Dashboard](#status-dashboard) is.
> Landed items are described here in their original (often future-tense / pre-rename) planning voice,
> so **do not infer current status from this prose**; class and path names in landed-item entries may
> predate later renames (e.g. `subsystem.py`, `metrics/`, `Cut`/`SystemPartition`, `CandidateSystem`
> are gone). The [Remaining 2.0 Work](#remaining-20-work) schedule above supersedes the "Updated 2.0
> ordering" section further down.

The original **Ordered Project List** (Phase A–H) follows, then the **Updated 2.0 ordering**, kept for
design rationale and commit history.

### Phase 0 — Prerequisites

**P0. Python 3.13 dependency verification — DONE (2026-04-12)**

Verified that ALL C-extension dependencies compile and pass tests on Python 3.13
(both standard and free-threaded builds). Findings:

**Standard Python 3.13.13:**
- ✓ `graphillion 2.1` installs from source (no wheels published, but compiles cleanly)
- ✓ `numpy 2.4.4`, `scipy 1.17.1`, `joblib 1.5.3` all install
- ✓ pyphi imports and runs
- ✓ Test suite: **874 passed, 27 skipped, 2 xfailed** (vs 850/52/2 on Py 3.12 — the
  delta is mostly EMD tests that were skipped on Py 3.12 due to numpy-2-incompatible
  pyemd; pyemd 2.0 is numpy-2 compatible and pulls in correctly on 3.13)
- ✗ One previously-masked bug surfaces: `PyPhiFloat.__eq__` returns `False` instead
  of `NotImplemented` for non-numeric types, which breaks Python's reflective
  comparison and prevents `pytest.approx` from matching `PyPhiFloat`. Source location:
  `pyphi/data_structures/pyphi_float.py:54-58`. Trivial fix, deferred to **P5**
  (metric API unification).

**Free-threaded Python 3.13.11 (no-GIL, PEP 703):**
- ✓ All deps install
- ⚠️ `graphillion`'s `_graphillion` C extension does **not** declare no-GIL safety
  via `PyMod_GIL_NOT_USED` / `Py_mod_gil`. Python automatically re-enables the GIL
  when `_graphillion` loads, with a `RuntimeWarning`.
- ✓ With GIL fallback, **850 passed, 52 skipped, 2 xfailed** — functionally
  equivalent to standard mode.
- **Conclusion:** Free-threaded mode is currently a no-op for PyPhi until
  `graphillion` ships GIL safety or we migrate the ZDD layer.

**ZDD library survey (also done 2026-04-12):**
The graphillion bus-factor-1 risk is real. Survey findings:

| Library | Last commit | 3.13 wheels | Free-threaded | ZDD primitives | `setset` algebra |
|---------|-------------|-------------|---------------|---|---|
| `graphillion` | 2026-01 | source-only | no | yes | **yes** (unique) |
| `OxiDD` | active (multi-contributor) | yes | **yes (cp314t)** | yes | no (primitives only) |
| `dd` (tulip-control) | 2025-12 | source-only | no | yes (via CUDD) | no |
| `pyeda` | abandoned | n/a | n/a | no (BDD only) | n/a |

Graphillion is unique in providing a high-level `setset` family algebra
(`powerset_family()`, `set_size(k)` filter, `.join()`); replacements would require
~200 lines reimplementing these against ZDD primitives. The math is identical
(Minato's family algebra); the API is one layer below.

**Recommendation:** Stay on graphillion now. Hide it behind a `ZDDFamily` interface
in **P6/P15** (`combinatorics/graphillion_utils.py` already named in the target
architecture). Trigger for migration to OxiDD: graphillion blocks on (a) Python
3.14+ build, (b) free-threaded enablement, or (c) goes >12 months without a release.

**Decisions reflected in code:**
- `pyproject.toml`: `requires-python = ">=3.13"`, `target-version = "py313"`,
  `pythonVersion = "3.13"`. Classifier for 3.12 dropped.
- CI matrix in `.github/workflows/test.yml`: Python 3.13 + 3.14
  (was 3.12 + 3.13). The coverage upload runs on Ubuntu 3.14.
- `lint.yml`, `build.yml`: 3.12 → 3.13.
- P11's free-threaded-mode promise is **conditional** on graphillion or migration.

- *Files:* `pyproject.toml`, `.github/workflows/{test,lint,build}.yml`.
- *Status:* Complete.

### Phase A — Safety net (must be green before any numerical refactor)

**P1. Golden regression harness — landed (`23ecdde8`)**

> **Status (audited 2026-06-02):** Landed. Fixtures live under
> `test/data/golden/v1/` (not bare `golden/`); changelog
> `golden-regression-harness.feature.md`.

Freeze 15–25 (network × subsystem × config) fixtures covering IIT 3.0 and 4.0 with
every metric/partition scheme combination in use. For each, serialize the **raw
numerical outputs** to `.npz` or minimal JSON independent of `pyphi/jsonify.py`:
repertoires for every (mechanism, purview) pair; every RIA's phi, partition, and
specified states; every Concept's cause/effect purviews and phi; the final SIA phi.
Store as numbers and tuples — never as pickled objects. The format must survive
Project P11 (jsonify retirement).

Generate the fixtures from a known-good commit (the current `develop` head, manually
validated against published IIT results from Albantakis et al. 2023 Fig. 1-7 and
Barbosa et al. 2020 worked examples). Pin the commit hash in a header comment.

- *Why first:* Every later project is either safe because of this, or unsafe without it.
- *Files:* New `test/data/golden/*.npz`, new `test/integration/test_golden_regression.py`. Modifies
  `test/conftest.py` to register fixtures. Uses existing `test/example_networks.py`.
- *Leverage:* Unblocks P4–P10 (anything that touches math).
- *Style:* Incremental — start with 3 networks × 2 versions × 3 metrics, grow.

**P2. Property-based invariant tests with Hypothesis — landed (`c6a0b0d4`)**

> **Status (audited 2026-06-02):** Landed
> (`test/integration/test_invariants_hypothesis.py`, `test/hypothesis_utils.py`). Stale
> path below: `metrics/distribution.py` is now `pyphi/measures/distribution.py`.

Encode every invariant stated in the 4.0 paper as a Hypothesis test:
- Repertoires sum to 1; `phi ≥ 0`; MIP phi ≤ unpartitioned phi.
- Causal marginalization idempotent (Eq. 3 applied twice == once).
- `Direction.CAUSE` and `Direction.EFFECT` dual under `ii` (Eq. 5 vs 7).
- Partition counts match theoretical formulas for |S|, |M|, |Z|.
- `|π_c(z|m)|` = 1 across all sums.
- The invariants listed in the current `repertoire.py:27-31` comment.

Property tests catch bugs that golden tests don't — they explore random edge cases
(empty mechanisms, disconnected networks, deterministic TPMs, unreachable states).
Hypothesis is already a dev dependency but underused.

- *Files:* Expand `test/hypothesis_utils.py`; add `test/integration/test_invariants_hypothesis.py`.
- *Leverage:* Catches regressions in P4–P10.
- *Acceptance criterion for Phase A complete:* a deliberate sign-flip in
  `metrics/distribution.py` must fail at least three golden fixtures AND at least one
  property test.

**P3. Protocol-based type hardening** *(can overlap with P2 — independent of Hypothesis)* — landed

> **Status (audited 2026-06-02):** Landed (`pyphi/protocols.py`). Naming drift
> vs the plan below: `SubsystemInterface` shipped as `SystemPublicInterface`;
> the partition protocols are `MechanismPartitionScheme` /
> `SystemPartitionScheme`; the CES/FlatCES Liskov issue was resolved by
> removing `FlatCES` entirely (`eliminate-flatces.change.md`), not by an
> `AbstractCES` sibling.

Convert `pyphi/types.py` from a pile of `type` aliases into a set of runtime-checkable
`Protocol` classes: `DistanceMetric`, `PhiFormalism`, `RepertoireComputer`,
`PartitionScheme`, `Scheduler`. Concrete `TypeAlias` remains only for pure
array/tuple types. Enable pyright `strict` mode for `pyphi/types.py`,
`pyphi/metrics/`, `pyphi/partition.py`, `pyphi/direction.py`.

This is pure typing work with zero runtime change, but it builds the vocabulary that
every later project expresses itself in. Writing P4's formalism split as
"Protocol-backed" instead of "duck-typed" is the difference between a clean cutover
and a maintenance disaster.

**Critically:** P3 must define a `SubsystemInterface` Protocol capturing
Subsystem's **full** public surface. The surface is larger than it appears:
- 58 public methods + 10 properties on `Subsystem` itself
- 26+ distinct attribute accesses from `new_big_phi/__init__.py` alone
- `MacroSubsystem` subclasses `Subsystem` and overrides 6 methods, and
  `SystemAttrs.apply()` (macro.py:151-158) directly mutates 7 attributes
  post-construction — incompatible with frozen value types
- 20+ import sites across the codebase (verified by grep)

**Generate this surface programmatically** (AST analysis of all Subsystem attribute
accesses across the codebase), do not hand-count. This Protocol becomes the interface
contract that P7's rewrite must satisfy.

**Also in P3:** Fix the CES/FlatCES Liskov violation — making them siblings under an
`AbstractCES` Protocol is purely a model-layer type change, independent of P7.
This was originally in P8 but has no dependency on the subsystem rewrite.

- *Files:* `pyphi/types.py`, `pyphi/metrics/distribution.py` (top), `pyphi/partition.py`
  (top), `pyphi/models/subsystem.py` (CES/FlatCES fix), new `pyphi/protocols.py`,
  `pyproject.toml` pyright config.
- *Leverage:* High — Projects P4–P9 all express themselves in these Protocols.

### Phase B — Formalism split (the architectural pivot)

**P4. Extract `PhiFormalism` and separate IIT 3.0 / IIT 4.0 into parallel packages — landed (`4ed7b73a`)**

> **Status (audited 2026-06-02):** Landed — `pyphi/formalism/` package with
> `base.py` (`PhiFormalism`), `iit3/`, `iit4/`, `actual_causation/`. Stale
> references below: `pyphi/subsystem.py` and `pyphi/compute/subsystem.py` are
> deleted; `new_big_phi/` content moved to `pyphi/formalism/iit4/formalism.py`;
> the `config.IIT_VERSION` runtime switch is now `config.formalism.iit.version`.

Define:

```python
class PhiFormalism(Protocol):
    exact: bool                    # True for exact methods, False for approximations
    default_metric: DistanceMetric
    compatible_metrics: frozenset[type[DistanceMetric]]
    partition_scheme: PartitionScheme | None  # None for methods that bypass partitions (e.g. φ*)
    def evaluate_mechanism(self, cs, mechanism, purview) -> RIA: ...
    def evaluate_system(self, cs) -> SIA: ...
    def build_phi_structure(self, cs) -> PhiStructure: ...

class ExactFormalism(PhiFormalism, Protocol):
    """Formalism that computes exact values via exhaustive enumeration."""
    exact: Literal[True]
    partition_scheme: PartitionScheme

class ApproximateFormalism(PhiFormalism, Protocol):
    """Formalism that computes approximate values with error characterization."""
    exact: Literal[False]
    def error_characterization(self, cs) -> ErrorInfo: ...
    # ErrorInfo distinguishes: upper_bound, approximation_error, different_quantity
```

Design `PhiFormalism` broad enough for future approximation methods (φ\*, φ_G,
geometric integrated information). **Key insight from review:** different
approximation types have different error semantics — φ\* computes a *different
quantity* (no error bound), Zaeemzadeh gives *upper bounds*, heuristic CES computes
the *same quantity approximately*. Split the Protocol into `ExactFormalism` and
`ApproximateFormalism` with an `ErrorInfo` return type that distinguishes these cases.
`partition_scheme` is `Optional` because some methods (φ\*) bypass partitions entirely.
`formalism/approx/` is a placeholder for this future work.

Create `IIT3Formalism` and `IIT4Formalism` concrete classes under `pyphi/formalism/`.
Move `new_big_phi/` contents into `formalism/iit4/`. Move IIT 3.0-specific parts of
`subsystem.py` and the 3.0-specific distance metrics into `formalism/iit3/`. The
shared kernel stays in `core/`.

Remove `config.IIT_VERSION` as a runtime switch. Introduce `config.FORMALISM` holding
a `PhiFormalism` instance. Validate at construction that metric and partition scheme
are in `compatible_metrics`/`compatible_partitions` — incompatible combinations become
*impossible*, not silently wrong.

Eliminate the `subsystem.py:983-1018` branch. Dispatch `find_mip` through
`formalism.evaluate_mechanism`.

- *Why here:* Every later refactor has a different (simpler) shape once you don't have
  to preserve both formalisms in the same hot path. Path-dependence: the cost of doing
  this at step P4 is much less than the cost of doing it at step P7, because by step P7
  every intermediate refactor has picked up a new dependency on the conflated code path.
During P4, also sketch the `FormalismConfig` portion of the config split (from P10)
to avoid making config decisions that P10 later reverses.

- *Files:* `pyphi/subsystem.py:983-1018`, `pyphi/new_big_phi/__init__.py` (moved),
  `pyphi/compute/subsystem.py` (contains IIT 3.0 `big_phi` path — must move to
  `formalism/iit3/`), new `pyphi/formalism/` package, `pyphi/conf.py`.
- *Risk:* High — the largest behavioral refactor on the list. Mitigated entirely by P1+P2.
- *Leverage:* Massive. Unblocks P5–P10.
- *Style:* Big-bang at the commit level; optional env-var gate for one release.

**P5. Unify distance metric API — landed**

> **Status (audited 2026-06-02):** Substantially landed — the signed-phi
> redesign (`models/ria.py`, `phi = positive_part(signed_phi)`; grid3 goldens
> already pin `phi=0` / `signed_phi=-0.0729`) and the PyPhiFloat fixes shipped;
> `values_array` shipped. `pyphi/metrics/` is now `pyphi/measures/` and was
> **not** split into the four files described below. Symbols
> `MechanismRIA.preventative_magnitude` and
> `SIA.partition_strengthens_specification` were never built (drop them). All
> `subsystem.py` / `new_big_phi` line references below are dead.
>
> **`DistanceResult.__array__` removal: closed, no action (2026-06-02).** The
> plan below to deprecate/remove `__array__` rested on a numpy-semantics
> misunderstanding. Empirically, `__array__` is a no-op for `DistanceResult`:
> `np.array([results])` already returns a fast `float64` array because
> `DistanceResult` subclasses `float`, not because of `__array__` (verified
> against a plain `float` subclass that has no `__array__` — same result). The
> metadata drop in such a conversion is inherent to float-subclassing and is
> the expected outcome for named result objects. `__array__` is load-bearing
> only for the non-float TPM wrappers, and lives on the shared `ArrayLike`
> base, so there is nothing to remove here. Kept as-is; `values_array()` remains
> the explicit float-extraction path.

Promote the 4.0-style signature as the single `DistanceMetric.__call__` signature:

```python
def __call__(
    self,
    repertoire: Repertoire,
    state: State | None = None,
    *,
    partitioned: Repertoire | None = None,
    selectivity: Repertoire | None = None,
) -> DistanceResult: ...
```

When `state is None`, return a `DistanceResult`-valued array so the caller can argmax
once (the `subsystem.py:1144` TODO). IIT 3.0 metrics become a subclass that ignores
`state` and computes distribution distance; IIT 4.0 metrics use it. The branching
`if repertoire_distance in [...]` at `subsystem.py:1090-1142` is deleted; dispatch
is through the metric object.

Also **deprecate `DistanceResult.__array__`** with a warning, and provide a class
method `DistanceResult.values_array(results) -> np.ndarray` as the recommended
replacement. The current design silently drops metadata when coerced into numpy
arrays, defeating the class's purpose in batch workflows. After one release cycle
with the deprecation warning, remove `__array__`.
`__float__` is provided for convenience. `PyPhiFloat` remains for precision-aware
comparison.

**Three `PyPhiFloat` fixes that pair with this work** (surfaced during P0):
1. `__eq__`/`__ne__` return `False`/`True` for non-numeric types instead of
   `NotImplemented` (`pyphi/data_structures/pyphi_float.py:54-58`). This breaks
   Python's reflective comparison fallback and prevents `pytest.approx` from
   matching. Fix: return `NotImplemented` for unknown types.
2. `__hash__` reads `config.PRECISION` at hash time, which is module-global
   mutable state hostile to free-threaded mode and to dict invariants if precision
   ever changes during a session. Fix: snapshot precision into the instance at
   construction (or at first hash; document the choice).
3. The `DistanceResult.__array__` deprecation above.

These three fixes together make `PyPhiFloat` no-GIL safe and well-behaved with
external libraries (pytest, numpy).

**Signed-phi metadata refinement** (surfaced during P1, see grid3 fixture
TODO). PyPhi currently drops the |·|+ operator from Eqs. 19-20 of the IIT 4.0
paper to give users visibility into "preventative" causal structure (mechanism
that decreases probability of a specified state) and the analogous
system-level case. This creates a real internal inconsistency:

- The IIT 3.0 paper (Box 1 Glossary, p. 8) and IIT 4.0 paper (text after
  Eq. 19, Eq. 23) both unambiguously define φ as a *loss* of intrinsic
  information — non-negative by construction. The |·|+ is not optional;
  it's the formal expression of "we only count cases where the system
  raises the probability of the state relative to the partitioned probability".
- PyPhi's MIP selector at `new_big_phi/__init__.py:498` is
  `(normalized_phi, -phi)` → `argmin(signed)` picks the *most negative*
  partition, which is "the partition with the strongest preventative
  effect" — the *opposite* of MIP semantics ("the partition that makes
  the least difference"). For grid3 (1,0,0), this changes the selected
  partition: argmin(signed) picks `2 parts: {A,BC}` (norm = -0.0182);
  argmin(|·|+) would pick `3 parts: {A,B,C}` (smallest signed |·|).
- The 2026 cap (`min(phi, i_diff, i_spec)`) is degenerate when phi is
  signed: `min(positive_caps, negative_phi) = negative_phi`, so the cap
  never enforces anything when 2023 phi is preventative.

The fix:

```python
class SystemIrreducibilityAnalysis:
    # Metadata: raw signed values for visibility
    signed_phi: float
    signed_normalized_phi: float

    # Primary: paper-faithful, non-negative
    @property
    def phi(self) -> float:
        return max(0.0, self.signed_phi)

    @property
    def normalized_phi(self) -> float:
        return max(0.0, self.signed_normalized_phi)


def sia_minimization_key(sia):
    # Operate on |·|+ values: argmin selects smallest deviation
    # (paper-faithful MIP). Tie-break unchanged.
    return (sia.normalized_phi, -sia.phi)  # now non-negative
```

The 2026 cap correspondingly operates on `max(0, ·)` values, so the cap
becomes a meaningful upper bound (`min(non-neg, non-neg) ≥ 0`) rather
than a no-op when any term is negative.

**Distinguish mechanism-level vs system-level signed phi.** At the mechanism
level, negative φ_d means the mechanism is a *preventative cause* (lowers
probability of the purview state). At the system level, negative φ_s means
*the partition increases specification of the system state* (geometric
quirk of factored vs joint distributions). Different phenomena; should be
labeled differently in metadata: `MechanismRIA.preventative_magnitude`
vs `SIA.partition_strengthens_specification`. Both are signed metadata
but they mean philosophically different things.

**Impact on golden fixtures:** `grid3_iit4_2023` and `grid3_iit4_2026`
currently pin SIA phi = -0.0729. Under this redesign they pin SIA phi = 0
(grid3 in (1,0,0) is reducible per the paper-faithful reading) with the
metadata showing the strongest preventative magnitude. P5's
`--regenerate-golden` step will refresh those values. This is the textbook
case where the harness catches an intentional formula change.

- *Why here:* Metric signature inconsistency is the specific seam that forces
  `intrinsic_information()` to have two code paths. Once 3.0 is cordoned off (P4),
  4.0 metrics unify without worrying about 3.0 metric shape. The signed-phi
  refinement piggybacks naturally because it lives at the metric/distance
  result boundary.
- *Files:* `pyphi/metrics/distribution.py` (1041 lines → split into `base.py`,
  `iit3_metrics.py`, `iit4_metrics.py`, `distance_result.py`),
  `pyphi/data_structures/pyphi_float.py`, `pyphi/new_big_phi/__init__.py:498`
  (MIP selector), `pyphi/subsystem.py:800-1200`, `pyphi/repertoire.py`.
- *Risk:* Medium-high — changes user-facing phi values on at least one
  fixture (grid3) and any other state where preventative phi was being
  reported. Covered by P1 fixtures + Hypothesis invariant tests in P2
  (the invariant `phi >= 0` becomes enforced rather than aspirational).
- *Leverage:* High. Unblocks P7 (subsystem rewrite) by removing the biggest
  internal conditional. Also resolves the grid3 anomaly and makes the 2026
  cap mathematically meaningful.

**P6. Partition algebra consolidation with typed sum type — landed (`b312ba5d` + `d5b7573a`)**

> **Status (audited 2026-06-02):** Landed — `Cut` consolidated into
> `SystemPartition`; typed `Mechanism/SystemPartitionScheme` protocols.
> `pyphi/models/cuts.py` is now `pyphi/models/partitions.py`. The proposed
> `partition/algebra.py` extraction and `set_partitions()` move were not done
> (`set_partitions` stayed in `combinatorics.py`).

Unify `Cut`, `SystemPartition`, `GeneralKCut`, `KPartition`, `Bipartition`, and
disintegrating partitions under a single `Partition` algebraic datatype. Critically,
**distinguish `DisintegratingPartition` (Θ(M,Z), Eq. 29) from `SystemPartition`
(Θ(S), Eq. 14-18) in the type system** — they have different mathematical roles and
use different probability constructions (`π_c` product probabilities vs `p_c`).

Verify during implementation that the current 4.0 distinction path's partition
usage is mathematically correct against Eq. 29 of the 4.0 paper. The mechanism-level
bipartitions used by `find_mip()` via `mip_partitions()` appear correct for
distinction computation (mechanism-purview bipartitions are the right family here).
The "disintegrating partition" concept from the paper applies at the **system level**
(already handled via `system_partitions` in `new_big_phi/__init__.py:570-575`).
Earlier analysis may have conflated these two levels. Regardless, verifying partition
correctness against the paper is a mandatory part of P6, not optional.

Resolve the `partition.py:643` TODO by making `Cut` an alias for
`SystemPartition` with `δ = →`. Partition schemes become typed functions returning
`Iterable[Partition]`, registered against typed schemes not strings.

- *Why here:* Partitioning is the combinatorial heart of phi. Doing it after P4-P5 means
  the partition algebra can assume typed TPMs, typed repertoires, and a clean 4.0 boundary.
Move partition-specific generation (`set_partitions()` from `combinatorics.py`) into
`partition/algebra.py`. The broader `combinatorics.py` refactoring into a package
(splitting `sets.py`, `states.py`, `analytical.py`, `graphillion_utils.py`, absorbing
from `utils.py`) is **deferred to P15** to avoid scope creep — `combinatorics.py` is
only 317 lines and the split doesn't block any downstream project.

- *Files:* `pyphi/partition.py` (811 lines), `pyphi/models/cuts.py`,
  `pyphi/subsystem.py:780-930`.
- *Risk:* Medium-high combinatorial (latent bug possible). Property tests on partition
  counts are mandatory.
- *Leverage:* Unblocks P7 and the Zaeemzadeh bounds project (P13).
- **CHECKPOINT:** If P6 discovers the suspected partition-family bug, the golden
  fixtures from P1 canonicalize wrong intermediate values. After P6, **regenerate
  golden fixtures** from the corrected code, validated against Albantakis et al. 2023
  Fig. 2 distinction values. This is a mandatory regeneration checkpoint.

**P6a. Lazy graphillion import + module-level globals audit**

P0 verification confirmed that `graphillion`'s `_graphillion` C extension does not
declare `PyMod_GIL_NOT_USED`, so loading it under free-threaded Python re-enables
the GIL process-wide. Today `import pyphi` eagerly loads graphillion (via
`relations.py:15`), which means even workers that never compute relations pay the
GIL re-enablement cost. P6a addresses both this and the broader globals problem:

1. **Defer graphillion imports** to function bodies in `relations.py` and
   `combinatorics.py`. Workers that compute mechanism-level φ or unfolding without
   relations stay no-GIL safe.
2. **Audit module-level globals that block no-GIL safety:**
   - `pyphi.config` — global mutable singleton; multiple worker threads
     reading/writing different settings is the classic hazard. P10 fixes this
     properly; P6a establishes the audit and adds a test that `config` is not
     written across threads in any code path.
   - `PyPhiFloat.__hash__` reads `config.PRECISION` at hash time → snapshot
     precision into the instance at construction. (Pair with the `__eq__`
     `NotImplemented` fix from P5.)
   - `np.random` global state → audit for any uses; replace with
     `np.random.Generator` instances.
   - `pyphi.log.TqdmHandler` — verify thread safety.
   - Any `lru_cache` or `cache` decorators on module-level functions — verify the
     cache itself is thread-safe (it is, in CPython 3.13t).
3. **Add a no-GIL CI matrix entry** that runs the test suite on Python 3.13t
   (`PYTHON_GIL=0`). Mark known-failing tests `xfail(strict=True)` until P6b lands.

After P6a, `pyphi.iit4.phi_structure(subsystem)` on a small network without
relations enabled should run in a no-GIL Python with no GIL re-enablement
(verifiable via `sys._is_gil_enabled()` returning `False` after the call).

- *Why here:* Independent of P7's critical path; could land any time after P3.
  Placed after P6 so the combinatorics package structure exists.
- *Files:* `pyphi/relations.py`, `pyphi/combinatorics.py` (or the new package after
  P6 split), `pyphi/data_structures/pyphi_float.py`, `pyphi/log.py`,
  `.github/workflows/test.yml` (no-GIL matrix entry).
- *Risk:* Low. Defensive change.
- *Leverage:* Unblocks `LocalThreadScheduler` in P11 for the non-relations
  path (no-GIL workers for mechanism-level parallelism).

**Status (landed 2026-05-06, commit `51062319`):** Complete. Graphillion
import deferred to function bodies in `pyphi.relations` and
`pyphi.combinatorics`; `import pyphi` no longer loads graphillion eagerly.
Globals audit findings: `np.random` global state not used (existing code
uses `np.random.Generator` instances in `tpm.py`/`dynamics.py`);
`log.TqdmHandler` thread-safe via inherited `StreamHandler` lock and
`tqdm.write`'s documented thread safety; `PyPhiFloat.__hash__` already
snapshots `config.PRECISION` at construction (P5 commit 1). Cache decorator
nonlocal hits/misses counters race on 3.13t but only affect counter
accuracy, not correctness — deferred to a P11 cleanup. No-GIL CI matrix
entry deferred to P11 (parallelization redesign already plans a CI
overhaul). Test `test/integration/test_lazy_imports.py` pins the deferred-import
contract.

**P6b. ZDD library migration to OxiDD**

Replace `graphillion`'s `setset` family algebra with `OxiDD`'s `zbdd` primitives.
This addresses three problems:

1. **graphillion bus factor.** Single maintainer, slow release cadence, no PyPI
   wheels for Python 3.13+. OxiDD is multi-contributor, ships wheels for cp39-cp314
   including cp314t (free-threaded), and has been actively developed (last release
   2026-03, recent commits weekly).
2. **Free-threaded compatibility.** Even with P6a's lazy import, workers that
   compute relations re-enable the GIL because graphillion uses module-global
   state (`setset.set_universe()`). OxiDD uses manager objects per-call — fully
   no-GIL safe.
3. **Install ergonomics.** graphillion requires source build on macOS with
   `brew install libomp` workaround. OxiDD ships universal binary wheels.

**Architecture:** Hide the ZDD layer behind a `ZDDFamily` Protocol in
`pyphi/combinatorics/zdd_family.py`. Implement two backends:
- `GraphillionFamily` — current behavior, retained for one release as fallback
- `OxiDDFamily` — new default

Reimplement the high-level operations against ZBDD primitives:
- `powerset_family(X, min_size, max_size, universe)` — recursive `subset0`/
  `subset1` decomposition
- `union_powerset_family(sets, ...)` — fold `union` over per-set powersets
- `set_size_family(family, k)` — size filter, ~30 lines of recursive ZBDD walk
  (no direct primitive in OxiDD; pin with Hypothesis tests on partition counts)

Update `pyphi/relations.py` to use the new abstraction. The `ConcreteRelations` /
`AnalyticalRelations` split stays.

**Migration path (one release of overlap):**
- Default backend selectable via `config.ZDD_BACKEND` (values: `"oxidd"` (default
  in 2.0), `"graphillion"` (legacy fallback))
- If `OxiDDFamily` raises on a workload, user can fall back to graphillion to
  unblock; we triage and fix
- Drop graphillion in 2.1 if no fallback usage reported

- *Why here:* P6 has already created the abstraction seam. P6a has audited and
  fixed module-level globals. P6b is the actual swap.
- *Files:* New `pyphi/combinatorics/zdd_family.py`, `oxidd_family.py`,
  `graphillion_family.py`. `pyphi/relations.py`, `pyphi/combinatorics.py` (now
  package). Tests under `test/test_zdd.py`. `pyproject.toml` (`oxidd` dep added,
  `graphillion` becomes an optional fallback).
- *Risk:* Medium-high. OxiDD is younger than graphillion (~6 months public PyPI
  history). Mitigations: (a) GraphillionFamily fallback retained; (b) Hypothesis
  tests on `set_size_family(k)` partition counts since this is the only
  reimplementation that could introduce mathematical bugs; (c) golden fixtures
  from P1 catch any numerical regressions.
- *Leverage:* High — removes the bus-factor-1 dependency, simplifies install,
  enables free-threaded mode for the relations path. Most other workflows are
  already free-threaded-safe after P6a.
- *Style:* Big-bang behind the abstraction seam.

**Status (deferred to post-roadmap, 2026-05-06):** Deferred until after the
main 2.0 roadmap (P7–P16) ships. Reasoning:

- P6a already cleared the urgent piece (no-GIL-safe `import pyphi`). The
  remaining payoff (no-GIL for relations workflows + macOS install
  ergonomics) is real but not blocking the 2.0 work.
- No downstream project in P7–P10, P12–P16 depends on P6b. P11
  (parallelization redesign) wants `LocalThreadScheduler` for relations
  paths, but P11 can ship without it — relations workflows fall back to
  process-based parallelism, a bounded limitation.
- The OxiDD design will be better-informed after P11 lands (we'll know
  exactly which threading patterns are actually wanted, instead of
  designing speculatively).
- graphillion is used in only 2 files (relations.py, combinatorics.py)
  and a handful of functions. Migration cost won't grow much during the
  rest of the roadmap.

After 2.0 ships, P6b becomes a post-2.0 item (the "P17" label it used to
carry now belongs to the performance-characterization project). graphillion
bus-factor risk is acknowledged: if graphillion goes unmaintained
mid-roadmap, P6b promotes back to in-scope.

### Phase C — Kernel rewrite

**P7. Big-bang layered rewrite of `subsystem.py` — landed (Option D split)**

> **Status (audited 2026-06-02):** Landed — `pyphi/subsystem.py` deleted; the
> stateless kernel lives in `pyphi/core/` (`repertoire_algebra.py`, `unit.py`,
> `tpm/`) with a `CandidateSystem` / `System` value type. Deviations from the
> plan below: formalism dispatch was hoisted to `pyphi.formalism` (Option D);
> `MacroSystem` was ported but retains `SystemAttrs` post-construction mutation
> rather than the proposed functor redesign.

Replace the 1422-line `Subsystem` god-object with a layered architecture:

- `CausalModel` — immutable: substrate + TPM. Zero computation.
- `CandidateSystem` — immutable: `(CausalModel, state, node_subset, cut)`. This is
  what `Subsystem.__init__` should have been. Exposes cheap derived properties only.
  `cut` is a constructor arg, not a hidden mode.
- `RepertoireAlgebra` — stateless functions taking `CandidateSystem` and computing
  repertoires. Caching is a decorator applied at this layer, **not** hidden state
  inside the system. This retires the `subsystem.py:99` 4-cache TODO by making caching
  one explicit memoization boundary keyed on
  `(CandidateSystem, mechanism, purview)`.
- `MechanismEvaluator` — parameterized by a `PhiFormalism`, implements
  `find_mip`, `phi`, `concept`. Stateless per call.
- `PhiStructureBuilder` — top-level driver, delegates to `formalism.evaluate_system`.

The `Concept.subsystem` back-reference (`compute/subsystem.py:89,113`,
`models/subsystem.py:198` TODOs) vanishes because evaluation takes an explicit
`CandidateSystem` argument.

`CausalModel.causal_marginalization(direction)` explicitly returns `CauseTPM` or
`EffectTPM` subtypes, labeled in the docstring against Eq. 3 and Eq. 4. The current
`_backward_tpm()` call in `Subsystem.__init__` is retired as an implicit side effect
and becomes a named, documented operation.

**Begin with a compatibility analysis of PR #138 and PR #105.** PR #138 (Feb 2026) is
recent and aligned; review its `unit.py` and `substrate.py` as candidates for
`core/unit.py` and `core/substrate.py`. PR #105 (diverged ~2019, predates IIT 4.0)
is a **design reference** for implicit TPMs and non-binary support, not ready code —
expect significant reconciliation work. Verify these PRs' abstractions are compatible
with each other and with the target architecture before committing to either.

P7 must also **port `MacroSubsystem`** as part of the rewrite. This is non-trivial:
`MacroSubsystem` (macro.py:161) subclasses `Subsystem` and its `__init__` calls
`super().__init__()` then **mutates** `self` via `SystemAttrs.apply()` (macro.py:238),
which directly assigns to 7 attributes (`cause_tpm`, `effect_tpm`, `cm`,
`node_indices`, `node_labels`, `nodes`, `state`) post-construction. This is
*fundamentally incompatible* with frozen value types. A "thin adapter" cannot bridge
this gap. The fix is to redesign `MacroSubsystem`'s constructor pipeline as a
`CausalModel → transform → CandidateSystem` chain (coarse-graining as a functor
from one model to another), which is architecturally correct but adds significant
scope to P7. Budget accordingly. Note also that `System.effect_tpm` is now a
`FactoredTPM` for all substrates (the binary state-by-node bridge is gone), so the
port must consume the factored form directly — the legacy `.tpm`/state-by-node
accesses in `macro.py` (e.g. `rebuild_system_tpm`, `SystemAttrs.apply`'s `effect_tpm`
handling) need migration as part of this work.

**This is the one project that must be big-bang, not incremental.** Incremental
extraction of a class with shared mutable cache state and conditional version
dispatch preserves the coupling it's trying to remove.

**Note:** Subsystem's real public surface is **not** narrow — there are 58 public
methods, 10 properties, 20+ import sites across the codebase, and MacroSubsystem
subclassing with mutation. However, the `SubsystemInterface` Protocol defined in
P3 serves as the explicit contract. The rewrite must satisfy that Protocol exactly;
everything not in the Protocol is free to change. This is why P3 is load-bearing.

- *Why here:* The center of gravity. Must follow P4–P6 because those remove the
  ambient coupling that would otherwise leak into the new layering.
- *Files:* `pyphi/subsystem.py` (deleted/replaced), new `pyphi/core/` package
  (`causal_model.py`, `candidate_system.py`, `repertoire_algebra.py`,
  `mechanism_evaluator.py`, `phi_structure_builder.py`), `pyphi/models/mechanism.py`
  (remove subsystem backreference), `pyphi/compute/subsystem.py`.
- *Risk:* Very high in absolute terms, but P1–P6 have been specifically sequenced to
  reduce it. Golden fixtures catch regression; Protocol types catch interface
  mistakes at type-check time; the formalism split has already excised the biggest
  conditional.
- *Leverage:* Enormous. Unblocks everything else.
- *Style:* Worktree-based big-bang. One PR, frozen old module until cutover.
  Optional `PYPHI_NEW_CORE=1` env flag for one release.

### Phase D — Model cleanup and consolidation

**P8. `models/mechanism.py` split + Distinction type + Φ-folds — landed (`db15baee`; `PhiFold` added later via P14b SP1, `95b8e5fe`)**

> **Status (audited 2026-06-02):** Split landed — `models/mechanism.py` →
> `ria.py` / `mice.py` / `distinction.py` / `distinctions.py` /
> `state_specification.py` (the plan's `state_spec.py`). **`PhiFold` has since landed
> in core** at `pyphi/models/ces.py` (`class PhiFold`, `CauseEffectStructure.fold()`,
> `big_phi_contribution`, analytical fold sums) — brought in by P14b sub-project 1
> (commit `95b8e5fe`, `phi-fold.feature.md`), as a type in `ces.py` rather than a
> separate `models/phi_fold.py`.

Split `models/mechanism.py` (1216 lines) into `ria.py`, `state_spec.py`, `mice.py`,
`distinction.py` (new, 4.0-native replacement for `Concept`). Replace hand-rolled
`__eq__`/`__hash__`/`__repr__` with frozen `dataclass` / `attrs` definitions. Now
that `Concept` holds no subsystem backreference (from P7), it is a genuine value type.

**Add `models/phi_fold.py`:** Φ-folds are a core IIT 4.0 concept (Albantakis et al.
2023 Section 2.2.3, Eq. 3-4) — a sub-structure of a Φ-structure consisting of a
single distinction and all relations involving it. Currently implemented only in the
matching research repo's `phi_fold.py` (111 lines), but they belong in
core PyPhi since they characterize how each distinction contributes to total Φ.
The `PhiFold` type is the natural unit for computing Φ_d(C(d(m))) — each
distinction's share of the overall Φ-structure. This is also foundational for the
matching/perception extension (P14b).

(The CES/FlatCES Liskov fix was moved to P3 since it's independent of P7.)

- *Files:* `pyphi/models/mechanism.py`, new `pyphi/models/distinction.py`,
  new `pyphi/models/phi_fold.py`.
- *Risk:* Low-medium. Golden fixtures cover this.
- *Leverage:* Medium. Unblocks P15 (Jupyter display), P14 (macro/actual rewrite),
  and P14b (matching/perception extension).

**P9. Unified cache observability + memory bound + dead-code removal**

**Status (landed 2026-05-08):** Done on `feature/p9-unified-cache`
(`f828d776..294a956f`, 10 commits; now merged to `2.0`).

Original plan was to replace the four `DictCache` instances with a single
memoization layer keyed on `(CandidateSystem, mechanism, purview)` plus a
`FrozenMap` canonical key type. After auditing the cache landscape (kernel
`_memoize`, module-level `@cache(...)` for combinatorics, instance-level
`DictCache`, `joblib_memory` for Hamming matrices) we agreed on a narrower
approach: each flavor solves a genuinely different problem, so unification
happens at the *observability/control* layer, not the *decorator* layer.

What landed:

- `CachePolicy` Protocol (`name`, `info()`, `clear()`) + process-local registry in
  `pyphi/cache/{policy,registry}.py`. Public surface
  `pyphi.cache.{info, clear_all, clear, register, unregister}` walks every
  registered cache uniformly.
- Kernel `_memoize` registers under `kernel.<fn>`; bounded by
  `MAXIMUM_CACHE_MEMORY_PERCENTAGE` via per-miss `cache_utils.memory_full()`
  check (closes the unbounded-growth hole in long notebook sessions).
- Module-level `@cache(...)` decorators in `partition.py` / `distribution.py` /
  `combinatorics.py` register under `<module>.<qualname>`.
- `Network.purview_cache` is anonymous (no registration). Originally
  registered under a per-instance name (`f"network.{id(network)}.purview_cache"`)
  for multi-Network visibility, but reversed when the registration was
  found to leak `PurviewCache` instances forever via the adapter's
  closure capture and to interact with `clear_all()` between tests in
  ways that crashed loky workers. Per-Network introspection is still
  available via `network.purview_cache.info()` (the `DictCache.info()`
  method) — `network` is the natural handle for that question.
  Transient `_ObjectCache` instances inside `jsonify.loads()` also stay
  anonymous.
- Threading assumption documented (single-threaded-per-process, Ray-isolated;
  no locks added).
- Dead code removed: `RedisCache` class (never instantiated in pyphi/, test/,
  docs/), `REDIS_CACHE` and `REDIS_CONFIG` config keys (zero live readers),
  conftest Redis fixture, `CACHING.rst` Redis section, benchmark Redis cache
  mode parameter, stale `|MICECache|` Sphinx alias. `joblib_memory` retained
  (live consumer in `metrics/distribution.py` for Hamming matrix disk cache).

What did *not* land (deferred):

- `(CandidateSystem, mechanism, purview)` content-hash key scheme. Kernel cache
  still keys on `id(cs)` per P7's design; works because `weakref.finalize`
  evicts on GC.
- `FrozenMap` as canonical key type in cache. Cosmetic; not load-bearing yet.
- Distributed / cross-process cache (the original `RedisCache` rebuild-on-config-change
  TODO at `cache/redis.py:37`). When this returns, it integrates with the
  `CachePolicy` Protocol established here. Likely surfaces during P11.
- **Mystery (largely resolved by Decision-7 reversal; partial deferral to P11):**
  During acceptance we found that `pyphi.cache.clear_all()` between every
  test + per-instance `Network.purview_cache` name registration caused
  `BrokenProcessPool: failed to un-serialize` worker crashes on
  `loky.get_reusable_executor`-based parallel cuts (golden `basic_iit3_emd`
  / `xor_iit3_emd`, IIT 3.0 + EMD). The registration triggers a closure
  (`lambda: (self.hits, self.misses)`) that keeps every PurviewCache alive
  forever in the registry; combined with `clear_all()` walking that
  growing list between every test, this produced the failure. We
  eliminated the leak by making Network purview caches anonymous (no
  registration). What we still don't fully understand is the mechanism
  by which the parent-side leak propagated to worker-side crashes —
  workers receive Networks via `cloudpickle` and never re-register on
  unpickle, so there's no obvious path from the parent's registry to
  worker state. Most plausible theory: timing/resource interaction
  between slow `clear_all` walks and loky's worker IPC. P11's
  parallelization redesign is the natural place to revisit if it
  surfaces again.

- *Files:* `pyphi/cache/{__init__,policy,registry}.py`,
  `pyphi/core/repertoire_algebra.py`, `pyphi/network.py`, `conftest.py`,
  `pyphi/conf.{py,pyi}`, `CACHING.rst`, `docs/conf.py`,
  `benchmarks/benchmarks/compute.py`. Tests:
  `test/test_cache_{policy,registry,integration}.py`.
- *Risk realized:* The `clear_all`-between-tests interaction described above.
  Worked around; deferred root-cause investigation.
- *Leverage:* `pyphi.cache.info()` enables observability for P13 benchmarking.
  `CachePolicy` Protocol is the integration target for any future distributed
  cache backend.

**P9.5. Math-fingerprint cache keys (cross-label cache reuse)** — *landed
(2026-06-27); see the dashboard row and the Wave 4 summary for the final shape.
The historical design sketch below is retained for context.*

The repertoire cache in `pyphi/core/repertoire_algebra._memoize` keys
on `(id(system), args)`. Two Systems whose substrates differ only by
labels (`state_space` or `node_labels`) produce mathematically identical
repertoires / SIA / CES, but currently get distinct cache entries —
wasted recomputation. Surfaced during P12b design discussion.

Cleanest fix: separate the cache key from object identity. Add a
`System._fingerprint` cached property (content-hash of factor bytes
+ cm + state-as-indices + partition content hash, deliberately omitting
labels). `_memoize` keys on the fingerprint instead of `id`. Dict
semantics on System / Substrate stay instance-based (preserves
user-facing label distinction); only the cache changes.

Same idea applies to other id-based caches in pyphi (`Network.purview_cache`
etc.) — needs an audit during this project. The deferred-from-P9 item
"`(CandidateSystem, mechanism, purview)` content-hash key scheme" is
this project's antecedent.

- *Why here:* Builds on P9's CachePolicy Protocol foundation. Independent
  of other in-flight projects.
- *Files:* `pyphi/core/repertoire_algebra.py`, `pyphi/system.py`, possibly
  `pyphi/network.py` (purview cache); test additions for fingerprint
  correctness and cross-label cache reuse.
- *Risk:* Low. Math-fingerprint correctness verified by Hypothesis tests
  asserting `equivalent_substrates → equal_fingerprint` and the converse
  for distinguishable substrates.
- *Leverage:* Eliminates redundant computation across label-distinct
  Systems. Particularly valuable when users explore the same substrate
  under different labelings (debugging, paper-reproduction, etc.).
- *Style:* ~1-2 days plus the audit. One focused PR.

### Phase E — Infrastructure refresh

**P10. Config split with result-object snapshotting — landed (2026-05-08)**

Three frozen dataclass layers (`FormalismConfig` 18 fields,
`InfrastructureConfig` 24 fields, `NumericsConfig` 1 field) wrapped in a
`ConfigSnapshot` value type, accessed through a `_GlobalConfig` facade
singleton. Hard break on flat uppercase access; layered reads
(`config.numerics.precision`), top-level writes routed via
`_FIELD_TO_LAYER` map (`config.precision = 6`), scoped writes via
`config.override(precision=6, parallel=True)` with build-time field-name
collision detection (zero collisions across all 43 options). Every
top-level result object (SIA for both IIT 3.0 and IIT 4.0, PhiStructure)
carries a `.config: ConfigSnapshot` set at construction time;
`result.config.as_kwargs()` round-trips through `config.override()`.
Layered YAML format supported via `pyphi.config.load_yaml` /
`pyphi.config.to_yaml`; old 1.x flat YAML raises with a rename-map
pointer.

**Deferred to follow-up:** `_GlobalConfig` is currently a thin facade
over the legacy `PyphiConfig` singleton (now `pyphi._conf_legacy`); a
future cleanup will replace it with a self-owning layered config and
delete the legacy module. The auto-load of `pyphi_config.yml` at import
time still uses the 1.x flat format; users opting into the nested format
invoke `pyphi.config.load_yaml(path)` explicitly.

**P10b. Finish the config cutover — drop ``_conf_legacy`` and the facade — landed (2026-05-09)**

Phase 1 (``__dir__`` for tab completion) landed at ``30a39700``; the
self-owning rewrite + module deletions landed across ``0236ea63`` and
``a4885a73``.

The three frozen dataclass layers (``FormalismConfig``,
``InfrastructureConfig``, ``NumericsConfig``) are now stored directly on
``_GlobalConfig`` and replaced via :func:`dataclasses.replace` on field
writes; there is no longer a wrapped legacy ``PyphiConfig`` instance
behind the facade. Validators move to per-layer ``__post_init__`` (the
generic ``Option`` descriptor's value-list / type checks are reproduced
where the suite exercises them); logging callback +
``distinction_phi_normalization`` warning move to
``pyphi/conf/_callbacks.py`` with an explicit ``mark_loaded`` flag that
suppresses warnings during default-state setup. ``fallback`` and
``parallel_kwargs`` move to ``pyphi/conf/_helpers.py``.

YAML auto-load of ``pyphi_config.yml`` at import time uses the layered
nested format; ``pyphi_config.yml`` is migrated. Legacy uppercase keys
raise :class:`ConfigurationError` with a pointer to the rename map.

Public surface: flat (``config.precision``), layered
(``config.numerics.precision``), and legacy uppercase
(``config.PRECISION``) reads/writes all work; the uppercase form is
syntax sugar via case-folding. Wholesale layer replacement
(``config.numerics = NumericsConfig(...)``) is now supported (was
intentionally blocked during the cutover phase). ``override``,
``snapshot``, and ``install_snapshot`` keep their semantics.

``pyphi/_conf_legacy.py`` and its stub deleted (~1100 lines);
``pyphi/conf/legacy_global.py`` renamed to ``pyphi/conf/_global.py``;
the descriptor-pattern tests in ``test/conf/test_config.py`` and the
``Config`` / ``Option`` / ``PyphiConfig`` re-exports are dropped (no
public-surface users remained).

**Acceptance:** golden 17/17 unchanged, hypothesis 21 green, fast unit
lane 926 passed (down from 939 — descriptor-pattern tests deleted),
ruff clean, pyright at 2.0 baseline.

**Original P10 design** (kept for reference):

Split `pyphi/conf.py` (1121 lines) along the three layers that P4–P9 reveal:

- `FormalismConfig` (~15 options) — bundled into the `PhiFormalism` object.
- `InfrastructureConfig` (~20 options) — parallelization, caching, logging.
- `NumericsConfig` (~5 options) — precision, comparison tolerance.

The global singleton becomes a thin facade dispatching to these. **Every result
object gets a snapshot of the relevant config layer attached** (the PROJECTS.md
"attach config to SIA" item, generalized to all result objects). Use frozen
dataclasses; `pydantic` only for YAML loading if desired, not in the hot path.

- *Why here:* Needs to follow P4–P7 because only then do you know which config keys
  are formalism-scoped, which are infrastructure, and which are global.
- *Files:* `pyphi/conf.py` → `pyphi/conf/formalism.py`, `infrastructure.py`,
  `numerics.py`, `legacy_global.py`. `pyphi/conf.pyi`. All call sites using `config.*`.
- *Risk:* Medium. Touches user-facing API; keep `from pyphi import config` working.
- *Leverage:* High for reproducibility; unblocks P11 (parallelization config
  threading to workers).

**P11. Parallelization redesign with `Scheduler` Protocol**

Define `Scheduler` protocol: `map_reduce(fn, items, reducer) -> result`. Concrete
implementations:

- `LocalProcessScheduler` (`joblib + loky`; not Ray — the PROJECTS.md entry is
  stale). Default for GIL-enabled runtimes.
- **`LocalThreadScheduler`** (`concurrent.futures.ThreadPoolExecutor`). Default
  for free-threaded runtimes (Python 3.13t and later). **Requires P6a + P6b
  complete** (graphillion drop and globals audit). Big wins: shared cache
  across workers, no pickling cost for `Subsystem`/`CandidateSystem`/`Repertoire`,
  generators cross thread boundaries without materialization, cheap spawn for
  small tasks.
- `DaskScheduler` using `dask.distributed` + `dask-jobqueue` for SLURM/PBS/LSF/SGE.
- `HTCondorScheduler` via `htcondor-dask` or a direct `condor_submit` adapter.

**Runtime backend selection.** At scheduler construction:
```python
def default_local_scheduler() -> Scheduler:
    if not sys._is_gil_enabled():
        return LocalThreadScheduler()
    return LocalProcessScheduler()
```
Users can override via `config.PARALLEL_BACKEND`.

Clean separation between *algorithmic* tree-reduction (`parallel/tree.py`) and
*backend-specific* work dispatch. Propagate through all the `TODO(4.0) parallelize`
call sites in `compute/subsystem.py`, `new_big_phi/__init__.py:795,802,810`.

Implement generator-aware dynamic chunking — sample the first N tasks, estimate
per-task cost, then chunk the remainder by target batch wall time (~1s). This
addresses the `PROJECTS.md` heterogeneous-chunking concern: IIT iterates over
combinatorial sets whose elements range in size 1..(2^n − 1), so static chunking
is hostile. Generator composition is preserved throughout — dask and joblib both
support streaming. **Note:** chunking matters less for `LocalThreadScheduler`
(no pickling cost) but still matters for cache locality and progress reporting.

Re-enable parallel tests in CI (currently excluded). Until this project lands, mark
them `xfail` instead of `skip`. Add a no-GIL CI matrix entry that runs the
tests with `PYTHON_GIL=0` after P6b lands.

**Possibly investigate the P9 cache/loky mystery here.** P9 hit a
`BrokenProcessPool: failed to un-serialize` on
`loky.get_reusable_executor` parallel cuts (golden `basic_iit3_emd` /
`xor_iit3_emd`) when `pyphi.cache.clear_all()` ran between tests with
per-instance `Network.purview_cache` name registration enabled. We
removed the cause by making Network purview caches anonymous (eliminating
the registry leak), but the precise mechanism by which the parent-side
leak crashed workers was never confirmed — workers receive Networks via
`cloudpickle` and never re-register on unpickle, so there's no obvious
propagation path. If P11's loky/cloudpickle boundary audit doesn't
incidentally explain it, file as a curiosity rather than a P11 deliverable.
See ROADMAP P9 deferred items above for full detail.

- *Why here:* Mostly independent of P4–P9 because `parallel/` has its own clean
  abstraction, but needs P10's config snapshotting so workers receive an explicit
  config (or share one safely under no-GIL) instead of reading globals. Also
  depends on P6a + P6b for the `LocalThreadScheduler` to actually keep the GIL
  off; without those, `LocalThreadScheduler` would still work but graphillion
  imports would re-enable the GIL the moment relations are computed.
- *Files:* `pyphi/parallel/`, new `parallel/backends/{local_process,local_thread,dask,htcondor}.py`,
  `parallel/scheduler.py`.
- *Risk:* Medium for the process backend; high for the thread backend (concurrency
  bugs, race conditions on any remaining shared state). Mitigated by P2 property
  tests running in both modes and by the P6a globals audit.
- *Leverage:* Very high. Enables large-scale experiments; prerequisite for P13.
  No-GIL thread mode is potentially transformative for mechanism-level
  parallelism (small tasks, cache-friendly).

**Status (scope cut for 2.0, 2026-05-09):** P11 ships `LocalProcessScheduler`
+ `LocalThreadScheduler` fully implemented, plus a `DaskScheduler` skeleton
(import lazy, `map_reduce` raises `NotImplementedError`). The skeleton
exists to exercise the `Scheduler` Protocol against three call shapes
(loky pool, thread pool, dask client) so the abstraction is right; cluster
deployment fills it in later. **`HTCondorScheduler` and the full Dask
implementation are a follow-up** (now Wave 4 / "P11 cluster backends" in the
[schedule](#remaining-20-work) — *not* the sparse-inversion P18; the old shared
`P18` label is retired) — additive behind the stable Scheduler Protocol. The
Scheduler Protocol shape is the contract that unblocks them; nothing else
in the 2.0 roadmap depends on cluster backends.

**Status (done, 2026-05-09):** Landed on `feature/p11-parallelization-redesign`
across nine phase commits. Spec at
`docs/superpowers/specs/2026-05-09-p11-parallelization-design.md`; plan at
`docs/superpowers/plans/2026-05-09-p11-parallelization.md`. Notable
deliverables: `Scheduler` Protocol + three concrete schedulers (Process/Thread
implemented, Dask stub); per-call `ConfigSnapshot` propagation via closure
with worker-side dedup; `_GlobalConfig.install_snapshot()` for durable
snapshot application; cost-sampling chunking in `parallel/sampling.py`
replacing the dead-code `chunking.py`; frozen-formalism dataclass conversion
absorbing the deferred P10 Phase 4 follow-through; re-enabled parallel tests
in CI. **Deferred / open:** the P9 loky/cloudpickle `BrokenProcessPool`
intermittent (~50% rate) on `basic_iit3_emd` / `xor_iit3_emd` goldens —
test_golden_regression skips on detection rather than failing CI; root-cause
investigation queued as a separate post-2.0 item. No-GIL CI matrix (`PYTHON_GIL=0`)
still gated on P6b. No-GIL safety audit of `DictCache` likewise gated on P6b.

**P11.5. `pyphi.compute` relocation — done (2026-05-09)**

Folded `pyphi.compute.subsystem` into the IIT 3.0 formalism module
(`pyphi.formalism.iit3`) and `pyphi.compute.network` into substrate-level
helpers (`pyphi.substrate.systems`, `reachable_systems`, `possible_complexes`).
The legacy `pyphi.compute` namespace is gone.

**P11.6. Paper-aligned user-facing type rename — done (2026-05-09)**

Renamed `pyphi.Network → pyphi.Substrate` and `pyphi.Subsystem →
pyphi.System` to match IIT 4.0 paper terminology. The flat `Substrate`
holds TPM + connectivity matrix + node labels (no separate Topology
layer); `System` wraps a `Substrate` with state, node subset, and an
optional cut. Config keys `SUBSYSTEM_*` renamed to `SYSTEM_*`. The
package `pyphi.network_generator` became `pyphi.substrate_generator`.

**P11.7. Paper-aligned model-class rename: ``CauseEffectStructure`` /
``PhiStructure`` / ``Concept`` / ``Distinction`` — landed (2026-05-09, ``7c4bc012``)**

The IIT 4.0 paper's terminology and PyPhi's class names diverge in two
places. Both should be reconciled.

*Concept vs distinction.* IIT 3.0 uses *concept*; IIT 4.0 (Albantakis
et al. 2023) uses *distinction*. The user-facing canonical name in 2.0
is `distinction`. The IIT 3.0 native idiom (``concept(s, m, purviews=...)``)
remains accessible as `pyphi.formalism.iit3.concept` for IIT 3.0
callers; the top-level `pyphi.formalism.distinction` does not carry
the 3.0 ``purviews=`` kwargs. ``System.concept()`` is removed in
favor of ``System.distinction()``. *Status: landed (``7c4bc012``;
fragment ``concept-distinction-rename.change.md``).*

*Cause-effect structure vs Φ-structure (Albantakis 2023, p11).* The
paper distinguishes two terms that PyPhi conflates:

- *Cause-effect structure* — distinctions + relations of *any candidate
  system* (reducible or not).
- *Φ-structure* — the cause-effect structure of a *complex*
  (a maximally irreducible substrate).

Today PyPhi's ``CauseEffectStructure`` class holds *just distinctions*
(no relations) — misnamed for IIT 4.0 — and ``PhiStructure`` holds
distinctions + relations regardless of complex status — misnamed
because Φ-structure carries the complex invariant.

The rename:

- ``CauseEffectStructure`` (current; just distinctions) →
  ``Distinctions`` (or ``DistinctionSet``).
- ``PhiStructure`` (current; distinctions + relations) →
  ``CauseEffectStructure`` — paper-aligned for any candidate system.
- ``System.phi_structure()`` method →
  ``System.cause_effect_structure()``. Available on any system.
- The term *Φ-structure* becomes a semantic / docstring term used in
  SIA contexts to communicate the additional complex invariant
  ("the cause-effect structure of a complex"), not a separate type.
  Optionally: a thin ``PhiStructure(CauseEffectStructure)`` subclass
  that SIA results use as a marker — only if it ends up load-bearing.

*Status: landed* in ``7c4bc012`` (fragment
``p11.7-ces-phistructure-rename.change.md``): ``CauseEffectStructure`` →
``Distinctions`` and ``PhiStructure`` → ``CauseEffectStructure``, with the
method exposed as ``System.ces()`` rather than the
``System.cause_effect_structure()`` proposed above. It touched model
definitions, metrics, jsonify, golden fixtures, and the public surface.

**P11.8. Performance regression gate + benchmark suite rewrite**

*Motivation.* During the 2.0 work we shipped a 4-day-old structural
change to ``IIT4_2026Formalism`` (5 nested defensive ``config.override``
calls per partition) that interacted catastrophically with a 3-year-old
latent ``atomic_write_yaml`` callback to produce a 60-300x slowdown on
the 2026 hot path. Goldens caught nothing because they were correctness
gates, not performance gates; the suite wall-time crept from minutes to
13 minutes and that felt like *the cost of doing more work* until we
profiled. The 2026 issue is fixed (commit ``7c2e2cd2`` removes the YAML
write), but the lesson is: structural refactors in hot paths need a
perf gate, not just correctness gates. P12 (non-binary) and P13
(Zaeemzadeh pruning) both touch hot paths and are the next likely
sources of perf regressions; the gate should be in place before they
land.

*Why this is bigger than "wire ASV into CI".* The ``benchmarks/``
suite predates the 2.0 architecture by years — every import is broken
(``pyphi.Subsystem``, ``pyphi.compute``, ``examples.basic_subsystem``,
``subsys._repertoire_cache.clear()``). The class names use
"BenchmarkConstellation" — terminology that predates *concept*, let
alone *distinction*. The TODO at the top of
``benchmarks/benchmarks/subsystem.py`` notes that even
``@config.override`` couldn't be used "because it doesn't exist in the
entire project history". The suite is effectively a museum piece. We
have to design what to benchmark from scratch, in the 2.0 vocabulary,
on the 2.0 hot paths.

*Two-tier proposal.*

**Tier 1 — Immediate inline perf budget (small, ships first).** A
handful of ``pytest.mark.perf`` assertions in the fast golden lane:
``basic_iit4_2026 must complete in <5s``,
``basic_iit3_emd must complete in <3s``, etc. Wall-time-based, with
generous margins (~5x typical) so they catch *catastrophic* regressions
without being brittle on slow CI runners. Run on every PR. Cheap
insurance. ~30 lines of code. Catches the class of regression we just
hit (the 2026 path going from 0.3s to 84s wouldn't have survived a 5s
budget).

**Tier 2 — Rewrite the benchmark suite for the 2.0 architecture.**
Design questions worth taking seriously rather than mechanically
porting:

  - *What to benchmark, parameterized by what?* The 2.0 architecture
    has 3 formalisms × N substrates × {sequential, parallel} ×
    {warm cache, cold cache}. A naive cross product is too many
    combinations to track. Pick a small representative grid (e.g.
    {basic, xor} × {iit3_emd, iit4_2023, iit4_2026} × cold) and a
    smaller set of "edge" benchmarks for specific concerns
    (large substrate scaling, parallel speedup, cache hit-rate
    sensitivity).
  - *Which operations?* SIA dominates wall time; but smaller-grain
    operations (``find_mip``, ``find_mice``, single ``distinction``,
    repertoire computation) are useful for localizing regressions. A
    layered set rather than only end-to-end.
  - *Wall time vs counter-based.* Wall time is platform-sensitive
    (~2-3x variance across CI runners). Counter-based measurements
    (``cProfile`` call counts on hot frames, kernel cache hit/miss
    counts, partition evaluation counts) are more stable but require
    upfront design. ASV supports both; the question is which signal
    we trust to fail a build vs only post a warning.
  - *Threshold policy.* When does a 10% regression fail CI vs warn?
    20%? This is policy, not engineering — and the answer changes
    once we have a baseline.
  - *Where does ASV run.* Nightly on develop is the safe answer. PR
    integration is harder because ASV's "compare two commits" mode
    needs both checkouts available, which CI runners don't natively
    do.

*Sequencing.* Tier 1 lands as a small commit (couple hours of work)
*before* P12 starts. Tier 2 is its own multi-day project, scoped
between Tier 1 landing and P12 starting — or punted to P15 if
schedule pressure makes it impractical, but with the inline budget
tier in place to bridge the gap.

*Files.* ``benchmarks/`` (rewrite), ``benchmarks/asv.conf.json``
(point at ``2.0`` not ``develop``), new
``test/integration/test_perf_budget.py`` (Tier 1), ``.github/workflows/`` (new
nightly), ``ROADMAP.md`` (mark P15's Layer D as superseded).

**P11.9. Congruence resolution: make tied-state semantics safe by construction — landed (2026-05-09)**

Implemented as **Option C** (type-level). ``Distinctions`` is now a
shared base class with two marker subtypes:
:class:`pyphi.models.distinctions.UnresolvedDistinctions` (raw
computation result; per-distinction tied states not disambiguated) and
:class:`pyphi.models.distinctions.ResolvedDistinctions` (post
``resolve_congruence``; required by
:func:`pyphi.relations.relations` and the ``distinctions`` field of
:class:`pyphi.models.ces.CauseEffectStructure`). The boolean
``_resolved_congruence`` flag and the runtime ``PyPhiWarning`` in
``relations()`` are deleted — passing an ``UnresolvedDistinctions``
where a ``ResolvedDistinctions`` is required is a static type error.

For degenerate substrates whose SIA is null (NO_STRONG_CONNECTIVITY
etc.), ``phi_structure`` resolves against
``system_intrinsic_information(system)`` instead of skipping
resolution. The fig5b paper-example fixture is regenerated from 2
unfiltered distinctions to 1 resolved distinction; all other phi_structure
fixtures are unchanged.

Landed at commit ``065e7228``.

**Original design discussion** (kept for reference):

In IIT 4.0, a distinction can have multiple *tied* specified states for
its cause and effect MICs. The "true" specified state of each
distinction is determined only after the system-level SIA produces a
``system_state`` direction; ``Distinctions.resolve_congruence(system_state)``
then filters and selects per-distinction states to match that direction.
Until resolution happens, downstream code that operates on the
distinctions (relations, plots, fold counting, ces_distance) can
silently produce wrong results — different distinctions may pick
different unresolved-tied states, relations between them may include
"phantom" overlaps that wouldn't exist after resolution, and the
output looks plausible.

Today's handling is brittle:

- ``Distinctions.__init__`` sets ``_resolved_congruence=False`` by
  default. ``Distinctions.resolve_congruence(system_state)`` returns a
  new ``Distinctions`` with the flag set to ``True``.
- ``pyphi.relations.relations()`` checks the flag and emits a
  ``PyPhiWarning`` (not an error) if it's ``False``. The warning is
  easy to miss, easy to silence, and arrives after the wrong relations
  have already been computed and possibly stored.
- The official ``pyphi.formalism.iit4.phi_structure()`` pipeline calls
  ``distinctions.resolve_congruence(sia.system_state)`` correctly. But
  any caller obtaining distinctions another way (``System.all_distinctions()``,
  loading from JSON, regenerating after a config change, manually
  constructing) gets unresolved distinctions and no enforcement.
- There is no type-level distinction between ``UnresolvedDistinctions``
  and ``ResolvedDistinctions``; the same Python class represents both
  states, with the difference encoded in a Boolean flag.

Three design options, in increasing order of investment:

**Option A — strict runtime (smallest change).** ``relations()``
raises instead of warns when ``resolved_congruence`` is False. Every
other downstream consumer (ces_distance, fold counting, visualize)
adds the same check. Same boolean flag, same pipeline; just
``error`` not ``warn``.

**Option B — lazy resolution.** Drop the flag entirely. ``Distinctions``
stores the unresolved-tied form. Every downstream operation that
needs resolved state takes ``system_state`` as a required argument
and resolves on the fly. Trades the flag for a parameter; less safe
than A if callers default ``system_state`` to something arbitrary.

**Option C — type-level (illegal states unrepresentable).**
Introduce ``UnresolvedDistinctions`` and ``ResolvedDistinctions`` as
distinct types. Functions like ``relations()``, ``ces_distance()``,
``CauseEffectStructure.__init__`` take only ``ResolvedDistinctions``;
trying to pass an ``UnresolvedDistinctions`` is a static type error.
Resolution is a typed transition: ``UnresolvedDistinctions.resolve(system_state)
→ ResolvedDistinctions``.

Recommendation: **Option C**. The IIT 4.0 paper's correctness story
already distinguishes "the bag of distinctions a candidate system
supports" from "the bag of distinctions whose states have been
disambiguated by the SIA winner" — those are different mathematical
objects, and PyPhi should treat them as different runtime types.
Option A is also acceptable as a faster fix if Option C scope is
prohibitive; Option B is not recommended because it pushes safety
onto every caller.

Sequencing: this is correctness work, not feature work, and could go
just before P14 (which will heavily exercise distinctions through
the macro path) or interleaved with P14 if the macro port surfaces
related issues. Either way before P12 — non-binary alphabets
multiply the number of tied states per distinction, making
incorrectly-handled congruence even more dangerous.

*Files (Option C scope):* ``pyphi/models/distinctions.py`` (split
class), ``pyphi/relations.py`` (tighten signature), ``pyphi/models/ces.py``
(``CauseEffectStructure`` requires resolved distinctions), the IIT 4.0
phi_structure pipeline (already correct, just retype), all callers of
``System.all_distinctions()`` (audit how the result is used), tests
for both branches.

---

## Updated 2.0 ordering (2026-05-09) — superseded

> **Superseded by the [Status Dashboard](#status-dashboard) + [Remaining 2.0 Work](#remaining-20-work) (2026-06-13).**
> Kept for the per-item design rationale and commit history in the entries below; **not** a status
> record. Where this section and the dashboard disagree, the dashboard is correct.

The original Phase A–H letters captured logical groupings (safety net,
formalism split, kernel rewrite, model cleanup, infrastructure refresh,
features, downstream cleanup, approximations). The phases are still
useful as conceptual labels, but recent work has produced enough new
information — the YAML-write performance bug, the ``actual.py``
breakage, the staleness of the benchmark suite, the size of the dark
test inventory — that a deliberate re-ordering pass is in order.

**Schedule for remaining 2.0 work:**

1. **P11.7 — CES / Φ-structure rename.** *(landed 2026-05-09, commit
   ``7c4bc012``.)* User-facing renames are free while pre-release;
   once 2.0 ships they cost a deprecation cycle. Closes the rename
   trilogy (Network/Subsystem, Concept/Distinction, CES/Φ-structure).

2. **P10b — Finish the config cutover.** *(landed 2026-05-09, commits
   ``30a39700`` / ``0236ea63`` / ``a4885a73``.)* ``_conf_legacy.py``
   deleted, ``_GlobalConfig`` is self-owning,
   ``pyphi.config.<TAB>`` shows leaf settings directly, YAML auto-load
   uses the layered nested format. Sequenced before P14 so the dark
   tests P14 will re-enable migrate exactly once against the final
   config API.

3. **P11.9 — Congruence resolution: type-level safety.** *(landed
   2026-05-09, commit ``065e7228``.)* Implemented as Option C:
   ``Distinctions`` split into ``UnresolvedDistinctions`` /
   ``ResolvedDistinctions`` marker subtypes. Functions that need
   resolved state (``relations``, ``CauseEffectStructure``) accept
   only ``ResolvedDistinctions`` — static type error otherwise. Boolean
   flag and runtime warning deleted. Degenerate-SIA fallback resolves
   against ``system_intrinsic_information`` (regenerated fig5b
   fixture).

4. **P14 — ``actual.py`` resurrection.** *(landed 2026-05-09, commit
   ``71d22611``.)* Scope narrowed to ``actual.py`` only.
   ``pyphi.actual.TransitionSystem`` (frozen dataclass parametric in
   ``Direction``) satisfies ``SystemPublicInterface``; ``Transition``
   becomes a frozen wrapper. The 826 lines of previously-skipped
   ``test/test_actual.py`` are back online, plus paper-fixture
   acceptance tests against Albantakis et al. 2019. Bundled config
   audit nests ``formalism`` into ``iit`` / ``actual_causation``
   sub-namespaces, applies a uniform ``*_distance`` → ``*_measure``
   rename map, and removes the orphaned concept-style cuts machinery.
   Macro work split off into its own paper-faithful project (item 10
   below).

5. **P11.8 Tier 1 — inline pytest perf budget.** *(landed; spec
   ``cad8a967``, plan ``2d88dd78``, implementation ``ea8ebcf6``.)*
   Inline ``@pytest.mark.perf`` wall-time floors on 5 hot-path
   fixtures (``basic_iit3_emd`` / ``basic_iit4_2023`` /
   ``basic_iit4_2026`` / ``xor_iit4_2026`` /
   ``logistic3_k8_iit4_2026``), catching catastrophic regressions of
   the form previously experienced (60–300x on
   ``IIT4_2026Formalism``). Hardcoded per-fixture wall-time budgets
   (3–8s), not a median formula.

6. **P12 — Non-binary units.** *(landed — P12a factored TPM + P12b
   multivalued units; k>2 supported through the SIA/CES pipeline with
   binary goldens byte-identical. AC k-ary deferred. See Phase F.)*

7. **P13 — Zaeemzadeh upper bounds.** *(partial — upper-bound option
   merged via PRs #56–#59 + the `ErrorInfo` protocol (`kind` Literal incl.
   `upper_bound`); the pruning feature
   itself, shadow-mode gate, and spec/changelog remain. See Phase F.)*
   Pure feature; P12's alphabet generalization (its dependency) is done.

8. **P14b — Matching/perception fold-in.** In scope for 2.0 under the
   completion gate — it brings `phi_fold` into core, closing P8.
   Self-contained (its public surface is a new top-level package), so
   it is the cleanest *last-resort* deferral to 2.1 only if the
   schedule truly slips.

9. **P11.8 Tier 2 + P15 — Surface-freeze bundle.** Benchmark suite
   rewrite, ASV-in-CI, ``jsonify`` retirement, test reorganization,
   docstring sweep, Sphinx architecture guide,
   ``__repr__`` / ``_repr_html_``, ``ToPandasMixin`` extensions,
   deferred-registry sweep (P9 loky mystery, no-GIL CI matrix entry,
   ``_conf_legacy.py`` confirmed gone), open-PR triage,
   ``migration-2.0.md``. Tier 2 of P11.8 lives here because the
   benchmark rewrite naturally pairs with the docstring/repr/jsonify
   pass. After the surface freeze, the post-freeze performance items
   **P17** (characterization) then **P18** (sparse inversion) land —
   internal-only, so they don't reopen the frozen surface — and the
   official 2.0 release follows their completion (or their explicit
   post-2.0 deferral if scoping shows them too large).

   **Open subdecision: config storage construct.** ``pyphi.conf``
   today uses frozen :class:`~dataclasses.dataclass` instances for
   the three layers, with substantial custom scaffolding around
   them (``_GlobalConfig`` facade with ``__getattr__`` / ``__setattr__``
   / ``__getitem__`` / ``__setitem__`` / Mapping protocol routing,
   ``FIELD_TO_LAYER`` flat-name mapping, ``_rebuild_nested`` for
   immutable updates, layer-replacement callbacks). The scaffolding
   handles flat-namespace ergonomics that dataclass alone can't
   provide. Candidate alternatives, in increasing migration cost:

   - **dataclass (status quo).** stdlib, no dep, frozen + validators
     via ``__post_init__``, `fields()` introspection used by
     ``_iter_leaf_paths``. Custom scaffolding stays.
   - ``attrs``. Adds the dep; built-in ``@validator`` shortens
     ``__post_init__`` boilerplate; otherwise similar. Net win small.
   - ``msgspec.Struct``. The natural P15 alignment — designed for
     JSON / YAML / msgpack (de)serialization, tagged-union
     discrimination matching the canonical ``__class__`` shape that
     P11.87 documented in :mod:`pyphi.jsonify`, validators-as-types,
     much faster (de)ser. Substantial refactor but pays for itself
     when ``jsonify`` retires. **Recommended target.**
   - ``pydantic.BaseModel``. Rich validators, heavy dep, ergonomic
     ``model_dump`` / ``model_validate``. Overkill for an
     internal config store; better suited to user-facing input
     validation.
   - Flat ``TypedDict`` + dict-of-validators. Drops immutability +
     runtime validation; sidesteps the layered-class shape entirely.
     Loses too much.

   When P15 picks msgspec for serialization, migrate the config
   layers in the same pass — the canonical JSON shape already lines
   up with the tagged-union pattern msgspec supports.

   **Open subdecision: per-formalism IIT config split.** ``IITConfig``
   currently carries fields for both IIT 3.0 and IIT 4.0, with the
   ``version`` string switching dispatch. After P11.95d this is a
   visible code smell: ``presets.iit3`` overrides ~6 fields and 5
   other fields (``system_phi_measure``, ``specification_measure``,
   ``system_partition_include_total``, ``relation_computation``,
   ``state_tie_resolution``, ``shortcircuit_sia``,
   ``distinction_phi_normalization``) are documented no-ops on the
   3.0 path — they exist on the dataclass but are guarded out at
   the call boundary. The implicit-default audit table in
   ``presets.iit3``'s comment block is the cost of that asymmetry.

   Proposed direction (pair with the construct subdecision above):
   sum-type ``config.formalism.iit: IIT3Config | IIT4Config`` with
   a shared base (or :class:`~typing.Protocol`) for genuinely common
   fields (``mechanism_partition_scheme``,
   ``purview_tie_resolution``, ``mip_tie_resolution``,
   ``assume_partitions_cannot_create_new_concepts``,
   ``single_micro_nodes_with_selfloops_have_phi``). Each variant
   carries only the fields its formalism's code actually consumes;
   IIT 4.0-paper-only fields literally don't exist on
   ``IIT3Config``. Switching formalisms swaps the variant rather
   than flipping a ``version`` string.

   Tradeoff: migration churn. Every consumer reading
   ``config.formalism.iit.X`` for X outside the shared subset has
   to narrow on the variant (or accept :class:`AttributeError` at
   call time). The compensation is that pyright catches "IIT 3.0
   code accidentally reads a 4.0-only field" at type-check time
   rather than via an audit six months later — exactly the class
   of error P11.95d's ``mip_tie_resolution`` finding represented.

   Pairs naturally with P11.95e (post-2.0 code-path-divergence
   audit): if ``IIT3Config`` lacks ``distinction_phi_normalization``
   as a field, the auditor doesn't need to ask "does any 3.0 code
   path read it?" — the type system has answered. Sum-type and
   msgspec migration land in the same P15 pass; the canonical
   JSON shape's tagged-union ``__class__`` discriminator extends
   naturally to discriminating ``IIT3Config`` from ``IIT4Config``.

10. **Macro framework — Marshall 2024 intrinsic units.** In scope for
    2.0, ahead of the P15 surface freeze (reverses the 2026-06-03
    carve-out; the macro surface must exist before the freeze can
    cover it). Paper-faithful implementation per Marshall, Findlay,
    Albantakis, Tononi 2024 ("Intrinsic Units"). Three sub-projects:

    - **SP1 — evaluation machinery** *(landed; spec ``1fb750aa``,
      plan ``e8fbac6b``, implementation ``6dcbf5ef``..``7b036e1d``)*:
      ``pyphi/macro/`` package with ``MacroUnit`` (hierarchical meso
      constituents, sliding-window mappings $g_J$ over $\tau$ micro
      updates, background apportionment $W^J$), the four-step macro
      TPM construction (Eqs. 26-40, Steps 2+4 fused), and
      ``MacroSystem`` as a ``System`` subclass over a synthetic macro
      substrate with the cause TPM overridden. Replaced legacy
      ``pyphi/macro.py`` outright. Identity macroing reproduces
      ``System`` results exactly (including proper-subset background
      conditioning, which pins Eqs. 33-34 against IIT 4.0 Eq. 4);
      both paper examples reproduce at the authors' committed
      precision under the bare ``iit4_2023`` preset (legacy
      ``SET_UNI/BI`` $\equiv$ ``DIRECTED_SET_PARTITION``, confirmed
      bit-for-bit). Known upstream discrepancy, documented in the
      acceptance tests: the authors' committed Example 1 macro TPM is
      hand-entered and contains a rounding ($0.006833$ for $0.0615/9$)
      and a hand-entry error ($0.9212$ where the construction gives
      $0.96^2 = 0.9216$), so the construction's $\varphi_s$ golden is
      $1.0040208141253277$ rather than their $1.0039763812908649$;
      Example 2's TPM is computed in their code and matches the
      construction to machine precision, with $\varphi_s$ reproduced
      bit-for-bit.
    - **SP2 — intrinsic-unit criteria and search** *(landed; spec
      ``285843a``, plan ``bc365e3``, implementation
      ``8a40392``..``acb4556``)*: ``pyphi/macro/criteria.py``
      (Eqs. 15-16 verdicts with witnesses, ``unit_integration``,
      ``judge_candidate``) and ``pyphi/macro/search.py``
      (``SearchBounds``, bounded mapping enumeration, the
      intrinsic-unit recursion, the valid-system set $\mathbb{P}(u)$,
      and the Eq. 19 ``complexes()`` driver returning winners, ties,
      and the full evaluation record). The default-bounds driver
      recovers Example 1's macro system as the unique complex at the
      SP1 construction golden ($1.0040208141253277$). Two pins beyond
      the spec, both forced by experiment: (1) candidate mappings are
      canonicalized up to state-label complementation — a table and
      its complement yield bitwise-identical $\varphi_s$ (relabeling
      isomorphism), so literal enumeration makes Eq. 19's strict
      inequality unsatisfiable; counts halve (min EXHAUSTIVE 7, cap-8
      127). (2) The authors' committed ``bu`` summary is stale: its
      all-zero 1-/2-unit values reproduce only under old pyphi's
      ``SINGLE_MICRO_NODES_WITH_SELFLOOPS_HAVE_PHI`` default (false),
      contradicting their committed config and their sfn result set
      (which require true); replaying their pinned pyphi ``941c65a``
      with their committed config gives $\varphi_s(A) = \varphi_s(B)
      = 1.0$ and an unreachable $\{C\}$, matching the 2.0 pipeline.
      Tests pin the consistent convention; the bu driver verdict is
      complexes $= \{A\}, \{B\}$ (the singletons beat ABC's
      $0.8300749985576875$), so the example's bottom-up story does not
      survive the consistent convention. Queued for the authors
      alongside SP1's Example 1 TPM finding and the spec's
      $f(U^J, W^J)$ subset-semantics question. Also queued: Eq. 19
      read literally diverges from the recursive identification the
      same paper describes for Eq. 8 (and from Marshall 2023
      Alg. A1) on chain topologies, where an already-excluded
      candidate would veto a third, disjoint system; the recursive
      reading was ruled canonical and is what the driver implements
      (see the Complex-unification dashboard row).
    - **SP3 — reference goldens** *(landed; spec ``9cc97a2``, plan
      ``db1d12a``, implementation ``bd92169``..``27ff5c3``)*: the ten
      result sets from the authors' repository (commit ``48471b5d``)
      committed verbatim under ``test/data/intrinsic_units/`` and frozen
      as regression goldens in ``test/macro/test_macro_goldens.py``:
      fast micro sweeps (cg/min/sfn/sfnn/sfs, 63 values), the bu
      documented-deviation battery (pins both the stale committed
      zeros and the consistent convention's values), the complete bbx
      sweep (all 251 committed values, including the 29 irreducible
      large subsystems, now fast enough to run by default), and the
      macro-network goldens from the authors' macro TPMs. The
      committed ``*_macro`` values are subsystems of standalone macro
      *networks* (macro-level background conditioning), a different
      object from the intrinsic-units candidate systems, which get
      project-recorded goldens alongside. **Correction to this entry's
      earlier claim:** no published anchor for the
      nonempty-apportionment path (Eq. 29) exists -- the authors'
      code never apportions background, and apportionment provably
      cannot reproduce their macro singletons (invisible at update
      grain 1; ~1e-15 at grain 2). A project-recorded apportioned-
      candidate golden provides the path's end-to-end regression
      coverage instead. New upstream findings recorded in the data
      README: bbx_micro is missing 4 of 255 subsystems; several
      committed large-subsystem values are unclamped float noise
      (~1e-17, some negative).
    - **Search parallelization** *(landed; spec ``39e2bc7``, plan
      ``2ca3d47``, implementation ``aee9c84``..``5fa69c4``)*: the search
      drivers parallelize their independent ``phi_s`` evaluations
      across processes through the existing ``MapReduce`` engine and a
      new ``config.infrastructure.parallel_macro_system_evaluation``
      per-site option (off by default; per-call ``parallel_kwargs``
      also accepted). The recursion is batched by footprint-size class
      (each class is mutually independent because ``f(U^J, W^J)`` admits
      only strict-subset footprints) and the ``P(u)`` sweep is
      embarrassingly parallel; a per-run construction cache avoids
      rebuilding macro TPMs. Results are bit-identical to sequential
      runs (memo warmed in dispatch order; judgments and Eq. 19
      assembly stay sequential), pinned by equivalence tests against
      the SP2/SP3 goldens. Workers force the inner ``sia`` sequential
      so parallelism is one process-pool deep.

11. **P11.85 — Measure-API unification.** *(landed; spec ``90ca10be``,
    plan ``0da5d0ad``, implementation commits ``08a48e5a`` metric
    Protocol types + INTRINSIC_DIFFERENTIATION q-arg drop, ``e382afe7``
    StatefulDistributionMetric Protocol, ``d8ffd83a`` Phase 1 tighten,
    ``67caa112`` + ``6a12a4f6`` registry split + asymmetric-flag fix,
    ``f0ae1baa`` + ``4a4bc7cc`` + ``380dfa2b`` threading + strings →
    objects, ``5d648d94`` resolve_alpha_measure rename, ``1166ab67``
    explicit Protocol dispatch in repertoire_distance.)* Introduces
    calling-shape Protocols (``DistributionMetric``,
    ``StateAwareMetric``, ``StatefulDistributionMetric``,
    ``CompositeMetric``), tags each registered metric with its
    Protocol, and replaces string-based dispatch with Protocol-based
    dispatch. Folds in P5's deferred metric-API cleanups: return-type
    normalization, ``INTRINSIC_DIFFERENTIATION``'s vestigial ``q``
    argument, ``intrinsic_information`` config-read reduction.

12. **P11.86 — Explicit-parameter measure threading.** *(landed; key
    commits ``6e3eafb0`` formalism class methods accept explicit
    metric kwargs, ``003ee133`` Actual Causation metrics threaded
    through internal helpers, ``6c4bbdd9`` DRY the resolve+check
    pattern.)* Eliminated the ``with config.override(...)`` wrapper
    pattern in formalism class methods. Helpers
    (``_evaluate_partition_iit4``, ``_sia``, ``_phi_structure``,
    actual-causation internals) now take explicit measure / scheme /
    strategy parameters; public dispatchers read config and pass
    values down; formalism classes pass their own values when
    calling helpers. Eliminates the override pattern, the string-
    based dispatch handover from P11.85, and the parallel-state
    issue at its root. Cap-regression-impossible test pins the
    architectural guarantee.

13. **P11.87 — Cross-formalism SIA / CES surface unification.**
    *(landed; spec ``e699d031``, plan ``92e39b4c``, implementation
    ``50fdf92b``..``9dbf4bb4``, 17 commits.)* IIT 3.0 adopted IIT
    4.0's CES-wraps-SIA topology: ``iit3.ces()`` returns
    ``CauseEffectStructure(sia, distinctions, NullRelations())``;
    3.0 SIA dropped ``ces`` / ``substrate`` fields and renamed
    ``partitioned_ces`` → ``partitioned_distinctions`` (3.0-specific
    compute receipt). New ``SIAInterface`` /
    ``CauseEffectStructureInterface`` / ``AcSIAInterface`` Protocols
    (runtime_checkable). Common ``__repr__`` template via
    ``fmt_sia_columns`` / ``fmt_ces_columns`` / ``fmt_ac_sia_columns``
    (the column-list seed **B21** generalizes into the structured
    display model);
    new ``_repr_html_`` on each class for Jupyter. Cross-class
    ``__eq__`` returns ``NotImplemented``. Canonical JSON shape
    documented in :mod:`pyphi.jsonify` module docstring (the target
    shape for P15's msgspec migration via tagged-union ``__class__``
    discrimination).

14. **P10c — Flat dotted-string config accessor.** *(landed; spec
    ``05f35a92``, plan ``dfadf9cd``, implementation ``575e152a``.)*
    The dotted-path read / write
    (``config["formalism.iit.mechanism_phi_measure"]``,
    ``config["numerics.precision"] = 6``) was already in place pre-
    P10c; this completed the Mapping protocol on ``_GlobalConfig``:
    ``__iter__``, ``__contains__``, ``__len__``, ``keys``,
    ``values``, ``items``, ``get(path, default)``. ``__getitem__``
    extended to accept bare leaf keys (``config["precision"]``) via
    the existing ``FIELD_TO_LAYER`` routing. Internal storage stays
    nested-dataclass.

15. **P11.95a — Deterministic SIA selection.** *(landed; see commits
    ``2a163b6f`` partition ``lex_key`` + ``resolve_ties.sias`` +
    ``sia_tie_resolution`` config, ``18137fef`` IIT 4.0 SIA MIP
    selection through ``resolve_ties.sias``, ``82b778ca`` IIT 3.0
    SIA ``lex_key`` fallback, ``ff064aef`` SIA-determinism property
    test, ``faafa374`` sequential/parallel split, ``fd135387``
    symmetric-substrate fixture regen + drop xfails.)* Added
    structural ``lex_key()`` on ``_PartitionBase`` and the
    ``PARTITION_LEX`` strategy in ``resolve_ties``; routed both IIT
    3.0 and IIT 4.0 SIA MIP selection through a deterministic
    cascade keyed off the new ``sia_tie_resolution`` config. Spec at
    ``docs/superpowers/specs/2026-05-12-sia-tie-breaking-design.md``.

16. **P11.95b — Paper-faithful state-tie resolution.** *(landed; see
    commits ``137a010c`` spec, ``77156e66`` cascade primitive,
    ``3415f199`` ``resolve_state_tie`` helper, ``18c3ff3e`` switch
    from cruelest-cut to paper-faithful, ``834aaf2f`` cruelest-cut
    narrative removal, ``85ae3f56`` perf budgets,  ``1baae7fb``
    distinction-state cascade in ``resolve_congruence``, plus fixture
    regenerations ``2c489439`` / ``b2d14e43`` / ``593adef4`` and
    ``4f802354`` cascade-invariant property tests.)* Per Albantakis
    et al. 2023 Eq. 12 + S1 Text, when multiple cause/effect states
    tie at max ``ii``, the canonical winner is the one with maximum
    unnormalized ``φ_s``. Replaces the prior cruelest-cut convention
    (``min_c min_P integration(P, c)``) with the paper-faithful
    ``max_c min_P`` reading via a generic ``resolve_state_tie``
    cascade. The chosen ``specified_state`` propagates through
    ``resolve_system_state`` into ``SIA.system_state``, filters
    distinctions via ``Concept.resolve_congruence``, and the cascade
    also resolves distinction-state ties.

17. **P11.95c — Substrate canonicalization for intrinsic equivalence.**
    Post-2.0 unless a smaller subset is folded in. PyPhi today computes
    Φ, distinctions, and per-direction breakdowns in a way that is
    sensitive to node labels. Two substrates that are permutations of
    each other (e.g., AND-XOR and XOR-AND with their nodes swapped)
    produce structurally equivalent CESes but PyPhi's outputs can
    differ in incidental fields — the chosen MIP partition, the
    cause/effect RIA's recorded phi at the MIP, the lex-canonical
    state when multiple states tie at φ_s. Cruelest-cut accidentally
    masked this for the per-direction breakdown by making the
    "integration value" symmetric in cause-spec choice; paper-faithful
    state-tie resolution (P11.95b) makes it visible.

    The theoretical desideratum: **PyPhi outputs should depend only on
    the substrate's intrinsic structure, not on its node labels.** The
    paper's S1 Text "extrinsic-tie / intrinsically identical CESes"
    escape clause names a special case of this; the broader
    requirement extends to cross-substrate isomorphism comparison.

    Three sub-cases to handle, in priority order:

    **(a) Cross-substrate isomorphism — primary.** Two distinct
    substrates whose TPMs differ only by a node-permutation π. Detection
    via graph canonicalization: compute a canonical form of each
    substrate's TPM (treated as a labeled, directed, weighted graph or
    appropriately-shaped tensor) and compare canonical forms. Isomorphic
    substrates have identical canonical forms. PyPhi can then:
    - Compute SIA/CES on the canonical form (so output is permutation-
      independent at construction), or
    - Compute normally and use canonicalization only to verify
      equivalence in tests / cross-substrate comparisons.

    The first is more invasive (changes how every result is presented
    to the user) but more honest. The second is a smaller change
    (canonicalization is a sidecar utility) but the user-visible API
    still reports label-dependent values.

    **(b) Structural CES coincidence without substrate isomorphism —
    deferred, opt-in.** Two genuinely-different substrates (not related
    by node permutation) whose CESes happen to have the same multiset
    of distinctions and same relation structure. Detection requires
    graph-isomorphism *on the CES itself* — treating each distinction
    as a labeled vertex (mechanism index in canonical labeling, cause
    state, effect state, φ_d) and relations as labeled edges
    (overlap set, φ_r).

    **Open theoretical question for (b):** is the CES a complete
    invariant of the substrate? That is, does ``CES(S1) = CES(S2)``
    (as labeled structure up to substrate relabeling) imply there
    exists a substrate isomorphism ``π`` with ``π(S1) = S2``? (Note
    that even the converse ``←`` need not hold for a *selected* CES
    when residual reading ties split differently under relabeling.)
    The ``→`` direction is the load-bearing claim for case (b) being
    empty vs. non-empty.

    **RESOLVED (2026-06-13; revised 2026-12-15,
    ``test/integration/test_ces_completeness.py``).** The intuition that the CES
    uniquely determines the substrate up to isomorphism is **refuted both in
    general and on complexes**.

    - *In general the ``→`` direction fails.* Non-isomorphic reducible
      substrates can share an identical CES (identical down to repertoires
      and relations under relabeling) whenever the structure leaves a unit
      unconstrained; an n=2 fully-active, full-support counterexample is
      pinned.
    - *On complexes the ``→`` direction also fails at n=3.* Exhaustive n=2
      deterministic search under 2023 finds no cross-class collisions among
      the 130 nonempty-CES irreducible cases (out of 134 positive-φₛ
      reachable cases, 4 having empty CES), which initially suggested
      completeness on complexes. At n=3, explicit non-isomorphic sole
      complexes — both a reversible pair under 2023 and a strictly positive
      stochastic pair under both 2023 and 2026 — share an identical CES
      fingerprint and structure (pinned in
      ``test/integration/test_ces_completeness.py``).

    **Consequence for case (b):** substrate isomorphism is **not** necessary
    for equal CES even on complexes (nor guaranteed to preserve a single
    selected CES when residual ties split under relabeling). Case (b) is
    genuinely non-empty on complexes and justifies keeping substrate
    equivalence and CES equivalence as distinct concepts; a general
    CES-graph-isomorphism solver remains post-2.0 research.

    Computing the CES-graph-isomorphism check is doable but expensive
    (CES sizes can be in the thousands of distinctions for n=6+); it
    is not needed for the S1 escape clause as written. Reserve this
    for a research-mode opt-in API (e.g.,
    ``pyphi.intrinsic_equivalence(ces1, ces2)``) rather than wiring
    it into the SIA hot path.

    **(c) State-symmetric TPMs — primary.** A TPM may be invariant
    under a state permutation σ (e.g., a bit-flip symmetry on a
    homogeneous network where flipping every node maps each row/column
    to another row/column). This produces CES equivalence between
    states without a node permutation — the "automorphism" is on the
    state space, not the node label space. The canonicalization
    machinery should detect state-level symmetries as well; in
    practice this means computing automorphisms of the TPM viewed as
    a labeled tensor whose two axes are both state-indexed.

    **Dependency: ``pynauty`` (nauty bindings) — primary tool.**
    Hand-rolled graph automorphism is feasible for n ≤ 8 (O(n!) brute
    force ≈ 40k permutations for n=8, ms-level on the typical
    substrate) but scales poorly past n ≈ 10 and does not provide
    canonical labelings. Nauty handles both with mature C
    implementations; pynauty ships wheels and is widely used in
    combinatorics tooling. Alternatives (igraph, networkx) lack the
    canonical-form output. The dep adds ~500KB to install size; it
    fits in a new ``pyphi[symmetry]`` extra if we want it opt-in.

    **Module placement: new ``pyphi/automorphism.py``.** Single-purpose,
    easy to find. Exposes:
    - ``substrate_automorphisms(substrate) -> list[Permutation]`` —
      Aut(TPM) for case (c) and within-substrate ties.
    - ``substrate_canonical_form(substrate) -> Substrate`` — for case
      (a) cross-substrate comparison and canonical labeling.
    - ``are_substrates_isomorphic(s1, s2) -> bool`` — exposed for
      tests + downstream comparison.
    - Possibly ``ces_canonical_fingerprint(ces, substrate) -> bytes``
      for case (b), behind a feature flag.

    **Performance evaluation must answer:**
    - At what substrate size does canonical form computation become
      the SIA bottleneck (vs. partition enumeration, MIP search,
      CES build)? Likely n ≥ 10 if it's the bottleneck at all.
    - Are canonical forms cacheable per ``Substrate`` instance?
      Substrates are immutable; canonical form is a derived
      property; cache once per construction.
    - Is the "compute SIA on canonical form" path uniformly faster,
      slower, or wash vs. the current label-dependent path? Need
      benchmarks on the existing golden fixtures.
    - For case (b) opt-in: what is the CES-fingerprint cost for the
      worst-case fixture (logistic3, large rule110)? If it's a
      multi-second operation, it must stay strictly opt-in.

    **Test surface affected:**
    - ``test_invariants.py::TestPermutationSymmetry`` —
      ``test_sia_phi_c_symmetric``, ``test_sia_phi_e_symmetric``,
      ``test_system_state_symmetric``, ``test_sia_phi_symmetric``.
      Under P11.95b the per-direction breakdown asymmetry surfaces;
      under P11.95c the strict per-direction equality is restored
      (asserted by ``test_sia_per_direction_phi_symmetric``).
    - Cross-formalism consistency tests benefit similarly:
      canonicalizing the substrate before SIA means the IIT 3.0 and
      IIT 4.0 outputs no longer depend on the arbitrary substrate
      labeling the user passed in.

    Estimated effort: 1-2 weeks for cases (a) and (c) with caching
    and benchmarks. Case (b) is a separate research-scoped project,
    weeks to months depending on the CES isomorphism approach. The
    public surface change for case (a) — "computation on canonical
    form, decanonicalize for output" — is invasive enough that it
    should be paired with a clear migration note in
    ``docs/migration-2.0.md`` (or 3.0.md if it slips post-2.0).

18. **P11.95d — IIT 3.0 tie resolution.** *(landed; spec ``db2f31f2``,
    plan ``0e89b2d8``, implementation ``a7e51a12`` ``resolve_iit3_complex_tie``
    cascade resolver, ``2dddb8d2`` IIT 3.0 complex selection routed through the
    indeterminate-on-tie cascade, ``9d58e9b4`` four-path documentation in
    ``presets.iit3``, ``92fd7522`` rule110/grid3 IIT 3.0 fixtures, ``d83e46bc``
    changelog.)* Required by ship criterion #3 (unskipping
    ``test_actual.py``). Design spec at
    ``docs/superpowers/specs/2026-05-17-p11.95d-iit3-tie-resolution-design.md``.

    The IIT 3.0 restoration project (commits
    ``4055a682``–``760bf3bf``) surfaced three tie-resolution issues
    on the IIT 3.0 path, plus the ``purview_tie_resolution``
    diagnostic that the restoration already settled:

    - ``purview_tie_resolution`` (used by ``resolve_ties.purviews``
      at MICE selection) substantively affects ``sia.phi`` for
      substrates with phi-ties at the purview level. Measured at
      basic substrate ``(1,0,0)``: ``"PHI"`` and
      ``["PHI", "PURVIEW_SIZE"]`` converge on ``sia.phi = 2.3125``;
      on ``rule110 (1,0,1)`` they diverge (2.356476 vs 2.406476); on
      ``grid3 (1,0,0)`` they diverge again (0.026700 vs 0.016918).
      The canonical ``pyphi_config_3.0.yml`` value is the two-step
      ``["PHI", "PURVIEW_SIZE"]``. The current ``presets.iit3`` was
      reconciled to match in the restoration work, and the
      ``IITConfig.purview_tie_resolution`` annotation was tightened
      from ``str`` to ``str | list[str]`` to match
      ``resolve_ties.purviews``'s runtime acceptance. No further
      change.

    - **Cross-subsystem complex selection on tie is incidental.**
      When two subsystems tie at maximum ``Φ``,
      ``substrate.complexes`` falls through to ``partition.lex_key()``
      on each within-subsystem MIP — a property of cuts inside one
      subsystem used to compare across different subsystems. The
      post-``82b778ca`` cascade picks ``(0,2)`` for the worked
      example below by this route. The spec replaces this with a
      Determinism-level cascade that flags the tie as
      ``UNRESOLVED_WITHIN_BUDGET`` and signals exclusion-postulate
      failure, mirroring IIT 4.0's ``_resolve_clique_by_big_phi``
      behavior.

    - **``sia_tie_resolution`` is dead code on the IIT 3.0 path.**
      IIT 4.0's ``_find_mip_for_fixed_state`` consults
      ``sia_tie_resolution`` via ``resolve_ties.sias()``. IIT 3.0's
      ``_sia_map_reduce`` uses ``MapReduce(reduce_func=min)``
      directly and never reads the config. The spec refactors the
      3.0 path through ``resolve_ties.sias()`` and adds
      ``sia_tie_resolution = ["PHI", "PARTITION_LEX"]`` to
      ``presets.iit3`` — observable no-op, architectural unification.

    - **``mip_tie_resolution`` default applies IIT 4.0 normalization
      on the IIT 3.0 path** — a latent bug. The shared default
      ``["NORMALIZED_PHI", "NEGATIVE_PHI"]`` selects ``argmin
      normalized_phi`` (then ``argmax raw φ``), where
      ``normalized_phi = phi / num_connections_cut(partition)`` per
      the IIT 4.0 ``NUM_CONNECTIONS_CUT`` registry. The IIT 3.0
      paper (Oizumi et al. 2014) defines the MIP as raw
      ``argmin φ(cut)`` with no normalization — 3.0 dropped the
      system-level normalization that IIT 2.0 (Tononi 2008,
      ``Cut.normalized_phi``) used, and never introduced a
      mechanism-level normalization. The spec sets
      ``mip_tie_resolution = ["PHI", "PARTITION_LEX"]`` in
      ``presets.iit3`` — paper-canonical correction. This may shift
      some 3.0 goldens; the implementation order audits the impact
      between commits.

    **Worked example: standard substrate @ ``current_state=(0,0,1)``
    has two SIAs that genuinely tie at ``phi=1.0`` — the subsystem
    over nodes ``(1,2)`` (B=AND, C=XOR) and the subsystem over nodes
    ``(0,2)`` (A=OR, C=XOR). These are physically distinct subsystems
    (different gate compositions), not symmetry-equivalent. PyPhi
    1.x picked ``(1,2)`` by iteration order; the post-``82b778ca``
    ``partition.lex_key()`` route picks ``(0,2)``. The downstream
    consequence is observable: for the transition ``(1,0,0) → (0,0,1)
    → (1,1,0)``, ``true_events(substrate, *states)`` returns 2 events
    under ``(1,2)`` and 0 events under ``(0,2)``. Under the spec's
    new cascade, neither subsystem qualifies as a complex (the
    clique is indeterminate); ``maximal_complex`` returns a null
    SIA and ``true_events`` returns 0 events. The 2019 AC paper
    (p. 17) explicitly notes such ties are "undetermined".
    ``test/test_actual.py::TestActualCausationIIT30::test_true_events``
    is unskipped with expectations updated to match.

    Independent of P11.95a (deterministic floor) and P11.95b
    (paper-faithful state-tie for 4.0). The ``mip_tie_resolution``
    correction regenerated the affected IIT 3.0 goldens, and the
    coverage expansion (per-mechanism MIP shapes, WEDGE_TRIPARTITION
    canonical reference, rule110/grid3 fixtures) landed alongside.

    **In-scope coverage expansion.** The
    ``mip_tie_resolution`` bug was caught only after goldens had
    locked the buggy values; the spec's audit-process post-mortem
    flags two coverage gaps that allowed this: the canonical
    SIA-φ reference (``basic_sia_phi_canonical.json``) only covers
    the default BI scheme, and per-(mechanism, direction) MIP
    partition shapes have no independent reference. The spec
    expands coverage in three ways within P11.95d:

    - Add ``basic_tri_sia_phi_canonical.json`` for the
      WEDGE_TRIPARTITION scheme (paper-canonical SIA-φ=2.520833).
    - Extend canonical references with per-mechanism MIP partition
      shapes, wired into the golden regression cross-check.
    - Add ``rule110_iit3_emd`` and ``grid3_iit3_emd`` fixtures —
      the tie-prone substrates the ``purview_tie_resolution`` audit
      already identified.

    **Implicit-default audit.** The natural follow-on question
    ("are other implicit 4.0-flavored defaults silently affecting
    the 3.0 path?") was settled during the P11.95d brainstorm by
    tracing each implicit ``IITConfig`` field for 3.0-path
    reachability. Result: after this spec's fix, every implicit
    4.0-flavored default the 3.0 preset doesn't override
    (``system_phi_measure``, ``specification_measure``,
    ``system_partition_include_total``,
    ``distinction_phi_normalization``, ``relation_computation``,
    ``shortcircuit_sia``, ``state_tie_resolution``) is a no-op on
    the 3.0 path — each is guarded out at the call boundary or
    only consumed by 4.0-exclusive code. The
    ``mip_tie_resolution`` finding doesn't generalize to a class
    of latent bugs; it was specifically one knob with a real
    consumer on the shared ``formalism.queries.find_mip`` code
    path. Audit table is in the spec.

19. **P11.95e — IIT 3.0 code-path-divergence audit.**
    *Brainstorm only; post-2.0 unless a smoking gun appears.*
    The ``mip_tie_resolution`` bug was an instance of 4.0-paper-
    faithful logic baked into shared code that runs on the 3.0
    path. P11.95d settled the config-knob category exhaustively
    (see audit table). What remains is the broader question: are
    there shared mathematical functions on the 3.0 pipeline that
    use 4.0-paper-faithful logic without going through a config
    knob? Candidate inspection points:

    - ``RepertoireIrreducibilityAnalysis.__init__`` shared path —
      does any 4.0-paper-faithful clamp or filter leak into 3.0
      RIA construction? (The ``positive_part`` clamp at
      ``ria.py:131`` is shared; for 3.0 EMD distances are
      always non-negative, so the clamp should be a no-op —
      worth confirming with a single override-and-diff
      experiment.)
    - ``_compute_distinctions`` on the 3.0 path — does it apply
      any 4.0-only filters (specified-state congruence,
      relation-aware accounting)?
    - Other ``resolve_ties.*`` callers shared between formalisms
      whose strategy defaults are 4.0-flavored — most are now
      paper-canonical for 3.0 via ``presets.iit3``, but
      ``resolve_ties.partitions`` was the prior surprise so
      worth tracing the others (``resolve_ac_*``,
      ``resolve_distinction_tie``).

    Method: for each candidate, run the same 5-minute
    override-and-diff experiment against the IIT 3.0 goldens
    (now coverage-expanded per P11.95d). If no observable diff,
    the candidate is settled. Estimated 1-2 days for the full
    sweep once P11.95d's coverage expansion lands. Probably
    post-2.0 unless an obvious smoking gun appears mid-sweep.

20. **P11.88 — AC formalism object at parity with IIT.** *(landed; spec
    ``66207102``, plan ``010d56be``, implementation ``1cde4966`` AC
    ``version`` config field + nested-YAML colliding-field load fix,
    ``c6ba1232`` AC compute moved to
    ``pyphi/formalism/actual_causation/``, ``314556e7`` ``AC2019Formalism``
    object + registry registration, ``5fc6d832`` public AC API dispatches
    through the formalism with ``_resolve_ac_kwargs`` collapsed into
    ``_resolve_ac_measures``.)* Brings Actual Causation to structural parity
    with the IIT formalism objects: a registered ``AC2019Formalism`` selected
    by ``config.formalism.actual_causation.version`` owns measure/scheme
    resolution (with a ``compatible_measures = {PMI, WPMI}`` gate at resolve
    time) and evaluation dispatch, mirroring ``IIT4_2023Formalism``. The AC
    compute algorithms, the ``probability_distance`` / ``account_distance``
    utilities, and the three AC scheme registries moved into the new
    ``pyphi/formalism/actual_causation/`` package; ``actual.py`` keeps
    ``Transition`` / ``TransitionSystem`` plus thin public dispatchers. Builds
    on the dotted-config accessor so the now-colliding ``version`` field is
    addressable as ``config["actual_causation.version"]``. Pure refactor: zero
    numeric change (``test_actual.py`` + goldens byte-identical). Deferred
    IIT-4.0-style AC measures (generalized intrinsic difference / intrinsic
    information instead of the 2019 PMI/WPMI) are the next AC step, tracked as
    P14c; only the registry seam is built here. The cause-weighting question
    that work touched is now resolved (see P14c).

21. **P14d — Auxiliary module refresh.** In-scope for 2.0. Engineering
    pass over the peripheral modules that ring the core formalism —
    `substrate_generator`, `visualize` (the priority: ~2058 LOC, no tests,
    tightly coupled to `PhiStructure` / `Distinction` internals), and the
    small downstream utilities (`dynamics`, `timescale`, `graphs`,
    `connectivity`). Decouples visualize from core model internals via the
    stable public surface, reorganizes the 895-line `ces/__init__.py`,
    settles the plotly/matplotlib/seaborn public API, and back-fills
    figure-structure and generator tests. Depends on stable model types
    (P8). Sequences immediately **before** the P15 surface-freeze bundle
    (item 9) so the new auxiliary public API is what gets frozen, and
    supersedes P15's "update visualize" compatibility bullet. See Phase G.

**Ship criterion for 2.0:**

The original roadmap doesn't state a release criterion explicitly.
Codifying one now:

1. Every Greek letter in Albantakis et al. 2023 (and the 2026
   ii(s)-cap addendum) maps to a named runtime type in PyPhi —
   the "mathematician's acceptance test" from the original
   Verification Plan.
2. **The 2.0 release is gated on completing the roadmap, not on a
   partial ship.** All 2.0-scoped items are *landed* (not merely
   deferred): P11.7, P14, P11.8 Tier 1 + Tier 2, P12, **P13,
   P14b** (which brings `phi_fold` into core, closing P8), **P14d,
   P15**, and the post-freeze performance work **P17 and P18**.
   Carve-outs: **P16** (approximation framework) is post-2.0; **P14c**
   (second AC formalism) is excluded pending Larissa's notes; **P12c**
   (xarray coord labels) is deferred pending a hands-on xarray
   evaluation — included only if the maintainer decides it earns its
   keep. P17 / P18 may fall back to post-2.0 *only if* initial scoping
   shows them too large to fit, recorded with a tracking issue.
3. Goldens (fast + slow) green; Hypothesis property suite green
   at default seed and on a 1000-run nightly; ``test_actual.py``
   is no longer skipped (the macro ``test_macro_system.py`` stays
   skipped pending the Marshall-2024 intrinsic-units project,
   which is post-2.0); perf budget green.
4. Sphinx site rebuilt; ``docs/migration-2.0.md`` ships;
   ``pyphi_config.yml`` auto-load uses the layered format
   (legacy YAML rejected with a rename map); the legacy
   ``_conf_legacy`` backend and the old config facade are gone
   (``_GlobalConfig`` is now the self-owning config); no
   ``TODO(4.0)`` or ``TODO(nonbinary)`` breadcrumbs survive in
   ``pyphi/``.
5. ``import pyphi; pyphi.examples.basic_system().ces()`` (IIT 4.0,
   the default formalism) runs to completion on the basic 3-node
   example with no ``DeprecationWarning`` from internal code paths.
   The version-specific namespaces are ``pyphi.iit4_2023`` /
   ``pyphi.iit4_2026`` (there is no bare ``pyphi.iit4``).

**Sequencing + release:** all surface-affecting work (P13, P14b,
P14d) lands before the P15 surface freeze; the post-freeze performance
items P17 then P18 follow (they are internal-only and do not reopen the
frozen surface). The **official 2.0 release is cut only after every item
above is complete** — P16 (post-2.0) and P14c (pending Larissa) are the
sole carve-outs.

Conditions 1, 4, and 5 together mean the public surface is stable
enough that 2.1 can be additive — which is the point of releasing
2.0 in the first place.

The phase-letter sections below remain authoritative for **scope**;
this updated ordering is authoritative for **schedule**.

---

### Phase F — Features and new algorithms

**P12. Non-binary (multi-valued) unit support** — ✅ **Landed (P12a + P12b)**

Multi-valued (k>2) units are supported throughout the SIA / CES pipeline.
Substrates with heterogeneous per-node alphabets are constructed via
`Substrate(state_space=...)`; `FactoredTPM` is the canonical representation for
both cause and effect TPMs, unified with the binary math per IIT 4.0 Eq. 4.
Repertoire shapes, `all_states`, and state validation are alphabet-generic. Two
k>2 golden fixtures (`multivalued_k3_tiny`, `multivalued_2x3x3`) verify
end-to-end correctness; the binary goldens remain byte-identical.

- **P12a — factored TPM** (spec `2026-05-22-p12a-factored-tpm-design.md`,
  plan `2026-05-22-p12a-factored-tpm.md`): `FactoredTPM` with per-unit factors,
  `state_space=` / `alphabet=` keywords, `Substrate.joint_tpm()` unifying on the
  explicit-alphabet shape, TPM-module consolidation, legacy backward-TPM and
  SBN-bridge retirement. Changelogs: `factored-tpm`, `consolidate-tpm-module`,
  `proper-cause-tpm-factored`, `rename-explicit-tpm-to-joint-tpm`,
  `retire-legacy-backward-tpm`, `retire-effect-tpm-sbn-bridge`.
- **P12b — multivalued units** (spec `2026-05-24-p12b-multivalued-units-design.md`
  + `…-unification-amendment.md`, revised plan
  `2026-05-24-p12b-multivalued-units-revised.md`): native k-ary cause path
  unified with the binary path, alphabet-generic validators
  (`validate.node_states` / `state_reachable`), k-ary AC code-path assertion,
  k>2 SIA / CES pipeline + goldens. Changelogs: `p12b-multivalued-units-complete`,
  `native-kary-cause`, `all-states-kary`, `kary-golden-fixtures`,
  `state-space-api`.

- *AC k-ary:* **landed and tested** (`test/test_actual_kary.py`; `test/test_actual.py`
  validates 2019 Fig. 11 — seven 3-state voters → 4-state winner, α_c = 1.893). What is
  deferred is the *4.0-style AC formalism object* (P14c), not k-ary AC repertoire support.
  A handful of `TODO extend to nonbinary` comments remain in narrower helper/measure paths
  (`distribution.py`, `node.py`, `measures/distribution.py`).
- *Leverage:* Unlocks Gómez-style multivalued research.

**P12c. xarray state_space coord labels — deferred (gate not met)**

> **Status (2026-06-03):** Deferred, not a hard 2.0 requirement. The gate below
> is unmet — xarray is opt-in (ndarray is the default per P12a's benchmark) and
> there is no demonstrated demand; the coords would not flow into any
> computation (the backend returns plain `.values`, so labels only help a user
> who reaches directly into the `xr.DataArray`). To be revisited only if the
> maintainer's hands-on xarray evaluation shows it earns inclusion in 2.0.

The xarray backend for `FactoredTPM` (P12a opt-in) uses generic
``"in_0", "in_1", ..., "out_i"`` dim names. After P12b adds `state_space`
as TPM-level metadata, the xarray backend could carry per-node state
labels as named coords on the underlying `xr.DataArray`, enabling
xarray-native indexing like ``factor.sel(in_0="LOW", in_1="MID")``.

Scope:

- ``_XarrayBackend.__init__`` attaches ``state_space[j]`` as the coord
  values for dim ``f"in_{j}"``, and ``state_space[i]`` for the output
  dim ``f"out_{i}"``.
- Optionally extend FactoredTPM with a ``sel(...)`` method that
  delegates to the backend's xarray-native indexing (when xarray backend
  is active). ndarray backend would raise or fall back to integer
  indexing.

Decoupled from P12b. Whether this enhancement earns its keep depends on
the xarray-backend default decision (P12a's benchmark selected ndarray;
xarray is opt-in). Revisit if/when xarray becomes the default backend.

- *Why here:* Strictly an enhancement to the xarray backend; not
  blocking any user-facing feature.
- *Files:* ``pyphi/core/tpm/_factored_backends_xarray.py``, possibly
  ``pyphi/core/tpm/factored.py`` for a delegating ``.sel()`` method.
- *Risk:* Low — additive; doesn't affect ndarray-backend behavior.
- *Leverage:* Low absolute, but high for users on the xarray opt-in path.
- *Style:* ~1 day; gated on actual user demand for xarray-native indexing.

**P13. Zaeemzadeh upper bounds** — 🟡 **Sub-project 1 landed; sub-project 2 gated**

*Math correction (2026-06-10):* the original entry directed using the bounds in
`find_mip` to "prune partitions that cannot achieve the best-so-far φ". That is
not a valid use: mechanism φ and φ_s are *minima* over partitions, and upper
bounds prune *maximizations*; pruning a minimization needs per-partition lower
bounds, which the paper does not provide (the φ=0 shortcircuit already handles
the floor). The integration candidates that survive scrutiny are maximizations:
skipping candidate systems in `complexes()` whose certified φ_s ceiling cannot
beat the best-so-far, and capping mechanism purview search via Theorem 1
(φ ≤ |M||Z|).

*Sub-project 1 — bounds module (landed):* `pyphi/formalism/iit4/bounds.py`
exposes the published bound inventory as a research utility: per-object bounds
(Theorem 1, Lemma 2, relation, system), the Bound I/II/III families for Σφ_d
and Σφ_r (including the certified Eq 16 growth bound), counting functions, and
`report()`. Every function returns an `UpperBound` carrying its certificate
(certified / scenario-conditional / conjectured); a strict domain guard raises
outside the property-test-confirmed (version, measure) combinations. Bound III
is computed in closed form from the S3-appendix formulas and validated against
the 2.0 pipeline on the construction TPM and against reference goldens from
the author's released code. Spec:
`docs/superpowers/specs/2026-06-10-zaeemzadeh-bounds-design.md`.

*Sub-project 2 — search integration (gated):* candidate-system skipping in
`complexes()` and purview caps, consuming only theorem-certified bounds,
shipped behind a shadow-mode equality gate. Gated on a bite-rate study: per-pair
Theorem 1 bites only when best-so-far φ exceeds |M||Z|, and φ_s caps bite on
small candidates in high-φ regimes — whether integration pays is an empirical
question. If it does not, the sub-project-1 utility surface is the P13
deliverable on its own. Separate spec when the study runs.

- *Files:* `pyphi/formalism/iit4/bounds.py`, `test/integration/test_bounds.py`,
  `test/integration/test_bounds_reference_golden.py`, `test/data/bounds/reference_goldens.json`.
- *Risk:* Low (sub-project 1 is read-only with respect to the pipeline).
  Sub-project 2 risk is high if pruning is wrong; mitigated by shadow mode and
  by consuming certified bounds only.
- *Leverage:* Research utility now; possible complex-search speedup later.

### Phase G — Downstream cleanup and future extensibility

**P14. `actual.py` resurrection** — ✅ **Landed 2026-05-09 (`71d22611`)**

Resurrected `pyphi.actual` against the frozen `System` value type. The data
layer is unified with IIT via `SystemPublicInterface`: a new frozen
`TransitionSystem` dataclass (parametric in `Direction`) satisfies the protocol,
and `Transition` becomes a frozen wrapper holding two `TransitionSystem`
instances (one per direction). The dispatch layer stays separate — actual
causation is a parallel analysis mode with its own free functions
(`pyphi.actual.sia`, `pyphi.actual.account`, etc.); IIT-formalism dispatchers
raise `NotImplementedError` when called on a `TransitionSystem` (category
errors).

The 826 lines of previously-skipped `test/test_actual.py` are back online,
plus paper-fixture acceptance tests against the worked-example α values from
Albantakis et al. 2019 ("What caused what?", `papers/2019__albantakis-et-al__what-caused-what.pdf`).

The accompanying config audit restructured `config.formalism` into nested
`IITConfig` and `ActualCausationConfig` dataclasses, applied a uniform
rename map (`*_distance` → `*_measure`, `partition_type` →
`mechanism_partition_scheme`, etc.), and added AC-specific knobs
(`mechanism_partition_scheme`, `partitioned_repertoire_scheme`,
`background_scheme`, `alpha_aggregation`). The orphaned concept-style
cuts machinery (`ConceptStyleSystem`, `concept_cuts`, `directional_sia`,
`SystemIrreducibilityAnalysisConceptStyle`, `sia_concept_style`,
`config.system_cuts`) was removed.

Macro work is split off into a separate paper-faithful project tracking
Marshall et al. 2024 (intrinsic units); see "Macro framework — Marshall
2024 intrinsic units" below. That project has **landed** — `MacroSystem`
is live (`pyphi/macro/system.py`) and `test/macro/test_macro_system.py` is active.

- *Files touched:* `pyphi/actual.py`, `pyphi/models/actual_causation.py`,
  `pyphi/conf/formalism.py`, `pyphi/conf/_global.py`,
  `test/test_actual.py` (the paper-fixture acceptance tests live inside this
  file, not in a separate `test_actual_paper_fixtures.py`).

**Macro framework — Marshall 2024 intrinsic units**

Paper-faithful macro framework replacing legacy `pyphi/macro.py` outright.
The 2024 formalism organizes macro structure as hierarchical meso
constituents, with sliding-window state mappings $g_J$ over sequences of
$\tau$ micro updates, explicit background apportionment $W^J$, and
intrinsic-unit search via $\varphi_s$ optimization. For a supplied hierarchy,
`is_intrinsic_unit` also checks eligibility down to its micro units and
identifies a rejected constituent through `UnitVerdict.failed_constituent`.

> Marshall W, Findlay G, Albantakis L, Tononi G (2024). *Intrinsic Units:
> Identifying a system's causal grain.* (See
> `papers/2024__marshall-et-al__intrinsic-units.pdf`.)

- *Status:* **Landed** (SP1 + SP2 + SP3 + search parallelization). `MacroSystem` is a live,
  exported class (`pyphi/macro/system.py`); `test/macro/test_macro_system.py` (330 lines) is active.
  See the "Updated 2.0 ordering" item 10 below for the sub-project breakdown and commits.
- *Why a fresh project:* The 2024 paper specifies the formalism in terms
  of objects (meso constituents, $g_J$, $W^J$, $\varphi_s$) that don't
  map onto the legacy `MacroSubsystem` design. A faithful port is closer
  to a rewrite than a resurrection.
- *Files:* `pyphi/macro/` package (`units.py`, `tpm.py`, `system.py`, `criteria.py`,
  `search.py`); `test/macro/test_macro_system.py` (330 lines, active). The legacy
  `pyphi/macro.py` was removed (`6dcbf5ef`).

**P14b. Fold matching/perception extension into PyPhi**

Integrate the formalism from Mayner, Juel, & Tononi 2024 ("Intrinsic meaning,
perception, and matching") into PyPhi. Currently implemented as research code in
the external matching research repo (~1500 LOC across 9 modules). This extension adds:

- **Triggered TPMs**: How a system's state evolves when a stimulus x is presented
  at its sensory interface ∂S for τ timesteps (conditioning T_U on ∂S=x, then
  evolving for τ steps). Extends the `CausalModel` with environment-system
  partitioning (U = S ∪ E).
- **Triggering coefficient** t(x,m) ∈ [0,1]: normalized causal pointwise mutual
  information measuring how much a stimulus causally determined a mechanism's state
  (Eq. 7 of the paper).
- **Perception value** p(x, d(m)) = t(x,m) × φ_d(m): how much of a distinction's
  causal power was triggered by a stimulus.
- **Perceptual structure**: the portion of the Φ-structure triggered by a stimulus,
  weighted by perception values. A structured interpretation of the stimulus.
- **Perceptual richness** P(x,y): sum of perception values — how much intrinsic
  meaning is triggered.
- **Perceptual differentiation** D: richness and diversity of Φ-structures triggered
  by a stimulus sequence.
- **Matching** M: maximum expected perceptual differentiation above chance — how
  well a system's intrinsic meanings resonate with its environment.

**Architecture:** The matching extension is a *consumer* of core IIT outputs
(`PhiStructure`, `Distinction`, `Relation`, `PhiFold`), not a modifier. It follows
the same pattern as actual causation (P14) and approximation methods (P16). **It landed
as the top-level package `pyphi/matching/`** (not `pyphi/formalism/perception/`); the
module sketch below is the original plan, realized with modules `matching.py`,
`perception.py`, `differentiation.py`, `triggering.py`, `triggered_tpm.py`, `system.py`:

```
formalism/perception/
  __init__.py              # MatchingAnalysis, PerceptualAnalysis facade
  triggering.py            # TriggeringCoefficient computation (Eq. 5-7)
  perception.py            # PerceptualDistinction, PerceptualStructure, richness
  differentiation.py       # Perceptual differentiation (Eq. 15-20)
  matching.py              # Matching computation (Eq. 21-23)
  triggered_tpm.py         # Triggered TPM construction (conditioned evolution)
  dynamics.py              # Environment-system dynamics (Ising, percolation)
```

**Key design decisions for integration:**
- Current matching code subclasses `Concept` as `PerceptualDistinction` and
  `CauseEffectStructure` as `PerceptualDistinctions`. After P8, these should wrap
  the new `Distinction` type instead. The subclassing pattern is clean and should
  be preserved — `PerceptualDistinction` adds a `perception` cached property, not
  different computation.
- `PhiFold` (from P8) is the natural unit for perception computation — perception
  is computed per-distinction Φ-fold then aggregated. The current matching code
  has its own `phi_fold.py`; after P8 promotes Φ-folds to core, the matching code
  should import from core.
- Triggered TPMs are currently pandas DataFrames, not `ExplicitTPM`. This is
  acceptable — they represent environment→system conditioning, which is a different
  object from the core TPM. However, triggered TPM construction should use
  `CausalModel` methods for the conditioning step.
- The `dynamics.py` module (Ising model, stationary distributions) overlaps with
  `pyphi/network_generator/ising.py`. Consolidate during integration.
- Matching code uses its own `utils/parallel.py` (joblib `doublestarmap`). After P11,
  this should use PyPhi's `Scheduler` Protocol.

**PyPhi API surface required (verified):**
- `PhiStructure.distinctions`, `.relations`, `.big_phi`
- `Distinction.mechanism`, `.cause`, `.effect`, `.phi` (or `Concept` equivalents)
- `Relation.phi`
- `CauseEffectStructure` (container)
- `ConcreteRelations`, `AnalyticalRelations`
- `NodeLabels.coerce_to_indices/labels()`
- `ExplicitTPM.condition_tpm()`, `.marginalize_out()`
- `PhiFold` (from P8)

All of these are stable after P8. No core API changes needed.

- *Why here:* Depends on stable `PhiStructure`/`Distinction`/`Relation`/`PhiFold`
  types (P8) and stable `CausalModel` (P7). Could theoretically start as early as
  P8 completion, but placing after P14 keeps the critical path focused on core
  stability.
- *Files:* the external matching research repo (source to adapt), new
  `pyphi/formalism/perception/` package.
- *Risk:* Medium — research code needs significant redesign for production quality.
  The mathematical formalism is well-defined (published paper); the engineering work
  is about adapting ~1500 LOC to the new type system. The triggering coefficient
  computation itself is straightforward (PMI + normalization).
- *Leverage:* High for research impact — enables PyPhi to be the reference library
  for IIT's account of perception, not just consciousness.

**P14b follow-on (queued 2026-06-06): analytical cross-structure projections.**
New research enabling differentiation (and possibly matching) without concrete
relation enumeration. Context: the P14b sub-project 1 design
(`docs/superpowers/specs/2026-06-06-phi-fold-core-design.md`) makes
*single-structure* perception/richness fully analytical via apportioned Φ-fold
sums; the *cross-structure* projection (union of components across triggered
Φ-structures, deduplicated, max weight per duplicate) still requires concrete
relations because of the max-over-duplicates step. Derivation sketch for the
φ-maximized projection (differentiation):

- The obstacle is Σ over unique relations of max over structures of φ_r^k.
- Max obeys inclusion-exclusion over minima:
  max(a_1..a_K) = Σ_{∅≠T} (−1)^(|T|+1) min_{k∈T} a_k.
- The structure-min commutes with the relata-min:
  min_{k∈T} min_{d∈S} v_d^k = min_{d∈S} (min_{k∈T} v_d^k), so each T-term is
  a plain `sum_of_minimum_among_subsets` over element-wise transformed value
  vectors v_d^T = min_{k∈T} v_d^k, restricted to distinction identities
  present in *all* structures of T (per purview unit u, as in the existing
  analytical decomposition). Absent identities make min = −∞, which the
  membership restriction handles; relations present in no structure drop out.
- Result: projection Σφ_r = Σ_u Σ_{∅≠T⊆structures} (−1)^(|T|+1)
  sum_of_min({min_{k∈T} v_d^k : d ∈ ∩_{k∈T} D_u^k}) — 2^K−1 calls to the
  existing helper, K = number of *unique* triggered structures (small for
  small sensory interfaces).
- Distinction identity across structures = (mechanism, mechanism state,
  purviews, specified states), φ excluded — matching the dedup equality used
  by the projection.
- **Open part:** the perception-maximized projection (what matching M needs)
  has weight min × mean-of-triggering, and the mean factor breaks the
  pure-min algebra. Bounds are easy (max single-structure richness ≤
  projection perception ≤ Σ richness); an exact closed form is open research.

*Sequencing:* implement after P14b sub-project 4 — the concrete projection
must exist first as the validation oracle; the analytical version then lands
as a cross-validated optimization (same pattern as the analytical fold sums
in sub-project 1). Formalism note: the manuscript's per-fold perception
equivalence (eq:perception-phi-fold) holds only when all relata share the
same triggering coefficient (the component sum weights each relation by its
relata-mean coefficient, the fold form by the seed's); the global partition
(eq:perception-richness-phi-fold) is exact. The implementation therefore
takes Perception_d := t(x,m)·Φ_d(fold) as a definition, matching the
reference research code.

**P14b follow-on (queued 2026-06-09): environment generation.** The matching
core takes the world distribution over stimuli as an input; generating that
distribution from environment dynamics is deferred here. Scope:
`stationary_distribution` of a TPM, a Metropolis Ising sampler, and the
paper's segment/point stimulus generators (ported from the external matching
research repo's environment code), plus temporal/Markov (non-i.i.d.)
stimulus-sequence sampling. *Sequencing:* after P14b sub-project 4, which
fixed the consumer surface (`MatchingAnalysis(world_distribution=...)`).

**P14c. Second AC formalism — IIT-4.0-style α measures**

Register a second actual-causation formalism alongside `AC2019Formalism` that
computes α from IIT-4.0-style information (generalized intrinsic difference /
intrinsic information over repertoires) rather than the 2019 framework's
pointwise mutual information (PMI/WPMI). Selected by
`config.formalism.actual_causation.version`, mirroring the IIT-version switch
across the registered IIT formalisms.

The registry seam was built in P11.88: `ACTUAL_CAUSATION_FORMALISM_REGISTRY`,
`config.formalism.actual_causation.version`, and per-formalism
`compatible_measures` gating all exist; only `AC_2019` is registered.

Not a measure swap. The 2019 α is `probability_distance` (PMI/WPMI) applied to
scalar state-probabilities `(p, q) -> float` from the
`actual_causation_measures` registry. IIT-4.0-style α uses GID / intrinsic
information, which are distribution/system measures over *repertoires*, not
`(p, q)` scalars. The α definition, the measure plumbing, the
partitioned-repertoire and α-aggregation schemes, and the `version` key are all
design questions requiring a fresh spec.

- *Status:* Deferred, blocked on theory. Albantakis endorses the direction
  ("always use forward information," which also dissolves the cause-weighting
  asymmetry), but the load-bearing pieces are unsettled: normalization, the
  updated 4.0 cut scheme, and whether the current AC code matches the 2019
  paper. The planned 4.0 AC implementation was never written, so there is no
  reference. Resume after her notes / a design conversation.
- *Precursor resolved:* the cause-direction background-weighting question is
  answered (cause conditions on the after-state, effect on the before-state; a
  2016 bug, fixed by the `TransitionSystem` refactor and locked by
  `test_cause_repertoire_conditions_background_on_after_state`). It no longer
  blocks this work; a forward-information reformulation would make the question
  moot regardless.
- *Files:* `pyphi/formalism/actual_causation/formalism.py` (new formalism
  object), `compute.py` (α via GID/II; new entries in the
  partitioned-repertoire / background / α-aggregation registries),
  `pyphi/formalism/base.py` (registration), `pyphi/conf/formalism.py`
  (`ActualCausationConfig` version key + compatible measures).
- *Process:* brainstorm → spec → plan → implement; surface the unsettled theory
  decisions rather than baking in defaults.

**P14d. Auxiliary module refresh — substrate generator, visualize, and downstream utilities**

> **Status (2026-06-03), sub-project B (aux hygiene) — done:** Back-filled
> value-based tests for `substrate_generator/`, `dynamics.py`, `timescale.py`
> (which exposed and fixed two too-narrow public type hints). Removed the dead,
> superseded `graphs.py` and the `igraph` extra (its `maximal_independent_sets`
> was replaced by the graphillion `setset` logic in `combinatorics`/
> `relations`). The "`dynamics.py` / ising overlap" this entry describes does
> not exist (`dynamics.py` has no ising code) — nothing to consolidate. The
> holistic peripheral-API regroup is deferred to a dedicated pre-P15 pass.
> Queued for that regroup pass:
> - Rename `pyphi.visualize.ising.plot` to something specific
>   (`plot_ising` or similar) — too generic as is.
> - Revisit `plot_graph` / `plot_system` naming during the regroup.
> - `plot_ces` should fail with a clear message when given a CES without
>   relations (e.g. computed under IIT 3.0) instead of an attribute error —
>   the four structure views all require relations.
> - **Unified labeled-export (`to_pandas`) across result objects.** Today
>   `ToPandasMixin` (`pyphi/models/pandas.py`) is bolted onto ~6 model
>   classes case-by-case with no shared schema or coverage audit. Define
>   consistent conventions (index schema, units-as-labels), consolidate the
>   mixin, audit which result objects should expose it, and reconcile with
>   the xarray labeled-array direction (P12c) so the two "labeled view"
>   stories — pandas for result objects, xarray for core arrays — are
>   designed coherently rather than bolted on twice. Precipitated by the
>   P14b matching work, which adds a provisional `TriggeredTPM.to_pandas()`
>   (a genuine 2-D labeled matrix) that this project should subsume.
>
> **Remaining for P14d:** sub-project A (`visualize/` refresh).
>
> **Status (2026-06-04), sub-project A progress:** A 1–2 done, A 3–4 remain.
> **A-1 (projection foundation + lattice view) — done:** projection-core
> architecture (pure `visualize/projection/` → `render/` backends → `view=`
> dispatch on `plot_ces` + frozen `Theme`); inclusion-lattice
> (Hasse) view with `order`/`rank`/`layout`/`size_by`/`color_by` options.
> Semantic knobs are call-site parameters; `Theme` is purely stylistic.
> **A-2 (3-D hypergraph view, then named simplicial-complex) — done:** rebuilt on the projection
> (`view="hypergraph"`; endpoint/face projection, shell geometry,
> `show` element selection), `highlight_phi_fold` reimplemented over it, and
> the legacy `pyphi/visualize/ces/` package deleted.
> **A-3 (scatter + matrix views) — done:** relational-role scatter
> (deterministic PCA composition embedding, role colors, connectedness
> symbols) and relation-matrix heatmap; all four `view=` values ship from
> the one projection.
> **A-4 (auxiliary plots) — done:** connectivity/distribution/dynamics/ising
> brought onto the discipline — data extraction split from figure emission
> (pure, exact-value tested), `plot_tpm` exported, `plot_dynamics` returns
> its figure instead of calling `plt.show()`. These remain
> matplotlib/seaborn by design. Specs/plans in `docs/superpowers/`.
>
> **P14d is COMPLETE** (B done 2026-06-03; A-1..A-4 done 2026-06-04). Next
> per the release gate: P14b.
>
> **Queued follow-on (A-5): higher-degree relation representation.**
> Relation faces of degree >= 4 are currently invisible in every view (the
> projection carries only degree-2/3 faces; e.g. rule154 has 810 faces of
> degree 4-8 vs 371 drawable ones). There is no canonical faithful visual
> for k-simplices with k > 3; standard compromises, in recommended order:
> (1) **star/incidence expansion** as the honest default — a hub marker per
> relation at its relata's centroid, spokes to each endpoint, hub
> sized/colored by phi; faithful at any degree, one merged trace;
> (2) **convex-hull blobs** (Bubble-Sets style, one translucent Mesh3d hull
> per face) as the evocative option, behind a phi-threshold/top-N filter to
> avoid soup; (3) skeleton expansion rejected (conflates one k-relation
> with many 3-relations). Slots into the existing `show=` vocabulary (a
> `higher_faces` element class + a `degrees=` selection knob); projection
> extended to carry all face degrees. Complementary aggregate idea: a
> phi-by-degree spectrum panel.

The peripheral modules that sit around the core formalism have not had an
engineering pass during the 2.0 refactor — they were only carried along by the
rename sweeps (`network_generator → substrate_generator`,
`Network → Substrate`, `Subsystem → System`). They consume core types but are
otherwise distinct from the formalism proper:

- system construction — `pyphi/substrate_generator/` (~508 LOC across
  `ising.py`, `unit_functions.py`, `weights.py`, `utils.py`),
- visualization — `pyphi/visualize/` (~2058 LOC, including the `ces/`
  subpackage),
- small downstream utilities — `pyphi/dynamics.py`, `pyphi/timescale.py`,
  `pyphi/graphs.py`, `pyphi/connectivity.py`.

`visualize/` is the priority: it is the largest of the group and the most
tightly coupled. Four problems, in priority order:

- **Coupling to model internals.** `visualize/ces/` reaches directly into
  `PhiStructure` / `Distinction` / `SIA` attributes — the
  `get_values(objects, attr_or_func)` accessor at
  `visualize/ces/__init__.py:885` walks arbitrary attributes/callables over
  result objects, and `theme.py` / `text.py` import `pyphi.models.fmt`. Model-
  shape changes ripple straight into the plotting code with no insulating layer.
  Decouple by consuming the stable public projection of the result types (the
  same surface P15 freezes), so future model changes don't break figures.
- **Internal structure / size.** `visualize/ces/__init__.py` is 895 lines and
  is almost entirely private `_plot_*` helpers (`_plot_purviews`,
  `_plot_cause_effect_links`, `_plot_mechanisms`, `_plot_two_relation_faces`,
  `_plot_three_relation_faces`, and their single/multiple-trace variants)
  behind two public entry points (`plot_ces`, `highlight_phi_fold`).
  Split the purview / link / mechanism / relation-face plotting into focused
  submodules alongside the existing `geometry` / `colors` / `theme` / `text`
  split.
- **Backend / API design.** The package hard-requires plotly, matplotlib, and
  seaborn together (`visualize/__init__.py`) and mixes them across entry points
  with inconsistent signatures and an ad-hoc `**theme_overrides` convention.
  Settle a coherent public plotting API — consistent argument order, theme
  handling, figure return types — and document which backend each entry point
  uses.
- **Test coverage.** `visualize/` has no tests today (the only related test is
  `test/test_connectivity.py`, which covers `pyphi/connectivity.py`, not
  visualization). Add figure-structure smoke/regression tests — assert on the
  figure's data structure (trace counts, coordinate shapes, color assignments
  against a golden), not the rendered image, since visualization is hard to
  pixel-test.

`substrate_generator/` is smaller and healthier, but the `UNIT_FUNCTIONS`
registry (`substrate_generator/__init__.py`) and the ising/weights machinery
have no test file either, and `visualize/ising.py` reuses
`substrate_generator.ising.energy`. The `dynamics.py` / generator `ising.py`
overlap that P14b flags should be resolved here rather than there. Add a
`test_substrate_generator.py` exercising each unit function and the ising
fixtures already in `test/data/` (`ising_tpm.npy`,
`ising_stationary_distribution.npy`). The downstream utilities (`dynamics.py`,
`timescale.py`, `graphs.py`, `connectivity.py`) are small and mostly
mechanical; the work there is verifying they track the post-rename core types,
consolidating the ising overlap, and back-filling tests where missing.

- *Why here / dependencies:* depends on stable core model types (P8) —
  decoupling visualize from `PhiStructure` / `Distinction` internals is only
  worth doing against the final shapes. Sequences immediately **before** the
  P15 surface freeze so the new visualize / substrate_generator public API is
  what gets frozen, and supersedes the "Update `pyphi/visualize/`"
  compatibility bullet in P15 (that bullet only patched imports to keep figures
  compiling — this does the real decoupling and reorganization).
- *Files:* `pyphi/visualize/**` (incl. `ces/`),
  `pyphi/substrate_generator/**`, `pyphi/dynamics.py`, `pyphi/timescale.py`,
  `pyphi/graphs.py`, `pyphi/connectivity.py`; new `test/test_visualize.py`,
  `test/test_substrate_generator.py`.
- *Risk:* low-to-medium. No numeric results depend on these modules, so golden
  fixtures are unaffected; the risk is API churn for users who script the
  plotting functions directly, which the P15 surface freeze scopes anyway.

**P15. `jsonify` retirement + test reorg + docs / Jupyter / pandas / ASV-in-CI**

The victory-lap bundle. Must be last because everything preceding it changes the
public API surface.

- Replace `pyphi/jsonify.py` with `msgspec`-based serialization for types that need
  it (SIA, PhiStructure, golden fixtures); delete the custom
  `CLASS_KEY`/`VERSION_KEY`/`ID_KEY` registry; provide `to_dict()` via `ToDictMixin`
  for types that don't need round-trip. Migration tool to rewrite old JSON.
- Mirror `pyphi/` structure in `test/`. Organize the SIA tests by **formalism**:
  `test_big_phi.py` mixes IIT 3.0 and 4.0 and can split along those lines.
  `test_big_phi_robust.py` was renamed to `test_iit4_sia_components.py` (it is
  the IIT 4.0 SIA component-level test set — scalar φ regression,
  repertoire/partition structure — distinct from the whole-object golden tests).
- Sphinx site rebuilt against new architecture. New "Architecture" guide explaining
  the `Substrate → System → PhiFormalism → PhiStructure` layering, with
  direct citations to Albantakis et al. 2023 equations on every public method.
- **Systematic docstring cleanup pass.** During the 2.0 refactor, many
  docstrings accumulated migration-context phrasing — "roughly today's
  :class:`pyphi.network.Network` minus the TPM", "The replacement for
  :class:`pyphi.subsystem.Subsystem`. Immutable. Hashable.", "P7 stages: Task
  3.1: skeleton...", "Delegates to the legacy ... future cleanup can relocate
  the implementation if desired", etc. These read fine during the refactor
  but become noise as the project evolves: references decay, planning
  context becomes meaningless, and the docstring fails its primary job.
  Sweep every `pyphi/**/*.py` file (and notebook) and rewrite each
  docstring as if a fresh contributor encountered the file with no
  migration history — describe what the thing IS, not what it WAS,
  REPLACES, or HOW IT WAS BUILT. Project-stage markers (P-numbers,
  "Phase A", task numbers) MUST NOT appear; cross-references to
  legacy/replaced classes are removed unless the docstring is
  explicitly a deprecation notice. This is highest-impact for
  public-API classes (anything in `pyphi.__init__.py` or returned by
  a public function) because they end up in the rendered docs site.
- `__repr__` and `_repr_html_` on all frozen-dataclass results. Since they're
  dataclasses this is ~20 lines each.
- Extend `ToPandasMixin` to `SystemIrreducibilityAnalysis` and `PhiStructure`.
- ASV already configured; wire into CI on a nightly schedule with regression alerts.
- **Retire the eager recursive submodule walk in `pyphi/__init__.py`**
  (`_import_submodules`). It exists for two reasons that have better
  solutions: (a) registry population via registration decorators — replace
  the filesystem walk with explicit imports of known registrants at each
  registry's home module (auditable; third-party plugins are unaffected,
  they register when the user imports them); (b) submodule attribute
  convenience (`pyphi.examples` after bare `import pyphi`) — replace with a
  PEP 562 module-level `__getattr__` that lazily imports on first access
  (scipy/sklearn pattern). Benefits: `import pyphi` no longer fails when any
  one module breaks, the `_skip_import` hand-list for optional deps
  (visualize, the xarray backend) disappears, import time drops, and the
  P6a lazy-import discipline stops being undermined by the walk. The bulk
  of the work is the **registry audit**: every decorator-registration site
  must be reachable from an explicit import, or a measure/scheme silently
  vanishes from its registry — trace each registry's registrants and pin
  them with registry-contents tests before removing the walk.

- *Files:* `pyphi/jsonify.py`, new `pyphi/models/_serialize.py`, all of `test/`,
  `docs/`, `benchmarks/`, `.github/workflows/`.
- Update `pyphi/examples.py` (1545 lines) — constructs Subsystems throughout;
  must track the new `CandidateSystem` API from P7.
- Update `pyphi/dynamics.py` (117 lines) and `pyphi/timescale.py` (54 lines) —
  import from core pyphi; need updating when TPM types change.
- Visualize / substrate-generator public surface — the real decoupling and
  reorganization happens in **P14d** (auxiliary module refresh), which
  sequences just before this freeze. P15 only confirms the new public plotting
  API is the one that gets frozen, rather than patching imports further.
- Update `pyphi/connectivity.py` and `pyphi/graphs.py` — verify compatibility.
- Also triage and close/merge minor open PRs: #114 (strong connectivity shortcircuit),
  #116 (pandas circular import — likely resolved by file moves), #130 (visualization
  limit), #134 (Jupyter fix), #117 (benchmarking notebook).

### Phase H — Performance and approximations

**Release scope:** P17 (performance characterization) and P18 (sparse causal
inversion) are **in the 2.0 release**, sequenced *after* the P15 surface freeze —
they are internal-only optimizations and do not reopen the public surface. They
may fall back to post-2.0 only if initial scoping shows them too large. P16
(approximation framework) is **post-2.0**: a separate research direction enabled
by, but not part of, the 2.0 refactor.

**P16. Approximation framework (φ\*, φ_G, and beyond)**

With the `PhiFormalism` Protocol established (P4), the `formalism/approx/` directory
is ready for approximation methods. Each approximation implements `PhiFormalism` with
`exact=False` and provides an `error_bound()`. Initial candidates:

- **φ\* (phi-star)**: Polynomial-time geometric integrated information. Uses KL
  divergence instead of full MIP search. Can be implemented as a formalism that
  replaces the exhaustive partition evaluator with a greedy or spectral method.
- **φ_G**: Graph-theoretic approximation based on effective information.
- **Heuristic CES approximations**: Avoid exhaustive distinction enumeration by
  sampling or bounding.
- **Zaeemzadeh-style bounded-exact**: Use the P13 upper bounds to provide certified
  approximations with provable error margins — not heuristic, but giving up exhaustive
  enumeration in exchange for guaranteed bounds.

The architecture built by P1–P15 supports this naturally: approximation methods
produce the same `SIA`/`PhiStructure` result types (with metadata flagging them as
approximate), can use the same `CandidateSystem` inputs, the same `Repertoire` types,
and the same parallelization infrastructure. The `PartitionScheme` Protocol already
accommodates non-exhaustive search strategies. Users select an approximation via
`pyphi.approx.phi_star(subsystem)` alongside `pyphi.iit4.phi_structure(subsystem)`.

**P17. Cross-formalism performance characterization + targeted optimization**

*Motivation.* The 2.0 work delivered a real IIT 4.0 speedup, but the initial
cross-temporal benchmark against commit `b3aaa3e5` (last pre-2.0 commit, parent
of P0) **mis-measured it** (corrected 2026-06-26, Wave A): the harness compared
pre-refactor `new_big_phi.phi_structure` (full structure: SIA + distinctions +
relations) against post-refactor `formalism.sia` (system-φ only), so the
reported "19–43× speedup widening with size" was a scope artifact — on
`rule154`, ~97% of the gap is the CES work `sia` does not do. The de-confounded,
like-for-like result: the **SIA inner loop is ~18–20× faster per partition** and
the **CES ~2× faster**, driven primarily by the `core/repertoire_algebra.py`
kernel rewrite. Net wall time can still *rise* under the default
`DIRECTED_SET_PARTITION` scheme, which evaluates ~35× more partitions (each ~18×
cheaper). The per-operation gain is real and large but masked by the scope
mismatch and the scheme change (`benchmarks/iit_3_vs_4/README.md`). The 2026 cap
cost is closed (the cap is computationally free; `logistic3_k8` gives non-zero
φ_2026), the config-behavior sweep found no documented-versus-actual mismatch
(both pre-2.0 config bugs confirmed fixed), and the seeded 6–7 node generator
plus n=6 sizing land the Part 3 construction; the only remaining work is the
6–7 node server matrix (the n=7 runs are batch-only, server-gated).

*Scope.*

- **Extended network coverage.** Push the benchmark beyond 5 nodes. Likely
  needs synthesized networks rather than relying on the `pyphi.examples`
  catalog, plus a way to time-bound IIT 3.0 runs (or skip them past a
  size threshold). Identify the network size at which `iit4_sia_2023`
  hits the limits of being interactive (~10s/trial) and at which it
  becomes batch-only (~minutes/trial).
- **2026-cap exercising networks.** All standard 3–5-node example
  networks make `iit4_sia_2026` return φ=0 (cap collapses + short-circuit).
  We can't honestly cost the 2026 variant without a network where it
  produces a non-zero result. Either synthesize one, or pull from the
  paper's worked examples.
- **Mechanism deep-dive.** Take a representative network (likely `macro`
  or `rule154`) and walk through the pre/post profiles function by
  function to identify which 2.0 changes actually produced the 4.0
  speedup. Candidate hypotheses to test: (a) the `formalism.iit4.sia`
  loop no longer recomputes the unpartitioned CES per cut the way
  `compute._sia` did pre-refactor; (b) the layered config split (P10)
  eliminated per-call `__getattr__` overhead in tight loops; (c) the
  P11 parallelization redesign matters at this scale. Write up findings
  as an internal performance-architecture note.
- **Residual shipping-hack sweep.** The construction of the cross-temporal
  benchmark surfaced two real issues (`PARALLEL=False` not actually
  disabling subprocess evaluation in pre-refactor `_sia_map_reduce`;
  IIT 3.0 + `GENERALIZED_INTRINSIC_DIFFERENCE` raising AttributeError).
  The first was post-refactor-relevant; the second was pre-only.
  Spend a 1–2-day sweep looking for analogous issues in the current
  2.0 hot paths — places where a config flag's documented behavior
  doesn't match its actual behavior, or where a config combination
  raises rather than producing a clean result.
- **Optional: top-1 targeted optimization.** If the mechanism deep-dive
  identifies a clear remaining bottleneck (e.g. a redundant repertoire
  recomputation, a parallelism gate that doesn't fire when it should),
  land a targeted fix and re-benchmark. Bound to ~1 week; bigger
  rewrites get their own roadmap item.

*Why here.* Post-surface-freeze (P15 has shipped, the public API is
stable, ASV-in-CI from P11.8 Tier 2 exists). The investigation needs the
clean post-2.0 surface as the reference point, and the benchmark
infrastructure from P11.8 Tier 2 to avoid re-inventing harness work.
Pairs naturally with P16 (approximation framework) because knowing where
the exact-computation cost lives informs which approximations are worth
building — e.g. if 80% of the cost is in mechanism-MIP search, then
`φ*`-style mechanism-level approximations have higher leverage than
`φ_G`-style system-level ones.

*Files.* `benchmarks/iit_3_vs_4/` (extend the existing cross-temporal
harness with larger-network support and synthesized fixtures);
`benchmarks/iit_3_vs_4/README.md` for the results write-up; possibly
small fixes in `pyphi/formalism/` if the targeted optimization lands.

*Risk.* Low for the measurement portions; medium for any landed
optimization (perf fixes in hot paths have a history of subtle
correctness regressions — see the P11.8 motivating story of the
60–300× slowdown that survived golden tests).

*Leverage.* Documents a publication-relevant claim (the 2.0 work
delivered a measurable per-operation speedup) with reproducible numbers,
and informs the P16 approximation design. The existing benchmark harness
in `benchmarks/iit_3_vs_4/` already runs against both pre-
(`b3aaa3e5` worktree) and post-refactor checkouts; the harness needs
extension rather than rewrite.

**P18. Sparse causal inversion — avoid materializing the full substrate joint**

*Motivation.* The cause-side Bayesian inversion is the one place in the 2.0
compute path that materializes the full substrate joint distribution.
`_cause_tpm_factored` (`pyphi/core/tpm/marginalization.py`) builds
`pr_joint = ∏ᵢ factorᵢ(sₜ)[stateᵢ]` as a dense array of shape
`∏ alphabet_sizes` — `aⁿ` in the substrate size `n` — to perform the inversion
`P(sᵢ,ₜ | s_M,ₜ₊₁)` (IIT 4.0 Eq. 4). The forward/effect direction
(`_effect_tpm_factored`) stays factored and never forms the joint, and the
repertoire builders (`_cause_repertoire_inner`) are already purview-sized
(`a^|purview|`). So the `aⁿ` cost is localized to this single cached step — but
it sets a hard exponential floor on substrate size that is *additional to* the
subsystem/partition combinatorics. For sparse connectivity the inversion
factorizes over the connectivity graph, so the dense joint is avoidable.
(Surfaced during the k-ary cut fix, `7a8efe62`, when characterizing where
full-dimension factors actually cost anything.)

*Scope / task order.*

1. **Confirm the bottleneck binds.** Using the P17 / P11.8 Tier 2 benchmark
   harness, measure the `_cause_tpm_factored` `aⁿ` materialization against the
   subsystem/partition combinatorics across network sizes and connectivity
   densities. Establish the regime (size × sparsity) where the dense joint, not
   the partition search, is the binding constraint. If it never binds for
   tractable sizes, stop here and record the negative result.
2. **Design the sparse inversion.** Factor the inversion over the connectivity
   structure (connected components of `cm`, or a junction-tree /
   belief-propagation formulation) so the joint is never formed densely.
   Specify the exact algebra against Eq. 4 and the conditions under which it
   reduces to the dense path.
3. **Introduce a reduced-dimension factor representation.** Reduced factors
   (spanning only a node's actual inputs, `a^d·k` with `d` = in-degree) become
   the natural input and intermediate representation. This relaxes the
   full-dimension rejection from the factored-TPM contract hardening — the
   rejection stays the default; sparse mode opts in with explicit input-index
   labels (the xarray backend already carries axis labels).
4. **Implement, gated behind exact-parity.** The sparse path must produce
   byte-identical `cause_tpm` / SIA results to the dense path on every existing
   golden (the dense path is the oracle). Differences are bugs, not
   approximations — this is an *exact* optimization.
5. **Benchmark and document.** Re-run the P17 harness; document the achieved
   scaling and the new tractable-size ceiling.

*Why here.* Exact optimization, not approximation, so it is distinct from P16;
and it is the kind of "bigger rewrite" that P17 explicitly defers to its own
item. It needs (a) the factored-TPM contract hardening to have established the
clean full-dimension default it relaxes, (b) the P17 characterization to
confirm the bottleneck binds before investing, and (c) the P11.8 Tier 2
benchmark infrastructure. Pairs with P16: exact sparse compute and bounded
approximation are complementary levers for large networks.

*Files.* `pyphi/core/tpm/marginalization.py` (`_cause_tpm_factored`),
`pyphi/core/tpm/factored.py` (reduced-factor representation + opt-in
validation), `pyphi/system.py` (`proper_cause_tpm` and its consumers),
`benchmarks/iit_3_vs_4/` (scaling measurement).

*Risk.* Medium-high. Touches a correctness-critical hot path — the cause TPM
feeds every Φ computation — so the exact-parity gate against the dense oracle
is the primary mitigation. The sparse algebra must handle recurrent/cyclic `cm`
(not just feed-forward), where naive component factorization breaks and a
junction-tree / loopy formulation is required.

*Leverage.* Raises the substrate-size ceiling for sparse networks independently
of approximation, and gives reduced-dimension factors — rejected by default
under the contract hardening — a principled home.

**Status (negative result, 2026-06-27).** Task 1 ran and the bottleneck does
not bind, so tasks 2–5 were not pursued. On a seeded sparse Ising substrate
(ferromagnetic, density 0.30), a full IIT 4.0 SIA at `n=7` spends ~94% of its
time in the `DIRECTED_SET_PARTITION` search; `_cause_marginal_factored` is ~6%
(mostly downstream `FactoredTPM` construction, the dense `pr_joint` itself
sub-millisecond). Because the partition count grows ~7.8×/node against the
joint's `aⁿ` (2×/node binary), the inversion's runtime share shrinks toward
zero with `n` — 6% at `n=7` is the high-water mark. The one truly `aⁿ`
representation cost is substrate construction (full-dimension factors), which is
milliseconds at every tractable size and only reaches seconds near `n=16`,
where the partition search is already intractable. B6's effect-side
generalization does not change the conclusion: the dominant cost is the *number*
of purview-sized repertoire evaluations the cut lattice demands — not any single
marginal's dimensionality — and low treewidth does not make the
treewidth-independent partition search tractable. Building junction-tree
inference would touch a correctness-critical hot path to shave a shrinking ≤6%
while the substrate-size ceiling stays pinned by the partition combinatorics, so
it was not built. If a future need arises for large-sparse-substrate repertoire
queries *outside* the Φ partition search, the lever would be the
reduced-dimension factor representation (task 3), not the cause inversion alone —
a separate research item, not 2.0 scope.

---

## Path-Dependency Graph

![Path-dependency graph](ROADMAP_path_dependency.svg)

<details>
<summary>ASCII version</summary>

```
     ┌────────────────┐
     │ P0 Python 3.13 │
     │   dep verify   │
     └───────┬────────┘
             │
      ┌──────▼───────┐
      │ P1 Golden    │
      │    harness   │
      └──────┬───────┘
             │
      ┌──────┴──────────────┐
      │                     │
 ┌────▼─────┐        ┌─────▼─────┐
 │P2 Hypoth.│        │P3 Protocols│  ← P2 and P3 are independent; can overlap
 │invariants│        │+ CES fix   │
 └────┬─────┘        └─────┬─────┘
      └──────────┬──────────┘
                 │
          ┌──────▼────────────┐
          │ P4 Formalism split│ ◀─── pivot
          └──────┬────────────┘
                 │
          ┌──────▼───────┐
          │ P5 Metric API│
          └──────┬───────┘
                 │
          ┌──────▼───────┐
          │ P6 Partition │
          │   algebra    │
          └──────┬───────┘
                 │
          ┌──────▼─────────────────┐
          │ P6a Lazy graphillion + │ (also unlocks LocalThreadScheduler in P11)
          │   globals audit        │
          └──────┬─────────────────┘
                 │
          ┌──────▼─────────────────┐
          │ P6b ZDD migration      │ (graphillion → OxiDD)
          │   to OxiDD             │
          └──────┬─────────────────┘
                 │
          ┌──────▼───────┐
          │ P7 Subsystem │ ◀─── architectural pivot, big-bang
          │   rewrite    │
          └──────┬───────┘
                 │
       ┌─────────┼─────────┐
       │         │         │
   ┌───▼──┐  ┌───▼──┐  ┌───▼───┐
   │ P8   │  │ P9   │  │ P10   │
   │Models│  │Cache │  │Config │
   └───┬──┘  └──────┘  └───┬───┘
       │                   │
       │            ┌──────▼────────────┐
       │            │P11 Parallel       │
       │            │ (+ ThreadScheduler│
       │            │  if no-GIL)       │
       │            └──────┬────────────┘
       │                   │
       ▼                   ▼
   ┌──────────────────────────┐
   │ P12 Non-binary units      │
   └──────┬────────────────────┘
          │
   ┌──────▼──────────┐
   │ P13 Zaeemzadeh   │
   │  upper bounds    │
   └──────┬──────────┘
          │
   ┌──────▼──────────┐
   │ P14 Macro +      │
   │    actual        │
   └──────┬──────────┘
          │
   ┌──────▼──────────┐
   │ P14b Matching/   │
   │   perception     │
   └──────┬──────────┘
          │
   ┌──────▼──────────┐
   │ P14d Auxiliary   │  (needs stable models P8; freeze-before-P15)
   │  module refresh  │
   └──────┬──────────┘
          │
   ┌──────▼──────────┐
   │ P15 jsonify +    │
   │    docs + ASV    │
   └─────────────────┘
```

</details>

**Critical chains:**

- **Correctness safety chain:** P1 → P2 → (everything numerical)
- **Formalism chain:** P3 → P4 → P5 → P6 → P6a → P6b → P7 (core architectural backbone)
- **No-GIL enablement chain:** P6a (lazy import + globals audit) → P6b (graphillion
  → OxiDD swap) → P11 (`LocalThreadScheduler`). All three required for the
  free-threaded benefit; without any one, the thread scheduler degrades to GIL mode.
- **Parallel track (independent of the formalism chain once P10 lands):** P11.
- **Strictly after backbone:** P8, P9, P10, P12.
- **Aggressive features after stability:** P13.
- **Auxiliary refresh (needs stable models P8; freezes just before P15):** P14d.
- **Deferred / victory lap:** P14, P15.

---

## Sequencing Rationale

Four interlocking principles drive this order.

**(a) Safety net before truth-preserving refactors.** P1 and P2 are project zero.
Every later project is either safe because of them, or unsafe without them. The
specific engineering call here is that the golden fixture format must be independent
of `pyphi/jsonify.py` — otherwise P15 would invalidate the fixtures P1 depends on.
Store as `.npz` or minimal plain JSON of numbers and tuples, never pickled objects.

**(b) Strategy before algorithm.** P4 (the formalism split) unlocks every subsequent
refactor's shape. Without it, each of P5–P10 would contain its own mini-version of
this project, and the result would be far messier. The cost of doing it at P4 is
much less than the cost of doing it at P7.

**(c) Types before operations.** P3, P5, P6 establish the types that every
formalism-level operation consumes. P7 (subsystem rewrite) is the first
formalism-level operation. You cannot sensibly refactor `find_mip` without first
knowing what a `Repertoire`, `DistanceMetric`, and `Partition` are — and the current
codebase doesn't really commit to an answer on any of those. This is why splitting
`models/mechanism.py` is P8 not P1: its complexity is a symptom, not a cause.

**(d) Correctness before performance.** P1–P9 are correctness-motivated.
P11 (parallelization) is the first performance-motivated project, deliberately
placed after the types settle because parallelization introduces non-determinism
that is much harder to debug on top of unstable types. P13 (Zaeemzadeh pruning) is
even later because its correctness is delicate and requires both typed partitions
and robust property testing.

**On path dependencies nobody at first glance sees:**
P6 (partitions) must precede P7 (subsystem rewrite) because the rewrite needs to
talk to *one* partition abstraction. P9 (cache) and P10 (config) must follow P7
because cache boundaries and config scopes only become clear once the layering
exists. P11 (parallelization) is mostly independent but needs P10 because workers
today read `config.*` globals that silently pickle; post-P10 they receive explicit
config snapshots. P12 (non-binary) must follow P7 because it changes what
`CausalModel` wraps — doing it earlier would force P7 to be done twice.

---

## Test Infrastructure Strategy

Four orthogonal layers of coverage, established in order:

- **Layer A — Golden numerical oracle** (P1). Raw floats, raw partition tuples, raw
  arrays, stored in `.npz`. Format owned by the test harness, **not** by
  `jsonify`. Survives P15's jsonify retirement. Initial fixtures generated from
  a pinned commit manually validated against published IIT results.

- **Layer B — Property invariants** (P2). Hypothesis-driven on random small networks
  (≤4 nodes). Encodes every invariant from the 4.0 paper.
  Runs every PR with fixed seed; nightly with `hypothesis --generate`.

- **Layer C — Behavioral regression** (existing + P15 reorg). Existing test files
  rewired to the new API in P15.

- **Layer D — Performance regression** (~~P15~~ — **superseded by P11.8 Tier 2,
  landed 2026-06-22**). ASV runs nightly; deterministic cProfile call counts gate
  PRs. Tells you when a refactor silently broke memoization.

**CI requirement:** Layers A, B, C run on every PR. Layer D runs nightly.

**Current test suite health (verified):** 950 collected tests, 41s runtime, 855 passed,
93 skipped, 2 xfailed. This is a solid foundation — healthier than CLAUDE.md's
estimate of ~460 test functions.

**Acceptance criterion for "Phase A complete, safe to begin P4":** a deliberate
sign-flip mutation to `metrics/distribution.py` must fail at least three Layer A
fixtures AND at least one Layer B property. Run mutation-testing on a sample of
`subsystem.py` changes and confirm they fail.

---

## Risk Mitigation

**Golden fixture bit-rot.** If fixtures are ever regenerated from a buggy commit,
you've canonicalized a bug. Mitigation: pin the commit hash used for initial fixture
generation in `test/data/golden/README.md`, validate against published results by
hand before committing, and require all future fixture regeneration to cite the
mathematical property it is re-verifying.

**Big-bang subsystem rewrite (P7) produces wrong numbers.** Mitigation: worktree
development; Layers A+B+C all green before merge; optional `PYPHI_NEW_CORE=1`
env-var gate for one release cycle.

**Latent partition-family bug in P6.** The codebase may currently use generic
mechanism bipartitions where distinctions require disintegrating partitions
(Eq. 29). If true, fixing this changes numerical results. Mitigation: triage
before committing — validate the correct answer against Albantakis et al. 2023
Fig. 2 (distinction computation on the 3-node example). Update golden fixtures only
after confirming the fix matches the published values.

**Non-binary refactor (P12) breaks invariants that were always implicitly binary.**
Mitigation: Layer B is binary-parameterized until P12 begins, then parameterized
over state-space size. Layer A remains binary; nothing binary should change.

**Partial progress.** Each numbered project is a landable unit that leaves the
codebase at least as consistent as before. If work stops after P5, the metric API
is clean even though `subsystem.py` isn't yet split. No project requires the next
to have any value.

---

## Critical Files (highest blast radius, touched by multiple projects)

> **Historical (paths as of project start).** Most of these modules have since been split or
> renamed — `subsystem.py` → `system.py`/`substrate.py`, `metrics/` → `measures/`, `tpm.py` →
> `core/tpm/`, `repertoire.py` → `core/repertoire_algebra.py`, `conf.py` → `conf/`,
> `new_big_phi/` → `formalism/iit4/`, `models/mechanism.py` → `models/{ria,mice,…}.py`. Kept to
> record which projects co-touched the original high-blast-radius files.

- `pyphi/subsystem.py` — P4, P5, P6, P7, P9
- `pyphi/new_big_phi/__init__.py` — P4, P7, P11
- `pyphi/metrics/distribution.py` — P3, P5, P12
- `pyphi/partition.py` — P3, P6, P13
- `pyphi/models/mechanism.py` — P7, P8
- `pyphi/models/subsystem.py` — P7, P8
- `pyphi/tpm.py` — P7, P12
- `pyphi/repertoire.py` — P5, P7, P12
- `pyphi/conf.py` — P4, P10
- `pyphi/parallel/` — P11
- `pyphi/cache/` — P9
- `pyphi/relations.py` — P6, P8 (already wired to `phi_structure`)

## Existing Utilities to Reuse

> **Historical.** The data-structure utilities below still exist; some of the *planned moves* did
> not happen — `combinatorics.py` is still a single module (not a package) and `relations.py` is
> still top-level (not under `formalism/iit4/`). Kept as a record of the intended reuse.

- `pyphi/data_structures/pyphi_float.py` — `PyPhiFloat`: keep, extend via P5.
- `pyphi/data_structures/frozen_map.py` — `FrozenMap`: becomes load-bearing in P9.
- `pyphi/direction.py` — `Direction` enum: already cleanly integrated; no changes.
- `pyphi/registry.py` — `Registry[T]`: keep, becomes typed in P3.
- `pyphi/parallel/tree.py` — `TreeSpec`, `TreeConstraints`: reused by P11.
- `pyphi/parallel/__init__.py` — `MapReduce`: becomes Scheduler facade in P11.
- `pyphi/relations.py` — `ConcreteRelations`, `AnalyticalRelations`: move to
  `formalism/iit4/relation.py` in P4/P8; keep the `graphillion`-backed architecture.
- `pyphi/combinatorics.py` — analytical summation formulas: refactored into
  `combinatorics/` package in P6. The `graphillion.setset` integration is load-bearing.
- `pyphi/resolve_ties.py` — tie-resolution logic: reused in new formalism layer.
- `test/example_networks.py` — used by P1 golden fixtures.
- `test/hypothesis_utils.py` — expanded in P2.

## Open PRs to Absorb

> **Triaged 2026-06-26 (audit against current `main`): nothing left to absorb.** Every fix-type PR
> is already resolved in 2.0, and the rest are moot or superseded. The actual GitHub closes are the
> only remaining step (they need a maintainer). Kept for provenance.

**Fix PRs — already resolved in 2.0 (close as fixed):**
- **PR #141** (`distribution.unflatten()` argument order) — current `distribution.py` already calls
  `repertoire_shape(range(N), purview)` (the fix); the buggy `repertoire_shape(purview, N)` is gone.
- **PR #134** (`np.log2(..., out=…)`) — `pointwise_intrinsic_differentiation` already initializes
  `out = np.zeros_like(p)`, so the `where=`-masked elements are defined zeros (the real footgun fix;
  the PR's `out=None` was a no-op).
- **PR #114** (strong-connectivity short-circuit) — 2.0 already returns a null SIA on
  non-strong-connectivity in IIT 3.0 (`iit3/__init__.py`), IIT 4.0 (`iit4/__init__.py`), and AC.

**Moot / superseded (close):**
- **PR #140** (jsonify version tolerance) — jsonify deleted.
- **PR #142** (importorskip `ray`/`redis`) — `ray` is gone (joblib + loky); largely moot.
- **PR #130** (limit plotting to 2–3 relations) — contradicted by P14d A-5 (higher-degree relations
  drawn deliberately).
- **PR #116** (rename `pandas.py` to dodge a circular import) — `models/pandas.py` exists; no
  circular import in the suite.
- **PR #138** (`feature/substrate_modeler`) and **PR #105** (`feature/tpm-class`) — absorbed by P7 /
  P12. **PR #49** (TPM constructor) and **PR #40** (2021 visualize edits) — superseded.
- **PR #117** (nodes/time benchmarking notebook) — superseded by the ASV benchmark suite (P11.8).

**Mechanical / maintainer's call:**
- **PR #133, #135** — pre-commit autoupdates against an old base; pre-commit.ci manages this now.
- **PR #137, #136** — dependabot bumps (pillow, cryptography), almost certainly transitive
  doc/build deps; low risk, merge or let dependabot re-issue.

- **Matching research repo (external)** — Research code implementing Mayner, Juel, &
  Tononi 2024 (intrinsic meaning, perception, and matching). ~1500 LOC. Folded into
  PyPhi as P14b. Uses subclassing pattern over PhiStructure/Concept/Relation.

---

## Migration Strategy for Existing Users

PyPhi 2.0 is a **new major release with no backwards compatibility guarantee**. However,
to ease transition:

- **Deprecation warnings in 1.x final release:** Before 2.0, ship a 1.x release that
  adds `FutureWarning` on all APIs that will change (e.g., `config.IIT_VERSION`,
  `Subsystem.concept()`, `DistanceResult.__array__`).
- **Migration guide:** Ship `docs/migration-2.0.md` documenting every API change.
  Auto-generate from the `SubsystemInterface` Protocol (P3) by diffing old vs new
  public surfaces.
- **Updated demo notebook:** Rewrite `docs/examples/IIT_4.0_demo.ipynb` as the
  canonical 2.0 tutorial, showing `pyphi.iit4.phi_structure(subsystem)` rather than
  the old `new_big_phi` imports.
- **`pyphi.compat` module (optional, if demand exists):** Thin shims mapping old API
  (`compute.big_phi()`, `new_big_phi.phi_structure()`) to new entry points. Emits
  `DeprecationWarning`. Can be removed in 2.1.

---

## Verification Plan

- **Each project independently verified:**
  - Run `uv run pytest` — all existing tests pass.
  - Run Layer A (golden fixtures) — all numerical results match to 1e-12.
  - Run Layer B (Hypothesis) — no property violations on 1000 runs.
  - Run `uv run pyright pyphi` — no new type errors.
  - Run `make benchmark` (after P15) — no performance regression >10%.

- **End-to-end verification after P7:**
  - Reproduce Figure 1 from Albantakis et al. 2023 (identifying complexes).
  - Reproduce Figure 2 from Albantakis et al. 2023 (computing distinctions).
  - Reproduce Figure 4 from Albantakis et al. 2023 (computing relations).
  - Reproduce Figure 7 from Albantakis et al. 2023 (state dependence; verify
    φ values for `ABcdE`/`ABcde`/`ABcd` states).
  - Verify IIT 3.0 regression tests in `test_big_phi.py` still pass unchanged.

- **End-to-end verification after P13:**
  - Shadow-mode pruning comparison against unpruned results on all Layer A fixtures
    — exact equality required.
  - Performance: full SIA on a 6-node specialized lattice (Fig. 6D) completes
    in < X% of current wall time, with the concrete threshold set based on
    measurement during P11.

- **Mathematician's acceptance test:** open the post-P7 code and point at every
  Greek letter in Albantakis et al. 2023 to a corresponding class, method, or
  registered function. If that test passes, the refactor has succeeded.


---

## Informal notes — pre-release housekeeping

- clean up / reorganize test suite

- **Condense changelog fragments before 2.0 ships.** Several
  fragments in ``changelog.d/`` describe transitions between
  intermediate 2.0-development states that no released version ever
  exposed (e.g., the cruelest-cut → paper-faithful switch in
  ``paper-faithful-state-tie.change.md`` describes replacing a
  PyPhi-specific convention that itself only existed during the 2.0
  push). A user reading the 2.0 changelog will not have seen those
  intermediate states. Before release, sweep the fragment set and
  rewrite as if 2.0 is the first time the user encounters this
  behaviour — squash transition-describing language into "in 2.0,
  the SIA selects ...". Probably an evening's work just before the
  towncrier-build step of the release.

- **Paper-aligned cause/effect terminology cleanup.** ``System.cause_tpm``
  and ``System.effect_tpm`` are misnomers: ``cause_tpm`` returns a
  posterior distribution over past states (a ``CausePosterior`` after
  P12b's type-hierarchy refactor), not a transition probability matrix;
  ``effect_tpm`` returns the conditioned forward TPM (less misleading
  but still loose). Same shape of project as P11.7 (concept/distinction
  rename) — mechanical search-replace through callers, tests, docs, with
  a brief IIT 4.0 paper read first to pick the paper-faithful names
  (``cause_function`` / ``effect_function``? ``cause_posterior``?
  ``intrinsic_information_*``? Albantakis et al. 2023 has specific
  vocabulary worth aligning to). Touches ``pyphi/system.py``,
  ``pyphi/actual.py``, ``pyphi/core/tpm/marginalization.py``,
  ``pyphi/core/repertoire_algebra.py``, plus consumers and ~30 test
  sites. Roughly 1–3 days. Independent of any other in-flight project.

- **`JointTPM` as a clean joint *view* over `FactoredTPM` — landed (2026-07-09, commit
  `4df22ab7`; plan `docs/superpowers/plans/2026-07-08-jointtpm-view.md`).** Realizes the
  P12a design's two coexisting `TPM`-Protocol representations: `FactoredTPM` (canonical
  per-node storage, k-ary-native) stays the only *stored* TPM, and `JointTPM` is now a
  read-only, k-ary, eager-snapshot **view** of the joint conditional (the joint peer,
  produced by `Substrate.joint_tpm()` / `FactoredTPM.to_joint()`). The legacy
  `JointTPM`/`JointDistribution` container, its `ArrayLike` numpy-proxy base (the three
  `TODO(tpm)` markers), and `joint_distribution.py` are **deleted**. The compute path moved
  off the container first, φ-invariant (goldens byte-identical, no regeneration): per-node
  marginals are plain ndarrays built via `FactoredTPM.factor(i)` + free
  `_node_ops.{marginalize_out,condition}` helpers (`node.py`/`repertoire_algebra.py`),
  `dynamics.py` operates on arrays, and `marginalization.py` routes joint inputs through
  `to_array()`. Earlier substrate increment (2026-07-08, `b006aefb`: input coercion via
  `convert.*`, `_legacy_binary_joint`/`reconstitute_tpm` removed, `num_states` `2**n` k-ary
  bugfix) is subsumed. **Follow-ons that landed with it:** `dynamics.simulate`'s
  state-by-state path re-sampled via precomputed inverse-CDF (`np.searchsorted`), ~120×
  faster, with the Ising stationary-distribution test re-homed onto the public
  `dynamics.simulate`; and `FactoredTPM` gained `is_deterministic` / `permute_nodes` /
  `subtpm` to preserve the dense-TPM convenience surface (`expand_tpm` intentionally
  dropped — `joint_tpm()`/`to_joint()` already materialize the dense form).

- **~~Retire ``config.numerics.precision`` when IIT 3.0 is dropped.~~ (Moot — 3.0 is kept.)**
  The setting is a holdover from the EMD-era ``pyemd`` C-library noise, and the original idea
  was to remove it once 3.0 support was gone. But IIT 3.0 is being **kept** behind the
  `PhiFormalism` Protocol (see the IIT-3.0 decision under [Target Architecture](#target-architecture)),
  so the triggering condition will not occur; `precision` stays. Revisit only if 3.0 is ever removed.

- **AC default: extended background vs. strict Eq. 2.** PyPhi's
  ``TransitionSystem`` currently freezes substrate units outside
  ``cause_indices`` at their observed ``before_state`` (the IIT 4.0
  extended-background convention). The 2019 AC paper's *default*
  prescription (Eq. 2) is uniform causal marginalization over
  ``V_{t-1} \ X_{t-1}``; the paper presents extended background
  (Section 3.3, "Distinct Background Conditions") as an optional
  modeling choice driven by domain knowledge, not the default.
  ``noise_background=True`` is the closer-to-paper-Eq.2 mode.

  The current docstring describes the extended-background path as
  "the asymmetric background-conditioning rule from the 2019
  Albantakis et al. formalism" — this elides that the 2019 paper
  presents it as Section 3.3's option, not the framework's default.
  PyPhi has effectively retrofitted AC into the IIT 4.0 (2023)
  extended-background convention.

  Open question: should ``noise_background=True`` be the default, to
  match the AC paper's Eq. 2? This would be a breaking change for
  downstream AC results, so deferring; surfaced here so the question
  isn't forgotten. If we keep the current default, the docstring
  should at least be sharpened to acknowledge the semantic choice
  rather than claim paper-fidelity it doesn't have. No action
  required before release; flag for a future AC-semantics review.

- **p53-Mdm2 golden fixture (deferred from P12b Task 22).** Two synthetic
  k>2 fixtures (``multivalued_k3_tiny``, ``multivalued_2x3x3``) were landed in
  P12b; the p53-Mdm2 network from Gomez et al. 2021 was deferred. Follow-up:
  reconstruct the substrate from the paper's Table 1; if the SIA Φ value
  reproduces the paper's within ``config.numerics.precision = 13``, land it as
  a third k>2 golden alongside the two synthetic ones. The reference is:
  Gomez et al. (2021), "Integrated information theory predicts …",
  *PLoS Computational Biology* 17(11): e1009585.

- **Ship a `py.typed` marker.** The package has an active typing effort (pyright in
  standard mode, type stubs in pre-commit) but no `py.typed` file, so downstream projects
  get no type information from PyPhi. Add the marker and include it in the wheel.

- **Docs build is stale against the 2.0 surface.** `docs/api/*.rst` autodocs modules that
  no longer exist (`network`, `subsystem`, `compute`, `tpm`, `jsonify`); example prose calls
  `pyphi.Network(...)` / `pyphi.Subsystem(...)`, which are no longer exported;
  `.readthedocs.yml` pins Python 3.12 against `requires-python >= 3.13` and references a
  `docs/requirements.txt` that does not exist; notebook and config links point at a dev
  branch and a dead `master` branch. Fold into the [Documentation
  overhaul](#documentation-overhaul-20--iit-40) as its build-plumbing slice.

- **Release automation + changelog build.** `CHANGELOG.md` is frozen at 1.2.0 (2019) with
  the entire 2.0 body of work sitting unbuilt in ~190 ``changelog.d/`` fragments;
  `build.yml` only uploads artifacts on a tag with no PyPI publish. Add the towncrier build
  to the release step and a publish workflow.

- **Community scaffolding.** Missing entirely: `CONTRIBUTING`, `CITATION.cff` (no
  machine-readable citation despite being scientific software), `SECURITY.md`, issue/PR
  templates, `dependabot.yml`.

- **Packaging warts.** Remove or ship the dead commented-out `cluster` (Dask) extra; add a
  numpy floor (currently unpinned) and raise the 2014-era scipy floor; de-duplicate the
  tracked `justfile` / `Justfile`; add `lint` / `format` / `typecheck` / `changelog`
  just-recipes (today those exist only via pre-commit and CI).

- **Library-unfriendly import banner.** `import pyphi` prints a welcome message to stdout;
  consider silent-by-default (matching the logging rework) with an opt-in, so PyPhi imported
  as a dependency stays quiet.

- **Type-hardening as a named goal.** Only 11 of ~161 source files carry `# pyright:
  strict`; `pyphi/convert.py` is fully unannotated; `reportUnknown*` is globally disabled
  for gradual migration. Drive the package toward strict and re-enable the checks
  incrementally.

- **Structured error taxonomy.** The custom `exceptions.py` surface (~9 typed classes) is
  bypassed by the bulk of the package's ~200 raw `ValueError` / `TypeError` /
  `NotImplementedError` raises; route errors through the typed classes for consistent UX.

- **Dead-code / module-fate cleanup.** Delete `pyphi/compositional_state.py` (IIT-3.0-era,
  imported nowhere, untested) and the source-less stale `pyphi/visualize/ces/*.pyc`; decide
  the fate of the stranded `pyphi/timescale.py` (tested but unused); drop the committed
  `pyphi/pyphi.log`; resolve the three `substrate_generator` `NotImplementedError` design
  stubs (`ising.py` temperature=0, `unit_functions.py`, `utils.py`); pay down `actual.py`'s
  TODO / deprecation-shim debt (the highest such density in the package).

(Math-fingerprint cache keys was promoted to **P9.5** above.)
