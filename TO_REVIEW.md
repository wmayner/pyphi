# Holistic Engineering Reviews — Landscape & Queue

## Completed Waves (Merged to `main`)

### Pre-Wave Targeted Reviews (Dec 7–19)
- **Core IIT 4.0 solvers, repertoire algebra, macro TPMs & bounds** (`pyphi/formalism/iit4/`, `pyphi/core/`, `pyphi/macro/`, `pyphi/models/_composition.py`)
- **Campaign engine & scoped CES** (`pyphi/campaign/`, `pyphi/scope.py`)
- **Persistence, serialization & provenance** (`pyphi/serialize/`, `pyphi/provenance.py`, `pyphi/_files.py`)
- **Analysis settings & result reuse** (`pyphi/analysis.py`, `pyphi/conf/_analysis.py`, `pyphi/formalism/_reuse.py`, `pyphi/system.py`)
- **Actual causation & exception pickling** (`pyphi/actual.py`, `pyphi/formalism/actual_causation/`, `pyphi/exceptions.py`)

### Wave 1 — Completed Holistic Reviews (Dec 20–21)
1. ✅ **Execution Runtime: Cost Estimation, Caching & Parallelism** (`ba81d05d1..a5d3d68a1`) — `pyphi/cost.py`, `pyphi/cache/`, `pyphi/parallel/`, `benchmarks/benchmarks/runtime.py`
2. ✅ **Research & Experimental Workflow Drivers** (`b32f8e3a1..f4c3bc836`) — `pyphi/estimate.py`, `pyphi/landscape.py`, `pyphi/optimization.py`, `pyphi/sweeps.py`, `pyphi/dynamics.py`, `pyphi/_workflow.py`, `benchmarks/benchmarks/workflows.py`
3. ✅ **Visualization Ecosystem & Cross-Cutting `.plot()` Surface** (`f3df8c528..929093f0d`) — `pyphi/visualize/`, model `.plot()` hooks, MCP sweep plots, `benchmarks/benchmarks/visualize.py`
4. ✅ **Matching & Perceptual Systems** (`4ae244a35..db72ae5dc`) — `pyphi/matching/`, Format 3 serialization, Plotly renderers, `benchmarks/benchmarks/matching.py`
5. ✅ **Substrate Construction, Modeling, Topology & Examples Ecosystem** (`c620c06a3..63abdec65`) — `pyphi/substrate_generator/`, `pyphi/automorphism.py`, `pyphi/connectivity.py`, `pyphi/graph.py`, `pyphi/timescale.py`, `pyphi/examples.py`, MCP catalog SSOT, `benchmarks/benchmarks/modeling.py`
6. ✅ **Relations, Combinatorics, Partition Algebra & Tie Resolution** (`a3ec4729f..d29622bdc`) — `pyphi/combinatorics.py`, `pyphi/partition.py`, `pyphi/relations.py`, `pyphi/resolve_ties.py`, `benchmarks/benchmarks/relations_partitions.py`
7. ✅ **Measures, Numerics & Distribution/Conversion Primitives** (`e9b59ca9..b8cf670c`) — `pyphi/convert.py`, `pyphi/distribution.py`, `pyphi/numerics.py`, `pyphi/utils.py`, `pyphi/measures/`, `benchmarks/benchmarks/measures_primitives.py`
8. ✅ **Configuration, Validation, Labels & Contracts** (`f058ecc6..6d430337`) — `pyphi/conf/`, `pyphi/validate.py`, `pyphi/protocols.py`, `pyphi/labels.py`, `pyphi/types.py`, `pyphi/registry.py`, `test/test_protocols.py`, `benchmarks/benchmarks/conf_contracts.py`
9. ✅ **Domain Models, Display, Explain, Diff & Condensation** (`20424b36..9add7129`) — `pyphi/models/`, `pyphi/display/`, `pyphi/condensation.py`, `pyphi/relabel.py`, `benchmarks/benchmarks/models_display.py`
10. ✅ **Full `Node` → `Unit` Terminology & Architecture Overhaul** (`3b2c17f9..b41cb884`) — retired `pyphi/node.py` into `pyphi/core/_unit_factors.py`, unified `Substrate.units`/`System.units` on `Unit`/`UnitState`, disambiguated `.macro_units`, completed `node` → `unit` rename across library/config/tests/docs/benchmarks/MCP with v1–v3 serialization compatibility
11. ✅ **MCP Server & AI Assistant Surface** (`d0ed5907..c2711f84`) — decomposed `pyphi/mcp/server.py` into 6 `# pyright: strict` modules (`_state`, `_guard`, `_summaries`, `_inspect`, `_plot`, `_campaign`) with strict typing across all 15 MCP files; fixed ≥63u int64 overflow hang, `analyze` cache-key miss, boolean state validation, and Matplotlib figure leaks; vectorized `tpm_rows`; added `explain`, `diff_results` (+ `plot(kind="diff")`), `build_sparse_substrate`, `generate_substrate`, `workflows.md`, unit prose sweep, and `benchmarks/benchmarks/mcp_server.py`
12. ✅ **Core Spine, IIT 3.0 & Root Utilities** (`31e80115..a34c560c`) — extracted `pyphi/_substrate_search.py` (`# pyright: strict`), accelerated `System.apply_partition` (15.7× faster by sharing validated immutable fields and skipping redundant full-substrate reachability checks), cached `__hash__` on `Substrate` (1.9×), `System` (3.9×), and `MacroSystem`, deduplicated `Substrate.plot()` onto `state_by_state`, fixed `Direction.BIDIRECTIONAL.flip()`, deterministic mechanism ordering in `iit3.evaluate_partition`, `_evaluate_candidates` progress total, simplified `deferred_import.py`, enabled `# pyright: strict` across `formalism/iit3/__init__.py` and root utilities, and added `test/test_core_spine.py` and `benchmarks/benchmarks/core_spine.py`

---

All planned holistic engineering reviews across the entire codebase are complete and merged to `main`.
