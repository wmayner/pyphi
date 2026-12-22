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
8. ✅ **Configuration, Validation, Labels & Contracts** (`f058ecc6..6d430337`) — `pyphi/conf/`, `pyphi/validate.py`, `pyphi/protocols.py`, `pyphi/labels.py`, `pyphi/node.py`, `pyphi/types.py`, `pyphi/registry.py`, `test/test_protocols.py`, `benchmarks/benchmarks/conf_contracts.py`
9. ✅ **Domain Models, Display, Explain, Diff & Condensation** (`20424b36..9add7129`) — `pyphi/models/`, `pyphi/display/`, `pyphi/condensation.py`, `pyphi/relabel.py`, `benchmarks/benchmarks/models_display.py`

---

## Wave 2 — Remaining Work & Holistic Review Queue

### 10. Full `Node` → `Unit` Terminology & Architecture Overhaul *(in progress)*
- **Scope**: Retire heavy stateful `pyphi/node.py` (`Node`) into a private per-unit marginal cache on `System`; unify around lightweight `Unit` (`pyphi/core/unit.py`) + `UnitState` + `MacroUnit`; rename `MacroSystem.units`/`Complex.units`/`ExcludedCandidate.units` → `macro_units` with uniform `Substrate.units`/`System.units`; rename `NodeLabels` → `UnitLabels`, `node_labels` → `unit_labels`, `node_indices` → `unit_indices`, `n_nodes` → `n_units`, `from_nodes`/`to_nodes` → `from_units`/`to_units`, `state_by_node` → `state_by_unit` across code, tests, docs, benchmarks, and MCP while keeping v1–v3 serialization readable and actual graph vertices as `nodes`.

### 11. MCP Server & AI Assistant Surface *(capstone)*
- **Scope (~4,570 LOC, 9 files)**: `pyphi/mcp/` — 2,405L `server.py` monolith (`analyze` 215L, `plot` 120L, `_refuse_if_large` 114L, 17 tools), `install.py` (878L), `agents.py` (545L), `registry.py`, `content.py`, `prompts.py`, `resources.py`.
- **Focus**:
  - Surface major 2.0 capabilities landed in Waves 1–2 (`explain()`, `diff()`, `matching`, `substrate_generator`, `automorphism`, `graph`/DBN, `timescale`, workflow drivers) cleanly in MCP tools/resources using the final `Unit` terminology.
  - Decompose `server.py` into focused internal tool modules while preserving FastMCP schemas and `test_server_hygiene.py` invariants; add MCP tool latency/memory benchmarks.
