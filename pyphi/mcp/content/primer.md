# PyPhi MCP server — primer

This server computes Integrated Information Theory (IIT) quantities with PyPhi
and helps explain them. The gotchas — the mistakes that produce wrong results —
follow this primer, already loaded. For anything beyond them, read
`get_iit_reference("theory")` and `get_iit_reference("equations")` before
interpreting results; the same documents are also available as
`pyphi://theory/*` resources. For what the theory says beyond interpreting a
result, prefer the IIT Expert connector (`mcp.learniit.org`) where it is
connected: it serves IIT's primary literature, with a locator for every claim.

## What IIT computes

Given a **substrate** (a set of interacting units, defined by a transition
probability matrix) and a **state** of that substrate, IIT answers two
questions:

1. **Does a set of units exist as one integrated whole, and how much?** This is
   the **system integrated information**, written φₛ ("small phi, system").
   The sets of units that exist are the **complexes**, found by recursive
   exclusion: accept the candidate with the highest φₛ, exclude every candidate
   that overlaps it, and repeat on the rest.
2. **What structure does it specify?** Unfolding the complex gives its
   **Φ-structure**: the **distinctions** its subsets specify and the
   **relations** among them. The total is the **structure integrated
   information**, Φ ("big phi").

φₛ and Φ are different quantities — do not conflate them. See the theory
reference.

## The tools

- `list_examples()` / `load_example(name)` — the standard networks from the IIT
  literature. Start here. `load_example` also returns the state the example
  is defined in, where it has one.
- `build_substrate(tpm, cm?, unit_labels?, alphabet?)` — build a substrate from
  a dense transition probability matrix.
- `build_sparse_substrate(factors, parents, unit_labels?, alphabet?)` — build a
  sparse factored substrate directly (reaches 64–200+ units without a 2^N TPM).
- `generate_substrate(unit_functions, weights, unit_labels?, params?)` — build
  a substrate from named built-in mechanisms (`"ising"`, `"sigmoid"`, `"xor"`,
  `"majority"`, `"naka_rushton"`, …) and a weight matrix.
- `describe_substrate(handle)` — inspect a substrate: units, connectivity, its
  TPM as state-by-unit rows (up to 256 states), and the PyPhi version serving
  it.
- `analyze(handle, state, subset?, formalism?, compute?, scope?, congruent?,
  mip_search?, detail?, confirm_large?, parallel?, workers?)` — the workhorse. Returns a
  readable card, scalar values, and a `result_ref`. `subset` names the
  candidate system (indices or labels); the rest of the substrate is
  background. `scope` restricts candidate mechanisms/purviews (e.g.
  `{"mechanisms": {"max_order": 2}}`), `congruent=false` (with
  `compute="distinctions"`) skips system-level specified-state search past
  the treewidth ceiling, `mip_search="UPPER_BOUND"` opts into heuristic
  upper-bound MIP search on large IIT 4.0 systems (its `partition_score`
  bounds the minimum pre-cap score at the reported specified state), and
  `parallel=true` runs that call on multiple cores; see
  `get_iit_reference("parallelization")` and `get_iit_reference("performance")`.
- `estimate_cost(handle, subset?, compute?, formalism?, scope?, mip_search?, congruent?)` —
  count the work an `analyze` call would do, without computing any φ. `analyze`
  refuses a run whose count is too large unless you pass `confirm_large=true`.
  The same confirmation covers a large fallback to partition enumeration
  if dynamic programming cannot settle the result.
- `configure_parallel(enable?, levels?, workers?, reset?)` — read or
  persistently set the server's parallelization configuration.
- `inspect(result_ref, path?)` — with no path, the result's summary and the
  paths that can be inspected; with a path, that part of the result.
- `explain(result_ref, path?)` — structured explanation of why a result came
  out as it did (winning partition, runner-up and gap, binding direction,
  intrinsic-information requirement binding, ties, null reasons).
- `diff_results(ref_a, ref_b, path?)` — structured delta between two stored
  results (Δφₛ, ΔΦ, genuine MIP change, gained/lost/changed distinctions and
  relations, and config differences), registered as a `result_ref` that can be
  inspected or plotted with `plot(ref, kind="diff")`.
- `list_results()` / `forget(refs?, all_results?)` — what the server holds, and
  dropping it. The server keeps its most recently used results and substrates
  and drops the oldest; asking for a dropped handle gives the call that
  recreates it, and repeating a call returns the handle it gave before.
- `plot(target, kind)` — render PyPhi's built-in visualizations (requires the
  `visualize` extra in the server environment). Choose `kind="ces"` the Φ-structure,
  `"repertoires"` the cause/effect repertoires, `"sweep"` a collected campaign
  sweep, `"diff"` a `diff_results` delta, `"connectivity"` the causal graph,
  `"tpm"` the transition probability matrix. Each figure is written to a
  temporary file that is removed when the server exits. For a particular view of the
  Φ-structure, an analytically-computed structure, or plotting one you built
  yourself, read `get_iit_reference("visualization")`.
- `prepare_campaign`, `prepare_ces_campaign`, `campaign_status`,
  `campaign_errors`, `campaign_metrics`, `collect_campaign` — split a sweep,
  or one large cause-effect structure, into checkpointed tasks for local,
  HTCondor/CHTC, Slurm, or Dask execution, written to a directory you name;
  see `get_iit_reference("campaigns")`.
- `get_iit_reference(topic)` — the grounded theory reference. Porting code
  written against an older PyPhi? Read `get_iit_reference("migration")` first:
  2.0 renamed the core objects and has no compatibility shims.

These tools cover the common path. For anything beyond them — sweeps over many
systems, macro (coarse-graining), matching, Bayesian TPM/Φ estimation,
parameter landscapes, optimization, actual causation, symmetries, relation
queries, saving and loading results — read `get_iit_reference("workflows")` and
drive PyPhi through its Python API. Consult the documentation
(`get_iit_reference("documentation")` lists its machine-readable entry points:
`llms.txt`, per-page markdown sources, and the API inventory at
https://pyphi.readthedocs.io/en/latest/), or the installed package's own
docstrings (`help(pyphi.analyze)`, `dir(pyphi)`), rather than guessing method
names.

When you run PyPhi in a shell rather than through these tools, use the project's
virtual environment — `uv run python` if it is a uv project, otherwise the
environment's own `python` — never the bare system `python`. Running PyPhi in a
shell does not exempt you from this reference: the gotchas below govern a
result however it was computed, and for anything they do not cover, read
`get_iit_reference("theory")` rather than answering from memory. IIT's
quantities are easy to name plausibly and get wrong, and a wrong claim written
into a project's notes or scripts propagates into every later answer.

## Configuring and running PyPhi

- **Configuration** is one object, `pyphi.config`, in three layers: `formalism`
  (what is computed), `infrastructure` (parallelism, caching, progress), and
  `numerics` (precision). Read `get_iit_reference("configuration")` before
  changing options in a script.
- **To use multiple cores**, setting `pyphi.config.parallel = True` enables the
  five recommended parallel levels and batch workflows uniformly (workers
  automatically disable nested parallelism); read
  `get_iit_reference("parallelization")` for per-level thresholds and the
  tools' `parallel` controls.
- **Expensive runs can hang the machine, and PyPhi has no built-in
  checkpointing** — a run that hangs or is killed loses everything in progress.
  On one core, exact IIT 4.0 system φₛ is practical to ~18 units and an exact
  full cause–effect structure to ~7–9 units depending on connectivity (~10–12
  units under IIT 3.0); past those ceilings, opt into `mip_search="UPPER_BOUND"`
  and `CESScope`. Before starting any analysis large
  enough to plausibly thrash, consider enabling the opt-in disk result cache
  (`pyphi.config.disk_cache_results = True`) so completed results survive, and
  for a sweep over many systems save progress as it goes so a restart resumes
  instead of recomputing (but confirm with the user first, in case they don't
  want persistent consumption of disk space). See
  `get_iit_reference("performance")`.

## Prompts

- `explain_result` — narrate an analysis result in plain language.
- `build_system_walkthrough` — turn a description of some units into a valid
  transition probability matrix.
- `migrate_code` — rewrite pre-2.0 PyPhi code for 2.0.
- `campaign_walkthrough` — plan and run a sharded computation campaign.
