# Working on PyPhi

PyPhi implements Integrated Information Theory. Prioritize mathematical
correctness, then performance, then simplicity. Read the relevant tests,
source and paper in `papers/` before changing a numerical rule. Raise
unresolved theory questions with the IIT authors. Preserve evidence of ties
and distinguish a deterministic representative from an intrinsic choice.

## Getting started

- Use Python 3.13+ with `uv sync --locked --all-extras`. Use `uv run` for
  Python commands and `uv pip` for pip operations. After sync,
  `uv run --no-sync` keeps that environment intact.
- See [Contributing](docs/contributing.md) for a small calculation,
  architecture, testing, optional paper index and pull requests.
- Read [package guidance](pyphi/AGENTS.md) for docstrings,
  [configuration guidance](pyphi/conf/AGENTS.md) for settings and
  [testing guidance](test/AGENTS.md) for scientific checks. Read the
  latter before changing caches, hashes or full-state sweeps.
- Use the starting branch for routine work. Confirm significant worktrees
  with the user and create them under `.claude/worktrees/`.
  Keep an independent environment per checkout.

## Verification

- Reproduce a suspected change in behavior before updating a baseline.
  Test optimized paths against small independent examples. Pin φ assertions
  with a complete formalism preset. Check precision boundaries, ties and
  label order. Document any limits on the evidence.
- Run `uv run --no-sync pytest` without a path to include package doctests.
  Run `uv run --no-sync pytest -m slow --slow` separately. Inspect the
  summary and exit status of each process. Redirect long runs to a file.
- Run the executed, warning-as-error documentation build for changed
  examples or docstrings. See [the build commands](docs/contributing.md#documentation).
  Check Markdown and paired notebooks together.
- Keep the [mutation checks](docs/mutation-testing.md) and performance
  measurements relevant to the change. Use `just` shortcuts if available.

## Changes

- Describe the public behavior, mathematical reason or invariant in
  comments, docstrings and tests. Keep process history in Git.
- Add a [changelog fragment](changelog.d/README.md) for user-facing
  changes. Check whether a new feature also belongs in `pyphi/mcp/`.
- Write concise commits explaining the change and its purpose.
  Get explicit approval before committing a design or plan, including
  substantive revisions. Never run unsafe Ruff fixes without permission.
- Use [the release guide](RELEASING.md) for packaging. A pushed version
  tag starts the production release workflow. Require explicit authorization
  before tagging or publishing.

<!-- pyphi:begin — managed by `pyphi-mcp install`; edits inside are overwritten -->
## PyPhi

φₛ and Φ are different quantities under IIT 4.0. `analyze(...).phi` is φₛ,
system integrated information — whether the system exists as one whole.
`.big_phi` is Φ, structure integrated information — the sum of φ over the
Φ-structure's distinctions and relations.

States are little-endian: the first unit is the least-significant bit.

Analyses are superexponential in substrate size. `pyphi.estimate_analysis`
takes a few seconds to count the work, without computing any φ; call it before
any run over more than a handful of units.

These three are the ones that go wrong unaided; the rest of the reference is
`get_iit_reference("theory")` and `("equations")` where the MCP server is
connected, or
`python -c "from pyphi.mcp import content; print(content.load('gotchas'))"`
otherwise.

Where the server is connected, use its tools for exploration and for
interpreting results: they refuse runs too large to finish and keep φₛ and Φ
distinct. The server holds results only in memory, so anything that has to be
reproducible belongs in a script — where these same facts still apply.
<!-- pyphi:end -->
