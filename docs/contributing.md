# Contributing

PyPhi is developed on [GitHub](https://github.com/wmayner/pyphi). Bug
reports and feature requests go to the
[issue tracker](https://github.com/wmayner/pyphi/issues); questions about
the software or the theory to
[GitHub Discussions](https://github.com/wmayner/pyphi/discussions).

## Set up

Install [uv](https://docs.astral.sh/uv/), fork the project and substitute
your GitHub username. These commands work in PowerShell and Bash.

```bash
git clone https://github.com/YOUR_USERNAME/pyphi.git
cd pyphi
uv sync --locked --all-extras
uv run --no-sync python -c "import pyphi as p; print(p.analyze(p.examples.iit4_2023_fig1a_substrate(), (0,1,1), subset=(0,1)).phi)"
uv run --no-sync pytest pyphi/convert.py -k state2le_index
```

The calculation gives about 0.0405. Each worktree needs its own environment.
Use a full clone with tags for research or packaging. The build derives its
version from Git and a shallow clone may report a misleading version.

The default developer tools include tests, style checks and packaging.
For tests alone use `uv sync --locked --no-default-groups --group test --all-extras`.
Use `uv run --no-sync` after syncing so the selected extras stay installed.
[Just](https://github.com/casey/just) provides shortcuts such as `just test`,
`just docs` and `just bench`.

## Where to work

Start with `pyphi.analyze` in `pyphi/analysis.py`. It builds a `System`
for the requested subset. Use a substrate search to compare candidate
systems or a grain search to compare macro systems. The following checks
isolate individual steps. Run one with `uv run --no-sync pytest` followed
by the path and test name in the last column.

| Step and source under `pyphi/` | Invariant | Focused check |
| --- | --- | --- |
| Formalism in `conf/presets.py` | A result records the effective settings. | `test/test_analysis_settings.py::test_raw_and_registered_calls_record_effective_settings` |
| Candidates in `_substrate_search.py` | Every nonempty subset is eligible in the reachable IIT 4.0 example. | `test/formalism/test_complexes.py::test_possible_complexes` |
| Repertoires in `core/repertoire_algebra.py` | Marginalization agrees with the independent reference. | `test/core/test_repertoire_reference.py::test_reference_matches_hand_computed_swap` |
| Partitions in `formalism/iit4/_partition_scores.py` | Early stopping and label order preserve eligibility. | `test/formalism/test_partition_scores.py::test_eligibility_survives_early_stop_and_relabeling` |
| Distinctions in `models/_composition.py` | Joint reading selection agrees with direct enumeration. | `test/models/test_composition.py::test_matches_direct_enumeration` |
| Relations in `relations.py` | Analytical totals match enumerated faces. | `test/relations/test_generated_relations.py::test_analytical_relations_match_every_face` |
| Results in `analysis.py` | System φₛ and structure Φ remain distinct. | `test/test_analysis.py::test_analysis_inspection_keeps_system_and_structure_phi_distinct` |
| Saving in `serialize/` | Configuration and provenance survive a round trip. | `test/serialize/test_serialize_relations_ces.py::test_ces_preserves_config_and_provenance` |

Read the relevant paper in `papers/` alongside a reproduction in
`test/integration/`. Cite the equation when changing a mathematical rule.

For an optional paper-to-code index, run `uv run --locked --group graph graphify update .`,
then `uv run --no-sync python scripts/graphify_bridge.py inject`. Review
the relationships manually before using `extract` to update the index.
Run `uv run --no-sync python scripts/graphify_bridge.py check` to verify
file paths and symbols. For a method, set `symbol` to `Class.method`
on the endpoint. Source lines are derived from the current Python files.

## Tests

Run `uv run --no-sync pytest` without a path so the default suite includes package
doctests. Use `uv run --no-sync pytest -m slow --slow` for the remaining expensive
checks. Pin φ values to a complete formalism preset, for example
`IIT_3_CONFIG` or `IIT_4_CONFIG` from `test/conftest.py`.

Run `uv run --no-sync pytest -m perf` without coverage to isolate the default
wall-time checks. They also verify the computed results. See
`test/AGENTS.md` for the measurement procedure and the separate
deterministic call-count checks.

Run `just coverage-report` to measure branch coverage and write
`htmlcov/index.html` and `coverage.xml`. Use `just coverage` to open the
HTML report as well. These recipes use a separate Python 3.14 environment
in `.venv-coverage` so the default development interpreter stays in place.
Like the Ubuntu coverage job, they use `sys.monitoring` and exclude
timing checks. To investigate an unexpected hit, repeat the report with
`COVERAGE_CORE=ctrace just coverage-report`.

For a bug fix, reproduce the failure on the old version and keep a fast
regression test in the default suite. The checklist in `test/AGENTS.md`
covers numerical boundaries, equivalent inputs, certificates, optional
dependencies and cost estimates.

To add a reproduction of a published figure, follow the pattern in
`test/integration/test_paper_reproduction.py`: quote the figure and the
paper, pin the formalism the paper used, build the substrate from the
paper's weights, and check that a perturbation of the fixture changes the
value, so the test is not vacuous.

For targeted mutation checks and the rotating package survey, see the
[mutation testing guide](mutation-testing.md).

## Changelog fragments

Every user-facing change adds a file `changelog.d/<name>.<type>.md`, where
`<name>` is an issue number or a short slug and `<type>` is one of
`feature`, `change`, `config`, `optimization`, `fix`, `doc`, `refactor`, or
`misc`. The release process folds the fragments into `CHANGELOG.md`.

## Documentation

The pages under `docs/` are MyST Markdown; pages with `{code-cell}` blocks
execute during the build, and the build treats warnings as errors, so a
claim that stops being true fails the build. The pages under
`docs/getting-started/` and `docs/tutorials/` are paired with notebooks
that a pre-commit hook regenerates; stage the regenerated `.ipynb` with
your change. Build with `just docs` or run

```bash
uv sync --locked --group docs --all-extras
uv run --no-sync sphinx-build -W --keep-going -b html docs docs/_build/html
uv run --no-sync python scripts/check_docs_html.py
```

Open `docs/_build/html/index.html` to review the result. In each indexed
module, public classes and functions in `__all__` need an API entry under
the exported name or the defining name. The HTML check follows local
links, verifies fragment IDs and catches Python references that render
as unlinked code in the guides. Use executable MyST cells for examples.
For ordinary Python blocks in tabs or before-and-after comparisons,
add a test in `test/docs/test_guides.py` that runs the published snippet.
Check links to published pages, including those in notebook Markdown,
with `uv run --no-sync python scripts/check_docs_links.py`.

## Style

Code is formatted and linted with ruff and type-checked with pyright
through the pre-commit hooks (`uv run --no-sync pre-commit run --all-files`). Docstrings
follow the NumPy style. New code carries type hints.

Update the Jupytext, Pyright, Ruff and Towncrier hook revisions in
`.pre-commit-config.yaml` together with the corresponding `uv.lock`
versions. Dependabot groups these tools separately. Run all hooks twice
when changing them. Check the first diff, including paired notebook
metadata, and verify that the second run leaves the files unchanged.

Describe what the code does and why the constraints matter. Ask what fact
a reader needs if they have never seen the pull request. Keep design
history in Git. Preserve citations, reproducible counterexamples,
migration guidance and limits on the evidence.

## Submit a change

Open a pull request to `main` with the behavior, tests and any effect on
scientific results or runtime. Include an independent numerical check
for a new formula or optimization. The same standards apply to changes
written with assistants. CI checks style, supported platforms, dependency
floors, installed packages and focused mutations. Documentation changes
also run the executed site build. See [platforms](platforms.md) for
the scope of each check.
