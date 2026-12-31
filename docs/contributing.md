# Contributing

PyPhi is developed on [GitHub](https://github.com/wmayner/pyphi). Bug
reports and feature requests go to the
[issue tracker](https://github.com/wmayner/pyphi/issues); questions about
the software or the theory to
[GitHub Discussions](https://github.com/wmayner/pyphi/discussions).

## Set up

Install [uv](https://docs.astral.sh/uv/), fork the project, and substitute
your GitHub username. These commands work in PowerShell and Bash.

```bash
git clone https://github.com/YOUR_USERNAME/pyphi.git
cd pyphi
uv sync --locked --all-extras
uv run --no-sync python -c "import pyphi; print(pyphi.examples.iit4_2023_fig1a_system().sia().phi)"
uv run --no-sync pytest pyphi/convert.py -k state2le_index
```

The calculation yields about 0.134. Each worktree needs its own environment.
Use a full clone with tags for research or packaging. The build derives its
version from Git, so a shallow clone may report a misleading version.

The default developer tools include tests, style checks, and packaging.
For tests alone, use `uv sync --locked --no-default-groups --group test --all-extras`.
Use `uv run --no-sync` after syncing so the selected extras stay installed.
[Just](https://github.com/casey/just) provides shortcuts such as `just test`,
`just docs`, and `just bench`.

## Where to work

Start with `pyphi.analyze` in `pyphi/analysis.py`. It builds a `System`
from the requested units and computes $\varphi_s$, the distinctions, and the
relations in turn. [Algorithms](theory/algorithms.md) explains the methods.
For each step, this list gives its source under `pyphi/`, a property that must
hold, and a quick test of it. Run the test with `uv run --no-sync pytest`
followed by its path and name.

Version of IIT, `conf/presets.py`
: A result records the settings used to compute it.\
  `test/test_analysis_settings.py::test_raw_and_registered_calls_record_effective_settings`

Candidate systems, `_substrate_search.py`
: Every nonempty set of units is a candidate.\
  `test/formalism/test_complexes.py::test_possible_complexes`

Repertoires, `core/repertoire_algebra.py`
: They agree with an independent calculation.\
  `test/integration/test_iit4_reference.py::test_severed_connections`

Partitions of a system, `formalism/iit4/_system_mip.py`
: Stopping early or relabeling the units does not change which partitions qualify.\
  `test/formalism/test_minimum_partitions.py::test_eligibility_survives_early_stop_and_relabeling`

Distinctions, `models/_composition.py`
: The selected combination of tied distinctions matches the result of direct enumeration.\
  `test/models/test_composition.py::test_matches_direct_enumeration`

Relations, `relations.py`
: Totals from the analytical formulas agree with summing over all relations individually.\
  `test/relations/test_generated_relations.py::test_analytical_relations_match_every_face`

Results, `analysis.py`
: $\varphi_s$ and $\Phi$ stay separate.\
  `test/test_analysis.py::test_analysis_inspection_keeps_system_and_structure_phi_distinct`

Saving, `serialize/`
: A loaded result matches the saved one, preserving all ties and settings.\
  `test/serialize/test_round_trips.py::test_computed_results_are_the_same_after_loading`

Before you change a mathematical rule, read the paper in `papers/` and the
tests in `test/integration/` that reproduce its values. Cite the equation in
the code. `test/reference/iit4.py` computes each equation of IIT 4.0 by plain
enumeration in exact arithmetic, and `test/integration/test_iit4_reference.py`
compares PyPhi with it on small networks.

## Tests

Run `uv run --no-sync pytest` without a path so the default suite includes package
doctests. Add `-n 4` to run the tests in four processes. Use
`uv run --no-sync pytest -m slow --slow` for the remaining expensive checks. Pin φ
values to a complete formalism preset, for example `IIT_3_CONFIG` or `IIT_4_CONFIG`
from `test/conftest.py`.

The tests do not compare runtimes; the nightly benchmarks in `benchmarks/` do.
`test/integration/test_perf_counters.py` counts the internal calls made by
selected analyses and fails if those counts increase.

Run `just coverage-report` to measure branch coverage and write
`htmlcov/index.html` and `coverage.xml`. Use `just coverage` to open the
HTML report as well. These recipes use a separate Python 3.14 environment
in `.venv-coverage` so the default development interpreter stays in place.
Like the Ubuntu coverage job, they use `sys.monitoring`. To investigate an
unexpected hit, repeat the report with `COVERAGE_CORE=ctrace just coverage-report`.

For a bug fix, reproduce the failure on the old version and keep a fast
regression test in the default suite. The checklist in `test/AGENTS.md`
covers numerical boundaries, equivalent inputs, certificates, optional
dependencies, and cost estimates.

To add a reproduction of a published figure, follow the pattern in
`test/integration/test_paper_reproduction.py`: quote the figure and the
paper, pin the formalism the paper used, build the substrate from the
paper's weights, and check that a perturbation of the fixture changes the
value, so the test is not vacuous.

To check that the tests detect errors in the code, see
[mutation testing](mutation-testing.md).

## Changelog fragments

Every user-facing change adds a file `changelog.d/<name>.<type>.md`, where
`<name>` is an issue number or a short slug and `<type>` is one of
`feature`, `change`, `config`, `optimization`, `fix`, `doc`, `refactor`, or
`misc`. The release process folds the fragments into `CHANGELOG.md`.

## Documentation

The pages under `docs/` are MyST Markdown; pages with `{code-cell}` blocks
execute during the build, and the build treats warnings as errors, so a
claim that no longer holds fails the build. The pages under
`docs/getting-started/` and `docs/tutorials/` are paired with notebooks
that a pre-commit hook regenerates; stage the regenerated `.ipynb` with
your change. Build with `just docs` or run

```bash
uv sync --locked --group docs --all-extras
uv run --no-sync sphinx-build -W --keep-going -b html docs docs/_build/html
uv run --no-sync python scripts/check_docs_html.py
```

Open `docs/_build/html/index.html` to review the result. The last command
follows local links and flags references to Python names that do not resolve.
`uv run --no-sync python scripts/check_docs_links.py` checks external links.

Each section of the site has its own purpose:

| Section | What belongs there |
| --- | --- |
| Tutorials | A question, an example that answers it, and an explanation along the way |
| How-to guides | One task and the shortest way to do it |
| Theory | What PyPhi computes and why, with the equation numbers of the papers |
| Reference | Facts to look up, generated from the code where possible |
| Migration | What changed since PyPhi 1.x |

- The list of all arguments of a function belongs in its docstring, not in a
  guide. The API pages are generated from the docstrings. Only a new module needs an
  entry in `docs/reference/api.md`, or in `docs/_ext/api_reference.py` if it is
  internal.
- `docs/reference/configuration.md` and `docs/reference/examples.md` are populated
  from the docstrings in `pyphi/conf/` and `pyphi/examples.py`. Edit those
  docstrings.
- Write examples as `{code-cell}` blocks, so that the build runs them. If that
  is not possible, for example inside a dropdown, add a test to
  `test/docs/test_guides.py` that runs the published code.
- Keep lines of code to 80 characters. Longer lines do not fit in the column.
- Use the terms of the [glossary](reference/glossary.md), and write the states of a
  unit as ON and OFF, as the papers do.
- Provide alt text for every figure. In a code cell, specify it in the
  metadata under `mystnb`, `image`, `alt`.

## Style

Code is formatted and linted with Ruff through the pre-commit hooks and
type-checked with Pyright. Docstrings follow the NumPy style. New code carries
type hints. To run the same checks as CI:

```bash
uv run --no-sync pre-commit run --all-files
uv run --no-sync pyright
```

Update the Jupytext and Ruff hook revisions in
`.pre-commit-config.yaml` together with the corresponding `uv.lock`
versions. Dependabot groups these tools separately. Run all hooks twice
when changing them. Check the first diff, including paired notebook
metadata, and verify that the second run leaves the files unchanged.

Describe what the code does and why the constraints matter. Ask what fact
a reader needs if they have never seen the pull request. Keep design
history in Git. Preserve citations, reproducible counterexamples,
migration guidance, and limits on the evidence.

## Submit a change

Open a pull request to `main` with the behavior, tests, and any effect on
scientific results or runtime. Include an independent numerical check
for a new formula or optimization. The same standards apply to changes
written with assistants. CI checks style, supported platforms, dependency
floors, installed packages, and whether the tests detect planted errors.
Documentation changes also run the executed site build. See
[platforms](platforms.md) for the scope of each check.
