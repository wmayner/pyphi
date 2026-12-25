# Contributing

PyPhi is developed on [GitHub](https://github.com/wmayner/pyphi). Bug
reports and feature requests go to the
[issue tracker](https://github.com/wmayner/pyphi/issues); questions about
the software or the theory to
[GitHub Discussions](https://github.com/wmayner/pyphi/discussions).

## Set up

Fork the project, clone your fork, and install the runtime extras and the
development tooling with [uv](https://github.com/astral-sh/uv):

```bash
git clone https://github.com/YOUR_USERNAME/pyphi.git
cd pyphi
uv sync --all-extras --group dev
```

The common tasks are recipes in the `justfile` (install
[just](https://github.com/casey/just)): `just test` runs the test suite,
`just docs` builds this site, and `just bench` runs the benchmarks. Run any
Python command through `uv run`.

## Tests

Run `uv run pytest` without a path so the default suite includes package
doctests. Use `uv run pytest -m slow --slow` for the remaining expensive
checks. Pin φ values to a complete formalism preset, for example
`IIT_3_CONFIG` or `IIT_4_CONFIG` from `test/conftest.py`.

Run `uv run pytest -m perf` without coverage to isolate the default
wall-time checks. They also verify the computed results. See
`test/CLAUDE.md` for the measurement procedure and the separate
deterministic call-count checks.

Run `just coverage-report` to measure branch coverage and write
`htmlcov/index.html` and `coverage.xml`. Use `just coverage` to open the
HTML report as well. These recipes use a separate Python 3.14 environment
in `.venv-coverage` so the default development interpreter stays in place.
Like the Ubuntu coverage job, they use `sys.monitoring` and exclude
timing checks. To investigate an unexpected hit, repeat the report with
`COVERAGE_CORE=ctrace just coverage-report`.

For a bug fix, reproduce the failure on the old version and keep a fast
regression test in the default suite. The checklist in `test/CLAUDE.md`
covers numerical boundaries, equivalent inputs, certificates, optional
dependencies and cost estimates.

To add a reproduction of a published figure, follow the pattern in
`test/integration/test_paper_reproduction.py`: quote the figure and the
paper, pin the formalism the paper used, build the substrate from the
paper's weights, and check that a perturbation of the fixture changes the
value, so the test is not vacuous.

### Mutation testing

Run `just mutation` on Linux or macOS. It uses a separate Python 3.13
environment and [mutmut](https://mutmut.readthedocs.io/) to change one
expression at a time in a copy of the source. A mutation is *killed* when
a test fails. A *survivor* can reveal an assertion that needs strengthening.
For example, a test well inside the tolerance can pass even if the code
uses the wrong base to calculate decimal precision.

The campaign covers `pyphi.numerics` and eight IIT 4.0 partition kernels
listed in `scripts/mutation.py`. The tests selected in `[tool.mutmut]`
include two golden cases and a Hypothesis comparison against exhaustive
subset minima. The mutation run fixes the seed for repeatability. The
nightly property suite continues to draw fresh inputs.

CI runs this check weekly, on relevant pull requests and on manual dispatch.
Use the final summary for the selected functions. The progress counter
includes other functions in the same files. Missing targets, untested
changes, timeouts and test runner errors fail the check.

To investigate a survivor, replace `NAME` with its identifier from the log.

```bash
UV_PROJECT_ENVIRONMENT=.venv-mutation uv run --locked --python 3.13 --group mutation mutmut show NAME
```

If the edit changes behavior on valid inputs, add a regression or
strengthen a property in the selected tests. If it preserves behavior,
explain why in `test/data/mutation-equivalents.txt` alongside the function
and exact edited lines. Review removed entries too. An unchanged count
can hide a different survivor. When extending the campaign, update the
targets, test selection and workflow paths together.

### Finding gaps across the package

`just mutation-survey` samples one edit in every Python file under
`pyphi/` where mutmut can generate one. The weekly run rotates through
the candidates in each file. Pull requests sample up to five edits per
file that touch changed lines. A file with no eligible edit contributes
zero. The survey reports leads for review. The focused check above
enforces the reviewed outcomes.

```bash
# Exercise a different sample of edits across the package.
just mutation-survey --batch 1

# Sample expressions changed since a local base commit.
just mutation-survey --base main --per-file 5

# Investigate one file. Set --per-file 0 to run every candidate in it.
just mutation-survey pyphi/convert.py --per-file 10
```

The survey first runs the default tests except timing checks in a
separate Python 3.14 environment. It uses coverage.py's C tracer to
record which tests reach each line. For another batch on the same
unchanged checkout, add `--contexts mutants/survey/.coverage`. Recollect
after changing tests, dependencies or source. Use `--workers` to limit
parallelism.

For each sampled edit, the survey starts with up to eight tests that ran
the affected lines. It favors tests of the same component and different
test functions. If the edit survives, it tries up to 96 additional tests
that reached those lines. Each batch runs on clean and edited code in
separate Python processes in a temporary copy. Open
`mutants/survey/results.json` or the CI artifact to see each diff, the
selected tests, the number of matching tests and the outcome.

- **Killed** means a test failed on the edit after passing on clean code.
- **Survived** means the selected tests passed. Check for a missing
  assertion, an equivalent edit or a stronger test outside the sample.
- **Uncovered** means no test body was recorded for the expression.
  Import-time and fixture-only execution can produce this result.
- **Fixture error** means the edit disrupted setup or teardown before a
  test established a failure. These cases need separate review.

Clean-run failures, timeouts and runner errors fail the survey. Use
survivors to guide new tests. The sample cannot establish a package-wide
mutation score.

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
your change. Build locally with `just docs` and open
`docs/_build/html/index.html`.

## Style

Code is formatted and linted with ruff and type-checked with pyright
through the pre-commit hooks (`pre-commit run --all-files`). Docstrings
follow the NumPy style. New code carries type hints.
