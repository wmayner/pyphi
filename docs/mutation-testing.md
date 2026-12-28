# Mutation testing

Run `just mutation` on Linux or macOS. It uses a separate Python 3.13
environment and [mutmut](https://mutmut.readthedocs.io/) to change one
expression at a time in a copy of the source. A mutation is *killed* when
a test fails. A *survivor* can reveal an assertion that needs strengthening.
For example, a test well inside the tolerance can pass even if the code
uses the wrong base to calculate decimal precision.

The required `mutation` check runs on every pull request to main, weekly
and on manual dispatch. It exercises every generated edit in
`pyphi.numerics` and the functions listed in `scripts/mutation.py`. These
cover partition search, tie resolution, repertoire operations, relation
strength and numerical certificates. The selected tests include two
golden cases, an exhaustive subset oracle and independent examples at
the limits of binary64 arithmetic. Both mutation checks use the deterministic
Hypothesis `ci` profile so the original and mutated programs see the
same generated examples. The nightly property suite draws fresh inputs.

Use the final summary for the selected functions. The progress counter
includes other functions in the same files. Missing targets, untested
edits, timeouts and runner errors fail the check.

The second part of the check tests specific scientific errors, such as
reversing unit order, using the larger density in a relation, or pruning
a possible runner-up. Each entry in `FAULTS` pairs a unique source
replacement with one pytest case. That case must pass on clean code and
fail an assertion on the altered code. A crash, stale replacement or
skipped test fails the check. When adding a case, use a small example
whose expected value can be established independently.

To investigate a survivor, replace `NAME` with its identifier from the log.

```bash
UV_PROJECT_ENVIRONMENT=.venv-mutation \
  uv run --locked --python 3.13 --group mutation mutmut show NAME
```

If the edit changes behavior on valid inputs, add a regression or
strengthen a property in the selected tests. If it preserves behavior,
explain why in `test/data/mutation-equivalents.txt` alongside the function
and exact edited lines. Review removed entries too. An unchanged count
can hide a different survivor. When extending the campaign, keep the
targets, `only_mutate` files and test selection in sync.

## Finding gaps across the package

`just mutation-survey` samples every Python file under `pyphi/` with
eligible edits. This broader survey is advisory. Pull requests sample
up to five edits per file that touch changed lines.

The weekly survey starts with one edit per file and adds one per 512
candidates, or per 256 in the scientific modules listed in
`scripts/mutation_history.py`, up to 16. At least two thirds of these
slots rotate through a stable permutation. The rest favor unseen edits,
especially operators whose survivors were caught in a later run. Each
file gets one additional replay every fourth batch when prior results
are available. Replays alternate between earlier gaps and other kills.

```bash
# Exercise a different sample of edits across the package.
just mutation-survey --batch 1

# Reproduce the original uniform sample on unchanged sources.
just mutation-survey --batch 0 --per-file 1

# Sample expressions changed since a local base commit.
just mutation-survey --base main --per-file 5

# Investigate one file. Set --per-file 0 to run every candidate in it.
just mutation-survey pyphi/convert.py --per-file 10
```

The survey first runs the default tests in a separate Python 3.14
environment. It uses coverage.py's C tracer to record which branches
each test takes. For another batch on the same
unchanged checkout, add `--contexts mutants/survey/.coverage`. Recollect
after changing tests, dependencies or source. Use `--workers` to limit
parallelism.

For each sampled edit, the survey starts with up to eight tests that ran
the affected lines. It first picks witnesses for distinct observed
exits from a condition, including early returns. It favors tests of the
same component and different test functions. If the edit survives, it
tries up to 96 additional tests that reached those lines. Each batch
runs on clean and edited code in separate Python processes in a temporary
copy. Open `mutants/survey/results.json` or the CI artifact to see each
diff, selected tests, number of matching tests and outcome.

- **Killed** means a test failed on the edit after passing on clean code.
- **Survived** means the selected tests passed. Check for a missing
  assertion, an equivalent edit or a stronger test outside the sample.
- **Uncovered** means no test body was recorded for the expression.
  Import-time and fixture-only execution can produce this result.
- **Fixture error** means the edit disrupted an import, setup or teardown
  before a test established a failure. These cases need separate review.
- **Timeout** means the tests passed on clean code but took too long with
  the edit, for example because of an endless loop.

Clean-run failures and runner errors fail the survey and leave the
previous history intact. A completed survey updates
`mutants/survey/history.json`. Each edit is identified within its file by
the function, source, replacement, columns and occurrence. Moving the
code down a few lines preserves the ID. A rename or rewrite can create
a new ID. The summary flags previously killed edits that now survive or
lack evidence. Check the selected callers before concluding that a test
has regressed.

CI restores the latest history from a full survey on main. Only scheduled
and manual runs on main publish the next history artifact. With no local
history or after the artifact expires in 90 days, the survey starts from
`test/data/mutation-survey.csv`. This has edits that survived once, whether
the tests caught them when they were tried again, and a review of each.
These observations guide sampling and never exempt an edit from testing. The
sample cannot establish a package-wide mutation score.
