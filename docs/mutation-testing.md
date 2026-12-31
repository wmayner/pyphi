# Mutation testing

Tests can run every line of a calculation and still miss an error in it.
To check for this, `scripts/mutation.py` introduces a single mutation into a
copy of PyPhi, runs the test suite against it, and checks whether a test fails.

## Planted errors

`test/data/planted-errors.txt` lists planted errors that would produce a wrong
result. Each entry has three lines specifying the defect, the code change, and
the test that must detect it:

```text
φₛ is the larger of φ_c and φ_e.
pyphi/formalism/iit4/_phi_terms.py: np.«minimum → maximum»(values, terms.phi(rows), out=values)
test/integration/test_iit4_reference.py::test_systems[False-AND, OR and XOR-2023]
```

The test must pass on the unmodified code and fail an assertion when the
error is introduced. A crash does not count, because it does not demonstrate
that the test checks the value.

```bash
# Make each error. This takes about two minutes.
just mutation

# Make only the errors in one file.
just mutation pyphi/relations.py
```

The check `mutation` runs this on every pull request to `main` and must
pass. If you modify the code of a planted error, the entry no longer matches,
and a test reports it. Update the entry to express the same error for the new
code. For a new rule, add the error that would be most concerning. Choose a
fast test whose expected value does not come from the code itself, but from a
paper, a calculation by hand, or the independent implementation in
`test/integration/test_iit4_reference.py`. Do not use a test with examples
from Hypothesis, because they can change across Hypothesis versions.

## Random edits

With `--sample`, the script introduces random edits instead. It replaces `<`
with `<=`, `min` with `max`, a condition with `True`, or a number with the
next one, omits an argument or a statement, and so on. For each edit, it runs
up to 150 tests that execute the edited line and lists any edits that none of
them detect.

```bash
# Up to 100 edits in lines that changed since main.
just mutation --sample 100 --since main

# 100 edits in one file, or anywhere in the package. The seed chooses them.
just mutation --sample 100 pyphi/convert.py
just mutation --sample 100 --seed 7
```

First, this runs all tests to record which lines each test covers, which
takes about ten minutes. It reuses that record until a file changes.

Most of the listed edits do not affect correctness. They change the text of a
message, the speed, or a case that cannot occur. Others expose a rule that no
test verifies. Add a test for such a rule, and if an error there could produce
a wrong result, add a planted error as well.

The job `survey` makes up to 200 edits in the lines that a pull request
changes, and 1,000 edits anywhere in the package every week, with a new
seed each time. It flags those that no test detects and never blocks a
pull request.
