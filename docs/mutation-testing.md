# Mutation testing

Tests can run every line of a calculation and still miss an error in it.
To check for this, `scripts/mutation.py` changes one thing in a copy of
PyPhi, runs tests there, and sees whether one fails.

## Planted errors

`test/data/planted-errors.txt` is a list of errors that would give a wrong
result. Each has three lines, which say what is wrong, what to change in
the code, and which test has to notice it:

```text
φₛ is the larger of φ_c and φ_e.
pyphi/formalism/iit4/_phi_terms.py: np.«minimum → maximum»(values, terms.phi(rows), out=values)
test/integration/test_iit4_reference.py::test_systems[False-AND, OR and XOR-2023]
```

The test has to pass on the unchanged code and to fail an assertion with
the error. A crash doesn't count, because it doesn't show that the test
checks the value.

```bash
# Make each error. This takes about two minutes.
just mutation

# Make only the errors in one file.
just mutation pyphi/relations.py
```

The check `mutation` does this on every pull request to main and has to
pass. If you change the code of a planted error, the list no longer fits,
and a test says so. Write the same error down for the new code. For a new
rule, add the mistake that you'd be most worried about. Choose a quick
test whose expected value doesn't come from the code itself, but from a
paper, a calculation by hand or the independent implementation in
`test/integration/test_iit4_reference.py`. Don't use a test with examples
from Hypothesis, because they change with its version.

## Random edits

With `--sample`, the script makes random edits instead. It replaces `<` by
`<=`, `min` by `max`, a condition by `True` or a number by the next one,
leaves out an argument or a statement, and so on. For each edit it runs up
to 150 tests that need the edited line, and it lists the edits that none
of them notices.

```bash
# Up to 100 edits in lines that changed since main.
just mutation --sample 100 --since main

# 100 edits in one file, or anywhere in the package. The seed chooses them.
just mutation --sample 100 pyphi/convert.py
just mutation --sample 100 --seed 7
```

First, this runs all tests to record which lines each of them needs, which
takes about ten minutes. It uses the record again until a file changes.

Most of the listed edits do no harm. They change the text of a message, the
speed, or a case that can't occur. Others show a rule that no test checks.
Add a test for it, and if a wrong result could follow, a planted error too.

The job `survey` makes up to 200 edits in the lines that a pull request
changes, and 1,000 edits anywhere in the package every week, with a new
seed each time. It marks those that no test notices and never blocks a
pull request.
