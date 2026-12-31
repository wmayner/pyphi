"""Make small changes to PyPhi and see whether a test notices.

Without options, this plants each error of ``test/data/planted-errors.txt`` and runs the
test that has to notice it. With ``--sample N``, it makes N random edits and lists those
that no test notices. See ``docs/mutation-testing.md``.
"""

import argparse
import ast
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from collections import defaultdict
from collections.abc import Collection
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import accumulate
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

PLANTED = Path("test/data/planted-errors.txt")
RECORD = Path(".tests-by-line")
TESTS_PER_EDIT = 150
TIME_LIMIT = 300  # For the tests of one edit, in seconds.
PYTEST = [sys.executable, "-m", "pytest", "--hypothesis-profile=ci", "--color=no", "-q"]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")


def project_files() -> list[Path]:
    """List the files of the project that Git doesn't ignore, without the papers."""
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    paths = [Path(name) for name in listed.split("\0") if not name.startswith("papers/")]
    return [path for path in paths if path.is_file()]


class Edit(NamedTuple):
    """Replace the bytes from ``start`` to ``end`` of a file by ``text``."""

    path: Path
    start: int
    end: int
    text: str

    @property
    def lines(self) -> range:
        """The numbers of the lines that change."""
        source = self.path.read_bytes()
        first = source.count(b"\n", 0, self.start) + 1
        return range(first, first + source.count(b"\n", self.start, self.end) + 1)

    def __str__(self) -> str:
        """Return the edit as it is written in the list of planted errors."""
        source = self.path.read_bytes()
        before = source[: self.start].rpartition(b"\n")[2].decode().lstrip()
        old = re.sub(r"\s*\n\s*", " ", source[self.start : self.end].decode())
        after = source[self.end :].partition(b"\n")[0].decode().rstrip()
        return f"{self.path.as_posix()}: {before}«{old} → {self.text}»{after}"

    @classmethod
    def parse(cls, line: str) -> "Edit":
        """Read an edit from the list of planted errors."""
        name, _, code = line.partition(": ")
        before, old, new, after = re.split("«| → |»", code)
        head, *tail = Path(name).read_bytes().split((before + old + after).encode())
        if len(tail) != 1:
            raise ValueError(f"This is in the code {len(tail)} times, not once: {line}")
        start = len(head + before.encode())
        return cls(Path(name), start, start + len(old.encode()), new)


def planted_errors() -> list[tuple[str, Edit, str]]:
    """Read what is wrong, the edit, and the test that has to notice it."""
    blocks = PLANTED.read_text("utf-8").strip().split("\n\n")
    rows = [block.split("\n") for block in blocks if not block.startswith("#")]
    return [(what, Edit.parse(edit), test) for what, edit, test in rows]


# ---- Random edits ----

OPERATORS = {
    "<": "<=", "<=": "<", ">": ">=", ">=": ">", "==": "!=", "!=": "==",
    "is": "is not", "is not": "is", "in": "not in", "not in": "in",
    "+": "-", "-": "+", "*": "/", "/": "*", "//": "/", "%": "//", "**": "*",
    "&": "|", "|": "&", "^": "|", "<<": ">>", ">>": "<<", "and": "or", "or": "and",
}  # fmt: skip
NAMES = {
    "min": "max", "minimum": "maximum", "argmin": "argmax", "any": "all",
    "CAUSE": "EFFECT", "floor": "ceil", "union": "intersection",
}  # fmt: skip
NAMES |= {after: before for before, after in NAMES.items()}


def changes(node: ast.AST, source: bytes, span) -> Iterator[tuple[int, int, str]]:
    """Yield the start and end of what to replace in a part of the code, and by what."""
    match node:
        case ast.If(test=ast.Name("TYPE_CHECKING")):
            return
        case (
            ast.BinOp(left=left, right=right)
            | ast.Compare(left=left, comparators=[right])
            | ast.BoolOp(values=[left, right, *_])
        ):
            start, stop = span(left)[1], span(right)[0]
            between = source[start:stop].decode()
            sign = re.search(r"is not|not in|\b(is|in|and|or)\b|[^\s\w()#\\]+", between)
            if sign and sign[0] in OPERATORS:
                yield start + sign.start(), start + sign.end(), OPERATORS[sign[0]]
        case ast.UnaryOp(op=ast.Not() | ast.USub(), operand=operand):
            yield span(node)[0], span(operand)[0], ""
        case ast.If(test=test) | ast.IfExp(test=test):
            yield *span(test), "True"
            yield *span(test), "False"
        case ast.comprehension(ifs=[test, *_]):
            yield *span(test), "True"
        case ast.Constant(value=bool(value)):
            yield *span(node), str(not value)
        case ast.Constant(value=int(value) | float(value)):
            yield *span(node), str(value + 1)
        case ast.Call(keywords=keywords):
            for keyword in keywords:
                start, stop = span(keyword)
                if keyword.arg:
                    yield start, re.compile(rb"\s*,?").match(source, stop).end(), ""
        case ast.Name(id=name) | ast.Attribute(attr=name) if name in NAMES:
            yield span(node)[1] - len(name), span(node)[1], NAMES[name]
        case ast.Assign(value=value) | ast.AnnAssign(value=ast.expr() as value):
            yield *span(value), "None"
        case ast.Expr(value=ast.Call()):
            yield *span(node), "pass"


def random_edits(path: Path) -> list[Edit]:
    """List the edits of a file. Each changes one expression or statement."""
    source = path.read_bytes()
    starts = [0, *accumulate(map(len, source.splitlines(keepends=True)))]
    found = []

    def span(node):
        return (
            starts[node.lineno - 1] + node.col_offset,
            starts[node.end_lineno - 1] + node.end_col_offset,
        )

    def visit(node):
        if isinstance(node, ast.Raise | ast.Assert):
            return  # No result can change.
        for start, stop, text in changes(node, source, span):
            if source[start:stop] != text.encode():
                found.append(Edit(path, start, stop, text))
        types = getattr(node, "annotation", None), getattr(node, "returns", None)
        for child in ast.iter_child_nodes(node):
            if child not in types:
                visit(child)

    visit(ast.parse(source))
    return found


def changed_lines(commit: str) -> dict[Path, set[int]]:
    """Return the lines of each file of the package that a commit doesn't have."""
    changed = defaultdict(set)
    diff = git("diff", "--unified=0", "--no-ext-diff", "--dst-prefix=", commit, "pyphi")
    for line in diff.splitlines():
        if line.startswith("+++ "):
            lines = changed[Path(line[4:])]
        elif hunk := re.match(r"@@ .* \+(\d+)(?:,(\d+))? @@", line):
            lines.update(range(int(hunk[1]), int(hunk[1]) + int(hunk[2] or 1)))
    return changed


# ---- Tests ----


def record_tests(workers: int) -> None:
    """Run all tests and record which lines each of them runs, unless this is known."""
    newest = max(path.stat().st_mtime for path in project_files())
    if RECORD.exists() and RECORD.stat().st_mtime > newest:
        return
    new = RECORD.with_suffix(".new").resolve()
    env = {**os.environ, "COVERAGE_FILE": str(new), "COVERAGE_CORE": "ctrace"}
    options = ["--cov=pyphi", "--cov-context=test", "--cov-report="]
    # The project's settings also record branches, which takes far too long to read.
    settings = f"--cov-config={os.devnull}"
    subprocess.run([*PYTEST, f"-n{workers}", *options, settings], env=env, check=True)
    new.replace(RECORD)


@lru_cache(maxsize=8)  # They can take 30 MB for each file.
def recorded_tests(path: Path) -> tuple[dict, dict, Counter[str]]:
    """Return the tests that run each line of a file, the tests that need a fixture
    that runs it, and how many lines each test runs.
    """
    from coverage import CoverageData  # Only random edits need this package.

    data = CoverageData(str(RECORD))
    data.read()
    # A context is the name of a test and "run", "setup" or "teardown". What one test
    # sets up can be there for every test in its file.
    in_file = defaultdict(set)
    for context in data.measured_contexts():
        test = context.rpartition("|")[0]
        in_file[test.partition("::")[0]].add(test)
    running, prepared = {}, {}
    for line, contexts in data.contexts_by_lineno(str(path.resolve())).items():
        running[line] = {name[:-4] for name in contexts if name.endswith("|run")}
        files = {name.partition("::")[0] for name in contexts if name.endswith("|setup")}
        prepared[line] = set().union(*(in_file[file] for file in files))
    return running, prepared, Counter(chain.from_iterable(running.values()))


def choose_tests(edit: Edit) -> list[str]:
    """Choose tests for an edit, the most promising ones first.

    These are tests that run the edited lines, then tests that need a fixture that does,
    or if there are none, tests that run any line of the file. Those whose file has a
    similar name come first, and then those that run the fewest lines. They take turns
    with the first cases of all the tests, because a parametrized test can have hundreds
    of cases.
    """
    running, prepared, count = recorded_tests(edit.path)
    own = set().union(*(running.get(line, ()) for line in edit.lines))
    others = set().union(*(prepared.get(line, ()) for line in edit.lines))

    def words(name):
        return set(re.findall(r"[a-z0-9]+", name)) - {"pyphi", "test", "py"}

    def rank(test):
        shared = words(edit.path.as_posix()) & words(test.partition("::")[0])
        return test not in own, -len(shared), count[test], test

    ordered = sorted(own | others or count, key=rank)
    first = {test.partition("[")[0]: test for test in reversed(ordered)}
    cases = sorted(ordered, key=lambda test: first[test.partition("[")[0]] != test)
    both = chain.from_iterable(zip(cases, ordered, strict=True))
    return list(dict.fromkeys(both))[:TESTS_PER_EDIT]


def failure(tests: Collection[str], edit: Edit | None = None) -> str:
    """Run tests in a copy of the project, with an edit, until one fails.

    Return its name and the reason, or an empty text if all of them pass.
    """
    if not tests:
        return ""
    with TemporaryDirectory() as folder:
        for path in project_files():
            copy = folder / path
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, copy)
        if edit:
            source = edit.path.read_bytes()
            edited = source[: edit.start] + edit.text.encode() + source[edit.end :]
            (folder / edit.path).write_bytes(edited)
        try:
            result = subprocess.run(
                [*PYTEST, "-x", "-rfE", *tests],
                cwd=folder,
                env={**os.environ, "PYTHONPATH": folder, "COLUMNS": "500"},
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=TIME_LIMIT if edit else None,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"no result after {TIME_LIMIT} seconds"
    if result.returncode == 0:
        return ""
    found = re.search(r"^(?:FAILED|ERROR) (.+)", result.stdout, re.MULTILINE)
    return found[1] if found else (result.stdout + result.stderr)[-2000:] or "no output"


# ---- The two checks ----


def check_planted(pool: ThreadPoolExecutor, files: list[Path]) -> bool:
    """Plant each error, and return whether its test notices every one."""
    errors = [error for error in planted_errors() if error[1].path in files]
    # The tests have to pass without the errors.
    unedited = pool.submit(failure, sorted({test for _, _, test in errors}))
    reasons = pool.map(lambda error: failure([error[2]], error[1]), errors)
    missed = 0
    for (what, _, test), reason in zip(errors, reasons, strict=True):
        # A crash wouldn't show that the test checks the value.
        if not re.search(r" - (assert|AssertionError|Failed)", reason):
            missed += 1
            print(f"Not noticed: {what}\n  {test}: {reason or 'passes'}", flush=True)
    print(f"{len(errors) - missed} of {len(errors)} planted errors were noticed.")
    if unedited.result():
        print(f"Fails without any error: {unedited.result()}")
    return not missed and not unedited.result()


def check_sample(pool: ThreadPoolExecutor, sample: list[Edit]) -> bool:
    """Make each edit, list those that no test notices, and return if this worked."""

    def attempt(edit):
        tests = choose_tests(edit)
        reason = failure(tests, edit)
        return reason, {test for test in tests if reason.startswith(test)}

    unnoticed = 0
    noticed_by = set()
    for edit, (reason, tests) in zip(sample, pool.map(attempt, sample), strict=True):
        noticed_by |= tests
        if not reason:
            unnoticed += 1
            place = f"file={edit.path.as_posix()},line={edit.lines[0]}"
            mark = f"::warning {place}::" if "GITHUB_ACTIONS" in os.environ else ""
            print(f"{mark}{edit}", flush=True)
    print(f"{unnoticed} of {len(sample)} edits were not noticed.")
    unedited = failure(sorted(noticed_by))
    if unedited:
        print(f"The result is not valid, because a test fails without edits: {unedited}")
    return not unedited


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, metavar="N", help="make N random edits")
    parser.add_argument("--seed", type=int, default=0, help="which random edits to make")
    parser.add_argument("--since", metavar="COMMIT", help="edit only changed lines")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("files", nargs="*", type=Path, help="edit only these files")
    args = parser.parse_args()
    files = args.files or sorted(Path("pyphi").rglob("*.py"))
    with ThreadPoolExecutor(args.workers) as pool:
        if args.sample is None:
            sys.exit(not check_planted(pool, files))
        found = [edit for path in files for edit in random_edits(path)]
        if args.since:
            changed = changed_lines(args.since)
            found = [edit for edit in found if changed[edit.path] & {*edit.lines}]
        sample = random.Random(args.seed).sample(found, min(args.sample, len(found)))
        print(f"{len(sample)} of {len(found)} possible edits, with seed {args.seed}:")
        if sample:
            record_tests(args.workers)
        sys.exit(not check_sample(pool, sorted(sample)))


if __name__ == "__main__":
    main()
