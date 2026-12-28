"""Survey mutmut edits with pytest's per-test branch coverage.

Run from the repository root with 'just mutation-survey'. This samples the
package for gaps. The focused check in mutation.py enforces reviewed outcomes.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import as_completed
from difflib import unified_diff
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from scripts import mutation_history

OUTPUT = Path("mutants/survey")
FIRST_PASS = 8
ADDITIONAL_TESTS = 96
TIME_LIMIT = 300  # In seconds. The slowest groups of tests need about 90.
PYTEST = [sys.executable, "-B", "-m", "pytest", "--hypothesis-profile=ci", "--tb=short"]
HUNK = re.compile(r"^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@")


def changed_lines(diff: str) -> dict[Path, set[int]]:
    """Read new-side line numbers from zero-context, prefix-free Git output."""
    selected = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            path = None
        elif line.startswith("+++ pyphi/") and line.endswith(".py"):
            path = Path(line[4:])
        elif path and (match := HUNK.match(line)):
            start = int(match[1])
            count = int(match[2] or 1)
            if count:
                selected.setdefault(path, set()).update(range(start, start + count))
    return selected


def scope(files, base):
    package = sorted(Path("pyphi").rglob("*.py"))
    if base:
        diff = subprocess.check_output(
            [
                "git",
                "diff",
                "--no-ext-diff",
                "--no-color",
                "--no-prefix",
                "-U0",
                "--end-of-options",
                base,
                "--",
                "pyphi",
            ],
            text=True,
        )
        selected = changed_lines(diff)
    else:
        selected = dict.fromkeys(files or package)
    if set(selected) - set(package):
        raise ValueError("Select Python files under pyphi/")
    return selected


def collect(workers: int) -> Path:
    """Measure contexts separately from the sys.monitoring branch coverage job."""
    config = OUTPUT / "coverage.ini"
    config.write_text("[run]\nsource = pyphi\nbranch = True\n", encoding="utf-8")
    path = (OUTPUT / ".coverage").resolve()
    command = [
        *PYTEST,
        "-n",
        str(workers),
        "--dist=loadfile",
        "--cov",
        "--cov-context=test",
        "--cov-report=",
        f"--cov-config={config}",
        "-q",
    ]
    subprocess.run(
        command,
        env={**os.environ, "COVERAGE_CORE": "ctrace", "COVERAGE_FILE": str(path)},
        check=True,
    )
    return path


def branch_selector(data, filename):
    """Prioritize witnesses for each observed exit from a changed condition.

    Line hits alone cannot distinguish taking an edge from reaching its
    destination via a different path. Query exact per-test arcs lazily, once
    per caller in this file. Negative destinations are function exits.
    """
    arcs = set(data.arcs(filename) or ())
    exits = Counter(start for start, _ in arcs)
    branches = {(a, b) for a, b in arcs if a > 0 and exits[a] > 1}

    @cache
    def taken(node):
        data.set_query_context(node + "|run")
        try:
            return branches.intersection(data.arcs(filename) or ())
        finally:
            data.set_query_contexts(None)

    def select(ordered, span):
        pending = {
            edge for edge in branches if span.start_line <= edge[0] <= span.end_line
        }
        witnesses = []
        for node in ordered:
            if not pending:
                break
            if pending.intersection(taken(node)):
                witnesses.append(node)
                pending.difference_update(taken(node))
        return list(dict.fromkeys([*witnesses, *ordered]))

    return select


def tests_for(path, contexts, span, select=None):
    """Prefer distinct branch outcomes, then focused and diverse callers."""
    hits = {
        ctx.removesuffix("|run")
        for line in range(span.start_line, span.end_line + 1)
        for ctx in contexts.get(line, ())
        if ctx.startswith(("test/", "pyphi/")) and ctx.endswith("|run")
    }
    breadth = Counter(
        ctx.removesuffix("|run")
        for entries in contexts.values()
        for ctx in entries
        if ctx.endswith("|run")
    )
    # Shared code such as cache finalizers can run incidentally in thousands
    # of tests. Prefer the component's own tests over incidental callers.
    component = set(re.findall("[a-z0-9]+", path.with_suffix("").as_posix()))
    component -= {"pyphi", "init"}

    def priority(name):
        words = set(re.findall("[a-z0-9]+", name.partition("::")[0]))
        return -len(component & words), breadth[name], name

    ordered = sorted(hits, key=priority)
    chosen = {}
    for node in ordered:
        chosen.setdefault(node.partition("[")[0], node)
    diverse = list(dict.fromkeys([*chosen.values(), *ordered]))
    return select(diverse, span) if select else diverse


def trial(root: Path, tests: list[str]) -> tuple[str, str]:
    """Require pytest evidence. Setup errors and timeouts never count as kills."""
    report = root / "results.xml"
    report.unlink(missing_ok=True)
    command = [
        *PYTEST,
        "-o",
        "addopts=",
        "-q",
        "--maxfail=2",
        "--doctest-modules",
        "--junitxml=results.xml",
        *tests,
    ]
    try:
        run = subprocess.run(
            command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=TIME_LIMIT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", f"Exceeded {TIME_LIMIT} seconds"
    if report.exists():
        suite = ElementTree.parse(report)
        failure = suite.find(".//failure")
        error = suite.find(".//error")
        if run.returncode == 1 and failure is not None:
            return "killed", failure.get("message", "")[:300]
        if run.returncode == 1 and error is not None:
            return "fixture-error", error.get("message", "")[:300]
        if (
            run.returncode == 0
            and error is None
            and any(case.find("skipped") is None for case in suite.iter("testcase"))
        ):
            return "survived", ""
    if run.returncode in (2, 4):  # Pytest couldn't load the tests.
        return "fixture-error", run.stdout[-300:]
    return "error", run.stdout[-1500:]


def project_files():
    """List the files of the project. Some tests read its documentation or workflows."""
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    names = subprocess.check_output(command, text=True).split("\0")
    return [n for n in names if Path(n).is_file() and not n.startswith("papers/")]


def evaluate(path, modified, tests):
    """Check the same tests on clean and edited code in fresh interpreters."""
    if not tests:
        return "uncovered", ""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Imports must resolve to this copy, without a stale bytecode cache.
        for name in project_files():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(name, root / name)
        status, detail = trial(root, tests)
        if status != "survived":
            return "baseline-error", detail
        (root / path).write_text(modified, encoding="utf-8")
        return trial(root, tests)


def check_edit(path, modified, tests):
    """Give survivors a wider, disjoint set of callers with its own control."""
    selected = tests[:FIRST_PASS]
    status, detail = evaluate(path, modified, selected)
    if status == "survived" and len(tests) > FIRST_PASS:
        additional = tests[FIRST_PASS : FIRST_PASS + ADDITIONAL_TESTS]
        status, detail = evaluate(path, modified, additional)
        selected += additional
    return {
        "status": status,
        "tests": selected,
        "matching_tests": len(tests),
        "detail": detail,
    }


def affected_lines(candidate):
    span = candidate.removed_span or candidate.source_span
    return range(span.start_line, span.end_line + 1)


def survey(path, lines, coverage_file, size, batch, previous, productive):
    """Use the same pinned mutmut operators as the gate, including uncovered code."""
    from coverage import CoverageData
    from mutmut.mutation.file_mutation import create_mutations

    source = path.read_text(encoding="utf-8")
    module, candidates, _, _ = create_mutations(str(path), source)
    edits = mutation_history.index_edits(module, candidates, source)
    if lines is not None:
        edits = [
            edit for edit in edits if not lines.isdisjoint(affected_lines(edit.mutation))
        ]
    if not edits:
        return {"file": path.as_posix(), "eligible": 0, "results": []}
    data = CoverageData(basename=str(coverage_file))
    data.read()
    filename = str(path.resolve())
    contexts = data.contexts_by_lineno(filename)
    select = branch_selector(data, filename)
    results = []
    for edit in mutation_history.choose(edits, path, size, batch, previous, productive):
        candidate = edit.mutation
        span = candidate.removed_span or candidate.source_span
        tests = tests_for(path, contexts, span, select)
        modified = module.deep_replace(
            candidate.original_node, candidate.mutated_node
        ).code
        diff = list(
            unified_diff(source.splitlines(), modified.splitlines(), n=1, lineterm="")
        )
        if not diff:
            raise ValueError(f"No edit generated for {path}:{span.start_line}")
        results.append(
            {
                "id": edit.key,
                "operator": edit.operator,
                "function": edit.function,
                "line": span.start_line,
                "diff": "\n".join(diff[2:]),
                **check_edit(path, modified, tests),
            }
        )
    return {"file": path.as_posix(), "eligible": len(edits), "results": results}


def report(results, batch, history):
    totals = Counter(row["status"] for module in results for row in module["results"])
    incomplete = {"baseline-error", "error"} & set(totals)
    if totals and not incomplete:
        mutation_history.update(history, results, OUTPUT / "history.json")
    eligible = sum(m["eligible"] for m in results)
    summary = (
        f"Surveyed {totals.total()} of {eligible} candidate edits across "
        f"{len(results)} files in batch {batch}.\n\n"
    )
    expanded = [
        row
        for module in results
        for row in module["results"]
        if len(row["tests"]) > FIRST_PASS
    ]
    summary += "\n".join(f"- {key} — {n}" for key, n in sorted(totals.items()))
    if expanded:
        caught = sum(row["status"] == "killed" for row in expanded)
        summary += f"\n\nThe second pass caught {caught} of {len(expanded)} edits."
    transitions = Counter()
    for module in results:
        for row in module["results"]:
            before = row.get("previous")
            after = row["status"]
            if before and before != after:
                transitions[before, after] += 1
                if before == "killed":
                    summary += (
                        f"\n\n**Previously killed, now {after}** "
                        f"`{module['file']}:{row['line']}` ({row['id']})"
                    )
    for (before, after), count in sorted(transitions.items()):
        summary += f"\n\n{count} changed from {before} to {after}."
    print(summary)
    (OUTPUT / "results.json").write_text(
        json.dumps({"batch": batch, "totals": totals, "files": results}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(path).open("a", encoding="utf-8") as stream:
            print(summary, file=stream)
            print("\nSee the survey artifact for diffs and test IDs.", file=stream)
    if incomplete:
        sys.exit("Incomplete survey. See mutants/survey/results.json.")


def main():
    from coverage import CoverageData

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument(
        "--base", help="Only edits touching lines changed since this commit"
    )
    parser.add_argument(
        "--workers", type=int, default=min(os.process_cpu_count() or 1, 4)
    )
    parser.add_argument(
        "--per-file",
        type=int,
        help="Override risk weighting with a fixed sample, 0 for all edits",
    )
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument(
        "--contexts", type=Path, help="Reuse coverage from this checkout"
    )
    args = parser.parse_args()
    if (
        (args.per_file is not None and args.per_file < 0)
        or args.batch < 0
        or args.workers < 1
    ):
        parser.error("Invalid batch, worker or sample size")
    if args.base and args.files:
        parser.error("Choose either files or --base")
    selected = scope(args.files, args.base)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    history = mutation_history.read(OUTPUT / "history.json")
    productive = mutation_history.productivity(history)
    if not selected:
        report([], args.batch, history)
        return
    coverage_file = args.contexts or collect(args.workers)
    data = CoverageData(basename=str(coverage_file))
    data.read()
    measured = data.measured_files()
    if not data.has_arcs() or not any(
        c.endswith("|run") for c in data.measured_contexts()
    ):
        parser.error("Expected branch coverage with per-test contexts")
    if any(str(p.resolve()) not in measured for p in selected):
        parser.error("Coverage must include the selected files in this checkout")
    if any(p.stat().st_mtime > coverage_file.stat().st_mtime for p in selected):
        parser.error("Source files changed. Recollect coverage before running.")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(
                survey,
                p,
                lines,
                coverage_file,
                args.per_file,
                args.batch,
                history["files"].get(p.as_posix(), {}),
                productive,
            )
            for p, lines in selected.items()
        ]
        for job in as_completed(jobs):
            outcome = job.result()
            print(
                outcome["file"],
                Counter(r["status"] for r in outcome["results"]),
                flush=True,
            )
            results.append(outcome)
    results.sort(key=lambda module: module["file"])
    report(results, args.batch, history)


if __name__ == "__main__":
    main()
