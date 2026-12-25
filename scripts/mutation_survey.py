"""Survey mutmut edits with pytest's per-test line coverage.

Run from the repository root with 'just mutation-survey'. This samples the
package for gaps. The focused check in mutation.py enforces reviewed outcomes.
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from difflib import unified_diff
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

OUTPUT = Path("mutants/survey")
FIRST_PASS = 8
ADDITIONAL_TESTS = 96
PYTEST = [sys.executable, "-B", "-m", "pytest", "--hypothesis-seed=175", "--tb=short"]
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
    config.write_text("[run]\nsource = pyphi\nbranch = False\n", encoding="utf-8")
    path = (OUTPUT / ".coverage").resolve()
    command = [
        *PYTEST,
        "-m",
        "not perf",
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


def tests_for(path, contexts, span):
    """Prefer focused callers and include different test functions first."""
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
    return list(dict.fromkeys([*chosen.values(), *ordered]))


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
            timeout=90,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "timeout", "Exceeded 90 seconds"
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
    return "error", run.stdout[-1500:]


def evaluate(path, modified, tests):
    """Check the same tests on clean and edited code in fresh interpreters."""
    if not tests:
        return "uncovered", ""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Imports must resolve to this copy, without a stale bytecode cache.
        for name in ("pyphi", "test", "scripts"):
            shutil.copytree(
                name, root / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
        for name in (
            ".gitignore",
            "conftest.py",
            "pyphi_config.yml",
            "pyphi_config_3.0.yml",
            "pyproject.toml",
        ):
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


def sample(candidates, path, size, batch):
    """Cycle through a fixed permutation, visiting each edit before repeating."""
    if not size or len(candidates) <= size:
        return candidates
    shuffled = list(candidates)
    random.Random(str(path)).shuffle(shuffled)
    start = batch * size % len(shuffled)
    return (shuffled + shuffled)[start : start + size]


def survey(path, lines, coverage_file, size, batch):
    """Use the same pinned mutmut operators as the gate, including uncovered code."""
    from coverage import CoverageData
    from mutmut.mutation.file_mutation import create_mutations

    source = path.read_text(encoding="utf-8")
    module, candidates, _, _ = create_mutations(str(path), source)
    if lines is not None:
        candidates = [
            c
            for c in candidates
            if not lines.isdisjoint(
                range(c.source_span.start_line, c.source_span.end_line + 1)
            )
        ]
    data = CoverageData(basename=str(coverage_file))
    data.read()
    contexts = data.contexts_by_lineno(str(path.resolve()))
    results = []
    for candidate in sample(candidates, path, size, batch):
        span = candidate.source_span
        tests = tests_for(path, contexts, span)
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
                "line": span.start_line,
                "diff": "\n".join(diff[2:]),
                **check_edit(path, modified, tests),
            }
        )
    return {"file": str(path), "eligible": len(candidates), "results": results}


def report(results, batch):
    totals = Counter(row["status"] for module in results for row in module["results"])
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
    if set(totals) - {"killed", "survived", "uncovered", "fixture-error"}:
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
        "--per-file", type=int, default=1, help="0 for every eligible edit"
    )
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument(
        "--contexts", type=Path, help="Reuse coverage from this checkout"
    )
    args = parser.parse_args()
    if args.per_file < 0 or args.batch < 0 or args.workers < 1:
        parser.error("Invalid batch, worker or sample size")
    if args.base and args.files:
        parser.error("Choose either files or --base")
    selected = scope(args.files, args.base)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    if not selected:
        report([], args.batch)
        return
    coverage_file = args.contexts or collect(args.workers)
    data = CoverageData(basename=str(coverage_file))
    data.read()
    measured = data.measured_files()
    if not any(c.endswith("|run") for c in data.measured_contexts()):
        parser.error("Expected coverage with per-test contexts")
    if any(str(p.resolve()) not in measured for p in selected):
        parser.error("Coverage must include the selected files in this checkout")
    if any(p.stat().st_mtime > coverage_file.stat().st_mtime for p in selected):
        parser.error("Source files changed. Recollect coverage before running.")
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(survey, p, lines, coverage_file, args.per_file, args.batch)
            for p, lines in selected.items()
        ]
        for job in jobs:
            outcome = job.result()
            print(
                outcome["file"],
                Counter(r["status"] for r in outcome["results"]),
                flush=True,
            )
            results.append(outcome)
    report(results, args.batch)


if __name__ == "__main__":
    main()
