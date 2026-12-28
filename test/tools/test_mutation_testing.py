"""Exercise mutation policy and selection without requiring the optional tool."""

import subprocess
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from scripts import mutation
from scripts import mutation_history as history
from scripts import mutation_survey as survey


@pytest.fixture
def gate(tmp_path, monkeypatch):
    review = tmp_path / "review.txt"
    review.write_text("# Equivalent on the domain\na\n-x\n+y\n")
    monkeypatch.setattr(mutation, "REVIEW", review)
    monkeypatch.setattr(mutation, "TARGETS", ("a.*", "b.*"))
    monkeypatch.setattr(mutation, "edit", lambda key, _path: f"{key[0]}\n-x\n+y")

    def check(*rows):
        source = SimpleNamespace(path=Path("example.py"))
        return mutation.check_results([(source, name, code) for name, code in rows])

    return check


def test_gate_compares_edits_even_if_the_survival_count_is_unchanged(gate):
    assert gate(("a.1", 0), ("b.1", 1))
    assert not gate(("a.1", 1), ("b.1", 0))
    assert not gate(("a.1", 0))
    assert not gate(("a.1", 1), ("b.1", 1))
    assert not gate(("a.1", 0), ("a.2", 0), ("b.1", 1))


@pytest.mark.parametrize("code", [None, -24, -9, 2, 3, 4, 5, 33])
def test_incomplete_mutations_are_never_counted_as_kills(gate, code):
    assert not gate(("a.1", 0), ("b.1", code))


def test_changed_lines_use_the_new_side_of_each_hunk():
    diff = """diff --git pyphi/x.py pyphi/x.py
--- pyphi/x.py
+++ pyphi/x.py
@@ -7,2 +7,0 @@ def a():
@@ -15 +13 @@ def b():
@@ -18,0 +17,2 @@ def c():
diff --git pyphi/y.py /dev/null
--- pyphi/y.py
+++ /dev/null
@@ -1 +0,0 @@
diff --git /dev/null pyphi/y/data.yml
+++ pyphi/y/data.yml
@@ -0,0 +1,2 @@
"""
    assert survey.changed_lines(diff) == {Path("pyphi/x.py"): {13, 17, 18}}


def test_batches_cycle_through_every_edit_before_repeating():
    changes = list(range(7))
    batches = [history.sample(changes, "example.py", 3, i) for i in range(3)]
    selected = [edit for batch in batches for edit in batch]
    assert sorted(selected[:7]) == changes
    assert selected[7:] == selected[:2]
    assert history.sample(changes, "example.py", 3, 1) == batches[1]
    assert history.sample(changes, "example.py", 0, 0) == changes


def test_test_selection_prefers_direct_and_diverse_callers():
    one = "test/cache/test_content.py::test_eviction[1]"
    two = "test/cache/test_content.py::test_eviction[2]"
    other = "test/cache/test_content.py::test_reuse"
    incidental = "test/test_other.py::test_analysis"
    contexts = {
        7: [f"{k}|run" for k in (one, two, incidental)],
        8: [f"{other}|run", "test/cache/test_content.py::test_empty|setup", ""],
        9: [f"{one}|run", f"{two}|run"],
    }
    span = SimpleNamespace(start_line=7, end_line=8)
    assert survey.tests_for(Path("pyphi/cache/content.py"), contexts, span)[:2] == [
        other,
        one,
    ]


@pytest.mark.parametrize("first", ["killed", "survived", "baseline-error"])
def test_only_survivors_receive_additional_tests(monkeypatch, first):
    batches = []

    def run(_path, _modified, tests):
        batches.append(tests.copy())
        return (first if len(batches) == 1 else "killed", "")

    monkeypatch.setattr(survey, "evaluate", run)
    tests = list(range(200))
    result = survey.check_edit("example.py", "edited", tests)
    assert result["matching_tests"] == len(tests)
    assert batches[0] == tests[: survey.FIRST_PASS]
    if first == "survived":
        assert len(batches[1]) == survey.ADDITIONAL_TESTS
        assert set(batches[0]).isdisjoint(batches[1])
        assert result["tests"] == batches[0] + batches[1]
        assert result["status"] == "killed"
    else:
        assert len(batches) == 1
        assert result["status"] == first


def test_every_edit_runs_outside_the_checkout_and_after_a_clean_control(
    monkeypatch, tmp_path
):
    path = Path("pyphi/example.py")
    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    for name in ("docs/page.md", "pyphi/__pycache__/example.pyc", path):
        Path(name).parent.mkdir(parents=True, exist_ok=True)
        Path(name).write_text("original")
    Path(".gitignore").write_text("__pycache__")
    observed = []

    def run(root, tests):
        assert tests == ["one"]
        copied = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
        assert copied == {".gitignore", "docs/page.md", "pyphi/example.py"}
        observed.append((root / path).read_text())
        assert path.read_text() == "original"
        return ("survived" if len(observed) == 1 else "killed", "")

    monkeypatch.setattr(survey, "trial", run)
    assert survey.evaluate(path, "edited", [])[0] == "uncovered"
    assert survey.evaluate(path, "edited", ["one"])[0] == "killed"
    assert survey.evaluate(path, "edited", ["one"])[0] == "baseline-error"
    assert observed == ["original", "edited", "original"]


@pytest.mark.parametrize(
    ("code", "evidence", "status"),
    [
        (0, "", "survived"),
        (0, "<skipped/>", "error"),
        (1, "<failure/>", "killed"),
        (1, "<error/>", "fixture-error"),
        (2, "<error/>", "fixture-error"),
        (3, "<failure/>", "error"),
        (4, "", "fixture-error"),
        (5, "", "error"),
    ],
)
def test_trial_requires_a_real_test_outcome(
    monkeypatch, tmp_path, code, evidence, status
):
    def run(*_args, cwd, **_kwargs):
        (cwd / "results.xml").write_text(
            f"<testsuite><testcase>{evidence}</testcase></testsuite>"
        )
        return SimpleNamespace(returncode=code, stdout="")

    monkeypatch.setattr(survey.subprocess, "run", run)
    assert survey.trial(tmp_path, ["one"])[0] == status


def test_focused_gate_has_all_its_modules_and_runs_on_docs_only_prs():
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    modules = {
        path.removesuffix(".py").replace("/", ".")
        for path in config["tool"]["mutmut"]["only_mutate"]
    }
    assert modules == {"pyphi.numerics", *mutation.FUNCTIONS}
    workflow = Path(".github/workflows/mutation.yml").read_text(encoding="utf-8")
    jobs = yaml.load(workflow, Loader=yaml.BaseLoader)
    assert jobs["on"]["pull_request"] == {"branches": ["main"]}
    gate = jobs["jobs"]["mutation"]
    assert "if" not in gate
    assert "continue-on-error" not in gate
    assert any(
        "python -m scripts.mutation" in step.get("run", "") for step in gate["steps"]
    )


def test_scientific_faults_must_apply_exactly_once():
    for fault in mutation.FAULTS.values():
        path = Path("pyphi") / fault.file
        original = path.read_text(encoding="utf-8")
        compile(fault.apply(original), str(path), "exec")
        for stale in ("", original + original):
            with pytest.raises(ValueError, match="distinct edit"):
                fault.apply(stale)


@pytest.mark.parametrize(
    ("status", "message", "detected"),
    [
        ("survived", "", False),
        ("baseline-error", "assert False", False),
        ("fixture-error", "assert False", False),
        ("killed", "IndexError: out of bounds", False),
        ("killed", "assert 3 == 4", True),
        ("killed", "AssertionError: Arrays are not equal", True),
    ],
)
def test_scientific_faults_require_a_failing_assertion(
    monkeypatch, status, message, detected
):
    monkeypatch.setattr(mutation, "evaluate", lambda *_args: (status, message))
    assert mutation.detect(next(iter(mutation.FAULTS.values()))) is detected


def test_rare_branch_enters_first_pass_even_when_both_lines_are_common():
    names = [f"test/t.py::test_{i:03}" for i in range(130)]
    contexts = {7: [n + "|run" for n in names], 8: [n + "|run" for n in names]}
    # Only the last caller can return from the branch at line 7.
    ordinary, rare = (7, 8), (7, -4)

    class Data:
        context = None

        def arcs(self, _filename):
            if self.context is None:
                return [ordinary, rare]
            return [rare] if self.context == names[-1] + "|run" else [ordinary]

        def set_query_context(self, context):
            self.context = context

        def set_query_contexts(self, contexts):
            self.context = contexts

    data = Data()
    select = survey.branch_selector(data, "target.py")
    span = SimpleNamespace(start_line=7, end_line=7)
    ordered = survey.tests_for(Path("target.py"), contexts, span, select)
    assert ordered[:2] == [names[0], names[-1]]
    assert sorted(ordered) == names
    assert data.context is None


def test_edit_ids_survive_line_shifts_and_distinguish_duplicate_expressions():
    def keys(offset):
        def candidate(line):
            return SimpleNamespace(
                source_span=SimpleNamespace(
                    start_line=line, end_line=line, start_column=4, end_column=5
                ),
                original_node=1,
                mutated_node=2,
                contained_by_top_level_function=SimpleNamespace(),
            )

        source = "\n" * offset + "x = 1\nx = 1\n"
        edits = history.index_edits(
            SimpleNamespace(code_for_node=str),
            [candidate(offset + 1), candidate(offset + 2)],
            source,
        )
        return [e.key for e in edits]

    assert len(set(keys(0))) == 2
    assert keys(0) == keys(17)


def test_pilot_history_includes_only_observed_recoveries():
    pilot = history.seed()
    rows = [row for entries in pilot["files"].values() for row in entries.values()]
    killed = [row for row in rows if row["status"] == "killed"]
    assert 0 < len(killed) < len(rows)
    assert history.productivity(pilot) == Counter(row["operator"] for row in killed)


def test_adaptive_sample_preserves_rotation_and_revisits_old_gaps():
    path = Path("pyphi/core/x.py")
    assert history.budget(path, 0) == 0
    assert history.budget(path, 1024) == 5
    assert history.budget(Path("pyphi/x.py"), 1024) == 3
    assert history.budget(path, 10**6) == 16
    batch = -sum(path.as_posix().encode()) % 8
    edits = [history.Edit(None, str(i), "Call", "test") for i in range(1024)]
    rotating = history.sample(edits, path, 4, batch)
    older, productive = [e for e in edits if e not in rotating][:2]
    edits[int(productive.key)] = productive = productive._replace(operator="LessThan")
    prior = {older.key: {"status": "survived", "recovered": False, "last": 1}}
    chosen = history.choose(edits, path, None, batch, prior, {"LessThan": 1})
    assert chosen == [*rotating, older, productive]
    assert history.choose(edits, path, 1, batch, prior, {}) == history.sample(
        edits, path, 1, batch
    )


def test_survey_tracks_regressions_without_promoting_an_incomplete_run(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(survey, "OUTPUT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    path = tmp_path / "history.json"

    def record(status):
        row = {
            "id": "key",
            "operator": "Add",
            "function": "f",
            "line": 7,
            "status": status,
            "tests": [],
        }
        results = [{"file": "example.py", "eligible": 1, "results": [row]}]
        survey.report(results, 0, history.read(path))
        return row["previous"]

    assert record("killed") is None
    assert record("survived") == "killed"
    assert "Previously killed, now survived" in capsys.readouterr().out
    intact = path.read_bytes()
    with pytest.raises(SystemExit, match="Incomplete survey"):
        record("error")
    assert path.read_bytes() == intact
    assert record("fixture-error") == "survived"
    assert record("timeout") == "survived"
    assert record("killed") == "survived"
    assert record("killed") == "killed"
    expected = history.productivity(history.seed())
    expected["Add"] += 1
    assert history.productivity(history.read(path)) == expected


def test_mutation_runs_use_deterministic_hypothesis_inputs():
    from hypothesis import settings

    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert settings.get_profile("ci").derandomize
    for args in (config["tool"]["mutmut"]["pytest_add_cli_args"], survey.PYTEST):
        assert "--hypothesis-profile=ci" in args
        assert not any(arg.startswith("--hypothesis-seed") for arg in args)
