"""Exercise mutation policy and selection without requiring the optional tool."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import mutation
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
    batches = [survey.sample(changes, "example.py", 3, i) for i in range(3)]
    selected = [edit for batch in batches for edit in batch]
    assert sorted(selected[:7]) == changes
    assert selected[7:] == selected[:2]
    assert survey.sample(changes, "example.py", 3, 1) == batches[1]
    assert survey.sample(changes, "example.py", 0, 0) == changes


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
    for name in ("pyphi", "test", "scripts"):
        Path(name).mkdir()
    for name in (
        ".gitignore",
        "conftest.py",
        "pyphi_config.yml",
        "pyphi_config_3.0.yml",
        "pyproject.toml",
    ):
        Path(name).touch()
    path.write_text("original")
    observed = []

    def run(root, tests):
        assert tests == ["one"]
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
        (3, "<failure/>", "error"),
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
