"""Check the parts of ``scripts/mutation.py`` that could fail without anybody noticing."""

from pathlib import Path

import pytest

from scripts import mutation

ROOT = Path(__file__).resolve().parents[2]

CODE = """\
def f(x: int | None, *, strict=False) -> int | None:
    if not x or strict:
        return min(x, key=g, default=3)
    y = -x + 1.5
    h(y)
    raise ValueError(2)
"""
EDITS = """\
def f(x: int | None, *, strict=«False → True») -> int | None:
if «not x or strict → True»:
if «not x or strict → False»:
if not x «or → and» strict:
if «not  → »x or strict:
return «min → max»(x, key=g, default=3)
return min(x, «key=g, → » default=3)
return min(x, key=g, «default=3 → »)
return min(x, key=g, default=«3 → 4»)
y = «-x + 1.5 → None»
y = -x «+ → -» 1.5
y = «- → »x + 1.5
y = -x + «1.5 → 2.5»
«h(y) → pass»
"""


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
def test_random_edits_change_one_expression_or_statement(tmp_path, line_end):
    path = tmp_path / "code.py"
    path.write_text(CODE, encoding="utf-8", newline=line_end)
    edits = mutation.random_edits(path)
    assert {str(edit) for edit in edits} == {
        f"{path.as_posix()}: {line}" for line in EDITS.splitlines()
    }
    assert [mutation.Edit.parse(str(edit)) for edit in edits] == edits


def test_only_lines_on_the_new_side_of_a_diff_have_changed(monkeypatch):
    diff = """\
--- a/pyphi/x.py
+++ pyphi/x.py
@@ -3,2 +3 @@ def f():
@@ -9,0 +9,2 @@
@@ -20,2 +21,0 @@
--- a/pyphi/gone.py
+++ /dev/null
@@ -1,4 +0,0 @@
"""
    monkeypatch.setattr(mutation, "git", lambda *_: diff)
    changed = mutation.changed_lines("main")
    assert changed == {Path("pyphi/x.py"): {3, 9, 10}, Path("/dev/null"): set()}


def test_each_planted_error_fits_the_code_and_names_a_test(monkeypatch):
    monkeypatch.chdir(ROOT)
    for _, _, test in mutation.planted_errors():  # An error that doesn't fit raises.
        file, *_, name = test.partition("[")[0].split("::")
        assert f"def {name}(" in Path(file).read_text("utf-8"), test


@pytest.mark.parametrize("times", [0, 2])
def test_a_planted_error_has_to_fit_the_code_once(tmp_path, times):
    path = tmp_path / "code.py"
    path.write_text("a = b + c\n" * times, encoding="utf-8")
    with pytest.raises(ValueError, match=f"{times} times"):
        mutation.Edit.parse(f"{path.as_posix()}: b «+ → -» c")
