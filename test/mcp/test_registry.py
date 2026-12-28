"""The bounded registries behind the server's handles."""

import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from pyphi.mcp import registry
from pyphi.mcp.registry import EVICTED
from pyphi.mcp.registry import Registry
from pyphi.mcp.registry import UnknownHandle


def _registry(limit=3):
    return Registry(
        prefix="res",
        noun="result",
        argument="result_ref",
        hint="Run analyze first.",
        recover="Recompute it with",
        limit=limit,
        variable="PYPHI_MCP_MAX_RESULTS",
    )


def test_handles_are_numbered_and_never_reused():
    held = _registry(limit=2)
    assert [held.add(i, f"call({i})") for i in range(3)] == ["res1", "res2", "res3"]
    held.drop("res3")
    assert held.add("again", "call()") == "res4"


def test_the_least_recently_used_entry_is_dropped_first():
    held = _registry(limit=3)
    for i in range(3):
        held.add(i, f"call({i})")
    held.entry("res1")  # use the oldest, so res2 is now the least recent
    held.add(3, "call(3)")
    assert held.handles() == ["res4", "res1", "res3"]
    assert "res2" not in held
    assert len(held) == 3


def test_the_registry_never_grows_past_its_limit():
    held = _registry(limit=5)
    for i in range(200):
        held.add(i, f"call({i})")
    assert len(held) == 5
    assert held.handles() == ["res200", "res199", "res198", "res197", "res196"]


def test_identical_work_is_found_and_finding_counts_as_use():
    held = _registry(limit=2)
    first = held.add("a", "call(a)", key=("a",))
    held.add("b", "call(b)", key=("b",))
    assert held.find(("a",)) == first
    held.add("c", "call(c)", key=("c",))  # drops b, the least recent
    assert held.find(("b",)) is None
    assert held.find(("a",)) == first
    assert held.find(("never",)) is None


def test_a_dropped_entry_is_no_longer_found_by_its_key():
    held = _registry()
    handle = held.add("a", "call(a)", key="k")
    assert held.drop(handle) is True
    assert held.find("k") is None
    assert held.drop(handle) is False


def test_pinned_entries_and_the_new_entry_are_never_dropped():
    held = _registry(limit=1)
    first = held.add("a", "call(a)")
    second = held.add("b", "call(b)", pinned={first})
    # Nothing can go: the only other entry is pinned.
    assert held.handles() == [second, first]
    third = held.add("c", "call(c)", pinned={first})
    assert held.handles() == [third, first]
    assert second not in held


def test_an_evicted_handle_says_how_to_recompute_it():
    held = _registry(limit=1)
    held.add("a", "analyze(handle='sub1', state=[1, 0, 0])")
    held.add("b", "analyze(handle='sub1', state=[0, 0, 0])")
    with pytest.raises(UnknownHandle) as excinfo:
        held.entry("res1")
    message = str(excinfo.value)
    assert message == (
        "The result res1 is no longer held: the server keeps the 1 most "
        "recently used results (set PYPHI_MCP_MAX_RESULTS to change that) "
        "and dropped this one to make room. Recompute it with "
        "analyze(handle='sub1', state=[1, 0, 0])."
    )


def test_a_forgotten_handle_says_so():
    held = _registry()
    held.add("a", "analyze(handle='sub1', state=[1, 0, 0])")
    held.drop("res1")
    with pytest.raises(UnknownHandle) as excinfo:
        held.entry("res1")
    assert str(excinfo.value) == (
        "The result res1 was dropped with forget. Recompute it with "
        "analyze(handle='sub1', state=[1, 0, 0])."
    )


def test_a_handle_that_never_existed_lists_only_the_most_recent():
    held = _registry(limit=50)
    with pytest.raises(UnknownHandle) as excinfo:
        held.entry("res9")
    assert str(excinfo.value) == (
        "Unknown result_ref 'res9'. Run analyze first. No results are held."
    )
    for i in range(3):
        held.add(i, f"call({i})")
    with pytest.raises(UnknownHandle, match=r"Held: res3, res2, res1\.$"):
        held.entry("nope")
    for i in range(38):
        held.add(i, f"call({i})")
    with pytest.raises(UnknownHandle) as excinfo:
        held.entry("nope")
    message = str(excinfo.value)
    assert "of the 41 held: res41, res40, res39, res38, res37 (" in message
    assert "res36" not in message
    # The message does not grow with the session.
    assert len(message) < 200


def test_unknown_handle_is_a_key_error_whose_text_is_the_message():
    error = UnknownHandle("Unknown result_ref 'x'.")
    assert isinstance(error, KeyError)
    assert str(error) == "Unknown result_ref 'x'."


def test_a_handle_of_the_wrong_type_is_unknown_not_a_crash():
    held = _registry()
    for wrong in (None, 3, ["res1"]):
        with pytest.raises(UnknownHandle, match="Unknown result_ref"):
            held.entry(wrong)


def test_the_record_of_dropped_handles_is_bounded(monkeypatch):
    monkeypatch.setattr(registry, "MAX_DROPPED_RECORDS", 4)
    held = _registry(limit=1)
    for i in range(10):
        held.add(i, f"call({i})")
    assert len(held._dropped) == 4
    # The oldest records are gone, so those handles read as unknown.
    with pytest.raises(UnknownHandle, match="Unknown result_ref 'res1'"):
        held.entry("res1")
    with pytest.raises(UnknownHandle, match="no longer held"):
        held.entry("res9")
    assert held._dropped["res9"] == (EVICTED, "call(8)")


def test_listing_does_not_count_as_use():
    held = _registry(limit=2)
    held.add("a", "call(a)")
    held.add("b", "call(b)")
    assert [handle for handle, _ in held.items()] == ["res2", "res1"]
    held.add("c", "call(c)")
    assert "res1" not in held


def test_reset_empties_and_restarts_the_numbering():
    held = _registry(limit=1)
    held.add("a", "call(a)", key="k")
    held.add("b", "call(b)")
    held.reset()
    assert len(held) == 0
    assert held.find("k") is None
    assert held.add("c", "call(c)") == "res1"
    with pytest.raises(UnknownHandle, match="Unknown result_ref 'res2'"):
        held.entry("res2")


def test_several_threads_can_use_a_registry_at_the_same_time():
    held = _registry(limit=2)
    end = time.monotonic() + 0.5

    def use(_):
        while time.monotonic() < end:
            for key in range(4):
                if held.find(key) is None:
                    held.add(key, f"call({key})", key)
            held.items()
            held.handles()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as threads:
            list(threads.map(use, range(4)))
    finally:
        sys.setswitchinterval(interval)
    assert len(held) == 2


def test_limit_from_environment(monkeypatch):
    monkeypatch.delenv("PYPHI_TEST_LIMIT", raising=False)
    assert registry.limit_from_environment("PYPHI_TEST_LIMIT", 64) == 64
    monkeypatch.setenv("PYPHI_TEST_LIMIT", "  ")
    assert registry.limit_from_environment("PYPHI_TEST_LIMIT", 64) == 64
    monkeypatch.setenv("PYPHI_TEST_LIMIT", "8")
    assert registry.limit_from_environment("PYPHI_TEST_LIMIT", 64) == 8
    for bad in ("0", "-3", "many", "2.5"):
        monkeypatch.setenv("PYPHI_TEST_LIMIT", bad)
        with pytest.raises(ValueError, match="PYPHI_TEST_LIMIT must be a positive"):
            registry.limit_from_environment("PYPHI_TEST_LIMIT", 64)
