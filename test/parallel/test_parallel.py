"""Tests of :mod:`pyphi.parallel` that do not depend on the theory."""

import itertools
import operator
import os
import sys
import threading
import time
import warnings
from concurrent.futures import wait

import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

import pyphi.parallel
from pyphi import config
from pyphi.conf import parallel_kwargs
from pyphi.conf import presets
from pyphi.parallel import FilterFold
from pyphi.parallel import _resources
from pyphi.parallel import _workers
from pyphi.parallel import get_num_processes
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from test.hypothesis_utils import anything_pickleable_and_hashable
from test.hypothesis_utils import example_budget


@pytest.fixture(autouse=True)
def two_workers():
    with config.override(parallel_workers=2, progress_bars=False):
        yield


def _pair(x, y):
    return x, y


@settings(max_examples=example_budget(100), deadline=None)
@given(
    first=st.lists(anything_pickleable_and_hashable(), max_size=40),
    second=st.lists(st.integers(-3, 3), max_size=40),
    generators=st.booleans(),
    backend=st.sampled_from(["process", "thread"]),
    parallel=st.booleans(),
    chunksize=st.none() | st.integers(1, 20),
    sequential_threshold=st.integers(0, 30),
    how=st.sampled_from(["all", "stop", "size"]),
)
def test_map_reduce_equals_the_builtin_map(first, second, generators, how, **options):
    """The options of parallel computation do not change the results or their order."""
    expected = list(map(_pair, first, second))
    if how == "stop":
        options["shortcircuit_func"] = lambda pair: pair[1] == 0
        stop = next((i for i, (_, y) in enumerate(expected) if y == 0), len(expected))
        expected = expected[: stop + 1]
    elif how == "size":
        options["size_func"] = lambda item: hash(item) % 5
    inputs = map(iter, (first, second)) if generators else (first, second)
    assert map_reduce(_pair, *inputs, **options) == expected


def _max(values, least):
    return max([*values, least])


def test_reduce_func():
    assert map_reduce(abs, [-3, 2, 1], reduce_func=sum) == 6
    options = {"reduce_func": _max, "reduce_kwargs": {"least": 5}}
    assert map_reduce(abs, [-3, -7], **options) == 7
    assert map_reduce(abs, [-3, -4], **options) == 5
    assert map_reduce(abs, [], **options) == 5


def test_map_kwargs():
    assert map_reduce(int, ["10", "11"], map_kwargs={"base": 2}) == [2, 3]


@pytest.mark.parametrize("name", ["chunksize", "shortcircuit_func", "backend"])
def test_unusable_options_raise_an_error(name):
    options = {
        "chunksize": {"chunksize": 0},
        "shortcircuit_func": {"shortcircuit_func": bool, "size_func": abs},
        "backend": {"backend": "invalid"},
    }[name]
    with pytest.raises(ValueError, match=name):
        map_reduce(abs, iter([1, 2, 3]), **options)


def test_the_backend_of_a_call_takes_precedence():
    here = os.getpid()
    with config.override(parallel_backend="thread"):
        assert map_reduce(_process, [1, 2]) == [here, here]
        assert here not in map_reduce(_process, [1, 2], backend="process")
        if getattr(sys, "_is_gil_enabled", lambda: True)():
            assert here not in map_reduce(_process, [1, 2], backend="auto")


def _process(_item):
    return os.getpid()


def _thread(_item):
    return threading.get_ident()


@pytest.mark.parametrize("number_is", ["known", "given", "unknown"])
def test_which_items_are_evaluated_in_the_calling_thread(number_is):
    """If the number of items is unknown, the first ones show whether there are enough."""

    def threads(number, threshold):
        items = range(number)
        return map_reduce(
            _thread,
            items if number_is == "known" else iter(items),
            total=number if number_is == "given" else None,
            backend="thread",
            sequential_threshold=threshold,
        )

    here = threading.get_ident()
    assert threads(1, 1) == [here]
    assert threads(7, 8) == [here] * 7
    in_this_thread = [thread == here for thread in threads(20, 8)]
    assert in_this_thread == [number_is == "unknown" and i < 8 for i in range(20)]
    with config.override(parallel_workers=1):
        assert threads(20, 8) == [here] * 20


def _slow_after_20(item):
    if item > 20:
        time.sleep(0.02)
    return item


@pytest.mark.parametrize("parallel", [True, False])
def test_an_endless_input_is_read_as_far_as_needed(parallel):
    items = itertools.count()
    options = {"parallel": parallel, "backend": "thread", "chunksize": 4}
    result = map_reduce(
        _slow_after_20, items, shortcircuit_func=lambda x: x == 20, **options
    )
    assert result == list(range(21))
    assert next(items) < 200


@pytest.mark.parametrize("can_stop", [True, False])
def test_a_slow_item_does_not_hold_up_the_others(can_stop):
    last_item = threading.Event()

    def evaluate(item):
        if item == 99:
            last_item.set()
        return item > 0 or last_item.wait(20)

    stop = operator.not_ if can_stop else None
    options = {"backend": "thread", "chunksize": 1, "shortcircuit_func": stop}
    assert map_reduce(evaluate, range(100), **options) == [True] * 100


def test_chunksize_limits_the_items_of_a_task(monkeypatch):
    sizes = []
    submit = _workers.ThreadWorkers.submit

    def recording(self, chunk):
        sizes.append(len(chunk))
        return submit(self, chunk)

    monkeypatch.setattr(_workers.ThreadWorkers, "submit", recording)

    def sizes_for(items, **options):
        sizes.clear()
        map_reduce(abs, items, backend="thread", **options)
        return sizes

    # Sixteen chunks for each of the two workers, unless they would be too large.
    assert sizes_for(range(320)) == [10] * 32
    assert sizes_for(range(320), chunksize=100) == [10] * 32
    assert sizes_for(range(320), chunksize=4) == [4] * 80
    assert len(sizes_for(range(320), chunksize=4, size_func=abs)) == 80
    # The first item was evaluated in the calling thread.
    assert sizes_for(iter(range(95)), chunksize=3) == [1] * 32 + [2] * 16 + [3] * 10


class _Bar:
    """A progress bar that remembers what it showed."""

    shown = ()

    def __init__(self, total=None, desc=None):
        self.total = total
        self.desc = desc
        self.count = 0
        self.closed = False
        type(self).shown += (self,)

    def update(self, n):
        self.count += n

    def close(self):
        self.closed = True


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"parallel": False}, id="serial"),
        pytest.param({"backend": "thread"}, id="thread"),
        pytest.param({"backend": "process"}, id="process"),
    ],
)
@pytest.mark.parametrize("known", [True, False])
def test_the_progress_bar_counts_every_item(known, options, monkeypatch):
    monkeypatch.setattr(pyphi.parallel, "tqdm", _Bar)
    monkeypatch.setattr(_Bar, "shown", ())
    items = range(-10, 10)
    options = {**options, "desc": "Numbers", "sequential_threshold": 4}
    map_reduce(abs, items if known else iter(items), progress=True, **options)
    map_fold(abs, items, folder=FilterFold(), progress=True, **options)
    map_reduce(abs, items, progress=True, shortcircuit_func=operator.not_, **options)
    map_reduce(abs, items, progress=False, **options)
    assert [(bar.total, bar.count) for bar in _Bar.shown] == [
        (20 if known else None, 20),
        (20, 20),
        (20, 11),
    ]
    assert all(bar.closed and bar.desc == "Numbers" for bar in _Bar.shown)


def _fail_or_wait(x):
    if x in (3, 5):
        raise ValueError(f"no {x}")
    time.sleep(0.01)
    return x


@pytest.mark.parametrize("backend", ["process", "thread"])
def test_an_error_stops_the_computation(backend, monkeypatch):
    """The first error in the order of the items is raised, and ends the computation."""
    futures = []
    workers = type(_workers.connect(backend))
    submit = workers.submit

    def recording(self, chunk):
        futures.append(submit(self, chunk))
        return futures[-1]

    monkeypatch.setattr(workers, "submit", recording)
    with pytest.raises(ValueError, match="no 3"):
        map_reduce(_fail_or_wait, range(1000), backend=backend, chunksize=1)
    assert len(futures) < 500


def test_after_an_error_no_other_item_is_evaluated(monkeypatch):
    """Threads finish their current item, but not the rest of the chunk."""
    futures, evaluated = [], []
    waiting, stopped = threading.Event(), threading.Event()
    submit = _workers.ThreadWorkers.submit

    def recording(self, chunk):
        futures.append(submit(self, chunk))
        if len(futures) == 4:
            waiting.set()
        return futures[-1]

    def fail_or_wait(x):
        evaluated.append(x)
        if x == 0:
            waiting.wait(10)
            raise ValueError("no 0")
        stopped.wait(10)

    monkeypatch.setattr(_workers.ThreadWorkers, "submit", recording)
    with pytest.raises(ValueError, match="no 0"):
        map_reduce(fail_or_wait, range(1000), backend="thread", chunksize=2)
    stopped.set()
    assert not wait(futures, timeout=10).not_done
    # Two threads have at most three chunks before the error, and the others wait.
    assert len(futures) > 3
    assert set(evaluated) <= {0, 2, 4}


def test_the_first_stop_in_the_order_of_the_items_counts():
    """Later items can be finished earlier."""

    def wait(seconds, value):
        time.sleep(seconds)
        return value

    delays = [0.2, 0.15, 0.1, 0.05, 0.0]
    values = [1, 1, 0, 1, 0]
    options = {"backend": "thread", "chunksize": 1}
    with config.override(parallel_workers=5):
        result = map_reduce(
            wait, delays, values, shortcircuit_func=operator.not_, **options
        )
    assert result == [1, 1, 0]


def test_shortcircuit_func_is_called_once_for_each_item():
    calls = []

    def stop(value):
        calls.append(value)
        return value >= 3

    map_reduce(abs, range(6), backend="thread", chunksize=2, shortcircuit_func=stop)
    assert 3 in calls
    assert len(calls) == len(set(calls))


# ---- settings ----


class TestGetNumProcesses:
    @pytest.fixture(autouse=True)
    def eight_cores(self, monkeypatch):
        monkeypatch.setattr(_resources, "cpu_budget", lambda: 8)
        monkeypatch.delenv("PYPHI_PARALLEL_WORKERS", raising=False)

    @pytest.mark.parametrize(
        ("requested", "count"), [(-1, 8), (-2, 7), (-8, 1), (2, 2), (18, 8)]
    )
    def test_count(self, requested, count):
        with config.override(parallel_workers=requested):
            assert get_num_processes() == count

    def test_nothing_left(self):
        with (
            config.override(parallel_workers=-9),
            pytest.raises(ValueError, match="too negative"),
        ):
            get_num_processes()


def test_parallel_turns_on_the_levels_for_which_it_helps():
    """Relations and the partitions of a mechanism take too little time."""
    levels = {
        name: getattr(config.infrastructure, name)
        for name in config.infrastructure.__dataclass_fields__
        if name.startswith("parallel_") and name.endswith("_evaluation")
    }
    assert not any(parallel_kwargs(level)["parallel"] for level in levels.values())
    with config.override(parallel=True):
        off = {
            name
            for name, level in levels.items()
            if not parallel_kwargs(level)["parallel"]
        }
    assert off == {
        "parallel_mechanism_partition_evaluation",
        "parallel_relation_evaluation",
    }


def test_arguments_of_a_call_take_precedence_unless_they_are_none():
    level = config.infrastructure.parallel_distinction_evaluation
    with config.override(parallel=True, progress_bars=False):
        options = parallel_kwargs(level, **dict.fromkeys(level))
        assert options == {**level, "parallel": True, "progress": False}
        options = parallel_kwargs(level, parallel=False, progress=True, chunksize=3)
        assert (options["parallel"], options["progress"]) == (False, True)
        assert options["chunksize"] == 3


def test_the_order_of_the_results_does_not_change_which_purview_is_chosen(monkeypatch):
    """The purviews are not evaluated in their order, and here two of them tie."""
    from pyphi import examples
    from pyphi.direction import Direction
    from pyphi.formalism import _queries

    def in_reverse(fn, items, *, folder, **_):
        accumulator = folder.create()
        for index, item in reversed(list(enumerate(items))):
            accumulator.add(fn(item), index)
        return accumulator.finish(complete=True, evaluated=len(items))

    system = examples.iit4_2023_fig6a_system()
    with config.override(**presets.iit4_2026):
        expected = system.find_mice(Direction.CAUSE, (0,), parallel=False)
        monkeypatch.setattr(_queries, "map_fold", in_reverse)
        actual = system.find_mice(
            Direction.CAUSE, (0,), parallel=True, sequential_threshold=1
        )
    assert len(expected.purview_ties) >= 2
    assert actual.purview == expected.purview
    assert {mice.purview for mice in actual.purview_ties} == {
        mice.purview for mice in expected.purview_ties
    }


def test_the_faster_search_is_used_below_the_threshold(monkeypatch):
    """``parallel=True`` must not make the search for a few purviews slower."""
    from pyphi import examples
    from pyphi.direction import Direction
    from pyphi.formalism.iit4 import _purview_search

    calls = []
    original = _purview_search.find_mice

    def recording(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_purview_search, "find_mice", recording)
    with config.override(**presets.iit4_2026, parallel=True):
        examples.basic_system().find_mice(Direction.CAUSE, (0,))
    assert calls == [1]


def test_loky_worker_timeout_warning_is_not_escalated():
    """The warning of loky's manager thread must not become an error in the tests.

    loky gives this ``UserWarning`` when a worker's idle timeout coincides with
    pending work. As an error, it would end the manager thread without marking the pool
    as broken, and every later ``future.result()`` would wait forever. A filter in
    ``pyproject.toml`` keeps it a warning. ``pytest.warns`` would replace the filters,
    so it is not used here.
    """
    # Recording keeps the filters, and the warning out of the summary of the run.
    with warnings.catch_warnings(record=True) as caught:
        warnings.warn(
            "A worker stopped while some jobs were given to the "
            "executor. This can be caused by a too short worker "
            "timeout or by a memory leak.",
            UserWarning,
            stacklevel=1,
        )
    assert len(caught) == 1


def test_cgroup_hierarchy_rejects_path_traversal(tmp_path):
    """A path with ``..`` must not lead out of the folder of the control groups."""
    from pyphi._cgroup import cgroup_hierarchy_dirs

    root = tmp_path / "cgroup"
    root.mkdir()
    proc = tmp_path / "self_cgroup"
    proc.write_text("0::/../../etc\n")
    v2_dirs, v1_dirs = cgroup_hierarchy_dirs("cpu", cgroup_root=root, self_cgroup=proc)
    assert v2_dirs == [root]
    assert v1_dirs == [root / "cpu"]
