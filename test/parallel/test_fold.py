"""Bounded reduction across local and distributed execution backends."""

from __future__ import annotations

import itertools
import threading
from typing import Any

import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi.parallel import FilterFold
from pyphi.parallel import Fold
from pyphi.parallel import map_fold
from test.hypothesis_utils import example_budget


@pytest.fixture(params=["sequential", "thread", "local", "dask"])
def backend(request):
    if request.param == "dask":
        request.getfixturevalue("dask_client")
    return request.param


class _SumAcc:
    def __init__(self) -> None:
        self.total = 0
        self.indices: list[int] = []

    def add(self, item: int, index: int) -> None:
        self.total += item
        self.indices.append(index)

    def summary(self) -> tuple[int, list[int]]:
        return self.total, self.indices

    def merge(self, summary: tuple[int, list[int]]) -> None:
        total, indices = summary
        self.total += total
        self.indices.extend(indices)

    def finish(self, *, complete: bool, evaluated: int) -> dict[str, Any]:
        return {
            "total": self.total,
            "indices": self.indices,
            "complete": complete,
            "evaluated": evaluated,
        }


class _SumFold(Fold[int, tuple[int, list[int]], dict[str, Any]]):
    def __init__(self, *, combine: bool = True) -> None:
        self.combine_in_worker = combine

    def create(self) -> _SumAcc:
        return _SumAcc()


def _double(x: int) -> int:
    return x * 2


def test_items_of_unknown_number_are_shared_among_the_workers() -> None:
    """A large ``chunksize`` must not send every item to one worker."""
    threshold = 2
    two_at_once = threading.Barrier(2, timeout=5)

    def evaluate(i: int) -> int:
        if i >= threshold:
            two_at_once.wait()
        return i + 1

    with config.override(parallel_workers=2):
        kept = map_fold(
            evaluate,
            iter(range(10)),
            folder=FilterFold(),
            sequential_threshold=threshold,
            chunksize=1000,
            progress=False,
            backend="thread",
        )
    assert sorted(kept) == list(range(1, 11))


def _add_pair(x: int, y: int) -> int:
    return x + y


def _is_stop_10(val: int) -> bool:
    return val == 10


def _is_even_positive(val: int) -> bool:
    return val > 0 and val % 2 == 0


def _boom_on_five(x: int) -> int:
    if x == 5:
        raise ValueError("boom-5")
    return x


def _item_weight(x: int) -> int:
    return (x % 5) + 1


@pytest.mark.parametrize("combine", [True, False])
def test_map_fold_backends_and_completeness(backend: str, combine: bool) -> None:
    """``map_fold`` matches across backends, tracking ``complete`` even on last item."""
    is_par = backend != "sequential"
    kwargs: dict[str, Any] = {
        "parallel": is_par,
        "sequential_threshold": 1,
        "chunksize": 2,
        "progress": False,
        "ordered": True,
    }
    if is_par:
        kwargs["backend"] = backend

    # No short-circuit: all 8 items evaluated, complete=True.
    res = map_fold(_double, range(8), folder=_SumFold(combine=combine), **kwargs)
    assert res == {
        "total": sum(2 * i for i in range(8)),
        "indices": list(range(8)),
        "complete": True,
        "evaluated": 8,
    }

    # Short-circuit in the middle (item 5 -> value 10): complete=False.
    res_mid = map_fold(
        _double,
        iter(range(12)),
        folder=_SumFold(combine=combine),
        shortcircuit_func=_is_stop_10,
        **kwargs,
    )
    assert res_mid == {
        "total": sum(2 * i for i in range(6)),
        "indices": list(range(6)),
        "complete": False,
        "evaluated": 6,
    }

    # Short-circuit on the very last item (item 5 of 0..5): complete=True!
    for items_factory in (lambda: list(range(6)), lambda: iter(range(6))):
        res_last = map_fold(
            _double,
            items_factory(),
            folder=_SumFold(combine=combine),
            shortcircuit_func=_is_stop_10,
            **kwargs,
        )
        assert res_last == {
            "total": sum(2 * i for i in range(6)),
            "indices": list(range(6)),
            "complete": True,
            "evaluated": 6,
        }


@settings(max_examples=example_budget(24), deadline=None)
@given(
    values=st.lists(st.integers(-5, 5), min_size=2, max_size=40),
    chunksize=st.integers(1, 9),
    workers=st.integers(1, 4),
    combine=st.booleans(),
)
def test_threaded_fold_keeps_the_exact_prefix(values, chunksize, workers, combine):
    """Worker completion order cannot move the first stop or reorder inputs."""
    stop = values.index(5) + 1 if 5 in values else len(values)
    with config.override(parallel_workers=workers):
        result = map_fold(
            _double,
            iter(values),
            folder=_SumFold(combine=combine),
            backend="thread",
            ordered=True,
            chunksize=chunksize,
            shortcircuit_func=_is_stop_10,
            progress=False,
        )
    assert result == {
        "total": 2 * sum(values[:stop]),
        "indices": list(range(stop)),
        "evaluated": stop,
        "complete": stop == len(values),
    }


def test_map_fold_never_materializes_infinite_generator(backend: str) -> None:
    """An infinite generator short-circuiting early pulls only a bounded window."""
    pulled = 0

    def counting_stream():
        nonlocal pulled
        for i in itertools.count():
            pulled += 1
            yield i

    is_par = backend != "sequential"
    kwargs: dict[str, Any] = {
        "parallel": is_par,
        "sequential_threshold": 2,
        "chunksize": 4,
        "progress": False,
        "ordered": True,
    }
    if is_par:
        kwargs["backend"] = backend

    res = map_fold(
        _double,
        counting_stream(),
        folder=_SumFold(combine=True),
        shortcircuit_func=_is_stop_10,
        **kwargs,
    )
    assert res["evaluated"] == 6
    assert res["complete"] is False
    # At most a tiny bounded sliding window of chunks was pulled from the infinite stream.
    assert pulled < 64


def test_map_fold_multi_iterable_and_size_func(backend: str) -> None:
    """Multi-iterable and ``size_func`` folded runs preserve original indices."""
    is_par = backend != "sequential"
    kwargs: dict[str, Any] = {
        "parallel": is_par,
        "sequential_threshold": 1,
        "chunksize": 3,
        "progress": False,
    }
    if is_par:
        kwargs["backend"] = backend

    xs = list(range(12))
    ys = [100 + i for i in range(12)]
    res = map_fold(
        _add_pair,
        xs,
        ys,
        folder=_SumFold(combine=True),
        size_func=_item_weight,
        **kwargs,
    )
    assert res["complete"] is True
    assert res["evaluated"] == 12
    assert res["total"] == sum(x + y for x, y in zip(xs, ys, strict=True))
    assert sorted(res["indices"]) == list(range(12))


def test_filter_fold_discards_falsy_and_preserves_order(backend: str) -> None:
    is_par = backend != "sequential"
    kwargs: dict[str, Any] = {
        "parallel": is_par,
        "sequential_threshold": 1,
        "chunksize": 3,
        "ordered": True,
        "progress": False,
    }
    if is_par:
        kwargs["backend"] = backend

    out = map_fold(
        _double,
        range(-4, 10),
        folder=FilterFold(_is_even_positive),
        **kwargs,
    )
    assert out == [2 * i for i in range(1, 10)]


@pytest.mark.parametrize("backend", ["thread", "local"])
def test_map_fold_propagates_worker_exception(backend: str) -> None:
    with pytest.raises(ValueError, match="boom-5"):
        map_fold(
            _boom_on_five,
            range(20),
            folder=_SumFold(combine=True),
            parallel=True,
            backend=backend,
            sequential_threshold=1,
            chunksize=2,
            progress=False,
        )
