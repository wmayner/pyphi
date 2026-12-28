"""Tests of parallel computation on a Dask cluster."""

import os
from functools import partialmethod

import pytest

from pyphi.cache.cache_utils import memory_limit_bytes
from pyphi.conf import config
from pyphi.parallel import FilterFold
from pyphi.parallel import map_fold
from pyphi.parallel import map_reduce
from pyphi.parallel._workers import DaskWorkers

distributed = pytest.importorskip("distributed")


def _on_the_cluster(function, items, chunksize=1, **options):
    return map_reduce(
        function, items, backend="dask", chunksize=chunksize, progress=False, **options
    )


def test_an_active_client_is_needed():
    # This test comes before those with `dask_client`, whose client stays active for
    # all the tests in this module.
    with pytest.raises(RuntimeError, match=r"distributed\.Client"):
        _on_the_cluster(abs, [1, 2, 3])


def _process_id(_x):
    return os.getpid()


def test_every_worker_counts(dask_client, monkeypatch):
    """Some versions of Dask describe only the first few workers of a cluster."""
    first_only = partialmethod(distributed.Client.scheduler_info, n_workers=1)
    monkeypatch.setattr(distributed.Client, "scheduler_info", first_only)
    sizes = []
    submit = DaskWorkers.submit

    def recording(self, chunk):
        sizes.append(len(chunk))
        return submit(self, chunk)

    monkeypatch.setattr(DaskWorkers, "submit", recording)
    assert os.getpid() not in _on_the_cluster(_process_id, range(64), chunksize=None)
    # Sixteen chunks for each of the two workers.
    assert sizes == [2] * 32


@pytest.mark.parametrize("workers", [0, 1])
def test_a_small_cluster_does_the_work(workers, local_tcp):
    """A cluster can also start its workers only when they have work."""
    with (
        distributed.LocalCluster(
            n_workers=workers, threads_per_worker=1, dashboard_address="127.0.0.1:0"
        ) as cluster,
        distributed.Client(cluster, set_as_default=False) as client,
        client.as_current(),
    ):
        if not workers:
            cluster.adapt(minimum=0, maximum=1)
        assert os.getpid() not in _on_the_cluster(_process_id, range(3))


def _add(x, *, other):
    return x + other


@pytest.mark.parametrize("fold", [False, True])
def test_equal_computations_share_nothing(fold, dask_client, monkeypatch):
    """The cluster may still be deleting the arguments of the first one."""
    keys = []
    scatter = distributed.Client.scatter

    def recording(self, *args, **kwargs):
        futures = scatter(self, *args, **kwargs)
        keys.append(futures[0].key)
        return futures

    monkeypatch.setattr(distributed.Client, "scatter", recording)
    options = {"backend": "dask", "chunksize": 1, "progress": False}
    for _ in range(2):
        if fold:
            folder = FilterFold()
            map_fold(_add, [1, 2], folder=folder, map_kwargs={"other": 1}, **options)
        else:
            map_reduce(_add, [1, 2], map_kwargs={"other": 1}, **options)
    assert len(set(keys)) == len(keys) == 2


def _settings_and_nested(_x):
    nested = _on_the_cluster(_process_id, [1, 2, 3])
    return config.precision, config.parallel, set(nested) == {os.getpid()}


def test_workers_have_the_settings_of_the_caller(dask_client):
    """Except that they do not start parallel work of their own."""
    with config.override(precision=11, parallel=True):
        results = _on_the_cluster(_settings_and_nested, [1, 2, 3])
    assert results == [(11, False, True)] * 3


def _is_two(x):
    return x == 2


def test_an_early_stop(dask_client):
    result = _on_the_cluster(abs, [1, 2, 3, 2, 5], shortcircuit_func=_is_two)
    assert result == [1, 2]


def _nested(_x):
    processes = _on_the_cluster(_process_id, [1, 2, 3])
    return processes == [os.getpid()] * 3


def test_a_task_does_not_wait_for_other_tasks(dask_client):
    """All the workers could end up waiting for one another."""
    assert dask_client.submit(_nested, 0, pure=False).result()


def test_memory_limit_is_that_of_the_dask_worker(dask_client):
    workers = dask_client.scheduler_info()["workers"].values()
    limit = dask_client.submit(memory_limit_bytes).result()
    assert limit in {worker["memory_limit"] for worker in workers}
