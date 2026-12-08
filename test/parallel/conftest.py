"""Fixtures shared by the parallel-backend tests."""

from __future__ import annotations

import socket

import pytest


@pytest.fixture(scope="module")
def dask_client():
    """A local two-worker Dask cluster, registered as the current client.

    Workers are single-threaded separate processes, matching the
    deployment recommendation for CPU-bound work.
    """
    distributed = pytest.importorskip("distributed")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("local TCP sockets are unavailable for the Dask cluster")

    with (
        distributed.LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=True,
            dashboard_address="127.0.0.1:0",
        ) as cluster,
        distributed.Client(cluster) as client,
    ):
        yield client
