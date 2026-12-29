"""How much memory a process may use, and when its caches stop growing."""

from types import SimpleNamespace

import psutil
import pytest

from pyphi import config
from pyphi.parallel import _resources

GIB = 1024**3


@pytest.mark.parametrize(
    ("groups", "limits", "expected"),
    [
        pytest.param("0::/a/job\n", {"a/job/memory.max": 4 * GIB}, 4 * GIB, id="own"),
        # systemd and Slurm often set the limit on a group above that of the job.
        pytest.param(
            "0::/a/job\n",
            {"a/memory.max": 4 * GIB, "a/job/memory.max": "max\n"},
            4 * GIB,
            id="above",
        ),
        pytest.param(
            "0::/a/job\n",
            {"a/memory.max": 4 * GIB, "a/job/memory.max": 8 * GIB},
            4 * GIB,
            id="smallest",
        ),
        # A container sees its own group as the highest one.
        pytest.param("0::/\n", {"memory.max": GIB}, GIB, id="container"),
        pytest.param("0::/a\n", {"a/memory.max": "max\n"}, None, id="none"),
        pytest.param("0::/a\n", {}, None, id="no files"),
        pytest.param(
            "12:memory:/a/job\n11:cpu:/a\n",
            {"memory/a/job/memory.limit_in_bytes": 2 * GIB},
            2 * GIB,
            id="own, version 1",
        ),
        pytest.param(
            "12:memory:/a/job\n",
            {"memory/a/memory.limit_in_bytes": 2 * GIB},
            2 * GIB,
            id="above, version 1",
        ),
    ],
)
def test_limit_of_a_control_group(tmp_path, groups, limits, expected):
    membership = tmp_path / "membership"
    membership.write_text(groups)
    for name, limit in limits.items():
        file = tmp_path / "root" / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(str(limit))
    limit = _resources._cgroup_memory_limit(tmp_path / "root", membership)
    assert limit == expected


@pytest.fixture
def limit(monkeypatch):
    """Return the memory limit in a control group that has the given one."""
    for name in (
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_CPUS_ON_NODE",
        "_CONDOR_MACHINE_AD",
    ):
        monkeypatch.delenv(name, raising=False)

    def of(group):
        monkeypatch.setattr(_resources, "_cgroup_memory_limit", lambda: group)
        _resources.memory_limit.cache_clear()
        return _resources.memory_limit()

    yield of
    _resources.memory_limit.cache_clear()


def test_memory_limit_is_at_most_the_memory_of_the_computer(limit):
    physical = psutil.virtual_memory().total
    # Version 1 of control groups has a very large number for no limit.
    assert limit(None) == limit(9223372036854771712) == physical
    assert limit(physical // 2) == physical // 2


@pytest.mark.parametrize(
    "variables",
    [
        {"SLURM_MEM_PER_NODE": "2048"},
        {"SLURM_MEM_PER_CPU": "512", "SLURM_CPUS_ON_NODE": "4"},
        {"_CONDOR_MACHINE_AD": "machine.ad"},
    ],
    ids=["Slurm", "Slurm, by core", "HTCondor"],
)
def test_memory_limit_is_at_most_the_memory_of_the_job(
    limit, monkeypatch, tmp_path, variables
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "machine.ad").write_text("TotalMemory = 64000\nMemory = 2048\n")
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    assert limit(None) == limit(4 * GIB) == 2 * GIB
    assert limit(GIB) == GIB


def test_caches_stop_growing_at_the_ceiling(limit):
    in_use = psutil.Process().memory_info().rss
    with config.override(
        maximum_cache_memory_bytes=None, maximum_cache_memory_percentage=100
    ):
        limit(in_use // 2)
        assert _resources.memory_full()
        limit(None)
        assert not _resources.memory_full()
        with config.override(maximum_cache_memory_bytes=1):
            assert _resources.memory_full()
        with config.override(maximum_cache_memory_percentage=0):
            assert _resources.memory_full()


def test_memory_in_use_is_measured_every_50_ms(monkeypatch):
    now = 1e9
    sizes = iter([10, 20])
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=next(sizes)))
    monkeypatch.setattr(_resources, "_memory_sample", (0.0, 0))
    monkeypatch.setattr(_resources.psutil, "Process", lambda: process)
    monkeypatch.setattr(_resources.time, "monotonic", lambda: now)
    assert [_resources.memory_in_use() for _ in range(3)] == [10] * 3
    now += 0.06
    assert [_resources.memory_in_use() for _ in range(3)] == [20] * 3
