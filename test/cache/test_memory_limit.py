"""Detecting the memory a confined process is actually allowed."""

import psutil
import pytest

from pyphi import config
from pyphi.cache import cache_utils

GIB = 1024**3


@pytest.fixture
def cgroup(tmp_path):
    """Build a cgroup hierarchy under ``tmp_path`` and read a limit from it."""

    def build(self_cgroup_text, files):
        root = tmp_path / "cgroup"
        for relative, contents in files.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents)
        proc = tmp_path / "self_cgroup"
        proc.write_text(self_cgroup_text)
        return cache_utils._cgroup_memory_limit(cgroup_root=root, self_cgroup=proc)

    return build


def test_v2_limit_read_from_the_processes_own_group(cgroup):
    assert (
        cgroup(
            "0::/system.slice/condor.service/job_1234\n",
            {"system.slice/condor.service/job_1234/memory.max": str(4 * GIB)},
        )
        == 4 * GIB
    )


def test_v2_unlimited_group_reports_no_limit(cgroup):
    assert (
        cgroup(
            "0::/user.slice\n",
            {"user.slice/memory.max": "max\n"},
        )
        is None
    )


def test_v2_limit_on_an_ancestor_binds_the_leaf(cgroup):
    """Guards defect: only the leaf group and the hierarchy root were
    consulted, missing a limit on an intermediate ancestor — the systemd/Slurm
    layout, where MemoryMax sits on the parent slice and the job's own scope
    is unlimited."""
    assert (
        cgroup(
            "0::/system.slice/job-42.scope\n",
            {
                "system.slice/memory.max": str(4 * GIB),
                "system.slice/job-42.scope/memory.max": "max\n",
            },
        )
        == 4 * GIB
    )


def test_smallest_limit_along_the_ancestor_chain_wins(cgroup):
    """Guards defect: the first readable value won rather than the minimum,
    so a loose leaf limit hid a tighter ancestor limit."""
    assert (
        cgroup(
            "0::/system.slice/job-42.scope\n",
            {
                "system.slice/memory.max": str(4 * GIB),
                "system.slice/job-42.scope/memory.max": str(8 * GIB),
            },
        )
        == 4 * GIB
    )


def test_v1_limit_on_an_ancestor_binds_the_leaf(cgroup):
    assert (
        cgroup(
            "12:memory:/slurm/uid_1000/job_77\n",
            {"memory/slurm/memory.limit_in_bytes": str(2 * GIB)},
        )
        == 2 * GIB
    )


def test_v1_limit_read_from_the_memory_controller(cgroup):
    assert (
        cgroup(
            "12:memory:/slurm/uid_1000/job_77\n11:cpu:/slurm\n",
            {"memory/slurm/uid_1000/job_77/memory.limit_in_bytes": str(2 * GIB)},
        )
        == 2 * GIB
    )


def test_v1_unlimited_sentinel_reports_no_limit(cgroup):
    """cgroup v1 spells "unlimited" as a number near the word size."""
    assert (
        cgroup(
            "12:memory:/\n",
            {"memory/memory.limit_in_bytes": "9223372036854771712\n"},
        )
        is None
    )


def test_namespaced_container_limit_found_at_the_root(cgroup):
    """Inside a container's cgroup namespace the limit sits at the root."""
    assert cgroup("0::/\n", {"memory.max": str(512 * 1024**2)}) == 512 * 1024**2


def test_missing_hierarchy_reports_no_limit(cgroup):
    assert cgroup("0::/nonexistent\n", {}) is None


def test_unreadable_self_cgroup_reports_no_limit(tmp_path):
    assert (
        cache_utils._cgroup_memory_limit(
            cgroup_root=tmp_path / "absent", self_cgroup=tmp_path / "absent"
        )
        is None
    )


@pytest.fixture
def detected_limit(monkeypatch):
    """Report a given cgroup allowance, clearing the memoized lookup around it."""

    def set_to(value):
        monkeypatch.setattr(cache_utils, "_cgroup_memory_limit", lambda: value)
        cache_utils.memory_limit_bytes.cache_clear()

    yield set_to
    cache_utils.memory_limit_bytes.cache_clear()


def test_memory_limit_falls_back_to_physical_memory(detected_limit):
    detected_limit(None)
    assert cache_utils.memory_limit_bytes() == psutil.virtual_memory().total


def test_memory_limit_uses_the_allowance_when_confined(detected_limit):
    detected_limit(4 * GIB)
    assert cache_utils.memory_limit_bytes() == 4 * GIB


def test_percentage_bounds_against_the_allowance_not_the_machine(detected_limit):
    """The percentage must bound a confined process, which is its purpose."""
    import os

    resident = cache_utils._process_handle(os.getpid()).memory_info().rss
    unbounded = {
        "memory_ceiling_bytes": None,
        "memory_ceiling_percentage": 100,
    }

    # An allowance below current usage: the percentage trips even though the
    # machine has plenty of memory left.
    detected_limit(resident // 2)
    with config.override(**unbounded):
        assert cache_utils.memory_full()

    # Free of any allowance, the same percentage of the machine leaves room.
    detected_limit(None)
    with config.override(**unbounded):
        assert not cache_utils.memory_full()


def test_shard_ceiling_prefers_the_actual_allocation(monkeypatch, tmp_path):
    """Raising a job's request must raise the enforced cache ceiling with it."""
    from dataclasses import replace

    from pyphi import examples
    from pyphi.campaign import prepare_ces
    from pyphi.campaign.runner import _shard_config
    from pyphi.cost import shard_cache_budget_bytes
    from pyphi.serialize import load

    directory = tmp_path / "camp"
    prepare_ces(
        examples.basic_substrate(),
        states=(1, 0, 0),
        formalisms="IIT_4_0_2026",
        directory=directory,
        units_per_job=5.0,
    )
    task = next(
        t
        for t in (load(f) for f in sorted((directory / "tasks").glob("task-*.json.gz")))
        if t.kind == "ces_shard"
    )

    # Undetectable allocation: the planned request stands in.
    monkeypatch.delenv("PYPHI_SHARD_MEMORY", raising=False)
    monkeypatch.setattr(cache_utils, "_cgroup_memory_limit", lambda: None)
    planned = _shard_config(task)["memory_ceiling_bytes"]
    assert planned == shard_cache_budget_bytes(task.spec.memory_bytes)

    # A shared cgroup cannot grant this job more than its own request.
    monkeypatch.setattr(cache_utils, "_cgroup_memory_limit", lambda: 16 * GIB)
    assert _shard_config(task)["memory_ceiling_bytes"] == planned

    monkeypatch.setenv("PYPHI_SHARD_MEMORY", "16GB")
    assert _shard_config(task)["memory_ceiling_bytes"] == shard_cache_budget_bytes(
        16 * GIB
    )

    # A ceiling pinned at preparation time still wins.
    pinned = replace(
        task,
        config_overrides={**task.config_overrides, "memory_ceiling_bytes": 7},
    )
    assert _shard_config(pinned)["memory_ceiling_bytes"] == 7


def test_rss_sampling_and_immediate_changes_to_the_ceiling(monkeypatch):
    from types import SimpleNamespace

    now = [100.0]
    reads = []

    def rss():
        reads.append(now[0])
        return SimpleNamespace(rss=10000)

    monkeypatch.setattr(cache_utils.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(
        cache_utils, "_process_handle", lambda _pid: SimpleNamespace(memory_info=rss)
    )
    governor = cache_utils._MemoryGovernor()
    monkeypatch.setattr(cache_utils, "_governor", governor)
    store = cache_utils.ByteBoundedStore()
    with config.override(memory_ceiling_bytes=1000000):
        for i in range(100):
            store.admit(i, i)
        assert store.nbytes > 0
        assert reads == [100.0]
        now[0] += 0.1
        store.admit(100, 100)
        assert len(reads) == 2
    with config.override(memory_ceiling_bytes=1):
        store.admit("too big", 101)
        assert "too big" not in store.data
        assert cache_utils.memory_full()
        assert len(reads) == 2


def test_concurrent_cache_admissions_respect_one_ceiling(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from pyphi.cache.cache_utils import ByteBoundedStore
    from pyphi.cache.cache_utils import entry_weight

    monkeypatch.setattr(cache_utils, "_governor", cache_utils._MemoryGovernor())
    monkeypatch.setattr(cache_utils._governor, "rss", 4096)
    monkeypatch.setattr(cache_utils._governor, "resident_bytes", lambda: 4096)
    stores = [ByteBoundedStore() for _ in range(8)]
    budget = 16 * entry_weight(0)

    def fill(store):
        with config.override(memory_ceiling_bytes=4096 + budget):
            for key in range(200):
                store.admit(key, key)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fill, stores))
    assert sum(s.nbytes for s in stores) == budget
    assert all(s.nbytes == len(s.data) * entry_weight(0) for s in stores)


def test_entry_weight_accounts_for_nested_ndarrays():
    """Container and dataclass weights include nested ndarray buffers."""
    from dataclasses import dataclass

    import numpy as np

    from pyphi.cache.cache_utils import entry_weight

    @dataclass
    class _Pair:
        left: np.ndarray
        right: np.ndarray

    arr = np.zeros(1024, dtype=np.float64)  # 8192 bytes
    assert entry_weight((arr, arr)) >= 2 * arr.nbytes
    assert entry_weight([arr, arr]) >= 2 * arr.nbytes
    assert entry_weight({"a": arr, "b": arr}) >= 2 * arr.nbytes
    assert entry_weight(_Pair(arr, arr)) >= 2 * arr.nbytes


def test_byte_bounded_store_clear_unlatches_governor_budget(monkeypatch):
    """Clearing a store decrements governor occupancy and unlatches its budget."""
    import numpy as np

    from pyphi.cache.cache_utils import ByteBoundedStore
    from pyphi.cache.cache_utils import _MemoryGovernor

    gov = _MemoryGovernor()
    monkeypatch.setattr(cache_utils, "_governor", gov)
    monkeypatch.setattr(gov, "resident_bytes", lambda: 5000 + gov.occupied)

    store = ByteBoundedStore()
    arr = np.zeros(1024, dtype=np.float64)
    # Exceed ceiling so governor latches budget.
    with config.override(memory_ceiling_bytes=10_000):
        store.admit("k0", arr)
        store.admit("k1", arr)
    assert gov.occupied == store.nbytes
    assert gov.budget is not None

    store.clear()
    assert store.nbytes == 0
    assert gov.occupied == 0
    assert gov.budget is None

    # After clearing, fresh admissions under a generous ceiling succeed without eviction.
    with config.override(memory_ceiling_bytes=10**9):
        store.admit("fresh0", arr)
        store.admit("fresh1", arr)
    assert set(store.data) == {"fresh0", "fresh1"}
