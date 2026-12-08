import os

import pytest

from pyphi.conf import config
from pyphi.parallel import _resources
from pyphi.parallel import get_num_processes


@pytest.fixture
def cpu_limits(monkeypatch):
    for variable in (
        "PYPHI_PARALLEL_WORKERS",
        "SLURM_CPUS_PER_TASK",
        "_CONDOR_REQUEST_CPUS",
        "_CONDOR_MACHINE_AD",
    ):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 64)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(16)), raising=False)
    monkeypatch.setattr(_resources, "_cgroup_cpu_limit", lambda: None)


def test_cpu_affinity_and_scheduler_caps(cpu_limits, monkeypatch, tmp_path):
    with config.override(parallel_workers=-1):
        assert get_num_processes() == 16
        monkeypatch.setenv("SLURM_CPUS_PER_TASK", "10")
        assert get_num_processes() == 10
        monkeypatch.setenv("_CONDOR_REQUEST_CPUS", "8")
        assert get_num_processes() == 8
        ad = tmp_path / "classad"
        ad.write_text("TotalSlotCpus = 32\nCpus = 6\n")
        monkeypatch.setenv("_CONDOR_MACHINE_AD", str(ad))
        assert get_num_processes() == 6
        monkeypatch.setattr(_resources, "_cgroup_cpu_limit", lambda: 5)
        assert get_num_processes() == 5
        monkeypatch.setenv("PYPHI_PARALLEL_WORKERS", "3")
        assert get_num_processes() == 3
        assert config.infrastructure.parallel_workers == -1
        monkeypatch.setenv("PYPHI_PARALLEL_WORKERS", "20")
        assert get_num_processes() == 5


def test_affinity_unavailable(cpu_limits, monkeypatch):
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    with config.override(parallel_workers=-1):
        assert get_num_processes() == 64


@pytest.mark.parametrize("version", [1, 2])
def test_cgroup_ancestor_quota_uses_ceiling(tmp_path, version):
    root = tmp_path / "cgroup"
    membership = tmp_path / "membership"
    if version == 2:
        parent = root / "job"
        membership.write_text("0::/job/leaf\n")
    else:
        parent = root / "cpu,cpuacct" / "job"
        membership.write_text("2:cpu,cpuacct:/job/leaf\n")
    leaf = parent / "leaf"
    leaf.mkdir(parents=True)
    if version == 2:
        (root / "cpu.max").write_text("500000 100000")
        (parent / "cpu.max").write_text("250000 100000")
        (leaf / "cpu.max").write_text("max 100000")
    else:
        for group, quota in (
            (root / "cpu,cpuacct", 500000),
            (parent, 250000),
            (leaf, -1),
        ):
            (group / "cpu.cfs_quota_us").write_text(str(quota))
            (group / "cpu.cfs_period_us").write_text("100000")
    assert _resources._cgroup_cpu_limit(root, membership) == 3
