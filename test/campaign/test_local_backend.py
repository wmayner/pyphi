"""Local campaigns survive killed processes, and leave the session as it was."""

import multiprocessing
import os
import subprocess
import sys
import threading
import time

import psutil
import pytest

from pyphi.campaign import Campaign
from pyphi.campaign import DaskBackend
from pyphi.campaign import LocalBackend
from pyphi.campaign.backends import local
from pyphi.parallel import _pool
from pyphi.parallel import _resources


def exit_if_negative(item):
    if item < 0:
        os._exit(1)
    return item


def sleep_briefly(item):
    time.sleep(0.2)
    return item


def test_killed_process_fails_only_its_own_task(tmp_path):
    items = [1, -2, 3, 4, -5, 6, 7, 8]
    camp = Campaign.map(exit_if_negative, items, jobs=len(items)).write(
        tmp_path / "camp"
    )
    st = camp.run(workers=3, progress=False)
    assert st.failed == (1, 4)
    assert st.pending == ()
    assert [error.task_id for error in camp.errors()] == [1, 4]
    assert all("killed" in error.summary_line for error in camp.errors())
    assert camp.run(workers=3, progress=False).failed == (1, 4)


def test_a_single_task_runs_in_its_own_process(tmp_path):
    camp = Campaign.map(exit_if_negative, [-1]).write(tmp_path / "camp")
    assert camp.run(progress=False).failed == (0,)


def worker_id(_item):
    return os.getpid(), threading.get_ident()


def test_number_of_workers_respects_the_number_of_cpus(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "cpu_budget", lambda: 1)
    camp = Campaign.map(worker_id, range(4), jobs=4).write(tmp_path / "camp")
    assert camp.run(mode="thread", workers=4, progress=False).complete
    assert len(set(camp.collect())) == 1


def test_number_of_processes_respects_the_limit_on_open_files(tmp_path, monkeypatch):
    resource = pytest.importorskip("resource")
    monkeypatch.setattr(resource, "getrlimit", lambda _kind: (16, 16))
    monkeypatch.setattr(local, "cpu_budget", lambda: 100)
    camp = Campaign.map(worker_id, range(8), jobs=8).write(tmp_path / "camp")
    assert camp.run(progress=False).complete
    assert len(set(camp.collect())) == 2


def cache_ceiling(_item):
    return _resources.memory_ceiling()


def test_processes_share_the_memory_for_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "cpu_budget", lambda: 4)
    camp = Campaign.map(cache_ceiling, range(4), jobs=4).write(tmp_path / "camp")
    assert camp.run(workers=4, progress=False).complete
    assert 0 < sum(camp.collect()) <= cache_ceiling(None)


@pytest.mark.parametrize("mode", ["process", "thread"])
def test_interrupting_a_run_stops_the_remaining_tasks(tmp_path, monkeypatch, mode):
    def interrupt(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(local.tqdm, "update", interrupt)
    camp = Campaign.map(sleep_briefly, range(20), jobs=20).write(tmp_path / "camp")
    with pytest.raises(KeyboardInterrupt):
        camp.run(workers=2, mode=mode)
    time.sleep(1.0)
    st = camp.status()
    assert 1 <= len(st.done) <= 4
    assert st.failed == ()


@pytest.mark.parametrize("start", [_pool.process_pool, local._start_worker])
def test_idle_processes_end_after_a_minute(monkeypatch, start):
    """Otherwise they would stay forever if the main process is killed."""
    monkeypatch.setattr(_pool, "_IDLE_SECONDS", _pool._IDLE_SECONDS / 60)
    workers = start("process" if start is local._start_worker else 1)
    process = psutil.Process(workers.submit(os.getpid).result())
    try:
        process.wait(timeout=20)
    finally:
        workers.shutdown()


def use_a_lock(item):
    use_a_lock.lock = multiprocessing.get_context("spawn").Lock()
    return item


RUN_CAMPAIGN = """
import sys
from pyphi.campaign import Campaign

if __name__ == "__main__":
    assert Campaign.open(sys.argv[1]).run(workers=2, progress=False).complete
"""


def test_a_run_ends_without_a_warning_about_locks(tmp_path):
    """Python prints one if a process that has made a lock is killed."""
    Campaign.map(use_a_lock, [1, 2, 3]).write(tmp_path / "camp")
    job = subprocess.run(
        [sys.executable, "-c", RUN_CAMPAIGN, str(tmp_path / "camp")],
        env={**os.environ, "PYPHI_WELCOME_OFF": "1", "PYPHI_AGENT_NOTE_OFF": "1"},
        capture_output=True,
        check=False,
        text=True,
    )
    assert (job.returncode, job.stderr) == (0, "")


def test_options_of_the_local_backend_are_not_ignored(tmp_path):
    camp = Campaign.map(abs, [-1]).write(tmp_path / "camp")
    with pytest.raises(TypeError, match="workers"):
        camp.run(LocalBackend(workers=1), workers=3)
    with pytest.raises(TypeError, match="progress"):
        camp.run(DaskBackend(), progress=False)
    with pytest.raises(TypeError, match="workers"):
        camp.run("dask", workers=3)
