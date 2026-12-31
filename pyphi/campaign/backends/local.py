"""Run a campaign's tasks on this machine."""

from __future__ import annotations

import sys
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from collections.abc import Sequence
from concurrent.futures import FIRST_COMPLETED
from concurrent.futures import Executor
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from dataclasses import field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Literal

from loky import ProcessPoolExecutor

from pyphi._progress import tqdm
from pyphi.campaign.backends.base import resolve_task_ids
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import task_filename
from pyphi.campaign.store import write_output
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.parallel._pool import start_processes
from pyphi.parallel._resources import cpu_budget
from pyphi.parallel._resources import share_memory
from pyphi.parallel._resources import worker_share

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["LocalBackend"]

_LOCAL_MODES = ("process", "thread", "sequential")


def _worker_limit(mode: str) -> int:
    """Return how many tasks can run at once on this machine."""
    limit = cpu_budget()
    if mode == "process" and sys.platform != "win32":
        import resource  # Windows doesn't have it.

        open_files, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
        if open_files != resource.RLIM_INFINITY:
            limit = min(limit, open_files // 8)  # Each process needs seven.
    return max(1, limit)


def _start_worker(mode: str) -> Executor:
    """Start a thread or process that runs one task at a time."""
    if mode == "thread":
        return ThreadPoolExecutor(max_workers=1)
    return start_processes(1)


def _run_with_share(share: int | None, run: Callable[[Path], int], path: Path) -> int:
    """Run a task in a process whose caches may grow until it uses ``share`` bytes."""
    worker_share.set(share)
    return run(path)


def _run_in_workers(
    run: Callable[[Path], int], paths: Mapping[int, Path], mode: str, workers: int
) -> Iterator[tuple[int, str | None]]:
    """Run tasks in threads or processes and yield each task ID upon completion.

    Each task ID is paired with an error message if its worker process was
    killed, or ``None`` otherwise. Because each process runs at most one task at
    a time, any lost task is uniquely identified and replaced by a new process.
    """
    waiting = list(paths)[::-1]
    idle = [_start_worker(mode) for _ in range(workers)]
    running: dict[Future[int], tuple[int, Executor]] = {}
    try:
        while waiting or running:
            while waiting and idle:
                task_id, worker = waiting.pop(), idle.pop()
                running[worker.submit(run, paths[task_id])] = task_id, worker
            for future in wait(running, return_when=FIRST_COMPLETED).done:
                task_id, worker = running.pop(future)
                idle.append(worker)
                killed = None
                try:
                    future.result()
                except BrokenProcessPool as exc:
                    killed = f"{exc}\nThe process of this task crashed or was killed"
                    idle[-1] = _start_worker(mode)
                yield task_id, killed
    finally:
        for worker in idle:
            worker.shutdown(wait=False)
        # After an interruption, processes are killed in the middle of a task.
        # Threads can't be. They finish theirs.
        for _, worker in running.values():
            if isinstance(worker, ProcessPoolExecutor):
                worker.shutdown(wait=False, kill_workers=True)
            else:
                worker.shutdown(wait=False)


@dataclass(frozen=True)
class LocalBackend:
    """Run the tasks of a campaign on this machine.

    Parameters
    ----------
    workers : int, optional
        The number of tasks to run at once, up to the number of CPUs that this
        process may use. By default, as many as possible. Separate processes are
        also limited by the number of files that a program may open
        (``ulimit -n``), with eight for each process.
    mode : {"process", "thread", "sequential"}, optional
        Whether to run the tasks in separate processes (the default), in
        threads, or sequentially in the current process.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``pyphi.config.progress_bars``.

    Raises
    ------
    ValueError
        If ``workers`` is less than 1 or ``mode`` is unknown.

    Notes
    -----
    In the ``"process"`` mode, a task whose process is killed, for example
    because memory ran out, counts as failed, and the others continue. Numerical
    libraries use one thread in each process so that tasks do not compete for
    CPUs.
    """

    workers: int | None = None
    mode: Literal["process", "thread", "sequential"] = "process"
    progress: bool | None = None
    name: str = field(default="local", init=False)

    def __post_init__(self) -> None:
        if self.mode not in _LOCAL_MODES:
            raise ValueError(
                f"LocalBackend mode must be one of {_LOCAL_MODES}; got {self.mode!r}"
            )
        if self.workers is not None and (
            isinstance(self.workers, bool) or self.workers < 1
        ):
            raise ValueError(
                f"LocalBackend workers must be >= 1 or None; got {self.workers!r}"
            )

    def stage(self, campaign: Campaign) -> list[Path]:  # noqa: ARG002
        """Return an empty list, since local runs need no job files."""
        return []

    def run(
        self,
        campaign: Campaign,
        *,
        task_ids: Sequence[int] | None = None,
    ) -> CampaignStatus:
        """Run the tasks of a campaign that are not done.

        Parameters
        ----------
        campaign : Campaign
            The campaign.
        task_ids : sequence of int, optional
            The tasks to run. By default, all failed and pending tasks.

        Returns
        -------
        CampaignStatus
            The task numbers in each state afterwards.
        """
        ids = resolve_task_ids(campaign, task_ids)
        if not ids:
            return campaign.status()

        directory = campaign.directory
        outputs_dir = directory / "outputs"
        paths = {tid: directory / "tasks" / task_filename(tid) for tid in ids}
        run = partial(
            run_task,
            substrates_dir=directory / "substrates",
            outputs_dir=outputs_dir,
            shared_path=directory / SHARED_FILENAME,
        )
        label = f"Campaign ({campaign.kind})"
        show = fallback(self.progress, config.progress_bars)
        with tqdm(total=len(ids), desc=label, disable=not show) as progress_bar:
            if self.mode == "sequential":
                for path in paths.values():
                    run(path)
                    progress_bar.update()
            else:
                limit = _worker_limit(self.mode)
                workers = min(len(ids), self.workers or len(ids), limit)
                if self.mode == "process":
                    run = partial(_run_with_share, share_memory(workers), run)
                for tid, killed in _run_in_workers(run, paths, self.mode, workers):
                    if killed is not None:
                        output = CampaignTaskOutput.from_error(tid, killed)
                        write_output(output, outputs_dir)
                    progress_bar.update()
        return campaign.sync()
