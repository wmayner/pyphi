"""Run a campaign's tasks on this machine."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Literal

from pyphi.campaign.backends.base import resolve_task_ids
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.runner import run_task
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import task_filename
from pyphi.parallel._resources import BLAS_ENV
from pyphi.parallel._resources import cpu_budget
from pyphi.parallel.backends.progress import LocalProgressBar

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["LocalBackend"]

_LOCAL_MODES = ("process", "thread", "sequential")


def _run_local_task(
    task_path: str,
    substrates_dir: str,
    outputs_dir: str,
    shared_path: str | None,
    extra_sys_path: tuple[str, ...],
) -> int:
    for entry in extra_sys_path:
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return run_task(
        task_path,
        substrates_dir=substrates_dir,
        outputs_dir=outputs_dir,
        shared_path=shared_path,
    )


@dataclass(frozen=True)
class LocalBackend:
    """Run the tasks of a campaign on this machine.

    Parameters
    ----------
    workers : int, optional
        The number of tasks to run at once, up to the number of CPUs that this
        process may use. By default, as many as possible.
    mode : {"process", "thread", "sequential"}, optional
        Whether to run the tasks in separate processes (the default), in
        threads, or one after another in this process.
    progress : bool, optional
        Whether to show a progress bar. Default True.

    Raises
    ------
    ValueError
        If ``workers`` is less than 1 or ``mode`` is unknown.

    Notes
    -----
    In the ``"process"`` mode, numerical libraries use one thread in each
    process, so that tasks don't compete for CPUs.
    """

    workers: int | None = None
    mode: Literal["process", "thread", "sequential"] = "process"
    progress: bool = True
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
            The tasks to run. By default, all that are failed or pending.

        Returns
        -------
        CampaignStatus
            The task numbers in each state afterwards.
        """
        ids = resolve_task_ids(campaign, task_ids)
        if not ids:
            return campaign.status()

        directory = campaign.directory
        tasks_dir = directory / "tasks"
        substrates_dir = directory / "substrates"
        outputs_dir = directory / "outputs"
        outputs_dir.mkdir(exist_ok=True)
        shared_candidate = directory / SHARED_FILENAME
        shared_path = str(shared_candidate) if shared_candidate.is_file() else None

        n_workers = min(len(ids), self.workers or len(ids), cpu_budget())
        pbar = (
            LocalProgressBar(total=len(ids), desc=f"Campaign ({campaign.kind})")
            if self.progress
            else None
        )
        try:
            if self.mode == "sequential" or n_workers <= 1:
                for tid in ids:
                    run_task(
                        tasks_dir / task_filename(tid),
                        substrates_dir=substrates_dir,
                        outputs_dir=outputs_dir,
                        shared_path=shared_path,
                    )
                    if pbar is not None:
                        pbar.update(1)
            elif self.mode == "thread":
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futures = [
                        pool.submit(
                            run_task,
                            tasks_dir / task_filename(tid),
                            substrates_dir,
                            outputs_dir,
                            shared_path=shared_path,
                        )
                        for tid in ids
                    ]
                    for future in as_completed(futures):
                        future.result()
                        if pbar is not None:
                            pbar.update(1)
            else:
                from joblib.externals.loky import get_reusable_executor

                worker_env = {**BLAS_ENV, "PYPHI_WELCOME_OFF": "1"}
                extra_path = tuple(sys.path)
                executor = get_reusable_executor(max_workers=n_workers, env=worker_env)
                futures = [
                    executor.submit(
                        _run_local_task,
                        str(tasks_dir / task_filename(tid)),
                        str(substrates_dir),
                        str(outputs_dir),
                        shared_path,
                        extra_path,
                    )
                    for tid in ids
                ]
                for future in as_completed(futures):
                    future.result()
                    if pbar is not None:
                        pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()

        return campaign.sync()
