"""Local execution backend (process pool, thread pool, or sequential)."""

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
    """Execute campaign tasks locally using processes, threads, or sequentially.

    Respects the active CPU budget (:func:`~pyphi.parallel._resources.cpu_budget`)
    and pins single-threaded BLAS variables inside worker processes so parallel
    tasks do not oversubscribe cores.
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
        """No scheduler files are required for local execution."""
        return []

    def run(
        self,
        campaign: Campaign,
        *,
        task_ids: Sequence[int] | None = None,
    ) -> CampaignStatus:
        """Execute remaining (or explicit ``task_ids``) tasks and return fresh status."""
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
