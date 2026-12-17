"""Coordinator-checkpointed Dask Distributed execution backend.

Submits each campaign task to a :class:`distributed.Client` via
:func:`~pyphi.campaign.runner.execute_task_in_memory`, scattering substrates
and shared payloads once. Workers do not need a shared filesystem: the
coordinator atomically checkpoints every returned
:class:`~pyphi.campaign.models.CampaignTaskOutput` under ``outputs/`` as each
future completes.
"""

from __future__ import annotations

import importlib.metadata
import traceback as _traceback
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from pyphi import serialize
from pyphi.campaign.backends.base import resolve_task_ids
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import SweepTask
from pyphi.campaign.runner import _task_labels
from pyphi.campaign.runner import execute_task_in_memory
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import task_filename
from pyphi.campaign.store import write_output
from pyphi.parallel.backends.progress import LocalProgressBar

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["DaskBackend"]


def _execute_dask_task(
    task: Any,
    task_digest: str,
    shared: dict[str, Any] | None,
    labels: tuple[str | int, ...],
    *substrates: Any,
) -> tuple[CampaignTaskOutput, bool]:
    substrate_map = dict(zip(labels, substrates, strict=True))
    return execute_task_in_memory(
        task,
        substrates=substrate_map,
        shared=shared,
        task_digest=task_digest,
    )


def _worker_crash_output(task: Any, exc: BaseException) -> CampaignTaskOutput:
    tb = "".join(_traceback.format_exception(type(exc), exc, exc.__traceback__))
    err = CellOutput(status="error", traceback=tb)
    if isinstance(task, SweepTask):
        entries = (err,) * len(task.cells)
    elif isinstance(task, MapTask):
        entries = (err,) * len(task.items)
    else:
        entries = (err,)
    return CampaignTaskOutput(
        task_id=task.task_id,
        pyphi_version=importlib.metadata.version("pyphi"),
        entries=entries,
        metrics={
            "task_digest": None,
            "config_digests": None,
            "wall_s": 0.0,
            "cpu_s": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_evictions": 0,
            "payload_kind": getattr(task, "kind", "unknown"),
        },
    )


@dataclass(frozen=True)
class DaskBackend:
    """Execute campaign tasks on a Dask Distributed cluster with local checkpointing.

    Parameters
    ----------
    client : distributed.Client, optional
        Explicit Dask client. When omitted, uses ``distributed.get_client()``.
    progress : bool, optional
        Display a progress bar on the coordinator as tasks complete.
    """

    client: Any = None
    progress: bool = True
    name: str = field(default="dask", init=False)

    def stage(self, campaign: Campaign) -> list[Path]:  # noqa: ARG002
        """No scheduler files are required for Dask execution."""
        return []

    def run(
        self,
        campaign: Campaign,
        *,
        task_ids: Sequence[int] | None = None,
    ) -> CampaignStatus:
        """Scatter inputs once, run tasks on Dask, and checkpoint every output."""
        try:
            import distributed
        except ImportError as exc:
            raise ImportError(
                "DaskBackend requires the 'distributed' package "
                "(install with `pip install distributed`)"
            ) from exc

        ids = resolve_task_ids(campaign, task_ids)
        if not ids:
            return campaign.status()

        client = self.client if self.client is not None else distributed.get_client()
        directory = campaign.directory
        manifest = campaign.manifest
        tasks_dir = directory / "tasks"
        substrates_dir = directory / "substrates"
        outputs_dir = directory / "outputs"
        outputs_dir.mkdir(exist_ok=True)

        # Load tasks and only the substrates needed by the selected task_ids.
        tasks_by_id: dict[int, Any] = {}
        needed_labels: dict[str | int, None] = {}
        needs_shared = False
        for tid in ids:
            task = serialize.load(tasks_dir / task_filename(tid))
            tasks_by_id[tid] = task
            for label in _task_labels(task):
                needed_labels[label] = None
            if isinstance(task, MapTask) and task.has_shared:
                needs_shared = True

        # Scatter each substrate once (avoiding collection-unpacking surprises).
        scattered_substrates: dict[str | int, Any] = {}
        for label in needed_labels:
            substrate = serialize.load(substrates_dir / substrate_filename(label))
            scattered_substrates[label] = client.scatter(substrate, broadcast=False)

        shared_future: Any = None
        if needs_shared:
            loaded_shared = serialize.load(directory / SHARED_FILENAME)
            shared_kwargs = (
                loaded_shared.kwargs
                if isinstance(loaded_shared, MapSharedPayload)
                else dict(loaded_shared)
            )
            # Wrap in a 1-element list so Dask scatters the dict as one value.
            scattered_shared: Any = client.scatter([shared_kwargs], broadcast=True)
            shared_future = scattered_shared[0]

        future_to_tid: dict[Any, int] = {}
        for tid in ids:
            task = tasks_by_id[tid]
            record = manifest.tasks[tid]
            labels = tuple(sorted(_task_labels(task), key=str))
            sub_futures = [scattered_substrates[lbl] for lbl in labels]
            task_shared = (
                shared_future
                if (isinstance(task, MapTask) and task.has_shared)
                else None
            )
            fut = client.submit(
                _execute_dask_task,
                task,
                record.digest,
                task_shared,
                labels,
                *sub_futures,
                key=f"pyphi-campaign-{directory.name}-task-{tid:04d}",
                pure=False,
            )
            future_to_tid[fut] = tid

        pbar = (
            LocalProgressBar(total=len(ids), desc=f"Campaign Dask ({campaign.kind})")
            if self.progress
            else None
        )
        try:
            for fut in distributed.as_completed(list(future_to_tid)):
                tid = future_to_tid[fut]
                try:
                    output, _failed = fut.result()
                except Exception as exc:
                    output = _worker_crash_output(tasks_by_id[tid], exc)
                write_output(output, outputs_dir)
                if pbar is not None:
                    pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()

        return campaign.sync()
