"""Run a campaign's tasks on a Dask cluster.

The session that calls :meth:`DaskBackend.run` sends the inputs to the workers
and saves each output when it arrives, so the workers don't need access to the
campaign directory.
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

from pyphi.campaign.backends.base import resolve_task_ids
from pyphi.campaign.integrity import combine_digests
from pyphi.campaign.integrity import load_artifact
from pyphi.campaign.integrity import validate_output
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import SweepTask
from pyphi.campaign.runner import _task_labels
from pyphi.campaign.runner import execute_task_in_memory
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import task_filename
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
    """Run the tasks of a campaign on a Dask cluster.

    The workers need the same version of PyPhi as this session, but no access to
    the campaign directory. This session sends them the inputs and saves each
    result when it arrives, so it has to stay connected until the run ends.

    Parameters
    ----------
    client : distributed.Client, optional
        The connection to the cluster. By default, the active one, from
        ``distributed.get_client()``.
    progress : bool, optional
        Whether to show a progress bar. Default True.
    """

    client: Any = None
    progress: bool = True
    name: str = field(default="dask", init=False)

    def stage(self, campaign: Campaign) -> list[Path]:  # noqa: ARG002
        """Return an empty list, since Dask needs no job files."""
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

        Raises
        ------
        ImportError
            If the ``distributed`` package is not installed.
        ValueError
            If no client was given and none is active.
        """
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
        task_hashes: dict[int, str] = {}
        needed_labels: dict[str | int, None] = {}
        needs_shared = False
        for tid in ids:
            task, task_hashes[tid] = load_artifact(tasks_dir / task_filename(tid))
            if task.task_id != tid:
                raise RuntimeError(f"task ID mismatch for task {tid}")
            tasks_by_id[tid] = task
            for label in _task_labels(task):
                needed_labels[label] = None
            if isinstance(task, MapTask) and task.has_shared:
                needs_shared = True

        # Check the actual input files before any submission. Each shared
        # dependency is hashed and loaded only once per run.
        substrates: dict[str | int, Any] = {}
        digests: dict[str, str] = {}
        for label in needed_labels:
            path = substrates_dir / substrate_filename(label)
            substrates[label], digests[str(label)] = load_artifact(
                path, expected=manifest.substrate_digests[str(label)]
            )

        shared_kwargs = None
        if needs_shared:
            path = directory / SHARED_FILENAME
            loaded_shared, digests["shared"] = load_artifact(
                path, expected=manifest.shared_digest
            )
            shared_kwargs = (
                loaded_shared.kwargs
                if isinstance(loaded_shared, MapSharedPayload)
                else dict(loaded_shared)
            )

        task_digests = {}
        for tid, task in tasks_by_id.items():
            inputs = {str(label): digests[str(label)] for label in _task_labels(task)}
            if isinstance(task, MapTask) and task.has_shared:
                inputs["shared"] = digests["shared"]
            observed = combine_digests(task_hashes[tid], inputs)
            if observed != manifest.tasks[tid].digest:
                raise RuntimeError(f"shard identity digest mismatch for task {tid}")
            task_digests[tid] = observed

        # Scatter blocks waiting for a worker. On a cluster that scales
        # from zero, the first submit must be able to trigger scaling.
        ready = bool(client.scheduler_info()["workers"])
        scattered_substrates = {
            label: client.scatter(value, broadcast=False) if ready else value
            for label, value in substrates.items()
        }
        shared_future: Any = shared_kwargs
        if ready and needs_shared:
            scattered: Any = client.scatter([shared_kwargs], broadcast=True)
            shared_future = scattered[0]

        future_to_tid: dict[Any, int] = {}
        for tid in ids:
            task = tasks_by_id[tid]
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
                task_digests[tid],
                task_shared,
                labels,
                *sub_futures,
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
                validate_output(output, tid, manifest)
                checkpoint_output(output, outputs_dir)
                if pbar is not None:
                    pbar.update(1)
        finally:
            if pbar is not None:
                pbar.close()

        return campaign.sync()
