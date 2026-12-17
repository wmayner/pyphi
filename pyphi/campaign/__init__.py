"""Ergonomic, checkpointed, backend-agnostic distributed campaigns for PyPhi.

Plan a workload with :meth:`Campaign.sweep`, :meth:`Campaign.ces`, or
:meth:`Campaign.map`, inspect the dry-run :class:`CampaignPlan`, materialize it
to a self-contained directory with :meth:`CampaignPlan.write`, and execute it
locally (:class:`LocalBackend`), on HTCondor / CHTC (:class:`HTCondorBackend`),
on Slurm (:class:`SlurmBackend`), or on Dask Distributed (:class:`DaskBackend`).

Top-level convenience wrappers (:func:`prepare`, :func:`prepare_ces`,
:func:`prepare_map`, :func:`open`, :func:`status`, :func:`sync`, :func:`run`,
:func:`collect`, :func:`collect_one`, :func:`errors`, :func:`metrics`,
:func:`calibrate`, :func:`scope_report`, :func:`scope_reports`) mirror the
methods on :class:`Campaign`.
"""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import Literal

from pyphi.campaign.backends import CampaignBackend
from pyphi.campaign.backends import DaskBackend
from pyphi.campaign.backends import HTCondorBackend
from pyphi.campaign.backends import LocalBackend
from pyphi.campaign.backends import SlurmBackend
from pyphi.campaign.campaign import Campaign
from pyphi.campaign.collector import calibrate_metrics as calibrate
from pyphi.campaign.collector import collect
from pyphi.campaign.collector import collect_errors as errors
from pyphi.campaign.collector import collect_metrics as metrics
from pyphi.campaign.collector import collect_one
from pyphi.campaign.collector import scope_report
from pyphi.campaign.collector import scope_reports
from pyphi.campaign.models import MISSING
from pyphi.campaign.models import AnyCampaignTask
from pyphi.campaign.models import CalibrationResult
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTask
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import CESGroupRecord
from pyphi.campaign.models import CESShardSpec
from pyphi.campaign.models import CESShardTask
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PartitionStrideShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.campaign.models import RunnerCandidate
from pyphi.campaign.models import ScopeReport
from pyphi.campaign.models import ShardSpec
from pyphi.campaign.models import SIAShardSpec
from pyphi.campaign.models import SIAShardTask
from pyphi.campaign.models import StrideSummary
from pyphi.campaign.models import SweepTask
from pyphi.campaign.models import TaskError
from pyphi.campaign.models import TaskRecord
from pyphi.campaign.plan import CampaignPlan
from pyphi.campaign.plan import _axis_as_json
from pyphi.campaign.plan import plan_ces
from pyphi.campaign.plan import plan_map
from pyphi.campaign.plan import plan_sweep
from pyphi.campaign.store import inspect_status
from pyphi.campaign.store import sync_directory
from pyphi.scope import CESScope

__all__ = [
    "MISSING",
    "AnyCampaignTask",
    "CESGroupRecord",
    "CESShardSpec",
    "CESShardTask",
    "CalibrationResult",
    "Campaign",
    "CampaignBackend",
    "CampaignManifest",
    "CampaignPlan",
    "CampaignStatus",
    "CampaignTask",
    "CampaignTaskOutput",
    "CellOutput",
    "DaskBackend",
    "HTCondorBackend",
    "LocalBackend",
    "MapSharedPayload",
    "MapTask",
    "MechanismsShardSpec",
    "PartitionStrideShardSpec",
    "PurviewRangeShardSpec",
    "RunnerCandidate",
    "SIAShardSpec",
    "SIAShardTask",
    "ScopeReport",
    "ShardSpec",
    "SlurmBackend",
    "StrideSummary",
    "SweepTask",
    "TaskError",
    "TaskRecord",
    "calibrate",
    "collect",
    "collect_one",
    "errors",
    "metrics",
    "open",
    "plan_ces",
    "plan_map",
    "plan_sweep",
    "prepare",
    "prepare_ces",
    "prepare_map",
    "run",
    "scope_report",
    "scope_reports",
    "status",
    "sync",
]


def _resolve_prepare_backend(
    backend: CampaignBackend | str | None,
    *,
    container_image: str,
    request_disk: str,
) -> CampaignBackend | str | None:
    if backend is None:
        return None
    if isinstance(backend, str) and backend.strip().lower() in (
        "htcondor",
        "condor",
        "chtc",
    ):
        return HTCondorBackend(
            container_image=container_image,
            request_disk=request_disk,
        )
    return backend


def open(directory: Path | str) -> Campaign:
    """Open an existing campaign directory and return a :class:`Campaign` handle."""
    return Campaign.open(directory)


def prepare(
    substrates: Any,
    *,
    states: Any,
    subsets: Any = "full",
    formalisms: Any = None,
    compute: Any = "sia",
    scope: CESScope | None = None,
    congruent: bool = True,
    on_unreachable: str | None = None,
    directory: Path | str,
    jobs: int | None = None,
    units_per_job: float | None = None,
    infeasible_threshold: float = 1e9,
    strict: bool = False,
    request_memory: str = "4GB",
    backend: CampaignBackend | str | None = "htcondor",
    container_image: str = "pyphi.sif",
    request_disk: str = "4GB",
) -> Campaign:
    """Plan and materialize a whole-cell sweep campaign directory."""
    plan = plan_sweep(
        substrates,
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        compute=compute,
        scope=scope,
        congruent=congruent,
        on_unreachable=on_unreachable,
        jobs=jobs,
        units_per_job=units_per_job,
        infeasible_threshold=infeasible_threshold,
        strict=strict,
        request_memory=request_memory,
    )
    resolved_backend = _resolve_prepare_backend(
        backend, container_image=container_image, request_disk=request_disk
    )
    return plan.write(directory, backend=resolved_backend)


def prepare_ces(
    substrates: Any,
    *,
    states: Any,
    subsets: Any = "full",
    formalisms: Any = None,
    scope: CESScope | None = None,
    compute: Literal["ces", "distinctions"] = "ces",
    congruent: bool = True,
    on_unreachable: str | None = None,
    directory: Path | str,
    units_per_job: float | None = None,
    limit: int = 100_000_000,
    workloads: dict[tuple[int, ...], Any] | None = None,
    sia: Any = None,
    resolution_state: Any = None,
    ordering: str | None = None,
    infeasible_threshold: float = 1e9,
    strict: bool = False,
    request_memory: str = "4GB",
    backend: CampaignBackend | str | None = "htcondor",
    container_image: str = "pyphi.sif",
    request_disk: str = "4GB",
) -> Campaign:
    """Plan and materialize a sharded CES or distinctions campaign directory.

    With ``ordering="bottleneck_first"``, each stride tries partitions cutting the
    fewest present connections first. The original enumeration determines the
    early stop, so reordering may increase the work even on sparse substrates.
    """
    plan = plan_ces(
        substrates,
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        scope=scope,
        compute=compute,
        congruent=congruent,
        on_unreachable=on_unreachable,
        units_per_job=units_per_job,
        limit=limit,
        workloads=workloads,
        sia=sia,
        resolution_state=resolution_state,
        ordering=ordering,
        infeasible_threshold=infeasible_threshold,
        strict=strict,
        request_memory=request_memory,
    )
    resolved_backend = _resolve_prepare_backend(
        backend, container_image=container_image, request_disk=request_disk
    )
    return plan.write(directory, backend=resolved_backend)


def prepare_map(
    fn: Any,
    items: Iterable[Any],
    *,
    directory: Path | str,
    shared: Mapping[str, Any] | None = None,
    weights: Iterable[float] | None = None,
    jobs: int | None = None,
    units_per_job: float | None = None,
    infeasible_threshold: float = 1e9,
    strict: bool = False,
    request_memory: str = "4GB",
    backend: CampaignBackend | str | None = None,
) -> Campaign:
    """Plan and materialize a general checkpointed distributed map campaign."""
    plan = plan_map(
        fn,
        items,
        shared=shared,
        weights=weights,
        jobs=jobs,
        units_per_job=units_per_job,
        infeasible_threshold=infeasible_threshold,
        strict=strict,
        request_memory=request_memory,
    )
    return plan.write(directory, backend=backend)


def status(directory: Path | str) -> CampaignStatus:
    """Inspect a campaign directory purely read-only (no filesystem writes)."""
    return inspect_status(directory)


def sync(directory: Path | str, *, write_remaining_file: bool = True) -> CampaignStatus:
    """Promote incoming transfers and atomically refresh ``remaining.txt``."""
    result = sync_directory(directory, write_remaining_file=write_remaining_file)
    assert isinstance(result, CampaignStatus)
    return result


def run(
    directory: Path | str,
    backend: CampaignBackend | str | None = None,
    *,
    task_ids: Sequence[int] | None = None,
    workers: int | None = None,
    mode: Literal["process", "thread", "sequential"] = "process",
    progress: bool = True,
) -> CampaignStatus:
    """Open ``directory`` and execute remaining (or explicit ``task_ids``) tasks."""
    return Campaign.open(directory).run(
        backend=backend,
        task_ids=task_ids,
        workers=workers,
        mode=mode,
        progress=progress,
    )


# Preserved for internal sweep axis tests.
_ = _axis_as_json
