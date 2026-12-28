"""The task files, output files, manifest and reports of campaigns.

:class:`CampaignStatus`, :class:`ScopeReport`, :class:`TaskError` and
:class:`CalibrationResult` are what a user receives from a
:class:`~pyphi.campaign.Campaign`. The other classes describe the contents of a
campaign directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
from typing import Literal

import msgspec

from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.scope import CESScope

__all__ = [
    "MISSING",
    "AnyCampaignTask",
    "CESGroupRecord",
    "CESShardSpec",
    "CESShardTask",
    "CalibrationResult",
    "CampaignManifest",
    "CampaignStatus",
    "CampaignTask",
    "CampaignTaskOutput",
    "CellOutput",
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
    "StrideSummary",
    "SweepTask",
    "TaskError",
    "TaskRecord",
]


# ---- discriminated shard specifications ----


@dataclass(frozen=True)
class MechanismsShardSpec:
    """A task that evaluates a group of whole mechanisms."""

    mechanisms: tuple[tuple[int, ...], ...]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["mechanisms"]:
        """The kind of work, as counted by :meth:`.CampaignPlan.task_kinds`."""
        return "mechanisms"


@dataclass(frozen=True)
class PurviewRangeShardSpec:
    """A task that evaluates some of the purviews of one mechanism."""

    mechanism: tuple[int, ...]
    direction: str
    purviews: tuple[tuple[int, ...], ...]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["purview_range"]:
        """The kind of work, as counted by :meth:`.CampaignPlan.task_kinds`."""
        return "purview_range"


@dataclass(frozen=True)
class PartitionStrideShardSpec:
    """A task that evaluates every *k*-th partition of one mechanism and purview.

    ``stride`` is ``(i, k)``: the task takes partitions *i*, *i* + *k*, *i* +
    2*k* and so on.
    """

    mechanism: tuple[int, ...]
    direction: str
    purview: tuple[int, ...]
    stride: tuple[int, int]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["partition_stride"]:
        """The kind of work, as counted by :meth:`.CampaignPlan.task_kinds`."""
        return "partition_stride"


@dataclass(frozen=True)
class SIAShardSpec:
    """A task that searches all or some of the partitions of the system.

    With ``mode="whole"`` the task finds φₛ by itself. With ``mode="stride"`` it
    takes every *k*-th partition, starting from the *i*-th, where ``stride`` is
    ``(i, k)``.
    """

    mode: Literal["whole", "stride"] = "stride"
    stride: tuple[int, int] | None = None
    units: float = 0.0
    memory_bytes: int = 0

    def __post_init__(self) -> None:
        if self.mode == "stride" and self.stride is None:
            raise ValueError("SIAShardSpec with mode='stride' requires a stride tuple")
        if self.mode == "whole" and self.stride is not None:
            raise ValueError("SIAShardSpec with mode='whole' cannot carry a stride")

    @property
    def payload_kind(self) -> Literal["whole_sia", "sia_stride"]:
        """The kind of work, as counted by :meth:`.CampaignPlan.task_kinds`."""
        return "whole_sia" if self.mode == "whole" else "sia_stride"


type CESShardSpec = (
    MechanismsShardSpec | PurviewRangeShardSpec | PartitionStrideShardSpec
)
type ShardSpec = CESShardSpec | SIAShardSpec


# ---- Stride summaries ----


@dataclass(frozen=True)
class RunnerCandidate:
    """A partition that may be the runner-up once a system search is put together."""

    index: int
    phi: float
    normalized_phi: float
    partition: Any


@dataclass(frozen=True)
class StrideSummary:
    """What one task found about its share of a partition search.

    It has what is needed to combine the shares exactly: the tied partitions,
    those that could tie or stop the search early, the two lowest normalized φ
    values (for the margin), and the candidates for the runner-up. The number of
    ties and candidates can grow with the number of partitions.
    """

    stride: tuple[int, int]
    partition_count: int
    evaluated_count: int
    tie_indices: tuple[int, ...] = ()
    extra_candidates: tuple[tuple[int, Any], ...] = ()
    min_scores: tuple[tuple[int, float], ...] = ()
    all_scores_present: bool = True
    stop_index: int | None = None
    runner_candidates: tuple[RunnerCandidate, ...] = ()
    scheme: str = ""
    pin_key: str | None = None
    pair_key: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None = None
    short_circuit: bool = False
    whole_sia: bool = False
    winner_tie_index: int | None = None


# ---- task payloads ----


@dataclass(frozen=True)
class SweepTask:
    """A task that computes some of the cells of a sweep.

    ``config_overrides`` is the configuration that was active when the campaign
    was planned. The preset of each cell's version of IIT is applied on top of
    it. ``compute`` is the name of a computation (``"full"`` for the full
    analysis), and ``compute_ref`` is ``"module:name"`` for a callable.
    """

    task_id: int
    pyphi_version: str
    compute: str | None
    compute_ref: str | None
    config_overrides: dict[str, Any]
    cells: tuple[tuple[str | int, str | None, tuple[int, ...], tuple[int, ...]], ...]
    skip_uncomputable: bool
    scope: CESScope | None = None
    congruent: bool = True
    kind: Literal["sweep_cells"] = "sweep_cells"


# Familiar alias for sweep tasks.
CampaignTask = SweepTask


@dataclass(frozen=True)
class MapSharedPayload:
    """The keyword arguments that every call in a map campaign shares."""

    kwargs: dict[str, Any]


@dataclass(frozen=True)
class MapTask:
    """A task that calls the function of a map campaign on some of the items."""

    task_id: int
    pyphi_version: str
    fn_ref: str
    config_overrides: dict[str, Any]
    item_indices: tuple[int, ...]
    items: tuple[Any, ...]
    has_shared: bool = False
    kind: Literal["map_items"] = "map_items"


@dataclass(frozen=True)
class CESShardTask:
    """A task that does part of the distinction search for one cell."""

    task_id: int
    pyphi_version: str
    substrate_label: str | int
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    scope: CESScope
    config_overrides: dict[str, Any]
    formalism: str | None
    spec: CESShardSpec
    ordering: str | None = None
    kind: Literal["ces_shard"] = "ces_shard"


@dataclass(frozen=True)
class SIAShardTask:
    """A task that does all or part of the system search for one cell."""

    task_id: int
    pyphi_version: str
    substrate_label: str | int
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    config_overrides: dict[str, Any]
    formalism: str | None
    mode: Literal["whole", "stride"] = "stride"
    stride: tuple[int, int] | None = None
    kind: Literal["sia_shard"] = "sia_shard"


type AnyCampaignTask = SweepTask | MapTask | CESShardTask | SIAShardTask


# ---- task outputs ----


@dataclass(frozen=True)
class CellOutput:
    """The outcome of one cell, item or part of a search.

    ``status`` is ``"ok"``, ``"skipped"`` (an unreachable state) or ``"error"``,
    in which case ``traceback`` says what happened.
    """

    status: Literal["ok", "skipped", "error"]
    result: Any | None = None
    traceback: str | None = None
    summary: StrideSummary | None = None


@dataclass(frozen=True)
class CampaignTaskOutput:
    """The contents of a task's output file: one outcome for each of its inputs.

    ``metrics`` records the running time, cache use, estimated cost and
    checksums that :meth:`.Campaign.metrics` and :meth:`.Campaign.calibrate`
    read.
    """

    task_id: int
    entries: tuple[CellOutput, ...]
    metrics: dict[str, Any] | None = None

    @property
    def succeeded(self) -> bool:
        """Whether no part of the task had an error."""
        return all(entry.status != "error" for entry in self.entries)

    @classmethod
    def from_error(cls, task_id: int, reason: str) -> CampaignTaskOutput:
        """Return the output of a task that failed as a whole.

        Parameters
        ----------
        task_id : int
            The number of the task.
        reason : str
            What went wrong. It takes the place of a traceback.
        """
        return cls(task_id, (CellOutput("error", traceback=reason),))


class MissingResult(Enum):
    """The type of ``pyphi.campaign.MISSING``."""

    MISSING = "missing"


MISSING = MissingResult.MISSING
"""Stands for an item whose task has not been completed.

:meth:`.Campaign.collect` puts it in the list for a map when ``partial`` is
True. Test for it with ``value is MISSING``, since a completed call may return
None."""

# ---- versioned manifest structs (msgspec) ----

MANIFEST_VERSION = 3


class TaskRecord(msgspec.Struct, frozen=True):
    """The entry of one task in ``manifest.json``."""

    task_id: int
    kind: str
    units: float
    memory_bytes: int
    digest: str
    substrates: tuple[str, ...] = ()
    cell_indices: tuple[int, ...] = ()
    item_indices: tuple[int, ...] = ()
    formalisms: tuple[str | None, ...] = ()


class CESGroupRecord(msgspec.Struct, frozen=True):
    """What planning found for one substrate, version of IIT and candidate system."""

    label: str | int
    formalism: str | None
    subset: tuple[int, ...]
    partition_scheme: str
    mechanism_partition_scheme: str
    mechanisms_admitted: int
    mechanisms_connected: int
    system_solver: str | None = None
    units: float = 0.0


class CampaignManifest(msgspec.Struct, frozen=True):
    """The contents of ``manifest.json``: the tasks, axes and settings of a campaign.

    Read it from :attr:`.Campaign.manifest`.

    Attributes
    ----------
    kind : {"sweep", "ces", "map"}
        The kind of campaign.
    pyphi_version : str
        The version of PyPhi that planned the campaign. Every task has to run
        under the same version.
    created : str
        When the directory was written, in ISO 8601 format (UTC).
    active_version : str
        The version of IIT in the configuration that was active at planning.
    config_overrides : dict
        That configuration.
    tasks : tuple of TaskRecord
        The tasks, in order of their number.
    cells : tuple
        The ``(label, formalism, subset, state)`` cells of a sweep or ``ces``
        campaign. The formalism is None for the active configuration.
    skipped_cells : tuple
        The cells of a ``ces`` campaign that were left out because the substrate
        cannot reach their state.
    n_items : int
        The number of items of a map.
    """

    kind: Literal["sweep", "ces", "map"]
    pyphi_version: str
    created: str
    active_version: str
    config_overrides: dict[str, Any]
    config_digests: dict[str, str]
    tasks: tuple[TaskRecord, ...]
    manifest_version: int = MANIFEST_VERSION
    substrate_labels: tuple[str | int, ...] = ()
    substrate_digests: dict[str, str] = msgspec.field(default_factory=dict)
    has_resolution_states: bool = False
    collection_digests: dict[str, str] = msgspec.field(default_factory=dict)
    # Sweep / CES cell metadata
    cells: tuple[
        tuple[str | int, str | None, tuple[int, ...], tuple[int, ...]], ...
    ] = ()
    skipped_cells: tuple[
        tuple[str | int, str | None, tuple[int, ...], tuple[int, ...]], ...
    ] = ()
    compute: str | None = None
    compute_ref: str | None = None
    congruent: bool = True
    has_scope: bool = False
    skip_uncomputable: bool = False
    weights: tuple[float, ...] = ()
    capped: tuple[bool, ...] = ()
    # CES sharding metadata
    ces_compute: str = "ces"
    sia_mode: str | None = None
    ordering: str | None = None
    groups: tuple[CESGroupRecord, ...] = ()
    # Map metadata
    fn_ref: str | None = None
    n_items: int = 0
    shared_digest: str | None = None
    # Packing & resource defaults
    jobs: int | None = None
    units_per_job: float | None = None
    infeasible_threshold: float = 1e9
    request_memory: str = "4GB"


# ---- inspection & report models ----


@dataclass(frozen=True)
class CampaignStatus(Displayable, ToPandasMixin):
    """Which tasks of a campaign are done, failed or pending.

    Returned by :meth:`.Campaign.status`, :meth:`.Campaign.sync` and
    :meth:`.Campaign.run`. It describes the directory at that moment and doesn't
    change afterwards.

    Attributes
    ----------
    directory : str
        The campaign directory.
    n_tasks : int
        The number of tasks.
    n_cells : int
        The number of cells, or of items if the campaign is a map.
    done : tuple of int
        The tasks that have been completed. A cell that was skipped because its
        state is unreachable counts as completed.
    failed : tuple of int
        The tasks with an error in at least one cell or item. This includes
        tasks whose output file is damaged or doesn't belong to the campaign,
        for example because the task ran with other inputs.
    pending : tuple of int
        The tasks without a complete output.
    total_units : float
        The estimated cost of all the tasks together, in work units.
    """

    directory: str
    n_tasks: int
    n_cells: int
    done: tuple[int, ...]
    failed: tuple[int, ...]
    pending: tuple[int, ...]
    total_units: float

    @property
    def complete(self) -> bool:
        """Whether every task has been completed without an error."""
        return len(self.done) == self.n_tasks and not self.failed and not self.pending

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "n_tasks": self.n_tasks,
            "n_cells": self.n_cells,
            "done": len(self.done),
            "failed": len(self.failed),
            "pending": len(self.pending),
            "total_units": self.total_units,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Directory", self.directory),
            Row("Tasks", str(self.n_tasks)),
            Row("Items / Cells", str(self.n_cells)),
            Row("Done", str(len(self.done))),
            Row("Failed", str(len(self.failed))),
            Row("Pending", str(len(self.pending))),
            Row("Total work units", f"{self.total_units:.3g}"),
        ]
        return Description(
            title="CampaignStatus",
            subtitle=f"{len(self.done)}/{self.n_tasks} tasks done",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"CampaignStatus(done={len(self.done)}/{self.n_tasks}, "
                f"failed={len(self.failed)}, pending={len(self.pending)})"
            ),
        )


@dataclass(frozen=True)
class ScopeReport(Displayable, ToPandasMixin):
    """What a cause-effect campaign covered, and which bounds follow from it.

    Returned by :meth:`.Campaign.scope_report` after the campaign is collected.

    Attributes
    ----------
    mechanisms_computed : int
        The mechanisms whose distinctions are settled, including those that are
        not connected and therefore have φ = 0.
    mechanisms_admitted : int
        The mechanisms that the scope allows. When the campaign is complete,
        this equals ``mechanisms_computed``.
    mechanisms_connected : int
        Those of them that have candidate purviews and were given to tasks.
    mechanisms_possible : int
        All the mechanisms of the system, 2ⁿ − 1 for *n* units.
    missing_groups : tuple of str
        What was not completed: ``"mechanism:(0, 1)"`` for the mechanism of units
        0 and 1, and ``"sia"`` for φₛ. Empty unless the collection was partial.
    sum_phi_r_lower : float or None
        A lower bound on Σφ_r of the full structure in the same specified state.
        None if what was computed doesn't establish one.
    sum_phi_r_upper : float or None
        An upper bound on Σφ_r of the distinctions that were computed, not of
        the full structure.
    big_phi_upper : float or None
        An upper bound on Φ of the distinctions that were computed, not of the
        full structure.
    sia_mode : str
        Where φₛ came from: ``"whole"`` (one task), ``"shards"`` (several
        tasks), ``"precomputed"`` (given by the user), or ``"none"`` (not
        computed).
    sum_phi_r_observed : float or None
        Σφ_r of the relations in the collected structure. None if only
        distinctions were computed.
    resolved_distinctions : int or None
        The number of distinctions in the result.
    upper_target : str
        What the upper bounds are about. Always ``"computed_distinctions"``.
    """

    mechanisms_computed: int
    mechanisms_admitted: int
    mechanisms_connected: int
    mechanisms_possible: int
    missing_groups: tuple[str, ...]
    sum_phi_r_lower: float | None
    sum_phi_r_upper: float | None
    big_phi_upper: float | None
    sia_mode: str
    sum_phi_r_observed: float | None = None
    resolved_distinctions: int | None = None
    upper_target: str = "computed_distinctions"

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "mechanisms_computed": self.mechanisms_computed,
            "mechanisms_admitted": self.mechanisms_admitted,
            "mechanisms_connected": self.mechanisms_connected,
            "mechanisms_possible": self.mechanisms_possible,
            "missing_groups": len(self.missing_groups),
            "resolved_distinctions": self.resolved_distinctions,
            "sum_phi_r_observed": self.sum_phi_r_observed,
            "sum_phi_r_lower": self.sum_phi_r_lower,
            "upper_target": self.upper_target,
            "sum_phi_r_upper": self.sum_phi_r_upper,
            "big_phi_upper": self.big_phi_upper,
            "sia_mode": self.sia_mode,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Mechanisms computed", str(self.mechanisms_computed)),
            Row("Mechanisms admitted by scope", str(self.mechanisms_admitted)),
            Row("Mechanisms connected (scheduled)", str(self.mechanisms_connected)),
            Row("Mechanisms possible", str(self.mechanisms_possible)),
            Row("Missing groups", str(len(self.missing_groups))),
            Row("Resolved distinctions", self.resolved_distinctions),
            Row("Σφ_r collected", self.sum_phi_r_observed),
            Row(
                "Full Σφ_r lower bound",
                "—" if self.sum_phi_r_lower is None else f"{self.sum_phi_r_lower:.6g}",
            ),
            Row(
                "Collected Σφ_r upper bound",
                "—" if self.sum_phi_r_upper is None else f"{self.sum_phi_r_upper:.6g}",
            ),
            Row(
                "Collected Φ upper bound",
                "—" if self.big_phi_upper is None else f"{self.big_phi_upper:.6g}",
            ),
            Row("SIA mode", self.sia_mode),
        ]
        return Description(
            title="ScopeReport",
            subtitle=(
                f"{self.mechanisms_computed}/{self.mechanisms_admitted} "
                "admitted mechanisms computed"
            ),
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"ScopeReport(computed={self.mechanisms_computed}, "
                f"admitted={self.mechanisms_admitted}, "
                f"connected={self.mechanisms_connected})"
            ),
        )


@dataclass(frozen=True)
class TaskError(Displayable, ToPandasMixin):
    """The error that stopped a task, or one cell or item of it.

    Returned by :meth:`.Campaign.errors`.

    Attributes
    ----------
    task_id : int
        The number of the task.
    entry_index : int
        The position of the cell or item within the task. It is 0 if the whole
        task failed.
    kind : str
        The kind of task.
    traceback : str
        The full traceback, as text. If an output file can't be used, a
        sentence says why.
    """

    task_id: int
    entry_index: int
    kind: str
    traceback: str

    @property
    def summary_line(self) -> str:
        """The last line of the traceback, which usually names the exception."""
        lines = [line.strip() for line in self.traceback.splitlines() if line.strip()]
        return lines[-1] if lines else "(empty traceback)"

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "entry_index": self.entry_index,
            "kind": self.kind,
            "summary": self.summary_line,
            "traceback": self.traceback,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        return Description(
            title=f"TaskError (task {self.task_id}, entry {self.entry_index})",
            subtitle=self.summary_line,
            sections=(
                Section(
                    rows=(
                        Row("Task", str(self.task_id)),
                        Row("Entry", str(self.entry_index)),
                        Row("Kind", self.kind),
                        Row("Error", self.summary_line),
                    )
                ),
            ),
            compact=f"TaskError(task={self.task_id}, error={self.summary_line!r})",
        )


@dataclass(frozen=True)
class CalibrationResult(Displayable, ToPandasMixin):
    """How much CPU time a work unit took in the completed tasks of a campaign.

    Returned by :meth:`.Campaign.calibrate`. Pass the value of
    :meth:`units_for_runtime` as ``units_per_job`` when planning the next
    campaign.

    Attributes
    ----------
    seconds_per_unit : float
        The total CPU time divided by the total work units.
    reference_seconds_per_unit : float
        The value that PyPhi's estimates use,
        :data:`pyphi.cost.SECONDS_PER_UNIT`.
    ratio_to_reference : float
        ``seconds_per_unit`` divided by the reference. Above 1, tasks take
        longer than PyPhi estimates.
    n_tasks : int
        The number of completed tasks that were measured.
    total_cpu_s : float
        Their CPU time, in seconds.
    total_units : float
        Their estimated cost, in work units.
    by_payload_kind : dict
        The median CPU seconds for each work unit, by the kind of work.
    """

    seconds_per_unit: float
    reference_seconds_per_unit: float
    ratio_to_reference: float
    n_tasks: int
    total_cpu_s: float
    total_units: float
    by_payload_kind: dict[str, float]

    def units_for_runtime(self, seconds: float) -> float:
        """Return the number of work units that take about a given CPU time.

        Parameters
        ----------
        seconds : float
            The CPU time that one task should take.

        Returns
        -------
        float
            The value to pass as ``units_per_job``.
        """
        return seconds / self.seconds_per_unit

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "seconds_per_unit": self.seconds_per_unit,
            "reference_seconds_per_unit": self.reference_seconds_per_unit,
            "ratio_to_reference": self.ratio_to_reference,
            "n_tasks": self.n_tasks,
            "total_cpu_s": self.total_cpu_s,
            "total_units": self.total_units,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Empirical s / unit", f"{self.seconds_per_unit:.4g}"),
            Row("Reference s / unit", f"{self.reference_seconds_per_unit:.4g}"),
            Row("Ratio to reference", f"{self.ratio_to_reference:.2f}×"),
            Row("Calibrated tasks", str(self.n_tasks)),
            Row("Total CPU time", f"{self.total_cpu_s:.3g} s"),
            Row("Total work units", f"{self.total_units:.3g}"),
        ]
        for kind, rate in sorted(self.by_payload_kind.items()):
            rows.append(Row(f"  {kind} s / unit", f"{rate:.4g}"))
        return Description(
            title="CalibrationResult",
            subtitle=(
                f"{self.seconds_per_unit:.3g} s/unit "
                f"({self.ratio_to_reference:.2f}× ref)"
            ),
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"CalibrationResult(seconds_per_unit={self.seconds_per_unit:.3g}, "
                f"n_tasks={self.n_tasks})"
            ),
        )
