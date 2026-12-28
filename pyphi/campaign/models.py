"""The task files, output files, manifest and reports of campaigns.

:class:`CampaignStatus`, :class:`ScopeReport`, :class:`TaskError` and
:class:`CalibrationResult` are what a user receives from a
:class:`~pyphi.campaign.Campaign`. The other classes describe the contents of a
campaign directory.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any
from typing import ClassVar
from typing import Literal

import msgspec

from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_duration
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
    "CampaignTaskOutput",
    "Cell",
    "CellOutput",
    "Label",
    "MapSharedPayload",
    "MapTask",
    "MechanismsShardSpec",
    "PartitionRangeShardSpec",
    "PurviewRangeShardSpec",
    "SIAShardSpec",
    "ScopeReport",
    "SweepTask",
    "TaskError",
    "TaskRecord",
]

Label = str | bool | int | float
"""The label of a substrate."""

Cell = tuple[Label, str | None, tuple[int, ...], tuple[int, ...]]
"""One row of a table: the label of the substrate, the version of IIT or None for the
active configuration, the candidate system and the state, as indices."""

# ---- the parts of a cause-effect structure that one task can compute ----


@dataclass(frozen=True)
class MechanismsShardSpec:
    """A task that evaluates a group of whole mechanisms."""

    kind: ClassVar = "mechanisms"

    mechanisms: tuple[tuple[int, ...], ...]
    seconds: float = 0.0
    memory_bytes: int = 0


@dataclass(frozen=True)
class PurviewRangeShardSpec:
    """A task that finds the best of some of the purviews of one mechanism."""

    kind: ClassVar = "purview_range"

    mechanism: tuple[int, ...]
    direction: str
    purviews: tuple[tuple[int, ...], ...]
    seconds: float = 0.0
    memory_bytes: int = 0


@dataclass(frozen=True)
class PartitionRangeShardSpec:
    """A task that evaluates some of the partitions of one mechanism and purview.

    ``partitions`` has the number of the first one, counted from 0, and that of the
    first one after them. The latter is None in the task that goes to the end.
    """

    kind: ClassVar = "partition_range"

    mechanism: tuple[int, ...]
    direction: str
    purview: tuple[int, ...]
    partitions: tuple[int, int | None]
    seconds: float = 0.0
    memory_bytes: int = 0


@dataclass(frozen=True)
class SIAShardSpec:
    """A task that finds φₛ, or evaluates some of the partitions of the system.

    ``partitions`` is None if the task finds φₛ by itself. Otherwise it is given as
    for :class:`PartitionRangeShardSpec`.
    """

    partitions: tuple[int, int | None] | None = None
    seconds: float = 0.0
    memory_bytes: int = 0

    @property
    def kind(self) -> Literal["whole_sia", "sia_range"]:
        """The kind of work, as counted by :meth:`.CampaignPlan.task_kinds`."""
        return "whole_sia" if self.partitions is None else "sia_range"


type CESShardSpec = (
    MechanismsShardSpec | PurviewRangeShardSpec | PartitionRangeShardSpec | SIAShardSpec
)


# ---- task payloads ----


@dataclass(frozen=True)
class SweepTask:
    """A task that computes some of the cells of a sweep.

    ``config_overrides`` is the configuration that was active when the campaign
    was planned. The preset of each cell's version of IIT is applied on top of
    it. ``compute`` is the name of a computation (``"full"`` for the full
    analysis), and ``compute_ref`` is ``"module:name"`` for a callable.
    """

    kind: ClassVar = "sweep_cells"

    task_id: int
    pyphi_version: str
    compute: str | None
    compute_ref: str | None
    config_overrides: dict[str, Any]
    cells: tuple[Cell, ...]
    skip_uncomputable: bool
    scope: CESScope | None = None


@dataclass(frozen=True)
class MapSharedPayload:
    """The keyword arguments that every call in a map campaign shares."""

    kwargs: dict[str, Any]


@dataclass(frozen=True)
class MapTask:
    """A task that calls the function of a map campaign on some of the items."""

    kind: ClassVar = "map_items"

    task_id: int
    pyphi_version: str
    fn_ref: str
    config_overrides: dict[str, Any]
    item_indices: tuple[int, ...]
    items: tuple[Any, ...]
    has_shared: bool = False


@dataclass(frozen=True)
class CESShardTask:
    """A task that computes a part of one cause-effect structure.

    ``spec`` says which part.
    """

    task_id: int
    pyphi_version: str
    substrate_label: Label
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    scope: CESScope
    config_overrides: dict[str, Any]
    formalism: str | None
    spec: CESShardSpec


type AnyCampaignTask = SweepTask | MapTask | CESShardTask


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


@dataclass(frozen=True)
class CampaignTaskOutput:
    """The contents of a task's output file: one outcome for each of its inputs.

    ``metrics`` has the running time and cache use, for :meth:`.Campaign.metrics`,
    and checksums of what the task was run with.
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

MANIFEST_VERSION = 5


class TaskRecord(msgspec.Struct, frozen=True):
    """The entry of one task in ``manifest.json``.

    ``kind`` is one of those that :meth:`.CampaignPlan.task_kinds` lists, and
    ``digest`` the checksum of the task's input files. ``estimated_seconds`` is None if
    the time is unknown.
    """

    task_id: int
    kind: str
    estimated_seconds: float | None
    memory_bytes: int
    digest: str = ""
    cell_indices: tuple[int, ...] = ()
    item_indices: tuple[int, ...] = ()


class CESGroupRecord(msgspec.Struct, frozen=True):
    """What planning found for one substrate, version of IIT and candidate system."""

    label: Label
    formalism: str | None
    subset: tuple[int, ...]
    mechanisms_admitted: int
    mechanisms_connected: int
    system_solver: str | None = None
    estimated_seconds: float = 0.0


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
    active_version: str
    config_overrides: dict[str, Any]
    config_digests: dict[str, str]
    tasks: tuple[TaskRecord, ...]
    manifest_version: int = MANIFEST_VERSION
    # Set when the directory is written
    created: str = ""
    substrate_digests: dict[str, str] = {}
    file_digests: dict[str, str] = {}
    # Sweep / CES cell metadata
    cells: tuple[Cell, ...] = ()
    skipped_cells: tuple[Cell, ...] = ()
    compute: str | None = None
    compute_ref: str | None = None
    skip_uncomputable: bool = False
    # The estimated time of each cell, or of each item of a map, if it is known
    cell_seconds: tuple[float, ...] = ()
    # CES sharding metadata
    sia_mode: str = "none"
    groups: tuple[CESGroupRecord, ...] = ()
    # Map metadata
    fn_ref: str | None = None
    n_items: int = 0
    # Packing & resource defaults
    jobs: int | None = None
    seconds_per_job: float | None = None
    warn_above: float = 86_400
    request_memory: str = "4GB"

    @property
    def n_cells(self) -> int:
        """The number of cells, or of items if the campaign is a map."""
        return self.n_items if self.kind == "map" else len(self.cells)

    @property
    def estimated_seconds(self) -> float | None:
        """The estimated CPU time of all the tasks together, or None if it is unknown."""
        times = [record.estimated_seconds for record in self.tasks]
        known = [time for time in times if time is not None]
        return math.fsum(known) if len(known) == len(times) else None

    def task_cells(self, record: TaskRecord) -> list[Cell]:
        """Return the cells that a task computes, or helps to compute."""
        return [self.cells[index] for index in record.cell_indices]


# ---- inspection & report models ----


def format_estimate(seconds: float | None) -> str:
    """Return an estimated time as text, such as ``"about 2.5 hours"``."""
    return "unknown" if seconds is None else f"about {format_duration(seconds)}"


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
        The tasks without a complete output. If an output file was cut off, for
        example because the disk was full, its task is pending too.
    estimated_seconds : float or None
        The estimated CPU time of all the tasks together, including those that are done.
        None if it is unknown (see :attr:`.CampaignPlan.estimated_seconds`).
    """

    directory: str
    n_tasks: int
    n_cells: int
    done: tuple[int, ...]
    failed: tuple[int, ...]
    pending: tuple[int, ...]
    estimated_seconds: float | None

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
            "estimated_seconds": self.estimated_seconds,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Directory", self.directory),
            Row("Tasks", str(self.n_tasks)),
            Row("Items / Cells", str(self.n_cells)),
            Row("Done", str(len(self.done))),
            Row("Failed", str(len(self.failed))),
            Row("Pending", str(len(self.pending))),
            Row("Estimated CPU time", format_estimate(self.estimated_seconds)),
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
    """How the CPU time of a campaign's completed tasks compares with the estimate.

    Returned by :meth:`.Campaign.calibrate`.

    Attributes
    ----------
    ratio : float
        How many times as long as estimated the tasks took together. For tasks of about
        an hour on the same machines, plan the next campaign with
        ``seconds_per_job=3600 / ratio``.
    by_kind : dict
        The median of this ratio over the tasks of each kind.
    n_tasks : int
        The number of tasks that were compared.
    cpu_seconds : float
        Their CPU time.
    estimated_seconds : float
        Their estimated CPU time.
    """

    ratio: float
    by_kind: dict[str, float]
    n_tasks: int
    cpu_seconds: float
    estimated_seconds: float

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "ratio": self.ratio,
            "n_tasks": self.n_tasks,
            "cpu_seconds": self.cpu_seconds,
            "estimated_seconds": self.estimated_seconds,
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = (
            Row("Tasks", str(self.n_tasks)),
            Row("CPU time", format_duration(self.cpu_seconds)),
            Row("Estimated CPU time", format_duration(self.estimated_seconds)),
        )
        kinds = sorted(self.by_kind.items())
        return Description(
            title="CalibrationResult",
            subtitle=f"{self.ratio:.3g} times as long as estimated",
            sections=(
                Section(rows=rows),
                Section(
                    label="CPU time / estimate, by kind of task (median)",
                    rows=tuple(Row(kind, f"{ratio:.3g}") for kind, ratio in kinds),
                ),
            ),
            compact=f"CalibrationResult(ratio={self.ratio:.3g}, n_tasks={self.n_tasks})",
        )
