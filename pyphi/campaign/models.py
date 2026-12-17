"""Typed data models for batch and sharded PyPhi campaigns.

Every task file, output document, stride summary, manifest, and inspection
report is represented by an immutable dataclass or :class:`msgspec.Struct`
so planning, execution, storage, backends, and collection share one explicit
contract.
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
    """Whole-mechanism shard: evaluate a batch of mechanisms end to end."""

    mechanisms: tuple[tuple[int, ...], ...]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["mechanisms"]:
        return "mechanisms"


@dataclass(frozen=True)
class PurviewRangeShardSpec:
    """Purview-range shard: evaluate a slice of purviews for one mechanism."""

    mechanism: tuple[int, ...]
    direction: str
    purviews: tuple[tuple[int, ...], ...]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["purview_range"]:
        return "purview_range"


@dataclass(frozen=True)
class PartitionStrideShardSpec:
    """Mechanism partition-stride shard: evaluate stride ``i`` of ``k``."""

    mechanism: tuple[int, ...]
    direction: str
    purview: tuple[int, ...]
    stride: tuple[int, int]
    units: float = 0.0
    memory_bytes: int = 0

    @property
    def payload_kind(self) -> Literal["partition_stride"]:
        return "partition_stride"


@dataclass(frozen=True)
class SIAShardSpec:
    """System irreducibility shard: either a whole-SIA solver run or a stride."""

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
        return "whole_sia" if self.mode == "whole" else "sia_stride"


type CESShardSpec = (
    MechanismsShardSpec | PurviewRangeShardSpec | PartitionStrideShardSpec
)
type ShardSpec = CESShardSpec | SIAShardSpec


# ---- Stride summaries ----


@dataclass(frozen=True)
class RunnerCandidate:
    """Compact candidate retained by an SIA stride for exact runner-up merging."""

    index: int
    phi: float
    normalized_phi: float
    partition: Any


@dataclass(frozen=True)
class StrideSummary:
    """Cross-stride merge metadata for one partition sweep.

    Captures exact stride identity, local tie indices, selectable tie/prefix
    contenders, the two lowest normalized-φ scores (sufficient for exact
    cross-stride ``partition_margin``), optional earliest zero-φ ``stop_index``,
    and ``runner_candidates`` for exact SIA ``runner_up`` selection. The score
    pair has fixed size. Ties and prefix contenders can grow with the number
    of partitions evaluated.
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
    """One batch job of sweep cells sharing a campaign's configuration.

    ``config_overrides`` is the preparing session's configuration in override
    form (JSON-compatible); the runner installs it beneath each cell's
    formalism preset. ``compute`` names a built-in computation (``"full"``
    for the full analysis); ``compute_ref`` is a ``"module:qualname"``
    reference used when the computation is a callable.
    """

    task_id: int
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
    """Shared keyword arguments serialized once for a :class:`MapTask` campaign."""

    kwargs: dict[str, Any]


@dataclass(frozen=True)
class MapTask:
    """One batch job applying an importable callable to serialized items."""

    task_id: int
    fn_ref: str
    config_overrides: dict[str, Any]
    item_indices: tuple[int, ...]
    items: tuple[Any, ...]
    has_shared: bool = False
    kind: Literal["map_items"] = "map_items"


@dataclass(frozen=True)
class CESShardTask:
    """One shard of a scoped cause-effect or distinctions computation."""

    task_id: int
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
    """One system irreducibility task: a whole solver call or partition stride."""

    task_id: int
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
    """One item's outcome: ``ok`` (with result), ``skipped``, or ``error``."""

    status: Literal["ok", "skipped", "error"]
    result: Any | None = None
    traceback: str | None = None
    summary: StrideSummary | None = None


@dataclass(frozen=True)
class CampaignTaskOutput:
    """A task's per-item outcomes, aligned 1:1 with the task's inputs.

    ``metrics`` records observed execution cost (``wall_s``, ``cpu_s``,
    ``cache_hits``, ``cache_misses``, ``cache_evictions``, digests, and
    planned ``units`` / ``memory_bytes`` / ``payload_kind``) so a campaign's
    outputs recalibrate :data:`pyphi.cost.SECONDS_PER_UNIT` for the hardware
    it ran on.
    """

    task_id: int
    pyphi_version: str
    entries: tuple[CellOutput, ...]
    metrics: dict[str, Any] | None = None


class MissingResult(Enum):
    """Placeholder for an unavailable item in a partial map result."""

    MISSING = "missing"


MISSING = MissingResult.MISSING

# ---- versioned manifest structs (msgspec) ----

MANIFEST_VERSION = 2


class TaskRecord(msgspec.Struct, frozen=True):
    """Per-task entry in ``manifest.json`` across all campaign kinds."""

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
    """Per-(substrate, formalism, subset) planning metadata for a CES campaign."""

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
    """Typed, versioned ``manifest.json`` schema for every campaign kind."""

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
    """Read-only snapshot of a campaign's task states."""

    directory: str
    n_tasks: int
    n_cells: int
    done: tuple[int, ...]
    failed: tuple[int, ...]
    pending: tuple[int, ...]
    total_units: float
    incoming: tuple[int, ...] = ()

    @property
    def complete(self) -> bool:
        """Whether every task has finished without error."""
        return len(self.done) == self.n_tasks and not self.failed and not self.pending

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "n_tasks": self.n_tasks,
            "n_cells": self.n_cells,
            "done": len(self.done),
            "failed": len(self.failed),
            "pending": len(self.pending),
            "incoming": len(self.incoming),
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
        ]
        if self.incoming:
            rows.append(Row("Incoming (unsynced)", str(len(self.incoming))))
        rows.append(Row("Total work units", f"{self.total_units:.3g}"))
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
    """What a scoped CES campaign computed, excluded, and certifies.

    ``mechanisms_admitted`` is the exact combinatorial count of mechanisms
    matching the scope; ``mechanisms_connected`` is the subset with
    non-empty connectivity-pruned candidate purviews scheduled into shards.
    Disconnected mechanisms are mathematically proven reducible (φ = 0), so
    a complete campaign resolves all ``mechanisms_admitted`` mechanisms
    (``mechanisms_computed == mechanisms_admitted``).

    ``sum_phi_r_observed`` is the sum of the collected relations.
    ``sum_phi_r_lower`` is present only when it also bounds the full
    result for the same system and specified state.
    ``sum_phi_r_upper`` and ``big_phi_upper`` apply only to the measured
    distinctions.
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
    """Structured failure record for one errored task entry."""

    task_id: int
    entry_index: int
    kind: str
    traceback: str

    @property
    def summary_line(self) -> str:
        """Last non-empty line of the traceback (typically the exception)."""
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
    """Empirical CPU-seconds-per-work-unit calibration derived from task outputs."""

    seconds_per_unit: float
    reference_seconds_per_unit: float
    ratio_to_reference: float
    n_tasks: int
    total_cpu_s: float
    total_units: float
    by_payload_kind: dict[str, float]

    def units_for_runtime(self, seconds: float) -> float:
        """Return a ``units_per_job`` budget calibrated to ``seconds`` on this host."""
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
