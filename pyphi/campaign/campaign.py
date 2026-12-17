"""First-class :class:`Campaign` handle for planning, running, and collecting work."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import Literal

import pandas as pd

from pyphi.campaign.backends import CampaignBackend
from pyphi.campaign.backends import LocalBackend
from pyphi.campaign.backends import resolve_backend
from pyphi.campaign.collector import calibrate_metrics
from pyphi.campaign.collector import collect as _collect
from pyphi.campaign.collector import collect_errors
from pyphi.campaign.collector import collect_metrics
from pyphi.campaign.collector import collect_one as _collect_one
from pyphi.campaign.collector import scope_report as _scope_report
from pyphi.campaign.collector import scope_reports as _scope_reports
from pyphi.campaign.models import CalibrationResult
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import ScopeReport
from pyphi.campaign.models import TaskError
from pyphi.campaign.plan import CampaignPlan
from pyphi.campaign.plan import plan_ces
from pyphi.campaign.plan import plan_map
from pyphi.campaign.plan import plan_sweep
from pyphi.campaign.store import inspect_status
from pyphi.campaign.store import load_manifest
from pyphi.campaign.store import sync_directory
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.scope import CESScope
from pyphi.sweeps import SweepResult

__all__ = ["Campaign"]


class Campaign(Displayable, ToPandasMixin):
    """Live handle to a materialized PyPhi campaign directory.

    Plan a new campaign with :meth:`Campaign.sweep`, :meth:`Campaign.ces`, or
    :meth:`Campaign.map`, inspect the returned :class:`CampaignPlan`, and call
    :meth:`CampaignPlan.write` to materialize a directory and obtain a
    ``Campaign`` instance. Open an existing directory with
    :meth:`Campaign.open`.
    """

    def __init__(self, directory: Path | str) -> None:
        self._directory = Path(directory)
        self._manifest = load_manifest(self._directory)

    # ---- constructors ----

    @classmethod
    def open(cls, directory: Path | str) -> Campaign:
        """Open an existing campaign directory."""
        return cls(directory)

    @classmethod
    def sweep(
        cls,
        substrates: Any,
        *,
        states: Any,
        subsets: Any = "full",
        formalisms: Any = None,
        compute: Any = "sia",
        scope: CESScope | None = None,
        congruent: bool = True,
        on_unreachable: str | None = None,
        jobs: int | None = None,
        units_per_job: float | None = None,
        infeasible_threshold: float = 1e9,
        strict: bool = False,
        request_memory: str = "4GB",
    ) -> CampaignPlan:
        """Plan a whole-cell sweep campaign (returns a dry-run :class:`CampaignPlan`)."""
        return plan_sweep(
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

    @classmethod
    def ces(
        cls,
        substrates: Any,
        *,
        states: Any,
        subsets: Any = "full",
        formalisms: Any = None,
        scope: CESScope | None = None,
        compute: Literal["ces", "distinctions"] = "ces",
        congruent: bool = True,
        on_unreachable: str | None = None,
        units_per_job: float | None = None,
        limit: int = 100_000_000,
        workloads: dict[tuple[int, ...], Any] | None = None,
        sia: Any = None,
        resolution_state: Any = None,
        ordering: str | None = None,
        infeasible_threshold: float = 1e9,
        strict: bool = False,
        request_memory: str = "4GB",
    ) -> CampaignPlan:
        """Plan a sharded CES or distinctions campaign (returns ``CampaignPlan``)."""
        return plan_ces(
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

    @classmethod
    def map(
        cls,
        fn: Any,
        items: Iterable[Any],
        *,
        shared: Mapping[str, Any] | None = None,
        weights: Iterable[float] | None = None,
        jobs: int | None = None,
        units_per_job: float | None = None,
        infeasible_threshold: float = 1e9,
        strict: bool = False,
        request_memory: str = "4GB",
    ) -> CampaignPlan:
        """Plan a general checkpointed distributed map (returns ``CampaignPlan``)."""
        return plan_map(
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

    # ---- properties ----

    @property
    def directory(self) -> Path:
        """Root directory of this campaign."""
        return self._directory

    @property
    def manifest(self) -> CampaignManifest:
        """Immutable manifest loaded from ``manifest.json``."""
        return self._manifest

    @property
    def kind(self) -> Literal["sweep", "ces", "map"]:
        """Campaign kind: ``'sweep'``, ``'ces'``, or ``'map'``."""
        return self._manifest.kind

    @property
    def n_tasks(self) -> int:
        """Total number of tasks in this campaign."""
        return len(self._manifest.tasks)

    @property
    def n_cells(self) -> int:
        """Total number of cells (sweep/CES) or items (map)."""
        if self._manifest.kind == "map":
            return self._manifest.n_items
        return (
            len(self._manifest.cells)
            if self._manifest.cells
            else len(self._manifest.tasks)
        )

    # ---- lifecycle methods ----

    def status(self) -> CampaignStatus:
        """Return a strictly read-only snapshot of task completion states."""
        return inspect_status(self._directory, manifest=self._manifest)

    def sync(self, *, write_remaining_file: bool = True) -> CampaignStatus:
        """Atomically promote incoming transfers and refresh ``remaining.txt``."""
        result = sync_directory(
            self._directory,
            manifest=self._manifest,
            write_remaining_file=write_remaining_file,
        )
        assert isinstance(result, CampaignStatus)
        return result

    def stage(self, backend: CampaignBackend | str) -> list[Path]:
        """Generate scheduler submission artifacts for ``backend``."""
        resolved = resolve_backend(backend)
        return list(resolved.stage(self))

    def run(
        self,
        backend: CampaignBackend | str | None = None,
        *,
        task_ids: Sequence[int] | None = None,
        workers: int | None = None,
        mode: Literal["process", "thread", "sequential"] = "process",
        progress: bool = True,
    ) -> CampaignStatus:
        """Execute remaining (or explicit ``task_ids``) tasks on ``backend``.

        Defaults to :class:`LocalBackend` when ``backend`` is omitted or
        ``"local"``. For batch schedulers such as :class:`HTCondorBackend` or
        :class:`SlurmBackend`, call :meth:`stage` or :meth:`submit` instead.
        """
        if backend is None or (
            isinstance(backend, str) and backend.strip().lower() == "local"
        ):
            resolved: Any = LocalBackend(workers=workers, mode=mode, progress=progress)
        else:
            resolved = resolve_backend(backend)
        run_fn = getattr(resolved, "run", None)
        if run_fn is None:
            raise TypeError(
                f"backend {resolved.name!r} is a batch scheduler backend; "
                "use campaign.stage(backend) or campaign.submit(backend) instead"
            )
        return run_fn(self, task_ids=task_ids)

    def submit(self, backend: CampaignBackend | str) -> str:
        """Stage and submit this campaign to a batch scheduler backend."""
        resolved = resolve_backend(backend)
        submit_fn = getattr(resolved, "submit", None)
        if submit_fn is None:
            raise TypeError(
                f"backend {resolved.name!r} executes directly; "
                "use campaign.run(backend) instead"
            )
        return submit_fn(self)

    # ---- inspection & collection ----

    def errors(self) -> list[TaskError]:
        """Return structured :class:`TaskError` entries for all failed tasks."""
        return collect_errors(self._directory)

    def metrics(self) -> pd.DataFrame:
        """Return per-task runtime, memory, work-unit, and cache metrics."""
        return collect_metrics(self._directory)

    def calibrate(self) -> CalibrationResult:
        """Derive empirical ``seconds_per_unit`` from completed task outputs."""
        return calibrate_metrics(self._directory)

    def collect(
        self,
        *,
        partial: bool = False,
        sia: Any = None,
        resolution_state: Any = None,
    ) -> SweepResult | list[Any]:
        """Reassemble all outputs in one pass (``SweepResult`` or ``list``)."""
        return _collect(
            self._directory,
            partial=partial,
            sia=sia,
            resolution_state=resolution_state,
        )

    def collect_one(
        self,
        *,
        partial: bool = False,
        sia: Any = None,
        resolution_state: Any = None,
    ) -> Any:
        """Collect a single-cell / single-item campaign and unwrap its sole result."""
        return _collect_one(
            self._directory,
            partial=partial,
            sia=sia,
            resolution_state=resolution_state,
        )

    def scope_reports(self) -> dict[tuple[Any, ...], ScopeReport]:
        """Return all per-cell :class:`ScopeReport` records from :meth:`collect`."""
        return _scope_reports(self._directory)

    def scope_report(self) -> ScopeReport:
        """Return the sole :class:`ScopeReport` for a single-cell CES campaign."""
        return _scope_report(self._directory)

    def _pandas_record(self) -> dict[str, Any]:
        return {"kind": self.kind, **self.status()._pandas_record()}

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        st = self.status()
        rows = [
            Row("Directory", str(self._directory)),
            Row("Kind", self.kind),
            Row("Tasks", f"{len(st.done)}/{st.n_tasks} done"),
            Row("Items / Cells", str(self.n_cells)),
            Row("Failed", str(len(st.failed))),
            Row("Pending", str(len(st.pending))),
        ]
        if st.incoming:
            rows.append(Row("Incoming (unsynced)", str(len(st.incoming))))
        rows.append(Row("Total work units", f"{st.total_units:.3g}"))
        return Description(
            title="Campaign",
            subtitle=f"{self.kind} ({len(st.done)}/{st.n_tasks} tasks done)",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"Campaign({self._directory}, kind={self.kind!r}, "
                f"done={len(st.done)}/{st.n_tasks})"
            ),
        )
