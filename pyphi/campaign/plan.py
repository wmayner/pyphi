"""Plan a campaign: decide its tasks and estimate their cost.

:func:`plan_sweep`, :func:`plan_ces` and :func:`plan_map` return a
:class:`CampaignPlan`, whose :meth:`~CampaignPlan.write` method creates the
campaign directory. They are available as :meth:`.Campaign.sweep`,
:meth:`.Campaign.ces` and :meth:`.Campaign.map`.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import replace
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

from pyphi import serialize
from pyphi.analysis import AnalysisRequest
from pyphi.analysis import _validate_congruent
from pyphi.campaign.integrity import check_packing
from pyphi.campaign.integrity import compute_arg
from pyphi.campaign.integrity import compute_spec
from pyphi.campaign.integrity import config_digests
from pyphi.campaign.integrity import execution_digest
from pyphi.campaign.integrity import file_digest
from pyphi.campaign.integrity import format_memory
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.integrity import validate_callable_ref
from pyphi.campaign.integrity import wire_overrides
from pyphi.campaign.models import AnyCampaignTask
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import Cell
from pyphi.campaign.models import CESGroupRecord
from pyphi.campaign.models import CESShardTask
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import SIAShardTask
from pyphi.campaign.models import SweepTask
from pyphi.campaign.models import TaskRecord
from pyphi.campaign.shards import _reserve_shards
from pyphi.campaign.shards import _state_reserve
from pyphi.campaign.shards import plan_ces_shards
from pyphi.campaign.shards import plan_sia_shards
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import save_manifest
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import task_filename
from pyphi.conf import config
from pyphi.conf._helpers import check_on_unreachable
from pyphi.cost import estimate_analysis
from pyphi.cost import mechanism_workloads
from pyphi.cost import runtime_seconds
from pyphi.cost import scoped_mechanism_count
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.models.pandas import ToPandasMixin
from pyphi.parallel.chunking import cost_balanced_partition
from pyphi.provenance import _pyphi_version
from pyphi.scope import AxisScope
from pyphi.scope import CESScope
from pyphi.scope import resolve_scope
from pyphi.sweeps import _UNREACHABLE
from pyphi.sweeps import _axis_values
from pyphi.sweeps import _cell_key
from pyphi.sweeps import _enumerate_cells
from pyphi.sweeps import _enumerates
from pyphi.sweeps import _formalism_preset
from pyphi.sweeps import _normalize_formalisms
from pyphi.sweeps import _normalize_substrates
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = [
    "CampaignPlan",
    "plan_ces",
    "plan_map",
    "plan_sweep",
]

_COUNT_LIMIT = 10_000_000
"""Steps to spend counting the work of one cell, which can take about a minute."""


def _pack(
    weights: list[float], jobs: int | None, units_per_job: float | None
) -> list[list[int]]:
    if jobs is not None and units_per_job is not None:
        raise ValueError("pass either jobs or units_per_job, not both")
    if units_per_job is not None:
        total = sum(weights)
        jobs = 1 if total <= 0 else max(1, math.ceil(total / units_per_job))
    if jobs is None:
        return [[i] for i in range(len(weights))]
    bins = cost_balanced_partition(weights, jobs)
    return [sorted(b) for b in bins]


def _cell_weights(
    cells: list[Cell],
    substrate_map: dict[Any, Any],
    compute_name: str | None,
    scope: CESScope | None,
    congruent: bool,
) -> tuple[list[float], list[bool], list[bool]]:
    """Estimate the work of each cell.

    Also return whether each estimate leaves out work that may be needed, and
    whether that is because counting stopped at :data:`_COUNT_LIMIT`.

    The work that is the same for every state is counted once for each version,
    subset and network of connections, since it doesn't depend on the
    probabilities. A check for each state then adds the work of extra partition
    searches, and of an unrestricted distinction search, when its intrinsic
    specification is tied.
    """
    from pyphi.system import System

    if compute_name is None:
        none = [False] * len(cells)
        return [1.0] * len(cells), none, none
    networks = {
        label: (
            substrate.cm.tobytes(),
            substrate.factored_tpm.alphabet_sizes,
            tuple(map(substrate.factored_tpm.parents, substrate.unit_indices)),
            tuple(substrate.unit_labels),
        )
        for label, substrate in substrate_map.items()
    }
    memo = {}
    weights, capped, uncounted = [], [], []
    for label, formalism, subset, state in cells:
        key = (networks[label], formalism, subset)
        with config.override(**_formalism_preset(formalism), progress_bars=False):
            if key not in memo:
                memo[key] = estimate_analysis(
                    substrate_map[label],
                    subset=subset,
                    compute=compute_arg(compute_name),
                    scope=scope,
                    congruent=congruent,
                    limit=_COUNT_LIMIT,
                )
            est = memo[key]
            weight, was_capped = est.total_units, est.capped
            uncounted.append(bool(est.walk_capped))
            if est.conditional_composition:
                try:
                    system = System.from_indices(
                        substrate_map[label], tuple(state), subset=subset
                    )
                except _UNREACHABLE:
                    # Keep the campaign's skip/error decision at execution.
                    pass
                else:
                    reserve = _state_reserve(
                        system, est, reuse=scope is None and est.compute in (None, "ces")
                    )
                    weight += reserve.extra_units(est)
                    was_capped |= reserve.capped
            weights.append(float(weight or est.mechanisms or 1))
            capped.append(was_capped)
    return weights, capped, uncounted


def _split_computable_cells(
    cells: list[Cell],
    substrate_map: dict[Any, Any],
    *,
    skip_uncomputable: bool,
) -> tuple[list[Any], list[Any]]:
    """Split cells into reachable cells and dynamically unreachable cells."""
    from pyphi.system import System

    computable: list[Any] = []
    skipped: list[Any] = []
    for cell in cells:
        label, formalism_, subset, state = cell
        with config.override(**_formalism_preset(formalism_), progress_bars=False):
            try:
                System.from_indices(substrate_map[label], tuple(state), subset=subset)
            except _UNREACHABLE:
                if not skip_uncomputable:
                    raise
                skipped.append(cell)
                continue
        computable.append(cell)
    return computable, skipped


def _validate_resolution_spec(spec: Any, cell: tuple[Any, ...]) -> None:
    from pyphi.direction import Direction

    try:
        cause = spec[Direction.CAUSE]
        effect = spec[Direction.EFFECT]
    except Exception:
        cause = effect = None
    if not (hasattr(cause, "state") and hasattr(effect, "state")):
        raise TypeError(
            f"resolution_state for cell {cell!r} must be a system state "
            "specification carrying CAUSE and EFFECT state specifications — "
            "the result of pyphi.formalism.iit4.system_intrinsic_specification — "
            f"not {type(spec).__name__}"
        )


def normalize_resolution_states(
    resolution_state: Any, cells: list[Any]
) -> dict[tuple[Any, ...], Any] | None:
    """Return one validated state specification for each cell, or None if none given.

    Parameters
    ----------
    resolution_state : optional
        The ``resolution_state`` argument of :meth:`.Campaign.ces`.
    cells : list
        The ``(label, formalism, subset, state)`` cells of the campaign.
    """
    if resolution_state is None:
        return None
    for label, formalism_, subset, state in cells:
        if (formalism_ or config.formalism.iit.version) == "IIT_3_0":
            raise ValueError(
                "resolution_state has no meaning under IIT 3.0, whose "
                "cause-effect structures have no congruence to resolve; cell "
                f"{(label, formalism_, tuple(subset), tuple(state))!r} is under "
                "IIT 3.0. Prepare IIT 3.0 cells in a campaign without it"
            )
    keys = [_cell_key(cell) for cell in cells]
    if isinstance(resolution_state, Mapping):
        state_keyed = all(
            isinstance(k, tuple) and all(isinstance(x, int) for x in k)
            for k in resolution_state
        )
        if state_keyed:
            for axis, values in (
                ("substrate", {k[0] for k in keys}),
                ("formalism", {k[1] for k in keys}),
                ("subset", {k[2] for k in keys}),
            ):
                if len(values) > 1:
                    raise ValueError(
                        f"a state-keyed resolution_state mapping is ambiguous "
                        f"when the {axis} axis is not a singleton; key the "
                        "mapping by full cell tuples "
                        "(label, formalism, subset, state) instead"
                    )
            label0, formalism0, subset0, _ = keys[0]
            lookup = {
                (label0, formalism0, subset0, tuple(state)): spec
                for state, spec in resolution_state.items()
            }
        else:
            lookup = {_cell_key(k): v for k, v in resolution_state.items()}
    elif callable(resolution_state):
        lookup = {}
        for key in keys:
            try:
                lookup[key] = resolution_state(key)
            except KeyError:
                raise ValueError(
                    f"resolution_state has no entry for cell {key!r}"
                ) from None
    else:
        if len(cells) > 1:
            raise ValueError(
                "a single resolution_state applies only to single-cell "
                "campaigns; pass a mapping keyed by cell tuple or state, "
                "or a callable cell -> specification"
            )
        lookup = {keys[0]: resolution_state}

    resolved: dict[tuple[Any, ...], Any] = {}
    for key in keys:
        if key not in lookup:
            raise ValueError(f"resolution_state has no entry for cell {key!r}")
        spec = lookup[key]
        _validate_resolution_spec(spec, key)
        resolved[key] = spec
    return resolved


@dataclass(frozen=True)
class _PlannedTask:
    task: AnyCampaignTask
    units: float
    memory_bytes: int
    substrates: tuple[str, ...]
    cell_indices: tuple[int, ...] = ()
    item_indices: tuple[int, ...] = ()
    formalisms: tuple[str | None, ...] = ()


@dataclass(frozen=True)
class CampaignPlan(Displayable, ToPandasMixin):
    """The tasks of a campaign and their estimated cost, before anything is written.

    :meth:`.Campaign.sweep`, :meth:`.Campaign.ces` and :meth:`.Campaign.map`
    return one. Print it for a summary. If the number of tasks and their cost
    are acceptable, call :meth:`write` to create the campaign directory.

    Attributes
    ----------
    kind : {"sweep", "ces", "map"}
        The kind of campaign.
    warnings : tuple of str
        What was found while planning that may need attention, such as cells or
        tasks above ``infeasible_threshold``.
    """

    kind: Literal["sweep", "ces", "map"]
    _planned_tasks: tuple[_PlannedTask, ...]
    _substrates: tuple[tuple[str | int | float, Any], ...]
    _overrides: dict[str, Any]
    _config_digests: dict[str, str]
    _active_version: str
    _request_memory: str
    _infeasible_threshold: float
    _jobs: int | None = None
    _units_per_job: float | None = None
    # Sweep / CES fields
    _cells: tuple[Cell, ...] = ()
    _skipped_cells: tuple[Cell, ...] = ()
    _compute: str | None = None
    _compute_ref: str | None = None
    _congruent: bool = True
    _scope: CESScope | None = None
    _skip_uncomputable: bool = False
    _weights: tuple[float, ...] = ()
    _capped: tuple[bool, ...] = ()
    # CES fields
    _ces_compute: str = "ces"
    _sia_mode: str | None = None
    _groups: tuple[CESGroupRecord, ...] = ()
    _sia: Any = None
    _resolution_states: dict[tuple[Any, ...], Any] | None = None
    # Map fields
    _fn_ref: str | None = None
    _n_items: int = 0
    _shared: dict[str, Any] | None = None
    # Admission notices collected at plan time
    warnings: tuple[str, ...] = ()

    @property
    def n_tasks(self) -> int:
        """The number of tasks."""
        return len(self._planned_tasks)

    @property
    def n_cells(self) -> int:
        """The number of cells, or of items if the campaign is a map."""
        return self._n_items if self.kind == "map" else len(self._cells)

    @property
    def total_units(self) -> float:
        """The estimated cost of all the tasks together, in work units.

        A work unit is about the work of evaluating one mechanism partition. For
        a map, this is the sum of the item weights.
        """
        return float(sum(t.units for t in self._planned_tasks))

    @property
    def estimated_cpu_seconds(self) -> float:
        """The estimated CPU time of all the tasks together, in seconds.

        This is :attr:`total_units` times :data:`pyphi.cost.SECONDS_PER_UNIT`,
        which was measured on one computer. Use :meth:`.Campaign.calibrate`
        after a trial run to measure it on yours. For a map, the value means
        something only if the weights are in work units.
        """
        return runtime_seconds(self.total_units)

    def memory_summary(self) -> dict[str, int]:
        """Count the tasks by the memory they request.

        Returns
        -------
        dict
            The number of tasks for each memory size, as in ``{"4096MB": 12}``.
        """
        counts: dict[str, int] = {}
        for pt in self._planned_tasks:
            label = format_memory(pt.memory_bytes)
            counts[label] = counts.get(label, 0) + 1
        return counts

    def task_kinds(self) -> dict[str, int]:
        """Count the tasks by the kind of work they do.

        Returns
        -------
        dict
            The number of tasks of each kind. A sweep has ``"sweep_cells"`` and
            a map has ``"map_items"``. A ``ces`` campaign has ``"mechanisms"``
            (whole mechanisms), ``"purview_range"`` (some purviews of one
            mechanism), ``"partition_range"`` (some partitions of one mechanism
            and purview), ``"whole_sia"`` (the search for φₛ) and
            ``"sia_range"`` (some partitions of the system).
        """
        counts: dict[str, int] = {}
        for pt in self._planned_tasks:
            t = pt.task
            if isinstance(t, CESShardTask):
                k = t.spec.payload_kind
            elif isinstance(t, SIAShardTask):
                k = t.payload_kind
            else:
                k = t.kind
            counts[k] = counts.get(k, 0) + 1
        return counts

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_tasks": self.n_tasks,
            "n_cells": self.n_cells,
            "total_units": self.total_units,
            "estimated_cpu_seconds": self.estimated_cpu_seconds,
            "n_warnings": len(self.warnings),
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Kind", self.kind),
            Row("Tasks", str(self.n_tasks)),
            Row("Items / Cells", str(self.n_cells)),
            Row("Total work units", f"{self.total_units:.3g}"),
            Row("Est. CPU time (ref)", f"{self.estimated_cpu_seconds:.3g} s"),
            Row(
                "Memory classes",
                ", ".join(f"{k}: {v}" for k, v in self.memory_summary().items()) or "—",
            ),
            Row(
                "Task kinds",
                ", ".join(f"{k}: {v}" for k, v in self.task_kinds().items()) or "—",
            ),
        ]
        if self.warnings:
            rows.append(Row("Feasibility warnings", str(len(self.warnings))))
        return Description(
            title="CampaignPlan",
            subtitle=f"{self.kind}: {self.n_tasks} tasks ({self.n_cells} items)",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"CampaignPlan(kind={self.kind!r}, tasks={self.n_tasks}, "
                f"items={self.n_cells}, units={self.total_units:.3g})"
            ),
        )

    def write(
        self,
        directory: Path | str,
        *,
        backend: Any = None,
    ) -> Campaign:
        """Create the campaign directory.

        Parameters
        ----------
        directory : Path or str
            The directory to create. It must not exist.
        backend : CampaignBackend or str, optional
            Where the campaign will run, so that its job files are written now:
            ``"htcondor"``, ``"slurm"``, or a backend object with your settings.
            By default no job files are written. The campaign can then be run
            locally or with Dask, and :meth:`.Campaign.stage` can write job
            files later.

        Returns
        -------
        Campaign
            The new campaign. None of its tasks have run.

        Raises
        ------
        FileExistsError
            If ``directory`` exists.
        """
        from pyphi.campaign.backends import resolve_backend
        from pyphi.campaign.campaign import Campaign

        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(
                f"campaign directory {directory} already exists; "
                "campaign directories are never overwritten"
            )

        directory.mkdir(parents=True)
        (directory / "outputs").mkdir()
        (directory / "logs").mkdir()
        substrates_dir = directory / "substrates"
        tasks_dir = directory / "tasks"
        tasks_dir.mkdir()

        substrate_digests: dict[str, str] = {}
        if self._substrates:
            substrates_dir.mkdir()
            for label, substrate in self._substrates:
                path = substrates_dir / substrate_filename(label)
                serialize.save(substrate, path)
                substrate_digests[str(label)] = file_digest(path)

        shared_digest: str | None = None
        if self._shared is not None:
            shared_path = directory / SHARED_FILENAME
            serialize.save(MapSharedPayload(kwargs=dict(self._shared)), shared_path)
            shared_digest = file_digest(shared_path)

        collection_digests: dict[str, str] = {}

        def save_input(name: str, value: Any) -> None:
            path = directory / name
            serialize.save(value, path)
            collection_digests[name] = file_digest(path)

        if self._scope is not None:
            save_input("scope.json.gz", self._scope)
        if self._sia is not None:
            save_input("sia.json.gz", self._sia)
        if self._resolution_states is not None:
            for cell_index, cell in enumerate(self._cells):
                save_input(
                    f"resolution_state-{cell_index:04d}.json.gz",
                    self._resolution_states[_cell_key(cell)],
                )

        task_records: list[TaskRecord] = []
        for pt in self._planned_tasks:
            task = pt.task
            t_path = tasks_dir / task_filename(task.task_id)
            serialize.save(task, t_path)
            input_digests: dict[str, str] = {}
            if isinstance(task, SweepTask):
                for cell in task.cells:
                    lbl = str(cell[0])
                    input_digests[lbl] = substrate_digests[lbl]
            elif isinstance(task, (CESShardTask, SIAShardTask)):
                lbl = str(task.substrate_label)
                input_digests[lbl] = substrate_digests[lbl]
            elif isinstance(task, MapTask) and shared_digest is not None:
                input_digests["shared"] = shared_digest

            digest = execution_digest(t_path, input_digests)
            task_records.append(
                TaskRecord(
                    task_id=task.task_id,
                    kind=task.kind,
                    units=float(pt.units),
                    memory_bytes=int(pt.memory_bytes),
                    digest=digest,
                    substrates=pt.substrates,
                    cell_indices=pt.cell_indices,
                    item_indices=pt.item_indices,
                    formalisms=pt.formalisms,
                )
            )

        manifest = CampaignManifest(
            kind=self.kind,
            pyphi_version=_pyphi_version(),
            created=datetime.now(UTC).isoformat(),
            active_version=self._active_version,
            config_overrides=self._overrides,
            config_digests=self._config_digests,
            tasks=tuple(task_records),
            substrate_labels=tuple(label for label, _ in self._substrates),
            substrate_digests=substrate_digests,
            collection_digests=collection_digests,
            has_resolution_states=self._resolution_states is not None,
            cells=self._cells,
            skipped_cells=self._skipped_cells,
            compute=self._compute,
            compute_ref=self._compute_ref,
            congruent=self._congruent,
            has_scope=self._scope is not None,
            skip_uncomputable=self._skip_uncomputable,
            weights=self._weights,
            capped=self._capped,
            ces_compute=self._ces_compute,
            sia_mode=self._sia_mode,
            groups=self._groups,
            fn_ref=self._fn_ref,
            n_items=self._n_items,
            shared_digest=shared_digest,
            jobs=self._jobs,
            units_per_job=self._units_per_job,
            infeasible_threshold=self._infeasible_threshold,
            request_memory=self._request_memory,
        )
        save_manifest(directory, manifest)

        camp = Campaign(directory)
        if backend is not None:
            resolved_backend = resolve_backend(backend)
            resolved_backend.stage(camp)
        return camp


def plan_sweep(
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
    """Plan a campaign that computes one result for each cell of a sweep.

    A cell is a combination of a substrate, a version of IIT, a candidate system and
    a state. Each task computes one or more cells, and :meth:`.Campaign.collect`
    returns the same table and results as :func:`pyphi.sweep`. To divide the
    analysis of a single large system into several tasks, use :meth:`.Campaign.ces`.

    Parameters
    ----------
    substrates : Substrate, sequence, or mapping
        One substrate, a sequence of them (labeled by position), or a mapping from
        label to substrate. The labels are all strings or all numbers, such as the
        values of a parameter.
    states : tuple, iterable of tuples, or "all"
        One state, several states, or every state of each substrate. States given
        explicitly apply to every substrate.
    subsets : "full", "all", tuple, or iterable of tuples, optional
        The candidate systems, as unit indices or labels. ``"full"`` (the default)
        is the whole substrate and ``"all"`` is every nonempty subset of its units.
    formalisms : iterable of str, optional
        Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its complete
        preset. By default, the active configuration is used as it is.
    compute : {"sia", "ces", "distinctions"}, None, or callable, optional
        What to compute in each cell, as in :func:`pyphi.sweep`. The default,
        ``"sia"``, finds φₛ. None gives the full :class:`~pyphi.analysis.Analysis`.
        A callable takes a :class:`~pyphi.system.System` and must be defined at the
        top level of a module that the workers can import.
    scope : CESScope, optional
        Limits on the mechanisms and purviews to evaluate. Not available with
        ``compute="sia"`` or a callable.
    congruent : bool, optional
        With ``compute="distinctions"``, False keeps the distinctions that are not
        congruent with the system's specified state. Default True.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a cell whose state the substrate cannot reach. By default,
        skip it if ``states`` or ``subsets`` is ``"all"``, and otherwise treat it as
        an error. The check happens when the task runs, so the error is reported by
        :meth:`.Campaign.errors`.
    jobs : int, optional
        Group the cells into at most this many tasks of similar estimated cost.
    units_per_job : float, optional
        Group the cells into tasks of about this many work units.
        :func:`pyphi.cost.units_for_runtime` gives the number for a running time.
        Pass this or ``jobs``, not both. By default, each cell is one task.
    infeasible_threshold : float, optional
        Warn about each cell whose estimated cost is above this many work units, or
        could not be counted completely. Default ``1e9``.
    strict : bool, optional
        If True, such a cell is an error instead of a warning. Default False.
    request_memory : str, optional
        The memory to request for each cluster job, in MB or GB. Default ``"4GB"``.

    Returns
    -------
    CampaignPlan
        The tasks and their estimated costs. Nothing is written to disk until you
        call its ``write`` method.

    Raises
    ------
    ValueError
        If an argument is invalid, no cells result from the axes, or ``strict`` is
        True and a cell is above ``infeasible_threshold`` or could not be counted.
    """
    jobs, units_per_job = check_packing(jobs, units_per_job)
    compute_name, compute_ref = compute_spec(compute)
    normalized_compute = (
        compute_arg(compute_name) if compute_name is not None else compute
    )
    request = AnalysisRequest.resolve(
        normalized_compute, scope=scope, congruent=congruent
    )
    congruent = request.congruent
    on_unreachable_mode = check_on_unreachable(on_unreachable, allow_none=True)
    memory_bytes = parse_memory(request_memory)

    states_ = _axis_values(states, "states")
    subsets_ = _axis_values(subsets, "subsets")
    labeled = _normalize_substrates(substrates)
    substrate_map = dict(labeled)
    formalisms_ = _normalize_formalisms(formalisms)
    cells = _enumerate_cells(labeled, states_, subsets_, formalisms_)
    if not cells:
        raise ValueError("the given axes enumerate no cells")

    if on_unreachable_mode is None:
        skip_uncomputable = _enumerates(states_) or _enumerates(subsets_)
    else:
        skip_uncomputable = on_unreachable_mode == "skip"

    weights, capped, uncounted = _cell_weights(
        cells, substrate_map, compute_name, scope, congruent
    )
    notices: list[str] = []
    for cell, weight, partial in zip(cells, weights, uncounted, strict=True):
        if partial:
            message = (
                f"the work of cell {cell!r} could not be counted in "
                f"{_COUNT_LIMIT:,} steps; it is at least {weight:.3g} work units "
                "and can be far more. Consider a scope or fewer units"
            )
        elif weight > infeasible_threshold:
            message = (
                f"cell {cell!r} estimate {weight:.3g} exceeds "
                f"infeasible_threshold {infeasible_threshold:.3g}; consider "
                "narrowing the axes or raising the threshold"
            )
        else:
            continue
        if strict:
            raise ValueError(message)
        notices.append(message)
        warnings.warn(message, PyPhiWarning, stacklevel=2)

    bins = _pack(weights, jobs, units_per_job)
    overrides = wire_overrides()
    cfg_digests = config_digests(overrides, (cell[1] for cell in cells))

    planned_tasks: list[_PlannedTask] = []
    for task_id, cell_indices in enumerate(bins):
        task_cells = tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in (cells[i] for i in cell_indices)
        )
        task_substrates = tuple(
            substrate_filename(lbl) for lbl in dict.fromkeys(c[0] for c in task_cells)
        )
        task_formalisms = tuple(dict.fromkeys(c[1] for c in task_cells))
        task = SweepTask(
            task_id=task_id,
            pyphi_version=_pyphi_version(),
            compute=compute_name,
            compute_ref=compute_ref,
            config_overrides=overrides,
            cells=task_cells,
            skip_uncomputable=skip_uncomputable,
            scope=scope,
            congruent=congruent,
        )
        planned_tasks.append(
            _PlannedTask(
                task=task,
                units=float(sum(weights[i] for i in cell_indices)),
                memory_bytes=memory_bytes,
                substrates=task_substrates,
                cell_indices=tuple(cell_indices),
                formalisms=task_formalisms,
            )
        )

    return CampaignPlan(
        kind="sweep",
        _planned_tasks=tuple(planned_tasks),
        _substrates=tuple(labeled),
        _overrides=overrides,
        _config_digests=cfg_digests,
        _active_version=config.formalism.iit.version,
        _request_memory=request_memory,
        _infeasible_threshold=infeasible_threshold,
        _jobs=jobs,
        _units_per_job=units_per_job,
        _cells=tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in cells
        ),
        _compute=compute_name,
        _compute_ref=compute_ref,
        _congruent=congruent,
        _scope=scope,
        _skip_uncomputable=skip_uncomputable,
        _weights=tuple(weights),
        _capped=tuple(capped),
        warnings=tuple(notices),
    )


def _workload_axis(
    workloads: Mapping[tuple[int, ...], Any] | None,
    indices: tuple[int, ...],
    axis: AxisScope,
    admitted_count: int,
) -> AxisScope | None:
    """Return the restriction implied by a ``workloads`` mapping, or None.

    A mapping that leaves out mechanisms admitted by the scope narrows the
    scope, unlike mechanisms that planning drops because their φ is provably 0.
    """
    if workloads is None:
        return None
    if not workloads:
        raise ValueError("workloads admits zero mechanisms")
    # Build the explicit membership set once for large supplied tables.
    explicit = (
        {tuple(sorted(m)) for m in axis.explicit} if axis.explicit is not None else None
    )
    for mechanism in workloads:
        admitted = (
            mechanism in explicit if explicit is not None else axis.admits(mechanism)
        )
        if (
            not mechanism
            or tuple(sorted(set(mechanism))) != mechanism
            or not set(mechanism).issubset(indices)
            or not admitted
        ):
            raise ValueError(f"invalid or out-of-scope workload mechanism {mechanism!r}")
    if len(workloads) < admitted_count:
        return AxisScope(explicit=tuple(workloads))
    return None


def _cell_sia_specs(
    data: dict,
    index: int,
    cell: tuple,
    substrates: dict,
    notices: list[str],
    threshold: float,
    strict: bool,
) -> list:
    """Add the work caused by tied states to one cell's system-search tasks."""
    from pyphi.system import System

    specs = data["sia_specs"]
    if not specs or not data["sia_est"].conditional_composition:
        return specs
    label, formalism, subset, state = cell
    with config.override(**_formalism_preset(formalism), progress_bars=False):
        system = System.from_indices(substrates[label], tuple(state), subset=subset)
        reserve = _state_reserve(system, data["sia_est"])
    if reserve.capped:
        notices.append(f"Cell {index} has a partial estimate for state ties")
    if reserve.pairs <= 1:
        return specs
    specs = _reserve_shards(specs, reserve)
    if specs[0].partitions is not None and reserve.composition:
        notices.append(
            f"Cell {index} merge may require {reserve.composition} "
            "additional Composition units"
        )
    peak = max(reserve.composition, *(spec.units for spec in specs))
    if peak > threshold:
        msg = (
            f"Cell {index} state tie estimate {peak:.3g} "
            f"exceeds infeasible_threshold {threshold:.3g}"
        )
        if strict:
            raise ValueError(msg)
        notices.append(msg)
        warnings.warn(msg, PyPhiWarning, stacklevel=3)
    return specs


def plan_ces(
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
    infeasible_threshold: float = 1e9,
    strict: bool = False,
    request_memory: str = "4GB",
) -> CampaignPlan:
    """Plan a campaign that divides cause-effect analyses into several tasks.

    Use this when the cause-effect structure of one system in one state is too much
    work for one job. Each task evaluates some of the mechanisms, purviews or
    partitions, and :meth:`.Campaign.collect` combines them into the structure, with
    the same ties as an undivided analysis. For many small analyses, use
    :meth:`.Campaign.sweep`.

    Parameters
    ----------
    substrates : Substrate, sequence, or mapping
        One substrate, a sequence of them (labeled by position), or a mapping from
        label to substrate. The labels are all strings or all numbers, such as the
        values of a parameter.
    states : tuple, iterable of tuples, or "all"
        One state, several states, or every state of each substrate.
    subsets : "full", "all", tuple, or iterable of tuples, optional
        The candidate systems, as unit indices or labels. ``"full"`` (the default)
        is the whole substrate and ``"all"`` is every nonempty subset of its units.
    formalisms : iterable of str, optional
        Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its complete
        preset. By default, the active configuration is used as it is.
    scope : CESScope, optional
        Limits on the mechanisms and purviews to evaluate. By default, all of them
        are.
    compute : {"ces", "distinctions"}, optional
        ``"ces"`` (the default) gives the cause-effect structure. ``"distinctions"``
        gives the distinctions alone, without the partition search for φₛ and
        without relations.
    congruent : bool, optional
        With ``compute="distinctions"``, False keeps the distinctions that are not
        congruent with the system's specified state, which then doesn't have to be
        found. Default True.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a state that the substrate cannot reach. By default, skip it
        if ``states`` or ``subsets`` is ``"all"``, and otherwise raise
        :class:`~pyphi.exceptions.StateUnreachableError`.
    units_per_job : float, optional
        The most work, in work units, that one task should do.
        :func:`pyphi.cost.units_for_runtime` gives the number for a running time. By
        default nothing is divided: the distinctions of a cell are one task (or one
        for each memory size) and its search for φₛ is another. A warning says if
        something that can't be divided needs more than this.
    limit : int, optional
        The most steps to spend on counting the work of each system. Raise it if
        planning fails because the limit was exceeded. Default 10⁸.
    workloads : dict, optional
        The mechanisms to evaluate and their costs, as returned by
        :func:`pyphi.cost.mechanism_workloads`, to avoid counting them again.
        Leaving out mechanisms narrows the scope of the result. Only for a single
        substrate, version and candidate system.
    sia : optional
        The system irreducibility analysis, if you have it already. The search for
        φₛ is then left out. Only for a single cell.
    resolution_state : optional
        The specified state with which distinctions must be congruent, as returned
        by :func:`~pyphi.formalism.iit4.system_intrinsic_specification`. φₛ is then
        not computed, so it is NaN. For several cells, pass a mapping from state to
        specification, a mapping from ``(label, formalism, subset, state)`` to
        specification, or a callable that takes that tuple. Pass this or ``sia``,
        not both.
    infeasible_threshold : float, optional
        Warn about each task whose estimated cost is above this many work units.
        Default ``1e9``.
    strict : bool, optional
        If True, such a task is an error instead of a warning. Default False.
    request_memory : str, optional
        The least memory to request for a cluster job, in MB or GB. Tasks with
        larger purviews request more. Default ``"4GB"``.

    Returns
    -------
    CampaignPlan
        The tasks and their estimated costs. Nothing is written to disk until you
        call its ``write`` method.

    Raises
    ------
    ValueError
        If an argument is invalid, the scope admits no mechanisms, no state is
        reachable, or a task is above ``infeasible_threshold`` and ``strict`` is
        True.

    Notes
    -----
    With ``compute="distinctions"`` and ``congruent=True``,
    :meth:`.Campaign.collect` finds the specified state itself, which takes time of
    the order of 4ⁿ for *n* units. If that state is tied, the distinctions are
    returned without selecting the congruent ones.
    """
    from pyphi.system import System

    if compute not in ("ces", "distinctions"):
        raise ValueError(
            f"compute must be 'ces' or 'distinctions' to divide it; got {compute!r}"
        )
    congruent = _validate_congruent(congruent, compute)
    on_unreachable_mode = check_on_unreachable(on_unreachable, allow_none=True)
    if sia is not None and resolution_state is not None:
        raise ValueError("pass either sia or resolution_state, not both")
    if not congruent and (sia is not None or resolution_state is not None):
        raise ValueError(
            "sia and resolution_state cannot be combined with congruent=False"
        )
    check_packing(None, units_per_job)
    budget = math.inf if units_per_job is None else float(units_per_job)

    formalisms_ = _normalize_formalisms(formalisms)
    states_ = _axis_values(states, "states")
    subsets_ = _axis_values(subsets, "subsets")
    user_scope = scope if scope is not None else CESScope()
    memory_floor = parse_memory(request_memory)
    labeled = _normalize_substrates(substrates)
    substrate_map = dict(labeled)
    raw_cells = _enumerate_cells(labeled, states_, subsets_, formalisms_)
    if not raw_cells:
        raise ValueError("the given axes enumerate no cells")

    if on_unreachable_mode is None:
        skip_uncomputable = _enumerates(states_) or _enumerates(subsets_)
    else:
        skip_uncomputable = on_unreachable_mode == "skip"

    cells, skipped_cells = _split_computable_cells(
        raw_cells, substrate_map, skip_uncomputable=skip_uncomputable
    )
    if not cells:
        raise ValueError("every enumerated cell has an unreachable state")
    if sia is not None and len(cells) > 1:
        raise ValueError("sia applies only to single-cell campaigns")
    resolution_states = normalize_resolution_states(resolution_state, cells)

    unique_groups = {(c[0], c[1], c[2]) for c in cells}
    if workloads is not None and len(unique_groups) > 1:
        raise ValueError(
            "workloads applies to a single planning group; this campaign has "
            "several (substrate, formalism, subset) groups, whose workloads "
            "differ"
        )

    needs_sia_tasks = (
        compute == "ces" and congruent and sia is None and resolution_states is None
    )
    group_keys: list[tuple[Any, str | None, tuple[int, ...]]] = []
    group_data: dict[tuple[Any, str | None, tuple[int, ...]], dict[str, Any]] = {}
    notices: list[str] = []

    for label, formalism_, subset, state in cells:
        key = (label, formalism_, subset)
        if key in group_data:
            continue
        group_keys.append(key)
        with config.override(**_formalism_preset(formalism_), progress_bars=False):
            system = System.from_indices(
                substrate_map[label], tuple(state), subset=subset
            )
            system._check_precomputed(sia=sia)
            resolved = resolve_scope(user_scope, system.unit_labels)
            admitted_count = scoped_mechanism_count(
                system.unit_indices, resolved.mechanisms
            )
            axis = _workload_axis(
                workloads, system.unit_indices, resolved.mechanisms, admitted_count
            )
            if axis is not None:
                resolved = replace(resolved, mechanisms=axis)
                user_scope = replace(user_scope, mechanisms=axis)
                admitted_count = len(axis.explicit or ())
            if admitted_count == 0:
                raise ValueError("the scope admits zero mechanisms")
            group_workloads = (
                workloads
                if workloads is not None
                else mechanism_workloads(
                    substrate_map[label],
                    subset=system.unit_indices,
                    scope=resolved,
                    limit=limit,
                )
            )
            ces_specs = plan_ces_shards(
                system,
                resolved,
                budget,
                workloads=group_workloads,
                memory_floor_bytes=memory_floor,
            )
            sia_est = (
                estimate_analysis(
                    substrate_map[label], subset=system.unit_indices, compute="sia"
                )
                if needs_sia_tasks
                else None
            )
            sia_specs = (
                plan_sia_shards(system, sia_est, budget, memory_floor)
                if sia_est is not None
                else []
            )
            for spec in [*ces_specs, *sia_specs]:
                if spec.units > infeasible_threshold:
                    msg = (
                        f"shard {spec!r} estimate {spec.units:.3g} exceeds "
                        f"infeasible_threshold {infeasible_threshold:.3g}"
                    )
                    if strict:
                        raise ValueError(msg)
                    notices.append(msg)
                    warnings.warn(msg, PyPhiWarning, stacklevel=2)
            group_data[key] = {
                "resolved": resolved,
                "admitted": admitted_count,
                "connected": len(group_workloads),
                "ces_specs": ces_specs,
                "sia_specs": sia_specs,
                "sia_est": sia_est,
                "subset": tuple(system.unit_indices),
                "system_solver": sia_est.system_solver if sia_est is not None else None,
            }

    overrides = wire_overrides()
    cfg_digests = config_digests(overrides, (cell[1] for cell in cells))
    planned_tasks: list[_PlannedTask] = []
    task_id = 0
    has_divided_sia = False
    has_whole_sia = False

    for cell_index, (label, formalism_, subset, state) in enumerate(cells):
        data = group_data[(label, formalism_, subset)]
        sub_file = (substrate_filename(label),)
        for spec in data["ces_specs"]:
            task = CESShardTask(
                task_id=task_id,
                pyphi_version=_pyphi_version(),
                substrate_label=label,
                state=tuple(state),
                subset=data["subset"],
                scope=data["resolved"],
                config_overrides=overrides,
                formalism=formalism_,
                spec=spec,
            )
            planned_tasks.append(
                _PlannedTask(
                    task=task,
                    units=float(spec.units),
                    memory_bytes=int(spec.memory_bytes),
                    substrates=sub_file,
                    cell_indices=(cell_index,),
                    formalisms=(formalism_,),
                )
            )
            task_id += 1
        sia_specs = _cell_sia_specs(
            data,
            cell_index,
            cells[cell_index],
            substrate_map,
            notices,
            infeasible_threshold,
            strict,
        )
        for sia_spec in sia_specs:
            if sia_spec.partitions is not None:
                has_divided_sia = True
            else:
                has_whole_sia = True
            sia_task = SIAShardTask(
                task_id=task_id,
                pyphi_version=_pyphi_version(),
                substrate_label=label,
                state=tuple(state),
                subset=data["subset"],
                config_overrides=overrides,
                formalism=formalism_,
                partitions=sia_spec.partitions,
            )
            planned_tasks.append(
                _PlannedTask(
                    task=sia_task,
                    units=float(sia_spec.units),
                    memory_bytes=int(sia_spec.memory_bytes),
                    substrates=sub_file,
                    cell_indices=(cell_index,),
                    formalisms=(formalism_,),
                )
            )
            task_id += 1

    if sia is not None:
        sia_mode = "precomputed"
    elif not congruent or resolution_states is not None:
        sia_mode = "none"
    elif has_divided_sia:
        sia_mode = "shards"
    elif has_whole_sia:
        sia_mode = "whole"
    else:
        sia_mode = "none"

    group_records = tuple(
        CESGroupRecord(
            label=label,
            formalism=formalism_,
            subset=group_data[key]["subset"],
            mechanisms_admitted=group_data[key]["admitted"],
            mechanisms_connected=group_data[key]["connected"],
            system_solver=group_data[key]["system_solver"],
            units=float(
                sum(
                    s.units
                    for s in group_data[key]["ces_specs"] + group_data[key]["sia_specs"]
                )
            ),
        )
        for key in group_keys
        for label, formalism_, _subset in [key]
    )

    canonical_cells = tuple(
        (
            label,
            formalism_,
            group_data[(label, formalism_, subset)]["subset"],
            tuple(state),
        )
        for label, formalism_, subset, state in cells
    )
    canonical_skipped = tuple(
        (label, formalism_, tuple(subset), tuple(state))
        for label, formalism_, subset, state in skipped_cells
    )

    return CampaignPlan(
        kind="ces",
        _planned_tasks=tuple(planned_tasks),
        _substrates=tuple(labeled),
        _overrides=overrides,
        _config_digests=cfg_digests,
        _active_version=config.formalism.iit.version,
        _request_memory=request_memory,
        _infeasible_threshold=infeasible_threshold,
        _units_per_job=None if units_per_job is None else budget,
        _cells=canonical_cells,
        _skipped_cells=canonical_skipped,
        _congruent=congruent,
        _scope=user_scope,
        _skip_uncomputable=skip_uncomputable,
        _ces_compute=compute,
        _sia_mode=sia_mode,
        _groups=group_records,
        _sia=sia,
        _resolution_states=resolution_states,
        warnings=tuple(notices),
    )


def plan_map(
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
    """Plan a campaign that calls a function on each of a list of items.

    Use this for computations that are not a sweep, such as a function of your own
    that analyzes one perturbed substrate. :meth:`.Campaign.collect` returns the
    values in the order of the items.

    Parameters
    ----------
    fn : callable
        The function to call with each item. It must be defined at the top level of
        a module that the workers can import, not in a notebook or ``__main__``.
    items : iterable
        The items. An item can be a PyPhi object, number, string, NumPy array,
        pandas DataFrame, or a nested list, tuple or dict of these. So can the value
        that ``fn`` returns.
    shared : mapping, optional
        Keyword arguments that are the same in every call, as in ``fn(item,
        **shared)``. They are saved once.
    weights : iterable of float, optional
        The relative cost of each item, used to balance the tasks. By default, each
        item counts 1.
    jobs : int, optional
        Group the items into at most this many tasks of similar cost.
    units_per_job : float, optional
        Group the items into tasks whose weights add up to about this much. Pass
        this or ``jobs``, not both. By default, each item is one task.
    infeasible_threshold : float, optional
        Warn about each item whose weight is above this. Default ``1e9``.
    strict : bool, optional
        If True, such an item is an error instead of a warning. Default False.
    request_memory : str, optional
        The memory to request for each cluster job, in MB or GB. Default ``"4GB"``.

    Returns
    -------
    CampaignPlan
        The tasks. Nothing is written to disk until you call its ``write`` method.

    Raises
    ------
    ValueError
        If an argument is invalid, ``items`` is empty, or ``fn`` cannot be imported
        by name.
    TypeError
        If ``fn`` is not callable, or an item cannot be saved.
    """
    fn_ref = validate_callable_ref(fn, role="map function")
    jobs, units_per_job = check_packing(jobs, units_per_job)
    memory_bytes = parse_memory(request_memory)
    items_list = list(items)
    if not items_list:
        raise ValueError("items is empty")

    if shared is not None and not isinstance(shared, Mapping):
        raise TypeError(f"shared must be a mapping or None; got {type(shared).__name__}")
    shared_dict = dict(shared) if shared is not None else None

    if weights is None:
        item_weights = [1.0] * len(items_list)
    else:
        item_weights = [float(w) for w in weights]
        if len(item_weights) != len(items_list):
            raise ValueError(
                f"weights has {len(item_weights)} entries "
                f"but items has {len(items_list)}"
            )
        if any(not math.isfinite(w) or w <= 0 for w in item_weights):
            raise ValueError("all weights must be positive finite numbers")

    notices: list[str] = []
    for idx, weight in enumerate(item_weights):
        if weight > infeasible_threshold:
            msg = (
                f"item {idx} weight {weight:.3g} exceeds "
                f"infeasible_threshold {infeasible_threshold:.3g}"
            )
            if strict:
                raise ValueError(msg)
            notices.append(msg)
            warnings.warn(msg, PyPhiWarning, stacklevel=2)

    bins = _pack(item_weights, jobs, units_per_job)
    overrides = wire_overrides()
    cfg_digests = config_digests(overrides, (None,))

    # Pre-validate serializability of items & shared payload before write().
    if shared_dict is not None:
        serialize.dumps(MapSharedPayload(kwargs=shared_dict), format="msgpack")

    planned_tasks: list[_PlannedTask] = []
    for task_id, indices in enumerate(bins):
        task = MapTask(
            task_id=task_id,
            pyphi_version=_pyphi_version(),
            fn_ref=fn_ref,
            config_overrides=overrides,
            item_indices=tuple(indices),
            items=tuple(items_list[i] for i in indices),
            has_shared=shared_dict is not None,
        )
        # Fail fast on unserializable items at plan time.
        serialize.dumps(task, format="json")
        planned_tasks.append(
            _PlannedTask(
                task=task,
                units=float(sum(item_weights[i] for i in indices)),
                memory_bytes=memory_bytes,
                substrates=(),
                item_indices=tuple(indices),
                formalisms=(None,),
            )
        )

    return CampaignPlan(
        kind="map",
        _planned_tasks=tuple(planned_tasks),
        _substrates=(),
        _overrides=overrides,
        _config_digests=cfg_digests,
        _active_version=config.formalism.iit.version,
        _request_memory=request_memory,
        _infeasible_threshold=infeasible_threshold,
        _jobs=jobs,
        _units_per_job=units_per_job,
        _fn_ref=fn_ref,
        _n_items=len(items_list),
        _shared=shared_dict,
        _weights=tuple(item_weights),
        warnings=tuple(notices),
    )
