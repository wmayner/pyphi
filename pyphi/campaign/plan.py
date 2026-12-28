"""Plan a campaign: decide its tasks and estimate how long they take.

:func:`plan_sweep`, :func:`plan_ces` and :func:`plan_map` return a
:class:`CampaignPlan`, whose :meth:`~CampaignPlan.write` method creates the
campaign directory. They are available as :meth:`.Campaign.sweep`,
:meth:`.Campaign.ces` and :meth:`.Campaign.map`.
"""

from __future__ import annotations

import math
import shutil
import warnings
from collections import Counter
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

import msgspec

from pyphi import serialize
from pyphi._workflow import formalism_preset
from pyphi.analysis import _check_options
from pyphi.campaign.backends import resolve_backend
from pyphi.campaign.integrity import check_packing
from pyphi.campaign.integrity import combine_digests
from pyphi.campaign.integrity import compute_arg
from pyphi.campaign.integrity import compute_spec
from pyphi.campaign.integrity import config_digests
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
from pyphi.campaign.models import Label
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import SweepTask
from pyphi.campaign.models import TaskRecord
from pyphi.campaign.models import format_estimate
from pyphi.campaign.shards import _reserve_shards
from pyphi.campaign.shards import _state_reserve
from pyphi.campaign.shards import plan_ces_shards
from pyphi.campaign.shards import plan_sia_shards
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import resolution_state_filename
from pyphi.campaign.store import save_manifest
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import task_filename
from pyphi.conf import config
from pyphi.cost import estimate_analysis
from pyphi.cost import mechanism_workloads
from pyphi.cost import scoped_mechanism_count
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_duration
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
from pyphi.sweeps import _normalize_formalisms
from pyphi.sweeps import _normalize_substrates
from pyphi.sweeps import _skips_unreachable
from pyphi.system import System
from pyphi.warnings import PyPhiWarning

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign
    from pyphi.substrate import Substrate

__all__ = [
    "CampaignPlan",
    "plan_ces",
    "plan_map",
    "plan_sweep",
]

_COUNT_LIMIT = 10_000_000
"""Steps to spend counting the work of one cell, which can take about a minute."""

_LEAST_CELL_SECONDS = 1e-3
"""CPU seconds for a cell that needs no search, because its connections make φₛ zero."""


def _pack(
    count: int,
    times: list[float] | None,
    jobs: int | None,
    seconds_per_job: float | None,
) -> list[list[int]]:
    """Divide cells or items among tasks, given how long each takes, if that is known."""
    if seconds_per_job is not None:
        if times is None:
            raise ValueError(
                "seconds_per_job can't be used here, because PyPhi can't estimate how "
                "long your own function takes. Use jobs, or give Campaign.map the "
                "seconds for each item as weights"
            )
        jobs = max(1, math.ceil(sum(times) / seconds_per_job))
    if jobs is None:
        return [[i] for i in range(count)]
    bins = cost_balanced_partition(times or [1.0] * count, jobs)
    return [sorted(b) for b in bins]


def _too_long(what: str, seconds: float, warn_above: float, advice: str) -> str:
    return (
        f"{what} is estimated to take {format_duration(seconds)}, longer than "
        f"warn_above ({format_duration(warn_above)}). Consider {advice}"
    )


def _cell_times(
    cells: list[Cell],
    substrate_map: dict[Any, Any],
    compute_name: str | None,
    scope: CESScope | None,
) -> tuple[list[float] | None, list[bool], list[bool]]:
    """Estimate how many seconds each cell takes, or return None for a user's function.

    Also return whether each estimate leaves out work that may be needed, and
    whether that is because counting stopped at :data:`_COUNT_LIMIT`.

    The work that is the same for every state is counted once for each version,
    subset and network of connections, since nothing else about the probabilities
    matters. A check for each state then adds the work of extra partition
    searches, and of an unrestricted distinction search, when its intrinsic
    specification is tied.
    """
    if compute_name is None:
        none = [False] * len(cells)
        return None, none, none
    networks = {
        label: (
            substrate.tpm.alphabet_sizes,
            tuple(map(substrate.tpm.parents, substrate.unit_indices)),
            tuple(substrate.unit_labels),
        )
        for label, substrate in substrate_map.items()
    }
    memo = {}
    times, capped, uncounted = [], [], []
    for label, formalism, subset, state in cells:
        key = (networks[label], formalism, subset)
        with config.override(**formalism_preset(formalism), progress_bars=False):
            if key not in memo:
                memo[key] = estimate_analysis(
                    substrate_map[label],
                    subset=subset,
                    compute=compute_arg(compute_name),
                    scope=scope,
                    limit=_COUNT_LIMIT,
                )
            est = memo[key]
            seconds, was_capped = est.estimated_seconds, est.capped
            uncounted.append(bool(est.walk_capped))
            if est.conditional_composition:
                try:
                    system = System(substrate_map[label], tuple(state), subset=subset)
                except _UNREACHABLE:
                    # Keep the campaign's skip/error decision at execution.
                    pass
                else:
                    reserve = _state_reserve(
                        system, est, reuse=scope is None and est.compute in (None, "ces")
                    )
                    seconds += reserve.extra_seconds(est)
                    was_capped |= reserve.capped
            times.append(max(seconds, _LEAST_CELL_SECONDS))
            capped.append(was_capped)
    return times, capped, uncounted


def _labeled(substrates: Any) -> list[tuple[Label, Substrate]]:
    """Return ``(label, substrate)`` pairs, with labels that the manifest can store."""
    labeled = _normalize_substrates(substrates)
    for label, _ in labeled:
        if not isinstance(label, (str, int)) and not (
            isinstance(label, float) and math.isfinite(label)
        ):
            raise ValueError(
                f"the label {label!r} of a substrate can't be stored in a campaign. "
                "Use text or a finite number instead"
            )
    return labeled


def _split_computable_cells(
    cells: list[Cell],
    substrate_map: dict[Any, Any],
    *,
    skip_uncomputable: bool,
) -> tuple[list[Any], list[Any]]:
    """Split cells into reachable cells and dynamically unreachable cells."""
    computable: list[Any] = []
    skipped: list[Any] = []
    for cell in cells:
        label, formalism_, subset, state = cell
        with config.override(**formalism_preset(formalism_), progress_bars=False):
            try:
                System(substrate_map[label], tuple(state), subset=subset)
            except _UNREACHABLE:
                if not skip_uncomputable:
                    raise
                skipped.append(cell)
                continue
        computable.append(cell)
    return computable, skipped


def _validate_resolution_spec(spec: Any, cell: tuple[Any, ...]) -> None:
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
    resolution_state: Any, cells: Sequence[Cell]
) -> dict[Cell, Any] | None:
    """Return one validated state specification for each cell, or None if none given.

    Parameters
    ----------
    resolution_state : optional
        The ``resolution_state`` argument of :meth:`.Campaign.ces`.
    cells : sequence
        The ``(label, formalism, subset, state)`` cells of the campaign.
    """
    if resolution_state is None:
        return None
    for cell in cells:
        if (cell[1] or config.formalism.iit.version) == "IIT_3_0":
            raise ValueError(
                "resolution_state has no meaning under IIT 3.0, whose "
                f"cause-effect structures have no congruence to resolve; cell {cell!r} "
                "is under IIT 3.0. Prepare IIT 3.0 cells in a campaign without it"
            )
    if isinstance(resolution_state, Mapping):
        state_keyed = all(
            isinstance(k, tuple) and all(isinstance(x, int) for x in k)
            for k in resolution_state
        )
        if state_keyed:
            for axis, values in (
                ("substrate", {cell[0] for cell in cells}),
                ("formalism", {cell[1] for cell in cells}),
                ("subset", {cell[2] for cell in cells}),
            ):
                if len(values) > 1:
                    raise ValueError(
                        f"a state-keyed resolution_state mapping is ambiguous "
                        f"when the {axis} axis is not a singleton; key the "
                        "mapping by full cell tuples "
                        "(label, formalism, subset, state) instead"
                    )
            label0, formalism0, subset0, _ = cells[0]
            lookup = {
                (label0, formalism0, subset0, tuple(state)): spec
                for state, spec in resolution_state.items()
            }
        else:
            lookup = {_cell_key(k): v for k, v in resolution_state.items()}
    elif callable(resolution_state):
        lookup = {}
        for cell in cells:
            try:
                lookup[cell] = resolution_state(cell)
            except KeyError:
                raise ValueError(
                    f"resolution_state has no entry for cell {cell!r}"
                ) from None
    else:
        if len(cells) > 1:
            raise ValueError(
                "a single resolution_state applies only to single-cell "
                "campaigns; pass a mapping keyed by cell tuple or state, "
                "or a callable cell -> specification"
            )
        lookup = {cells[0]: resolution_state}

    resolved: dict[Cell, Any] = {}
    for cell in cells:
        if cell not in lookup:
            raise ValueError(f"resolution_state has no entry for cell {cell!r}")
        _validate_resolution_spec(lookup[cell], cell)
        resolved[cell] = lookup[cell]
    return resolved


@dataclass(frozen=True)
class CampaignPlan(Displayable, ToPandasMixin):
    """The tasks of a campaign and how long they take, before anything is written.

    :meth:`.Campaign.sweep`, :meth:`.Campaign.ces` and :meth:`.Campaign.map`
    return one. Print it for a summary. If the number of tasks and their time
    are acceptable, call :meth:`write` to create the campaign directory.

    Attributes
    ----------
    warnings : tuple of str
        What was found while planning that may need attention, such as cells or
        tasks that take longer than ``warn_above``.
    """

    _manifest: CampaignManifest  # :meth:`write` adds the checksums of the files
    _tasks: tuple[AnyCampaignTask, ...]
    _substrates: tuple[tuple[str | int | float, Any], ...] = ()
    _files: dict[str, Any] = field(default_factory=dict)  # other inputs, by file name
    warnings: tuple[str, ...] = ()

    @property
    def kind(self) -> Literal["sweep", "ces", "map"]:
        """The kind of campaign: ``"sweep"``, ``"ces"`` or ``"map"``."""
        return self._manifest.kind

    @property
    def n_tasks(self) -> int:
        """The number of tasks."""
        return len(self._tasks)

    @property
    def n_cells(self) -> int:
        """The number of cells, or of items if the campaign is a map."""
        return self._manifest.n_cells

    @property
    def estimated_seconds(self) -> float | None:
        """The estimated CPU time of all the tasks together, in seconds.

        It is None if the campaign calls a function of your own, whose time PyPhi can't
        estimate. For a map, give the time of each item as ``weights``. After a trial
        run, :meth:`.Campaign.calibrate` compares the estimate with the time that the
        tasks took on your computer.
        """
        return self._manifest.estimated_seconds

    def memory_summary(self) -> dict[str, int]:
        """Count the tasks by the memory they request.

        Returns
        -------
        dict
            The number of tasks for each memory size, as in ``{"4096MB": 12}``.
        """
        return dict(Counter(format_memory(r.memory_bytes) for r in self._manifest.tasks))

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
        return dict(Counter(record.kind for record in self._manifest.tasks))

    def _pandas_record(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "n_tasks": self.n_tasks,
            "n_cells": self.n_cells,
            "estimated_seconds": self.estimated_seconds,
            "n_warnings": len(self.warnings),
        }

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        rows = [
            Row("Kind", self.kind),
            Row("Tasks", str(self.n_tasks)),
            Row("Items / Cells", str(self.n_cells)),
            Row("Estimated CPU time", format_estimate(self.estimated_seconds)),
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
                f"items={self.n_cells})"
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
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(
                f"campaign directory {directory} already exists; "
                "campaign directories are never overwritten"
            )
        directory.mkdir(parents=True)
        try:
            return self._write_files(directory, backend)
        except BaseException:
            shutil.rmtree(directory)  # You can then repeat the call.
            raise

    def _write_files(self, directory: Path, backend: Any) -> Campaign:
        """Fill the directory of a new campaign, as :meth:`write` describes."""
        from pyphi.campaign.campaign import Campaign

        for name in ("outputs", "logs", "tasks"):
            (directory / name).mkdir()
        if self._substrates:
            (directory / "substrates").mkdir()

        def save(value: Any, name: str) -> str:
            """Write an input file and return its checksum."""
            serialize.save(value, directory / name)
            return file_digest(directory / name)

        substrates = {
            str(label): save(substrate, f"substrates/{substrate_filename(label)}")
            for label, substrate in self._substrates
        }
        files = {name: save(value, name) for name, value in self._files.items()}
        records = []
        for task, record in zip(self._tasks, self._manifest.tasks, strict=True):
            labels = {str(cell[0]) for cell in self._manifest.task_cells(record)}
            inputs = {label: substrates[label] for label in labels}
            if SHARED_FILENAME in files:
                inputs["shared"] = files[SHARED_FILENAME]
            digest = save(task, f"tasks/{task_filename(task.task_id)}")
            records.append(
                msgspec.structs.replace(record, digest=combine_digests(digest, inputs))
            )
        manifest = msgspec.structs.replace(
            self._manifest,
            created=datetime.now(UTC).isoformat(),
            tasks=tuple(records),
            substrate_digests=substrates,
            file_digests=files,
        )
        save_manifest(directory, manifest)

        camp = Campaign(directory)
        if backend is not None:
            resolve_backend(backend).stage(camp)
        return camp


def plan_sweep(
    substrates: Any,
    *,
    states: Any,
    subsets: Any = "full",
    formalisms: Any = None,
    compute: Any = "sia",
    scope: CESScope | None = None,
    on_unreachable: str | None = None,
    jobs: int | None = None,
    seconds_per_job: float | None = None,
    warn_above: float = 86_400,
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
    compute : str, None or callable, optional
        What to compute in each cell, as in :func:`pyphi.sweep`. The default,
        ``"sia"``, finds φₛ. None gives the full :class:`~pyphi.analysis.Analysis`.
        A callable takes a :class:`~pyphi.system.System` and must be defined at the
        top level of a module that the workers can import.
    scope : CESScope, optional
        Limits on the mechanisms and purviews to evaluate. Not available with
        ``compute="sia"`` or a callable.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a cell whose state the substrate cannot reach. By default,
        skip it if ``states`` or ``subsets`` is ``"all"``, and otherwise treat it as
        an error. The check happens when the task runs, so the error is reported by
        :meth:`.Campaign.errors`.
    jobs : int, optional
        Group the cells into at most this many tasks that take about equally long.
    seconds_per_job : float, optional
        Group the cells into tasks that take about this many seconds on one core, by
        PyPhi's estimate (:func:`pyphi.estimate_analysis`). Not available if ``compute``
        is a callable. Pass this or ``jobs``, not both. By default, each cell is one
        task.
    warn_above : float, optional
        Warn about each cell that is estimated to take longer than this many seconds, or
        whose work could not be counted completely. Default 86,400, which is a day.
    strict : bool, optional
        If True, such a cell is an error instead of a warning. Default False.
    request_memory : str, optional
        The memory to request for each cluster job, in MB or GB. Default ``"4GB"``.

    Returns
    -------
    CampaignPlan
        The tasks and their estimated times. Nothing is written to disk until you
        call its ``write`` method.

    Raises
    ------
    ValueError
        If an argument is invalid, no cells result from the axes, or ``strict`` is
        True and a cell takes longer than ``warn_above`` or could not be counted.
    """
    jobs, seconds_per_job = check_packing(jobs, seconds_per_job)
    compute_name, compute_ref = compute_spec(compute)
    _check_options(compute, scope)
    memory_bytes = parse_memory(request_memory)

    states_ = _axis_values(states, "states")
    subsets_ = _axis_values(subsets, "subsets")
    skip_uncomputable = _skips_unreachable(on_unreachable, states_, subsets_)
    labeled = _labeled(substrates)
    substrate_map = dict(labeled)
    formalisms_ = _normalize_formalisms(formalisms)
    cells = _enumerate_cells(labeled, states_, subsets_, formalisms_)
    if not cells:
        raise ValueError("the given axes enumerate no cells")

    times, capped, uncounted = _cell_times(cells, substrate_map, compute_name, scope)
    notices: list[str] = []
    for index, seconds in enumerate(times or ()):
        cell = f"cell {cells[index]!r}"
        if uncounted[index]:
            message = (
                f"the work of {cell} could not be counted in {_COUNT_LIMIT:,} steps. It "
                f"takes at least {format_duration(seconds)} and can take far longer. "
                "Consider a scope or fewer units"
            )
        elif seconds > warn_above:
            message = _too_long(cell, seconds, warn_above, "a scope or fewer units")
        else:
            continue
        if strict:
            raise ValueError(message)
        notices.append(message)
        warnings.warn(message, PyPhiWarning, stacklevel=2)

    overrides = wire_overrides()
    tasks: list[SweepTask] = []
    records: list[TaskRecord] = []
    for task_id, indices in enumerate(_pack(len(cells), times, jobs, seconds_per_job)):
        task = SweepTask(
            task_id=task_id,
            pyphi_version=_pyphi_version(),
            compute=compute_name,
            compute_ref=compute_ref,
            config_overrides=overrides,
            cells=tuple(cells[i] for i in indices),
            skip_uncomputable=skip_uncomputable,
            scope=scope,
        )
        tasks.append(task)
        records.append(
            TaskRecord(
                task_id=task_id,
                kind=task.kind,
                estimated_seconds=(
                    None if times is None else math.fsum(times[i] for i in indices)
                ),
                memory_bytes=memory_bytes,
                cell_indices=tuple(indices),
            )
        )
    manifest = CampaignManifest(
        kind="sweep",
        pyphi_version=_pyphi_version(),
        active_version=config.formalism.iit.version,
        config_overrides=overrides,
        config_digests=config_digests(overrides, (cell[1] for cell in cells)),
        tasks=tuple(records),
        cells=tuple(cells),
        compute=compute_name,
        compute_ref=compute_ref,
        skip_uncomputable=skip_uncomputable,
        cell_seconds=tuple(times or ()),
        capped=tuple(capped),
        jobs=jobs,
        seconds_per_job=seconds_per_job,
        warn_above=warn_above,
        request_memory=request_memory,
    )
    return CampaignPlan(manifest, tuple(tasks), tuple(labeled), warnings=tuple(notices))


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
    specs: list,
    estimate: Any,
    index: int,
    cell: tuple,
    substrates: dict,
    notices: list[str],
    warn_above: float,
    strict: bool,
) -> list:
    """Add the work caused by tied states to one cell's system-search tasks."""
    if not specs or not estimate.conditional_composition:
        return specs
    label, formalism, subset, state = cell
    with config.override(**formalism_preset(formalism), progress_bars=False):
        system = System(substrates[label], tuple(state), subset=subset)
        reserve = _state_reserve(system, estimate)
    if reserve.capped:
        notices.append(f"Cell {index} has a partial estimate for state ties")
    if reserve.pairs <= 1:
        return specs
    specs = _reserve_shards(specs, reserve, estimate)
    if specs[0].partitions is not None and reserve.distinction_seconds:
        notices.append(
            f"collecting cell {index} may take another "
            f"{format_duration(reserve.distinction_seconds)}, to choose among its tied "
            "specified states"
        )
    longest = max(reserve.distinction_seconds, *(spec.seconds for spec in specs))
    if longest > warn_above:
        msg = _too_long(
            f"the search for φₛ of cell {index}, whose specified states tie,",
            longest,
            warn_above,
            "fewer units",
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
    compute: Literal["ces", "distinctions", "all_distinctions"] = "ces",
    on_unreachable: str | None = None,
    seconds_per_job: float | None = None,
    limit: int = 100_000_000,
    workloads: dict[tuple[int, ...], Any] | None = None,
    sia: Any = None,
    resolution_state: Any = None,
    warn_above: float = 86_400,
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
    compute : {"ces", "distinctions", "all_distinctions"}, optional
        ``"ces"`` (the default) gives the cause-effect structure. ``"distinctions"``
        gives its distinctions alone, without the partition search for φₛ and
        without relations. ``"all_distinctions"`` also gives those that are not
        congruent with the state that the system specifies. That state doesn't have
        to be found then.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a state that the substrate cannot reach. By default, skip it
        if ``states`` or ``subsets`` is ``"all"``, and otherwise raise
        :class:`~pyphi.exceptions.StateUnreachableError`.
    seconds_per_job : float, optional
        The longest that one task should take, in seconds on one core, by PyPhi's
        estimate (:func:`pyphi.estimate_analysis`). By default nothing is divided: the
        distinctions of a cell are one task (or one for each memory size) and its search
        for φₛ is another. A warning says if something that can't be divided takes
        longer.
    limit : int, optional
        The most steps to spend on counting the work of each system. Raise it if
        planning fails because the limit was exceeded. Default 10⁸.
    workloads : dict, optional
        The mechanisms to evaluate, with the time and memory for each, as returned by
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
    warn_above : float, optional
        Warn about each task that is estimated to take longer than this many seconds.
        Default 86,400, which is a day.
    strict : bool, optional
        If True, such a task is an error instead of a warning. Default False.
    request_memory : str, optional
        The least memory to request for a cluster job, in MB or GB. Tasks with
        larger purviews request more. Default ``"4GB"``.

    Returns
    -------
    CampaignPlan
        The tasks and their estimated times. Nothing is written to disk until you
        call its ``write`` method.

    Raises
    ------
    ValueError
        If an argument is invalid, the scope admits no mechanisms, no state is
        reachable, or ``strict`` is True and a task takes longer than ``warn_above``.

    Notes
    -----
    With ``compute="distinctions"``, :meth:`.Campaign.collect` finds the specified
    state itself, which takes time of the order of 4ⁿ for *n* units. If that state is
    tied, all distinctions are returned.
    """
    if compute not in ("ces", "distinctions", "all_distinctions"):
        raise ValueError(
            "compute must be 'ces', 'distinctions' or 'all_distinctions'; "
            f"got {compute!r}"
        )
    _check_options(compute, scope)
    if sia is not None and resolution_state is not None:
        raise ValueError("pass either sia or resolution_state, not both")
    if compute == "all_distinctions" and (
        sia is not None or resolution_state is not None
    ):
        raise ValueError(
            "sia and resolution_state cannot be combined with compute='all_distinctions'"
        )
    _, seconds_per_job = check_packing(None, seconds_per_job)
    time_limit = math.inf if seconds_per_job is None else seconds_per_job

    formalisms_ = _normalize_formalisms(formalisms)
    states_ = _axis_values(states, "states")
    subsets_ = _axis_values(subsets, "subsets")
    skip_uncomputable = _skips_unreachable(on_unreachable, states_, subsets_)
    user_scope = scope if scope is not None else CESScope()
    memory_floor = parse_memory(request_memory)
    labeled = _labeled(substrates)
    substrate_map = dict(labeled)
    raw_cells = _enumerate_cells(labeled, states_, subsets_, formalisms_)
    if not raw_cells:
        raise ValueError("the given axes enumerate no cells")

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

    needs_sia_tasks = compute == "ces" and sia is None and resolution_states is None
    groups: dict[tuple[Any, ...], CESGroupRecord] = {}
    # The scope and the tasks of each group, and the estimate of its search for φₛ.
    group_parts: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    notices: list[str] = []

    for label, formalism_, subset, state in cells:
        key = (label, formalism_, subset)
        if key in groups:
            continue
        with config.override(**formalism_preset(formalism_), progress_bars=False):
            system = System(substrate_map[label], tuple(state), subset=subset)
            system._check_precomputed(sia=sia)
            resolved = resolve_scope(user_scope, system.substrate.unit_labels)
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
                time_limit,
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
                plan_sia_shards(sia_est, time_limit, memory_floor)
                if sia_est is not None
                else []
            )
            times = [spec.seconds for spec in [*ces_specs, *sia_specs]]
            if times and max(times) > warn_above:
                msg = _too_long(
                    f"the longest task for {key!r}",
                    max(times),
                    warn_above,
                    "a shorter seconds_per_job, a scope or fewer units",
                )
                if strict:
                    raise ValueError(msg)
                notices.append(msg)
                warnings.warn(msg, PyPhiWarning, stacklevel=2)
            groups[key] = CESGroupRecord(
                label=label,
                formalism=formalism_,
                subset=subset,
                mechanisms_admitted=admitted_count,
                mechanisms_connected=len(group_workloads),
                system_solver=None if sia_est is None else sia_est.system_solver,
                estimated_seconds=math.fsum(times),
            )
            group_parts[key] = resolved, ces_specs, sia_specs, sia_est

    overrides = wire_overrides()
    tasks: list[CESShardTask] = []
    records: list[TaskRecord] = []
    for cell_index, cell in enumerate(cells):
        label, formalism_, subset, state = cell
        resolved, ces_specs, sia_specs, sia_est = group_parts[label, formalism_, subset]
        sia_specs = _cell_sia_specs(
            sia_specs,
            sia_est,
            cell_index,
            cell,
            substrate_map,
            notices,
            warn_above,
            strict,
        )
        for spec in [*ces_specs, *sia_specs]:
            tasks.append(
                CESShardTask(
                    task_id=len(tasks),
                    pyphi_version=_pyphi_version(),
                    substrate_label=label,
                    state=state,
                    subset=subset,
                    scope=resolved,
                    config_overrides=overrides,
                    formalism=formalism_,
                    spec=spec,
                )
            )
            records.append(
                TaskRecord(
                    task_id=len(records),
                    kind=spec.kind,
                    estimated_seconds=float(spec.seconds),
                    memory_bytes=int(spec.memory_bytes),
                    cell_indices=(cell_index,),
                )
            )

    kinds = {record.kind for record in records}
    if sia is not None:
        sia_mode = "precomputed"
    elif "sia_range" in kinds:
        sia_mode = "shards"
    elif "whole_sia" in kinds:
        sia_mode = "whole"
    else:
        sia_mode = "none"

    files: dict[str, Any] = {"scope.json.gz": user_scope}
    if sia is not None:
        files["sia.json.gz"] = sia
    if resolution_states is not None:
        for cell_index, cell in enumerate(cells):
            files[resolution_state_filename(cell_index)] = resolution_states[cell]

    manifest = CampaignManifest(
        kind="ces",
        pyphi_version=_pyphi_version(),
        active_version=config.formalism.iit.version,
        config_overrides=overrides,
        config_digests=config_digests(overrides, (cell[1] for cell in cells)),
        tasks=tuple(records),
        cells=tuple(cells),
        skipped_cells=tuple(skipped_cells),
        compute=compute,
        skip_uncomputable=skip_uncomputable,
        sia_mode=sia_mode,
        groups=tuple(groups.values()),
        seconds_per_job=seconds_per_job,
        warn_above=warn_above,
        request_memory=request_memory,
    )
    return CampaignPlan(
        manifest, tuple(tasks), tuple(labeled), files, warnings=tuple(notices)
    )


def plan_map(
    fn: Any,
    items: Iterable[Any],
    *,
    shared: Mapping[str, Any] | None = None,
    weights: Iterable[float] | None = None,
    jobs: int | None = None,
    seconds_per_job: float | None = None,
    warn_above: float = 86_400,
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
        About how many seconds each item takes on one core. ``jobs`` balances the tasks
        with these times. For that, any numbers in the right proportion are enough, but
        the times that the plan shows are then wrong. By default, the time is unknown
        and all items count the same.
    jobs : int, optional
        Group the items into at most this many tasks that take about equally long.
    seconds_per_job : float, optional
        Group the items into tasks that take about this many seconds. This needs
        ``weights``. Pass this or ``jobs``, not both. By default, each item is one
        task.
    warn_above : float, optional
        Warn about each item that takes longer than this many seconds, by ``weights``.
        Default 86,400, which is a day.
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
    jobs, seconds_per_job = check_packing(jobs, seconds_per_job)
    memory_bytes = parse_memory(request_memory)
    items_list = list(items)
    if not items_list:
        raise ValueError("items is empty")

    if shared is not None and not isinstance(shared, Mapping):
        raise TypeError(f"shared must be a mapping or None; got {type(shared).__name__}")
    shared_dict = dict(shared) if shared is not None else None

    times = None if weights is None else [float(w) for w in weights]
    if times is not None:
        if len(times) != len(items_list):
            raise ValueError(
                f"weights has {len(times)} entries but items has {len(items_list)}"
            )
        if any(not math.isfinite(t) or t <= 0 for t in times):
            raise ValueError("all weights must be positive finite numbers")

    notices: list[str] = []
    for idx, seconds in enumerate(times or ()):
        if seconds > warn_above:
            msg = _too_long(
                f"item {idx}", seconds, warn_above, "dividing it into several items"
            )
            if strict:
                raise ValueError(msg)
            notices.append(msg)
            warnings.warn(msg, PyPhiWarning, stacklevel=2)

    overrides = wire_overrides()

    # Pre-validate serializability of items & shared payload before write().
    if shared_dict is not None:
        serialize.dumps(MapSharedPayload(kwargs=shared_dict), format="msgpack")

    tasks: list[MapTask] = []
    records: list[TaskRecord] = []
    for task_id, indices in enumerate(
        _pack(len(items_list), times, jobs, seconds_per_job)
    ):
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
        tasks.append(task)
        records.append(
            TaskRecord(
                task_id=task_id,
                kind=task.kind,
                estimated_seconds=(
                    None if times is None else math.fsum(times[i] for i in indices)
                ),
                memory_bytes=memory_bytes,
                item_indices=tuple(indices),
            )
        )
    manifest = CampaignManifest(
        kind="map",
        pyphi_version=_pyphi_version(),
        active_version=config.formalism.iit.version,
        config_overrides=overrides,
        config_digests=config_digests(overrides, (None,)),
        tasks=tuple(records),
        fn_ref=fn_ref,
        n_items=len(items_list),
        cell_seconds=tuple(times or ()),
        jobs=jobs,
        seconds_per_job=seconds_per_job,
        warn_above=warn_above,
        request_memory=request_memory,
    )
    files = {}
    if shared_dict is not None:
        files[SHARED_FILENAME] = MapSharedPayload(kwargs=shared_dict)
    return CampaignPlan(manifest, tuple(tasks), (), files, warnings=tuple(notices))
