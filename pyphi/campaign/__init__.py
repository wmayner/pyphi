"""Run many analyses as independent tasks, on one machine or on a cluster.

A campaign is a directory of task files made from a sweep, from a cause-effect
analysis divided into parts, or from a Python ``map``. Each task writes its own
output file, so a run that stops can continue with the tasks that are left. The
same directory can be run locally, with Dask, or as HTCondor or Slurm jobs.

The steps are as follows. The functions here that take a campaign directory do
the same as the methods of :class:`~pyphi.campaign.Campaign`.

1. Plan. :meth:`.Campaign.sweep`, :meth:`.Campaign.ces` and
   :meth:`.Campaign.map` return a :class:`~pyphi.campaign.CampaignPlan`, which
   gives the number of tasks and their estimated cost. Nothing is written to
   disk.
2. Write. :meth:`.CampaignPlan.write` creates the directory and returns a
   :class:`~pyphi.campaign.Campaign`. :func:`prepare`, :func:`prepare_ces` and
   :func:`prepare_map` plan and write in one call.
3. Run. :func:`run` computes the tasks locally or with Dask. For HTCondor and
   Slurm, :meth:`.Campaign.stage` writes the job files, and
   :meth:`.Campaign.submit` writes and submits them.
4. Check. :func:`status` reports which tasks are done, failed or pending, and
   :func:`~pyphi.campaign.errors` returns the traceback of each failure.
5. Collect. :func:`~pyphi.campaign.collect` puts the results of the tasks
   together.

See :doc:`/howto/campaigns` for a guide with examples.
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
    """Open an existing campaign directory.

    Parameters
    ----------
    directory : Path or str
        A directory made by :meth:`.CampaignPlan.write` or :func:`prepare`.

    Returns
    -------
    Campaign
        The campaign, with whatever tasks have been completed so far.

    Raises
    ------
    FileNotFoundError
        If ``directory`` has no ``manifest.json``.
    ValueError
        If the directory uses another version of the campaign format. Finish
        that campaign with the version of PyPhi that made it, or prepare a new
        one.
    """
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
    """Plan a sweep and write it to a new campaign directory.

    The same as :meth:`.Campaign.sweep` followed by :meth:`.CampaignPlan.write`.
    To see the number of tasks and their cost before anything is written, call
    those two instead.

    A sweep computes one result for each cell: a combination of a substrate, a
    version of IIT, a candidate system and a state. Each task computes one or
    more cells. After :meth:`.Campaign.run` has computed them,
    :meth:`.Campaign.collect` returns the same table and results as
    :func:`pyphi.sweep`. To divide the analysis of a single large system into
    several tasks, use :func:`prepare_ces`.

    Parameters
    ----------
    substrates : Substrate, sequence, or mapping
        One substrate, a sequence of them (labeled by position), or a mapping
        from label to substrate. Labels become part of file names, so they may
        contain only letters, digits, ``_`` and ``-``.
    states : tuple, iterable of tuples, or "all"
        One state, several states, or every state of each substrate. States
        given explicitly apply to every substrate.
    subsets : "full", "all", tuple, or iterable of tuples, optional
        The candidate systems, as unit indices or labels. ``"full"`` (the
        default) is the whole substrate and ``"all"`` is every nonempty subset
        of its units.
    formalisms : iterable of str, optional
        Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its
        complete preset. By default, the active configuration is used as it is.
    compute : {"sia", "ces", "distinctions"}, None, or callable, optional
        What to compute in each cell, as in :func:`pyphi.sweep`. The default,
        ``"sia"``, finds φₛ. None gives the full
        :class:`~pyphi.analysis.Analysis`. A callable takes a
        :class:`~pyphi.system.System` and must be defined at the top level of a
        module that the workers can import.
    scope : CESScope, optional
        Limits on the mechanisms and purviews to evaluate. Not available with
        ``compute="sia"`` or a callable.
    congruent : bool, optional
        With ``compute="distinctions"``, False keeps the distinctions that are
        not congruent with the system's specified state. Default True.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a cell whose state the substrate cannot reach. By
        default, skip it if ``states`` or ``subsets`` is ``"all"``, and
        otherwise treat it as an error. The check happens when the task runs, so
        the error is reported by :meth:`.Campaign.errors`.
    directory : Path or str
        The directory to create. It must not exist.
    jobs : int, optional
        Group the cells into at most this many tasks of similar estimated cost.
    units_per_job : float, optional
        Group the cells into tasks of about this many work units.
        :func:`pyphi.cost.units_for_runtime` gives the number for a running
        time. Pass this or ``jobs``, not both. By default, each cell is one
        task.
    infeasible_threshold : float, optional
        Warn about each cell whose estimated cost is above this many work units,
        or could not be counted completely. Default ``1e9``.
    strict : bool, optional
        If True, such a cell is an error instead of a warning. Default False.
    request_memory : str, optional
        The memory to request for each cluster job, in MB or GB. Default
        ``"4GB"``.
    backend : CampaignBackend or str, optional
        Where the campaign will run, so that its job files are written now:
        ``"htcondor"`` (the default), ``"slurm"``, or a backend object with your
        settings. None writes no job files. Whatever is given here, the campaign
        can be run locally, and :meth:`.Campaign.stage` can write job files
        later.
    container_image : str, optional
        The container image for the HTCondor jobs. Used only when ``backend`` is
        the name ``"htcondor"``, as is ``request_disk``. Default
        ``"pyphi.sif"``.
    request_disk : str, optional
        The disk space to request for each HTCondor job. Default ``"4GB"``.

    Returns
    -------
    Campaign
        The new campaign. None of its tasks have run.

    Raises
    ------
    FileExistsError
        If ``directory`` exists.
    ValueError
        If an argument is invalid, no cells result from the axes, or ``strict``
        is True and a cell is above ``infeasible_threshold`` or could not be
        counted.

    Notes
    -----
    The active configuration is saved with the campaign and used for every task,
    wherever it runs, except that ``parallel`` is off within a task.
    """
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
    """Plan cause-effect analyses divided into tasks, and write a campaign directory.

    The same as :meth:`.Campaign.ces` followed by :meth:`.CampaignPlan.write`.
    Use it when the cause-effect structure of one system in one state is too
    much work for one job. Each task evaluates some of the mechanisms, purviews
    or partitions, and :meth:`.Campaign.collect` combines them into the
    structure. For many small analyses, use :func:`prepare`.

    Parameters
    ----------
    substrates : Substrate, sequence, or mapping
        One substrate, a sequence of them (labeled by position), or a mapping
        from label to substrate. Labels become part of file names, so they may
        contain only letters, digits, ``_`` and ``-``.
    states : tuple, iterable of tuples, or "all"
        One state, several states, or every state of each substrate.
    subsets : "full", "all", tuple, or iterable of tuples, optional
        The candidate systems, as unit indices or labels. ``"full"`` (the
        default) is the whole substrate and ``"all"`` is every nonempty subset
        of its units.
    formalisms : iterable of str, optional
        Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its
        complete preset. By default, the active configuration is used as it is.
    scope : CESScope, optional
        Limits on the mechanisms and purviews to evaluate. By default, all of
        them are.
    compute : {"ces", "distinctions"}, optional
        ``"ces"`` (the default) gives the cause-effect structure.
        ``"distinctions"`` gives the distinctions alone, without the partition
        search for φₛ and without relations.
    congruent : bool, optional
        With ``compute="distinctions"``, False keeps the distinctions that are
        not congruent with the system's specified state, which then doesn't have
        to be found. Default True.
    on_unreachable : {"skip", "raise"}, optional
        What to do with a state that the substrate cannot reach. By default,
        skip it if ``states`` or ``subsets`` is ``"all"``, and otherwise raise
        :class:`~pyphi.exceptions.StateUnreachableError`.
    directory : Path or str
        The directory to create. It must not exist.
    units_per_job : float, optional
        The most work, in work units, that one task should do.
        :func:`pyphi.cost.units_for_runtime` gives the number for a running
        time. By default nothing is divided: the distinctions of a cell are one
        task (or one for each memory size) and its search for φₛ is another.
    limit : int, optional
        The most steps to spend on counting the work of each system. Raise it if
        planning fails because the limit was exceeded. Default 10⁸.
    workloads : dict, optional
        The mechanisms to evaluate and their costs, as returned by
        :func:`pyphi.cost.mechanism_workloads`, to avoid counting them again.
        Leaving out mechanisms narrows the scope of the result. Only for a
        single substrate, version and candidate system.
    sia : optional
        The system irreducibility analysis, if you have it already. The search
        for φₛ is then left out. Only for a single cell.
    resolution_state : optional
        The specified state with which distinctions must be congruent, as
        returned by
        :func:`~pyphi.formalism.iit4.system_intrinsic_specification`. φₛ is then
        not computed, and the 0 reported for it is a placeholder. For several
        cells, pass a mapping from state to specification, a mapping from
        ``(label, formalism, subset, state)`` to specification, or a callable
        that takes that tuple. Pass this or ``sia``, not both.
    ordering : {"bottleneck_first"}, optional
        The order in which partitions are tried when those of one purview are
        divided among tasks. By default, their usual order.
        ``"bottleneck_first"`` starts with the ones that cut the fewest existing
        connections, which may reach a partition with φ = 0 sooner but can also
        increase the work.
    infeasible_threshold : float, optional
        Warn about each task whose estimated cost is above this many work units.
        Default ``1e9``.
    strict : bool, optional
        If True, such a task is an error instead of a warning. Default False.
    request_memory : str, optional
        The least memory to request for a cluster job, in MB or GB. Tasks with
        larger purviews request more. Default ``"4GB"``.
    backend : CampaignBackend or str, optional
        Where the campaign will run, so that its job files are written now:
        ``"htcondor"`` (the default), ``"slurm"``, or a backend object with your
        settings. None writes no job files. Whatever is given here, the campaign
        can be run locally, and :meth:`.Campaign.stage` can write job files
        later.
    container_image : str, optional
        The container image for the HTCondor jobs. Used only when ``backend`` is
        the name ``"htcondor"``, as is ``request_disk``. Default
        ``"pyphi.sif"``.
    request_disk : str, optional
        The disk space to request for each HTCondor job. Default ``"4GB"``.

    Returns
    -------
    Campaign
        The new campaign. None of its tasks have run.

    Raises
    ------
    FileExistsError
        If ``directory`` exists.
    ValueError
        If an argument is invalid, the scope admits no mechanisms, no state is
        reachable, or a task is above ``infeasible_threshold`` and ``strict`` is
        True.

    Notes
    -----
    The active configuration is saved with the campaign and used for every task,
    wherever it runs, except that ``parallel`` is off within a task.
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
    """Plan a map of a function over items, and write a campaign directory.

    The same as :meth:`.Campaign.map` followed by :meth:`.CampaignPlan.write`.
    Use it for computations that are not a sweep, such as a function of your own
    that analyzes one perturbed substrate.

    Parameters
    ----------
    fn : callable
        The function to call with each item. It must be defined at the top level
        of a module that the workers can import, not in a notebook or
        ``__main__``.
    items : iterable
        The items. An item can be a PyPhi object, number, string, NumPy array,
        pandas DataFrame, or a nested list, tuple or dict of these. So can the
        value that ``fn`` returns.
    directory : Path or str
        The directory to create. It must not exist.
    shared : mapping, optional
        Keyword arguments that are the same in every call, as in
        ``fn(item, **shared)``. They are saved once.
    weights : iterable of float, optional
        The relative cost of each item, used to balance the tasks. By default,
        each item counts 1.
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
        The memory to request for each cluster job, in MB or GB. Default
        ``"4GB"``.
    backend : CampaignBackend or str, optional
        Where the campaign will run, so that its job files are written now:
        ``"htcondor"``, ``"slurm"``, or a backend object with your settings. By
        default no job files are written, and :meth:`.Campaign.stage` can write
        them later.

    Returns
    -------
    Campaign
        The new campaign. None of its tasks have run.

    Raises
    ------
    FileExistsError
        If ``directory`` exists.
    ValueError
        If an argument is invalid, ``items`` is empty, or ``fn`` cannot be
        imported by name.
    TypeError
        If ``fn`` is not callable, or an item cannot be saved.
    """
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
    """Report which tasks of a campaign are done, failed or pending.

    This only reads the directory, so it is safe while tasks are running.

    Parameters
    ----------
    directory : Path or str
        The campaign directory.

    Returns
    -------
    CampaignStatus
        The task numbers in each state.

    Raises
    ------
    RuntimeError
        If an output file doesn't belong to this campaign, for example because
        the task ran under another version of PyPhi.
    """
    return inspect_status(directory)


def sync(directory: Path | str, *, write_remaining_file: bool = True) -> CampaignStatus:
    """Take in the outputs that HTCondor jobs have returned.

    HTCondor puts returned outputs in ``outputs/incoming/``. This moves the
    complete ones to ``outputs/``, where they count as results. If the campaign
    has job files, it also rewrites ``remaining.txt``, the list of tasks that
    the next submission runs, and keeps any memory requests you edited there.

    Running, staging and collecting a campaign do this too. Call it yourself
    before you submit the existing job file again.

    Parameters
    ----------
    directory : Path or str
        The campaign directory.
    write_remaining_file : bool, optional
        False leaves ``remaining.txt`` as it is. Default True.

    Returns
    -------
    CampaignStatus
        The task numbers in each state afterwards.

    Raises
    ------
    RuntimeError
        If an output file doesn't belong to this campaign, for example because
        the task ran under another version of PyPhi.
    """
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
    """Run the tasks of a campaign that are not done, locally or with Dask.

    The same as :meth:`.Campaign.run`, for a directory.

    Parameters
    ----------
    directory : Path or str
        The campaign directory.
    backend : CampaignBackend or str, optional
        ``"local"`` (the default), ``"dask"``, or a
        :class:`~pyphi.campaign.LocalBackend` or
        :class:`~pyphi.campaign.DaskBackend`.
    task_ids : sequence of int, optional
        The tasks to run, counting from 0. Tasks that are done run again. By
        default, all failed and pending tasks run.
    workers : int, optional
        The number of tasks to run at once, up to the number of CPUs available.
        By default, as many as possible. ``workers``, ``mode`` and ``progress``
        are used only when ``backend`` is None or ``"local"``.
    mode : {"process", "thread", "sequential"}, optional
        Whether to run the tasks in separate processes (the default), in
        threads, or one after another in this process.
    progress : bool, optional
        Whether to show a progress bar. Default True.

    Returns
    -------
    CampaignStatus
        The task numbers in each state afterwards. A task that fails doesn't
        stop the others, so check ``failed``.

    Raises
    ------
    TypeError
        If ``backend`` is HTCondor or Slurm. Use :meth:`.Campaign.stage` or
        :meth:`.Campaign.submit` with those.
    """
    return Campaign.open(directory).run(
        backend=backend,
        task_ids=task_ids,
        workers=workers,
        mode=mode,
        progress=progress,
    )


# Preserved for internal sweep axis tests.
_ = _axis_as_json
