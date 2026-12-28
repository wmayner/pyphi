"""The ``Campaign`` class, which plans, runs and collects a campaign."""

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
    """A campaign directory, with methods to run its tasks and collect their results.

    A campaign is a set of independent tasks made from a sweep, from a
    cause-effect analysis divided into parts, or from a Python ``map``. Each
    task is a file, and so is each result, so a run that stops can continue with
    the tasks that are left, on the same machine or on another one.

    To make a campaign, call :meth:`sweep`, :meth:`ces` or :meth:`map`. They
    return a :class:`~pyphi.campaign.CampaignPlan`, which gives the number of
    tasks and their estimated cost and writes nothing.
    :meth:`.CampaignPlan.write` then creates the directory and returns a
    ``Campaign``. For a directory that already exists, use :meth:`open`.

    Next, call :meth:`run` to compute the tasks locally or with Dask, or
    :meth:`stage` or :meth:`submit` to use HTCondor or Slurm. :meth:`status`
    reports which tasks are done, failed or pending, and :meth:`errors` gives
    the traceback of each failure. :meth:`collect` returns the results: a
    :class:`~pyphi.sweeps.SweepResult`, or a list if the campaign is a ``map``.

    Parameters
    ----------
    directory : Path or str
        A campaign directory that exists.

    Notes
    -----
    The directory holds ``manifest.json`` (the tasks and their estimated costs),
    the inputs in ``substrates/`` and ``tasks/``, the results in ``outputs/``,
    and scheduler logs in ``logs/``. :meth:`stage` adds job files, such as
    ``pyphi.sub`` or ``pyphi.sbatch``. The directory can be copied to another
    machine that has the same version of PyPhi.

    The configuration that is active when the campaign is planned is saved with
    it and used for every task, except that ``parallel`` is off within a task.

    Examples
    --------
    >>> import math
    >>> import tempfile
    >>> from pathlib import Path
    >>> from pyphi.campaign import Campaign
    >>> plan = Campaign.map(math.sqrt, [1, 4, 9])
    >>> plan.n_tasks
    3
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     campaign = plan.write(Path(folder) / "roots")
    ...     status = campaign.run(mode="sequential", progress=False)
    ...     campaign.collect()
    [1.0, 2.0, 3.0]
    """

    def __init__(self, directory: Path | str) -> None:
        self._directory = Path(directory)
        self._manifest = load_manifest(self._directory)

    # ---- constructors ----

    @classmethod
    def open(cls, directory: Path | str) -> Campaign:
        """Open an existing campaign directory.

        Parameters
        ----------
        directory : Path or str
            A directory made by :meth:`.CampaignPlan.write`.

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
            that campaign with the version of PyPhi that made it, or prepare a
            new one.
        """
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
        """Plan a campaign that computes one result for each cell of a sweep.

        A cell is a combination of a substrate, a version of IIT, a candidate
        system and a state. Each task computes one or more cells, and
        :meth:`collect` returns the same table and results as
        :func:`pyphi.sweep`. To divide the analysis of a single large system
        into several tasks, use :meth:`ces`.

        Parameters
        ----------
        substrates : Substrate, sequence, or mapping
            One substrate, a sequence of them (labeled by position), or a
            mapping from label to substrate. Labels become part of file names,
            so they may contain only letters, digits, ``_`` and ``-``.
        states : tuple, iterable of tuples, or "all"
            One state, several states, or every state of each substrate. States
            given explicitly apply to every substrate.
        subsets : "full", "all", tuple, or iterable of tuples, optional
            The candidate systems, as unit indices or labels. ``"full"`` (the
            default) is the whole substrate and ``"all"`` is every nonempty
            subset of its units.
        formalisms : iterable of str, optional
            Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its
            complete preset. By default, the active configuration is used as it
            is.
        compute : {"sia", "ces", "distinctions"}, None, or callable, optional
            What to compute in each cell, as in :func:`pyphi.sweep`. The
            default, ``"sia"``, finds φₛ. None gives the full
            :class:`~pyphi.analysis.Analysis`. A callable takes a
            :class:`~pyphi.system.System` and must be defined at the top level
            of a module that the workers can import.
        scope : CESScope, optional
            Limits on the mechanisms and purviews to evaluate. Not available
            with ``compute="sia"`` or a callable.
        congruent : bool, optional
            With ``compute="distinctions"``, False keeps the distinctions that
            are not congruent with the system's specified state. Default True.
        on_unreachable : {"skip", "raise"}, optional
            What to do with a cell whose state the substrate cannot reach. By
            default, skip it if ``states`` or ``subsets`` is ``"all"``, and
            otherwise treat it as an error. The check happens when the task
            runs, so the error is reported by :meth:`errors`.
        jobs : int, optional
            Group the cells into at most this many tasks of similar estimated
            cost.
        units_per_job : float, optional
            Group the cells into tasks of about this many work units.
            :func:`pyphi.cost.units_for_runtime` gives the number for a running
            time. Pass this or ``jobs``, not both. By default, each cell is one
            task.
        infeasible_threshold : float, optional
            Warn about each cell whose estimated cost is above this many work
            units, or could not be counted completely. Default ``1e9``.
        strict : bool, optional
            If True, such a cell is an error instead of a warning. Default
            False.
        request_memory : str, optional
            The memory to request for each cluster job, in MB or GB. Default
            ``"4GB"``.

        Returns
        -------
        CampaignPlan
            The tasks and their estimated costs. Nothing is written to disk
            until you call its ``write`` method.

        Raises
        ------
        ValueError
            If an argument is invalid, no cells result from the axes, or
            ``strict`` is True and a cell is above ``infeasible_threshold`` or
            could not be counted.
        """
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
        """Plan a campaign that divides cause-effect analyses into several tasks.

        Use this when the cause-effect structure of one system in one state is
        too much work for one job. Each task evaluates some of the mechanisms,
        purviews or partitions, and :meth:`collect` combines them into the
        structure, with the same ties as an undivided analysis. For many small
        analyses, use :meth:`sweep`.

        Parameters
        ----------
        substrates : Substrate, sequence, or mapping
            One substrate, a sequence of them (labeled by position), or a
            mapping from label to substrate. Labels become part of file names,
            so they may contain only letters, digits, ``_`` and ``-``.
        states : tuple, iterable of tuples, or "all"
            One state, several states, or every state of each substrate.
        subsets : "full", "all", tuple, or iterable of tuples, optional
            The candidate systems, as unit indices or labels. ``"full"`` (the
            default) is the whole substrate and ``"all"`` is every nonempty
            subset of its units.
        formalisms : iterable of str, optional
            Versions of IIT, such as ``"IIT_4_0_2023"``, each applied with its
            complete preset. By default, the active configuration is used as it
            is.
        scope : CESScope, optional
            Limits on the mechanisms and purviews to evaluate. By default, all
            of them are.
        compute : {"ces", "distinctions"}, optional
            ``"ces"`` (the default) gives the cause-effect structure.
            ``"distinctions"`` gives the distinctions alone, without the
            partition search for φₛ and without relations.
        congruent : bool, optional
            With ``compute="distinctions"``, False keeps the distinctions that
            are not congruent with the system's specified state, which then
            doesn't have to be found. Default True.
        on_unreachable : {"skip", "raise"}, optional
            What to do with a state that the substrate cannot reach. By default,
            skip it if ``states`` or ``subsets`` is ``"all"``, and otherwise
            raise :class:`~pyphi.exceptions.StateUnreachableError`.
        units_per_job : float, optional
            The most work, in work units, that one task should do.
            :func:`pyphi.cost.units_for_runtime` gives the number for a running
            time. By default nothing is divided: the distinctions of a cell are
            one task (or one for each memory size) and its search for φₛ is
            another.
        limit : int, optional
            The most steps to spend on counting the work of each system. Raise
            it if planning fails because the limit was exceeded. Default 10⁸.
        workloads : dict, optional
            The mechanisms to evaluate and their costs, as returned by
            :func:`pyphi.cost.mechanism_workloads`, to avoid counting them
            again. Leaving out mechanisms narrows the scope of the result. Only
            for a single substrate, version and candidate system.
        sia : optional
            The system irreducibility analysis, if you have it already. The
            search for φₛ is then left out. Only for a single cell.
        resolution_state : optional
            The specified state with which distinctions must be congruent, as
            returned by
            :func:`~pyphi.formalism.iit4.system_intrinsic_specification`. φₛ is
            then not computed, and the 0 reported for it is a placeholder. For
            several cells, pass a mapping from state to specification, a mapping
            from ``(label, formalism, subset, state)`` to specification, or a
            callable that takes that tuple. Pass this or ``sia``, not both.
        ordering : {"bottleneck_first"}, optional
            The order in which partitions are tried when those of one purview
            are divided among tasks. By default, their usual order.
            ``"bottleneck_first"`` starts with the ones that cut the fewest
            existing connections, which may reach a partition with φ = 0 sooner
            but can also increase the work.
        infeasible_threshold : float, optional
            Warn about each task whose estimated cost is above this many work
            units. Default ``1e9``.
        strict : bool, optional
            If True, such a task is an error instead of a warning. Default
            False.
        request_memory : str, optional
            The least memory to request for a cluster job, in MB or GB. Tasks
            with larger purviews request more. Default ``"4GB"``.

        Returns
        -------
        CampaignPlan
            The tasks and their estimated costs. Nothing is written to disk
            until you call its ``write`` method.

        Raises
        ------
        ValueError
            If an argument is invalid, the scope admits no mechanisms, no state
            is reachable, or a task is above ``infeasible_threshold`` and
            ``strict`` is True.

        Notes
        -----
        With ``compute="distinctions"`` and ``congruent=True``, :meth:`collect`
        finds the specified state itself, which takes time of the order of 4ⁿ
        for *n* units. If that state is tied, the distinctions are returned
        without selecting the congruent ones.
        """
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
        """Plan a campaign that calls a function on each of a list of items.

        Use this for computations that are not a sweep, such as a function of
        your own that analyzes one perturbed substrate. :meth:`collect` returns
        the values in the order of the items.

        Parameters
        ----------
        fn : callable
            The function to call with each item. It must be defined at the top
            level of a module that the workers can import, not in a notebook or
            ``__main__``.
        items : iterable
            The items. An item can be a PyPhi object, number, string, NumPy
            array, pandas DataFrame, or a nested list, tuple or dict of these.
            So can the value that ``fn`` returns.
        shared : mapping, optional
            Keyword arguments that are the same in every call, as in
            ``fn(item, **shared)``. They are saved once.
        weights : iterable of float, optional
            The relative cost of each item, used to balance the tasks. By
            default, each item counts 1.
        jobs : int, optional
            Group the items into at most this many tasks of similar cost.
        units_per_job : float, optional
            Group the items into tasks whose weights add up to about this much.
            Pass this or ``jobs``, not both. By default, each item is one task.
        infeasible_threshold : float, optional
            Warn about each item whose weight is above this. Default ``1e9``.
        strict : bool, optional
            If True, such an item is an error instead of a warning. Default
            False.
        request_memory : str, optional
            The memory to request for each cluster job, in MB or GB. Default
            ``"4GB"``.

        Returns
        -------
        CampaignPlan
            The tasks. Nothing is written to disk until you call its ``write``
            method.

        Raises
        ------
        ValueError
            If an argument is invalid, ``items`` is empty, or ``fn`` cannot be
            imported by name.
        TypeError
            If ``fn`` is not callable, or an item cannot be saved.
        """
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
        """The campaign directory."""
        return self._directory

    @property
    def manifest(self) -> CampaignManifest:
        """The tasks, axes and settings that ``manifest.json`` contains."""
        return self._manifest

    @property
    def kind(self) -> Literal["sweep", "ces", "map"]:
        """The kind of campaign, which is ``"sweep"``, ``"ces"`` or ``"map"``."""
        return self._manifest.kind

    @property
    def n_tasks(self) -> int:
        """The number of tasks."""
        return len(self._manifest.tasks)

    @property
    def n_cells(self) -> int:
        """The number of cells, or of items if the campaign is a map."""
        if self._manifest.kind == "map":
            return self._manifest.n_items
        return (
            len(self._manifest.cells)
            if self._manifest.cells
            else len(self._manifest.tasks)
        )

    # ---- lifecycle methods ----

    def status(self) -> CampaignStatus:
        """Report which tasks are done, failed or pending.

        This only reads the directory, so it is safe while tasks are running.

        Returns
        -------
        CampaignStatus
            The task numbers in each state.

        Raises
        ------
        RuntimeError
            If an output file doesn't belong to this campaign, for example
            because the task ran under another version of PyPhi.
        """
        return inspect_status(self._directory, manifest=self._manifest)

    def sync(self, *, write_remaining_file: bool = True) -> CampaignStatus:
        """Take in the outputs that HTCondor jobs have returned.

        HTCondor puts returned outputs in ``outputs/incoming/``. This moves the
        complete ones to ``outputs/``, where they count as results. If the
        campaign has job files, it also rewrites ``remaining.txt``, the list of
        tasks that the next submission runs, and keeps any memory requests you
        edited there.

        :meth:`run`, :meth:`stage` and :meth:`collect` do this too. Call it
        yourself before you submit the existing job file again.

        Parameters
        ----------
        write_remaining_file : bool, optional
            False leaves ``remaining.txt`` as it is. Default True.

        Returns
        -------
        CampaignStatus
            The task numbers in each state afterwards.

        Raises
        ------
        RuntimeError
            If an output file doesn't belong to this campaign, for example
            because the task ran under another version of PyPhi.
        """
        result = sync_directory(
            self._directory,
            manifest=self._manifest,
            write_remaining_file=write_remaining_file,
        )
        assert isinstance(result, CampaignStatus)
        return result

    def stage(self, backend: CampaignBackend | str) -> list[Path]:
        """Write the job files for running the remaining tasks on a cluster.

        Submit the campaign afterwards by running ``condor_submit pyphi.sub`` or
        ``sbatch pyphi.sbatch`` in the campaign directory. :meth:`submit` does
        both steps if you are on the submitting machine. Call this again after
        failures to write job files for the tasks that are left.

        Parameters
        ----------
        backend : CampaignBackend or str
            ``"htcondor"``, ``"slurm"``, or an
            :class:`~pyphi.campaign.HTCondorBackend` or
            :class:`~pyphi.campaign.SlurmBackend` with your settings, such as
            the container image and the files with your own code.

        Returns
        -------
        list of Path
            The files to submit and the task list they read. Empty for
            ``"local"`` and ``"dask"``, which need no files.

        Raises
        ------
        ValueError
            If the backend's code or data files differ from those of the first
            staging, or are added after some tasks have run. All the tasks of a
            campaign have to use the same files.
        """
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
        """Run the tasks that are not done, locally or with Dask.

        Each result is saved as soon as its task finishes, so you can interrupt
        this and call it again. For HTCondor and Slurm, use :meth:`stage` or
        :meth:`submit`.

        Parameters
        ----------
        backend : CampaignBackend or str, optional
            ``"local"`` (the default), ``"dask"``, or a
            :class:`~pyphi.campaign.LocalBackend` or
            :class:`~pyphi.campaign.DaskBackend`.
        task_ids : sequence of int, optional
            The tasks to run, counting from 0. Tasks that are done run again. By
            default, all failed and pending tasks run.
        workers : int, optional
            The number of tasks to run at once, up to the number of CPUs
            available. By default, as many as possible. ``workers``, ``mode``
            and ``progress`` are used only when ``backend`` is None or
            ``"local"``.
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
            If ``backend`` is HTCondor or Slurm.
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
        """Write the job files for the remaining tasks and submit them.

        This runs ``condor_submit`` or ``sbatch``, so call it on a machine that
        can submit jobs. Elsewhere, use :meth:`stage` and submit the files
        yourself.

        Parameters
        ----------
        backend : CampaignBackend or str
            ``"htcondor"``, ``"slurm"``, or an
            :class:`~pyphi.campaign.HTCondorBackend` or
            :class:`~pyphi.campaign.SlurmBackend` with your settings.

        Returns
        -------
        str
            What the command printed, or a message that no tasks remain.

        Raises
        ------
        FileNotFoundError
            If the command is not installed on this machine.
        subprocess.CalledProcessError
            If the command fails.
        TypeError
            If ``backend`` is local or Dask. Use :meth:`run` with those.
        """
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
        """Return the traceback of each cell or item that failed.

        Returns
        -------
        list of TaskError
            One entry for each failure, in the order of the tasks. Empty if
            nothing has failed so far.
        """
        return collect_errors(self._directory)

    def metrics(self) -> pd.DataFrame:
        """Return the running time, estimated cost and cache use of each task.

        Returns
        -------
        pandas.DataFrame
            One row for each task that has run, including failed ones, whose
            ``status`` is ``"error"``. ``wall_s`` and ``cpu_s`` are seconds,
            ``units`` is the estimated cost in work units, and
            ``seconds_per_unit`` is ``cpu_s / units``. Cache counts are missing
            for tasks that ran in threads, which share their caches.
        """
        return collect_metrics(self._directory)

    def calibrate(self) -> CalibrationResult:
        """Measure how much CPU time a work unit takes on the machine that ran the tasks.

        Use the result's :meth:`~.CalibrationResult.units_for_runtime` to choose
        ``units_per_job`` for the next campaign.

        Returns
        -------
        CalibrationResult
            The CPU seconds for each work unit, over all the completed tasks.

        Raises
        ------
        ValueError
            If no task has been completed.
        """
        return calibrate_metrics(self._directory)

    def collect(
        self,
        *,
        partial: bool = False,
        sia: Any = None,
        resolution_state: Any = None,
    ) -> SweepResult | list[Any]:
        """Put the results of the tasks together.

        Parameters
        ----------
        partial : bool, optional
            If True, collect what has been completed and warn about the rest. If
            False (the default), all tasks must be done.
        sia : optional
            For a ``ces`` campaign with a single cell, the system irreducibility
            analysis to use instead of the one the tasks computed.
        resolution_state : optional
            For a ``ces`` campaign, the specified state to use instead of the
            one from the system irreducibility analysis, as in :meth:`ces`. φₛ
            is then not computed, and the 0 reported for it is a placeholder.

        Returns
        -------
        SweepResult or list
            For a sweep or ``ces`` campaign, a
            :class:`~pyphi.sweeps.SweepResult`, even if there is one cell. For a
            map, a list in the order of the items. Use :meth:`collect_one` to
            get a single result by itself.

        Raises
        ------
        RuntimeError
            If some tasks have failed or are pending and ``partial`` is False,
            or if an output file doesn't belong to this campaign.
        ValueError
            If ``sia`` or ``resolution_state`` doesn't apply to this campaign.

        Notes
        -----
        In a partial result, a sweep leaves out the cells of unfinished tasks,
        and a map has ``pyphi.campaign.MISSING`` in the place of each missing
        value. A cause-effect structure has only the mechanisms that were
        completed, and its :meth:`scope_report` lists what is missing.
        """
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
        """Return the result of a campaign that has one cell or one item.

        Parameters
        ----------
        partial : bool, optional
            If True, return a cause-effect structure even if some of its tasks
            are missing. Default False.
        sia, resolution_state : optional
            As in :meth:`collect`.

        Returns
        -------
        object
            The result itself, such as a
            :class:`~pyphi.models.ces.CauseEffectStructure`.

        Raises
        ------
        ValueError
            If the campaign has more than one cell or item, or its only cell was
            skipped.
        RuntimeError
            As in :meth:`collect`.
        """
        return _collect_one(
            self._directory,
            partial=partial,
            sia=sia,
            resolution_state=resolution_state,
        )

    def scope_reports(self) -> dict[tuple[Any, ...], ScopeReport]:
        """Return what each cell of a collected ``ces`` campaign covered.

        Returns
        -------
        dict
            A :class:`~pyphi.campaign.ScopeReport` for each
            ``(label, formalism, subset, state)``.

        Raises
        ------
        FileNotFoundError
            If the campaign has not been collected.
        """
        return _scope_reports(self._directory)

    def scope_report(self) -> ScopeReport:
        """Return what a collected ``ces`` campaign with a single cell covered.

        Returns
        -------
        ScopeReport
            The mechanisms that were computed and the bounds that follow.

        Raises
        ------
        FileNotFoundError
            If the campaign has not been collected.
        ValueError
            If the campaign has several cells. Use :meth:`scope_reports`.
        """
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
