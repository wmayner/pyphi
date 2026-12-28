"""The ``Campaign`` class, which plans, runs and collects a campaign."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any
from typing import Literal

import pandas as pd

from pyphi.campaign.backends import CampaignBackend
from pyphi.campaign.backends import resolve_backend
from pyphi.campaign.collector import calibrate_metrics
from pyphi.campaign.collector import collect_errors
from pyphi.campaign.collector import collect_metrics
from pyphi.campaign.collector import collect_results
from pyphi.campaign.collector import load_scope_reports
from pyphi.campaign.models import CalibrationResult
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import ScopeReport
from pyphi.campaign.models import TaskError
from pyphi.campaign.models import format_estimate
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
    tasks and their estimated time and writes nothing.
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
        self._directory = Path(directory).absolute()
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
            If ``manifest.json`` is damaged, or the directory uses another version of
            the campaign format. In that case, finish the campaign with the version of
            PyPhi that made it, or prepare a new one.
        """
        return cls(directory)

    sweep = staticmethod(plan_sweep)
    ces = staticmethod(plan_ces)
    map = staticmethod(plan_map)

    # ---- properties ----

    @property
    def directory(self) -> Path:
        """The absolute path of the campaign directory."""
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
        return self._manifest.n_cells

    # ---- lifecycle methods ----

    def status(self) -> CampaignStatus:
        """Report which tasks are done, failed or pending.

        This only reads the directory, so it is safe while tasks are running.

        Returns
        -------
        CampaignStatus
            The task numbers in each state.
        """
        return inspect_status(self._directory, self._manifest)

    def sync(self) -> CampaignStatus:
        """Report the state of each task, and list those that are left for new jobs.

        If the campaign has job files, this rewrites ``remaining.txt``, the list
        of tasks that the next HTCondor submission runs. Memory requests that
        you edited there are kept.

        :meth:`run` and :meth:`stage` do this too. Call it yourself before you
        submit the existing job file again.

        Returns
        -------
        CampaignStatus
            The task numbers in each state.
        """
        return sync_directory(self._directory, self._manifest)

    def stage(self, backend: CampaignBackend | str) -> list[Path]:
        """Write the job files for running the remaining tasks on a cluster.

        Submit the campaign afterwards by running ``condor_submit pyphi.sub`` or
        ``sbatch pyphi.sbatch`` in the campaign directory. For more than 1,000
        tasks on Slurm, a warning gives the commands to run instead.
        :meth:`submit` does both steps if you are on the submitting machine. Call
        this again after failures to write job files for the tasks that are left.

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
            The job file, and the list of tasks with their memory. Empty for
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
        mode: Literal["process", "thread", "sequential"] | None = None,
        progress: bool | None = None,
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
            For a local run, the number of tasks to run at once, up to the
            number of CPUs available. By default, as many as possible.
        mode : {"process", "thread", "sequential"}, optional
            For a local run, whether to run the tasks in separate processes (the
            default), in threads, or one after another in this process.
        progress : bool, optional
            Whether to show a progress bar. By default,
            ``pyphi.config.progress_bars``.

        Returns
        -------
        CampaignStatus
            The task numbers in each state afterwards. A task that fails doesn't
            stop the others, so check ``failed``.

        Raises
        ------
        TypeError
            If ``backend`` is HTCondor or Slurm, or if ``workers``, ``mode`` or
            ``progress`` is combined with a backend object, which has its own.
        """
        options = {"workers": workers, "mode": mode, "progress": progress}
        resolved = resolve_backend(
            "local" if backend is None else backend,
            **{name: value for name, value in options.items() if value is not None},
        )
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
        """Return why tasks failed.

        Returns
        -------
        list of TaskError
            One entry for each cell or item with an error, or for each task that
            failed as a whole, in the order of the tasks. Empty if nothing has
            failed so far.
        """
        return collect_errors(self._directory, self._manifest)

    def metrics(self) -> pd.DataFrame:
        """Return the running time, estimated time and cache use of each task.

        Returns
        -------
        pandas.DataFrame
            One row for each task that has run, including failed ones, whose
            ``status`` is ``"error"``. ``wall_s`` is the elapsed time, ``cpu_s``
            the CPU time and ``estimated_s`` the estimated CPU time, in seconds, and
            ``ratio`` is ``cpu_s / estimated_s``. These two are missing if the time
            is unknown (see :attr:`.CampaignPlan.estimated_seconds`). Cache counts are
            missing for tasks that ran in threads, which share their caches. They and
            the CPU time are missing for tasks that used several processes.
        """
        return collect_metrics(self._directory, self._manifest)

    def calibrate(self) -> CalibrationResult:
        """Compare the CPU time of the completed tasks with the estimate.

        If the ``ratio`` is 2, they took twice as long as estimated. For tasks of about
        an hour on the same machines, plan the next campaign with
        ``seconds_per_job=3600 / ratio``. Tasks of less than a second make the ratio too
        high, because each also needs some milliseconds to start.

        Returns
        -------
        CalibrationResult
            How many times as long as estimated the tasks took, over all of them and for
            each kind of task.

        Raises
        ------
        ValueError
            If no task has been completed, or their times were not estimated.
        """
        return calibrate_metrics(self.metrics())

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
            is then NaN, even if the tasks computed it.

        Returns
        -------
        SweepResult or list
            For a sweep or ``ces`` campaign, a
            :class:`~pyphi.sweeps.SweepResult`, even if there is one cell. Its
            ``provenance.wall_time`` is the time that the tasks took together.
            For a map, a list in the order of the items. Use :meth:`collect_one`
            to get a single result by itself.

        Raises
        ------
        RuntimeError
            If some tasks have failed or are pending and ``partial`` is False.
        ValueError
            If ``sia`` or ``resolution_state`` doesn't apply to this campaign.

        Notes
        -----
        A partial result has everything that was computed, also by tasks in which
        something else failed. A sweep leaves out the other cells, and a map has
        ``pyphi.campaign.MISSING`` in the place of each missing value. A
        cause-effect structure has only the mechanisms that were completed, and
        its :meth:`scope_report` lists what is missing. If that includes the
        analysis of the system, φₛ is NaN.

        Without write access to the directory, you can still collect the results.
        For a ``ces`` campaign, a warning then says that :meth:`scope_report` has
        not been updated.
        """
        return collect_results(
            self._directory,
            self._manifest,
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
        if self.n_cells != 1:
            raise ValueError(
                f"collect_one requires exactly 1 planned result; got {self.n_cells}"
            )
        collected = self.collect(
            partial=partial, sia=sia, resolution_state=resolution_state
        )
        items = collected.results if isinstance(collected, SweepResult) else collected
        if len(items) != 1:
            raise ValueError(
                f"collect_one requires exactly 1 collected result; got {len(items)}"
            )
        return items[0]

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
        return load_scope_reports(self._directory)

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
        reports = self.scope_reports()
        if len(reports) != 1:
            raise ValueError(
                f"scope_report requires a single-cell campaign (got {len(reports)} "
                "cells); use scope_reports() for multi-cell campaigns"
            )
        return next(iter(reports.values()))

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
            Row("Estimated CPU time", format_estimate(st.estimated_seconds)),
        ]
        return Description(
            title="Campaign",
            subtitle=f"{self.kind} ({len(st.done)}/{st.n_tasks} tasks done)",
            sections=(Section(rows=tuple(rows)),),
            compact=(
                f"Campaign({self._directory}, kind={self.kind!r}, "
                f"done={len(st.done)}/{st.n_tasks})"
            ),
        )
