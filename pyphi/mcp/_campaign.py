# pyright: strict
"""The tools of the server that prepare, follow and collect campaigns."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from ._state import Units
from ._state import call_text
from ._state import get_result
from ._state import get_substrate
from ._state import results
from ._state import scope_from_json
from ._summaries import result_summary


def _absolute(directory: str) -> str:
    """Return the path of a campaign's directory, with ``~`` expanded.

    Raises
    ------
    ValueError
        If the path is relative. The working directory of the server depends on the
        client that started it, so the user would not know where the campaign is.
    """
    path = Path(directory).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"directory must be an absolute path, but got {directory!r}. A "
            "relative path would be resolved against the server's working "
            f"directory ({Path.cwd()}), which is rarely the one meant."
        )
    return str(path)


def _open(directory: str) -> Any:
    """Return the campaign in a directory."""
    from pyphi.campaign import Campaign

    return Campaign.open(_absolute(directory))


def _write(plan: Any, directory: str) -> dict[str, Any]:
    """Write the tasks of a planned campaign, and return its status."""
    return _status(plan.write(directory, backend="htcondor").status())


def _status(status: Any) -> dict[str, Any]:
    return {"card": str(status), "status": asdict(status)}


def prepare_ces_campaign(
    handle: str,
    state: list[int],
    directory: str,
    seconds_per_job: float | None = None,
    subset: Units | None = None,
    scope: dict[str, Any] | None = None,
    formalism: str | None = None,
    sia_ref: str | None = None,
    limit: int = 100_000_000,
) -> dict[str, Any]:
    """Divide the analysis of one large system into tasks for an HTCondor cluster.

    Use this if the cause-effect structure of one system in one state is too much work
    for one job. For many smaller analyses, use ``prepare_campaign``. Read
    ``get_iit_reference("campaigns")`` first.

    This only writes the tasks to a new directory. The user then submits them from there
    with ``condor_submit pyphi.sub``, or runs them on one machine with
    ``pyphi-campaign run-remaining <directory>``. ``campaign_status`` reports their
    progress, and ``collect_campaign`` combines their outputs.

    Parameters
    ----------
    handle, state, subset, formalism
        As for ``analyze``.
    directory : str
        The directory to create, as an absolute path. It must not exist.
    seconds_per_job : float, optional
        The longest that one task should take, in seconds on one core, by PyPhi's
        estimate. ``campaign_metrics`` compares the estimate with an earlier campaign. By
        default, the distinctions are one task and the search for φₛ another.
    scope : dict, optional
        The mechanisms and purviews to evaluate, in the form that ``estimate_cost``
        describes. By default, all of them.
    sia_ref : str, optional
        The handle of a result of ``analyze`` with ``compute="sia"`` for the same system.
        The campaign then leaves out the search for φₛ.
    limit : int, optional
        The most steps to spend on counting the work. Raise it if the call fails because
        the limit was exceeded. By default, 10⁸.

    Returns
    -------
    dict
        As for ``campaign_status``.
    """
    from pyphi.campaign import Campaign

    substrate = get_substrate(handle)
    directory = _absolute(directory)
    plan = Campaign.ces(
        substrate,
        states=tuple(state),
        subsets="full" if subset is None else [tuple(subset)],
        scope=scope_from_json(scope),
        seconds_per_job=seconds_per_job,
        formalisms=formalism,
        sia=None if sia_ref is None else get_result(sia_ref),
        limit=limit,
    )
    return _write(plan, directory)


def prepare_campaign(
    handles: list[str],
    directory: str,
    states: Any = "all",
    subsets: Any = "full",
    formalisms: list[str] | None = None,
    compute: str = "sia",
    jobs: int | None = None,
    seconds_per_job: float | None = None,
) -> dict[str, Any]:
    """Divide a sweep into tasks for an HTCondor cluster.

    A sweep analyzes each combination of a substrate, a version of IIT, a system and a
    state. To divide the analysis of a single large system, use ``prepare_ces_campaign``.
    Read ``get_iit_reference("campaigns")`` first.

    This only writes the tasks to a new directory. The user then submits them from there
    with ``condor_submit pyphi.sub``, or runs them on one machine with
    ``pyphi-campaign run-remaining <directory>``. ``campaign_status`` reports their
    progress, and ``collect_campaign`` combines their outputs.

    Parameters
    ----------
    handles : list of str
        The handles of the substrates. They label the substrates in the results.
    directory : str
        The directory to create, as an absolute path. It must not exist.
    states : str or list
        ``"all"``, the default, for every state of each substrate, or one state, or a
        list of states.
    subsets : str or list
        The systems, as unit indices or labels: ``"full"``, the default, for the whole
        substrate, ``"all"`` for every nonempty subset of its units, one subset, or a
        list of subsets.
    formalisms : list of str, optional
        The versions of IIT, as for ``analyze``.
    compute : str
        What to compute, as for ``analyze``. The default is ``"sia"``, only φₛ.
    jobs : int, optional
        The largest number of tasks. They take about equally long.
    seconds_per_job : float, optional
        About how many seconds each task should take on one core, by PyPhi's estimate.
        Pass this or ``jobs``, not both. By default, each analysis is one task.

    Returns
    -------
    dict
        As for ``campaign_status``.
    """
    from pyphi.campaign import Campaign

    directory = _absolute(directory)
    plan = Campaign.sweep(
        {handle: get_substrate(handle) for handle in handles},
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        compute=compute,
        jobs=jobs,
        seconds_per_job=seconds_per_job,
    )
    return _write(plan, directory)


def campaign_status(directory: str, sync: bool = False) -> dict[str, Any]:
    """Report which tasks of a campaign are done, failed or pending.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.
    sync : bool
        Whether to also update the list of tasks that the next submission runs. Do this
        before the user submits the campaign again. By default, nothing in the directory
        is changed.

    Returns
    -------
    dict
        ``card``, the report as text, and ``status``, with the numbers of the tasks that
        are ``done``, ``failed`` and ``pending``. ``estimated_seconds`` is the estimated
        CPU time of all the tasks, or null if it is unknown.
    """
    campaign = _open(directory)
    return _status(campaign.sync() if sync else campaign.status())


def campaign_errors(directory: str) -> dict[str, Any]:
    """Return the traceback of each failed analysis in a campaign.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.

    Returns
    -------
    dict
        ``n_errors``, and ``errors``, a list with the number of the task (``task_id``),
        the position of the analysis in the task (``entry_index``), the ``kind`` of task,
        the last line of the error (``summary``) and its full ``traceback``.
    """
    errors = _open(directory).errors()
    return {
        "n_errors": len(errors),
        "errors": [{**asdict(error), "summary": error.summary_line} for error in errors],
    }


def campaign_metrics(directory: str) -> dict[str, Any]:
    """Return the running time, estimated time and cache use of a campaign's tasks.

    Use ``calibration`` to choose ``seconds_per_job`` for the next campaign on the same
    machines: divide the seconds that a task should take by ``ratio``.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.

    Returns
    -------
    dict
        ``n_outputs``, the number of tasks that have run; ``tasks``, a record for each of
        them, with the elapsed time (``wall_s``), the CPU time (``cpu_s``) and its
        estimate (``estimated_s``) in seconds; and ``calibration``. In it, ``ratio`` says
        how many times as long as estimated all the completed tasks took, and ``by_kind``
        is the median for each kind of task. It is null if there is nothing to compare.
    """
    campaign = _open(directory)
    tasks = campaign.metrics()
    try:
        calibration = asdict(campaign.calibrate())
    except ValueError:
        calibration = None
    return {
        "n_outputs": len(tasks),
        # JSON has no NaN.
        "tasks": tasks.astype(object).where(tasks.notna(), None).to_dict("records"),
        "calibration": calibration,
    }


def collect_campaign(directory: str, partial: bool = False) -> dict[str, Any]:
    """Combine the outputs of a campaign's tasks into one result.

    The result is the same as if PyPhi had computed it without a campaign. The server
    stores it, as it does the results of ``analyze``.

    Parameters
    ----------
    directory : str
        The directory of the campaign, as an absolute path.
    partial : bool
        Whether to combine what has been completed if some tasks failed or are pending.
        By default, that is an error, which says what is missing.

    Returns
    -------
    dict
        ``result_ref``, the handle of the result. For a sweep, also the number of
        ``rows`` in its table and the number of analyses that were ``skipped`` because
        the substrate cannot reach the state. For one cause-effect structure, also its
        ``summary`` and the ``scope_report``, which says how much of the structure was
        computed and which bounds on it follow. For several structures, ``scope_reports``
        has one for each. For a campaign that applied a function to a list, the number of
        ``items``.
    """
    campaign = _open(directory)
    single = campaign.kind == "ces" and campaign.n_cells == 1
    combine = campaign.collect_one if single else campaign.collect
    result = combine(partial=partial)
    summary = result_summary(result) if single else None
    # The outputs change while tasks finish, so a repeated call combines them again.
    ref = results.add(
        result,
        call_text("collect_campaign", directory=directory, partial=partial or None),
        summary=summary,
    )
    if single:
        return {
            "result_ref": ref,
            "type": type(result).__name__,
            "summary": summary,
            "scope_report": asdict(campaign.scope_report()),
        }
    if campaign.kind == "map":
        return {"result_ref": ref, "type": "list", "items": len(result)}
    reply: dict[str, Any] = {
        "result_ref": ref,
        "rows": len(result.df),
        "skipped": len(result.skipped),
    }
    if campaign.kind == "ces":
        reports = campaign.scope_reports()
        reply["scope_reports"] = {str(cell): asdict(reports[cell]) for cell in reports}
    return reply
