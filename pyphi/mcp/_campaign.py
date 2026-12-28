# pyright: strict
"""The tools of the server that prepare, follow and collect campaigns."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any
from typing import cast

from ._guard import scope_from_json
from ._state import StateValue
from ._state import UnitIndex
from ._state import call_text
from ._state import coerce_state
from ._state import compute_arg
from ._state import get_result
from ._state import get_substrate
from ._state import register_result
from ._state import subset_indices
from ._summaries import result_summary


def campaign_directory(directory: str, existing: bool = False) -> str:
    """Check a tool's ``directory`` argument and return it with ``~`` expanded.

    Raises
    ------
    ValueError
        If the path is relative. The working directory of the server depends on the
        client that started it, so the user would not know where the campaign is.
    FileNotFoundError
        If ``existing`` is true and there is no campaign in the directory.
    """
    path = Path(directory).expanduser()
    if not path.is_absolute():
        raise ValueError(
            f"directory must be an absolute path, but got {directory!r}. A "
            "relative path would be resolved against the server's working "
            f"directory ({Path.cwd()}), which is rarely the one meant."
        )
    if existing and not (path / "manifest.json").is_file():
        raise FileNotFoundError(
            f"no campaign found in {path}; create one with prepare_campaign "
            "or prepare_ces_campaign"
        )
    return str(path)


def run_prepare_ces_campaign(
    handle: str,
    state: list[StateValue],
    directory: str,
    units_per_job: float | None = None,
    subset: list[UnitIndex | str] | None = None,
    scope: dict[str, Any] | None = None,
    formalism: str | None = None,
    sia_ref: str | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Implementation of the ``prepare_ces_campaign`` tool."""
    from pyphi.campaign import Campaign

    substrate = get_substrate(handle)
    coerced_state = coerce_state(state)
    kwargs: dict[str, Any] = {}
    if limit is not None:
        kwargs["limit"] = limit
    indices = subset_indices(substrate, subset)
    path = campaign_directory(directory)
    plan = Campaign.ces(
        substrate,
        states=tuple(coerced_state),
        subsets="full" if indices is None else [indices],
        scope=scope_from_json(scope, substrate),
        units_per_job=units_per_job,
        formalisms=formalism,
        sia=None if sia_ref is None else get_result(sia_ref),
        **kwargs,
    )
    st = plan.write(path, backend="htcondor").status()
    return {"card": str(st), "status": asdict(st)}


def run_prepare_campaign(
    handles: list[str],
    directory: str,
    states: Any = "all",
    subsets: Any = "full",
    formalisms: list[str] | None = None,
    compute: str = "sia",
    jobs: int | None = None,
    units_per_job: float | None = None,
) -> dict[str, Any]:
    """Implementation of the ``prepare_campaign`` tool."""
    from pyphi.campaign import Campaign

    substrates = {handle: get_substrate(handle) for handle in handles}
    path = campaign_directory(directory)
    plan = Campaign.sweep(
        substrates,
        states=states,
        subsets=subsets,
        formalisms=formalisms,
        compute=compute_arg(compute),
        jobs=jobs,
        units_per_job=units_per_job,
    )
    st = plan.write(path, backend="htcondor").status()
    return {"card": str(st), "status": asdict(st)}


def run_campaign_status(directory: str, sync: bool = False) -> dict[str, Any]:
    """Implementation of the ``campaign_status`` tool."""
    from pyphi.campaign import Campaign

    camp = Campaign.open(campaign_directory(directory, existing=True))
    result = camp.sync() if sync else camp.status()
    return {"card": str(result), "status": asdict(result)}


def run_campaign_errors(directory: str) -> dict[str, Any]:
    """Implementation of the ``campaign_errors`` tool."""
    from pyphi.campaign import Campaign

    errs = Campaign.open(campaign_directory(directory, existing=True)).errors()
    return {
        "n_errors": len(errs),
        "errors": [{**asdict(err), "summary": err.summary_line} for err in errs],
    }


def run_campaign_metrics(directory: str) -> dict[str, Any]:
    """Implementation of the ``campaign_metrics`` tool."""
    from pyphi.campaign import Campaign

    camp = Campaign.open(campaign_directory(directory, existing=True))
    df: Any = camp.metrics()
    try:
        cal: dict[str, Any] | None = asdict(camp.calibrate())
    except ValueError:
        cal = None
    return {
        "n_outputs": len(df),
        "tasks": df.to_dict(orient="records"),
        "calibration": cal,
    }


def run_collect_campaign(directory: str, partial: bool = False) -> dict[str, Any]:
    """Implementation of the ``collect_campaign`` tool."""
    from pyphi.campaign import Campaign
    from pyphi.sweeps import SweepResult

    directory = campaign_directory(directory, existing=True)
    camp = Campaign.open(directory)
    if camp.kind == "ces" and camp.n_cells == 1:
        result: Any = camp.collect_one(partial=partial)
    else:
        result = camp.collect(partial=partial)
    # A campaign's outputs change as its tasks finish, so a repeated call
    # collects again and is given a new ref.
    summary = None if isinstance(result, (SweepResult, list)) else result_summary(result)
    ref = register_result(
        result,
        call_text("collect_campaign", directory=directory, partial=partial or None),
        summary=summary,
    )
    if isinstance(result, SweepResult):
        skipped: Any = cast(Any, result).skipped
        payload: dict[str, Any] = {
            "result_ref": ref,
            "rows": len(result.df),
            "skipped": len(skipped),
        }
        if camp.kind == "ces":
            payload["scope_reports"] = {
                str(cell): asdict(report)
                for cell, report in camp.scope_reports().items()
            }
        return payload
    if isinstance(result, list):
        items_list = cast(list[Any], result)
        return {
            "result_ref": ref,
            "type": "list",
            "items": len(items_list),
        }
    return {
        "result_ref": ref,
        "type": type(result).__name__,
        "summary": summary,
        "scope_report": asdict(camp.scope_report()),
    }
