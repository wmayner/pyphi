# pyright: strict
"""The ``pyphi-campaign`` command, for running and checking campaigns from a shell.

``python -m pyphi.campaign`` does the same. ``pyphi-campaign --help`` lists the
subcommands.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pyphi import serialize
from pyphi.campaign.backends import HTCondorBackend
from pyphi.campaign.backends import SlurmBackend
from pyphi.campaign.campaign import Campaign
from pyphi.campaign.runner import run_task
from pyphi.sweeps import SweepResult


def _emit(text: str, *, end: str = "\n") -> None:
    sys.stdout.write(f"{text}{end}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyphi-campaign",
        description="Execute, monitor, stage, and collect PyPhi campaigns.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="execute one serialized campaign task file")
    p_run.add_argument("task_file", help="path to task-XXXX.json.gz")
    for option, meaning in (
        ("--substrates", "directory with the substrates"),
        ("--outputs", "directory to write the output to"),
        ("--shared", "file with the shared arguments of a map"),
    ):
        p_run.add_argument(option, help=f"{meaning} (default: in the task's campaign)")
    p_run.add_argument(
        "--workers",
        type=int,
        default=1,
        help="number of processes that divide the work of the task (default: 1)",
    )

    p_rem = sub.add_parser(
        "run-remaining",
        help="execute pending and failed tasks locally using LocalBackend",
    )
    p_rem.add_argument("directory", help="campaign directory")
    p_rem.add_argument(
        "--workers",
        type=int,
        default=None,
        help="number of local worker processes or threads",
    )
    p_rem.add_argument(
        "--mode",
        choices=("process", "thread", "sequential"),
        default="process",
        help="local execution mode (default: process)",
    )
    p_rem.add_argument("--no-progress", action="store_true", help="disable progress bar")
    p_rem.add_argument(
        "--task-id",
        dest="task_ids",
        type=int,
        action="append",
        default=None,
        help="run only the specified task ID(s) (repeatable)",
    )

    p_status = sub.add_parser(
        "status", help="inspect campaign progress (strictly read-only)"
    )
    p_status.add_argument("directory", help="campaign directory")
    p_status.add_argument(
        "--json", dest="as_json", action="store_true", help="emit JSON"
    )

    p_sync = sub.add_parser(
        "sync", help="update remaining.txt, the list of tasks for the next submission"
    )
    p_sync.add_argument("directory", help="campaign directory")
    p_sync.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")

    p_err = sub.add_parser("errors", help="show failed tasks and tracebacks")
    p_err.add_argument("directory", help="campaign directory")
    p_err.add_argument(
        "--full", action="store_true", help="print full tracebacks instead of summaries"
    )
    p_err.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")

    p_met = sub.add_parser("metrics", help="show per-task runtime and cache metrics")
    p_met.add_argument("directory", help="campaign directory")
    p_met.add_argument("--csv", action="store_true", help="emit CSV")

    p_cal = sub.add_parser(
        "calibrate", help="compare the time of completed tasks with the estimate"
    )
    p_cal.add_argument("directory", help="campaign directory")
    p_cal.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")

    p_stage = sub.add_parser(
        "stage", help="write scheduler submission files for a campaign directory"
    )
    p_stage.add_argument("directory", help="campaign directory")
    p_stage.add_argument(
        "--backend",
        choices=("htcondor", "slurm"),
        required=True,
        help="target batch scheduler",
    )
    p_stage.add_argument("--container-image", default=None)
    p_stage.add_argument("--request-disk", default="4GB")
    p_stage.add_argument("--retry-request-memory", default=None)
    p_stage.add_argument("--auto-memory-retry", action="store_true")
    p_stage.add_argument("--max-retries", type=int, default=None)
    p_stage.add_argument("--batch-name", default=None)
    p_stage.add_argument("--partition", default=None)
    p_stage.add_argument("--account", default=None)
    p_stage.add_argument("--time", default="24:00:00")
    p_stage.add_argument("--memory", default=None)
    p_stage.add_argument("--cpus-per-task", type=int, default=1)
    p_stage.add_argument(
        "--code-file",
        dest="code_files",
        action="append",
        default=[],
        help="local Python module or package to stage on PYTHONPATH (repeatable)",
    )
    p_stage.add_argument(
        "--extra-file",
        dest="extra_files",
        action="append",
        default=[],
        help="extra data file to stage for workers (repeatable)",
    )

    p_col = sub.add_parser("collect", help="reassemble completed campaign outputs")
    p_col.add_argument("directory", help="campaign directory")
    p_col.add_argument(
        "--partial",
        action="store_true",
        help="collect completed tasks even if others are pending or failed",
    )
    p_col.add_argument(
        "--output",
        default=None,
        help="destination path to save the collected result via pyphi.serialize",
    )

    return parser


def _emit_status(st: Any, *, as_json: bool) -> int:
    _emit(json.dumps(dataclasses.asdict(st), indent=2) if as_json else str(st))
    return 0


def _cmd_run_remaining(camp: Campaign, args: argparse.Namespace) -> int:
    st = camp.run(
        task_ids=args.task_ids,
        workers=args.workers,
        mode=args.mode,
        progress=False if args.no_progress else None,
    )
    _emit(str(st))
    return 0 if not st.failed else 1


def _cmd_errors(camp: Campaign, args: argparse.Namespace) -> int:
    errs = camp.errors()
    if args.as_json:
        _emit(json.dumps([dataclasses.asdict(e) for e in errs], indent=2))
    elif not errs:
        _emit("No failed tasks.")
    else:
        for err in errs:
            _emit(
                f"task {err.task_id} [{err.kind}#{err.entry_index}]: {err.summary_line}"
            )
            if args.full:
                _emit(err.traceback)
    return 0 if not errs else 1


def _cmd_metrics(camp: Campaign, args: argparse.Namespace) -> int:
    df: Any = camp.metrics()
    if args.csv:
        _emit(str(df.to_csv(index=False)), end="")
    elif df.empty:
        _emit("No task outputs found.")
    else:
        _emit(str(df.to_string(index=False)))
    return 0


def _cmd_calibrate(camp: Campaign, args: argparse.Namespace) -> int:
    cal = camp.calibrate()
    _emit(json.dumps(dataclasses.asdict(cal), indent=2) if args.as_json else str(cal))
    return 0


def _cmd_stage(camp: Campaign, args: argparse.Namespace) -> int:
    backend: HTCondorBackend | SlurmBackend
    if args.backend == "htcondor":
        backend = HTCondorBackend(
            container_image=args.container_image or "pyphi.sif",
            request_disk=args.request_disk,
            code_files=tuple(args.code_files),
            extra_files=tuple(args.extra_files),
            retry_request_memory=args.retry_request_memory,
            auto_memory_retry=args.auto_memory_retry,
            max_retries=args.max_retries,
            batch_name=args.batch_name,
        )
    else:
        backend = SlurmBackend(
            container_image=args.container_image,
            time=args.time,
            partition=args.partition,
            account=args.account,
            cpus_per_task=args.cpus_per_task,
            memory=args.memory,
            code_files=tuple(args.code_files),
            extra_files=tuple(args.extra_files),
        )
    for path in camp.stage(backend):
        _emit(str(path))
    return 0


def _cmd_collect(camp: Campaign, args: argparse.Namespace) -> int:
    result = camp.collect(partial=args.partial)
    if args.output is not None:
        out_path = Path(args.output)
        if isinstance(result, SweepResult):
            result.save(out_path)
        else:
            serialize.save(result, out_path)
        _emit(f"Saved collected result to {out_path}")
    elif isinstance(result, SweepResult):
        _emit(str(result))
    else:
        _emit(f"Collected {len(result)} items.")
    return 0


def _cmd_status(camp: Campaign, args: argparse.Namespace) -> int:
    return _emit_status(camp.status(), as_json=bool(args.as_json))


def _cmd_sync(camp: Campaign, args: argparse.Namespace) -> int:
    return _emit_status(camp.sync(), as_json=bool(args.as_json))


def main(argv: list[str] | None = None) -> int:
    """Run the ``pyphi-campaign`` command.

    Parameters
    ----------
    argv : list of str, optional
        The arguments. By default, those of the current process.

    Returns
    -------
    int
        The exit code. ``run`` and ``run-remaining`` return 1 if a task failed,
        and ``errors`` returns 1 if there are any errors.

    Raises
    ------
    SystemExit
        With code 2, after a message, if the arguments are wrong or the directory does
        not have a campaign that this version of PyPhi can read.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_task(
            args.task_file,
            args.substrates,
            args.outputs,
            shared_path=args.shared,
            workers=args.workers,
        )

    try:
        camp = Campaign.open(args.directory)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    handlers: dict[str, Callable[[Campaign, argparse.Namespace], int]] = {
        "run-remaining": _cmd_run_remaining,
        "status": _cmd_status,
        "sync": _cmd_sync,
        "errors": _cmd_errors,
        "metrics": _cmd_metrics,
        "calibrate": _cmd_calibrate,
        "stage": _cmd_stage,
        "collect": _cmd_collect,
    }
    return handlers[args.command](camp, args)


if __name__ == "__main__":
    sys.exit(main())
