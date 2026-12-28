"""Read and write the files of a campaign directory.

Every attempt at a task writes a file of its own in ``outputs/``, and
:func:`read_outputs` puts the attempts at a task together. No file is changed or
moved after it was written, so tasks need no lock to run at the same time, and a
retry that fails can't hide a result.
"""

from __future__ import annotations

import re
import secrets
import traceback
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import msgspec

from pyphi import serialize
from pyphi._files import write_atomic
from pyphi.campaign.integrity import format_memory
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.integrity import validate_output
from pyphi.campaign.models import MANIFEST_VERSION
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import TaskRecord

__all__ = [
    "SHARED_FILENAME",
    "atomic_write_text",
    "checkpoint_output",
    "inspect_status",
    "load_manifest",
    "read_outputs",
    "read_remaining_memory",
    "remaining_lines",
    "save_manifest",
    "substrate_filename",
    "sync_directory",
    "task_filename",
    "write_output",
    "write_remaining",
]

SHARED_FILENAME = "shared.msgpack.gz"
_OUTPUT_RE = re.compile(r"task-(\d+)\.(.+\.)?json\.gz")


def task_filename(task_id: int) -> str:
    """Return the file name of a task in ``tasks/``."""
    return f"task-{task_id:04d}.json.gz"


def substrate_filename(label: str | int) -> str:
    """Return the file name of a substrate in ``substrates/``."""
    return f"substrate-{label}.msgpack.gz"


def atomic_write_text(path: Path, content: str) -> None:
    """Write a text file in one step, so that a reader never sees part of it."""
    write_atomic(path, lambda stream: stream.write(content.encode()))


def save_manifest(directory: Path, manifest: CampaignManifest) -> Path:
    """Write ``manifest.json`` in a directory and return its path."""
    encoded = msgspec.json.format(msgspec.json.encode(manifest), indent=2)
    path = directory / "manifest.json"
    atomic_write_text(path, encoded.decode("utf-8") + "\n")
    return path


class _ManifestHeader(msgspec.Struct):
    # Decode the version before interpreting a potentially incompatible body.
    manifest_version: int | None = None


def load_manifest(directory: Path) -> CampaignManifest:
    """Read ``manifest.json`` from a campaign directory.

    Raises
    ------
    FileNotFoundError
        If the directory has no manifest.
    ValueError
        If the manifest has another version of the campaign format.
    """
    path = Path(directory) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no campaign manifest found at {path}")
    data = path.read_bytes()
    version = msgspec.json.decode(data, type=_ManifestHeader).manifest_version
    if version != MANIFEST_VERSION:
        raise ValueError(
            f"Unsupported campaign manifest version {version!r} "
            f"(expected {MANIFEST_VERSION}). "
            "Finish this campaign with the PyPhi revision that created it or "
            "prepare a new campaign in a fresh directory."
        )
    return msgspec.json.decode(data, type=CampaignManifest)


def write_output(output: CampaignTaskOutput, outputs_dir: Path) -> Path:
    """Write the output of one attempt at a task to a new file and return its path."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    attempt = secrets.token_hex(4)
    path = outputs_dir / f"task-{output.task_id:04d}.{attempt}.json.gz"
    serialize.save(output, path)
    return path


def checkpoint_output(output: CampaignTaskOutput, outputs_dir: Path) -> bool:
    """Write a task's output and return whether all of it succeeded.

    A result that can't be saved, such as an object of an unsupported type, is
    recorded as an error in its place. The other results of the task are kept.
    """
    encoding_errors = (
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        NotImplementedError,
    )
    try:
        write_output(output, outputs_dir)
    except encoding_errors:
        # Re-encode individually only on failure. Disk errors must propagate
        # rather than masquerading as failed computations.
        entries = []
        for entry in output.entries:
            try:
                serialize.dumps(entry)
            except encoding_errors:
                entries.append(
                    CellOutput(status="error", traceback=traceback.format_exc())
                )
            else:
                entries.append(entry)
        if not any(entry.status == "error" for entry in entries):
            raise
        write_output(replace(output, entries=tuple(entries)), outputs_dir)
        return False
    return output.succeeded


def _task_input_files(
    record: TaskRecord,
    manifest: CampaignManifest,
    extra_inputs: Sequence[str] = (),
) -> str:
    """List the input files of one task, as paths separated by commas."""
    paths: list[str] = [
        f"tasks/{task_filename(record.task_id)}",
        *(f"substrates/{sub_file}" for sub_file in record.substrates),
    ]
    if manifest.kind == "map" and manifest.shared_digest is not None:
        paths.append(SHARED_FILENAME)
    paths.extend(extra_inputs)
    return ", ".join(paths)


def read_remaining_memory(path: Path) -> dict[int, str]:
    """Return the memory requests in ``remaining.txt``, which users may have edited."""
    if not path.is_file():
        return {}
    requests: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(",", 2)
        if len(parts) < 2:
            continue
        raw_id, raw_mem = parts[0].strip(), parts[1].strip()
        if not raw_id.isdigit():
            continue
        try:
            parse_memory(raw_mem)
        except ValueError:
            continue
        requests[int(raw_id)] = raw_mem
    return requests


def remaining_lines(
    manifest: CampaignManifest,
    task_ids: Iterable[int],
    *,
    edited_memory: dict[int, str] | None = None,
    extra_inputs: Sequence[str] = (),
) -> str:
    """Return the contents of ``remaining.txt``.

    Each line has the number of a task, its memory request and its input files,
    separated by commas.

    Parameters
    ----------
    manifest : CampaignManifest
        The manifest of the campaign.
    task_ids : iterable of int
        The tasks to list.
    edited_memory : dict, optional
        Memory requests by task number, to use instead of those in the manifest.
    extra_inputs : sequence of str, optional
        Input files to add to every line.
    """
    overrides = edited_memory or {}
    lines: list[str] = []
    for task_id in sorted(task_ids):
        record = manifest.tasks[task_id]
        memory = overrides.get(task_id, format_memory(record.memory_bytes))
        inputs = _task_input_files(record, manifest, extra_inputs=extra_inputs)
        lines.append(f"{task_id}, {memory}, {inputs}\n")
    return "".join(lines)


def write_remaining(
    directory: Path,
    manifest: CampaignManifest,
    task_ids: Iterable[int],
    *,
    extra_inputs: Sequence[str] = (),
) -> Path:
    """Write ``remaining.txt``, keeping memory requests that the user has edited.

    Parameters
    ----------
    directory : Path
        The campaign directory.
    manifest : CampaignManifest
        The manifest of the campaign.
    task_ids : iterable of int
        The tasks to list.
    extra_inputs : sequence of str, optional
        Input files to add to every line.
    """
    remaining_path = directory / "remaining.txt"
    edited = read_remaining_memory(remaining_path)
    content = remaining_lines(
        manifest,
        task_ids,
        edited_memory=edited,
        extra_inputs=extra_inputs,
    )
    atomic_write_text(remaining_path, content)
    return remaining_path


def _read_attempt(
    path: Path, record: TaskRecord, manifest: CampaignManifest
) -> CampaignTaskOutput | None:
    """Read the output of one attempt, or return None if the file is incomplete."""
    size = path.stat().st_size
    try:
        output = serialize.load(path)
    except Exception as exc:
        # HTCondor may still be writing the file. With less than two bytes, it
        # can't be recognized as compressed yet.
        if isinstance(exc.__cause__, EOFError) or size < 2:
            return None
        return CampaignTaskOutput.from_error(
            record.task_id, f"{path.name} can't be read: {type(exc).__name__}: {exc}"
        )
    validate_output(output, record.task_id, manifest)
    return output


def _combine_attempts(attempts: Sequence[CampaignTaskOutput]) -> CampaignTaskOutput:
    """Return the output of a task, given its attempts from newest to oldest.

    Each part of the task has its newest result or, if there is none, its newest
    error.
    """
    entries = []
    for part in range(max(len(attempt.entries) for attempt in attempts)):
        # An attempt that failed as a whole has one error for all the parts.
        outcomes = [
            attempt.entries[min(part, len(attempt.entries) - 1)] for attempt in attempts
        ]
        results = (outcome for outcome in outcomes if outcome.status != "error")
        entries.append(next(results, outcomes[0]))
    return replace(attempts[0], entries=tuple(entries))


def read_outputs(
    directory: Path, manifest: CampaignManifest
) -> Iterator[tuple[TaskRecord, CampaignTaskOutput | None]]:
    """Yield each task of a campaign with its output, or None if it has none.

    If there were several attempts at a task, the newest one without errors is
    its output. If all of them had errors, their results are combined.
    """
    files: dict[int, list[Path]] = {}
    for path in (directory / "outputs").glob("task-*.json.gz"):
        if match := _OUTPUT_RE.fullmatch(path.name):
            files.setdefault(int(match[1]), []).append(path)
    for record in manifest.tasks:
        attempts: list[CampaignTaskOutput] = []
        for path in sorted(
            files.get(record.task_id, ()),
            key=lambda path: path.stat().st_mtime_ns,
            reverse=True,
        ):
            output = _read_attempt(path, record, manifest)
            if output is None:
                continue
            if output.succeeded:
                attempts = [output]
                break
            attempts.append(output)
        yield record, _combine_attempts(attempts) if attempts else None


def inspect_status(
    directory: Path | str,
    *,
    manifest: CampaignManifest | None = None,
    outputs: Iterable[tuple[TaskRecord, CampaignTaskOutput | None]] | None = None,
) -> CampaignStatus:
    """Return the state of a campaign's tasks without changing any file.

    Parameters
    ----------
    directory : Path or str
        The campaign directory.
    manifest : CampaignManifest, optional
        The manifest, if it is already loaded.
    outputs : iterable, optional
        What :func:`read_outputs` yields, if it is already loaded.

    Returns
    -------
    CampaignStatus
        The task numbers in each state.
    """
    directory = Path(directory)
    manifest = manifest if manifest is not None else load_manifest(directory)
    done: list[int] = []
    failed: list[int] = []
    pending: list[int] = []
    for record, output in (
        outputs if outputs is not None else read_outputs(directory, manifest)
    ):
        state = pending if output is None else done if output.succeeded else failed
        state.append(record.task_id)
    return CampaignStatus(
        directory=str(directory),
        n_tasks=len(manifest.tasks),
        n_cells=manifest.n_items if manifest.kind == "map" else len(manifest.cells),
        done=tuple(done),
        failed=tuple(failed),
        pending=tuple(pending),
        total_units=float(sum(record.units for record in manifest.tasks)),
    )


def sync_directory(
    directory: Path | str,
    *,
    manifest: CampaignManifest | None = None,
    outputs: Iterable[tuple[TaskRecord, CampaignTaskOutput | None]] | None = None,
    extra_inputs: Sequence[str] = (),
) -> CampaignStatus:
    """Return the state of a campaign's tasks and update ``remaining.txt``.

    The file is written only in a directory that already has it or a job file.

    Parameters
    ----------
    directory, manifest, outputs : optional
        As in :func:`inspect_status`.
    extra_inputs : sequence of str, optional
        Input files to add to every line of ``remaining.txt``.

    Returns
    -------
    CampaignStatus
        The task numbers in each state.
    """
    directory = Path(directory)
    manifest = manifest if manifest is not None else load_manifest(directory)
    status = inspect_status(directory, manifest=manifest, outputs=outputs)
    if any(
        (directory / name).exists()
        for name in ("remaining.txt", "pyphi.sub", "pyphi.sbatch")
    ):
        write_remaining(
            directory,
            manifest,
            status.pending + status.failed,
            extra_inputs=extra_inputs,
        )
    return status
