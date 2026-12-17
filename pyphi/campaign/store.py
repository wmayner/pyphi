"""Atomic filesystem store for campaign manifests, tasks, outputs, and status.

Read-only status inspection (:func:`inspect_status`) never mutates files or
creates locks. State transitions — promoting finished incoming transfers and
rewriting ``remaining.txt`` — happen explicitly through :func:`sync` (and
automatically during collection or backend staging/submission) using atomic
temp-file replacement.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import traceback
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO

import msgspec

from pyphi import serialize
from pyphi.campaign.integrity import format_memory
from pyphi.campaign.integrity import is_successful_output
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
    "inspect_status",
    "load_manifest",
    "promote_output",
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
_INCOMING_RE = re.compile(r"task-(\d+)\.\d+\.\d+\.json\.gz")


def task_filename(task_id: int) -> str:
    """Canonical filename for task ``task_id``."""
    return f"task-{task_id:04d}.json.gz"


def substrate_filename(label: str | int) -> str:
    """Canonical filename for a serialized substrate under ``substrates/``."""
    return f"substrate-{label}.msgpack.gz"


def atomic_write_text(path: Path, content: str) -> None:
    """Write ``content`` to ``path`` atomically via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def save_manifest(directory: Path, manifest: CampaignManifest) -> Path:
    """Serialize ``manifest`` to ``directory / 'manifest.json'`` atomically."""
    encoded = msgspec.json.format(msgspec.json.encode(manifest), indent=2)
    path = directory / "manifest.json"
    atomic_write_text(path, encoded.decode("utf-8") + "\n")
    return path


class _ManifestHeader(msgspec.Struct):
    # Decode the version before interpreting a potentially incompatible body.
    manifest_version: int | None = None


def load_manifest(directory: Path) -> CampaignManifest:
    """Load and validate ``directory / 'manifest.json'``."""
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


def _lock_output(lock: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)


def _archive_existing(final: Path, attempt: Path) -> None:
    """Preserve ``final`` at ``attempt``, falling back when hard links fail."""
    try:
        os.link(final, attempt)
    except OSError:
        # Network / FUSE / object-backed filesystems may disallow hard links.
        shutil.copy2(final, attempt)


def promote_output(staged: Path, output: CampaignTaskOutput, outputs_dir: Path) -> None:
    """Publish a complete result and retain every replaced or failed attempt.

    Locks are placed under ``outputs_dir / '.locks'`` so the canonical
    ``outputs/`` directory stays free of lock files. An existing canonical
    success is never overwritten by a failed retry; the failed retry is
    archived under an ``attempt-N`` name instead.
    """
    outputs_dir.mkdir(parents=True, exist_ok=True)
    locks_dir = outputs_dir / ".locks"
    locks_dir.mkdir(exist_ok=True)
    final = outputs_dir / task_filename(output.task_id)
    lock_path = locks_dir / f"task-{output.task_id:04d}.lock"
    with lock_path.open("ab") as lock:
        _lock_output(lock)
        if not staged.exists():
            return  # Another sync already promoted this transfer.
        if final.exists():
            number = 1
            while (
                attempt := final.with_name(
                    f"task-{output.task_id:04d}.attempt-{number}.json.gz"
                )
            ).exists():
                number += 1
            if not is_successful_output(output):
                try:
                    previous = serialize.load(final)
                except (OSError, ValueError, EOFError):
                    previous = None
                if is_successful_output(previous):
                    staged.replace(attempt)
                    return
            _archive_existing(final, attempt)
        staged.replace(final)


def write_output(output: CampaignTaskOutput, outputs_dir: Path) -> Path:
    """Atomically write ``output`` into ``outputs_dir`` and return its path."""
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=outputs_dir, prefix=".write-") as staging:
        tmp = Path(staging) / task_filename(output.task_id)
        serialize.save(output, tmp)
        promote_output(tmp, output, outputs_dir)
    return outputs_dir / task_filename(output.task_id)


def checkpoint_output(output: CampaignTaskOutput, outputs_dir: Path) -> bool:
    """Write the result, recording unsupported return values as per-item errors."""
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
        # Re-encode individually only on failure. Disk and promotion errors
        # must propagate rather than masquerading as failed computations.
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
    return is_successful_output(output)


def _task_input_files(
    record: TaskRecord,
    manifest: CampaignManifest,
    extra_inputs: Sequence[str] = (),
) -> str:
    """Comma-separated relative input paths needed by a single worker task."""
    paths: list[str] = [
        f"tasks/{task_filename(record.task_id)}",
        *(f"substrates/{sub_file}" for sub_file in record.substrates),
    ]
    if manifest.kind == "map" and manifest.shared_digest is not None:
        paths.append(SHARED_FILENAME)
    paths.extend(extra_inputs)
    return ", ".join(paths)


def read_remaining_memory(path: Path) -> dict[int, str]:
    """Read manually edited memory requests from an existing ``remaining.txt``."""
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
    """Format ``remaining.txt`` rows: ``task_id, memory, input_files``."""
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
    """Atomically write ``remaining.txt``, preserving edited memory requests."""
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


def _scan_incoming_readonly(
    directory: Path, manifest: CampaignManifest
) -> tuple[int, ...]:
    """Return sorted task IDs currently sitting in ``outputs/incoming/``."""
    incoming_dir = directory / "outputs" / "incoming"
    if not incoming_dir.is_dir():
        return ()
    seen: set[int] = set()
    for path in sorted(incoming_dir.glob("task-*.json.gz")):
        match = _INCOMING_RE.fullmatch(path.name)
        if match is None:
            continue
        task_id = int(match[1])
        if task_id >= len(manifest.tasks):
            raise RuntimeError(f"unexpected Condor transfer for task {task_id}")
        seen.add(task_id)
    return tuple(sorted(seen))


def _ingest_transfers(directory: Path, manifest: CampaignManifest) -> None:
    """Promote complete validated transfers from ``outputs/incoming/``."""
    outputs = directory / "outputs"
    incoming_dir = outputs / "incoming"
    if not incoming_dir.is_dir():
        return
    for path in sorted(incoming_dir.glob("task-*.json.gz")):
        match = _INCOMING_RE.fullmatch(path.name)
        if match is None:
            continue
        task_id = int(match[1])
        if task_id >= len(manifest.tasks):
            raise RuntimeError(f"unexpected Condor transfer for task {task_id}")
        try:
            output = serialize.load(path)
        except Exception:
            # A transfer may still be in progress; leave it for the next sync.
            continue
        validate_output(output, task_id, manifest)
        promote_output(path, output, outputs)


def _classify_tasks(
    directory: Path,
    manifest: CampaignManifest,
    *,
    return_outputs: bool = False,
) -> tuple[
    list[int],
    list[int],
    list[int],
    dict[int, CampaignTaskOutput],
]:
    """Scan ``outputs/`` once and return ``(done, failed, pending, outputs)``."""
    done: list[int] = []
    failed: list[int] = []
    pending: list[int] = []
    loaded: dict[int, CampaignTaskOutput] = {}
    outputs_dir = directory / "outputs"
    for record in manifest.tasks:
        task_id = record.task_id
        path = outputs_dir / task_filename(task_id)
        if not path.exists():
            pending.append(task_id)
            continue
        try:
            output = serialize.load(path)
        except Exception:
            # An unloadable canonical output counts as a failed task.
            failed.append(task_id)
            continue
        validate_output(output, task_id, manifest)
        if return_outputs:
            loaded[task_id] = output
        if any(entry.status == "error" for entry in output.entries):
            failed.append(task_id)
        else:
            done.append(task_id)
    return done, failed, pending, loaded


def _item_count(manifest: CampaignManifest) -> int:
    if manifest.kind == "map":
        return manifest.n_items
    return len(manifest.cells) if manifest.cells else len(manifest.tasks)


def _total_units(manifest: CampaignManifest) -> float:
    return float(sum(record.units for record in manifest.tasks))


def inspect_status(
    directory: Path | str,
    *,
    manifest: CampaignManifest | None = None,
) -> CampaignStatus:
    """Inspect a campaign's task ledger purely read-only (no filesystem writes)."""
    directory = Path(directory)
    manifest = manifest if manifest is not None else load_manifest(directory)
    incoming = _scan_incoming_readonly(directory, manifest)
    done, failed, pending, _ = _classify_tasks(directory, manifest)
    return CampaignStatus(
        directory=str(directory),
        n_tasks=len(manifest.tasks),
        n_cells=_item_count(manifest),
        done=tuple(done),
        failed=tuple(failed),
        pending=tuple(pending),
        incoming=incoming,
        total_units=_total_units(manifest),
    )


def sync_directory(
    directory: Path | str,
    *,
    manifest: CampaignManifest | None = None,
    extra_inputs: Sequence[str] = (),
    write_remaining_file: bool = True,
    return_outputs: bool = False,
) -> CampaignStatus | tuple[CampaignStatus, dict[int, CampaignTaskOutput]]:
    """Promote incoming transfers, classify tasks, and refresh ``remaining.txt``.

    Writes are atomic. When ``return_outputs`` is true, also returns the
    validated :class:`CampaignTaskOutput` objects loaded during the scan so
    callers such as :func:`collect` perform single-pass deserialization.
    """
    directory = Path(directory)
    manifest = manifest if manifest is not None else load_manifest(directory)
    _ingest_transfers(directory, manifest)
    done, failed, pending, loaded = _classify_tasks(
        directory, manifest, return_outputs=return_outputs
    )
    if write_remaining_file and (
        (directory / "remaining.txt").exists()
        or (directory / "pyphi.sub").exists()
        or (directory / "pyphi.sbatch").exists()
    ):
        write_remaining(directory, manifest, pending + failed, extra_inputs=extra_inputs)
    incoming = _scan_incoming_readonly(directory, manifest)
    st = CampaignStatus(
        directory=str(directory),
        n_tasks=len(manifest.tasks),
        n_cells=_item_count(manifest),
        done=tuple(done),
        failed=tuple(failed),
        pending=tuple(pending),
        incoming=incoming,
        total_units=_total_units(manifest),
    )
    if return_outputs:
        return st, loaded
    return st
