"""Configuration capture, content digests, callable refs, and output validation.

Centralizes the integrity contract shared by planning, task execution,
read-only status inspection, transfer ingestion, and collection.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import importlib
import json
import math
import re
from collections.abc import Iterable
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import msgspec
import numpy as np

from pyphi import serialize
from pyphi.analysis import _check_compute
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.conf import config
from pyphi.sweeps import _formalism_preset

__all__ = [
    "FULL_COMPUTE",
    "active_config_digest",
    "check_packing",
    "compute_arg",
    "compute_spec",
    "config_digests",
    "execution_digest",
    "execution_overrides",
    "file_digest",
    "format_memory",
    "is_successful_output",
    "load_artifact",
    "parse_memory",
    "resolve_callable_ref",
    "validate_callable_ref",
    "validate_output",
    "wire_overrides",
]

# Wire sentinel for full analysis (``compute=None``), distinguishing it from a
# callable given by ``compute_ref``.
FULL_COMPUTE = "full"

_MEMORY_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(MB|GB)\s*$", re.IGNORECASE)


def parse_memory(value: str) -> int:
    """Parse a scheduler memory string (``"4GB"``, ``"512MB"``) to bytes."""
    match = _MEMORY_RE.match(value)
    if match is None:
        raise ValueError(
            f"cannot parse memory value {value!r}; expected e.g. '4GB' or '512MB'"
        )
    number, unit = float(match.group(1)), match.group(2).upper()
    return int(number * (1024**3 if unit == "GB" else 1024**2))


def format_memory(n_bytes: int) -> str:
    """Format a byte count as an integer-MB scheduler memory string."""
    return f"{max(1, n_bytes // 1024**2)}MB"


def check_packing(jobs: Any, units_per_job: Any) -> tuple[int | None, float | None]:
    """Validate and coerce ``jobs`` and ``units_per_job`` packing controls."""
    if jobs is not None and (
        isinstance(jobs, bool) or not isinstance(jobs, int | np.integer) or jobs < 1
    ):
        raise ValueError(
            f"jobs must be a whole number of tasks, at least 1; got {jobs!r}"
        )
    if units_per_job is not None and (
        isinstance(units_per_job, bool)
        or not isinstance(units_per_job, int | float | np.integer | np.floating)
        or not math.isfinite(units_per_job)
        or units_per_job <= 0
    ):
        raise ValueError(
            f"units_per_job must be a positive number; got {units_per_job!r}"
        )
    if jobs is not None and units_per_job is not None:
        raise ValueError("pass either jobs or units_per_job, not both")
    return (
        None if jobs is None else int(jobs),
        None if units_per_job is None else float(units_per_job),
    )


def wire_overrides() -> dict[str, Any]:
    """Return the active configuration as JSON-compatible override kwargs."""

    def enc_hook(x: Any) -> Any:
        return dict(x) if isinstance(x, Mapping) else str(x)

    overrides = config.snapshot().as_overrides()
    return json.loads(json.dumps(msgspec.to_builtins(overrides, enc_hook=enc_hook)))


def execution_overrides(
    overrides: dict[str, Any], formalism: str | None
) -> dict[str, Any]:
    """Combine a campaign's preparing configuration with a cell's formalism."""
    return {
        **overrides,
        **_formalism_preset(formalism),
        "parallel": False,
        "progress_bars": False,
    }


def _digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def active_config_digest() -> str:
    """Hash the result-affecting formalism and numerics configuration layers."""
    snapshot = config.snapshot()
    return _digest(
        [dataclasses.asdict(snapshot.formalism), dataclasses.asdict(snapshot.numerics)]
    )


def config_digests(
    overrides: dict[str, Any], formalisms: Iterable[str | None]
) -> dict[str, str]:
    """Compute expected config digests for each formalism used in a campaign."""
    digests: dict[str, str] = {}
    for formalism in dict.fromkeys(formalisms):
        with config.override(**execution_overrides(overrides, formalism)):
            digests[formalism or "ambient"] = active_config_digest()
    return digests


def file_digest(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's raw bytes."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_artifact(path: Path, *, expected: str | None = None) -> tuple[Any, str]:
    """Hash and decode the same open file, even during an atomic replacement."""
    fmt = serialize._infer_format(path, None)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is not None and digest != expected:
            raise RuntimeError(f"input digest mismatch for {path.name}")
        stream.seek(0)
        if serialize._is_gzip_path(path):
            with gzip.open(stream, "rb") as data:
                return serialize.load(data, format=fmt), digest
        return serialize.load(stream, format=fmt), digest


STAGED_INPUTS = "staged-inputs.json"


def staged_digest(path: Path) -> str:
    """Hash a staged file or directory, ignoring generated Python bytecode."""
    if not path.is_dir():
        return file_digest(path)
    return _digest(
        {
            child.name: staged_digest(child)
            for child in sorted(path.iterdir())
            if child.name != "__pycache__" and child.suffix != ".pyc"
        }
    )


def verify_staged_inputs(directory: Path, expected: str) -> None:
    """Check the batch submission's staged files before importing a callable."""
    path = directory / STAGED_INPUTS
    if file_digest(path) != expected:
        raise RuntimeError("staged input manifest digest mismatch")
    for name, digest in json.loads(path.read_text(encoding="utf-8")).items():
        if staged_digest(directory / name) != digest:
            raise RuntimeError(f"staged input digest mismatch for {name}")


def execution_digest(task_path: Path, input_digests: Mapping[str, str]) -> str:
    """Hash a task file together with the digests of all input artifacts it reads."""
    return combine_digests(file_digest(task_path), input_digests)


def combine_digests(task_hash: str, input_digests: Mapping[str, str]) -> str:
    """Bind a task's content hash to its named dependencies."""
    return _digest([task_hash, dict(input_digests)])


def resolve_callable_ref(ref: str) -> Any:
    """Import and return the callable named by ``'module:qualname'``."""
    module_name, sep, qualname = ref.partition(":")
    if not sep or not module_name or not qualname:
        raise ValueError(
            f"invalid callable reference {ref!r}; expected 'module:qualname'"
        )
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


def validate_callable_ref(fn: Any, *, role: str = "callable") -> str:
    """Return the verified ``'module:qualname'`` reference for a top-level callable."""
    if not callable(fn):
        raise TypeError(f"{role} must be callable; got {type(fn).__name__}")
    module_name = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if not module_name or module_name in ("__main__", "__mp_main__") or not qualname:
        raise ValueError(
            f"{role} {fn!r} has no importable module/qualname; "
            "campaign callables must be module-level functions"
        )
    ref = f"{module_name}:{qualname}"
    try:
        resolved = resolve_callable_ref(ref)
    except (ImportError, AttributeError):
        resolved = None
    if resolved is not fn:
        raise ValueError(
            f"{role} {fn!r} is not importable as {ref!r}; "
            "campaign callables must be module-level functions "
            "(lambdas and local functions cannot ship to workers)"
        )
    return ref


def compute_spec(compute: Any) -> tuple[str | None, str | None]:
    """Split a ``compute`` argument into ``(builtin_name, importable_ref)``."""
    _check_compute(compute)
    if compute is None:
        return FULL_COMPUTE, None
    if isinstance(compute, str):
        return compute, None
    return None, validate_callable_ref(compute, role="compute callable")


def compute_arg(name: str | None) -> Any:
    """Convert a wire ``compute`` name back into the :func:`pyphi.analyze` value."""
    return None if name == FULL_COMPUTE else name


def is_successful_output(output: Any) -> bool:
    """Whether ``output`` is a complete task output with zero errored entries."""
    return (
        isinstance(output, CampaignTaskOutput)
        and bool(output.entries)
        and all(entry.status in ("ok", "skipped") for entry in output.entries)
    )


def is_error_output(output: Any) -> bool:
    """Whether ``output`` is a structurally valid output recording at least one error."""
    return (
        isinstance(output, CampaignTaskOutput)
        and bool(output.entries)
        and any(entry.status == "error" for entry in output.entries)
    )


def validate_output(output: Any, task_id: int, manifest: CampaignManifest) -> None:
    """Validate an output against the campaign's manifest and execution digests.

    Outputs whose entries failed during pre-execution setup (e.g. a missing
    substrate file on a worker node, before digests could be computed) are
    allowed to carry ``task_digest=None`` so :func:`status` classifies them as
    ``failed`` rather than aborting monitoring for the entire campaign.
    """
    if not isinstance(output, CampaignTaskOutput) or output.task_id != task_id:
        raise RuntimeError(f"task ID mismatch for output of task {task_id}")
    if output.pyphi_version != manifest.pyphi_version:
        raise RuntimeError(
            f"task {task_id} ran under pyphi {output.pyphi_version} but the campaign "
            f"was prepared under {manifest.pyphi_version}; re-run the task"
        )
    if not output.entries or any(
        entry.status not in ("ok", "skipped", "error") for entry in output.entries
    ):
        raise RuntimeError(f"invalid entries in output for task {task_id}")

    record = manifest.tasks[task_id]
    if record.kind == "sweep_cells" and len(output.entries) != len(record.cell_indices):
        raise RuntimeError(f"wrong number of cells in output for task {task_id}")
    if record.kind == "map_items" and len(output.entries) != len(record.item_indices):
        raise RuntimeError(f"wrong number of items in output for task {task_id}")

    metrics = output.metrics or {}
    all_errored = all(entry.status == "error" for entry in output.entries)
    observed_task_digest = metrics.get("task_digest")
    if observed_task_digest is None and all_errored:
        # Worker failed before input files could be hashed (e.g. missing
        # transfer on one execute node); let status() report it as failed.
        return
    if observed_task_digest != record.digest:
        raise RuntimeError(f"shard identity digest mismatch for task {task_id}")

    observed_config_digests = metrics.get("config_digests")
    if observed_config_digests is None and all_errored:
        return
    expected_keys = {f or "ambient" for f in (record.formalisms or (None,))}
    expected_digests = {
        key: manifest.config_digests[key]
        for key in expected_keys
        if key in manifest.config_digests
    }
    if observed_config_digests != expected_digests:
        raise RuntimeError(f"config digest mismatch for task {task_id}")
