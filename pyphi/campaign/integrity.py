"""Check that a campaign's inputs, settings and outputs belong together.

The manifest records checksums of every task, its input files and its
configuration. An output is accepted only if it was computed from the same ones.
This module also reads memory sizes such as ``"4GB"``, and turns functions into
references that a worker can import.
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
    """Convert a memory size such as ``"4GB"`` or ``"512MB"`` to bytes.

    Raises
    ------
    ValueError
        If ``value`` is not a number followed by ``MB`` or ``GB``.
    """
    match = _MEMORY_RE.match(value)
    if match is None:
        raise ValueError(
            f"cannot parse memory value {value!r}; expected e.g. '4GB' or '512MB'"
        )
    number, unit = float(match.group(1)), match.group(2).upper()
    return int(number * (1024**3 if unit == "GB" else 1024**2))


def format_memory(n_bytes: int) -> str:
    """Convert a number of bytes to a memory size in whole MB, such as ``"4096MB"``."""
    return f"{max(1, n_bytes // 1024**2)}MB"


def check_packing(jobs: Any, units_per_job: Any) -> tuple[int | None, float | None]:
    """Check the ``jobs`` and ``units_per_job`` arguments and return them as numbers.

    Raises
    ------
    ValueError
        If both are given, ``jobs`` is not a whole number of at least 1, or
        ``units_per_job`` is not positive and finite.
    """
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
    """Return the active configuration as options that can be saved as JSON."""

    def enc_hook(x: Any) -> Any:
        return dict(x) if isinstance(x, Mapping) else str(x)

    overrides = config.snapshot().as_overrides()
    return json.loads(json.dumps(msgspec.to_builtins(overrides, enc_hook=enc_hook)))


def execution_overrides(
    overrides: dict[str, Any], formalism: str | None
) -> dict[str, Any]:
    """Return the options for running a cell under a version of IIT.

    Parameters
    ----------
    overrides : dict
        The configuration that was active when the campaign was planned.
    formalism : str or None
        The version of IIT, whose preset replaces those options. None keeps
        them.

    Returns
    -------
    dict
        The options, with parallel computation and progress bars turned off.
    """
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
    """Return a checksum of the configuration options that can change a result.

    These are the formalism and numerics options.
    """
    snapshot = config.snapshot()
    return _digest(
        [dataclasses.asdict(snapshot.formalism), dataclasses.asdict(snapshot.numerics)]
    )


def config_digests(
    overrides: dict[str, Any], formalisms: Iterable[str | None]
) -> dict[str, str]:
    """Return the checksum of the configuration for each version of IIT in a campaign.

    Parameters
    ----------
    overrides : dict
        The configuration that was active when the campaign was planned.
    formalisms : iterable of str or None
        The versions of IIT. None stands for that configuration as it is.

    Returns
    -------
    dict
        The checksums by version, with None written as ``"ambient"``.
    """
    digests: dict[str, str] = {}
    for formalism in dict.fromkeys(formalisms):
        with config.override(**execution_overrides(overrides, formalism)):
            digests[formalism or "ambient"] = active_config_digest()
    return digests


def file_digest(path: Path) -> str:
    """Return the SHA-256 checksum of a file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_artifact(path: Path, *, expected: str | None = None) -> tuple[Any, str]:
    """Load a saved object and return it with the checksum of its file.

    Parameters
    ----------
    path : Path
        The file.
    expected : str, optional
        The checksum that the file should have.

    Returns
    -------
    tuple of (object, str)
        The object and the checksum. Both come from the same version of the
        file, even if it is replaced in the meantime.

    Raises
    ------
    RuntimeError
        If the checksum is not the expected one.
    """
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
    """Return a checksum of a file or directory, ignoring compiled Python files."""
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
    """Check that the code and data sent with a job are those that were staged.

    Parameters
    ----------
    directory : Path
        The campaign directory on the worker.
    expected : str
        The checksum of ``staged-inputs.json``.

    Raises
    ------
    RuntimeError
        If a file has changed.
    """
    path = directory / STAGED_INPUTS
    if file_digest(path) != expected:
        raise RuntimeError("staged input manifest digest mismatch")
    for name, digest in json.loads(path.read_text(encoding="utf-8")).items():
        if staged_digest(directory / name) != digest:
            raise RuntimeError(f"staged input digest mismatch for {name}")


def execution_digest(task_path: Path, input_digests: Mapping[str, str]) -> str:
    """Return a checksum of a task file and the inputs that it reads."""
    return combine_digests(file_digest(task_path), input_digests)


def combine_digests(task_hash: str, input_digests: Mapping[str, str]) -> str:
    """Combine the checksum of a task with those of its inputs."""
    return _digest([task_hash, dict(input_digests)])


def resolve_callable_ref(ref: str) -> Any:
    """Import the function that a ``"module:name"`` reference stands for.

    Raises
    ------
    ValueError
        If ``ref`` doesn't have that form.
    """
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
    """Return a ``"module:name"`` reference to a function, after checking it.

    Parameters
    ----------
    fn : callable
        The function.
    role : str, optional
        What to call it in error messages.

    Raises
    ------
    TypeError
        If ``fn`` can't be called.
    ValueError
        If importing the reference doesn't give ``fn``. This is the case for
        lambdas, functions defined inside others, and functions defined in a
        notebook or script.
    """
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
    """Return a ``compute`` argument as a name or as a reference to a function.

    Returns
    -------
    tuple of (str or None, str or None)
        The name and the reference. One of them is None.
    """
    _check_compute(compute)
    if compute is None:
        return FULL_COMPUTE, None
    if isinstance(compute, str):
        return compute, None
    return None, validate_callable_ref(compute, role="compute callable")


def compute_arg(name: str | None) -> Any:
    """Convert the saved name of a computation to a ``compute`` argument."""
    return None if name == FULL_COMPUTE else name


def is_successful_output(output: Any) -> bool:
    """Return whether an object is a task output without errors."""
    return (
        isinstance(output, CampaignTaskOutput)
        and bool(output.entries)
        and all(entry.status in ("ok", "skipped") for entry in output.entries)
    )


def is_error_output(output: Any) -> bool:
    """Return whether an object is a task output with at least one error."""
    return (
        isinstance(output, CampaignTaskOutput)
        and bool(output.entries)
        and any(entry.status == "error" for entry in output.entries)
    )


def validate_output(output: Any, task_id: int, manifest: CampaignManifest) -> None:
    """Check that a task output belongs to a campaign.

    Parameters
    ----------
    output : CampaignTaskOutput
        The output.
    task_id : int
        The number of the task that it should come from.
    manifest : CampaignManifest
        The manifest of the campaign.

    Raises
    ------
    RuntimeError
        If the output comes from another task, version of PyPhi, input or
        configuration.

    Notes
    -----
    A task that failed before it could read its inputs has no checksums. It is
    accepted, so that it counts as failed and doesn't stop the whole campaign
    from being checked.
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
