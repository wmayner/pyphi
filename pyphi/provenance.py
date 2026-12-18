"""Provenance record attached to top-level result objects.

A :class:`Provenance` captures how, when, and by what code a result was
computed: the pyphi version and source revision, a timestamp and wall-clock
duration, the RNG seed when one was used, and the Python / numpy / scipy
versions and platform. It is a sibling to :class:`pyphi.conf.ConfigSnapshot`
(which records the configuration), so a saved result is self-describing.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import platform as _platform
import re
import subprocess
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import replace
from datetime import UTC
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import BinaryIO

import numpy as np

from pyphi._files import write_atomic

if TYPE_CHECKING:
    import pandas as pd

    from pyphi.conf.snapshot import ConfigSnapshot

_PACKAGE_ROOT = Path(__file__).resolve().parent


@functools.cache
def _pyphi_version() -> str:
    """Installed distribution version for this interpreter."""
    return importlib.metadata.version("pyphi")


@functools.cache
def _environment() -> tuple[str, str, str, str]:
    """Process-stable interpreter, library and platform identifiers."""
    return (
        _platform.python_version(),
        np.__version__,
        importlib.metadata.version("scipy"),
        f"{_platform.system()}/{_platform.machine()}",
    )


@functools.cache
def _git_info() -> tuple[str | None, bool | None]:
    """Return ``(commit_sha, is_dirty)`` for the package's working tree.

    Returns ``(None, None)`` when git is unavailable or the package is not
    inside a working tree (e.g. an installed wheel). Cached: the subprocess
    runs at most once per process.
    """
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_PACKAGE_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        ownership = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "__init__.py"],
            cwd=_PACKAGE_ROOT,
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if ownership.returncode != 0:
            # The discovered repository does not track the package (e.g. an
            # installed wheel inside another project's git tree); its commit
            # says nothing about the pyphi code version.
            return None, None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=_PACKAGE_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return None, None
    return sha, bool(status.strip())


class _EstimatorRecord(Mapping[str, Any]):
    """A read-only snapshot whose JSON containers are detached on access."""

    def __init__(self, values: Mapping[str, Any]):
        self._values = deepcopy(dict(values))

    def __getitem__(self, key: str) -> Any:
        return deepcopy(self._values[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(self._values)


@dataclass(frozen=True)
class Provenance:
    """Immutable record of how, when, and by what code a result was computed."""

    pyphi_version: str
    git_sha: str | None
    git_dirty: bool | None
    timestamp: str
    python_version: str
    numpy_version: str
    scipy_version: str
    platform: str
    wall_time: float | None = None
    seed: int | None = None
    note: str | None = None
    estimator: Mapping[str, Any] | None = None
    """Structured record of how an estimated input was produced (data regime,
    estimator model, prior, sample counts). ``None`` for results computed from
    an exactly specified substrate. The mapping is read-only. Nested
    containers are returned as copies, so ``dict(record.estimator)`` gives
    an independent dictionary for export."""

    def __post_init__(self) -> None:
        if self.estimator is not None:
            object.__setattr__(self, "estimator", _EstimatorRecord(self.estimator))

    @classmethod
    def capture(
        cls,
        *,
        wall_time: float | None = None,
        seed: int | None = None,
        estimator: Mapping[str, Any] | None = None,
    ) -> Provenance:
        """Capture the current environment into a :class:`Provenance`.

        Parameters
        ----------
        wall_time : float or None, optional
            Wall-clock duration of the computation in seconds, supplied by
            the compute entry point.
        seed : int or None, optional
            The seed of the random number generator, supplied only by code
            paths that drew random numbers.
        estimator : Mapping[str, Any] or None, optional
            How an estimated input was produced, supplied only by estimation
            entry points.

        Returns
        -------
        Provenance
            The pyphi version, source revision, current UTC time, and
            Python, numpy, scipy and platform identifiers, with the three
            arguments recorded by value. All three are ``None`` for a
            deterministic result constructed directly.
        """
        sha, dirty = _git_info()
        python, numpy, scipy_version, platform = _environment()
        return cls(
            pyphi_version=_pyphi_version(),
            git_sha=sha,
            git_dirty=dirty,
            timestamp=datetime.now(UTC).isoformat(),
            python_version=python,
            numpy_version=numpy,
            scipy_version=scipy_version,
            platform=platform,
            wall_time=wall_time,
            seed=seed,
            estimator=estimator,
        )

    def with_wall_time(self, wall_time: float) -> Provenance:
        """Return a copy with ``wall_time`` set (the record is frozen)."""
        return replace(self, wall_time=wall_time)

    def display_rows(self) -> list[tuple[str, str]]:
        """Return ``(label, value)`` pairs for the display layer."""
        git = "n/a"
        if self.git_sha is not None:
            git = self.git_sha[:12] + (" (dirty)" if self.git_dirty else "")
        rows = [
            ("pyphi", self.pyphi_version),
            ("git", git),
            ("Computed", self.timestamp),
            (
                "Wall time",
                "n/a" if self.wall_time is None else f"{self.wall_time:.3g} s",
            ),
            ("Python", self.python_version),
            ("numpy", self.numpy_version),
            ("scipy", self.scipy_version),
            ("Platform", self.platform),
        ]
        if self.seed is not None:
            rows.append(("Seed", str(self.seed)))
        if self.note is not None:
            rows.append(("Note", self.note))
        if self.estimator is not None:
            rows.append(
                (
                    "Estimator",
                    ", ".join(
                        f"{key}={self.estimator.get(key)}"
                        for key in ("regime", "model", "n_transitions")
                    ),
                )
            )
        return rows


def _stem_value(value: Any) -> str:
    """Format a parameter value for use in a filename stem."""
    return re.sub(r"[^A-Za-z0-9_+-]", "-", str(value).replace(".", "p"))


def format_stem(
    name: str,
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
) -> str:
    """Build a filename stem encoding a script's parameters.

    Joins ``name``, one ``{key}{value}`` segment per ``params`` entry (in
    insertion order), and ``run_label`` when given, with underscores.
    Values and the run label are formatted with ``str()``; ``.`` becomes
    ``p`` (so ``0.7`` → ``0p7`` and the filename keeps a single suffix)
    and any character outside ``[A-Za-z0-9_+-]`` becomes ``-``. ``name``
    and the keys of ``params`` are used verbatim.

    Parameters
    ----------
    name : str
        The first segment of the stem.
    params : Mapping[str, Any] or None, optional
        The parameters to encode, one segment each.
    run_label : str or None, optional
        A label for the run, appended as the last segment. An empty label
        adds no segment.

    Returns
    -------
    str
        The stem, without a suffix.

    Examples
    --------
    >>> format_stem("study", {"seed": 42, "noise": 0.7}, "pilot")
    'study_seed42_noise0p7_pilot'
    """
    parts = [name]
    for key, value in (params or {}).items():
        parts.append(f"{key}{_stem_value(value)}")
    if run_label:
        parts.append(_stem_value(run_label))
    return "_".join(parts)


def unique_path(directory: Path | str, stem: str, suffix: str) -> Path:
    """Suggest the first free filename in a versioned series.

    Creates ``directory`` (with parents) if it does not exist. The path is
    a suggestion only. Concurrent callers can see the same free name.
    The experiment writers check for collisions again at publication.

    Parameters
    ----------
    directory : Path or str
        The directory the file is to be written in.
    stem : str
        The filename without its suffix.
    suffix : str
        The suffix, including its leading dot.

    Returns
    -------
    Path
        ``directory/stem+suffix`` if no file has that name; otherwise the
        first of ``stem_v2``, ``stem_v3``, ... that is unused. The file
        itself is not created.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}{suffix}"
    version = 2
    while path.exists(follow_symlinks=False):
        path = directory / f"{stem}_v{version}{suffix}"
        version += 1
    return path


def _write_experiment(
    directory: Path | str, stem: str, suffix: str, write: Callable[[BinaryIO], Any]
) -> Path:
    def choose() -> Path:
        return unique_path(directory, stem, suffix)

    return write_atomic(choose(), write, next_path=choose)


def _json_default(obj: Any) -> Any:
    """``json.dumps`` fallback for numpy values and paths."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, _EstimatorRecord):
        return dict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _capture_metadata(
    params: Mapping[str, Any] | None,
    seed: int | None,
    note: str | None,
) -> Provenance:
    """Capture a :class:`Provenance`, resolving the seed from ``params``."""
    if seed is None and params is not None and params.get("seed") is not None:
        seed = int(params["seed"])
    prov = Provenance.capture(seed=seed)
    if note is not None:
        prov = replace(prov, note=note)
    return prov


def save_json(
    data: Any,
    directory: Path | str,
    name: str,
    *,
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
    seed: int | None = None,
    note: str | None = None,
) -> Path:
    """Write ``data`` to a self-describing, non-clobbering JSON file.

    The file holds the envelope ``{"provenance": ..., "params": ...,
    "data": ...}``. The filename encodes ``params`` and ``run_label``
    (see :func:`format_stem`); an existing file is never overwritten (a
    ``_v2``/``_v3`` suffix is added instead). The provenance record
    stores the seed from ``seed`` or, when omitted, from
    ``params["seed"]``. numpy scalars and arrays in ``data`` are
    converted to JSON-native values.

    Parameters
    ----------
    data : Any
        The payload. It may nest dicts, lists, strings, numbers, numpy
        scalars and arrays, and paths.
    directory : Path or str
        The directory to write in, created if it does not exist.
    name : str
        The first segment of the filename.
    params : Mapping[str, Any] or None, optional
        The parameters of the run. They are encoded in the filename and
        stored in the file.
    run_label : str or None, optional
        A label for the run, appended to the filename.
    seed : int or None, optional
        The seed to record in the provenance. When omitted,
        ``params["seed"]`` is recorded if it is present and not ``None``.
    note : str or None, optional
        A free-form note to record in the provenance.

    Returns
    -------
    Path
        The path of the file written.

    Raises
    ------
    TypeError
        If ``data`` or ``params`` holds a value that cannot be written as
        JSON.
    ValueError
        If ``data`` or ``params`` contains a nonfinite number.
    """
    prov = _capture_metadata(params, seed, note)
    envelope = {
        "provenance": asdict(prov),
        "params": dict(params or {}),
        "data": data,
    }
    payload = json.dumps(
        envelope, indent=2, default=_json_default, allow_nan=False
    ).encode()
    return _write_experiment(
        directory,
        format_stem(name, params, run_label),
        ".json",
        lambda f: f.write(payload),
    )


def _metadata_json(
    prov: Provenance, params: Mapping[str, Any] | None
) -> tuple[str, str]:
    """Serialize the provenance record and params as JSON strings."""
    return (
        json.dumps(asdict(prov), default=_json_default, allow_nan=False),
        json.dumps(dict(params or {}), default=_json_default, allow_nan=False),
    )


def save_npz(
    arrays: Mapping[str, np.ndarray],
    directory: Path | str,
    name: str,
    *,
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
    seed: int | None = None,
    note: str | None = None,
) -> Path:
    """Write ``arrays`` to a self-describing, non-clobbering ``.npz`` file.

    The compressed archive holds the arrays without pickling, plus two
    reserved entries ``_provenance`` and ``_params`` holding JSON strings
    (read back with :func:`read_metadata`). Filename, versioning, and seed
    resolution follow :func:`save_json`.

    Parameters
    ----------
    arrays : Mapping[str, np.ndarray]
        The arrays to store, by name.
    directory : Path or str
        The directory to write in, created if it does not exist.
    name : str
        The first segment of the filename.
    params : Mapping[str, Any] or None, optional
        The parameters of the run. They are encoded in the filename and
        stored in the file.
    run_label : str or None, optional
        A label for the run, appended to the filename.
    seed : int or None, optional
        The seed to record in the provenance. When omitted,
        ``params["seed"]`` is recorded if it is present and not ``None``.
    note : str or None, optional
        A free-form note to record in the provenance.

    Returns
    -------
    Path
        The path of the file written.

    Raises
    ------
    ValueError
        If an array requires pickling, a name begins with ``_`` or contains
        a null byte, or ``params`` contains a nonfinite number.
    TypeError
        If ``params`` holds a value that cannot be written as JSON.
    """
    from zipfile import ZIP_DEFLATED
    from zipfile import ZipFile

    reserved = [key for key in arrays if key.startswith("_")]
    if reserved:
        raise ValueError(f"array names beginning with '_' are reserved: {reserved}")
    if any("\0" in key for key in arrays):
        raise ValueError("array names cannot contain a null byte")
    prov = _capture_metadata(params, seed, note)
    prov_json, params_json = _metadata_json(prov, params)
    entries = {
        **arrays,
        "_provenance": np.array(prov_json),
        "_params": np.array(params_json),
    }

    def write(stream: BinaryIO) -> None:
        # NumPy 2.1 treats allow_pickle as an array name in savez_compressed.
        # np.save honors it on every supported version and streams each .npy.
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for key, array in entries.items():
                with archive.open(f"{key}.npy", "w", force_zip64=True) as entry:
                    np.save(entry, array, allow_pickle=False)

    return _write_experiment(
        directory, format_stem(name, params, run_label), ".npz", write
    )


def save_dataframe(
    df: pd.DataFrame,
    directory: Path | str,
    name: str,
    *,
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
    seed: int | None = None,
    note: str | None = None,
) -> Path:
    """Write ``df`` to a self-describing, non-clobbering parquet file.

    The frame is written with its index preserved; ``pyphi_provenance``
    and ``pyphi_params`` entries (JSON strings) are merged into the
    parquet schema metadata, so :func:`pandas.read_parquet` reads the
    data normally and :func:`read_metadata` recovers the metadata.
    Filename, versioning, and seed resolution follow :func:`save_json`.
    DataFrame fidelity follows parquet semantics.

    Parameters
    ----------
    df : pandas.DataFrame
        The frame to store.
    directory : Path or str
        The directory to write in, created if it does not exist.
    name : str
        The first segment of the filename.
    params : Mapping[str, Any] or None, optional
        The parameters of the run. They are encoded in the filename and
        stored in the file.
    run_label : str or None, optional
        A label for the run, appended to the filename.
    seed : int or None, optional
        The seed to record in the provenance. When omitted,
        ``params["seed"]`` is recorded if it is present and not ``None``.
    note : str or None, optional
        A free-form note to record in the provenance.

    Returns
    -------
    Path
        The path of the file written.

    Raises
    ------
    MissingOptionalDependenciesError
        If ``pyarrow`` is not installed.
    ValueError
        If ``params`` contains a nonfinite number.
    TypeError
        If ``params`` holds a value that cannot be written as JSON.
    """
    from pyphi.serialize.frames import require_pyarrow

    pa = require_pyarrow()
    import pyarrow.parquet as pq

    prov = _capture_metadata(params, seed, note)
    prov_json, params_json = _metadata_json(prov, params)
    table = pa.Table.from_pandas(df, preserve_index=True)
    metadata = dict(table.schema.metadata or {})
    metadata[b"pyphi_provenance"] = prov_json.encode()
    metadata[b"pyphi_params"] = params_json.encode()
    return _write_experiment(
        directory,
        format_stem(name, params, run_label),
        ".parquet",
        lambda f: pq.write_table(table.replace_schema_metadata(metadata), f),
    )


def read_metadata(path: Path | str) -> dict[str, Any]:
    """Read the provenance and params embedded in a writer's output file.

    Dispatches on the file suffix (``.json``, ``.npz``, or ``.parquet``).
    The payload of an ``.npz`` or ``.parquet`` file is not loaded.

    Parameters
    ----------
    path : Path or str
        A file written by :func:`save_json`, :func:`save_npz`, or
        :func:`save_dataframe`.

    Returns
    -------
    dict[str, Any]
        ``{"provenance": dict, "params": dict}``: the provenance record and
        the parameters stored with the file.

    Raises
    ------
    ValueError
        If the file does not hold the expected metadata, or its suffix is
        not one of the three.
    MissingOptionalDependenciesError
        If the file is a parquet file and ``pyarrow`` is not installed.
    """
    path = Path(path)
    missing = ValueError(f"no pyphi provenance metadata in {path}")
    if path.suffix == ".json":
        document = json.loads(path.read_text())
        try:
            return {
                "provenance": document["provenance"],
                "params": document["params"],
            }
        except (KeyError, TypeError):
            raise missing from None
    if path.suffix == ".npz":
        with np.load(path) as npz:
            try:
                return {
                    "provenance": json.loads(str(npz["_provenance"][()])),
                    "params": json.loads(str(npz["_params"][()])),
                }
            except KeyError:
                raise missing from None
    if path.suffix == ".parquet":
        from pyphi.serialize.frames import require_pyarrow

        require_pyarrow()
        import pyarrow.parquet as pq

        metadata = pq.read_schema(path).metadata or {}
        try:
            return {
                "provenance": json.loads(metadata[b"pyphi_provenance"]),
                "params": json.loads(metadata[b"pyphi_params"]),
            }
        except KeyError:
            raise missing from None
    raise ValueError(f"unrecognized suffix {path.suffix!r} for {path}")


def _set_provenance(result: Any, prov: Provenance) -> None:
    """Assign ``prov`` to ``result.provenance``, working around frozen results."""
    try:
        result.provenance = prov
    except (AttributeError, TypeError):
        object.__setattr__(result, "provenance", prov)


def stamp_wall_time(result: Any, elapsed: float) -> Any:
    """Set ``elapsed`` seconds on ``result.provenance`` if it has one.

    Returns ``result``. A no-op when the result carries no provenance, so it
    is safe to call on any value returned from a compute entry point. The
    provenance record is frozen, so a copy with ``wall_time`` set replaces it.
    """
    prov = getattr(result, "provenance", None)
    if prov is None:
        return result
    _set_provenance(result, prov.with_wall_time(elapsed))
    return result


def _recorded_precision(result: Any) -> int | None:
    """Use the precision at selection time, falling back to live comparisons."""
    snapshot = getattr(result, "config", None)
    return snapshot.numerics.precision if snapshot is not None else None


def _use_recorded_precision(
    result: Any, other: Any = None
) -> AbstractContextManager[Any]:
    """Keep nested tie and comparison routines at the recorded precision.

    A difference visible at either result's precision belongs in a diff.
    Use the finer tolerance symmetrically. Missing records fall back to
    the live tolerance, as they do in scalar comparisons.
    """
    from pyphi.conf import config

    precision = _recorded_precision(result)
    if other is not None:
        second = _recorded_precision(other)
        if precision is None or second is None:
            return nullcontext()
        precision = max(precision, second)
    if precision is None or precision == config.numerics.precision:
        return nullcontext()
    return config.override(precision=precision)


def _recorded_formalism(sia: Any, fallback: ConfigSnapshot | None = None) -> str:
    """Use the result's snapshot, its enclosing one, or just the known IIT family."""
    snapshot = sia.config or fallback
    if snapshot is None:
        return sia._formalism_family
    return snapshot.formalism.iit.version


def _result_metadata(
    snapshot: Any, provenance: Any
) -> tuple[ConfigSnapshot | None, Provenance | None]:
    """Capture omitted fields for new computations, preserving explicit gaps."""
    from pyphi.utils import NO_DEFAULT

    if snapshot is NO_DEFAULT:
        from pyphi.conf import config

        snapshot = config.snapshot()
    if provenance is NO_DEFAULT:
        provenance = Provenance.capture()
    return snapshot, provenance


class HasProvenance:
    """Mixin for result types that carry a :class:`Provenance` record.

    Provides :meth:`with_provenance` so a user can record their own context
    (a free-form ``note``, the ``seed`` they controlled) on a computed result.
    """

    provenance: Provenance | None

    def with_provenance(self, **fields: Any) -> HasProvenance:
        """Update this result's provenance record in place and return ``self``.

        ``fields`` are merged into the existing record, e.g.
        ``result.with_provenance(note="run 1", seed=42)``. Unknown field names
        raise :class:`TypeError`. Provenance is metadata, not part of the
        result's value, so the update never affects equality, diffs, or stored
        goldens; updating in place (rather than copying the whole result) keeps
        that explicit.
        """
        prov = self.provenance or Provenance.capture()
        _set_provenance(self, replace(prov, **fields))
        return self


__all__ = [
    "HasProvenance",
    "Provenance",
    "format_stem",
    "read_metadata",
    "save_dataframe",
    "save_json",
    "save_npz",
    "stamp_wall_time",
    "unique_path",
]
