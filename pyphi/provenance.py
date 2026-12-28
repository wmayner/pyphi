"""Records of how results were computed, and a function that saves data with one.

The results of PyPhi's main functions have a :class:`Provenance` as
``result.provenance``: the version of PyPhi, the time, how long the computation
took, and so on. Together with the settings in ``result.config`` it says how to
compute the result again.

:func:`save_data` is for your own data, such as the values that a script has
collected. It stores the record and the parameters of the script in the file, and
never replaces an existing file. :func:`read_metadata` returns what it stored. To
save a result itself, use its ``save`` method or :func:`pyphi.save`.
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
from typing import Literal

import numpy as np

from pyphi._files import write_atomic
from pyphi.conf import config
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.utils import NO_DEFAULT

if TYPE_CHECKING:
    import pandas as pd

    from pyphi.conf.snapshot import ConfigSnapshot

_PACKAGE_ROOT = Path(__file__).resolve().parent


@functools.cache
def _pyphi_version() -> str:
    """Return the installed version of PyPhi."""
    return importlib.metadata.version("pyphi")


@functools.cache
def _environment() -> tuple[str, str, str, str]:
    """Return the versions of Python, NumPy and SciPy, and the platform."""
    return (
        _platform.python_version(),
        np.__version__,
        importlib.metadata.version("scipy"),
        f"{_platform.system()}/{_platform.machine()}",
    )


@functools.cache
def _git_info() -> tuple[str | None, bool | None]:
    """Return the commit of PyPhi's repository and whether the package was changed.

    Files outside the package, such as notes or tests, do not count. Returns
    ``(None, None)`` if PyPhi does not run from its own repository, for
    example if it was installed with pip, or if git is not available. git is
    called once in each process.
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
            ["git", "status", "--porcelain", "--", "."],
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
    """A mapping that cannot be changed. The values that it returns are copies."""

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
    """How, when and with which software a result was computed.

    Attributes
    ----------
    pyphi_version : str
        The version of PyPhi.
    git_sha : str or None
        The commit, if PyPhi ran from its git repository.
    git_dirty : bool or None
        Whether files of the package had been changed since the commit.
    timestamp : str
        When the record was made, in UTC and the ISO 8601 format.
    python_version : str
        The version of Python.
    numpy_version : str
        The version of NumPy.
    scipy_version : str
        The version of SciPy.
    platform : str
        The operating system and the processor, such as ``Linux/x86_64``.
    wall_time : float or None
        How long the computation took, in seconds, if it was measured.
    seed : int or None
        The seed of the random numbers, if any were used.
    note : str or None
        A note that was added with ``result.with_provenance(note=...)``.
    estimator : mapping or None
        How a substrate was estimated from data. Only the results of
        :func:`pyphi.estimate_substrate` and :func:`pyphi.phi_posterior` record it.
    """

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
    """How a substrate was estimated from data: the kind of data, the model, the
    prior and the numbers of samples. Only the results of
    :func:`pyphi.estimate_substrate` and :func:`pyphi.phi_posterior` record it. It is
    ``None`` in an analysis of a substrate that they return, since such a substrate
    is like any other. The mapping cannot be changed, but
    ``dict(provenance.estimator)`` is a copy that can."""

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
        """Return a record of the current time and software.

        Parameters
        ----------
        wall_time : float, optional
            How long the computation took, in seconds.
        seed : int, optional
            The seed of the random numbers, if any were used.
        estimator : mapping, optional
            How the substrate was estimated, if it was estimated from data.

        Returns
        -------
        Provenance
            The record.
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
        """Return a copy of the record with another ``wall_time``, in seconds."""
        return replace(self, wall_time=wall_time)

    def display_rows(self) -> list[tuple[str, str]]:
        """Return the labels and values that are shown when a result is printed."""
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


# File systems allow 255 bytes. This leaves room for a version number and a suffix.
_LONGEST_STEM = 200
_LONGEST_VALUE = 32


def _stem_part(value: Any) -> str:
    """Return a value as text that can be part of a file name."""
    return re.sub(r"[^A-Za-z0-9_+-]", "-", str(value).replace(".", "p"))


def format_stem(
    name: str,
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
) -> str:
    """Return a file name, without a suffix, that contains the parameters of a run.

    It is ``name``, then each parameter with its value, and then ``run_label``,
    joined by underscores. A ``.`` in a value becomes ``p``, and any other
    character that is not a letter, a digit, ``_``, ``+`` or ``-`` becomes
    ``-``. A value is cut after 32 characters, and a parameter with which the name
    would have more than 200 is left out, because file names cannot be longer than
    255.

    Parameters
    ----------
    name : str
        The first part of the file name.
    params : mapping, optional
        The parameters, by name.
    run_label : str, optional
        A label to tell runs with the same parameters apart.

    Returns
    -------
    str
        The file name.

    Examples
    --------
    >>> from pyphi.provenance import format_stem
    >>> format_stem("study", {"seed": 42, "noise": 0.7}, "pilot")
    'study_seed42_noise0p7_pilot'
    """
    label = f"_{_stem_part(run_label)}" if run_label else ""
    for key, value in (params or {}).items():
        part = f"_{_stem_part(key)}{_stem_part(value)[:_LONGEST_VALUE]}"
        if len(name) + len(part) + len(label) <= _LONGEST_STEM:
            name += part
    return name + label


def unique_path(directory: Path | str, stem: str, suffix: str) -> Path:
    """Return the path of a file that does not exist yet.

    Another process can create the file in the meantime. :func:`save_data` checks
    for this again when it writes.

    Parameters
    ----------
    directory : str or Path
        The folder. It is created if it does not exist.
    stem : str
        The file name without a suffix.
    suffix : str
        The suffix, such as ``".json"``.

    Returns
    -------
    Path
        The path. If there already is a file with that name, ``_v2``, ``_v3``
        and so on is added to ``stem``.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{stem}{suffix}"
    version = 2
    while path.exists(follow_symlinks=False):
        path = directory / f"{stem}_v{version}{suffix}"
        version += 1
    return path


def _to_json(value: Any, **options: Any) -> str:
    """Return data as JSON, with arrays as lists and paths as text."""

    def convert(obj: Any) -> Any:
        if isinstance(obj, (np.generic, np.ndarray)):
            return obj.tolist()
        if isinstance(obj, Mapping):
            return dict(obj)
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    return json.dumps(value, default=convert, allow_nan=False, **options)


# Each of these returns a function that writes data to a file of one format. ``record``
# holds the provenance and the parameters.


def _json_writer(data: Any, record: dict[str, Any]) -> Callable[[BinaryIO], Any]:
    text = _to_json({**record, "data": data}, indent=2).encode()
    return lambda stream: stream.write(text)


def _npz_writer(
    arrays: Mapping[str, np.ndarray], record: dict[str, Any]
) -> Callable[[BinaryIO], Any]:
    from zipfile import ZIP_DEFLATED
    from zipfile import ZipFile

    if not isinstance(arrays, Mapping):
        kind = type(arrays).__name__
        raise TypeError(f"the format 'npz' is for a dictionary of arrays; got {kind}")
    if any(name.startswith("_") or "\0" in name for name in arrays):
        raise ValueError(
            "the name of an array cannot begin with '_' or contain a null byte; "
            f"got {list(arrays)}"
        )
    entries = {**arrays}
    entries |= {f"_{key}": np.array(_to_json(value)) for key, value in record.items()}

    def write(stream: BinaryIO) -> None:
        # NumPy 2.1 treats allow_pickle as an array name in savez_compressed.
        # np.save honors it on every supported version and streams each .npy.
        with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
            for name, array in entries.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as entry:
                    np.save(entry, array, allow_pickle=False)

    return write


def _pyarrow() -> Any:
    """Return the ``pyarrow`` package, which reads and writes parquet files."""
    try:
        import pyarrow.parquet
    except ModuleNotFoundError as error:
        raise MissingOptionalDependenciesError(
            MissingOptionalDependenciesError.MSG.format(dependencies="parquet")
        ) from error
    return pyarrow


def _parquet_writer(
    df: pd.DataFrame, record: dict[str, Any]
) -> Callable[[BinaryIO], Any]:
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        kind = type(df).__name__
        raise TypeError(f"the format 'parquet' is for a pandas DataFrame; got {kind}")
    pa = _pyarrow()
    table = pa.Table.from_pandas(df, preserve_index=True)
    metadata = {f"pyphi_{key}": _to_json(value) for key, value in record.items()}
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    return lambda stream: pa.parquet.write_table(table, stream)


_WRITERS = {"json": _json_writer, "npz": _npz_writer, "parquet": _parquet_writer}


def save_data(
    data: Any,
    directory: Path | str,
    name: str,
    *,
    format: Literal["json", "npz", "parquet"] = "json",
    params: Mapping[str, Any] | None = None,
    run_label: str | None = None,
    seed: int | None = None,
    note: str | None = None,
) -> Path:
    """Save data to a file, together with its parameters and provenance.

    The parameters are also part of the file name, shortened if they are long (see
    :func:`format_stem`). An existing file is never replaced: ``_v2``, ``_v3`` and so
    on is added to the name instead. :func:`read_metadata` returns the parameters and
    the provenance.

    Parameters
    ----------
    data : object
        The data, as described under ``format``.
    directory : str or Path
        The folder. It is created if it does not exist.
    name : str
        The first part of the file name, without a folder.
    format : {"json", "npz", "parquet"}, optional
        The format of the file, and its suffix:

        - ``"json"`` (default) is for dictionaries, lists, strings, numbers, NumPy
          arrays and paths, in any combination. Arrays are saved as lists. The
          file contains an object with ``"provenance"``, ``"params"`` and
          ``"data"``.
        - ``"npz"`` is for a dictionary of NumPy arrays. :func:`numpy.load` reads
          them. Names that begin with ``_`` are reserved.
        - ``"parquet"`` is for a :class:`pandas.DataFrame`.
          :func:`pandas.read_parquet` reads it with its index. Parquet does not
          have all the types that a table can contain: tuples, for example, are
          read back as arrays, and a column with values of different types cannot
          be saved.
    params : mapping, optional
        The parameters of the run.
    run_label : str, optional
        A label to tell runs with the same parameters apart. It is the last part
        of the file name.
    seed : int, optional
        The seed of the random numbers. By default, ``params["seed"]`` if there
        is one.
    note : str, optional
        A note for the provenance.

    Returns
    -------
    Path
        The path of the file.

    Raises
    ------
    TypeError
        If ``data`` has the wrong type for the format, or if ``params``, or ``data``
        for JSON, has a value that cannot be saved as JSON.
    ValueError
        If ``name`` contains a folder, if ``params``, or ``data`` for JSON, has a
        number that is infinite or not a number, or if an array contains Python
        objects or has a reserved name.
    MissingOptionalDependenciesError
        If the format is ``"parquet"`` and ``pyarrow`` is not installed. The
        ``parquet`` extra installs it.

    Examples
    --------
    >>> import tempfile
    >>> from pyphi import provenance
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = provenance.save_data(
    ...         {"phi": [0.1, 0.2]}, folder, "noise", params={"seed": 42}
    ...     )
    ...     path.name, provenance.read_metadata(path)["params"]
    ('noise_seed42.json', {'seed': 42})
    """
    if format not in _WRITERS:
        raise ValueError(f"format must be 'json', 'npz' or 'parquet'; got {format!r}")
    if Path(name).name != name:
        raise ValueError(f"name must be a file name without a folder; got {name!r}")
    params = dict(params or {})
    if seed is None and params.get("seed") is not None:
        seed = int(params["seed"])
    provenance = replace(Provenance.capture(seed=seed), note=note)
    write = _WRITERS[format](data, {"provenance": asdict(provenance), "params": params})

    def choose() -> Path:
        return unique_path(directory, format_stem(name, params, run_label), f".{format}")

    return write_atomic(choose(), write, next_path=choose)


def read_metadata(path: Path | str) -> dict[str, Any]:
    """Return the parameters and the provenance that are stored in a file.

    Parameters
    ----------
    path : str or Path
        A file from :func:`save_data`.

    Returns
    -------
    dict
        The provenance under ``"provenance"`` and the parameters under
        ``"params"``, each as a dictionary.

    Raises
    ------
    ValueError
        If the file does not have them, or if its suffix is not ``.json``,
        ``.npz`` or ``.parquet``.
    MissingOptionalDependenciesError
        If the file is a parquet file and ``pyarrow`` is not installed.
    """
    path = Path(path)
    keys = ("provenance", "params")
    try:
        if path.suffix == ".json":
            document = json.loads(path.read_text())
            return {key: document[key] for key in keys}
        if path.suffix == ".npz":
            with np.load(path) as arrays:
                return {key: json.loads(arrays[f"_{key}"].item()) for key in keys}
        if path.suffix == ".parquet":
            stored = _pyarrow().parquet.read_schema(path).metadata or {}
            return {key: json.loads(stored[f"pyphi_{key}".encode()]) for key in keys}
    except (KeyError, TypeError):
        raise ValueError(f"no pyphi provenance metadata in {path}") from None
    raise ValueError(f"unrecognized suffix {path.suffix!r} for {path}")


def _set_provenance(result: Any, prov: Provenance) -> None:
    """Set ``result.provenance``, also if the result cannot be changed otherwise."""
    try:
        result.provenance = prov
    except (AttributeError, TypeError):
        object.__setattr__(result, "provenance", prov)


def stamp_wall_time(result: Any, elapsed: float) -> Any:
    """Record how long a result took to compute, and return the result.

    Parameters
    ----------
    result : object
        The result. If it has no provenance, nothing is recorded.
    elapsed : float
        The time in seconds.

    Returns
    -------
    object
        The same result.
    """
    prov = getattr(result, "provenance", None)
    if prov is None:
        return result
    _set_provenance(result, prov.with_wall_time(elapsed))
    return result


def _recorded_precision(result: Any) -> int | None:
    """Return the ``precision`` with which a result was computed, or ``None``."""
    snapshot = getattr(result, "config", None)
    return snapshot.numerics.precision if snapshot is not None else None


def _use_recorded_precision(
    result: Any, other: Any = None
) -> AbstractContextManager[Any]:
    """Return a context manager that applies the ``precision`` of a result.

    With ``other``, it applies the higher of the two, so that a comparison finds
    a difference that counts as one for either result. If one of them has no
    settings, the current ``precision`` is kept.
    """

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
    """Return the version of IIT with which a result was computed.

    If the result has no settings, those in ``fallback`` are used. Without these
    either, only the general version is known, such as ``"IIT_4_0"``.
    """
    snapshot = sia.config or fallback
    if snapshot is None:
        return sia._formalism_family
    return snapshot.formalism.iit.version


def _result_metadata(
    snapshot: Any, provenance: Any
) -> tuple[ConfigSnapshot | None, Provenance | None]:
    """Return the settings and the provenance for a new result.

    ``NO_DEFAULT`` stands for the current ones. ``None`` is kept, for a result
    about which they are not known.
    """

    if snapshot is NO_DEFAULT:
        snapshot = config.snapshot()
    if provenance is NO_DEFAULT:
        provenance = Provenance.capture()
    return snapshot, provenance


class HasProvenance:
    """A result that records how it was computed.

    Attributes
    ----------
    provenance : Provenance or None
        The record.
    """

    provenance: Provenance | None

    def with_provenance(self, **fields: Any) -> HasProvenance:
        """Add information to ``provenance``, and return this result.

        The result itself is changed, not a copy. This does not affect
        comparisons with other results.

        Parameters
        ----------
        **fields
            Attributes of :class:`Provenance` and their values, such as
            ``note="run 1"`` or ``seed=42``.

        Returns
        -------
        object
            This result.

        Raises
        ------
        TypeError
            If :class:`Provenance` does not have one of the attributes.
        """
        prov = self.provenance or Provenance.capture()
        _set_provenance(self, replace(prov, **fields))
        return self


__all__ = [
    "HasProvenance",
    "Provenance",
    "format_stem",
    "read_metadata",
    "save_data",
    "stamp_wall_time",
    "unique_path",
]
