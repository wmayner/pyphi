"""Save PyPhi objects to files and load them back.

:func:`save` and :func:`load` are also available as ``pyphi.save`` and
``pyphi.load``. :func:`dumps` and :func:`loads` do the same with bytes in
memory.

A file is either JSON, which other programs can read, or MessagePack, which is
smaller. The content is the same:

- ``format``, the version of the format, which is :data:`FORMAT_VERSION`;
- ``pyphi``, the version of PyPhi that wrote the file;
- ``crc32``, the CRC-32 checksum of the content, by which :func:`load` notices a
  file that is damaged or was changed;
- ``content``, the object with all its parts, as described in
  ``pyphi/serialize/convert.py``.

Numbers are stored exactly, and arrays bit for bit.

See :doc:`/howto/save-load` for a guide with examples.
"""

import gzip
import os
import zlib
from pathlib import Path
from typing import Any
from typing import BinaryIO

import msgspec

from pyphi._files import write_atomic
from pyphi.exceptions import MissingOptionalDependenciesError
from pyphi.provenance import _pyphi_version

from . import convert

FORMAT_VERSION = 6
"""The version of the file format that :func:`save` and :func:`dumps` write."""


class _Document(msgspec.Struct, frozen=True):
    format: int
    pyphi: str
    crc32: int
    content: msgspec.Raw


def _codec(format: str) -> Any:
    if format not in ("json", "msgpack"):
        raise ValueError(f"Unknown format: {format!r}")
    return getattr(msgspec, format)


def _unreadable(data: bytes, format: str, error: Exception) -> str:
    """Say why ``data`` is not a document that this version of PyPhi can read."""
    try:
        content = _codec(format).decode(data)
    except Exception:
        hint = (
            " If it was saved as msgpack, pass format='msgpack'."
            if format == "json"
            else ""
        )
        return f"the data is not valid {format} ({error}).{hint}"
    if isinstance(content, dict) and {"__class__", "__version__"} & content.keys():
        return (
            "this file was written by the jsonify module of PyPhi 1.x "
            f"(version {content.get('__version__', 'unknown')}), which PyPhi 2 "
            "cannot read; recompute the result. A saved 1.x network can be "
            "rebuilt from its JSON as pyphi.Substrate(data['tpm'], cm=data['cm'])."
        )
    if isinstance(content, dict) and "format_version" in content:
        return (
            "this file was saved by a release candidate of PyPhi 2.0, which only that "
            "version can read; recompute the result."
        )
    return f"not a file saved by pyphi.save ({error})."


def dumps(obj: Any, *, format: str = "json") -> bytes:
    """Convert a PyPhi object to bytes, in the format that :func:`save` writes.

    Parameters
    ----------
    obj : object
        The object. :func:`save` lists the types that are supported.
    format : {"json", "msgpack"}, optional
        The format of the bytes. Default ``"json"``.

    Returns
    -------
    bytes
        The converted object, for :func:`loads` to read.

    Raises
    ------
    TypeError
        If objects of this type can't be saved.
    """
    codec = _codec(format)
    content = codec.encode(convert.encode(obj))
    return codec.encode(
        _Document(
            FORMAT_VERSION, _pyphi_version(), zlib.crc32(content), msgspec.Raw(content)
        )
    )


def loads(data: bytes, *, format: str = "json", unit_labels: Any = None) -> Any:
    """Convert bytes written by :func:`dumps` back to an object.

    Parameters
    ----------
    data : bytes
        The converted object.
    format : {"json", "msgpack"}, optional
        The format of the bytes. Default ``"json"``.
    unit_labels : UnitLabels, optional
        Labels to use instead of the saved ones for the same units.

    Returns
    -------
    object
        The object, with the type that it was saved with.

    Raises
    ------
    ValueError
        If ``data`` was not written by PyPhi 2, is damaged, or comes from a
        newer version. The message says which.
    """
    codec = _codec(format)
    try:
        document = codec.decode(data, type=_Document)
    except Exception as error:
        raise ValueError(_unreadable(data, format, error)) from error
    versions = (
        f"PyPhi {document.pyphi} saved this file, and this is PyPhi {_pyphi_version()}"
    )
    if document.format != FORMAT_VERSION:
        raise ValueError(
            f"{versions}, which reads files of format {FORMAT_VERSION}, not "
            f"{document.format}; load it with a newer version of PyPhi"
        )
    if zlib.crc32(document.content) != document.crc32:
        raise ValueError(
            "the file is damaged or was changed: its content does not have the checksum "
            "that was saved with it"
        )
    try:
        return convert.decode(codec.decode(document.content), unit_labels)
    except convert.UnknownNameError as error:
        raise ValueError(
            f"{versions}, which does not have {error}; load it with a newer version of "
            "PyPhi"
        ) from error
    except (MissingOptionalDependenciesError, MemoryError, Warning):
        raise
    except Exception as error:
        raise ValueError(
            f"{versions}, which can't read it ({type(error).__name__}: {error})"
        ) from error


_SUFFIX_FORMATS = {".json": "json", ".msgpack": "msgpack", ".mpk": "msgpack"}


def _is_gzip_path(target: Any) -> bool:
    return isinstance(target, (str, os.PathLike)) and str(target).lower().endswith(".gz")


def _infer_format(target: Any, format: str | None) -> str:
    if format is not None:
        return format
    if isinstance(target, (str, os.PathLike)):
        suffixes = [s.lower() for s in Path(target).suffixes]
        if suffixes and suffixes[-1] == ".gz":
            suffixes = suffixes[:-1]  # a .gz wraps the inner wire-format suffix
        suffix = suffixes[-1] if suffixes else ""
        return _SUFFIX_FORMATS.get(suffix, "json")
    return "json"


def save(obj: Any, target: Any, *, format: str | None = None) -> None:
    """Save a PyPhi object to a file, for :func:`load` to read.

    Parameters
    ----------
    obj : object
        A substrate, a system or a result: an :class:`~pyphi.analysis.Analysis`,
        a system irreducibility analysis, a cause-effect structure,
        distinctions, relations, an actual-causation account, a set of
        complexes, a sweep, and so on. Numbers, text, ``None``, NumPy arrays and
        pandas DataFrames can be saved too, as can lists, tuples, sets and
        dictionaries of any of these.
    target : str, os.PathLike, or binary file object
        Where to save it. A file that exists is replaced once the new one is
        complete.
    format : {"json", "msgpack"}, optional
        The format of the file. By default it follows from the name: MessagePack
        for ``.msgpack`` and ``.mpk``, and JSON for any other.

    Raises
    ------
    TypeError
        If ``obj`` is or contains an object of a type that can't be saved.
    NotImplementedError
        If ``obj`` is a part of a cause-effect structure, such as a Φ-fold. Save
        the whole structure instead.
    ValueError
        If ``obj`` has a DataFrame whose index has no name.
    MissingOptionalDependenciesError
        If ``obj`` has a table, as a sweep does, and ``pyarrow`` is not
        installed. To install it, use ``pip install "pyphi[parquet]"``.

    Notes
    -----
    If the name ends in ``.gz``, as in ``result.json.gz``, the file is
    compressed.

    A version of PyPhi older than this one may not be able to read the file.

    Examples
    --------
    >>> import tempfile
    >>> from pathlib import Path
    >>> import pyphi
    >>> substrate = pyphi.examples.basic_substrate()
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = Path(folder) / "substrate.json"
    ...     pyphi.save(substrate, path)
    ...     pyphi.load(path) == substrate
    True
    """
    data = dumps(obj, format=_infer_format(target, format))
    if not isinstance(target, (str, os.PathLike)):
        target.write(data)
        return

    def write(stream: BinaryIO) -> None:
        if _is_gzip_path(target):
            with gzip.GzipFile(filename=target, mode="wb", fileobj=stream) as zipped:
                zipped.write(data)
        else:
            stream.write(data)

    write_atomic(Path(target), write)


def load(target: Any, *, format: str | None = None) -> Any:
    """Load an object that was saved with :func:`save`.

    To check the type at the same time, use the ``load`` method of a class, as
    in ``pyphi.Analysis.load(path)``.

    Parameters
    ----------
    target : str, os.PathLike, or binary file object
        The file to read.
    format : {"json", "msgpack"}, optional
        The format of the file. By default it follows from the name, as in
        :func:`save`.

    Returns
    -------
    object
        The object, with the type that it was saved with. A NumPy number comes
        back as a Python number.

    Raises
    ------
    ValueError
        If the file was not saved by PyPhi 2, is damaged, or comes from a newer
        version. The message says which. Results saved by PyPhi 1.x or by a release
        candidate of 2.0 can't be loaded, so they have to be computed again.
    MissingOptionalDependenciesError
        If the file has a table, as that of a sweep does, and ``pyarrow`` is not
        installed. To install it, use ``pip install "pyphi[parquet]"``.

    Warns
    -----
    PyPhiWarning
        If a part of the object has a type that it should not have. If PyPhi wrote
        the file, please report this.

    Notes
    -----
    Files saved by any earlier version since 2.0 can be loaded. A table keeps the
    columns that it was saved with.

    Loading a file doesn't run any code from it: only PyPhi's own types and
    plain data are created, and nothing is unpickled. The amount of data is not
    limited, though, so a file from someone you don't trust could use up the
    memory.
    """
    fmt = _infer_format(target, format)
    try:
        if isinstance(target, (str, os.PathLike)):
            if _is_gzip_path(target):
                try:
                    with gzip.open(target, "rb") as f:
                        data = f.read()
                except (EOFError, gzip.BadGzipFile, zlib.error) as error:
                    raise ValueError(
                        "the file is not a complete gzip stream; it may be "
                        f"truncated or not compressed ({error})"
                    ) from error
            else:
                with open(target, "rb") as f:
                    data = f.read()
        else:
            data = target.read()
        return loads(data, format=fmt)
    except ValueError as error:
        if isinstance(target, (str, os.PathLike)):
            error.add_note(f"while loading {os.fspath(target)}")
        raise
