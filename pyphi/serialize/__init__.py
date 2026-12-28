"""Save PyPhi objects to files and load them back.

:func:`save` and :func:`load` are also available as ``pyphi.save`` and
``pyphi.load``. :func:`dumps` and :func:`loads` do the same with bytes in
memory.

A file is either JSON, which other programs can read, or MessagePack, which is
smaller. The content is the same: a ``format_version``, the unit labels, and the
object with all its parts. Arrays are stored bit for bit, so numbers don't
change.

See :doc:`/howto/save-load` for a guide with examples.
"""

import gzip
import os
import threading
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import BinaryIO

import msgspec

from pyphi._files import write_atomic

from . import _compat
from . import convert
from . import schema

FORMAT_VERSION = 5
"""The version of the file format that :func:`save` and :func:`dumps` write."""

SUPPORTED_FORMAT_VERSIONS = frozenset({1, 2, 3, 4, 5})
"""The versions of the file format that :func:`load` and :func:`loads` read.

Version 1 stores the TPM of every unit in full. In version 2, half of a binary
unit's TPM can be left out, since it follows from the other half. Version 3
marks infinities and NaN explicitly and stores repeated analyses, repertoires
and ties once. Versions 4 and 5 record the system, the search and the precision
behind a result, along with the evidence for ties."""


class _Document(msgspec.Struct, frozen=True, omit_defaults=True):
    format_version: int
    payload: schema.Value
    # The document's unit-labels frame: claimed once by the first labeled
    # payload object, inherited on decode by every object that carries none.
    unit_labels: (
        schema.UnitLabelsSchema | schema.NodeLabelsSchema | None | msgspec.UnsetType
    ) = msgspec.UNSET
    # Legacy field name written before the Node→Unit rename; read on decode.
    node_labels: (
        schema.UnitLabelsSchema | schema.NodeLabelsSchema | None | msgspec.UnsetType
    ) = msgspec.UNSET


def _codec(fmt: str):
    if fmt == "json":
        return msgspec.json
    if fmt == "msgpack":
        return msgspec.msgpack
    raise ValueError(f"Unknown format: {fmt!r}")


_DECODERS: dict[str, Callable[[bytes], _Document]] = {}
_DECODER_LOCK = threading.Lock()


def _document_decoder(fmt: str) -> Callable[[bytes], _Document]:
    # Both formats populate the same msgspec annotation cache on first
    # use. A concurrent build can observe an incomplete recursive type and
    # crash the interpreter. Only construction needs the shared lock.
    if fmt not in _DECODERS:
        with _DECODER_LOCK:
            if fmt not in _DECODERS:
                _DECODERS[fmt] = _codec(fmt).Decoder(type=_Document).decode
    return _DECODERS[fmt]


_TOO_DEEP = (
    "the document nests objects too deeply to decode within Python's recursion "
    "limit; it is probably damaged or was not saved by pyphi.save"
)


def _decode(data: bytes, fmt: str) -> _Document:
    try:
        return _document_decoder(fmt)(data)
    except (msgspec.MsgspecError, TypeError) as error:
        raise ValueError(_unreadable(data, fmt, error)) from error
    except RecursionError as error:
        raise ValueError(_TOO_DEEP) from error


def _unreadable(data: bytes, fmt: str, error: Exception) -> str:
    """Say why ``data`` is not a document that this version of PyPhi can read."""
    try:
        content = _codec(fmt).decode(data)
    except (msgspec.MsgspecError, TypeError):  # TypeError: a map as a map key
        hint = (
            " If it was saved as msgpack, pass format='msgpack'."
            if fmt == "json"
            else ""
        )
        return f"the data is not valid {fmt} ({error}).{hint}"
    if isinstance(content, dict) and {"__class__", "__version__"} & content.keys():
        return (
            "this file was written by the jsonify module of PyPhi 1.x "
            f"(version {content.get('__version__', 'unknown')}), which PyPhi 2 "
            "cannot read; recompute the result. A saved 1.x network can be "
            "rebuilt from its JSON as pyphi.Substrate(data['tpm'], cm=data['cm'])."
        )
    if not isinstance(content, dict) or "format_version" not in content:
        return "not a file saved by pyphi.save: it has no format_version."
    version = content["format_version"]
    if (
        fmt == "json"
        and type(version) is int
        and version in (1, 2)
        and "got `null`" in str(error)
    ):
        return (
            f"the format_version {version} document has an invalid field ({error}). "
            "Earlier JSON writers could replace a nonfinite number with null. "
            "If the original value is unavailable, recompute the result."
        )
    return (
        f"the file does not match this version's format ({error}); it may have "
        "been saved by a newer version of PyPhi."
    )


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
    payload, frame = convert.encode_document(obj, format=format)
    doc = _Document(format_version=FORMAT_VERSION, payload=payload, unit_labels=frame)
    return _codec(format).encode(doc)


def loads(data: bytes, *, format: str = "json", unit_labels: Any = None) -> Any:
    """Convert bytes written by :func:`dumps` back to an object.

    Parameters
    ----------
    data : bytes
        The converted object.
    format : {"json", "msgpack"}, optional
        The format of the bytes. Default ``"json"``.
    unit_labels : UnitLabels, optional
        Labels to use instead of those that the object was saved with. Any part
        of it that has labels of its own keeps them.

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
    doc = _decode(data, format)
    if doc.format_version not in SUPPORTED_FORMAT_VERSIONS:
        readable = ", ".join(str(v) for v in sorted(SUPPORTED_FORMAT_VERSIONS))
        reason = (
            "the file was saved by a newer version of PyPhi"
            if doc.format_version > FORMAT_VERSION
            else "no version of PyPhi writes that format_version, so the file "
            "is damaged or was not saved by pyphi.save"
        )
        raise ValueError(
            f"cannot load format_version {doc.format_version}: this version of "
            f"PyPhi reads format_version {readable}; {reason}"
        )
    try:
        frame = _compat.renamed(doc, "unit_labels", "node_labels", default=None)
        return convert.decode_document(
            doc.payload,
            frame,
            unit_labels=unit_labels,
            format=format,
            format_version=doc.format_version,
        )
    except RecursionError as error:
        raise ValueError(_TOO_DEEP) from error
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        # A damaged or hand-edited payload fails wherever the decoder first
        # meets the bad field; report it as data that does not match.
        raise ValueError(
            "the document does not match the format this version of PyPhi "
            f"writes; a field is missing or malformed ({type(error).__name__}: "
            f"{error})"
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
        complexes, a sweep, and so on. Numbers, strings and booleans can be
        saved too, as can a list or tuple of any of these. A list can also hold
        NumPy arrays and dictionaries.
    target : str, os.PathLike, or binary file object
        Where to save it. A file that exists is replaced once the new one is
        complete.
    format : {"json", "msgpack"}, optional
        The format of the file. By default it follows from the name: MessagePack
        for ``.msgpack`` and ``.mpk``, and JSON for any other.

    Raises
    ------
    TypeError
        If objects of this type can't be saved.
    NotImplementedError
        If ``obj`` is a part of a cause-effect structure, such as a Φ-fold. Save
        the whole structure instead.
    ValueError
        If ``obj`` has something that can't be stored in this format. The
        message says what to change.
    OverflowError
        If ``obj`` has an integer that is too large for MessagePack. Use JSON
        instead.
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
        version. The message says which. Results from PyPhi 1.x can't be loaded,
        so they have to be computed again.
    MissingOptionalDependenciesError
        If the file has a table, as that of a sweep does, and ``pyarrow`` is not
        installed. To install it, use ``pip install "pyphi[parquet]"``.

    Notes
    -----
    Files saved by any earlier version of PyPhi 2 can be loaded, including those
    of its release candidates. A table keeps the columns that it was saved with. An
    exception is a JSON file in which a release candidate had to write an infinite
    number or NaN. It wrote ``null`` instead, so the value is lost, and loading the
    file raises a ``ValueError``.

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
