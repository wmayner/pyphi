"""Typed, compact (de)serialization of PyPhi results via msgspec.

Supports two wire formats from one schema: ``"json"`` (default, readable
structure) and ``"msgpack"`` (binary, compact). The document carries a single
top-level ``format_version`` and a node-labels frame written once per
document: nested objects whose labels match the frame store none and inherit
it on decode. A path ending in ``.gz`` is transparently gzip-compressed on
save and decompressed on load.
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
"""The ``format_version`` that :func:`dumps` writes."""

SUPPORTED_FORMAT_VERSIONS = frozenset({1, 2, 3, 4, 5})
"""The ``format_version`` values that :func:`loads` reads. Version 1 stores
every TPM factor in full. Version 2 permits storing a binary factor by
its on-probability slice alone. Version 3 adds explicit nonfinite numbers
and shared references for repeated analyses, repertoires and ties.
Version 4 records system identity, search domain, numerical precision
and evidence of ties at the system and mechanism levels. Version 5 adds
symbolic partition families with references to their winning members."""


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
    except msgspec.MsgspecError as error:
        raise ValueError(_unreadable(data, fmt, error)) from error
    except RecursionError as error:
        raise ValueError(_TOO_DEEP) from error


def _unreadable(data: bytes, fmt: str, error: Exception) -> str:
    """Say why ``data`` is not a document this version of PyPhi can read."""
    try:
        content = _codec(fmt).decode(data)
    except msgspec.MsgspecError:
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
    payload, frame = convert.encode_document(obj, format=format)
    doc = _Document(format_version=FORMAT_VERSION, payload=payload, unit_labels=frame)
    return _codec(format).encode(doc)


def loads(data: bytes, *, format: str = "json", unit_labels: Any = None) -> Any:
    """Deserialize a document produced by :func:`dumps`.

    Parameters
    ----------
    data : bytes
        The serialized document.
    format : {"json", "msgpack"}, optional
        Wire format. Defaults to ``"json"``.
    unit_labels : UnitLabels, optional
        Replacement label frame. If given, it is used in place of the
        document's stored frame; objects carrying their own per-object
        labels keep them.

    Raises
    ------
    ValueError
        If ``data`` is not a document produced by :func:`dumps` in a format
        this version reads, including a ``format_version`` outside
        :data:`SUPPORTED_FORMAT_VERSIONS`; the message says what the data
        appears to be.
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
    """Serialize ``obj`` to ``target``.

    Parameters
    ----------
    obj : Any
        A registered PyPhi object, a boolean, integer, float or string,
        or a tuple or list of these. Corresponding NumPy scalars load as
        Python values.
    target : str or os.PathLike or file object
        Destination path, or an open binary file object to write to.
    format : {"json", "msgpack"}, optional
        Wire format. If None (the default), it is inferred from a path's
        extension: ``.json`` gives ``"json"``; ``.msgpack`` or ``.mpk`` give
        ``"msgpack"``; any other extension, or a non-path target, gives
        ``"json"``.

    Notes
    -----
    Both formats preserve nonfinite scientific values. Free-form metadata
    containing nonfinite numbers requires MessagePack.

    Path destinations are replaced only after the new file is complete.
    A path ending in ``.gz`` is gzip-compressed, with the wire format taken
    from the inner suffix (``result.json.gz`` yields gzip-compressed JSON).
    Compression is applied only to path targets, not to file objects.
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
    """Deserialize a PyPhi domain object from ``target``.

    Parameters
    ----------
    target : str or os.PathLike or file object
        Source path, or an open binary file object to read from.
    format : {"json", "msgpack"}, optional
        Wire format. If None (the default), it is inferred from a path's
        extension exactly as in :func:`save`.

    Returns
    -------
    Any
        The reconstructed PyPhi domain object.

    Raises
    ------
    ValueError
        If the data is not a document saved by :func:`save`, for example a
        PyPhi 1.x ``jsonify`` file. The error's notes give the path.

    Notes
    -----
    A path ending in ``.gz`` is transparently decompressed.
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
