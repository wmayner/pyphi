# pyright: strict
"""Exact, compact serialization of numpy arrays as ``.npy`` bytes.

The ``.npy`` format records dtype, shape, byte order, and Fortran/C order, so an
array round-trips bit-identically and loads correctly across platforms. Stored in
a ``bytes`` schema field, msgspec emits it as base64 in JSON and as raw bytes in
msgpack. Only numeric arrays are written and read; an array of Python objects
is refused in both directions, so a serialized file can never execute code on
load.
"""

import functools
import io
import math
import struct
from collections.abc import Callable
from typing import Any
from typing import cast

import numpy as np

_HeaderReader = Callable[[io.BytesIO], tuple[tuple[int, ...], bool, np.dtype[Any]]]

_fmt: Any = np.lib.format

# The ``.npy`` versions ``numpy.save`` writes for the numeric arrays PyPhi
# stores, mapped to the header length format and header reader for each version.
_HEADER_READERS: dict[tuple[int, int], tuple[struct.Struct, _HeaderReader]] = {
    (1, 0): (struct.Struct("<H"), cast(_HeaderReader, _fmt.read_array_header_1_0)),
    (2, 0): (struct.Struct("<I"), cast(_HeaderReader, _fmt.read_array_header_2_0)),
}

# Boolean, signed and unsigned integer, floating-point, and complex.
_NUMERIC_KINDS = frozenset("biufc")

_CORRUPT = "a saved array is corrupt"
_MAGIC_PREFIX: bytes = _fmt.MAGIC_PREFIX
_write_header_1_0: Callable[[io.BytesIO, dict[str, Any]], None] = (
    _fmt.write_array_header_1_0
)
_write_header_2_0: Callable[[io.BytesIO, dict[str, Any]], None] = (
    _fmt.write_array_header_2_0
)


@functools.lru_cache(maxsize=512)
def _npy_header(dtype_str: str, shape: tuple[int, ...], fortran_order: bool) -> bytes:
    """Build and cache a ``.npy`` header prefix for ``(dtype, shape, order)``."""
    buffer = io.BytesIO()
    header_dict: dict[str, Any] = {
        "descr": dtype_str,
        "fortran_order": fortran_order,
        "shape": shape,
    }
    try:
        _write_header_1_0(buffer, header_dict)
    except ValueError:
        buffer = io.BytesIO()
        _write_header_2_0(buffer, header_dict)
    return buffer.getvalue()


@functools.lru_cache(maxsize=512)
def _parse_npy_header(
    version: tuple[int, int], raw_header: bytes
) -> tuple[tuple[int, ...], bool, np.dtype[Any]]:
    """Parse and cache a ``.npy`` header via NumPy's own versioned reader."""
    _, read_header = _HEADER_READERS[version]
    return read_header(io.BytesIO(raw_header))


def array_to_bytes(arr: np.ndarray[Any, Any]) -> bytes:
    if arr.dtype.kind not in _NUMERIC_KINDS:
        # Delegate to NumPy so object/structured dtypes raise the exact same error.
        buffer = io.BytesIO()
        np.save(buffer, arr, allow_pickle=False)
        return buffer.getvalue()
    fortran_order = bool(arr.flags.f_contiguous and not arr.flags.c_contiguous)
    header = _npy_header(arr.dtype.str, arr.shape, fortran_order)
    return header + arr.tobytes(order="F" if fortran_order else "C")


def bytes_to_array(data: bytes) -> np.ndarray[Any, Any]:
    """Decode the ``.npy`` bytes written by :func:`array_to_bytes`.

    Parameters
    ----------
    data : bytes
        One array in ``.npy`` format.

    Returns
    -------
    numpy.ndarray
        The array, with the dtype, shape, and memory order it was saved with.

    Raises
    ------
    ValueError
        If ``data`` is not ``.npy`` bytes, declares a dtype other than a
        boolean, integer, floating-point, or complex one (an array of Python
        objects in particular), or does not hold exactly the bytes its
        header declares.

    Notes
    -----
    The header is checked against the length of ``data`` before any array is
    allocated, so a header that declares more elements than the bytes that
    follow is rejected without reserving memory for them.
    """
    try:
        if len(data) < 10 or not data.startswith(_MAGIC_PREFIX):
            raise ValueError("not a .npy stream")
        version = (data[6], data[7])
        entry = _HEADER_READERS.get(version)
        if entry is None:
            raise ValueError(f"unsupported .npy version {version}")
        len_struct, _ = entry
        header_start = 8 + len_struct.size
        if len(data) < header_start:
            raise ValueError("truncated .npy header length")
        (header_len,) = len_struct.unpack_from(data, 8)
        data_offset = header_start + header_len
        if len(data) < data_offset:
            raise ValueError("truncated .npy header")
        shape, fortran_order, dtype = _parse_npy_header(version, data[8:data_offset])
    except (
        ValueError,
        TypeError,
        SyntaxError,
        EOFError,
        LookupError,
        OverflowError,
    ) as error:
        # numpy's own messages for unreadable input suggest unpickling the
        # data, which is never safe here, so they are not passed on.
        raise ValueError(
            f"{_CORRUPT}: its bytes are not a readable .npy header "
            f"({type(error).__name__})"
        ) from None
    if dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(
            f"{_CORRUPT}: it declares the dtype {dtype}, and PyPhi writes and "
            "loads only boolean, integer, floating-point, and complex arrays"
        )
    if any(size < 0 for size in shape):
        raise ValueError(f"{_CORRUPT}: its header declares the shape {shape}")
    declared = math.prod(shape) * dtype.itemsize
    available = len(data) - data_offset
    if declared != available:
        raise ValueError(
            f"{_CORRUPT}: its header declares shape {shape} and dtype {dtype} "
            f"({declared} bytes), but {available} bytes of data follow"
        )
    order = "F" if fortran_order else "C"
    return (
        np.frombuffer(data, dtype=dtype, offset=data_offset)
        .reshape(shape, order=order)
        .copy(order=order)
    )
