# pyright: strict
"""Convert NumPy arrays to bytes and back without changing them.

The bytes are those of a ``.npy`` file, which records the type, shape and memory
order of an array, so it is the same on every platform. JSON stores them as
base64 text and MessagePack as they are.

Only numeric arrays are written or read. An array of Python objects could run
code when it is loaded, so it is refused.
"""

import functools
import io
import math
import struct
import tokenize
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
    """Return the header of a ``.npy`` file for a type, shape and memory order."""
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
    """Read the header of a ``.npy`` file with NumPy's own reader."""
    _, read_header = _HEADER_READERS[version]
    return read_header(io.BytesIO(raw_header))


def array_to_bytes(arr: np.ndarray[Any, Any]) -> bytes:
    """Convert a numeric array to the bytes of a ``.npy`` file.

    Parameters
    ----------
    arr : numpy.ndarray
        The array.

    Returns
    -------
    bytes
        The converted array, for :func:`bytes_to_array` to read.

    Raises
    ------
    ValueError
        If ``arr`` holds something other than numbers and booleans.
    """
    if arr.dtype.kind not in _NUMERIC_KINDS:
        raise ValueError(
            f"cannot save an array of dtype {arr.dtype}, only arrays of numbers "
            "and booleans; text can be saved as a list, with array.tolist()"
        )
    fortran_order = bool(arr.flags.f_contiguous and not arr.flags.c_contiguous)
    header = _npy_header(arr.dtype.str, arr.shape, fortran_order)
    return header + arr.tobytes(order="F" if fortran_order else "C")


def bytes_to_array(data: bytes) -> np.ndarray[Any, Any]:
    """Convert the bytes written by :func:`array_to_bytes` back to an array.

    Parameters
    ----------
    data : bytes
        One array in ``.npy`` format.

    Returns
    -------
    numpy.ndarray
        The array, with its original type, shape and memory order.

    Raises
    ------
    ValueError
        If ``data`` is not in ``.npy`` format, is not numeric, or is not as long
        as its header says.

    Notes
    -----
    The length is checked before any memory is reserved, so a damaged header
    can't cause a very large allocation.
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
        tokenize.TokenError,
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
