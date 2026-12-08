# pyright: strict
"""Exact, compact serialization of numpy arrays as ``.npy`` bytes.

The ``.npy`` format records dtype, shape, byte order, and Fortran/C order, so an
array round-trips bit-identically and loads correctly across platforms. Stored in
a ``bytes`` schema field, msgspec emits it as base64 in JSON and as raw bytes in
msgpack. Only numeric arrays are written and read; an array of Python objects
is refused in both directions, so a serialized file can never execute code on
load.
"""

import io
import math

import numpy as np

# The ``.npy`` versions ``numpy.save`` writes for the numeric arrays PyPhi
# stores, mapped to the function that reads each version's header.
_HEADER_READERS = {
    (1, 0): np.lib.format.read_array_header_1_0,
    (2, 0): np.lib.format.read_array_header_2_0,
}

# Boolean, signed and unsigned integer, floating-point, and complex.
_NUMERIC_KINDS = frozenset("biufc")

_CORRUPT = "a saved array is corrupt"


def array_to_bytes(arr: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, arr, allow_pickle=False)
    return buffer.getvalue()


def bytes_to_array(data: bytes) -> np.ndarray:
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
    buffer = io.BytesIO(data)
    try:
        version = np.lib.format.read_magic(buffer)
        read_header = _HEADER_READERS.get(version)
        if read_header is None:
            raise ValueError(f"unsupported .npy version {version}")
        shape, _fortran_order, dtype = read_header(buffer)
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
    available = len(data) - buffer.tell()
    if declared != available:
        raise ValueError(
            f"{_CORRUPT}: its header declares shape {shape} and dtype {dtype} "
            f"({declared} bytes), but {available} bytes of data follow"
        )
    buffer.seek(0)
    return np.lib.format.read_array(buffer, allow_pickle=False)
