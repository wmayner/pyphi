"""Writing of files so that an incomplete file is never seen under the final name."""

import os
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any
from typing import BinaryIO
from uuid import uuid4


def write_atomic(
    path: Path,
    write: Callable[[BinaryIO], Any],
    *,
    next_path: Callable[[], Path] | None = None,
) -> Path:
    """Write a file so that other processes see either all of it or nothing.

    The contents are first written to a temporary file in the same folder.

    Parameters
    ----------
    path : pathlib.Path
        Where to write the file.
    write : callable
        A function that writes the contents to the binary file that it is given.
    next_path : callable, optional
        A function that returns another path to try if there already is a file.
        Two processes that try the same path at once then get different ones.
        On a file system without hard links, the file is empty for a moment in
        this case. Without it, an existing file is replaced.

    Returns
    -------
    pathlib.Path
        The path of the file.

    Raises
    ------
    OSError
        If the file cannot be written, or if ``path`` is something other than a
        file.
    """
    mode = None
    if next_path is None:
        if path.is_symlink():
            path = path.resolve()
        try:
            existing = path.stat()
        except FileNotFoundError:
            pass
        else:
            if not stat.S_ISREG(existing.st_mode):
                raise OSError(f"cannot replace a non-regular file: {path}")
            mode = existing.st_mode & 0o777

    temporary = path.with_name(f".pyphi-{uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(temporary, flags, 0o666 if mode is None else 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
        if next_path is None:
            if mode is not None:
                temporary.chmod(mode)
            return temporary.replace(path)
        while True:
            try:
                _publish(temporary, path)
            except FileExistsError:
                path = next_path()
            else:
                return path
    finally:
        temporary.unlink(missing_ok=True)


def write_text(path: Path, text: str) -> Path:
    """Write a text file in one step. See :func:`write_atomic`."""
    return write_atomic(path, lambda stream: stream.write(text.encode()))


def _publish(temporary: Path, path: Path) -> None:
    """Give a complete file its final name.

    Raises
    ------
    FileExistsError
        If there already is a file with that name.
    """
    try:
        path.hardlink_to(temporary)
    except FileExistsError:
        raise
    except OSError:
        # Some file systems have no hard links. An empty file reserves the name
        # until the complete one takes its place.
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL))
        temporary.replace(path)
