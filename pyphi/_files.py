"""Publish completed result files in a single filesystem operation."""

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
    """Write beside the destination, then publish the closed file.

    A caller-selected checkpoint replaces its predecessor. For a series of
    experiment outputs, supply ``next_path`` to choose another name if one is
    already taken. A hard link publishes the complete file only if that name
    is free, even if several processes chose the same name at once.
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
                path.hardlink_to(temporary)
            except FileExistsError:
                path = next_path()
            else:
                return path
    finally:
        temporary.unlink(missing_ok=True)
