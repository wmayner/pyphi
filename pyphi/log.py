# pyright: strict
# log.py
"""Display of PyPhi's log messages.

PyPhi uses Python's :mod:`logging`, with the logger ``"pyphi"``. Its messages
are not shown unless the program sets up logging, for which
:func:`enable_logging` is a shortcut.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from tqdm import tqdm

_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s %(processName)s: %(message)s"
_HANDLER_NAME = "pyphi.enable_logging"


class TqdmHandler(logging.StreamHandler[Any]):
    """A :mod:`logging` handler that does not break progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        """Print one message."""
        try:
            msg = self.format(record)
            tqdm.write(msg, file=self.stream, end=self.terminator)
            self.flush()
        except Exception:  # pylint: disable=broad-except
            self.handleError(record)


def enable_logging(level: str = "INFO", file: str | Path | None = None) -> None:
    """Show PyPhi's log messages, or write them to a file.

    Call the function again to change the level or the file. The handlers of the
    root logger no longer receive PyPhi's messages, but other handlers of the
    logger ``"pyphi"`` do. A program that sets up logging itself does not need
    this function.

    Parameters
    ----------
    level : str, optional
        The least severe messages to include: ``"DEBUG"``, ``"INFO"`` (default),
        ``"WARNING"``, ``"ERROR"``, or ``"CRITICAL"``.
    file : str or Path, optional
        A file to add the messages to. By default, they are printed to standard
        error, without breaking progress bars.

    Raises
    ------
    ValueError
        If there is no such level.
    """
    handler: logging.Handler = (
        TqdmHandler() if file is None else logging.FileHandler(str(file))
    )
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.setLevel(level)
    logger = logging.getLogger("pyphi")
    for installed in list(logger.handlers):
        if installed.name == _HANDLER_NAME:
            logger.removeHandler(installed)
            installed.close()
    handler.name = _HANDLER_NAME
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
