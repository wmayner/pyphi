# pyright: strict
# parallel/backends/progress.py
"""The progress bar of parallel computations."""

from __future__ import annotations

from pyphi._progress import tqdm


class LocalProgressBar:
    """A progress bar for a terminal or a notebook.

    It can be used in a ``with`` statement, which closes it at the end.

    Parameters
    ----------
    total : int, optional
        The number of items, if it is known.
    desc : str, optional
        A label.
    mininterval : float, optional
        The shortest time between two updates of the display, in seconds.
    """

    def __init__(
        self,
        total: int | None = None,
        desc: str = "",
        *,
        mininterval: float = 0.1,
    ):
        """Show the bar."""
        self._bar: tqdm | None = tqdm(total=total, desc=desc, mininterval=mininterval)
        self._closed = False

    def update(self, n: int = 1) -> None:
        """Add ``n`` to the number of finished items."""
        if not self._closed and self._bar is not None:
            self._bar.update(n)

    def close(self) -> None:
        """Close the bar. Calling it again does nothing."""
        if self._closed:
            return
        self._closed = True
        if self._bar is not None:
            self._bar.close()

    def __enter__(self) -> LocalProgressBar:
        """Return the bar."""
        return self

    def __exit__(self, *args: object) -> None:
        """Close the bar."""
        self.close()
