# pyright: strict
# parallel/backends/progress.py
"""Progress tracking for parallel computation."""

from __future__ import annotations

from pyphi._progress import tqdm


class LocalProgressBar:
    """Simple progress bar wrapper around tqdm.

    Provides a consistent interface for progress tracking that works
    in both terminal and Jupyter notebook environments.
    """

    def __init__(
        self,
        total: int | None = None,
        desc: str = "",
        *,
        mininterval: float = 0.1,
    ):
        """Initialize the progress bar.

        Parameters
        ----------
        total : int or None
            Total number of items to process, or ``None`` when unknown.
        desc : str
            Description shown as a label on the progress bar.
        mininterval : float, optional
            Minimum display update interval in seconds (default ``0.1``).
        """
        self._bar: tqdm | None = tqdm(total=total, desc=desc, mininterval=mininterval)
        self._closed = False

    def update(self, n: int = 1) -> None:
        """Advance the bar by ``n`` items.

        Parameters
        ----------
        n : int
            Number of items completed since the last update.
        """
        if not self._closed and self._bar is not None:
            self._bar.update(n)

    def close(self) -> None:
        """Close the progress bar."""
        if self._closed:
            return
        self._closed = True
        if self._bar is not None:
            self._bar.close()

    def __enter__(self) -> LocalProgressBar:
        """Context manager entry."""
        return self

    def __exit__(self, *args: object) -> None:
        """Context manager exit."""
        self.close()
