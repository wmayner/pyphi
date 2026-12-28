# pyright: strict
"""The progress bar that PyPhi uses."""

import warnings
from typing import Any

from tqdm import TqdmWarning

with warnings.catch_warnings():
    # In a notebook without ipywidgets, tqdm.auto warns and falls back to the
    # console bar; the console bar is the right choice there, so say nothing.
    warnings.simplefilter("ignore", TqdmWarning)
    from tqdm.auto import tqdm as _tqdm

#: Seconds of work before a bar is drawn. A computation that finishes sooner
#: prints nothing.
DELAY: float = 1.0


class tqdm(_tqdm):
    """A progress bar that appears only if the work takes more than ``DELAY`` seconds."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("delay", DELAY)
        super().__init__(*args, **kwargs)  # pyright: ignore[reportUnknownMemberType]
