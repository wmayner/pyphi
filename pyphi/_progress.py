# pyright: strict
"""The progress bar that PyPhi uses."""

import warnings
from typing import Any

from tqdm import TqdmWarning

with warnings.catch_warnings():
    # This chooses between the bar for notebooks and the one for terminals. In a notebook
    # it warns that the choice is experimental, or that ipywidgets is missing. Neither
    # matters here. `tqdm.auto` makes the same choice, but takes longer to import.
    warnings.simplefilter("ignore", TqdmWarning)
    from tqdm.autonotebook import tqdm as _tqdm

#: Seconds of work before a bar is drawn. A computation that finishes sooner
#: prints nothing.
DELAY: float = 1.0


class tqdm(_tqdm):  # pyright: ignore[reportMissingTypeArgument]
    """A progress bar that appears only if the work takes more than ``DELAY`` seconds."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("delay", DELAY)
        super().__init__(*args, **kwargs)  # pyright: ignore[reportUnknownMemberType]
