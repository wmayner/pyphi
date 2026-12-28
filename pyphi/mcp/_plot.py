# pyright: strict
"""The ``plot`` tool of the server, and the temporary folder for its files."""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

import psutil
from mcp.server.fastmcp import Image

from pyphi._optional import plt

from ._state import get_result
from ._state import get_substrate

#: For each kind of plot of a result, the types that it draws and the call that makes
#: one.
_SOURCES = {
    "ces": (
        ("Analysis", "CauseEffectStructure"),
        "analyze with compute='full' or compute='ces'",
    ),
    "repertoires": (("Analysis",), "analyze with compute='full'"),
    "sweep": (("SweepResult",), "collect_campaign"),
    "diff": (("ResultDiff",), "diff_results"),
}

#: The name of a plot folder is this prefix, the process ID of its server and a random
#: suffix.
_PREFIX = "pyphi-mcp-"

#: A folder that a server has left behind is removed after this many seconds.
_KEPT_SECONDS = 24 * 60 * 60

#: The plot folder of this process, once there is one.
_folder: Path | None = None

#: Held while a figure is drawn. Matplotlib can't draw in several threads at a time.
_drawing = threading.Lock()


def _remove_abandoned(root: Path) -> None:
    """Remove the plot folders of servers that were killed, if they are a day old."""
    for path in root.glob(f"{_PREFIX}*"):
        server = path.name.removeprefix(_PREFIX).split("-")[0]
        # Another server may be removing the same folder.
        with suppress(OSError):
            old = time.time() - path.lstat().st_mtime > _KEPT_SECONDS
            if old and server.isdecimal() and not psutil.pid_exists(int(server)):
                shutil.rmtree(path, ignore_errors=True)


def plot_folder() -> Path:
    """Return the folder in which this server saves its plots, and make it if needed.

    Only the current user can read it. It is removed when the server ends. A server that
    is killed leaves its folder behind, for a later server to remove.
    """
    global _folder  # noqa: PLW0603
    if _folder is None or not _folder.is_dir():
        root = Path(tempfile.gettempdir())
        _remove_abandoned(root)
        _folder = Path(tempfile.mkdtemp(prefix=f"{_PREFIX}{os.getpid()}-", dir=root))
        atexit.register(shutil.rmtree, _folder, ignore_errors=True)
    return _folder


def _save(figure: Any, kind: str) -> Any:
    """Save a figure to a file, and return what the ``plot`` tool returns."""
    path = plot_folder() / f"{kind}-{uuid.uuid4().hex[:8]}"
    if hasattr(figure, "write_html"):
        path = path.with_suffix(".html")
        figure.write_html(str(path), include_plotlyjs="directory")
        return (
            f"This plot is an interactive page. Open it in a browser:\n{path}\n"
            "The file is temporary: it is removed when the PyPhi server exits. It "
            "loads plotly.min.js from the same folder, so to keep the plot, copy both "
            "files."
        )
    path = path.with_suffix(".png")
    try:
        figure.savefig(path, dpi=120, bbox_inches="tight")
    finally:
        plt.close(figure)
    return [
        f"Plot written to {path} (a temporary file, removed when the PyPhi server "
        "exits).",
        Image(path),
    ]


def plot(
    target: str,
    kind: str = "ces",
    view: str = "lattice",
    max_relations: int | None = None,
) -> Any:
    """Draw a result or a substrate, and save the figure to a temporary file.

    This needs the ``visualize`` extra (``pip install "pyphi[visualize]"``) in the
    server's environment.

    Parameters
    ----------
    target : str
        The handle of a result, or of a substrate for ``"connectivity"`` and ``"tpm"``.
    kind : str
        What to draw:

        - ``"ces"``, the default: a cause-effect structure, from ``analyze`` with
          ``compute="full"`` or ``"ces"``.
        - ``"repertoires"``: the cause and effect probabilities of a system with and
          without its minimum partition, from ``analyze`` with ``compute="full"`` under
          IIT 4.0.
        - ``"sweep"``: the φ values of a sweep, from ``collect_campaign``.
        - ``"diff"``: the differences between two results, from ``diff_results``.
        - ``"connectivity"``: the units of a substrate and the connections between them.
        - ``"tpm"``: the probability of going from each state to each other state, for a
          substrate with at most 4,096 states (12 binary units).
    view : str
        For ``"ces"`` only. ``"lattice"``, the default, shows which distinctions include
        which others. ``"hypergraph"`` shows causes, effects and relations in three
        dimensions. ``"scatter"`` puts distinctions with similar mechanisms and purviews
        near each other. ``"matrix"`` shows how strongly each pair of distinctions is
        related. ``"spectrum"`` shows how the φ of the relations is distributed over the
        number of distinctions that they join.
    max_relations : int, optional
        For the ``"hypergraph"`` view only: the largest number of relations to draw,
        starting with the highest φ. By default, 1000, or all of them if the result lists
        its relations (``relation_computation="CONCRETE"``).

    Returns
    -------
    str or list
        A message with the path of the file. ``"ces"``, ``"sweep"`` and ``"diff"`` are
        interactive HTML pages to open in a browser. They load ``plotly.min.js`` from the
        same folder, so copy both files to keep one. The others are PNG images, which are
        also returned for display. The folder is removed when the server exits.
    """
    from pyphi import visualize

    if kind != "ces" and (view != "lattice" or max_relations is not None):
        raise ValueError("view and max_relations apply only to kind='ces'.")
    if kind in _SOURCES:
        subject = get_result(target)
        types, source = _SOURCES[kind]
        if not any(base.__name__ in types for base in type(subject).__mro__):
            raise ValueError(
                f"kind={kind!r} draws a result of {source}, but {target} is a "
                f"{type(subject).__name__}."
            )
    elif kind in ("connectivity", "tpm"):
        subject = get_substrate(target)
    else:
        kinds = ", ".join([*_SOURCES, "connectivity", "tpm"])
        raise ValueError(f"Unknown plot kind {kind!r}; use one of: {kinds}.")

    with _drawing:
        if kind == "ces":
            figure = visualize.plot_ces(subject, view=view, max_relations=max_relations)
        elif kind == "sweep":
            figure = visualize.plot_sweep(subject)
        elif kind == "diff":
            figure = visualize.plot_diff(subject)
        else:
            # This draws to files. The server has no display.
            plt.switch_backend("Agg")
            if kind == "repertoires":
                figure, _ = subject.system.plot(sia=subject)
            elif kind == "connectivity":
                figure, _ = visualize.plot_system(subject)
            else:
                figure, _ = visualize.plot_tpm(subject)
        return _save(figure, kind)
