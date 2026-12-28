# pyright: strict
"""The ``plot`` tool of the server, and the temporary folder for its files."""

from __future__ import annotations

import atexit
import math
import os
import re
import shutil
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pyphi
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.diff import ResultDiff

from ._state import get_result
from ._state import get_substrate
from ._summaries import TPM_PLOT_MAX_STATES

# The visualizations PyPhi provides, and what each one needs.
PLOT_KINDS: dict[str, str] = {
    "ces": "the cause-effect structure (Φ-structure) — needs a result_ref",
    "repertoires": "the cause and effect repertoires — needs a result_ref",
    "sweep": "a collected campaign sweep — needs a result_ref from collect_campaign",
    "diff": "a diff between two results — needs a result_ref from diff_results",
    "connectivity": "the substrate's causal connectivity graph — needs a handle",
    "tpm": "the state-by-state transition probability matrix — needs a handle",
}

# The views plot_ces offers; pinned in tests against pyphi.visualize._VIEWS so
# the server does not need to import pyphi.visualize at startup.
CES_VIEWS: tuple[str, ...] = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")

#: Plot folders are named with this prefix, the server's process id, and a
#: random suffix.
PLOT_DIRECTORY_PREFIX = "pyphi-mcp-"

#: How long after its last plot a folder left by a server that no longer runs
#: is removed by the next server to plot, in seconds.
STALE_PLOT_SECONDS = 24 * 60 * 60


def check_tpm_plot_size(substrate: Any) -> None:
    """Raise an error if the state-by-state TPM of a substrate is too large to draw."""
    sizes = tuple(int(k) for k in substrate.factored_tpm.alphabet_sizes)
    num_states = math.prod(sizes)
    if num_states > TPM_PLOT_MAX_STATES:
        raise ValueError(
            f"The state-by-state TPM of this {len(sizes)}-unit substrate has "
            f"{num_states:,} states and {num_states**2:,} cells, more than "
            f"the {TPM_PLOT_MAX_STATES:,} states plot(kind='tpm') draws; an "
            "image that large is not readable, and the matrix may not fit in "
            "memory. Use describe_substrate for the connectivity, or build "
            "the matrix for a smaller substrate."
        )


def state_by_state(substrate: Any) -> Any:
    """Return the state-by-state transition probability matrix of a substrate.

    Each row is a current state and each column a next state, both in little-endian
    order. An entry is the product, over the units, of the probability of the unit's next
    state given the current state. Units can have any number of states. This needs the
    ``visualize`` extra.

    Raises
    ------
    ValueError
        If the substrate has more than ``TPM_PLOT_MAX_STATES`` states.
    """
    from pyphi.visualize.connectivity import state_by_state as _build_sbs

    check_tpm_plot_size(substrate)
    return _build_sbs(substrate, max_states=TPM_PLOT_MAX_STATES)


def require_agg_pyplot() -> Any:
    """Import Matplotlib so that it draws to files and needs no display."""
    import matplotlib

    from pyphi.visualize._deps import require_matplotlib

    matplotlib.use("Agg", force=True)
    return require_matplotlib()


def plot_repertoires(result: pyphi.Analysis, target: str) -> Any:
    """Plot the repertoires of a system with and without its minimum partition.

    They are computed with the settings that were used for the analysis, because the
    minimum partition was found with those, and not with the current settings.

    Raises
    ------
    ValueError
        If the analysis is for IIT 3.0, which has no such repertoires.
    """
    if result.formalism == "IIT_3_0":
        raise ValueError(
            "kind='repertoires' compares the forward repertoires of IIT "
            "4.0 with and without the minimum information partition. "
            f"{target} was computed under {result.formalism}, which has no such "
            "comparison, so there is nothing to draw. Run analyze under "
            "an IIT 4.0 formalism (leave formalism unset) to plot repertoires."
        )
    return result.system.plot(sia=result)[0]


def process_is_running(pid: int) -> bool:
    """Return whether a process with this ID exists.

    This is always False on systems other than POSIX, where there is no safe way to ask.
    """
    if os.name != "posix":
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def remove_stale_plot_directories(root: Path, now: float | None = None) -> list[Path]:
    """Remove the plot folders of servers that are no longer running.

    A server removes its folder when it exits, but not if it is killed. A folder is
    removed here if it has the name of a plot folder, belongs to the current user, was
    last changed more than a day ago, and is that of a process that no longer exists.
    Symbolic links are not followed.

    Returns
    -------
    list of Path
        The folders that were removed.
    """
    now = time.time() if now is None else now
    name = re.compile(rf"{re.escape(PLOT_DIRECTORY_PREFIX)}([0-9]+)-.+")
    removed: list[Path] = []
    for path in root.glob(f"{PLOT_DIRECTORY_PREFIX}*"):
        match = name.fullmatch(path.name)
        if match is None or path.is_symlink() or not path.is_dir():
            continue
        try:
            info = path.stat()
        except OSError:
            continue
        getuid = getattr(os, "getuid", None)
        if getuid is not None and info.st_uid != getuid():
            continue
        if now - info.st_mtime < STALE_PLOT_SECONDS:
            continue
        if process_is_running(int(match[1])):
            continue
        shutil.rmtree(path, ignore_errors=True)
        removed.append(path)
    return removed


def remove_plot_directory(path: Path, owner: int) -> None:
    """Remove a plot folder, if this is the process that created it.

    Worker processes that were forked from the server also run this when they exit, and
    must not remove the server's folder.
    """
    if os.getpid() == owner:
        shutil.rmtree(path, ignore_errors=True)


def plot_directory(
    directories: dict[int, Path],
    *,
    cleanup_stale: Callable[[Path], Any] = remove_stale_plot_directories,
    register_exit: Callable[..., Any] = atexit.register,
    on_exit: Callable[[Path, int], None] = remove_plot_directory,
) -> Path:
    """Return the folder in which this server process saves its plots.

    It is created when it is first needed, in the system's temporary directory, and only
    the current user can read it. It is removed when the process exits. Creating it also
    removes the folders of servers that are no longer running (see
    :func:`remove_stale_plot_directories`).
    """
    pid = os.getpid()
    path = directories.get(pid)
    if path is None or not path.is_dir():
        root = Path(tempfile.gettempdir())
        if path is None:
            cleanup_stale(root)
        path = Path(tempfile.mkdtemp(prefix=f"{PLOT_DIRECTORY_PREFIX}{pid}-", dir=root))
        register_exit(on_exit, path, pid)
        directories[pid] = path
    return path


def render_figure(
    fig: Any,
    kind: str,
    out_dir: Path,
    plt: Any = None,
) -> Any:
    """Save a figure to a file and return the reply of the ``plot`` tool.

    A Plotly figure is saved as an interactive HTML page, and the reply is its path. A
    Matplotlib figure is saved as a PNG image and closed, and the reply has its path and
    the image itself.
    """
    from mcp.server.fastmcp import Image

    stem = f"{kind}-{uuid.uuid4().hex[:8]}"

    if hasattr(fig, "write_html"):  # plotly: interactive, HTML only
        html_path = out_dir / f"{stem}.html"
        fig.write_html(str(html_path), include_plotlyjs="directory")
        detail = (
            "you rotate, zoom, and hover over its distinctions and relations"
            if kind == "ces"
            else "you can zoom, pan, and hover over its values"
        )
        return (
            f"The {kind} plot is interactive — {detail} — so it cannot be "
            "shown inline. "
            f"Open this file in a browser to explore it:\n{html_path}\n"
            "The file is temporary: it is removed when the PyPhi server "
            "exits. It loads plotly.min.js from the same folder, so to keep "
            "the plot, copy both files."
        )

    # matplotlib: a static PNG, previewed inline; always close fig on exit.
    png_path = out_dir / f"{stem}.png"
    try:
        fig.savefig(str(png_path), dpi=120, bbox_inches="tight")
        data = png_path.read_bytes()
    finally:
        if plt is not None:
            plt.close(fig)
    return [
        f"Plot written to {png_path} (a temporary file, removed when the "
        "PyPhi server exits).",
        Image(data=data, format="png"),
    ]


def render_plot(
    target: str,
    kind: str,
    view: str,
    max_relations: int | None,
    *,
    get_plot_dir: Callable[[], Path],
    require_pyplot: Callable[[], Any] = require_agg_pyplot,
) -> Any:
    """Check the arguments of the ``plot`` tool, draw the figure and return the reply."""
    from pyphi.exceptions import MissingOptionalDependenciesError

    if kind != "ces" and (view != "lattice" or max_relations is not None):
        raise ValueError("view and max_relations apply only to kind='ces'.")

    if kind not in PLOT_KINDS:
        kinds = ", ".join(PLOT_KINDS)
        raise ValueError(f"Unknown plot kind {kind!r}; use one of: {kinds}.")

    if kind == "ces" and view not in CES_VIEWS:
        views = ", ".join(CES_VIEWS)
        raise ValueError(f"Unknown view {view!r}; use one of: {views}.")

    try:
        from pyphi import visualize

        plt: Any = None
        if kind == "ces":
            result = get_result(target)
            ces = getattr(result, "ces", result)
            if not isinstance(ces, CauseEffectStructure):
                raise ValueError(
                    f"kind='ces' needs a cause-effect structure, but {target} is a "
                    f"{type(result).__name__}; rerun analyze with compute='full' "
                    "or compute='ces'."
                )
            fig = visualize.plot_ces(ces, view=view, max_relations=max_relations)
        elif kind == "sweep":
            from pyphi.sweeps import SweepResult

            result = get_result(target)
            if not isinstance(result, SweepResult):
                raise ValueError(
                    f"kind='sweep' needs a SweepResult, but {target} is a "
                    f"{type(result).__name__}; collect a multi-cell campaign first."
                )
            fig = visualize.plot_sweep(result)
        elif kind == "diff":
            result = get_result(target)
            if not isinstance(result, ResultDiff):
                raise ValueError(
                    f"kind='diff' needs a ResultDiff, but {target} is a "
                    f"{type(result).__name__}; run diff_results first."
                )
            fig = visualize.plot_diff(result)
        elif kind == "repertoires":
            result = get_result(target)
            if not isinstance(result, pyphi.Analysis):
                raise ValueError(
                    f"kind='repertoires' needs a full analysis, but {target} is a "
                    f"{type(result).__name__}; rerun analyze with compute='full'."
                )
            if result.formalism == "IIT_3_0":
                # Fail before importing or touching Matplotlib's backend.
                plot_repertoires(result, target)
            plt = require_pyplot()
            fig = plot_repertoires(result, target)
        elif kind == "connectivity":
            substrate = get_substrate(target)
            plt = require_pyplot()
            canvas = plt.figure()
            try:
                fig, _ = visualize.plot_graph(substrate.to_networkx(), ax=canvas.gca())
            except BaseException:
                plt.close(canvas)
                raise
        elif kind == "tpm":
            substrate = get_substrate(target)
            check_tpm_plot_size(substrate)
            plt = require_pyplot()
            fig = visualize.plot_tpm(substrate, max_states=TPM_PLOT_MAX_STATES)[0]
        else:  # pragma: no cover — checked above
            raise AssertionError(f"unhandled plot kind {kind!r}")
    except (ImportError, MissingOptionalDependenciesError) as error:
        return (
            "Visualization requires the optional dependency. Install it with "
            f"'pip install pyphi[visualize]'. ({error})"
        )

    return render_figure(fig, kind, get_plot_dir(), plt)
