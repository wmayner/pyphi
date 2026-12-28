"""Run one task of a campaign.

:func:`run_task` reads a task file, runs it and writes its output. The local,
HTCondor and Slurm backends use it. :func:`execute_task_in_memory` runs a task
that :func:`load_task` has loaded and returns its output. The Dask backend uses
these two.
"""

from __future__ import annotations

import os
import threading
import time
import traceback as _traceback
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

from pyphi.campaign.integrity import combine_digests
from pyphi.campaign.integrity import compute_arg
from pyphi.campaign.integrity import config_digests
from pyphi.campaign.integrity import execution_overrides
from pyphi.campaign.integrity import load_artifact
from pyphi.campaign.integrity import resolve_callable_ref
from pyphi.campaign.integrity import verify_staged_inputs
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import CESShardTask
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.campaign.models import SIAShardTask
from pyphi.campaign.models import SweepTask
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import TASK_FILE_RE
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import write_output
from pyphi.conf import config
from pyphi.parallel import map_reduce
from pyphi.provenance import _pyphi_version
from pyphi.sweeps import _run_cell
from pyphi.sweeps import _Skipped

__all__ = [
    "execute_task_in_memory",
    "load_task",
    "run_task",
]


def _task_labels(task: Any) -> set[Any]:
    if isinstance(task, SweepTask):
        return {cell[0] for cell in task.cells}
    if isinstance(task, (CESShardTask, SIAShardTask)):
        return {task.substrate_label}
    return set()


def _cache_totals() -> tuple[int, int, int]:
    """Return ``(hits, misses, evictions)`` over all the caches of this process."""
    from pyphi.cache import registry

    infos = registry.info().values()
    return (
        sum(i.hits for i in infos),
        sum(i.misses for i in infos),
        sum(i.evictions for i in infos),
    )


def _spec_metrics(task: Any) -> dict[str, Any]:
    """Return the planned cost of a task, to be saved with its output."""
    if isinstance(task, CESShardTask):
        spec = task.spec
        n_mechs = len(spec.mechanisms) if isinstance(spec, MechanismsShardSpec) else 1
        return {
            "payload_kind": spec.payload_kind,
            "units": spec.units,
            "memory_bytes": spec.memory_bytes,
            "n_mechanisms": n_mechs,
        }
    if isinstance(task, SIAShardTask):
        return {"payload_kind": task.payload_kind}
    return {"payload_kind": task.kind}


def _outcome(compute: Callable[[Any], Any], part: Any) -> CellOutput:
    """Compute one part of a task. An error in it doesn't stop the others."""
    try:
        result = compute(part)
    except Exception:
        return CellOutput("error", traceback=_traceback.format_exc())
    return (
        CellOutput("skipped")
        if isinstance(result, _Skipped)
        else CellOutput("ok", result)
    )


def _outcomes(compute: Callable[[Any], Any], parts: Sequence[Any]) -> list[CellOutput]:
    """Compute each part of a task.

    If the task has several processes, they divide the parts among them. With
    fewer parts than processes, they divide the work within each part.
    """
    workers = config.infrastructure.parallel_workers
    return map_reduce(
        partial(_outcome, compute),
        parts,
        parallel=config.infrastructure.parallel,
        sequential_threshold=workers,
        # The cost of the parts can differ a lot, so the chunks are small.
        chunksize=max(1, len(parts) // (16 * workers)),
        ordered=True,
    )


def _run_sweep_task(task: SweepTask, substrates: Mapping[Any, Any]) -> list[CellOutput]:
    compute = (
        compute_arg(task.compute)
        if task.compute is not None
        else resolve_callable_ref(task.compute_ref or "")
    )

    def run_cell(cell: tuple[Any, ...]) -> Any:
        label, formalism, subset, state = cell
        with config.override(**execution_overrides(task.config_overrides, formalism)):
            return _run_cell(
                (label, subset, state),
                substrates=dict(substrates),
                compute=compute,
                skip=task.skip_uncomputable,
                scope=task.scope,
                congruent=task.congruent,
            )

    return _outcomes(run_cell, task.cells)


def _run_map_task(task: MapTask, inputs: Mapping[Any, Any]) -> list[CellOutput]:
    fn = resolve_callable_ref(task.fn_ref)
    if task.has_shared:
        fn = partial(fn, **inputs["shared"].kwargs)
    with config.override(**execution_overrides(task.config_overrides, None)):
        return _outcomes(fn, task.items)


def _run_ces_shard(
    task: CESShardTask, substrates: Mapping[Any, Any]
) -> list[CellOutput]:
    from pyphi.direction import Direction
    from pyphi.formalism import queries
    from pyphi.formalism._partition_ranges import evaluate_range
    from pyphi.system import System

    spec = task.spec
    with config.override(**execution_overrides(task.config_overrides, task.formalism)):
        system = System.from_indices(
            substrates[task.substrate_label], task.state, subset=task.subset
        )
        if isinstance(spec, MechanismsShardSpec):

            def run_mechanism(mechanism: tuple[int, ...]) -> Any:
                cause_purviews, effect_purviews = (
                    task.scope.purview_axis(direction, mechanism).potential_purviews(
                        system, direction, mechanism
                    )
                    for direction in Direction.both()
                )
                return queries.distinction(
                    system,
                    mechanism,
                    cause_purviews=cause_purviews,
                    effect_purviews=effect_purviews,
                )

            return _outcomes(run_mechanism, spec.mechanisms)
        find_mip = partial(
            queries.find_mip, system, Direction[spec.direction], spec.mechanism
        )
        if isinstance(spec, PurviewRangeShardSpec):
            return _outcomes(find_mip, spec.purviews)
        query = partial(find_mip, spec.purview)
        return _outcomes(partial(evaluate_range, query, "mechanism"), [spec.partitions])


def _run_sia_shard(
    task: SIAShardTask, substrates: Mapping[Any, Any]
) -> list[CellOutput]:
    from pyphi.formalism import queries
    from pyphi.formalism._partition_ranges import evaluate_range
    from pyphi.system import System

    with config.override(**execution_overrides(task.config_overrides, task.formalism)):
        system = System.from_indices(
            substrates[task.substrate_label], task.state, subset=task.subset
        )

        def search(partitions: tuple[int, int | None] | None) -> Any:
            if partitions is None:
                return system.sia()
            # `System.sia` could save the incomplete result in the disk cache.
            return evaluate_range(partial(queries.sia, system), "system", partitions)

        return _outcomes(search, [task.partitions])


def load_task(
    path: Path,
    substrates_dir: Path,
    shared_path: Path,
    load: Callable[[Path], tuple[Any, str]] = load_artifact,
) -> tuple[Any, dict[Any, Any], str]:
    """Load a task and its inputs.

    Parameters
    ----------
    path : Path
        The task file.
    substrates_dir : Path
        The directory with the substrates of the campaign.
    shared_path : Path
        For a map, the file with the keyword arguments that every call shares.
    load : callable, optional
        A function that takes the path of an input and returns the input with its
        checksum. By default, :func:`~pyphi.campaign.integrity.load_artifact`.

    Returns
    -------
    tuple of (task, dict, str)
        The task, its inputs and the checksum of all of them. The inputs are the
        substrates by label or, for a map, the arguments under ``"shared"``.
    """
    task, digest = load_artifact(path)
    paths: dict[Any, Path] = {
        label: substrates_dir / substrate_filename(label) for label in _task_labels(task)
    }
    if isinstance(task, MapTask) and task.has_shared:
        paths["shared"] = shared_path
    inputs: dict[Any, Any] = {}
    digests: dict[str, str] = {}
    for name, input_path in paths.items():
        inputs[name], digests[str(name)] = load(input_path)
    return task, inputs, combine_digests(digest, digests)


def execute_task_in_memory(
    task: Any, inputs: Mapping[Any, Any], digest: str, *, workers: int = 1
) -> CampaignTaskOutput:
    """Run a task that is already loaded and return its output.

    Parameters
    ----------
    task, inputs, digest
        What :func:`load_task` returned.
    workers : int, optional
        The number of processes that divide the work. Default 1.

    Returns
    -------
    CampaignTaskOutput
        The output. Errors in the computation are recorded in it, not raised.
    """
    # Threads share the caches, and other processes have caches and clocks of
    # their own, so the counts and the CPU time can be unknown.
    threaded = threading.current_thread() is not threading.main_thread()
    clock = time.thread_time if threaded else time.process_time
    wall, cpu = time.perf_counter(), clock()
    before = None if threaded or workers > 1 else _cache_totals()
    if isinstance(task, SweepTask):
        formalisms: tuple[str | None, ...] = tuple(
            dict.fromkeys(cell[1] for cell in task.cells)
        )
    elif isinstance(task, (CESShardTask, SIAShardTask)):
        formalisms = (task.formalism,)
    else:
        formalisms = (None,)

    cfg_digests: dict[str, str] | None = None
    try:
        if task.pyphi_version != _pyphi_version():
            raise RuntimeError(
                f"the campaign was prepared with PyPhi {task.pyphi_version}, but this "
                f"is PyPhi {_pyphi_version()}. Run it with the version that prepared it"
            )
        cfg_digests = config_digests(task.config_overrides, formalisms)
        with config.override(
            parallel=workers > 1,
            parallel_workers=workers,
            parallel_backend="local",
            progress_bars=False,
        ):
            if isinstance(task, CESShardTask):
                entries = _run_ces_shard(task, inputs)
            elif isinstance(task, SIAShardTask):
                entries = _run_sia_shard(task, inputs)
            elif isinstance(task, MapTask):
                entries = _run_map_task(task, inputs)
            elif isinstance(task, SweepTask):
                entries = _run_sweep_task(task, inputs)
            else:
                raise TypeError(f"unsupported task type {type(task).__name__}")
    except Exception:
        entries = [CellOutput(status="error", traceback=_traceback.format_exc())]

    cache_delta: tuple[int | None, ...] = (None, None, None)
    if before is not None:
        cache_delta = tuple(a - b for a, b in zip(_cache_totals(), before, strict=True))
    return CampaignTaskOutput(
        task_id=task.task_id,
        entries=tuple(entries),
        metrics={
            "task_digest": digest,
            "config_digests": cfg_digests,
            "wall_s": time.perf_counter() - wall,
            "cpu_s": None if workers > 1 else clock() - cpu,
            "cache_hits": cache_delta[0],
            "cache_misses": cache_delta[1],
            "cache_evictions": cache_delta[2],
            **_spec_metrics(task),
        },
    )


def run_task(
    task_path: Any,
    substrates_dir: Any = "substrates",
    outputs_dir: Any = ".",
    *,
    shared_path: Any | None = None,
    workers: int = 1,
) -> int:
    """Run one task file and write its output.

    This is what ``pyphi-campaign run`` calls on each worker.

    Parameters
    ----------
    task_path : str or os.PathLike
        The task file, from the ``tasks`` directory of a campaign.
    substrates_dir : str or os.PathLike, optional
        The directory with the campaign's substrates.
    outputs_dir : str or os.PathLike, optional
        The directory to write the output to. Every run writes a new file, named
        ``task-<number>.<random characters>.json.gz``.
    shared_path : str or os.PathLike, optional
        For a map, the file with the keyword arguments that every call shares.
        By default, ``shared.msgpack.gz`` in the campaign directory.
    workers : int, optional
        The number of processes that divide the work of the task. Default 1.

    Returns
    -------
    int
        0 if everything in the task succeeded or was skipped, and 1 if there was
        an error. The error is saved in the output.
    """
    task_path = Path(task_path)
    directory = task_path.parent.parent
    try:
        if staged := os.environ.get("PYPHI_STAGED_INPUTS"):
            verify_staged_inputs(directory, staged)
        task, inputs, digest = load_task(
            task_path,
            Path(substrates_dir),
            Path(shared_path or directory / SHARED_FILENAME),
        )
    except Exception:
        if not (name := TASK_FILE_RE.fullmatch(task_path.name)):
            raise
        error = CampaignTaskOutput.from_error(int(name[1]), _traceback.format_exc())
        write_output(error, outputs_dir)
        return 1
    output = execute_task_in_memory(task, inputs, digest, workers=workers)
    return 0 if checkpoint_output(output, Path(outputs_dir)) else 1
