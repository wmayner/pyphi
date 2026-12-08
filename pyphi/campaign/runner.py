"""Execute one campaign task file and write its output document.

The runner is a fixed entry point (``python -m pyphi.campaign run``) that
behaves identically inside the campaign's container, in a local shell, and
under test: it loads the task, loads the substrates it references, installs
the shipped configuration beneath the task's formalism preset, runs the
task's items in order, and atomically writes one output document holding a
per-item outcome. The process exit code is nonzero when any item errored,
so scheduler logs reflect failures, but the output document is written in
every case.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import tempfile
import time
import traceback as _traceback
from contextlib import contextmanager
from contextlib import nullcontext
from numbers import Real
from pathlib import Path
from typing import Any
from typing import BinaryIO

from pyphi import numerics
from pyphi import resolve_ties
from pyphi import serialize
from pyphi.cache import cache_utils
from pyphi.campaign import CampaignTaskOutput
from pyphi.campaign import CellOutput
from pyphi.campaign import _active_config_digest
from pyphi.campaign import _compute_arg
from pyphi.campaign import _execution_digest
from pyphi.campaign import _execution_overrides
from pyphi.campaign import _file_digest
from pyphi.campaign import _parse_memory
from pyphi.campaign import _resolve_compute_ref
from pyphi.conf import config
from pyphi.cost import shard_cache_budget_bytes
from pyphi.parallel import _sequential_map_observer
from pyphi.sweeps import _run_cell
from pyphi.sweeps import _Skipped

__all__ = ["run_task"]


def _task_labels(task: Any) -> set:
    if hasattr(task, "cells"):
        return {cell[0] for cell in task.cells}
    return {task.substrate_label}


def _load_substrates(task: Any, substrates_dir: Path) -> dict:
    return {
        label: serialize.load(substrates_dir / f"substrate-{label}.msgpack.gz")
        for label in _task_labels(task)
    }


def _write_output(output: CampaignTaskOutput, outputs_dir: Path) -> None:
    with tempfile.TemporaryDirectory(dir=outputs_dir, prefix=".write-") as staging:
        tmp = Path(staging) / f"task-{output.task_id:04d}.json.gz"
        serialize.save(output, tmp)
        _promote_output(tmp, output, outputs_dir)


def _lock_output(lock: BinaryIO) -> None:
    if sys.platform == "win32":
        import msvcrt

        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)


def _promote_output(staged: Path, output: CampaignTaskOutput, outputs_dir: Path) -> None:
    """Publish a complete result and retain every replaced or failed attempt."""
    final = outputs_dir / f"task-{output.task_id:04d}.json.gz"
    # Lock only promotion. Readers see either the old file or its replacement.
    with final.with_suffix(".lock").open("ab") as lock:
        _lock_output(lock)
        if not staged.exists():
            return  # Another collector has already promoted this transfer.
        if final.exists():
            number = 1
            while (
                attempt := final.with_name(
                    f"task-{output.task_id:04d}.attempt-{number}.json.gz"
                )
            ).exists():
                number += 1
            if not _successful(output):
                try:
                    previous = serialize.load(final)
                except (OSError, ValueError, EOFError):
                    previous = None
                if _successful(previous):
                    staged.replace(attempt)
                    return
            os.link(final, attempt)
        staged.replace(final)


def _successful(output: Any) -> bool:
    return (
        isinstance(output, CampaignTaskOutput)
        and bool(output.entries)
        and all(entry.status in ("ok", "skipped") for entry in output.entries)
    )


def _run_sweep_task(task: Any, substrates: dict) -> tuple[list[CellOutput], bool]:
    compute = (
        _compute_arg(task.compute)
        if task.compute is not None
        else _resolve_compute_ref(task.compute_ref)
    )
    entries: list[CellOutput] = []
    failed = False
    for label, formalism, subset, state in task.cells:
        overrides = _execution_overrides(task.config_overrides, formalism)
        try:
            with config.override(**overrides):
                result = _run_cell(
                    (label, subset, state),
                    substrates=substrates,
                    compute=compute,
                    skip=task.skip_uncomputable,
                )
            if isinstance(result, _Skipped):
                entries.append(CellOutput(status="skipped", result=None, traceback=None))
            else:
                entries.append(CellOutput(status="ok", result=result, traceback=None))
        except Exception:
            entries.append(
                CellOutput(
                    status="error", result=None, traceback=_traceback.format_exc()
                )
            )
            failed = True
    return entries, failed


def _shard_config(task: Any) -> dict[str, Any]:
    overrides = _execution_overrides(task.config_overrides, task.formalism)
    # The request bounds this job even when its cgroup covers a shared slice.
    spec = getattr(task, "spec", None)
    requested = _granted_memory_bytes() or (spec.memory_bytes if spec is not None else 0)
    allowance = min(
        (limit for limit in (cache_utils._cgroup_memory_limit(), requested) if limit),
        default=0,
    )
    if allowance and overrides.get("memory_ceiling_bytes") is None:
        overrides["memory_ceiling_bytes"] = shard_cache_budget_bytes(allowance)
    return overrides


def _granted_memory_bytes() -> int:
    """The allocation the scheduler granted this job, or 0 if it said nothing.

    The submit file exports its ``request_memory`` as ``PYPHI_SHARD_MEMORY``.
    This is what the scheduler was asked for rather than what the kernel
    enforces. It replaces the planned request and is bounded by the cgroup
    limit when both are available.
    """
    value = os.environ.get("PYPHI_SHARD_MEMORY", "").strip()
    if not value:
        return 0
    try:
        return _parse_memory(value)
    except ValueError:
        return 0


def _cache_totals() -> tuple[int, int, int]:
    """Summed (hits, misses, evictions) over this process's caches."""
    from pyphi.cache import registry

    infos = registry.info().values()
    return (
        sum(i.hits for i in infos),
        sum(i.misses for i in infos),
        sum(i.evictions for i in infos),
    )


def _spec_metrics(task: Any) -> dict[str, Any]:
    """The planned cost a shard task was packed against, if it is one."""
    spec = getattr(task, "spec", None)
    if spec is None:
        stride = getattr(task, "stride", None)
        return {"stride": list(stride)} if stride is not None else {}
    return {
        "payload_kind": spec.payload_kind,
        "units": spec.units,
        "memory_bytes": spec.memory_bytes,
        "n_mechanisms": len(spec.mechanisms) if spec.mechanisms else 1,
    }


@contextmanager
def _observe_partitions(description: str):
    """Capture partition evaluations before the formalism reduces them."""
    sweeps: list[list[Any]] = []

    def observe(desc: str | None, results: list[Any]) -> None:
        if desc == description:
            sweeps.append(results)

    token = _sequential_map_observer.set(observe)
    try:
        yield sweeps
    finally:
        _sequential_map_observer.reset(token)


def _prefix_contenders(candidates: list[Any], primary: str):
    """Yield candidates that can tie the primary minimum in a search prefix."""
    if not candidates or primary == "NONE":
        yield from candidates
        return
    key = resolve_ties.phi_object_tie_resolution_strategies[primary]
    best = key(candidates[0])
    for candidate in candidates:
        value = key(candidate)
        best = min(best, value)
        # Numeric keys may mix integer and float values across strides.
        if value == best or (
            isinstance(value, Real)
            and isinstance(best, Real)
            and numerics.eq(float(value), float(best))
        ):
            yield candidate


def _stride_record(
    winner: Any,
    peers: Any,
    partition_indices: dict,
    candidates: list[Any],
    strategy: Any,
    *,
    system_level: bool = False,
) -> dict:
    """Keep selectable candidates and exact scores for the global sweep."""
    ties = (winner, *(peer for peer in peers if peer is not winner))
    tie_indices = [partition_indices[tie.partition] for tie in ties]
    shortcircuit = config.formalism.iit.shortcircuit_sia
    components = (strategy,) if isinstance(strategy, str) else strategy
    primary = next((key for key in components if key != "NONE"), "NONE")
    # A different stride can stop the global sweep before this stride's
    # minimum. With a complete sweep, only first-tier peers can advance.
    selectable = (
        _prefix_contenders(candidates, primary)
        if shortcircuit
        else resolve_ties.resolve(candidates, primary, min)
    )
    tie_ids = {id(tie) for tie in ties}
    encoded = [
        [partition_indices[candidate.partition], json.loads(serialize.dumps(candidate))]
        for candidate in selectable
        if id(candidate) not in tie_ids
    ]
    scores = [
        [
            partition_indices[candidate.partition],
            None
            if candidate.normalized_phi is None
            else float(candidate.normalized_phi),
        ]
        for candidate in candidates
    ]
    record = {
        "tie_indices": tie_indices,
        "partition_count": len(partition_indices),
        "candidates": encoded,
        "scores": scores,
    }
    if shortcircuit:
        first_zero = next((c for c in candidates if not c), None)
        if first_zero is not None:
            record["stop_index"] = partition_indices[first_zero.partition]
    if system_level and len(candidates) == len(partition_indices):
        record["runner_candidates"] = [
            [
                partition_indices[candidate.partition],
                float(candidate.phi),
                float(candidate.normalized_phi),
                json.loads(serialize.dumps(candidate.partition)),
            ]
            for candidate in candidates
        ]
    return record


def _mechanism_state_pins(
    system: Any, direction: Any, mechanism: Any, purview: Any
) -> tuple:
    """Specified-state pins of the mechanism MIP search under the active
    formalism; empty for formalisms whose MIP is a plain minimum."""
    from pyphi.formalism.base import FORMALISM_REGISTRY

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    if not getattr(formalism, "has_state_pins", False):
        return ()
    from pyphi.formalism.iit4 import mechanism_state_pins

    return tuple(mechanism_state_pins(system, direction, mechanism, purview))


def partition_stride_entries(
    system: Any,
    direction: Any,
    mechanism: Any,
    purview: Any,
    parts: list,
    indices: list[int],
    scheme: str,
) -> list[CellOutput]:
    """Build one partition-stride cell's payloads, one entry per pin.

    φ per specified-state pin is a minimum over partitions; pin selection
    is a maximum over pins. The stride must therefore report every pin's
    local minimum — not only the pins that win locally — so the merge can
    take the cross-stride minimum per pin before selecting. The pin
    enumeration is partition-independent, so every stride reports the
    same pin set. Pin-less formalisms (e.g. IIT 3.0) report the single
    plain minimum over the stride's partitions.
    """
    from pyphi.campaign import merge as _merge
    from pyphi.formalism.queries import find_mip

    pins = _mechanism_state_pins(system, direction, mechanism, purview)
    partition_indices = dict(zip(parts, indices, strict=True))
    reordered = indices != sorted(indices)
    entries = []
    for pin in pins or (None,):
        # Bottleneck ordering evaluates the full local slice so merge can
        # replay the early exit in the original partition enumeration.
        evaluation = (
            config.override(shortcircuit_sia=False)
            if reordered and config.formalism.iit.shortcircuit_sia
            else nullcontext()
        )
        with (
            evaluation,
            _observe_partitions("Evaluating mechanism partitions") as sweeps,
        ):
            pin_ria = find_mip(
                system, direction, mechanism, purview, partitions=parts, state=pin
            )
        candidates = sweeps[0] if sweeps else []
        if reordered:
            candidates.sort(key=lambda c: partition_indices[c.partition])
        record = (
            _stride_record(
                pin_ria,
                pin_ria.partition_ties,
                partition_indices,
                candidates,
                config.formalism.iit.mip_tie_resolution,
            )
            if sweeps and pin_ria.partition in partition_indices
            else {
                "tie_indices": [],
                "partition_count": 0,
                "candidates": [],
                "scores": [],
            }
        )
        entries.append(
            CellOutput(
                status="ok",
                result=pin_ria,
                traceback=None,
                aux={
                    "pin_key": _merge._pin_key(pin_ria),
                    "pin_winner_index": next(iter(record["tie_indices"]), None),
                    "scheme": scheme,
                    **record,
                },
            )
        )
    return entries


def _run_ces_shard(task: Any, substrates: dict) -> tuple[list[CellOutput], bool]:
    from pyphi.campaign import shards as _shards
    from pyphi.direction import Direction
    from pyphi.formalism.queries import distinction as _distinction
    from pyphi.formalism.queries import find_mip
    from pyphi.system import System

    entries: list[CellOutput] = []
    failed = False
    spec = task.spec
    with config.override(**_shard_config(task)):
        try:
            system = System.from_indices(
                substrates[task.substrate_label], task.state, subset=task.subset
            )
            scheme = config.formalism.iit.mechanism_partition_scheme
            if spec.payload_kind == "mechanisms":
                for mechanism in spec.mechanisms:
                    cause_axis = task.scope.purview_axis(Direction.CAUSE, mechanism)
                    cause_purviews = list(
                        cause_axis.select(
                            system.potential_purviews(
                                Direction.CAUSE,
                                mechanism,
                                max_order=cause_axis.order_bound(),
                            )
                        )
                    )
                    effect_axis = task.scope.purview_axis(Direction.EFFECT, mechanism)
                    effect_purviews = list(
                        effect_axis.select(
                            system.potential_purviews(
                                Direction.EFFECT,
                                mechanism,
                                max_order=effect_axis.order_bound(),
                            )
                        )
                    )
                    result = _distinction(
                        system,
                        mechanism,
                        cause_purviews=cause_purviews,
                        effect_purviews=effect_purviews,
                    )
                    entries.append(
                        CellOutput(status="ok", result=result, traceback=None)
                    )
            elif spec.payload_kind == "purview_range":
                direction = Direction[spec.direction]
                for purview in spec.purviews:
                    ria = find_mip(system, direction, spec.mechanism, purview)
                    entries.append(CellOutput(status="ok", result=ria, traceback=None))
            elif spec.payload_kind == "partition_stride":
                direction = Direction[spec.direction]
                i, k = spec.stride
                parts, indices = _shards.enumerate_partition_stride(
                    spec.mechanism, spec.purview, system.node_labels, i, k
                )
                if task.ordering == "bottleneck_first":
                    parts, indices = _shards.bottleneck_order(
                        parts, indices, system.cm, direction
                    )
                entries.extend(
                    partition_stride_entries(
                        system,
                        direction,
                        spec.mechanism,
                        spec.purview,
                        parts,
                        indices,
                        scheme,
                    )
                )
            else:
                raise ValueError(f"unknown payload kind {spec.payload_kind!r}")
        except Exception:
            entries.append(
                CellOutput(
                    status="error", result=None, traceback=_traceback.format_exc()
                )
            )
            failed = True
    return entries, failed


def sia_stride_entries(
    system: Any, parts: list, indices: list[int], scheme: str
) -> list[CellOutput]:
    """Build one SIA stride's cell payloads.

    φ_s per (cause, effect) specified-state pair is a minimum over
    partitions; pair selection is a cascade over pairs. When pairs tie,
    the stride must report every pair's local minimum — not the winner of
    a stride-local cascade — so the merge can take the cross-stride
    minimum per pair before running the cascade globally. Per-pair
    minima are taken without the intrinsic-information requirement (MIP
    selection compares normalized φ without it); the merge applies the
    requirement once the global MIP per pair is chosen. Pin-less formalisms
    (IIT 3.0) are planned as one stride covering every partition and report
    the whole-system SIA.
    """
    from pyphi.formalism.base import FORMALISM_REGISTRY

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    if not getattr(formalism, "has_state_pins", False) or not parts:
        sia = system.sia()
        if getattr(sia, "reasons", None):
            aux = {"short_circuit": True, "scheme": scheme}
        else:
            # The only stride: the tie set is already in enumeration order.
            ties = getattr(sia, "ties", None) or (sia,)
            aux = {
                "tie_indices": list(range(len(ties))),
                "winner_tie_index": next(i for i, tie in enumerate(ties) if tie is sia),
                "scheme": scheme,
            }
        return [CellOutput(status="ok", result=sia, traceback=None, aux=aux)]
    from pyphi.formalism.iit4 import sia_stride_search

    with _observe_partitions("Evaluating partitions") as sweeps:
        kind, payload = sia_stride_search(system, parts)
    if kind == "short_circuit":
        return [
            CellOutput(
                status="ok",
                result=payload,
                traceback=None,
                aux={"short_circuit": True, "scheme": scheme},
            )
        ]
    entries: list[CellOutput] = []
    partition_indices = dict(zip(parts, indices, strict=True))
    for (key, pair_sia), candidates in zip(payload, sweeps, strict=True):
        ties = getattr(pair_sia, "ties", None) or (pair_sia,)
        entries.append(
            CellOutput(
                status="ok",
                result=pair_sia,
                traceback=None,
                aux={
                    "pair_key": list(key),
                    **_stride_record(
                        pair_sia,
                        ties,
                        partition_indices,
                        candidates,
                        config.formalism.iit.sia_tie_resolution,
                        system_level=True,
                    ),
                    "scheme": scheme,
                },
            )
        )
    return entries


def _run_sia_shard(task: Any, substrates: dict) -> tuple[list[CellOutput], bool]:
    from pyphi.campaign import shards as _shards
    from pyphi.system import System

    with config.override(**_shard_config(task)):
        try:
            system = System.from_indices(
                substrates[task.substrate_label], task.state, subset=task.subset
            )
            scheme = config.formalism.iit.system_partition_scheme
            i, k = task.stride
            parts, indices = _shards.enumerate_system_partition_stride(
                system, scheme, i, k
            )
            return sia_stride_entries(system, parts, indices, scheme), False
        except Exception:
            return (
                [
                    CellOutput(
                        status="error",
                        result=None,
                        traceback=_traceback.format_exc(),
                    )
                ],
                True,
            )


def run_task(
    task_path: Any,
    substrates_dir: Any = "substrates",
    outputs_dir: Any = ".",
) -> int:
    """Run one task file; return 0 if every item is ok or skipped, else 1.

    Parameters
    ----------
    task_path : str or os.PathLike
        Path to a serialized campaign task of any kind.
    substrates_dir : str or os.PathLike, optional
        Directory holding the campaign's serialized substrates.
    outputs_dir : str or os.PathLike, optional
        Directory to write ``task-<id>.json.gz`` into (atomically). An output
        already at that path is kept under an ``attempt-<n>`` name. The
        exception is an existing output whose items are all ok or skipped when
        the new output's are not: it stays in place, and the new output takes
        the ``attempt-<n>`` name.
    """
    task_path, substrates_dir = Path(task_path), Path(substrates_dir)
    task = serialize.load(task_path)
    kind = task.kind
    wall, cpu = time.perf_counter(), time.process_time()
    before = _cache_totals()
    formalisms = (
        (cell[1] for cell in task.cells) if kind == "sweep_cells" else (task.formalism,)
    )
    config_digests = {}
    task_digest = None
    try:
        for formalism in dict.fromkeys(formalisms):
            with config.override(
                **_execution_overrides(task.config_overrides, formalism)
            ):
                config_digests[formalism or "ambient"] = _active_config_digest()
        task_digest = _execution_digest(
            task_path,
            {
                str(label): _file_digest(
                    substrates_dir / f"substrate-{label}.msgpack.gz"
                )
                for label in _task_labels(task)
            },
        )
        substrates = _load_substrates(task, substrates_dir)
        if kind == "ces_shard":
            entries, failed = _run_ces_shard(task, substrates)
        elif kind == "sia_shard":
            entries, failed = _run_sia_shard(task, substrates)
        else:
            entries, failed = _run_sweep_task(task, substrates)
    except Exception:
        failed = True
        entries = [
            CellOutput(status="error", result=None, traceback=_traceback.format_exc())
        ]
        if kind == "sweep_cells":
            entries *= len(task.cells)
    after = _cache_totals()
    output = CampaignTaskOutput(
        task_id=task.task_id,
        pyphi_version=importlib.metadata.version("pyphi"),
        entries=tuple(entries),
        metrics={
            "task_digest": task_digest,
            "config_digests": config_digests,
            "wall_s": time.perf_counter() - wall,
            "cpu_s": time.process_time() - cpu,
            "cache_hits": after[0] - before[0],
            "cache_misses": after[1] - before[1],
            "cache_evictions": after[2] - before[2],
            **_spec_metrics(task),
        },
    )
    _write_output(output, Path(outputs_dir))
    return 1 if failed else 0
