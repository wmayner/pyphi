"""Run one task of a campaign.

:func:`run_task` reads a task file, runs it and writes its output. The local,
HTCondor and Slurm backends use it. :func:`execute_task_in_memory` runs a task
that is already loaded and returns its output. The Dask backend uses that one.
"""

from __future__ import annotations

import importlib.metadata
import math
import os
import threading
import time
import traceback as _traceback
from collections.abc import Mapping
from numbers import Real
from pathlib import Path
from typing import Any

from pyphi import numerics
from pyphi import resolve_ties
from pyphi.cache import cache_utils
from pyphi.campaign.integrity import active_config_digest
from pyphi.campaign.integrity import combine_digests
from pyphi.campaign.integrity import compute_arg
from pyphi.campaign.integrity import execution_overrides
from pyphi.campaign.integrity import load_artifact
from pyphi.campaign.integrity import parse_memory
from pyphi.campaign.integrity import resolve_callable_ref
from pyphi.campaign.integrity import verify_staged_inputs
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import CESShardTask
from pyphi.campaign.models import MapSharedPayload
from pyphi.campaign.models import MapTask
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PartitionStrideShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.campaign.models import RunnerCandidate
from pyphi.campaign.models import SIAShardTask
from pyphi.campaign.models import StrideSummary
from pyphi.campaign.models import SweepTask
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import substrate_filename
from pyphi.conf import config
from pyphi.cost import shard_cache_budget_bytes
from pyphi.formalism.iit4 import _partition_scores as scores
from pyphi.models.explanation import sia_runner_up_key
from pyphi.sweeps import _run_cell
from pyphi.sweeps import _Skipped

__all__ = [
    "execute_task_in_memory",
    "partition_stride_entries",
    "run_task",
    "sia_stride_entries",
]


def _task_labels(task: Any) -> set[str | int]:
    if isinstance(task, SweepTask):
        return {cell[0] for cell in task.cells}
    if isinstance(task, (CESShardTask, SIAShardTask)):
        return {task.substrate_label}
    return set()


def _granted_memory_bytes() -> int:
    """Return the memory that the scheduler granted (``PYPHI_SHARD_MEMORY``), or 0."""
    value = os.environ.get("PYPHI_SHARD_MEMORY", "").strip()
    if not value:
        return 0
    try:
        return parse_memory(value)
    except ValueError:
        return 0


def _shard_config(task: Any) -> dict[str, Any]:
    overrides = execution_overrides(task.config_overrides, task.formalism)
    spec = getattr(task, "spec", None)
    requested = _granted_memory_bytes() or (spec.memory_bytes if spec is not None else 0)
    allowance = min(
        (limit for limit in (cache_utils._cgroup_memory_limit(), requested) if limit),
        default=0,
    )
    if allowance and overrides.get("memory_ceiling_bytes") is None:
        overrides["memory_ceiling_bytes"] = shard_cache_budget_bytes(allowance)
    return overrides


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
        return {
            "payload_kind": "whole_sia" if task.mode == "whole" else "sia_stride",
            **({"stride": list(task.stride)} if task.stride is not None else {}),
        }
    return {"payload_kind": task.kind}


def _prefix_contenders(
    indexed_candidates: list[tuple[int, Any]], primary: str
) -> list[tuple[int, Any]]:
    """Return the candidates that could be minimal wherever the search stops."""
    if not indexed_candidates or primary == "NONE":
        return list(indexed_candidates)
    key = resolve_ties.phi_object_tie_resolution_strategies[primary]
    best = key(indexed_candidates[0][1])
    kept: list[tuple[int, Any]] = []
    for idx, candidate in indexed_candidates:
        value = key(candidate)
        best = min(best, value)
        if value == best or (
            isinstance(value, Real)
            and isinstance(best, Real)
            and (
                numerics.eq(float(value), float(best))
                or math.isclose(
                    float(value), float(best), rel_tol=scores.GUARD, abs_tol=scores.GUARD
                )
            )
        ):
            kept.append((idx, candidate))
    return kept


def _top_two_min_scores(
    indexed_candidates: list[tuple[int, Any]],
) -> tuple[tuple[tuple[int, float], ...], bool]:
    """Return up to two ``(index, normalized_phi)`` pairs with the smallest values."""
    if not indexed_candidates:
        return (), True
    scored: list[tuple[float, int]] = []
    for idx, cand in indexed_candidates:
        if cand.normalized_phi is None:
            return (), False
        scored.append((float(cand.normalized_phi), idx))
    # O(P) single pass keeping the two smallest scores.
    first: tuple[float, int] | None = None
    second: tuple[float, int] | None = None
    for pair in scored:
        if first is None or pair < first:
            second = first
            first = pair
        elif second is None or pair < second:
            second = pair
    result = [(first[1], first[0])] if first is not None else []
    if second is not None:
        result.append((second[1], second[0]))
    return tuple(result), True


def _bounded_runner_candidates(
    indexed_candidates: list[tuple[int, Any]], strategy: Any
) -> tuple[RunnerCandidate, ...]:
    """Keep every candidate that could be the runner-up of the whole search."""
    if not indexed_candidates:
        return ()
    from pyphi.formalism.iit4 import _system_dp

    key, _ = sia_runner_up_key(strategy)
    tolerance = scores.GUARD
    valued = [(float(key(cand)), idx, cand) for idx, cand in indexed_candidates]
    least = min(v for v, _, _ in valued)
    clear = least + 4.0 * tolerance * (1.0 + abs(least))
    above = [v for v, _, _ in valued if v > clear]
    bound = _system_dp.runner_up_ceiling(min(above), tolerance) if above else math.inf

    # Equal positive binary64 scores can conceal unequal losses. The
    # collector can compare them using the original system and state.

    return tuple(
        RunnerCandidate(
            index=idx,
            phi=float(cand.phi),
            normalized_phi=float(cand.normalized_phi),
            partition=cand.partition,
        )
        for val, idx, cand in valued
        if val <= bound
    )


def _build_stride_summary(
    winner: Any,
    peers: Any,
    stride: tuple[int, int],
    partition_count: int,
    partition_indices: Mapping[Any, int],
    eval_indices: list[int],
    candidates: list[Any],
    strategy: Any,
    *,
    scheme: str,
    pin_key: str | None = None,
    pair_key: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None = None,
    system_level: bool = False,
) -> StrideSummary:
    """Summarize one task's share of a search, keeping every possible winner."""
    ties = (winner, *(peer for peer in peers if peer is not winner))
    tie_indices = tuple(partition_indices[tie.partition] for tie in ties)
    shortcircuit = bool(config.formalism.iit.shortcircuit_sia)
    components = (strategy,) if isinstance(strategy, str) else strategy
    primary = next((k for k in components if k != "NONE"), "NONE")

    indexed = list(zip(eval_indices, candidates, strict=True))
    if shortcircuit:
        selectable = _prefix_contenders(indexed, primary)
    else:
        kept_objs = set(map(id, resolve_ties.resolve(candidates, primary, min)))
        selectable = [(idx, c) for idx, c in indexed if id(c) in kept_objs]

    if indexed and config.formalism.iit.version != "IIT_3_0":
        # Retain all competitors whose normalized or primary scores may overlap
        # the minimum, including an apparent tie lost to rounding.
        # numerics: exact — screen for replay, preserving all possible winners.
        floor = min(float(c.normalized_phi) for _, c in indexed)
        # numerics: exact — pad the lower bound for roundoff.
        ceiling = floor + scores.GUARD * max(1, abs(floor))
        seen = {idx for idx, _ in selectable}
        selectable.extend(
            (i, c)
            for i, c in indexed
            # numerics: exact — retain all candidates in the padded interval.
            if i not in seen and c.normalized_phi <= ceiling
        )
        if primary != "NONE":
            pkey = resolve_ties.phi_object_tie_resolution_strategies[primary]
            pvals = [pkey(c) for _, c in indexed]
            pmin = min(pvals)
            if isinstance(pmin, Real):
                pfloor = float(pmin)
                pceil = pfloor + scores.GUARD * max(1.0, abs(pfloor))
                seen = {idx for idx, _ in selectable}
                selectable.extend(
                    (i, c)
                    for (i, c), pv in zip(indexed, pvals, strict=True)
                    if i not in seen and isinstance(pv, Real) and float(pv) <= pceil
                )

    tie_ids = {id(tie) for tie in ties}
    extra_candidates = tuple(
        (idx, cand) for idx, cand in selectable if id(cand) not in tie_ids
    )
    min_scores, all_scores_present = _top_two_min_scores(indexed)

    stop_index: int | None = None
    if shortcircuit:
        for idx, cand in indexed:
            if not cand:
                stop_index = idx
                break

    runner_candidates: tuple[RunnerCandidate, ...] = ()
    if system_level and len(candidates) == partition_count:
        runner_candidates = _bounded_runner_candidates(indexed, strategy)

    return StrideSummary(
        stride=stride,
        partition_count=partition_count,
        evaluated_count=len(candidates),
        tie_indices=tie_indices,
        extra_candidates=extra_candidates,
        min_scores=min_scores,
        all_scores_present=all_scores_present,
        stop_index=stop_index,
        runner_candidates=runner_candidates,
        scheme=scheme,
        pin_key=pin_key,
        pair_key=pair_key,
    )


def _mechanism_state_pins(
    system: Any, direction: Any, mechanism: Any, purview: Any
) -> tuple[Any, ...]:
    """Return the purview states for which the active formalism searches partitions."""
    from pyphi.formalism.base import FORMALISM_REGISTRY

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    if not getattr(formalism, "has_state_pins", False):
        return ()
    from pyphi.formalism.iit4 import mechanism_state_pins

    return tuple(mechanism_state_pins(system, direction, mechanism, purview))


def partition_stride_entries(
    system: Any,
    direction: Any,
    mechanism: tuple[int, ...],
    purview: tuple[int, ...],
    parts: list[Any],
    indices: list[int],
    scheme: str,
    stride: tuple[int, int] = (0, 1),
) -> list[CellOutput]:
    """Evaluate some of the partitions of one mechanism and purview.

    Parameters
    ----------
    system : System
        The system.
    direction : Direction
        Cause or effect.
    mechanism, purview : tuple of int
        The unit indices.
    parts : list
        The partitions to evaluate.
    indices : list of int
        Their positions among all the partitions.
    scheme : str
        The name of the mechanism partition scheme.
    stride : tuple of (int, int), optional
        ``(i, k)`` if these are every *k*-th partition starting from *i*. The
        default, ``(0, 1)``, stands for all of them.

    Returns
    -------
    list of CellOutput
        One outcome for each specified state that is searched.
    """
    from pyphi.formalism.queries import evaluate_mechanism_partition_stride_summary

    pins = _mechanism_state_pins(system, direction, mechanism, purview)
    entries: list[CellOutput] = []
    for pin in pins or (None,):
        pin_ria, summary = evaluate_mechanism_partition_stride_summary(
            system,
            direction,
            mechanism,
            purview,
            parts,
            indices,
            scheme=scheme,
            stride=stride,
            state=pin,
        )
        entries.append(
            CellOutput(status="ok", result=pin_ria, traceback=None, summary=summary)
        )
    return entries


def sia_stride_entries(
    system: Any,
    parts: list[Any],
    indices: list[int],
    scheme: str,
    stride: tuple[int, int] = (0, 1),
    *,
    whole: bool = False,
) -> list[CellOutput]:
    """Evaluate all or some of the partitions of a system.

    Parameters
    ----------
    system : System
        The system.
    parts : list
        The partitions to evaluate. Ignored if ``whole`` is True.
    indices : list of int
        Their positions among all the partitions.
    scheme : str
        The name of the system partition scheme.
    stride : tuple of (int, int), optional
        ``(i, k)`` if these are every *k*-th partition starting from *i*. The
        default, ``(0, 1)``, stands for all of them.
    whole : bool, optional
        If True, compute the system irreducibility analysis as usual, with
        whatever method the configuration selects. Default False.

    Returns
    -------
    list of CellOutput
        One outcome for each pair of specified states that is searched, or a
        single one for the whole analysis.
    """
    from pyphi.formalism.base import FORMALISM_REGISTRY

    formalism = FORMALISM_REGISTRY[config.formalism.iit.version]
    if not whole and not parts:
        return [
            CellOutput(
                status="skipped",
                summary=StrideSummary(
                    stride=stride,
                    partition_count=0,
                    evaluated_count=0,
                    scheme=scheme,
                ),
            )
        ]
    if whole or not getattr(formalism, "has_state_pins", False):
        sia = system.sia()
        if getattr(sia, "reasons", None):
            summary = StrideSummary(
                stride=(0, 1),
                partition_count=0,
                evaluated_count=0,
                scheme=scheme,
                short_circuit=True,
                whole_sia=True,
            )
        else:
            ties = getattr(sia, "ties", None) or (sia,)
            winner_idx = next((i for i, t in enumerate(ties) if t is sia), 0)
            summary = StrideSummary(
                stride=(0, 1),
                partition_count=len(ties),
                evaluated_count=len(ties),
                tie_indices=tuple(range(len(ties))),
                scheme=scheme,
                whole_sia=True,
                winner_tie_index=winner_idx,
            )
        return [CellOutput(status="ok", result=sia, traceback=None, summary=summary)]

    from pyphi.formalism.iit4 import sia_stride_search

    kind, payload = sia_stride_search(
        system,
        parts,
        stride_summary_spec={
            "indices": indices,
            "stride": stride,
            "partition_count": len(parts),
            "scheme": scheme,
        },
    )
    if kind == "short_circuit":
        return [
            CellOutput(
                status="ok",
                result=payload,
                traceback=None,
                summary=StrideSummary(
                    stride=stride,
                    partition_count=len(parts),
                    evaluated_count=0,
                    scheme=scheme,
                    short_circuit=True,
                ),
            )
        ]

    entries: list[CellOutput] = []
    for _key, pair_sia, summary in payload:
        entries.append(
            CellOutput(status="ok", result=pair_sia, traceback=None, summary=summary)
        )
    return entries


def _run_sweep_task(
    task: SweepTask, substrates: Mapping[str | int, Any]
) -> tuple[list[CellOutput], bool]:
    compute = (
        compute_arg(task.compute)
        if task.compute is not None
        else resolve_callable_ref(task.compute_ref or "")
    )
    entries: list[CellOutput] = []
    failed = False
    for label, formalism, subset, state in task.cells:
        overrides = execution_overrides(task.config_overrides, formalism)
        try:
            with config.override(**overrides):
                result = _run_cell(
                    (label, subset, state),
                    substrates=dict(substrates),
                    compute=compute,
                    skip=task.skip_uncomputable,
                    scope=task.scope,
                    congruent=task.congruent,
                )
            if isinstance(result, _Skipped):
                entries.append(CellOutput(status="skipped"))
            else:
                entries.append(CellOutput(status="ok", result=result))
        except Exception:
            entries.append(CellOutput(status="error", traceback=_traceback.format_exc()))
            failed = True
    return entries, failed


def _run_map_task(
    task: MapTask, shared: Mapping[str, Any] | None = None
) -> tuple[list[CellOutput], bool]:
    fn = resolve_callable_ref(task.fn_ref)
    shared_kwargs = dict(shared) if shared else {}
    overrides = execution_overrides(task.config_overrides, None)
    entries: list[CellOutput] = []
    failed = False
    with config.override(**overrides):
        for item in task.items:
            try:
                result = fn(item, **shared_kwargs)
                entries.append(CellOutput(status="ok", result=result))
            except Exception:
                entries.append(
                    CellOutput(status="error", traceback=_traceback.format_exc())
                )
                failed = True
    return entries, failed


def _run_ces_shard(
    task: CESShardTask, substrates: Mapping[str | int, Any]
) -> tuple[list[CellOutput], bool]:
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
            if isinstance(spec, MechanismsShardSpec):
                for mechanism in spec.mechanisms:
                    cause_axis = task.scope.purview_axis(Direction.CAUSE, mechanism)
                    cause_purviews = cause_axis.potential_purviews(
                        system, Direction.CAUSE, mechanism
                    )
                    effect_axis = task.scope.purview_axis(Direction.EFFECT, mechanism)
                    effect_purviews = effect_axis.potential_purviews(
                        system, Direction.EFFECT, mechanism
                    )
                    result = _distinction(
                        system,
                        mechanism,
                        cause_purviews=cause_purviews,
                        effect_purviews=effect_purviews,
                    )
                    entries.append(CellOutput(status="ok", result=result))
            elif isinstance(spec, PurviewRangeShardSpec):
                direction = Direction[spec.direction]
                for purview in spec.purviews:
                    ria = find_mip(system, direction, spec.mechanism, purview)
                    entries.append(CellOutput(status="ok", result=ria))
            elif isinstance(spec, PartitionStrideShardSpec):
                direction = Direction[spec.direction]
                i, k = spec.stride
                parts, indices = _shards.enumerate_partition_stride(
                    spec.mechanism, spec.purview, system.unit_labels, i, k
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
                        stride=(i, k),
                    )
                )
            else:
                raise ValueError(f"unknown shard spec {type(spec).__name__!r}")
        except Exception:
            entries.append(CellOutput(status="error", traceback=_traceback.format_exc()))
            failed = True
    return entries, failed


def _run_sia_shard(
    task: SIAShardTask, substrates: Mapping[str | int, Any]
) -> tuple[list[CellOutput], bool]:
    from pyphi.campaign import shards as _shards
    from pyphi.system import System

    with config.override(**_shard_config(task)):
        try:
            system = System.from_indices(
                substrates[task.substrate_label], task.state, subset=task.subset
            )
            scheme = config.formalism.iit.system_partition_scheme
            if task.mode == "whole" or task.stride is None:
                entries = sia_stride_entries(
                    system, [], [], scheme, stride=(0, 1), whole=True
                )
                return entries, False
            i, k = task.stride
            parts, indices = _shards.enumerate_system_partition_stride(
                system, scheme, i, k
            )
            return (
                sia_stride_entries(system, parts, indices, scheme, stride=(i, k)),
                False,
            )
        except Exception:
            return [CellOutput(status="error", traceback=_traceback.format_exc())], True


def execute_task_in_memory(
    task: Any,
    *,
    substrates: Mapping[str | int, Any] = (),  # type: ignore[assignment]
    shared: Mapping[str, Any] | None = None,
    task_digest: str | None = None,
) -> tuple[CampaignTaskOutput, bool]:
    """Run a task that is already loaded and return its output.

    Parameters
    ----------
    task : SweepTask, MapTask, CESShardTask, or SIAShardTask
        The task.
    substrates : mapping, optional
        The substrates that it uses, by label.
    shared : mapping, optional
        For a map, the keyword arguments that every call shares.
    task_digest : str, optional
        The checksum of the task and its inputs, to be saved with the output.

    Returns
    -------
    tuple of (CampaignTaskOutput, bool)
        The output, and whether any part of it failed. Errors in the computation
        are recorded in the output, not raised.
    """
    # Cache counters are process-wide and cannot be attributed to overlapping
    # tasks in a thread pool. Report them only for the main execution thread.
    threaded = threading.current_thread() is not threading.main_thread()
    clock = time.thread_time if threaded else time.process_time
    wall, cpu = time.perf_counter(), clock()
    before = None if threaded else _cache_totals()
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
        computed_digests: dict[str, str] = {}
        for formalism in formalisms:
            exec_cfg = execution_overrides(task.config_overrides, formalism)
            with config.override(**exec_cfg):
                computed_digests[formalism or "ambient"] = active_config_digest()
        cfg_digests = computed_digests

        if isinstance(task, CESShardTask):
            entries, failed = _run_ces_shard(task, substrates)
        elif isinstance(task, SIAShardTask):
            entries, failed = _run_sia_shard(task, substrates)
        elif isinstance(task, MapTask):
            entries, failed = _run_map_task(task, shared)
        elif isinstance(task, SweepTask):
            entries, failed = _run_sweep_task(task, substrates)
        else:
            raise TypeError(f"unsupported campaign task type {type(task).__name__}")
    except Exception:
        failed = True
        err = CellOutput(status="error", traceback=_traceback.format_exc())
        if isinstance(task, SweepTask):
            entries = [err] * len(task.cells)
        elif isinstance(task, MapTask):
            entries = [err] * len(task.items)
        else:
            entries = [err]

    cache_delta: tuple[int | None, ...] = (None, None, None)
    if before is not None:
        cache_delta = tuple(a - b for a, b in zip(_cache_totals(), before, strict=True))
    output = CampaignTaskOutput(
        task_id=task.task_id,
        pyphi_version=importlib.metadata.version("pyphi"),
        entries=tuple(entries),
        metrics={
            "task_digest": task_digest,
            "config_digests": cfg_digests,
            "wall_s": time.perf_counter() - wall,
            "cpu_s": clock() - cpu,
            "cache_hits": cache_delta[0],
            "cache_misses": cache_delta[1],
            "cache_evictions": cache_delta[2],
            **_spec_metrics(task),
        },
    )
    return output, failed


def run_task(
    task_path: Any,
    substrates_dir: Any = "substrates",
    outputs_dir: Any = ".",
    *,
    shared_path: Any | None = None,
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
        The directory to write the output to, as ``task-<number>.json.gz``.
    shared_path : str or os.PathLike, optional
        For a map, the file with the keyword arguments that every call shares.
        By default, ``shared.msgpack.gz`` in the current directory if it exists,
        and otherwise in the campaign directory.

    Returns
    -------
    int
        0 if everything in the task succeeded or was skipped, and 1 if there was
        an error. The error is saved in the output.
    """
    task_path = Path(task_path)
    substrates_dir = Path(substrates_dir)
    task, task_hash = load_artifact(task_path)

    input_digests: dict[str, str] = {}
    substrates: dict[str | int, Any] = {}
    shared: dict[str, Any] | None = None
    task_digest: str | None = None
    setup_error: str | None = None

    try:
        if staged := os.environ.get("PYPHI_STAGED_INPUTS"):
            verify_staged_inputs(task_path.parent.parent, staged)
        for label in sorted(_task_labels(task), key=str):
            sub_path = substrates_dir / substrate_filename(label)
            substrates[label], input_digests[str(label)] = load_artifact(sub_path)
        if isinstance(task, MapTask) and task.has_shared:
            candidate_shared = (
                Path(shared_path)
                if shared_path is not None
                else (
                    Path(SHARED_FILENAME)
                    if Path(SHARED_FILENAME).is_file()
                    else task_path.parent.parent / SHARED_FILENAME
                )
            )
            loaded_shared, input_digests["shared"] = load_artifact(candidate_shared)
            shared = (
                loaded_shared.kwargs
                if isinstance(loaded_shared, MapSharedPayload)
                else dict(loaded_shared)
            )
        task_digest = combine_digests(task_hash, input_digests)
    except Exception:
        setup_error = _traceback.format_exc()

    if setup_error is not None:
        err = CellOutput(status="error", traceback=setup_error)
        if isinstance(task, SweepTask):
            entries = (err,) * len(task.cells)
        elif isinstance(task, MapTask):
            entries = (err,) * len(task.items)
        else:
            entries = (err,)
        output = CampaignTaskOutput(
            task_id=task.task_id,
            pyphi_version=importlib.metadata.version("pyphi"),
            entries=entries,
            metrics={
                "task_digest": task_digest,
                "config_digests": None,
                "wall_s": 0.0,
                "cpu_s": 0.0,
                "cache_hits": 0,
                "cache_misses": 0,
                "cache_evictions": 0,
                **_spec_metrics(task),
            },
        )
        checkpoint_output(output, Path(outputs_dir))
        return 1

    output, _failed = execute_task_in_memory(
        task,
        substrates=substrates,
        shared=shared,
        task_digest=task_digest,
    )
    return 0 if checkpoint_output(output, Path(outputs_dir)) else 1
