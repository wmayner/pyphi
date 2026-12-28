"""Collect the results, errors and running times of a campaign.

These functions do the work of the methods of :class:`~pyphi.campaign.Campaign`,
which describe the results.
"""

from __future__ import annotations

import dataclasses
import json
import math
import statistics
import warnings
from collections.abc import Iterable
from collections.abc import Iterator
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from pyphi import resolve_ties
from pyphi.campaign.integrity import active_config_digest
from pyphi.campaign.integrity import combine_digests
from pyphi.campaign.integrity import compute_arg
from pyphi.campaign.integrity import execution_overrides
from pyphi.campaign.integrity import load_artifact
from pyphi.campaign.models import MISSING
from pyphi.campaign.models import CalibrationResult
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.models import CellOutput
from pyphi.campaign.models import CESGroupRecord
from pyphi.campaign.models import MechanismsShardSpec
from pyphi.campaign.models import PurviewRangeShardSpec
from pyphi.campaign.models import ScopeReport
from pyphi.campaign.models import TaskError
from pyphi.campaign.models import TaskRecord
from pyphi.campaign.plan import normalize_resolution_states
from pyphi.campaign.store import atomic_write_text
from pyphi.campaign.store import read_outputs
from pyphi.campaign.store import resolution_state_filename
from pyphi.campaign.store import substrate_filename
from pyphi.campaign.store import sync_directory
from pyphi.campaign.store import task_filename
from pyphi.conf import config
from pyphi.cost import SECONDS_PER_UNIT
from pyphi.models.explanation import NullResultReason
from pyphi.provenance import _pyphi_version
from pyphi.scope import AxisScope
from pyphi.scope import resolve_scope
from pyphi.sweeps import SweepResult
from pyphi.sweeps import _build_df
from pyphi.sweeps import _cell_key
from pyphi.sweeps import _extract_row
from pyphi.warnings import PyPhiWarning

__all__ = [
    "calibrate_metrics",
    "collect_errors",
    "collect_metrics",
    "collect_results",
    "load_scope_reports",
]

_RESOLUTION_STATE_WARN_UNITS = 12
_SIA_KINDS = ("whole_sia", "sia_range")  # the tasks that search for φₛ


def _label_formalism(cells: Any, manifest: CampaignManifest) -> list[tuple[Any, ...]]:
    """Replace None, for the active configuration, with that configuration's version."""
    version = manifest.active_version
    return [
        (label, version if formalism is None else formalism, subset, state)
        for label, formalism, subset, state in cells
    ]


def _results(
    output: CampaignTaskOutput | None, parts: Iterable[Any]
) -> Iterator[tuple[Any, CellOutput]]:
    """Yield the parts of a task that have a result, each with its outcome."""
    # A task that failed as a whole has a single error for all its parts.
    for part, outcome in zip(parts, output.entries if output else (), strict=False):
        if outcome.status != "error":
            yield part, outcome


def _load_verified_task(
    directory: Path, manifest: CampaignManifest, record: TaskRecord
) -> Any:
    """Load a task file and check that it is the one the manifest records."""
    task, digest = load_artifact(directory / "tasks" / task_filename(record.task_id))
    labels = {str(cell[0]) for cell in manifest.task_cells(record)}
    inputs = {label: manifest.substrate_digests[label] for label in labels}
    if combine_digests(digest, inputs) != record.digest:
        raise RuntimeError(f"task file digest mismatch for task {record.task_id}")
    return task


def _warn_missing_resolution_state(system: Any) -> None:
    n = len(system.unit_indices)
    if n > _RESOLUTION_STATE_WARN_UNITS:
        warnings.warn(
            f"no resolution_state was given, so collect will compute "
            f"system_intrinsic_specification over {n} units; its cost "
            f"grows ~4^n (hours beyond ~{_RESOLUTION_STATE_WARN_UNITS} "
            f"units) and may dwarf the collected computation. Pass "
            f"resolution_state (or a precomputed sia) to skip this.",
            PyPhiWarning,
            stacklevel=4,
        )


def _specification_measure() -> Any:
    from pyphi.measures.distribution import resolve_mechanism_measure

    return resolve_mechanism_measure(config.formalism.iit.specification_measure)


def _intrinsic_specification(system: Any) -> Any:
    from pyphi.formalism.iit4 import system_intrinsic_specification

    _warn_missing_resolution_state(system)
    return system_intrinsic_specification(
        system,
        specification_measure=_specification_measure(),
    )


def _diagnostic_resolution_state(system: Any) -> Any:
    """Find the specified state when neither the caller nor an SIA supplies it."""
    from pyphi.formalism.iit4 import diagnostic_system_state

    _warn_missing_resolution_state(system)
    return diagnostic_system_state(
        system,
        specification_measure=_specification_measure(),
    )


def _assemble_without_sia(system: Any, distinctions: Any, resolution_state: Any) -> Any:
    """Build a structure from a specified state. Its φₛ is NaN, for not computed."""
    not_computed: dict[str, Any] = {
        "phi": math.nan,
        "reasons": [NullResultReason.NOT_COMPUTED],
    }
    if config.formalism.iit.version == "IIT_3_0":
        from pyphi.formalism.iit3 import ces as iit3_ces
        from pyphi.models import _null_sia

        return iit3_ces(
            system, sia=_null_sia(system, **not_computed), distinctions=distinctions
        )

    from pyphi.formalism.iit4 import NullSystemIrreducibilityAnalysis
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import relations as compute_relations

    if resolution_state is None:
        resolution_state = _diagnostic_resolution_state(system)
    resolved = distinctions.resolve_congruence(resolution_state)
    return CauseEffectStructure(
        sia=NullSystemIrreducibilityAnalysis(
            system_state=resolution_state,
            current_state=system.proper_state,
            unit_indices=system.unit_indices,
            unit_labels=system.unit_labels,
            **not_computed,
        ),
        distinctions=resolved,
        relations=compute_relations(resolved),
    )


def _build_scope_report(
    group: CESGroupRecord,
    system: Any,
    result: Any,
    missing_groups: set[str],
    sia_mode: str,
    connected_computed: int,
) -> ScopeReport:
    from pyphi.formalism.iit4 import bounds
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.relations import NullRelations

    n = len(system.unit_indices)
    is_ces = isinstance(result, CauseEffectStructure)
    resolved = result.distinctions if is_ces else result
    if is_ces and not isinstance(result.relations, NullRelations):
        observed: float | None = float(result.relations.sum_phi())
        if len(resolved):
            upper_r, upper_phi = bounds._measured_bounds(resolved)
            upper_r = max(upper_r, observed)
            # numerics: exact — ceiling covers display rounding.
            upper_phi = max(upper_phi, float(result.big_phi))
        else:
            upper_r = None
            upper_phi = None
    else:
        observed = 0.0 if is_ces else None
        upper_r = None
        upper_phi = None

    # Disconnected mechanisms are proven reducible (φ = 0) by connectivity.
    pruned = max(0, group.mechanisms_admitted - group.mechanisms_connected)
    mechanisms_computed = min(group.mechanisms_admitted, pruned + connected_computed)

    # Check BOTH the campaign's mechanism mip_search AND the SIA's own mip_search
    # so overriding with an UPPER_BOUND SIA can never falsely certify a bound.
    sia_cfg = getattr(getattr(result, "sia", None), "config", None)
    sia_exact = sia_cfg is None or sia_cfg.formalism.iit.mip_search == "EXACT"
    can_bound = (
        is_ces
        and not isinstance(result.relations, NullRelations)
        and resolved.resolution_method != "greedy"
        and not missing_groups
        and sia_mode in ("shards", "whole")
        and sia_exact
        and result.config.formalism.iit.mip_search == "EXACT"
        and (result.scope is None or result.big_phi_is_lower_bound)
    )
    return ScopeReport(
        mechanisms_computed=mechanisms_computed,
        mechanisms_admitted=group.mechanisms_admitted,
        mechanisms_connected=group.mechanisms_connected,
        mechanisms_possible=2**n - 1,
        missing_groups=tuple(sorted(missing_groups)),
        sum_phi_r_lower=observed if can_bound else None,
        sum_phi_r_upper=upper_r,
        big_phi_upper=upper_phi,
        sia_mode=sia_mode,
        sum_phi_r_observed=observed,
        resolved_distinctions=len(resolved),
    )


def _load_collection_input(
    directory: Path, manifest: CampaignManifest, name: str
) -> Any:
    path = directory / name
    expected = manifest.file_digests.get(name)
    if expected is None:
        raise RuntimeError(f"missing collection input digest for {name}")
    value, _ = load_artifact(path, expected=expected)
    return value


def _best_purview(found: Sequence[Any], purviews: Sequence[tuple[int, ...]]) -> Any:
    """Return the best of the causes or effects that a mechanism's tasks found.

    Each task searched some of the purviews. The result is that of one search over all
    of them, except that the margin can differ by rounding.

    Parameters
    ----------
    found : sequence of MaximallyIrreducibleCauseOrEffect
        The results of the tasks.
    purviews : sequence of tuple[int, ...]
        All the purviews. If several still tie, the first of them is chosen.

    Returns
    -------
    MaximallyIrreducibleCauseOrEffect
        The cause or effect over the best purview.
    """
    order = {purview: index for index, purview in enumerate(purviews)}
    candidates = sorted(
        (tie for best in found for tie in best.purview_ties),
        # If φ is certain to be 0 over all purviews of a task, its result has none.
        key=lambda tie: order.get(tie.purview, len(order)),
    )
    ties = tuple(resolve_ties.purviews(candidates))
    winner = ties[0]
    margins = [winner.phi - rival.phi for rival in candidates if rival is not winner]
    if winner.purview_margin is not None:
        margins.append(winner.purview_margin)
    # numerics: exact — a reported distance, not a choice between purviews.
    margin = max(0.0, float(min(margins))) if margins else None
    return type(winner).from_analysis(winner, ties, margin)


def _merge_distinctions(
    tasks: Iterable[tuple[Any, CampaignTaskOutput | None]], system: Any, scope: Any
) -> tuple[dict[tuple[int, ...], Any], set[tuple[int, ...]]]:
    """Put the distinctions of a cell together from what its tasks computed.

    Parameters
    ----------
    tasks : iterable of (CESShardSpec, CampaignTaskOutput or None)
        What each task had to compute, and its output if it has one.
    system : System
        The candidate system.
    scope : CESScope
        The mechanisms and purviews that the campaign covers.

    Returns
    -------
    tuple of (dict, set)
        The distinctions by mechanism, with None for a reducible mechanism, and
        the mechanisms that were not completely evaluated.
    """
    from pyphi.direction import Direction
    from pyphi.formalism import _queries
    from pyphi.formalism._partition_ranges import combine_ranges
    from pyphi.models import Distinction

    computed: dict[tuple[int, ...], Any] = {}
    found: dict[tuple[tuple[int, ...], str], list[Any]] = {}
    ranges: dict[tuple[tuple[int, ...], str, tuple[int, ...]], list[Any]] = {}
    missing: set[tuple[int, ...]] = set()
    for spec, output in tasks:
        if isinstance(spec, MechanismsShardSpec):
            results = _results(output, spec.mechanisms)
            done = {mechanism: entry.result for mechanism, entry in results}
            computed.update(done)
            missing.update(set(spec.mechanisms) - set(done))
            continue
        if output is None or not output.succeeded:
            missing.add(spec.mechanism)
        elif isinstance(spec, PurviewRangeShardSpec):
            found.setdefault((spec.mechanism, spec.direction), []).extend(
                entry.result for entry in output.entries
            )
        else:
            key = spec.mechanism, spec.direction, spec.purview
            ranges.setdefault(key, []).append(output.entries[0].result)

    for (mechanism, direction, purview), outcomes in ranges.items():
        if mechanism not in missing:
            query = partial(
                _queries.find_mice, system, Direction[direction], mechanism, [purview]
            )
            best = combine_ranges(query, "mechanism", outcomes)
            found.setdefault((mechanism, direction), []).append(best)

    for mechanism in dict.fromkeys(mechanism for mechanism, _ in found):
        if mechanism in missing:
            continue
        maxima = []
        for direction in Direction.both():
            axis = scope.purview_axis(direction, mechanism)
            purviews = axis.potential_purviews(system, direction, mechanism)
            if purviews:
                maxima.append(_best_purview(found[mechanism, direction.name], purviews))
        computed[mechanism] = (
            Distinction(mechanism, *maxima) if len(maxima) == 2 else None
        )
    return computed, missing


def _wall_time(outputs: Iterable[CampaignTaskOutput | None]) -> float:
    """Return how many seconds the tasks took together."""
    return sum(
        output.metrics.get("wall_s") or 0.0
        for output in outputs
        if output is not None and output.metrics is not None
    )


def _merge_cell(
    directory: Path,
    manifest: CampaignManifest,
    group: CESGroupRecord,
    records: list[TaskRecord],
    outputs_by_id: dict[int, CampaignTaskOutput],
    system: Any,
    scope: Any,
    sia_override: Any,
    resolution_state_override: Any,
) -> tuple[Any, ScopeReport, float]:
    """Combine one cell's outputs into its structure or distinctions, with a report."""
    from pyphi.formalism import _queries
    from pyphi.formalism._partition_ranges import combine_ranges
    from pyphi.models.distinctions import UnresolvedDistinctions

    if sia_override is not None or resolution_state_override is not None:
        records = [record for record in records if record.kind not in _SIA_KINDS]
    outputs = [outputs_by_id.get(record.task_id) for record in records]
    computed, missing = _merge_distinctions(
        [
            (_load_verified_task(directory, manifest, record).spec, output)
            for record, output in zip(records, outputs, strict=True)
            if record.kind not in _SIA_KINDS
        ],
        system,
        scope,
    )
    missing_groups = {f"mechanism:{mechanism}" for mechanism in missing}

    # Effective SIA mode accounting for collect-time overrides.
    if sia_override is not None:
        effective_sia_mode = "precomputed"
    elif resolution_state_override is not None:
        effective_sia_mode = "none"
    else:
        effective_sia_mode = manifest.sia_mode

    sia = sia_override
    if sia is None and effective_sia_mode == "precomputed":
        sia = _load_collection_input(directory, manifest, "sia.json.gz")
    system._check_precomputed(sia=sia)

    resolution_state = resolution_state_override
    sia_outputs = [
        output
        for record, output in zip(records, outputs, strict=True)
        if record.kind in _SIA_KINDS
    ]
    if sia_outputs:
        found: list[Any] = [
            output.entries[0].result
            for output in sia_outputs
            if output is not None and output.succeeded
        ]
        if len(found) < len(sia_outputs):
            missing_groups.add("sia")
        elif len(found) == 1:
            sia = found[0]
        else:
            sia = combine_ranges(partial(_queries.sia, system), "system", found)

    effective_scope = scope
    if missing_groups:
        completed = tuple(sorted(computed, key=lambda m: (len(m), m)))
        effective_scope = dataclasses.replace(
            scope, mechanisms=AxisScope(explicit=completed)
        )

    distinctions = UnresolvedDistinctions(
        (d for d in computed.values() if d),
        scope=effective_scope,
        system_fingerprint=system.fingerprint,
        config=config.snapshot(),
    )

    if manifest.compute == "all_distinctions":
        result: Any = distinctions
    elif manifest.compute == "distinctions":
        from pyphi.formalism.iit4 import resolve_intrinsic_congruence
        from pyphi.models.distinctions import ResolvedDistinctions

        if config.formalism.iit.version == "IIT_3_0":
            result = ResolvedDistinctions(distinctions, scope=effective_scope)
        elif resolution_state is not None:
            result = distinctions.resolve_congruence(resolution_state)
        elif sia is not None and sia.system_state is not None:
            result = distinctions.resolve_congruence(sia.system_state)
        else:
            result = resolve_intrinsic_congruence(
                distinctions, _intrinsic_specification(system)
            )
    elif sia is not None:
        result = system.ces(sia=sia, distinctions=distinctions)
        if not effective_scope.is_unconstrained:
            result = dataclasses.replace(
                result, scope=effective_scope, _scope_inherited=False
            )
    else:
        result = _assemble_without_sia(system, distinctions, resolution_state)
        if not effective_scope.is_unconstrained:
            result = dataclasses.replace(
                result, scope=effective_scope, _scope_inherited=False
            )

    report = _build_scope_report(
        group,
        system,
        result,
        missing_groups,
        effective_sia_mode,
        len(computed),
    )
    return result, report, _wall_time(outputs)


def _warn_or_raise_incomplete(
    st: CampaignStatus, incomplete: list[int], partial: bool
) -> None:
    if not incomplete:
        return
    failed = len(set(st.failed) & set(incomplete))
    summary = (
        f"{len(incomplete)} of {st.n_tasks} tasks incomplete ({failed} failed, "
        f"{len(incomplete) - failed} pending); run or resubmit them. status() has "
        "their numbers, and errors() says why tasks failed"
    )
    if not partial:
        raise RuntimeError(summary)
    warnings.warn(summary, PyPhiWarning, stacklevel=3)


def _collect_sweep(
    manifest: CampaignManifest,
    st: CampaignStatus,
    outputs_by_id: dict[int, CampaignTaskOutput],
    partial: bool,
) -> SweepResult:
    _warn_or_raise_incomplete(st, sorted({*st.failed, *st.pending}), partial)

    compute = (
        compute_arg(manifest.compute) if manifest.compute is not None else "callable"
    )
    outcomes = {
        cell_index: outcome
        for record in manifest.tasks
        for cell_index, outcome in _results(
            outputs_by_id.get(record.task_id), record.cell_indices
        )
    }
    keys: list[tuple[Any, ...]] = []
    raw: list[Any] = []
    skipped: list[tuple[Any, ...]] = []
    for cell_index, outcome in sorted(outcomes.items()):
        if outcome.status == "skipped":
            skipped.append(manifest.cells[cell_index])
        else:
            keys.append(manifest.cells[cell_index])
            raw.append(outcome.result)

    rows = []
    for cell, result in zip(keys, raw, strict=True):
        with config.override(**execution_overrides(manifest.config_overrides, cell[1])):
            rows.append(_extract_row(result, compute))
    df = _build_df(_label_formalism(keys, manifest), rows, compute)
    return SweepResult(df=df, results=raw, skipped=_label_formalism(skipped, manifest))


def _collect_map(
    manifest: CampaignManifest,
    st: CampaignStatus,
    outputs_by_id: dict[int, CampaignTaskOutput],
    partial: bool,
) -> list[Any]:
    _warn_or_raise_incomplete(st, sorted({*st.failed, *st.pending}), partial)
    results = {
        item_index: outcome.result
        for record in manifest.tasks
        for item_index, outcome in _results(
            outputs_by_id.get(record.task_id), record.item_indices
        )
    }
    return [results.get(index, MISSING) for index in range(manifest.n_items)]


def _collect_ces(
    directory: Path,
    manifest: CampaignManifest,
    st: CampaignStatus,
    outputs_by_id: dict[int, CampaignTaskOutput],
    partial: bool,
    sia_override: Any,
    resolution_state_override: Any,
) -> SweepResult:
    from pyphi.system import System

    cells = manifest.cells
    if len(cells) > 1 and sia_override is not None:
        raise ValueError("sia applies only to single-cell campaigns")
    if resolution_state_override is not None and sia_override is not None:
        raise ValueError("pass either sia or resolution_state, not both")
    if manifest.compute == "all_distinctions" and (
        resolution_state_override is not None or sia_override is not None
    ):
        raise ValueError(
            "sia and resolution_state cannot be combined with compute='all_distinctions'"
        )
    if manifest.pyphi_version != _pyphi_version():
        warnings.warn(
            f"the tasks of this campaign ran with PyPhi {manifest.pyphi_version}, but "
            f"PyPhi {_pyphi_version()} combines their results. Collect with the version "
            "of the tasks to compute everything with one version",
            PyPhiWarning,
            stacklevel=4,
        )
    with config.override(**execution_overrides(manifest.config_overrides, None)):
        resolution_states = normalize_resolution_states(resolution_state_override, cells)
    given = {resolution_state_filename(i): cell for i, cell in enumerate(cells)}
    if (
        resolution_states is None
        and sia_override is None
        and given.keys() <= manifest.file_digests.keys()
    ):
        resolution_states = {
            cell: _load_collection_input(directory, manifest, name)
            for name, cell in given.items()
        }

    # Ignore superseded SIA shards when caller provides an explicit SIA or
    # resolution_state override.
    sia_superseded = sia_override is not None or resolution_state_override is not None
    superseded_ids = (
        {r.task_id for r in manifest.tasks if r.kind in _SIA_KINDS}
        if sia_superseded
        else set()
    )
    incomplete = sorted((set(st.failed) | set(st.pending)) - superseded_ids)
    _warn_or_raise_incomplete(st, incomplete, partial)

    groups = {(g.label, g.formalism, g.subset): g for g in manifest.groups}
    records_by_cell: dict[int, list[TaskRecord]] = {}
    for record in manifest.tasks:
        for cell_idx in record.cell_indices:
            records_by_cell.setdefault(cell_idx, []).append(record)

    substrates: dict[str, Any] = {}
    for name, digest in manifest.substrate_digests.items():
        path = directory / "substrates" / substrate_filename(name)
        substrates[name], _ = load_artifact(path, expected=digest)
    user_scope = _load_collection_input(directory, manifest, "scope.json.gz")
    rows = []

    results: list[Any] = []
    reports: list[tuple[tuple[Any, ...], ScopeReport]] = []
    for cell_index, cell in enumerate(cells):
        label, formalism_, subset, state = cell
        substrate = substrates[str(label)]
        group = groups[label, formalism_, subset]
        cell_records = records_by_cell.get(cell_index, [])
        with config.override(
            **execution_overrides(manifest.config_overrides, formalism_)
        ):
            expected_cfg = manifest.config_digests.get(formalism_ or "ambient")
            if expected_cfg is not None and active_config_digest() != expected_cfg:
                raise RuntimeError(
                    f"manifest config digest mismatch for cell {cell_index}"
                )
            system = System(substrate, state, subset=subset)
            scope = resolve_scope(user_scope, system.unit_labels)
            structure, report, cell_wall_s = _merge_cell(
                directory,
                manifest,
                group,
                cell_records,
                outputs_by_id,
                system,
                scope,
                sia_override,
                (resolution_states.get(cell) if resolution_states is not None else None),
            )
            rows.append(_extract_row(structure, manifest.compute))
        results.append(structure)
        reports.append((cell, report))
        with_provenance = getattr(structure, "with_provenance", None)
        if with_provenance is not None:
            note = json.dumps(
                {
                    "campaign": str(directory),
                    "pyphi_version": manifest.pyphi_version,
                    "cell": [label, formalism_, list(subset), list(state)],
                    "scope_report": dataclasses.asdict(report),
                }
            )
            with_provenance(note=note, wall_time=cell_wall_s)

    report_payload = {
        "cells": [
            {
                "cell": [cell[0], cell[1], list(cell[2]), list(cell[3])],
                "report": dataclasses.asdict(report),
            }
            for cell, report in reports
        ]
    }
    atomic_write_text(
        directory / "scope_report.json",
        json.dumps(report_payload, indent=2) + "\n",
    )

    labeled_cells = _label_formalism(cells, manifest)
    df = _build_df(labeled_cells, rows, manifest.compute)
    skipped = _label_formalism(manifest.skipped_cells, manifest)
    return SweepResult(df=df, results=results, skipped=skipped)


def collect_results(
    directory: Path,
    manifest: CampaignManifest,
    *,
    partial: bool,
    sia: Any,
    resolution_state: Any,
) -> SweepResult | list[Any]:
    """Put the results of the tasks together. See :meth:`.Campaign.collect`."""
    if manifest.kind != "ces" and (sia is not None or resolution_state is not None):
        raise ValueError("sia/resolution_state apply only to CES campaigns")
    outputs = list(read_outputs(directory, manifest))
    st = sync_directory(directory, manifest, outputs)
    outputs_by_id = {
        record.task_id: output for record, output in outputs if output is not None
    }
    if manifest.kind == "map":
        return _collect_map(manifest, st, outputs_by_id, partial)
    if manifest.kind == "sweep":
        result = _collect_sweep(manifest, st, outputs_by_id, partial)
    else:
        result = _collect_ces(
            directory,
            manifest,
            st,
            outputs_by_id,
            partial,
            sia,
            resolution_state,
        )
    result.with_provenance(wall_time=_wall_time(outputs_by_id.values()))
    return result


def _decode_scope_report(data: dict[str, Any]) -> ScopeReport:
    fields = dict(data)
    fields["missing_groups"] = tuple(fields["missing_groups"])
    return ScopeReport(**fields)


def load_scope_reports(directory: Path) -> dict[tuple[Any, ...], ScopeReport]:
    """Return what each cell covered. See :meth:`.Campaign.scope_reports`."""
    path = directory / "scope_report.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; collect the campaign first")
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        _cell_key(entry["cell"]): _decode_scope_report(entry["report"])
        for entry in data["cells"]
    }


def collect_errors(directory: Path, manifest: CampaignManifest) -> list[TaskError]:
    """Return why tasks failed. See :meth:`.Campaign.errors`."""
    return [
        TaskError(
            task_id=record.task_id,
            entry_index=index,
            kind=record.kind,
            traceback=entry.traceback or "(no traceback recorded)",
        )
        for record, output in read_outputs(directory, manifest)
        if output is not None
        for index, entry in enumerate(output.entries)
        if entry.status == "error"
    ]


def collect_metrics(directory: Path, manifest: CampaignManifest) -> pd.DataFrame:
    """Return the time and cost of each task. See :meth:`.Campaign.metrics`."""
    rows: list[dict[str, Any]] = []
    for record, output in read_outputs(directory, manifest):
        if output is None:
            continue
        metrics = output.metrics or {}
        cpu_s = metrics.get("cpu_s")
        wall_s = metrics.get("wall_s")
        rows.append(
            {
                "task_id": record.task_id,
                "kind": record.kind,
                "status": "ok" if output.succeeded else "error",
                "units": record.units,
                "memory_bytes": record.memory_bytes,
                "wall_s": None if wall_s is None else float(wall_s),
                "cpu_s": None if cpu_s is None else float(cpu_s),
                "seconds_per_unit": (
                    float(cpu_s) / record.units
                    if cpu_s is not None and record.units > 0
                    else None
                ),
                "cache_hits": metrics.get("cache_hits"),
                "cache_misses": metrics.get("cache_misses"),
                "cache_evictions": metrics.get("cache_evictions"),
            }
        )
    columns = pd.Index(
        [
            "task_id",
            "kind",
            "status",
            "units",
            "memory_bytes",
            "wall_s",
            "cpu_s",
            "seconds_per_unit",
            "cache_hits",
            "cache_misses",
            "cache_evictions",
        ]
    )
    return pd.DataFrame(rows, columns=columns)


def calibrate_metrics(df: pd.DataFrame) -> CalibrationResult:
    """Measure the time of a work unit from the table of :func:`collect_metrics`."""
    valid = df[(df["status"] == "ok") & (df["units"] > 0) & df["cpu_s"].notna()]
    if valid.empty:
        raise ValueError(
            "no completed tasks with positive units and recorded cpu_s to calibrate from"
        )
    total_cpu = float(valid["cpu_s"].sum())
    total_units = float(valid["units"].sum())
    rate = total_cpu / total_units
    by_kind: dict[str, float] = {}
    for kind, group in valid.groupby("kind"):
        rates = [float(v) for v in group["seconds_per_unit"] if pd.notna(v)]
        if rates:
            by_kind[str(kind)] = statistics.median(rates)
    return CalibrationResult(
        seconds_per_unit=rate,
        reference_seconds_per_unit=SECONDS_PER_UNIT,
        ratio_to_reference=rate / SECONDS_PER_UNIT,
        n_tasks=len(valid),
        total_cpu_s=total_cpu,
        total_units=total_units,
        by_kind=by_kind,
    )
