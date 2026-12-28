"""Convert the tasks and outputs of campaigns."""

from typing import Any

import numpy as np

from . import arrays
from . import frames
from . import schema
from .convert import _DECODERS
from .convert import _ENCODERS
from .convert import _dec_optional
from .convert import _encode_result_value
from .convert import _metadata
from .convert import _number
from .convert import from_schema
from .convert import to_schema


def _register_campaign() -> None:
    from pyphi.campaign.models import MISSING
    from pyphi.campaign.models import CampaignTaskOutput
    from pyphi.campaign.models import CellOutput
    from pyphi.campaign.models import CESShardTask
    from pyphi.campaign.models import MapSharedPayload
    from pyphi.campaign.models import MapTask
    from pyphi.campaign.models import MechanismsShardSpec
    from pyphi.campaign.models import MissingResult
    from pyphi.campaign.models import PartitionStrideShardSpec
    from pyphi.campaign.models import PurviewRangeShardSpec
    from pyphi.campaign.models import RunnerCandidate
    from pyphi.campaign.models import SIAShardSpec
    from pyphi.campaign.models import SIAShardTask
    from pyphi.campaign.models import StrideSummary
    from pyphi.campaign.models import SweepTask
    from pyphi.scope import AxisScope
    from pyphi.scope import CESScope
    from pyphi.substrate import _StateIndices
    from pyphi.sweeps import _cell_key

    # Arbitrary payload wrappers (scalars, arrays, containers, DataFrames).
    _DECODERS[schema.CampaignScalarSchema] = lambda s: s.value
    _DECODERS[schema.CampaignBytesSchema] = lambda s: s.data
    _DECODERS[schema.CampaignSpecialFloatSchema] = lambda s: float(s.kind)
    _DECODERS[schema.CampaignArraySchema] = lambda s: arrays.bytes_to_array(s.data)
    _ENCODERS[MissingResult] = lambda _: schema.CampaignMissingSchema()
    _DECODERS[schema.CampaignMissingSchema] = lambda _: MISSING
    _DECODERS[schema.CampaignTupleSchema] = lambda s: tuple(
        _dec_optional(x) for x in s.items
    )
    _DECODERS[schema.CampaignListSchema] = lambda s: [_dec_optional(x) for x in s.items]
    _DECODERS[schema.CampaignDictSchema] = lambda s: {
        _dec_optional(k): _dec_optional(v) for k, v in s.items
    }
    _DECODERS[schema.DataFrameSchema] = frames.schema_to_dataframe

    _ENCODERS[MapSharedPayload] = lambda p: schema.MapSharedPayloadSchema(
        kwargs=_encode_result_value(p.kwargs)
    )
    _DECODERS[schema.MapSharedPayloadSchema] = lambda s: MapSharedPayload(
        kwargs=from_schema(s.kwargs)
    )

    # Stride summaries.
    _ENCODERS[RunnerCandidate] = lambda c: schema.RunnerCandidateSchema(
        index=c.index,
        phi=_number(c.phi),
        normalized_phi=_number(c.normalized_phi),
        partition=to_schema(c.partition),
    )
    _DECODERS[schema.RunnerCandidateSchema] = lambda s: RunnerCandidate(
        index=s.index,
        phi=from_schema(s.phi),
        normalized_phi=from_schema(s.normalized_phi),
        partition=from_schema(s.partition),
    )

    _ENCODERS[StrideSummary] = lambda st: schema.StrideSummarySchema(
        stride=(st.stride[0], st.stride[1]),
        partition_count=st.partition_count,
        evaluated_count=st.evaluated_count,
        tie_indices=tuple(st.tie_indices),
        extra_candidates=tuple(
            (idx, to_schema(cand)) for idx, cand in st.extra_candidates
        ),
        min_scores=tuple((idx, _number(score)) for idx, score in st.min_scores),
        all_scores_present=st.all_scores_present,
        stop_index=st.stop_index,
        runner_candidates=tuple(to_schema(rc) for rc in st.runner_candidates),
        scheme=st.scheme,
        pin_key=st.pin_key,
        pair_key=(
            None
            if st.pair_key is None
            else (
                None if st.pair_key[0] is None else tuple(st.pair_key[0]),
                None if st.pair_key[1] is None else tuple(st.pair_key[1]),
            )
        ),
        short_circuit=st.short_circuit,
        whole_sia=st.whole_sia,
        winner_tie_index=st.winner_tie_index,
    )
    _DECODERS[schema.StrideSummarySchema] = lambda s: StrideSummary(
        stride=(s.stride[0], s.stride[1]),
        partition_count=s.partition_count,
        evaluated_count=s.evaluated_count,
        tie_indices=tuple(s.tie_indices),
        extra_candidates=tuple(
            (idx, from_schema(cand)) for idx, cand in s.extra_candidates
        ),
        min_scores=tuple((idx, from_schema(score)) for idx, score in s.min_scores),
        all_scores_present=s.all_scores_present,
        stop_index=s.stop_index,
        runner_candidates=tuple(from_schema(rc) for rc in s.runner_candidates),
        scheme=s.scheme,
        pin_key=s.pin_key,
        pair_key=s.pair_key,
        short_circuit=s.short_circuit,
        whole_sia=s.whole_sia,
        winner_tie_index=s.winner_tie_index,
    )

    # Tasks & outputs.
    _ENCODERS[SweepTask] = lambda t: schema.CampaignTaskSchema(
        task_id=t.task_id,
        pyphi_version=t.pyphi_version,
        kind=t.kind,
        compute=t.compute,
        compute_ref=t.compute_ref,
        config_overrides=_metadata(dict(t.config_overrides), "config_overrides"),
        cells=tuple(
            (label, formalism, tuple(subset), tuple(state))
            for label, formalism, subset, state in t.cells
        ),
        skip_uncomputable=t.skip_uncomputable,
        scope=None if t.scope is None else to_schema(t.scope),
        congruent=t.congruent,
    )

    def _decode_campaign_task(s: schema.CampaignTaskSchema) -> Any:
        return SweepTask(
            task_id=s.task_id,
            pyphi_version=s.pyphi_version,
            kind="sweep_cells",
            compute=s.compute,
            compute_ref=s.compute_ref,
            config_overrides=dict(s.config_overrides),
            cells=tuple(map(_cell_key, s.cells)),
            skip_uncomputable=s.skip_uncomputable,
            scope=None if s.scope is None else from_schema(s.scope),
            congruent=s.congruent,
        )

    _DECODERS[schema.CampaignTaskSchema] = _decode_campaign_task

    _ENCODERS[MapTask] = lambda t: schema.MapTaskSchema(
        task_id=t.task_id,
        pyphi_version=t.pyphi_version,
        kind=t.kind,
        fn_ref=t.fn_ref,
        config_overrides=_metadata(dict(t.config_overrides), "config_overrides"),
        item_indices=tuple(t.item_indices),
        items=tuple(_encode_result_value(item) for item in t.items),
        has_shared=t.has_shared,
    )
    _DECODERS[schema.MapTaskSchema] = lambda s: MapTask(
        task_id=s.task_id,
        pyphi_version=s.pyphi_version,
        kind="map_items",
        fn_ref=s.fn_ref,
        config_overrides=dict(s.config_overrides),
        item_indices=tuple(s.item_indices),
        items=tuple(_dec_optional(item) for item in s.items),
        has_shared=s.has_shared,
    )

    _ENCODERS[CellOutput] = lambda e: schema.CellOutputSchema(
        status=e.status,
        result=_encode_result_value(e.result),
        traceback=e.traceback,
        summary=None if e.summary is None else to_schema(e.summary),
    )

    def _decode_cell_output(s: schema.CellOutputSchema) -> Any:
        return CellOutput(
            status=s.status,
            result=_dec_optional(s.result),
            traceback=s.traceback,
            summary=None if s.summary is None else from_schema(s.summary),
        )

    _DECODERS[schema.CellOutputSchema] = _decode_cell_output

    _ENCODERS[CampaignTaskOutput] = lambda o: schema.CampaignTaskOutputSchema(
        task_id=o.task_id,
        entries=tuple(to_schema(e) for e in o.entries),
        metrics=_metadata(o.metrics, "metrics"),
    )

    def _decode_campaign_task_output(s: schema.CampaignTaskOutputSchema) -> Any:
        return CampaignTaskOutput(
            task_id=s.task_id,
            entries=tuple(from_schema(e) for e in s.entries),
            metrics=s.metrics,
        )

    _DECODERS[schema.CampaignTaskOutputSchema] = _decode_campaign_task_output

    # Scopes.
    def _scope_value(value: Any) -> Any:
        # The original campaign scope can contain NumPy indices and labels.
        # Preserve the distinction so each substrate resolves its own scope.
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (tuple, list)):
            return tuple(_scope_value(item) for item in value)
        return value

    _ENCODERS[AxisScope] = lambda a: schema.AxisScopeSchema(
        explicit=_scope_value(a.explicit),
        min_order=_scope_value(a.min_order),
        max_order=_scope_value(a.max_order),
        containing=_scope_value(a.containing),
        within=_scope_value(a.within),
    )

    def _decode_axis_scope(s: schema.AxisScopeSchema) -> Any:
        return AxisScope(
            explicit=None if s.explicit is None else tuple(tuple(e) for e in s.explicit),
            min_order=s.min_order,
            max_order=s.max_order,
            containing=None if s.containing is None else tuple(s.containing),
            within=None if s.within is None else tuple(s.within),
        )

    _DECODERS[schema.AxisScopeSchema] = _decode_axis_scope

    _ENCODERS[CESScope] = lambda c: schema.CESScopeSchema(
        mechanisms=to_schema(c.mechanisms),
        cause_purviews=to_schema(c.cause_purviews),
        effect_purviews=to_schema(c.effect_purviews),
        max_purview_order_by_mechanism_order=_scope_value(
            c.max_purview_order_by_mechanism_order
        ),
    )

    def _decode_ces_scope(s: schema.CESScopeSchema) -> Any:
        return CESScope(
            mechanisms=from_schema(s.mechanisms),
            cause_purviews=from_schema(s.cause_purviews),
            effect_purviews=from_schema(s.effect_purviews),
            max_purview_order_by_mechanism_order=(
                None
                if s.max_purview_order_by_mechanism_order is None
                else tuple((m, p) for m, p in s.max_purview_order_by_mechanism_order)
            ),
        )

    _DECODERS[schema.CESScopeSchema] = _decode_ces_scope

    # Discriminated shard specs.
    _ENCODERS[MechanismsShardSpec] = lambda s: schema.MechanismsShardSpecSchema(
        mechanisms=tuple(tuple(m) for m in s.mechanisms),
        units=_number(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.MechanismsShardSpecSchema] = lambda s: MechanismsShardSpec(
        mechanisms=tuple(tuple(m) for m in s.mechanisms),
        units=from_schema(s.units),
        memory_bytes=s.memory_bytes,
    )

    _ENCODERS[PurviewRangeShardSpec] = lambda s: schema.PurviewRangeShardSpecSchema(
        mechanism=tuple(s.mechanism),
        direction=s.direction,
        purviews=tuple(tuple(p) for p in s.purviews),
        units=_number(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.PurviewRangeShardSpecSchema] = lambda s: PurviewRangeShardSpec(
        mechanism=tuple(s.mechanism),
        direction=s.direction,
        purviews=tuple(tuple(p) for p in s.purviews),
        units=from_schema(s.units),
        memory_bytes=s.memory_bytes,
    )

    _ENCODERS[PartitionStrideShardSpec] = (
        lambda s: schema.PartitionStrideShardSpecSchema(
            mechanism=tuple(s.mechanism),
            direction=s.direction,
            purview=tuple(s.purview),
            stride=(s.stride[0], s.stride[1]),
            units=_number(s.units),
            memory_bytes=int(s.memory_bytes),
        )
    )
    _DECODERS[schema.PartitionStrideShardSpecSchema] = (
        lambda s: PartitionStrideShardSpec(
            mechanism=tuple(s.mechanism),
            direction=s.direction,
            purview=tuple(s.purview),
            stride=(s.stride[0], s.stride[1]),
            units=from_schema(s.units),
            memory_bytes=s.memory_bytes,
        )
    )

    _ENCODERS[SIAShardSpec] = lambda s: schema.SIAShardSpecSchema(
        mode=s.mode,
        stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        units=_number(s.units),
        memory_bytes=int(s.memory_bytes),
    )
    _DECODERS[schema.SIAShardSpecSchema] = lambda s: SIAShardSpec(
        mode=s.mode,
        stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        units=from_schema(s.units),
        memory_bytes=s.memory_bytes,
    )

    # Sharded tasks.
    _ENCODERS[CESShardTask] = lambda t: schema.CESShardTaskSchema(
        task_id=t.task_id,
        pyphi_version=t.pyphi_version,
        kind=t.kind,
        substrate_label=t.substrate_label,
        state=tuple(t.state),
        subset=None if t.subset is None else tuple(t.subset),
        scope=to_schema(t.scope),
        config_overrides=_metadata(dict(t.config_overrides), "config_overrides"),
        formalism=t.formalism,
        spec=to_schema(t.spec),
        ordering=t.ordering,
    )

    def _decode_ces_shard_task(s: schema.CESShardTaskSchema) -> Any:
        return CESShardTask(
            task_id=s.task_id,
            pyphi_version=s.pyphi_version,
            kind="ces_shard",
            substrate_label=s.substrate_label,
            state=_StateIndices(s.state),
            subset=None if s.subset is None else tuple(s.subset),
            scope=from_schema(s.scope),
            config_overrides=dict(s.config_overrides),
            formalism=s.formalism,
            spec=from_schema(s.spec),
            ordering=s.ordering,
        )

    _DECODERS[schema.CESShardTaskSchema] = _decode_ces_shard_task

    _ENCODERS[SIAShardTask] = lambda t: schema.SIAShardTaskSchema(
        task_id=t.task_id,
        pyphi_version=t.pyphi_version,
        kind=t.kind,
        substrate_label=t.substrate_label,
        state=tuple(t.state),
        subset=None if t.subset is None else tuple(t.subset),
        config_overrides=_metadata(dict(t.config_overrides), "config_overrides"),
        formalism=t.formalism,
        mode=t.mode,
        stride=None if t.stride is None else (t.stride[0], t.stride[1]),
    )

    def _decode_sia_shard_task(s: schema.SIAShardTaskSchema) -> Any:
        return SIAShardTask(
            task_id=s.task_id,
            pyphi_version=s.pyphi_version,
            kind="sia_shard",
            substrate_label=s.substrate_label,
            state=_StateIndices(s.state),
            subset=None if s.subset is None else tuple(s.subset),
            config_overrides=dict(s.config_overrides),
            formalism=s.formalism,
            mode=s.mode,  # type: ignore[arg-type]
            stride=None if s.stride is None else (s.stride[0], s.stride[1]),
        )

    _DECODERS[schema.SIAShardTaskSchema] = _decode_sia_shard_task
