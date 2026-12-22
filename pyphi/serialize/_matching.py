"""Register matching domain codecs on first use of the shared wire registry."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from . import _compat
from . import arrays
from . import schema
from .convert import _DECODERS
from .convert import _ENCODERS
from .convert import _dec_labels_of
from .convert import _dec_optional
from .convert import _enc_config
from .convert import _enc_labels
from .convert import _enc_optional
from .convert import _number
from .convert import from_schema
from .convert import to_schema


def _register_matching() -> None:
    from pyphi.matching.differentiation import Differentiation
    from pyphi.matching.matching import ExactMatchingResult
    from pyphi.matching.matching import MatchingAnalysis
    from pyphi.matching.matching import MatchingResult
    from pyphi.matching.perception import Perception
    from pyphi.matching.system import PerceptualSystem
    from pyphi.matching.triggered_tpm import TriggeredTPM
    from pyphi.matching.triggering import TriggeringCoefficient

    def _encode_tc(tc: Any) -> Any:
        return schema.TriggeringCoefficientSchema(
            value=_number(tc.value),
            connectedness=_number(tc.connectedness),
            p=_number(tc.p),
            q=_number(tc.q),
        )

    def _decode_tc(s: schema.TriggeringCoefficientSchema) -> Any:
        return TriggeringCoefficient(
            value=from_schema(s.value),
            connectedness=from_schema(s.connectedness),
            p=from_schema(s.p),
            q=from_schema(s.q),
        )

    _ENCODERS[TriggeringCoefficient] = _encode_tc
    _DECODERS[schema.TriggeringCoefficientSchema] = _decode_tc

    def _encode_ttpm(t: Any) -> Any:
        return schema.TriggeredTPMSchema(
            array=arrays.array_to_bytes(np.asarray(t.array, dtype=float)),
            sensory_indices=tuple(int(i) for i in t.sensory_indices),
            system_indices=tuple(int(i) for i in t.system_indices),
            unit_labels=_enc_labels(t.unit_labels),
        )

    def _decode_ttpm(s: schema.TriggeredTPMSchema) -> Any:
        return TriggeredTPM(
            array=arrays.bytes_to_array(s.array),
            sensory_indices=tuple(s.sensory_indices),
            system_indices=tuple(s.system_indices),
            unit_labels=_dec_labels_of(s),
        )

    _ENCODERS[TriggeredTPM] = _encode_ttpm
    _DECODERS[schema.TriggeredTPMSchema] = _decode_ttpm

    def _encode_perception(p: Any) -> Any:
        return schema.PerceptionSchema(
            ces=to_schema(p.ces),
            triggered_tpm=to_schema(p.triggered_tpm),
            stimulus=tuple(int(v) for v in p.stimulus),
        )

    def _decode_perception(s: schema.PerceptionSchema) -> Any:
        return Perception(
            ces=from_schema(s.ces),
            triggered_tpm=from_schema(s.triggered_tpm),
            stimulus=tuple(s.stimulus),
        )

    _ENCODERS[Perception] = _encode_perception
    _DECODERS[schema.PerceptionSchema] = _decode_perception

    def _encode_differentiation(d: Any) -> Any:
        return schema.DifferentiationSchema(
            perceptions=tuple(to_schema(p) for p in d.perceptions),
        )

    def _decode_differentiation(s: schema.DifferentiationSchema) -> Any:
        return Differentiation(
            perceptions=tuple(from_schema(p) for p in s.perceptions),
        )

    _ENCODERS[Differentiation] = _encode_differentiation
    _DECODERS[schema.DifferentiationSchema] = _decode_differentiation

    def _encode_gap_by_length(
        gaps: Mapping[int, float] | None,
    ) -> tuple[tuple[int, schema.NumberSchema], ...] | None:
        if gaps is None:
            return None
        return tuple((int(k), _number(v)) for k, v in gaps.items())

    def _decode_gap_by_length(
        gaps: tuple[tuple[int, schema.NumberSchema], ...] | None,
    ) -> dict[int, float] | None:
        if gaps is None:
            return None
        return {int(k): from_schema(v) for k, v in gaps}

    def _encode_matching_result(r: Any) -> Any:
        return schema.MatchingResultSchema(
            value=_number(r.value),
            seed=int(r.seed),
            n_trials=int(r.n_trials),
            k=int(r.k),
            world_differentiation=tuple(_number(v) for v in r.world_differentiation),
            noise_differentiation=tuple(_number(v) for v in r.noise_differentiation),
            window_length=r.window_length,
            gap_by_length=_encode_gap_by_length(r.gap_by_length),
            config=_enc_config(r.config),
            provenance=_enc_optional(r.provenance),
        )

    def _decode_matching_result(s: schema.MatchingResultSchema) -> Any:
        return MatchingResult(
            value=from_schema(s.value),
            seed=s.seed,
            n_trials=s.n_trials,
            k=s.k,
            world_differentiation=tuple(from_schema(v) for v in s.world_differentiation),
            noise_differentiation=tuple(from_schema(v) for v in s.noise_differentiation),
            window_length=s.window_length,
            gap_by_length=_decode_gap_by_length(s.gap_by_length),
            config=_compat.config_snapshot(s.config),
            provenance=_dec_optional(s.provenance),
        )

    _ENCODERS[MatchingResult] = _encode_matching_result
    _DECODERS[schema.MatchingResultSchema] = _decode_matching_result

    def _encode_exact_matching(r: Any) -> Any:
        return schema.ExactMatchingResultSchema(
            value=_number(r.value),
            k=int(r.k),
            world_differentiation=_number(r.world_differentiation),
            noise_differentiation=_number(r.noise_differentiation),
            window_length=r.window_length,
            gap_by_length=_encode_gap_by_length(r.gap_by_length),
            config=_enc_config(r.config),
            provenance=_enc_optional(r.provenance),
        )

    def _decode_exact_matching(s: schema.ExactMatchingResultSchema) -> Any:
        return ExactMatchingResult(
            value=from_schema(s.value),
            k=s.k,
            world_differentiation=from_schema(s.world_differentiation),
            noise_differentiation=from_schema(s.noise_differentiation),
            window_length=s.window_length,
            gap_by_length=_decode_gap_by_length(s.gap_by_length),
            config=_compat.config_snapshot(s.config),
            provenance=_dec_optional(s.provenance),
        )

    _ENCODERS[ExactMatchingResult] = _encode_exact_matching
    _DECODERS[schema.ExactMatchingResultSchema] = _decode_exact_matching

    def _encode_perceptual_system(ps: Any) -> Any:
        return schema.PerceptualSystemSchema(
            substrate=to_schema(ps.substrate),
            system_indices=tuple(int(i) for i in ps.system_indices),
            sensory_indices=tuple(int(i) for i in ps.sensory_indices),
        )

    def _decode_perceptual_system(s: schema.PerceptualSystemSchema) -> Any:
        return PerceptualSystem(
            substrate=from_schema(s.substrate),
            system_indices=tuple(s.system_indices),
            sensory_indices=tuple(s.sensory_indices),
        )

    _ENCODERS[PerceptualSystem] = _encode_perceptual_system
    _DECODERS[schema.PerceptualSystemSchema] = _decode_perceptual_system

    def _encode_matching_analysis(ma: Any) -> Any:
        return schema.MatchingAnalysisSchema(
            perceptions=tuple(
                (tuple(int(v) for v in stim), to_schema(p))
                for stim, p in ma.perceptions.items()
            ),
            world_distribution=tuple(
                (tuple(int(v) for v in stim), _number(prob))
                for stim, prob in ma.world_distribution.items()
            ),
        )

    def _decode_matching_analysis(s: schema.MatchingAnalysisSchema) -> Any:
        return MatchingAnalysis(
            perceptions={tuple(stim): from_schema(p) for stim, p in s.perceptions},
            world_distribution={
                tuple(stim): from_schema(prob) for stim, prob in s.world_distribution
            },
        )

    _ENCODERS[MatchingAnalysis] = _encode_matching_analysis
    _DECODERS[schema.MatchingAnalysisSchema] = _decode_matching_analysis
