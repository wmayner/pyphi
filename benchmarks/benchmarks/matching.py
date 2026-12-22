"""Matching & perceptual-system benchmarks.

Covers ``build_triggered_tpm`` (binary & k-ary), ``TriggeredTPM.to_pandas``,
``triggering_coefficient``, ``Perception.richness`` and
``accumulate_mean_weighted_minimum_among_subsets``, ``Differentiation``
(``analytical_differentiation``, ``perceptual_differentiation``,
``perceptual_differentiation_bounds``), ``MatchingAnalysis.matching`` /
``exact_matching``, and Format 3 serialization roundtrips.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np

import pyphi
from pyphi import combinatorics
from pyphi import config
from pyphi import iit4_2026
from pyphi.matching import Differentiation
from pyphi.matching import MatchingAnalysis
from pyphi.matching import PerceptualSystem
from pyphi.matching import build_triggered_tpm
from pyphi.matching import environment as env
from pyphi.matching import triggering_coefficient
from pyphi.matching.perception import accumulate_mean_weighted_minimum_among_subsets
from pyphi.substrate import Substrate


def _binary_perceptual_substrate(
    n_sensory: int, n_system: int, seed: int = 7
) -> Substrate:
    rng = np.random.default_rng(seed)
    n = n_sensory + n_system
    sbn = rng.uniform(0.05, 0.95, size=(2,) * n + (n,))
    # Sensory units are exogenous (uniform).
    for s in range(n_sensory):
        sbn[..., s] = 0.5
    return Substrate(sbn)


def _kary_perceptual_substrate(seed: int = 11) -> Substrate:
    rng = np.random.default_rng(seed)
    sizes = (3, 3, 2, 2)
    factors = []
    for i, size in enumerate(sizes):
        if i == 0:
            factors.append(np.full((*sizes, size), 1.0 / size))
        else:
            f = rng.uniform(0.05, 1.0, size=(*sizes, size)) ** 2
            factors.append(f / f.sum(axis=-1, keepdims=True))
    return Substrate(marginals=factors)


class TriggeredTPMAndTriggering:
    """Triggered TPM construction, pandas export, and triggering coefficients."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )
        self.binary_sub = _binary_perceptual_substrate(n_sensory=3, n_system=4, seed=7)
        self.kary_sub = _kary_perceptual_substrate(seed=11)
        self.ttpm_binary = build_triggered_tpm(
            self.binary_sub,
            sensory_indices=(0, 1, 2),
            system_indices=(3, 4, 5, 6),
            tau=3,
            tau_clamp=2,
        )

    def teardown(self) -> None:
        self.context.close()

    def time_build_triggered_tpm_binary_3s_4u(self) -> None:
        build_triggered_tpm(
            self.binary_sub,
            sensory_indices=(0, 1, 2),
            system_indices=(3, 4, 5, 6),
            tau=3,
            tau_clamp=2,
        )

    def time_build_triggered_tpm_kary(self) -> None:
        build_triggered_tpm(
            self.kary_sub,
            sensory_indices=(0,),
            system_indices=(1, 2, 3),
            tau=3,
            tau_clamp=2,
        )

    def time_triggered_tpm_to_pandas(self) -> None:
        self.ttpm_binary.to_pandas()

    def time_triggering_coefficients_sweep(self) -> None:
        for stim in self.ttpm_binary.stimuli:
            state = self.ttpm_binary.argmax_state(stim)
            triggering_coefficient(self.ttpm_binary, (3, 4), state[:2], stim)


class ClosedFormsAndMatching:
    """Closed-form richness, differentiation, sampling, exact matching, and save/load."""

    def setup(self) -> None:
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )
        rng = np.random.default_rng(19)
        self.values_1000 = rng.uniform(0.05, 2.0, size=1000)
        self.weights_1000 = rng.uniform(0.0, 1.0, size=1000)

        sub = _binary_perceptual_substrate(n_sensory=2, n_system=3, seed=23)
        self.ps = PerceptualSystem(sub, system_indices=(2, 3, 4), sensory_indices=(0, 1))
        self.perceptions = self.ps.perceptions(tau=2, tau_clamp=2)
        self.world = env.segment(2, 1, 0.7)
        self.analysis = MatchingAnalysis(
            perceptions=self.perceptions, world_distribution=self.world
        )
        self.diff_obj = Differentiation(tuple(self.perceptions.values()))
        self.exact_res = self.analysis.exact_matching(k=5, subsequence_max=True)

    def teardown(self) -> None:
        self.context.close()

    def time_accumulate_mean_weighted_min_1000(self) -> None:
        total = combinatorics.ScaledSum()
        accumulate_mean_weighted_minimum_among_subsets(
            total, self.values_1000, self.weights_1000
        )
        combinatorics.scaled_to_float(*total.result())

    def time_analytical_differentiation(self) -> None:
        d = Differentiation(tuple(self.perceptions.values()))
        _ = d.analytical_differentiation

    def time_perceptual_differentiation_bounds(self) -> None:
        d = Differentiation(tuple(self.perceptions.values()))
        _ = d.perceptual_differentiation_bounds

    def time_perceptual_differentiation_exact(self) -> None:
        d = Differentiation(tuple(self.perceptions.values()))
        _ = d.perceptual_differentiation

    def time_matching_sampled_500_trials_subseq(self) -> None:
        self.analysis.matching(seed=42, n_trials=500, k=6, subsequence_max=True)

    def time_exact_matching_subseq(self) -> None:
        self.analysis.exact_matching(k=6, subsequence_max=True)

    def time_serialize_exact_matching_msgpack(self) -> None:
        from pyphi.serialize import loads
        from pyphi.serialize import dumps

        payload = dumps(self.exact_res, format="msgpack")
        loads(payload, format="msgpack")


class TriggeredResponse:
    """Short row propagation and long matrix powers on the same substrate."""

    params = [3, 160]
    param_names = ["lag"]

    def setup(self, lag: int) -> None:
        self.substrate = _binary_perceptual_substrate(2, 7)
        self.options = dict(
            sensory_indices=(0, 1),
            system_indices=tuple(range(2, 9)),
            tau=lag,
            tau_clamp=lag // 2,
        )

    def time_response(self, lag: int) -> None:
        build_triggered_tpm(self.substrate, **self.options)

    def peakmem_response(self, lag: int) -> None:
        build_triggered_tpm(self.substrate, **self.options)
