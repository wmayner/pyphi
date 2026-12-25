"""Benchmarks for measures, numerics, hashing, and TPM/distribution conversions."""

from __future__ import annotations

import numpy as np

from pyphi import config
from pyphi import convert
from pyphi import examples
from pyphi import numerics
from pyphi import utils
from pyphi.conf import presets
from pyphi.formalism import iit3
from pyphi.measures import ces
from pyphi.measures import distribution as mdist


class Conversions:
    """State-by-state and state-by-unit TPM conversion throughput (8 units)."""

    def setup(self) -> None:
        rng = np.random.default_rng(42)
        n = 8
        # Eight six-bit factors need at most 48 bits. The joint probabilities
        # and both marginals then round-trip exactly through the ON-only TPM.
        self.sbn_8 = rng.integers(1, 64, size=(1 << n, n)) / 64
        self.sbs_8 = convert.state_by_unit2state_by_state(self.sbn_8)

    def time_be2le_state_by_state_8u(self) -> None:
        convert.be2le_state_by_state(self.sbs_8)

    def time_state_by_state2state_by_unit_8u(self) -> None:
        convert.state_by_state2state_by_unit(self.sbs_8)

    def time_state_by_unit2state_by_state_8u(self) -> None:
        convert.state_by_unit2state_by_state(self.sbn_8)


class NumericsAndUtils:
    """Tolerant array masks and hashable NumPy wrapper throughput."""

    def setup(self) -> None:
        rng = np.random.default_rng(7)
        self.arr4096 = rng.uniform(-1.0, 1.0, 4096)
        self.wrapped = utils.np_hashable(rng.random((32, 32)))
        # Prime cached hash outside the timed repeated-lookup benchmark.
        hash(self.wrapped)

    def time_positive_mask_4096(self) -> None:
        numerics.positive_mask(self.arr4096)

    def time_eq_mask_4096(self) -> None:
        numerics.eq_mask(self.arr4096, 0.5)

    def time_np_hashable_repeated_1000(self) -> None:
        h = self.wrapped
        for _ in range(1000):
            hash(h)


class DistributionMeasures:
    """Core distribution-measure kernels across binary and k-ary repertoires."""

    def setup(self) -> None:
        rng = np.random.default_rng(2026)
        self.p22 = rng.dirichlet(np.ones(4)).reshape(2, 2)
        self.q22 = rng.dirichlet(np.ones(4)).reshape(2, 2)
        self.p322 = rng.dirichlet(np.ones(12)).reshape(3, 2, 2)
        self.q322 = rng.dirichlet(np.ones(12)).reshape(3, 2, 2)
        self.p4 = rng.dirichlet(np.ones(16)).reshape(2, 2, 2, 2)
        self.q4 = rng.dirichlet(np.ones(16)).reshape(2, 2, 2, 2)
        self.p8 = rng.dirichlet(np.ones(256)).reshape((2,) * 8)
        self.q8 = rng.dirichlet(np.ones(256)).reshape((2,) * 8)
        self.s8 = rng.dirichlet(np.ones(256)).reshape((2,) * 8)
        self.p10 = rng.dirichlet(np.ones(1024)).reshape((2,) * 10)
        self.q10 = rng.dirichlet(np.ones(1024)).reshape((2,) * 10)
        # Warm ground-metric caches outside timed calls.
        mdist.hamming_emd(self.p322, self.q322)

    def time_hamming_emd_2x2(self) -> None:
        mdist.hamming_emd(self.p22, self.q22)

    def time_hamming_emd_3x2x2(self) -> None:
        mdist.hamming_emd(self.p322, self.q322)

    def time_effect_emd_4u(self) -> None:
        mdist.effect_emd(self.p4, self.q4)

    def time_gid_8u(self) -> None:
        mdist.generalized_intrinsic_difference(self.p8, self.q8, self.s8)

    def time_intrinsic_information_8u(self) -> None:
        mdist.intrinsic_information(self.p8, self.q8, self.s8)

    def time_information_density_8u(self) -> None:
        mdist.information_density(self.p8, self.q8)

    def time_approximate_specified_state_10u(self) -> None:
        mdist.approximate_specified_state(self.p10, self.q10)


class CESMeasures:
    """Cause-effect structure EMD ground distance and full IIT 3.0 CES EMD."""

    def setup(self) -> None:
        rng = np.random.default_rng(11)
        self.p22 = rng.dirichlet(np.ones(4)).reshape(2, 2)
        self.q22 = rng.dirichlet(np.ones(4)).reshape(2, 2)
        self.system = examples.basic_system()
        with config.override(**presets.iit3):
            ces_obj = iit3.ces(self.system)
            self.unpartitioned = ces_obj.distinctions
            self.partitioned = ces_obj.sia.partitioned_distinctions

    def time_emd_ground_distance_2x2_x100(self) -> None:
        with config.override(**presets.iit3):
            for _ in range(100):
                ces.emd_ground_distance(self.p22, self.q22)

    def time_ces_emd_basic_iit3(self) -> None:
        with config.override(**presets.iit3):
            ces.ces_distance(self.unpartitioned, self.partitioned, system=self.system)
