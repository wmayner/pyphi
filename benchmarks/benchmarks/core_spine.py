"""Benchmarks for Substrate, System, FrozenMap, and IIT 3.0 hot paths."""

from __future__ import annotations

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi.conf import presets
from pyphi.data_structures import FrozenMap
from pyphi.formalism import iit3
from pyphi.models.partitions import DirectedBipartition


class SubstrateAndSystemSpine:
    """Core Substrate and System construction, hashing, marginals, and cuts."""

    def setup(self) -> None:
        self.basic = examples.basic_substrate()
        self.fig1a = examples.iit4_2023_fig1a_substrate()
        with config.override(**presets.iit4_2026, progress_bars=False):
            self.sys_basic = System(self.basic, (1, 1, 0))
            self.sys_sub = System(self.fig1a, (0, 1, 1), subset=(0, 1))
        self.part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))
        self.fm_a = FrozenMap({0: 1, 1: 0, 2: 1})
        self.fm_b = FrozenMap({0: 1, 1: 0, 2: 1})
        # Warm hashes so repeated-lookup benchmarks measure cached access.
        hash(self.basic)
        hash(self.sys_basic)
        hash(self.fm_a)

    def time_substrate_hash(self) -> None:
        hash(self.basic)

    def time_system_hash(self) -> None:
        hash(self.sys_basic)

    def time_system_apply_partition(self) -> None:
        self.sys_basic.apply_partition(self.part)

    def time_substrate_inactivate(self) -> None:
        self.basic.inactivate({"C": 0})

    def time_substrate_lesion(self) -> None:
        self.basic.lesion([("A", "C")])

    def time_substrate_potential_purviews_cached(self) -> None:
        self.basic.potential_purviews(Direction.CAUSE, (0, 1))

    def time_frozen_map_eq(self) -> None:
        _ = self.fm_a == self.fm_b


class IIT3FormalismHotPaths:
    """IIT 3.0 partition evaluation and SIA search on canonical 3-unit system."""

    def setup(self) -> None:
        self.basic = examples.basic_substrate()
        with config.override(**presets.iit3, progress_bars=False):
            self.sys = System(self.basic, (1, 1, 0))
            self.unpart = iit3._compute_distinctions(self.sys)
            self.part = DirectedBipartition(Direction.CAUSE, (0,), (1, 2))

    def time_iit3_evaluate_partition(self) -> None:
        with config.override(**presets.iit3, progress_bars=False):
            iit3.evaluate_partition(self.part, self.sys, self.unpart)

    def time_iit3_sia_basic(self) -> None:
        with config.override(**presets.iit3, progress_bars=False):
            iit3.sia(self.sys)
