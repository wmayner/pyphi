"""Benchmarks for applying scientific settings and reusing analysis results."""

from __future__ import annotations

from contextlib import ExitStack

from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import iit4_2026


class AnalysisSettings:
    """Keep the same warm two-unit system for fresh and reused structures."""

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
        self.system = System(
            examples.iit4_2023_fig1a_substrate(), (0, 1, 1), subset=(0, 1)
        )
        self.sia = self.system.sia()
        self.distinctions = self.system.distinctions()

    def teardown(self) -> None:
        self.context.close()

    def time_replay_config(self) -> None:
        with config.override(self.sia.config):
            pass

    def time_replay_with_edit(self) -> None:
        with config.override(self.sia.config, precision=11):
            pass

    def time_sia_override(self) -> None:
        self.system.sia(system_measure="GENERALIZED_INTRINSIC_DIFFERENCE")

    def time_ces(self) -> None:
        self.system.ces()

    def time_reuse_sia_and_distinctions(self) -> None:
        self.system.ces(sia=self.sia, distinctions=self.distinctions)


class StateEscalation:
    """Capped Integration tie in a noisy XOR circuit, resolved by Composition."""

    def setup(self) -> None:
        import numpy as np

        from pyphi import Substrate

        states = (np.arange(8)[:, None] >> np.arange(3)) & 1
        xor = (states.sum(axis=1, keepdims=True) - states) % 2
        self.system = System(Substrate(np.where(xor, 0.85, 0.15)), (0, 0, 0))
        self.context = ExitStack()
        self.context.enter_context(
            config.override(
                **iit4_2026,
                parallel=False,
                progress_bars=False,
                disk_cache_results=False,
            )
        )

    def teardown(self) -> None:
        self.context.close()

    def time_sia(self) -> None:
        self.system.sia()

    def time_ces(self) -> None:
        self.system.ces()
