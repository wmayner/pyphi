"""Benchmarks for configuration, validation, unit labels, and unit factors."""

from __future__ import annotations

import numpy as np

from pyphi import System
from pyphi import config
from pyphi import examples
from pyphi import validate
from pyphi.conf import _helpers
from pyphi.conf import presets
from pyphi.conf.constraints import check_config_constraints
from pyphi.conf.infrastructure import InfrastructureConfig
from pyphi.core._unit_factors import build_unit_factors
from pyphi.labels import UnitLabels


class ConfigOverrides:
    """Scoped override, layer instantiation, and cross-field constraint throughput."""

    def setup(self) -> None:
        # Warm lazy registry imports outside timed methods.
        check_config_constraints(config)

    def time_override_infra_two_flags(self) -> None:
        with config.override(progress_bars=False, parallel=False):
            pass

    def time_override_precision(self) -> None:
        with config.override(precision=6):
            pass

    def time_override_preset_iit3(self) -> None:
        with config.override(**presets.iit3):
            pass

    def time_override_preset_iit4_2023(self) -> None:
        with config.override(**presets.iit4_2023):
            pass

    def time_check_config_constraints(self) -> None:
        check_config_constraints(config)

    def time_infrastructure_config_init(self) -> None:
        InfrastructureConfig()


class ConfigSnapshotsAndHelpers:
    """Snapshot diff/export and parallel-kwarg validation helpers."""

    def setup(self) -> None:
        self.snap = config.snapshot()
        with config.override(precision=6, progress_bars=False):
            self.other_snap = config.snapshot()
        self.opt = config.infrastructure.parallel_partition_evaluation
        self.valid_kwargs = {"parallel": False, "progress": False, "chunksize": 4}

    def time_snapshot_diff_equal(self) -> None:
        self.snap.diff(self.snap)

    def time_snapshot_diff_changed(self) -> None:
        self.snap.diff(self.other_snap)

    def time_snapshot_as_overrides(self) -> None:
        self.snap.as_overrides()

    def time_parallel_kwargs(self) -> None:
        _helpers.parallel_kwargs(self.opt, progress=False)

    def time_reject_unknown_kwargs(self) -> None:
        _helpers.reject_unknown_kwargs("bench", self.valid_kwargs)


class LabelsValidationAndUnits:
    """UnitLabels lookups, connectivity validation, and unit-factor construction."""

    def setup(self) -> None:
        self.ul100 = UnitLabels(tuple(f"u{i}" for i in range(100)), tuple(range(100)))
        self.cm32_bool = np.ones((32, 32), dtype=bool)
        sub = examples.rule154_substrate()
        self.sys5 = System(sub, (0,) * sub.size)

    def time_unit_labels_contains_100u(self) -> None:
        _ = "missing" in self.ul100

    def time_connectivity_matrix_32x32_bool(self) -> None:
        validate.connectivity_matrix(self.cm32_bool)

    def time_build_unit_factors_5u(self) -> None:
        s = self.sys5
        build_unit_factors(
            s.cause_marginal,
            s.effect_marginal,
            s.cm,
            s.state,
            s.unit_indices,
        )
