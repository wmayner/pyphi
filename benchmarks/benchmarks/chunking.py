"""Wall time for cost-balanced chunking of heterogeneous relations.

``RelationsParallel`` exercises size-based packing and the ``num_workers``
minimum chunk count. Compare revisions with ``asv continuous BASE HEAD``.
The worker must be importable in loky processes, so this benchmark uses
PyPhi's relation worker.
"""

from __future__ import annotations

from pyphi import config
from pyphi.relations import concrete_relations

from ._fixtures import FIXTURES_BY_NAME
from ._fixtures import build_system


class RelationsParallel:
    """Heterogeneous parallel relations workload."""

    timeout = 600.0
    number = 1

    def setup(self) -> None:
        self.fixture = FIXTURES_BY_NAME["rule110_iit4_2023"]
        with (
            self.fixture.config_context(),
            config.override(parallel=False, progress_bars=False),
        ):
            self.distinctions = build_system(self.fixture).ces().distinctions

    def time_relations(self) -> None:
        with (
            self.fixture.config_context(),
            config.override(
                parallel=True,
                progress_bars=False,
                relation_computation="CONCRETE",
                parallel_relation_evaluation={
                    **config.infrastructure.parallel_relation_evaluation,
                    "parallel": True,
                    "sequential_threshold": 1,
                },
            ),
        ):
            concrete_relations(self.distinctions)
