"""Edge benchmarks: parallelism and cache sensitivity (wall-time only)."""

from __future__ import annotations

import pyphi
from pyphi import config

from ._fixtures import FIXTURES_BY_NAME
from ._fixtures import SCALE_CASES
from ._fixtures import build_system
from ._fixtures import scale_case

# A mid-size fixture: large enough that parallel/cache effects show, small
# enough to stay under the nightly timeout.
_MID = "rule110_iit4_2023"


class ParallelSia:
    """Parallel vs sequential enumerated system-partition sweep.

    Uses ``EDGE_CUT_BIDIRECTIONAL`` (1,024 partitions on 5 units) so the
    benchmark actually dispatches ``parallel_partition_evaluation`` through
    :func:`pyphi.parallel.map_reduce` rather than running the single-threaded
    tabulated kernel.
    """

    params = (True, False)
    param_names = ("parallel",)
    timeout = 600.0
    number = 1

    def setup(self, _parallel: bool) -> None:
        self.fixture = FIXTURES_BY_NAME[_MID]

    def time_sia(self, parallel: bool) -> None:
        with (
            self.fixture.config_context(),
            config.override(
                parallel=parallel,
                progress_bars=False,
                shortcircuit_sia=False,
                system_partition_scheme="EDGE_CUT_BIDIRECTIONAL",
            ),
        ):
            build_system(self.fixture).sia()


class ParallelCes:
    """Parallel vs sequential cause-effect structure under default IIT 4.0."""

    params = (True, False)
    param_names = ("parallel",)
    timeout = 600.0
    number = 1

    def setup(self, _parallel: bool) -> None:
        self.fixture = FIXTURES_BY_NAME[_MID]

    def time_ces(self, parallel: bool) -> None:
        with (
            self.fixture.config_context(),
            config.override(parallel=parallel, progress_bars=False),
        ):
            build_system(self.fixture).ces()


class RepertoireCache:
    """Warm vs cold repertoire lookup throughput.

    Cache priming runs in :meth:`setup` so :meth:`time_repertoires` measures
    only the repertoire evaluations themselves.
    """

    params = (True, False)
    param_names = ("warm",)
    timeout = 600.0
    number = 1

    def setup(self, warm: bool) -> None:
        self.fixture = FIXTURES_BY_NAME[_MID]
        pyphi.cache.clear_all()
        with (
            self.fixture.config_context(),
            config.override(cache_repertoires=True, parallel=False, progress_bars=False),
        ):
            self.system = build_system(self.fixture)
            if warm:
                for mechanism in self.system.node_indices:
                    for purview in self.system.node_indices:
                        self.system.cause_repertoire((mechanism,), (purview,))
                        self.system.effect_repertoire((mechanism,), (purview,))

    def time_repertoires(self, _warm: bool) -> None:
        with (
            self.fixture.config_context(),
            config.override(cache_repertoires=True, parallel=False, progress_bars=False),
        ):
            system = self.system
            for mechanism in system.node_indices:
                for purview in system.node_indices:
                    system.cause_repertoire((mechanism,), (purview,))
                    system.effect_repertoire((mechanism,), (purview,))


class Scale:
    params = SCALE_CASES
    param_names = ("workload",)
    number = 1
    repeat = (1, 5, 30.0)

    def setup(self, workload: str) -> None:
        self.compute = scale_case(workload)

    def time_compute(self, _workload: str) -> None:
        self.compute()
