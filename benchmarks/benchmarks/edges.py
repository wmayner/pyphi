"""Edge benchmarks: parallelism and cache sensitivity (wall-time only)."""

from __future__ import annotations

from pyphi import config

from ._fixtures import FIXTURES_BY_NAME
from ._fixtures import SCALE_CASES
from ._fixtures import build_system
from ._fixtures import scale_case

# A mid-size fixture: large enough that parallel/cache effects show, small
# enough to stay under the nightly timeout.
_MID = "rule110_iit4_2023"


class ParallelSia:
    params = (True, False)
    param_names = ("parallel",)
    timeout = 600.0
    number = 1

    def setup(self, _parallel: bool) -> None:
        self.fixture = FIXTURES_BY_NAME[_MID]

    def time_sia(self, parallel: bool) -> None:
        with self.fixture.config_context(), config.override(parallel=parallel):
            build_system(self.fixture).sia()


class RepertoireCache:
    params = (True, False)
    param_names = ("warm",)
    timeout = 600.0
    number = 1

    def setup(self, _warm: bool) -> None:
        self.fixture = FIXTURES_BY_NAME[_MID]

    def time_repertoires(self, warm: bool) -> None:
        with self.fixture.config_context(), config.override(cache_repertoires=True):
            system = build_system(self.fixture)
            if warm:
                system.sia()  # prime the repertoire cache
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
