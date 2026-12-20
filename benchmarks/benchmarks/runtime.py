"""Execution-runtime benchmarks: cost estimation, caching, and thread dispatch."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

import pyphi
from pyphi import config
from pyphi import examples
from pyphi import parallel
from pyphi.cache.content import ContentCache
from pyphi.conf import presets
from pyphi.cost import estimate_analysis
from pyphi.macro.estimate import estimate_search
from pyphi.macro.search import SearchBounds
from pyphi.scope import CESScope


class _Carrier:
    """Minimal hashable carrier for ContentCache microbenchmarks."""


def _square(x: int) -> int:
    return x * x


def _ring_substrate(n: int) -> pyphi.Substrate:
    factor = np.full((2, 2, 2, 2), 0.5)
    parents = [tuple(sorted({(i - 1) % n, i, (i + 1) % n})) for i in range(n)]
    return pyphi.Substrate.from_factors([factor] * n, parents)


class CostEstimation:
    """Pre-flight workload estimation across dense, sparse, and macro regimes."""

    params = ("dense_10u", "ring_12u", "ring_70u_ub")
    param_names = ("case",)

    def setup(self, case: str) -> None:
        if case == "dense_10u":
            self.substrate = pyphi.Substrate(
                np.full((2**10, 10), 0.5), cm=np.ones((10, 10), dtype=int)
            )
            self.overrides = dict(presets.iit4_2026)
            self.kwargs: dict = {"compute": "full"}
        elif case == "ring_12u":
            self.substrate = _ring_substrate(12)
            self.overrides = dict(presets.iit4_2026)
            self.kwargs = {"compute": "full"}
        else:
            self.substrate = _ring_substrate(70)
            self.overrides = {**presets.iit4_2026, "mip_search": "UPPER_BOUND"}
            self.kwargs = {"compute": "full", "scope": CESScope.up_to_order(2)}

    def time_estimate_analysis(self, _case: str) -> None:
        with config.override(**self.overrides):
            estimate_analysis(self.substrate, **self.kwargs)


class MacroEstimation:
    """Pre-flight grain-search estimation."""

    def setup(self) -> None:
        self.substrate = _ring_substrate(6)
        self.bounds = SearchBounds(max_depth=1, max_constituents=2)

    def time_estimate_search(self) -> None:
        estimate_search(self.substrate, bounds=self.bounds, formalism="IIT_4_0_2026")


class CacheThroughput:
    """Lock-free ContentCache read throughput under 1 and 4 concurrent threads."""

    params = (1, 4)
    param_names = ("threads",)

    def setup(self, _threads: int) -> None:
        self.cache = ContentCache("bench.content")
        self.carrier = _Carrier()
        self.fp = b"bench-fingerprint"
        self.cache.observe(self.carrier, self.fp)
        self.keys = [f"k{i}" for i in range(64)]
        for k in self.keys:
            self.cache.get_or_compute(self.fp, k, lambda v=k: v)

    def time_content_cache_hits(self, threads: int) -> None:
        per_thread = 10_000 // threads
        cache = self.cache
        fp = self.fp
        keys = self.keys

        def worker() -> None:
            for i in range(per_thread):
                cache.get_or_compute(fp, keys[i & 63], lambda: None)

        if threads == 1:
            worker()
        else:
            with ThreadPoolExecutor(max_workers=threads) as pool:
                list(pool.map(lambda _: worker(), range(threads)))


class ParallelDispatch:
    """Reusable ThreadPoolExecutor dispatch latency through map_reduce."""

    params = (64, 512)
    param_names = ("n_items",)

    def setup(self, n_items: int) -> None:
        self.items = list(range(n_items))
        # Warm the reusable 4-worker thread pool once outside the timed loop.
        with config.override(parallel=True, parallel_workers=4, progress_bars=False):
            parallel.map_reduce(
                _square,
                [1, 2, 3, 4],
                parallel=True,
                backend="thread",
                sequential_threshold=1,
                progress=False,
            )

    def time_thread_dispatch(self, _n_items: int) -> None:
        with config.override(parallel=True, parallel_workers=4, progress_bars=False):
            parallel.map_reduce(
                _square,
                self.items,
                parallel=True,
                backend="thread",
                sequential_threshold=1,
                progress=False,
            )


class DiskCacheKey:
    """Deterministic disk-cache key construction cost (with git stamp warm)."""

    def setup(self) -> None:
        from pyphi.cache import disk

        self.system = examples.basic_system()
        self.snap = config.snapshot()
        disk.result_cache_key(self.system, "ces", self.snap)

    def time_result_cache_key(self) -> None:
        from pyphi.cache import disk

        disk.result_cache_key(self.system, "ces", self.snap)
