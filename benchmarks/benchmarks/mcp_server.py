"""Benchmarks for the PyPhi MCP server hot paths and reference loading."""

from __future__ import annotations

import numpy as np

import pyphi
from pyphi.mcp import _inspect
from pyphi.mcp import _summaries
from pyphi.mcp import content
from pyphi.mcp.registry import Registry


class MCPRegistry:
    """Bounded LRU handle store add, deduplication find, and eviction."""

    def setup(self) -> None:
        self.reg = Registry(
            prefix="res",
            noun="result",
            argument="result_ref",
            hint="Run analyze first.",
            recover="Recompute it with",
            limit=64,
            variable="PYPHI_MCP_MAX_RESULTS",
        )
        for i in range(64):
            self.reg.add(i, f"call({i})", key=("k", i))

    def time_find_hit_64(self) -> None:
        self.reg.find(("k", 32))

    def time_add_with_eviction_64(self) -> None:
        self.reg.add(0, "call(evict)")


class MCPSummariesAndContent:
    """Substrate summaries (including >63u sparse), explain/diff, and content."""

    def setup(self) -> None:
        t = np.full((2, 2), 0.5)
        self.sub4 = pyphi.Substrate.from_factors(
            [t] * 4, [((i - 1) % 4,) for i in range(4)]
        )
        self.sub8 = pyphi.Substrate.from_factors(
            [t] * 8, [((i - 1) % 8,) for i in range(8)]
        )
        self.sub65 = pyphi.Substrate.from_factors(
            [t] * 65, [((i - 1) % 65,) for i in range(65)]
        )
        basic = pyphi.examples.basic_substrate()
        with pyphi.config.override(**pyphi.iit4_2023, progress_bars=False):
            self.analysis_a = pyphi.analyze(basic, (1, 1, 0))
            self.analysis_b = pyphi.analyze(basic, (1, 0, 0))
        self.delta = self.analysis_a.diff(self.analysis_b)

    def time_substrate_summary_4u(self) -> None:
        _summaries.substrate_summary(self.sub4)

    def time_substrate_summary_8u(self) -> None:
        _summaries.substrate_summary(self.sub8)

    def time_substrate_summary_65u_sparse(self) -> None:
        _summaries.substrate_summary(self.sub65)

    def time_result_summary_analysis(self) -> None:
        _summaries.result_summary(self.analysis_a)

    def time_explain_payload_analysis(self) -> None:
        _summaries.explain_payload(self.analysis_a, "")

    def time_diff_payload_analysis(self) -> None:
        _summaries.diff_payload(self.delta, result_ref="res1", reused=False, path="")

    def time_resolve_path_distinction(self) -> None:
        _inspect.resolve_path(self.analysis_a, "ces.distinctions[0].cause")

    def time_load_configuration_reference(self) -> None:
        content.load("configuration")
