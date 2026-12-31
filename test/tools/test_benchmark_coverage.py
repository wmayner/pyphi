"""Compare completed ASV cases at the granularity of the parameters."""

from types import SimpleNamespace

import pytest

from scripts.check_benchmarks import coverage
from scripts.check_benchmarks import wheel_extras
from scripts.check_benchmarks import workloads


def _measurements(ref, values):
    return SimpleNamespace(
        env_name="py313",
        commit_hash=ref,
        get_all_result_keys=lambda: ["render", "compute"],
        get_result_params=lambda key: []
        if key == "render"
        else [["2", "3"], ["a", "b"]],
        get_result_value=lambda key, _params: [0] if key == "render" else values,
    )


def test_coverage_includes_zeroes_and_excludes_failed_and_skipped_cases():
    results = [_measurements("head", [None, float("nan"), float("inf"), 0.01])]
    assert workloads(results) == {
        ("py313", "render", ()),
        ("py313", "compute", ("3", "b")),
    }
    assert {"mcp", "emd", "visualize"} <= set(wheel_extras().strip("[]").split(","))


def test_missing_parameter_fails_comparison():
    results = [
        _measurements("old", [1.0] * 4),
        _measurements("new", [1.0, None, 1.0, 1.0]),
    ]
    with pytest.raises(SystemExit, match="1 measurements missing"):
        coverage("old", "new", results)
    coverage("new", "old", results)
    with pytest.raises(SystemExit, match="No successful"):
        coverage("absent", "old", results)
