"""Check computed layers against the stored reference, including arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from pyphi.models.cmp import EQUALITY_TOLERANCE

from .fixture import GoldenFixture
from .fixture import deref_array_ref
from .fixture import is_array_ref
from .fixture import load_fixture

# Tolerances for array comparisons. Shared with ``pyphi.models.cmp``'s
# ``numpy_aware_eq`` (the production-side structural-equality comparator)
# so the test-fixture comparator and the model-level ``__eq__`` ask the
# same question: did this value drift by more than float64 op-order noise?
#
# Platform sensitivity note: fixtures committed to the repository were
# generated on macOS aarch64 (Apple Silicon) with Python 3.13.13, NumPy
# 2.4, SciPy 1.17, and pyemd 2.0. Linux x86_64 may produce drift below
# 1e-13 due to BLAS implementation differences (Accelerate vs OpenBLAS)
# and EMD library backend variations. If CI fails on Linux/Windows with
# sub-1e-10 differences and the structural fields (partitions, mechanisms,
# distinction counts) match exactly, raise the constant in ``cmp.py`` and
# document. Differences above 1e-10 should be investigated as potential
# bugs.
RTOL = EQUALITY_TOLERANCE
ATOL = EQUALITY_TOLERANCE

# Every layer compute_all_layers can produce. A fixture is expected to produce
# exactly these minus its skip_layers (plus the substrate hash); asserting the
# set explicitly means a layer that silently disappears from the computed
# output fails loudly instead of just being skipped by the comparison loop.
LAYER_KEYS = frozenset({"repertoires", "mechanism_mips", "sia", "phi_structure"})


def assert_matches_golden(
    fixture: GoldenFixture,
    actual: dict[str, Any],
    actual_arrays: dict[str, np.ndarray],
) -> None:
    """Check every computed layer, including the substrate fingerprint."""
    if not fixture.is_stored:
        raise AssertionError(
            f"No stored golden data for {fixture.name}. "
            "Run with --regenerate-golden to create."
        )
    expected, expected_arrays = load_fixture(fixture)
    # The header fields (fixture_name, schema_version, etc.) are added by
    # store_fixture, not compute_all_layers. Compare only the keys that compute
    # produces.
    compute_keys = set(actual.keys())
    # Guard against a layer silently vanishing from the computed output: the
    # comparison loop below only checks keys that are present, so without this
    # a result that lost a whole section would check fewer things and pass.
    expected_layers = ({"substrate_hash"} | LAYER_KEYS) - fixture.skip_layers
    assert compute_keys == expected_layers, (
        f"{fixture.name}: computed layer set {sorted(compute_keys)} does not "
        f"match the expected layer set {sorted(expected_layers)} "
        f"(skip_layers={sorted(fixture.skip_layers)}). A missing layer means "
        "compute_all_layers stopped producing it; an extra layer must be "
        "added to LAYER_KEYS so it is required from then on."
    )
    for key in compute_keys:
        if key == "substrate_hash":
            assert actual[key] == expected[key], (
                f"Substrate hash mismatch for {fixture.name}: "
                f"actual {actual[key]} vs expected {expected[key]}. "
                "The substrate factory or its data has changed."
            )
            continue
        _compare(
            actual[key],
            expected.get(key),
            actual_arrays,
            expected_arrays,
            f"{fixture.name}.{key}",
        )


def _compare(
    actual: Any,
    expected: Any,
    actual_arrays: dict[str, np.ndarray],
    expected_arrays: dict[str, np.ndarray],
    path: str,
) -> None:
    if expected is None and actual is None:
        return
    if expected is None or actual is None:
        raise AssertionError(
            f"{path}: one is None, other is {type(actual).__name__}/"
            f"{type(expected).__name__}"
        )

    # Array reference: dereference and np.allclose
    if is_array_ref(expected):
        assert is_array_ref(actual), f"{path}: actual is not an array ref ({actual!r})"
        actual_arr = actual_arrays[deref_array_ref(actual)]
        expected_arr = expected_arrays[deref_array_ref(expected)]
        if actual_arr.shape != expected_arr.shape:
            raise AssertionError(
                f"{path}: shape mismatch — actual {actual_arr.shape} vs "
                f"expected {expected_arr.shape}"
            )
        if not np.allclose(actual_arr, expected_arr, rtol=RTOL, atol=ATOL):
            max_diff = float(np.max(np.abs(actual_arr - expected_arr)))
            raise AssertionError(
                f"{path}: array values differ — max abs diff {max_diff:.3e} "
                f"(rtol={RTOL}, atol={ATOL})"
            )
        return

    # Scalar comparison with float tolerance
    if isinstance(expected, float) or isinstance(actual, float):
        if not np.isclose(float(actual), float(expected), rtol=RTOL, atol=ATOL):
            raise AssertionError(
                f"{path}: float mismatch — actual {actual!r} vs expected {expected!r} "
                f"(diff {abs(float(actual) - float(expected)):.3e})"
            )
        return

    # Dict: recurse on each key (union of keys; missing key on either side is a fail)
    if isinstance(expected, dict):
        assert isinstance(actual, dict), (
            f"{path}: type mismatch — actual {type(actual).__name__} vs expected dict"
        )
        all_keys = set(actual.keys()) | set(expected.keys())
        for k in all_keys:
            assert k in actual, f"{path}: key {k!r} missing from actual"
            assert k in expected, f"{path}: key {k!r} missing from expected"
            _compare(
                actual[k], expected[k], actual_arrays, expected_arrays, f"{path}.{k}"
            )
        return

    # List: index-aligned comparison
    if isinstance(expected, list):
        assert isinstance(actual, list), (
            f"{path}: type mismatch — actual {type(actual).__name__} vs expected list"
        )
        if len(actual) != len(expected):
            raise AssertionError(
                f"{path}: length mismatch — actual {len(actual)} "
                f"vs expected {len(expected)}"
            )
        for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
            _compare(a, e, actual_arrays, expected_arrays, f"{path}[{i}]")
        return

    # Default: equality
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"
