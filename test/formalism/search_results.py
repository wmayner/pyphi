"""Comparison of the results that different searches find."""

import numpy as np
import pytest

from pyphi import serialize
from pyphi.formalism._partition_search import combine_ranges
from pyphi.formalism._partition_search import evaluate_range

VALUES = ("phi", "normalized_phi", "signed_phi", "signed_normalized_phi")


def assert_same_margin(actual, expected):
    """Compare two margins up to rounding."""
    if actual is None or expected is None:
        assert actual is expected
    else:
        assert float(actual) == pytest.approx(float(expected), rel=1e-12, abs=1e-14)


def assert_same_value(actual, expected):
    """Compare two values of φ over a partition up to rounding.

    Rounding can't change whether such a value is zero, or its sign.
    """
    assert_same_margin(actual, expected)
    if actual is not None:
        assert np.sign(float(actual)) == np.sign(float(expected))


def _assert_same_minimum(actual, expected, ties):
    """Compare the minimum partition, all that tie with it, and φ over them."""
    for name in VALUES:
        assert_same_value(getattr(actual, name, None), getattr(expected, name, None))
    assert actual.partition == expected.partition
    assert [tie.partition for tie in getattr(actual, ties)] == [
        tie.partition for tie in getattr(expected, ties)
    ]


def assert_same_runner_up(actual, expected):
    """Check that two runners-up have the same partition, and φ up to rounding."""
    if actual is None or expected is None:
        assert actual is expected
        return
    assert actual.partition == expected.partition
    for name in ("phi", "normalized_phi", "gap"):
        assert_same_value(getattr(actual, name), getattr(expected, name))


def assert_same_mip(actual, expected, *, same_zero=True):
    """Check that two analyses of a mechanism over a purview agree.

    Any partition over which φ is 0 shows that the mechanism is reducible. Unless
    ``same_zero`` is set, the two may report different ones, and no margin if they
    stopped there.
    """
    assert (actual.direction, actual.mechanism, actual.purview) == (
        expected.direction,
        expected.mechanism,
        expected.purview,
    )
    assert len(actual.state_ties) == len(expected.state_ties)
    pairs = [(actual, expected)]
    pairs.extend(zip(actual.state_ties, expected.state_ties, strict=True))
    for one, other in pairs:
        if other.specified_state is None:
            assert one.specified_state is None
        else:
            assert one.specified_state.state == other.specified_state.state
        if same_zero or other.phi > 0:
            _assert_same_minimum(one, other, "partition_ties")
        else:
            assert one.phi == other.phi == 0
            assert len(one.partition_ties) == len(other.partition_ties) == 1
            if one.partition_margin is None or other.partition_margin is None:
                continue
        assert_same_value(one.partition_margin, other.partition_margin)


def assert_same_mice(actual, expected, *, same_zero=True):
    """Check that two causes or effects agree, with all purviews that tie."""
    if not (same_zero or expected.phi > 0):
        assert actual.phi == expected.phi == 0
        return
    assert [tie.purview for tie in actual.purview_ties or ()] == [
        tie.purview for tie in expected.purview_ties or ()
    ]
    assert_same_margin(actual.purview_margin, expected.purview_margin)
    assert_same_margin(actual.state_margin, expected.state_margin)
    assert_same_mip(actual, expected, same_zero=same_zero)


def assert_same_sia(actual, expected, *, same_zero=True):
    """Check that two analyses of a system agree, with the runner-up.

    Unless ``same_zero`` is set, they may report different partitions if φ is 0, as in
    :func:`assert_same_mip`.
    """
    if not (same_zero or expected.phi > 0):
        assert actual.phi == expected.phi == 0
        assert len(actual.ties) == len(expected.ties) == 1
        if None not in (actual.partition_margin, expected.partition_margin):
            assert_same_value(actual.partition_margin, expected.partition_margin)
        return
    _assert_same_minimum(actual, expected, "ties")
    assert_same_value(
        getattr(actual, "partition_margin", None),
        getattr(expected, "partition_margin", None),
    )
    assert_same_runner_up(
        getattr(actual, "runner_up", None), getattr(expected, "runner_up", None)
    )


def divided(query, level, *starts):
    """Make a query as a campaign does if it divides the partitions among tasks.

    One range of partitions begins at each of ``starts`` and ends at the next one. What
    a range returns is saved and loaded before the results are combined.
    """
    outcomes = [
        evaluate_range(query, level, bounds)
        for bounds in zip(starts, (*starts[1:], None), strict=True)
    ]
    return combine_ranges(query, level, serialize.loads(serialize.dumps(outcomes)))
