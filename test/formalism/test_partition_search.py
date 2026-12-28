"""Check the ranking of partitions that are evaluated one at a time."""

from __future__ import annotations

import functools
import gc
import math
import weakref
from dataclasses import dataclass
from functools import partial

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import Substrate
from pyphi import System
from pyphi import numerics
from pyphi import partition
from pyphi import resolve_ties
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.formalism import _partition_search
from pyphi.formalism import _queries
from pyphi.formalism._partition_search import _PartitionFold
from pyphi.formalism._ranking import Criterion
from pyphi.formalism._ranking import Evaluated
from pyphi.formalism._ranking import mechanism_criterion
from pyphi.formalism._ranking import ties
from pyphi.formalism.iit3 import _absolute_phi
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget

IIT_4_TIES = partial(ties, error=5e-16)


@dataclass(frozen=True)
class _Partition:
    key: int

    def lex_key(self):
        return self.key


@dataclass(frozen=True, eq=False)
class _Analysis:
    """φ before negative values are set to zero, and its maximum."""

    signed_phi: float
    maximum: float = 1.0
    key: int = 0

    @property
    def partition(self):
        return _Partition(self.key)

    @property
    def phi(self):
        return max(self.signed_phi, 0.0)

    @property
    def signed_normalized_phi(self):
        return self.signed_phi / self.maximum

    @property
    def normalized_phi(self):
        return self.phi / self.maximum


@dataclass(frozen=True, eq=False)
class _IIT3Analysis(_Analysis):
    """Φ of IIT 3.0, which can be negative."""

    @property
    def phi(self):
        return self.signed_phi


def _value(rule, analysis):
    if not isinstance(rule, str):
        return rule(analysis)
    return resolve_ties.phi_object_tie_resolution_strategies[rule](analysis)


def _least(rule, analyses, tied):
    """Return the analyses with the least value of a rule."""
    values = [_value(rule, analysis) for analysis in analyses]
    if rule == "PARTITION_LEX":
        return [a for a, v in zip(analyses, values, strict=True) if v == min(values)]
    same = tied(np.array(values), min(values))
    return [a for a, is_tied in zip(analyses, same, strict=True) if is_tied]


def _assert_ranks(found, analyses, criterion):
    """Compare a result with the definitions, applied to all the partitions."""
    tied = criterion.tied
    first = criterion.rules[0]
    best = analyses
    for rule in criterion.rules:
        best = _least(rule, best, tied)
    reducible = tied(np.array([best[0].phi]), 0.0)[0]
    # One partition is enough to show that φ is zero.
    assert found.ties == tuple(best[:1] if reducible else best)

    others = [a for a in analyses if a is not best[0]]
    if criterion.margin_rule is None or not others:
        assert found.margin is None
    else:
        least = min(a.normalized_phi for a in others)
        same = tied(np.array([least]), best[0].normalized_phi)[0]
        gap = max(0.0, least - best[0].normalized_phi)
        assert found.margin == (0.0 if same else gap)

    closest = _least(first, analyses, tied)
    others = [a for a in analyses if a not in closest]
    if reducible or not others:
        assert found.runner_up is None
        return
    for rule in criterion.rules:
        others = _least(rule, others, tied)
    expected = min(others, key=lambda a: a.key)
    assert found.runner_up.partition == expected.partition
    assert found.runner_up.phi == expected.phi
    assert found.runner_up.gap == _value(first, expected) - _value(first, best[0])
    normalized = isinstance(first, str) and "NORMALIZED" in first
    assert found.runner_up.normalized_phi == (
        expected.normalized_phi if normalized else None
    )


def _in_chunks(analyses, criterion, size):
    """Rank the partitions as several workers do, which each take some of them."""
    fold = _PartitionFold(criterion)
    result = fold.create()
    for start in range(0, len(analyses), size):
        chunk = fold.create()
        for index, analysis in enumerate(analyses[start : start + size], start):
            chunk.add(analysis, index)
        result.merge(chunk.summary())
    return result.finish(complete=True, evaluated=len(analyses))


def _analyses(kind, values):
    return st.lists(
        st.builds(
            kind,
            st.sampled_from(values),
            maximum=st.sampled_from([1.0, 2.0, 4.0]),
            key=st.integers(0, 7),
        ),
        min_size=1,
        max_size=25,
    )


@settings(max_examples=example_budget(200), deadline=None)
@given(
    analyses=_analyses(
        _Analysis,
        # Some of these tie, and some differ by a little more than what ties.
        [
            *(-0.2, -0.2 + 1e-15, -0.05, 0.0, 1e-14, 1e-14 * (1 + 1e-9)),
            *(0.1, 0.1 + 5e-16, 0.1 + 1e-15, 0.1 + 2e-15, 0.2, 0.4),
        ],
    ),
    rules=st.sampled_from(
        [
            ("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"),
            ("NORMALIZED_PHI", "NEGATIVE_PHI"),
            ("NORMALIZED_PHI",),
            ("PHI", "PARTITION_LEX"),
            ("PHI", "NORMALIZED_PHI"),
            ("SIGNED_NORMALIZED_PHI",),
            ("NEGATIVE_PHI",),
        ]
    ),
    size=st.integers(1, 7),
    waiting=st.integers(2, 6),
)
def test_iit4(analyses, rules, size, waiting):
    """It doesn't matter which partitions are compared first, or which are dropped."""
    criterion = Criterion(rules, IIT_4_TIES)
    _assert_ranks(Evaluated(analyses, criterion), analyses, criterion)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_partition_search, "MAX_WAITING", waiting)
        _assert_ranks(_in_chunks(analyses, criterion, size), analyses, criterion)


@settings(max_examples=example_budget(200), deadline=None)
@given(
    analyses=_analyses(
        _IIT3Analysis,
        [
            *(-0.2, -0.1, -1e-7, 0.0, 1e-8, 1e-6, 1e-5),
            *(0.1, 0.1 + 1e-8, 0.1 + 1e-5, 0.3, math.inf),
        ],
    ),
    rules=st.sampled_from(
        [("PHI", "PARTITION_LEX"), ("PHI",), ("NEGATIVE_PHI",), ("PARTITION_LEX",)]
    ),
    size=st.integers(1, 7),
    waiting=st.integers(2, 6),
)
def test_iit3(analyses, rules, size, waiting):
    """The minimum partition has the smallest absolute value of Φ."""
    with config.override(**presets.iit3), pytest.MonkeyPatch.context() as patch:
        criterion = Criterion(
            (_absolute_phi, *rules), numerics.eq_mask, margin_rule=None
        )
        _assert_ranks(Evaluated(analyses, criterion), analyses, criterion)
        patch.setattr(_partition_search, "MAX_WAITING", waiting)
        _assert_ranks(_in_chunks(analyses, criterion, size), analyses, criterion)


@pytest.mark.parametrize(
    ("rules", "expected"),
    [
        (("NORMALIZED_PHI",), [1, 2, 3]),
        (("NORMALIZED_PHI", "NEGATIVE_PHI"), [2, 3]),
        (("NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX"), [3]),
        (("NORMALIZED_PHI", "PHI"), [1]),
        (("PHI",), [1]),
        (("NEGATIVE_PHI",), [0]),
        (("PARTITION_LEX",), [0]),
    ],
)
def test_rules_are_applied_in_order(rules, expected):
    analyses = [
        _Analysis(3.0, 2.0, key=0),
        _Analysis(1.0, 1.0, key=1),
        _Analysis(2.0, 2.0, key=3),
        _Analysis(2.0, 2.0, key=2),
    ]
    found = Evaluated(analyses, Criterion(rules, IIT_4_TIES))
    assert found.minimum.tolist() == expected


def test_a_rule_that_compares_something_else_gives_no_runner_up():
    analyses = [_Analysis(1.0, key=1), _Analysis(2.0, key=0)]
    found = Evaluated(analyses, Criterion(("PARTITION_LEX",), IIT_4_TIES))
    assert found.minimum.tolist() == [1]
    assert found.runner_up is None
    # Normalized φ of the other partition is less.
    assert found.margin == 0


def test_which_values_tie_depends_on_the_version_of_iit():
    """IIT 4.0 distinguishes values that tie at the configured precision."""
    with IIT_4_CONFIG, config.override(precision=6):
        system = System(Substrate(np.full((4, 2), 0.5)), (0, 0))
        of_pair = partial(mechanism_criterion, system, (0,), (0, 1))
        for difference, iit4, iit3 in [(5e-16, 2, 2), (1e-13, 1, 2), (1e-5, 1, 1)]:
            analyses = [_Analysis(0.15), _Analysis(0.15 + difference)]
            assert len(Evaluated(analyses, of_pair(error=5e-16)).ties) == iit4
            assert len(Evaluated(analyses, of_pair()).ties) == iit3


def test_rule_added_by_a_user():
    """It decides between the partitions that tie under the rule before it."""
    strategies = resolve_ties.phi_object_tie_resolution_strategies
    strategies.register("_LARGEST_KEY")(lambda analysis: (-analysis.key, "text"))
    try:
        criterion = Criterion(("PHI", "_LARGEST_KEY"), IIT_4_TIES)
        analyses = [_Analysis(1.0, key=key) for key in (1, 3, 2, 3)]
        analyses.append(_Analysis(2.0, key=9))
        for found in (
            Evaluated(analyses, criterion),
            _in_chunks(analyses, criterion, 2),
        ):
            assert found.ties == (analyses[1], analyses[3])
            assert found.runner_up.partition == analyses[4].partition
    finally:
        del strategies.store["_LARGEST_KEY"]


@pytest.mark.parametrize("kind", ["mechanism", "system"])
def test_only_partitions_that_can_matter_are_kept(kind, monkeypatch):
    """A search holds few analyses at a time, however many partitions there are.

    Every analysis refers to its partition. A weak reference to the partition shows
    whether the search still holds either of them.
    """
    tpm = np.random.default_rng(25).uniform(0.05, 0.95, size=(2**4, 4))
    system = System(Substrate(tpm), (0,) * 4)
    if kind == "mechanism":
        schemes, name, number = partition.partition_types, "JOINT_PARTITION_ALL", 451
        search = partial(
            _queries.find_mip, system, Direction.CAUSE, (0, 1, 2), (0, 1, 2, 3)
        )
    else:
        schemes = partition.system_partition_types
        name, number = "DIRECTED_SET_PARTITION", 150
        search = system.sia

    references: list[weakref.ref] = []
    alive: list[int] = []

    @functools.wraps(schemes[name])
    def watched(*args, partitions=schemes[name], **kwargs):
        for theta in partitions(*args, **kwargs):
            references.append(weakref.ref(theta))
            yield theta
            del theta
            alive.append(sum(ref() is not None for ref in references))

    monkeypatch.setitem(schemes.store, "WATCHED", watched)
    monkeypatch.setattr(_partition_search, "MAX_WAITING", 8)
    level = {"parallel": True, "sequential_threshold": 1, "chunksize": 16}
    with (
        config.override(**presets.iit4_2026, parallel=False, progress_bars=False),
        config.override(
            {f"iit.{kind}_partition_scheme": "WATCHED"}, shortcircuit_sia=False
        ),
    ):
        result = search()
        assert result.phi > 0
        assert len(alive) >= number
        # Up to eight, the last partition and the one that is evaluated.
        assert max(alive) <= 10
        with config.override(
            parallel=True,
            parallel_backend="thread",
            parallel_workers=2,
            parallel_partition_evaluation=level,
            parallel_mechanism_partition_evaluation=level,
        ):
            in_threads = search()
    assert in_threads == result
    assert in_threads.partition_margin == result.partition_margin

    del result, in_threads
    gc.collect()
    assert not any(ref() for ref in references)
