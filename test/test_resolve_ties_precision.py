"""Precision-awareness of the resolve_ties selection engine.

Ordinary tolerant comparisons cluster float differences at the configured
``precision``. IIT 4.0 partitions keep exact zero strictly separated from
every nonzero score and treat nonzero scores within ``REL_TIE_TOL`` (1e-14)
as tied, refining from the original probabilities when a fixed-state law is
available.
"""

import itertools
from dataclasses import dataclass
from dataclasses import field

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import resolve_ties
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget


@dataclass(frozen=True)
class FakePartition:
    key: bytes

    def lex_key(self):
        return self.key


@dataclass(frozen=True)
class FakeMIP:
    phi: float
    normalized_phi: float
    partition: FakePartition
    purview: tuple = field(default=(0,))


NOISE = 5.6e-16  # observed binary64 representation gap (rel ~3.7e-15 on 0.15)
SEPARABLE = 1e-13  # outside IIT 4.0 REL_TIE_TOL (1e-14), inside IIT 3.0 tol


def _mips(*specs):
    """Build FakeMIPs from (phi, normalized_phi, lexbyte) triples."""
    return [
        FakeMIP(phi=p, normalized_phi=n, partition=FakePartition(bytes([b])))
        for p, n, b in specs
    ]


class TestResolveClustering:
    def test_partition_precision_depends_on_formalism(self):
        # Sub-1e-14 relative noise ties under both IIT 3.0 and IIT 4.0.
        a, b = _mips((0.3, 0.15, 1), (0.3 + NOISE, 0.15 + NOISE, 2))
        with IIT_3_CONFIG:
            assert set(resolve_ties.partitions([a, b], strategy="PHI")) == {a, b}
        with IIT_4_CONFIG:
            assert set(resolve_ties.partitions([a, b])) == {a, b}
        # A gap outside REL_TIE_TOL (1e-14) separates under IIT 4.0 even while
        # IIT 3.0's coarser precision=6 tolerance still treats it as tied.
        a2, c = _mips((0.3, 0.15, 1), (0.3 + SEPARABLE, 0.15 + SEPARABLE, 2))
        with IIT_3_CONFIG:
            assert set(resolve_ties.partitions([a2, c], strategy="PHI")) == {a2, c}
        with IIT_4_CONFIG:
            assert list(resolve_ties.partitions([a2, c])) == [a2]

    def test_genuine_difference_still_selects(self):
        a, b = _mips((0.3, 0.15, 1), (0.4, 0.2, 2))
        survivors = list(resolve_ties.partitions([a, b]))
        assert survivors == [a]  # min normalized_phi

    def test_small_normalized_advantage_precedes_larger_raw_loss(self):
        # Outside REL_TIE_TOL: smaller normalized loss beats larger raw loss.
        a, b = _mips((0.5, 0.15 + SEPARABLE, 1), (0.2, 0.15, 2))
        with IIT_4_CONFIG:
            assert list(resolve_ties.partitions([a, b])) == [b]
        # Inside REL_TIE_TOL: normalized scores tie, so larger raw loss wins.
        a_tie, b_tie = _mips((0.5, 0.15 + NOISE, 1), (0.2, 0.15, 2))
        with IIT_4_CONFIG:
            assert list(resolve_ties.partitions([a_tie, b_tie])) == [a_tie]

    def test_permutation_invariance_exhaustive(self):
        mips = _mips(
            (0.3, 0.15, 1),
            (0.3 + NOISE, 0.15 + NOISE, 2),
            (0.3 - NOISE, 0.15 - NOISE, 3),
            (0.7, 0.4, 4),
        )
        results = {
            frozenset(resolve_ties.partitions(list(perm)))
            for perm in itertools.permutations(mips)
        }
        assert len(results) == 1

    def test_integer_keys_compare_exactly(self):
        # PURVIEW_SIZE is an int key; exact comparison, no tolerance.
        a = FakeMIP(0.3, 0.15, FakePartition(b"\x01"), purview=(0,))
        b = FakeMIP(0.3, 0.15, FakePartition(b"\x02"), purview=(0, 1))
        survivors = list(resolve_ties.resolve([a, b], ["PURVIEW_SIZE"], operation=max))
        assert survivors == [b]


class TestCascadeClustering:
    def test_apply_level_clusters_float_keys(self):
        a, b = _mips((0.3, 0.15, 1), (0.3 + NOISE, 0.15, 2))
        level = resolve_ties.CascadeLevel(
            postulate="Integration", op="argmax", key=lambda m: m.phi
        )
        assert set(resolve_ties._apply_level([a, b], level)) == {a, b}

    def test_apply_level_exact_for_bytes(self):
        a, b = _mips((0.3, 0.15, 1), (0.3, 0.15, 2))
        level = resolve_ties.CascadeLevel(
            postulate="Determinism",
            op="argmin",
            key=lambda m: m.partition.lex_key(),
        )
        assert resolve_ties._apply_level([a, b], level) == (a,)


@settings(max_examples=example_budget(200), deadline=None)
@given(
    base=st.floats(min_value=0.01, max_value=10.0, allow_nan=False),
    n_twins=st.integers(min_value=2, max_value=5),
    n_others=st.integers(min_value=0, max_value=4),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_property_twins_always_coselected(base, n_twins, n_others, seed):
    """Candidates perturbed by sub-tolerance noise are always co-selected,
    under every input permutation (sampled)."""
    import random

    rng = random.Random(seed)
    twins = [
        FakeMIP(
            phi=base + i * NOISE,
            normalized_phi=(base + i * NOISE) / 2,
            partition=FakePartition(bytes([i])),
        )
        for i in range(n_twins)
    ]
    others = [
        FakeMIP(
            phi=base + 1.0 + j,
            normalized_phi=(base + 1.0 + j) / 2,
            partition=FakePartition(bytes([100 + j])),
        )
        for j in range(n_others)
    ]
    pool = twins + others
    rng.shuffle(pool)
    with IIT_3_CONFIG:
        survivors = set(resolve_ties.partitions(pool, strategy="PHI"))
    assert survivors == set(twins)  # twins are the min tier, all co-selected


@dataclass(frozen=True)
class FakeAcRIA:
    alpha: float
    purview: tuple
    partition: FakePartition


class TestAcCascades:
    def test_causal_link_tie_clusters_alpha(self):
        # Two purviews with alpha equal up to noise: both must appear in
        # the tied set (over-determination), not one silently dropped.
        a = FakeAcRIA(0.2, (0,), FakePartition(b"\x01"))
        b = FakeAcRIA(0.2 + NOISE, (1,), FakePartition(b"\x02"))
        ctx = resolve_ties.ResolutionContext(max_escalation_level="Determinism")
        outcome = resolve_ties.resolve_ac_causal_link_tie([a, b], context=ctx)
        assert set(outcome.tied_set) == {a, b}

    def test_partition_tie_escalates_to_determinism_on_noise_tie(self):
        # |alpha| tied up to noise -> the cascade must reach the
        # Determinism (lex) level instead of resolving on the noise.
        a = FakeAcRIA(0.2, (0,), FakePartition(b"\x02"))
        b = FakeAcRIA(0.2 + NOISE, (0,), FakePartition(b"\x01"))
        ctx = resolve_ties.ResolutionContext(max_escalation_level="Determinism")
        outcome = resolve_ties.resolve_ac_partition_tie([a, b], context=ctx)
        assert outcome.resolved is b  # lex-smallest partition
        assert set(outcome.tied_set) == {a, b}


class TestMixedIntegerAndFloatKeys:
    """A key that is an exact zero often arrives as the integer ``0`` (a sum
    over no terms, a clamped value) beside float keys that carry rounding
    noise. Whether keys tie must not depend on which of them happens to be
    the extremum, nor on its type."""

    def test_integer_extremum_ties_float_keys_within_tolerance(self):
        objects = ["a", "b", "c"]
        keys = [0, NOISE, 0.5]
        assert resolve_ties._tied_with_extremum(objects, keys, min(keys)) == (
            "a",
            "b",
        )

    def test_float_extremum_ties_integer_keys_within_tolerance(self):
        objects = ["a", "b", "c"]
        keys = [-NOISE, 0, 0.5]
        assert resolve_ties._tied_with_extremum(objects, keys, min(keys)) == (
            "a",
            "b",
        )

    def test_result_does_not_depend_on_order(self):
        objects = ("a", "b", "c")
        keys = (0, NOISE, 0.5)
        for order in itertools.permutations(range(3)):
            shuffled_objects = [objects[i] for i in order]
            shuffled_keys = [keys[i] for i in order]
            tied = resolve_ties._tied_with_extremum(
                shuffled_objects, shuffled_keys, min(shuffled_keys)
            )
            assert set(tied) == {"a", "b"}

    def test_numpy_scalars_follow_the_same_rule(self):
        import numpy as np

        objects = ["a", "b", "c"]
        keys = [np.int64(0), np.float64(NOISE), np.float64(0.5)]
        assert resolve_ties._tied_with_extremum(objects, keys, min(keys)) == (
            "a",
            "b",
        )

    def test_integer_keys_alone_compare_exactly(self):
        # As floats these two integers are equal within tolerance; as
        # integers (counts, sizes) they are different keys.
        objects = ["a", "b"]
        keys = [10**20, 10**20 + 1]
        assert resolve_ties._tied_with_extremum(objects, keys, min(keys)) == ("a",)

    def test_non_numeric_keys_compare_exactly(self):
        objects = ["a", "b", "c"]
        keys = [b"\x01", b"\x01", b"\x02"]
        assert resolve_ties._tied_with_extremum(objects, keys, min(keys)) == (
            "a",
            "b",
        )
        tuple_keys = [(0, 1), (0, 1), (0, 2)]
        assert resolve_ties._tied_with_extremum(
            objects, tuple_keys, min(tuple_keys)
        ) == ("a", "b")

    def test_selection_with_an_integer_zero_phi(self):
        # A literal zero always beats a positive partition loss.
        a, b = _mips((0, 0, 1), (NOISE, NOISE, 2))
        for candidates in ([a, b], [b, a]):
            with IIT_4_CONFIG:
                assert list(resolve_ties.partitions(candidates)) == [a]
