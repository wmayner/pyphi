"""How PyPhi chooses between states and between purviews, and the rules it can use."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import config
from pyphi import resolve_ties
from pyphi.direction import Direction
from pyphi.exceptions import ConfigurationError
from pyphi.models.partitions import DirectedBipartition
from pyphi.models.partitions import EdgeCut
from pyphi.models.partitions import NullCut
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.hypothesis_utils import example_budget

NOISE = 5.6e-16
"""A rounding error that occurs in φ."""


class DummyPhiObject:
    def __init__(self, phi, purview, normalized_phi=None):
        self.phi = phi
        self.purview = purview
        self.normalized_phi = phi if normalized_phi is None else normalized_phi

    def __bool__(self):
        return self.phi > 0


@pytest.mark.parametrize("kind", ["state", "mip", "purview", "sia"])
@pytest.mark.parametrize("value", [[], "NONE", ["NONE"], ["PHI", "NONE"]])
def test_every_rule_has_to_compare_something(kind, value):
    """Without a rule, the first candidate would be taken instead of the best."""
    option = f"{kind}_tie_resolution"
    with pytest.raises(ConfigurationError, match=option) as raised:
        config[f"iit.{option}"] = value
    for rule in resolve_ties.phi_object_tie_resolution_strategies:
        assert repr(rule) in str(raised.value)


def test_candidates_with_the_largest_value_are_kept():
    low = DummyPhiObject(1.0, (0,))
    high_a = DummyPhiObject(2.0, (0, 1))
    high_b = DummyPhiObject(2.0, (1, 2))
    assert resolve_ties.resolve([low, high_a, high_b], "PHI") == (high_a, high_b)
    with pytest.raises(ValueError, match="empty"):
        resolve_ties.resolve([], "PHI")


def test_each_rule_decides_between_what_ties_under_the_one_before():
    larger = DummyPhiObject(1.0, (0, 1))
    smaller = DummyPhiObject(1.0, (0,))
    lower = DummyPhiObject(0.5, ())
    rules = ["PHI", "NEGATIVE_PURVIEW_SIZE"]
    assert resolve_ties.resolve([larger, smaller, lower], rules) == (smaller,)


@pytest.mark.parametrize("kind", ["state", "purview"])
def test_configured_rules_are_the_default(kind):
    larger = DummyPhiObject(1.0, (0, 1))
    smaller = DummyPhiObject(1.0, (0,))
    choose = getattr(resolve_ties, f"{kind}s")
    for rules, expected in [
        ("PHI", (larger, smaller)),
        (["PHI", "PURVIEW_SIZE"], (larger,)),
        (["PHI", "NEGATIVE_PURVIEW_SIZE"], (smaller,)),
    ]:
        with config.override({f"iit.{kind}_tie_resolution": rules}):
            assert choose([larger, smaller]) == expected


def test_one_purview_is_reported_if_phi_is_zero():
    first, second = DummyPhiObject(0.0, (0,)), DummyPhiObject(0.0, (1,))
    with IIT_4_CONFIG:
        assert resolve_ties.purviews([first, second]) == (first,)
        assert resolve_ties.states([first, second]) == (first, second)


@pytest.mark.parametrize("rule", ["PHI", "NORMALIZED_PHI"])
def test_positive_phi_beats_zero_only_in_iit4(rule):
    zero, tiny = DummyPhiObject(0.0, (0,)), DummyPhiObject(1e-9, (1,))
    for candidates in ([zero, tiny], [tiny, zero]):
        with IIT_4_CONFIG:
            assert resolve_ties.resolve(candidates, rule) == (tiny,)
        with IIT_3_CONFIG:
            assert resolve_ties.resolve(candidates, rule) == tuple(candidates)


@settings(max_examples=example_budget(100), deadline=None)
@given(
    base=st.floats(min_value=0.01, max_value=10.0),
    n_tied=st.integers(min_value=2, max_value=5),
    n_others=st.integers(min_value=0, max_value=4),
    data=st.data(),
)
def test_rounding_and_order_do_not_decide(base, n_tied, n_others, data):
    tied = [DummyPhiObject(base + i * NOISE, (i,)) for i in range(n_tied)]
    others = [DummyPhiObject(base - i * 1e-4, (9,)) for i in range(1, n_others + 1)]
    candidates = data.draw(st.permutations(tied + others))
    with config.override(precision=6):
        assert set(resolve_ties.resolve(candidates, "PHI")) == set(tied)


class TestTiedKeys:
    """What rules compare can be numbers of different types, or something else.

    An exact zero is often the integer 0, next to floats with a rounding error.
    """

    @pytest.mark.parametrize(
        ("keys", "expected"),
        [
            # The extremum can be the integer or a float.
            ([0, NOISE, 0.5], "ab"),
            ([-NOISE, 0, 0.5], "ab"),
            ([np.int64(0), np.float64(NOISE), np.float64(0.5)], "ab"),
            # As floats these numbers would be equal.
            ([10**20, 10**20 + 1], "a"),
            ([b"\x01", b"\x01", b"\x02"], "ab"),
            ([(0, 1), (0, 1), (0, 2)], "ab"),
        ],
    )
    def test_which_objects_tie(self, keys, expected):
        for order in itertools.permutations(range(len(keys))):
            objects = ["abc"[i] for i in order]
            shuffled = [keys[i] for i in order]
            tied = resolve_ties._tied_with_extremum(objects, shuffled, min(shuffled))
            assert set(tied) == set(expected)


def test_lex_key_nullcut_is_empty_bytes():
    null = NullCut(indices=(0, 1, 2))
    assert null.lex_key() == b""


def test_lex_key_directed_bipartition_encodes_severed_edge():
    """A 3-node EFFECT bipartition severing 1→2 has a 1 at row 1 col 2."""
    sp = DirectedBipartition(Direction.EFFECT, (1,), (2,))
    expected = np.zeros((3, 3), dtype=np.uint8)
    expected[1, 2] = 1
    assert sp.lex_key() == expected.tobytes()


def test_lex_key_equivalent_partitions_compare_equal():
    """Two partitions inducing the same edge cut compare equal under lex_key.

    A 3-node EFFECT bipartition severing 1→2 has cut_matrix
    [[0,0,0],[0,0,1],[0,0,0]]; an EdgeCut with the same matrix on the
    same node set must produce the same lex_key.
    """
    bp = DirectedBipartition(Direction.EFFECT, (1,), (2,))
    matrix = bp.cut_matrix(3)
    ec = EdgeCut(unit_indices=(0, 1, 2), cut_matrix=matrix)
    assert bp.lex_key() == ec.lex_key()


def test_lex_key_distinct_partitions_compare_distinct():
    sp_a = DirectedBipartition(Direction.EFFECT, (1,), (2,))
    sp_b = DirectedBipartition(Direction.EFFECT, (0,), (2,))
    assert sp_a.lex_key() != sp_b.lex_key()


def test_lex_key_complete_edge_cut_is_all_ones():
    """TotalCut severs every connection — key is an all-ones matrix."""
    from pyphi.models.partitions import TotalCut

    cec = TotalCut(unit_indices=(0, 1, 2))
    expected = np.ones((3, 3), dtype=np.uint8).tobytes()
    assert cec.lex_key() == expected


def test_lex_key_directed_set_partition_matches_induced_cut():
    """DirectedSetPartition lex_key encodes the same cut as its cut_matrix."""
    from pyphi.models.partitions import DirectedSetPartition

    # Build a 3-node partition with parts [[0], [1, 2]]; sever 0→1 and 0→2.
    unit_indices = (0, 1, 2)
    cut_mat = np.zeros((3, 3), dtype=int)
    cut_mat[0, 1] = 1
    cut_mat[0, 2] = 1
    sp = DirectedSetPartition(
        unit_indices=unit_indices,
        cut_matrix=cut_mat,
        set_partition=[[0], [1, 2]],
    )
    expected = sp.cut_matrix(3).astype(np.uint8)
    assert sp.lex_key() == expected.tobytes()


def test_partition_lex_strategy_returns_partition_bytes():
    cut = DirectedBipartition(Direction.EFFECT, (1,), (2,))
    value = resolve_ties.phi_object_tie_resolution_strategies["PARTITION_LEX"]
    assert value(SimpleNamespace(partition=cut)) == cut.lex_key()


def test_iit3_sia_consults_sia_tie_resolution():
    """Six partitions of this system tie, so the rule is looked up."""
    from pyphi import examples
    from pyphi.conf import presets

    with (
        config.override(**presets.iit3),
        config.override(sia_tie_resolution=["NOT_A_RULE"], validate_config=False),
        pytest.raises(KeyError, match="NOT_A_RULE"),
    ):
        examples.xor_system().sia()


def test_iit3_default_sia_tie_resolution_is_phi_partition_lex():
    """presets.iit3's sia_tie_resolution is ("PHI", "PARTITION_LEX")."""
    from pyphi.conf import presets

    assert presets.iit3["iit"].sia_tie_resolution == ("PHI", "PARTITION_LEX")


def test_iit3_find_mip_consults_mip_tie_resolution():
    """The IIT 3.0 mechanism MIP selection routes through
    resolve_ties.partitions and consults
    config.formalism.iit.mip_tie_resolution.

    Unregistered names are now rejected eagerly at configuration time, so
    the probe registers a temporary strategy that raises a distinctive
    error when invoked; the config validates, and the error proves the
    selection consulted the configured strategy. The default preset value
    is ["PHI", "PARTITION_LEX"] which selects argmin raw phi
    (paper-canonical IIT 3.0 mechanism MIP).

    The probed mechanism/purview must yield more than one candidate
    partition. resolve() short-circuits before consulting the strategy
    when only a single candidate survives (there is no tie to break),
    so a single-candidate probe would never invoke the strategy.
    """
    from dataclasses import replace

    from pyphi import examples
    from pyphi.conf import presets
    from pyphi.direction import Direction
    from pyphi.resolve_ties import phi_object_tie_resolution_strategies
    from pyphi.system import System

    class ProbeConsulted(Exception):
        pass

    @phi_object_tie_resolution_strategies.register("___MIP_PROBE")
    def _probe(m):
        raise ProbeConsulted

    try:
        probed = {**presets.iit3}
        probed["iit"] = replace(probed["iit"], mip_tie_resolution=["___MIP_PROBE"])
        with config.override(**probed):
            sys = System(
                substrate := examples.basic_substrate(),
                (1, 0, 0),
                subset=substrate.unit_indices,
            )
            with pytest.raises(ProbeConsulted):
                sys.find_mip(Direction.CAUSE, (0,), (1, 2))
    finally:
        phi_object_tie_resolution_strategies.store.pop("___MIP_PROBE", None)


def test_unregistered_mip_tie_resolution_rejected_eagerly():
    """An unregistered strategy name fails at configuration time."""
    from dataclasses import replace

    from pyphi.conf import presets
    from pyphi.exceptions import ConfigurationError

    bad = {**presets.iit3}
    bad["iit"] = replace(bad["iit"], mip_tie_resolution=["DEFINITELY_NOT_A_STRATEGY"])
    with pytest.raises(ConfigurationError), config.override(**bad):
        pass


def test_iit3_default_mip_tie_resolution_is_raw_phi():
    """presets.iit3's mip_tie_resolution is ["PHI", "PARTITION_LEX"]."""
    from pyphi.conf import presets

    assert presets.iit3["iit"].mip_tie_resolution == ("PHI", "PARTITION_LEX")
