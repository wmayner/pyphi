"""Compare IIT 4.0 search results with independent or exhaustive evaluations."""

from fractions import Fraction

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.formalism.iit4 import _kernels
from pyphi.formalism.iit4._partition_scores import Loss
from test.formalism.search_results import mip_summary
from test.formalism.search_results import sia_summary
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import mechanism_purview_pair
from test.hypothesis_utils import small_system


@settings(max_examples=example_budget(20), deadline=None)
@given(
    data=st.data(),
    preset=st.sampled_from(["iit4_2023", "iit4_2026"]),
    dense=st.booleans(),
    stop=st.booleans(),
    direction=st.sampled_from([Direction.CAUSE, Direction.EFFECT]),
)
def test_search_matches_scalar_enumeration(data, preset, dense, stop, direction):
    """Check the winning cut, every tie, signed scores and runner-up margins."""
    with config.override(
        **getattr(presets, preset),
        parallel=False,
        progress_bars=False,
        shortcircuit_sia=stop,
    ):
        system = data.draw(small_system(fully_connected=dense))
        pair = data.draw(mechanism_purview_pair(system))
        actual = mip_summary(system.find_mip(direction, *pair))
        sia = sia_summary(system.sia())
        # A fresh carrier avoids reusing the search result being checked.
        with _kernels.disabled():
            reference = System(system.substrate, system.state)
            assert actual == mip_summary(reference.find_mip(direction, *pair))
            assert sia == sia_summary(reference.sia())


@settings(max_examples=example_budget(100), deadline=None)
@given(
    m=st.integers(1, 12),
    n=st.integers(1, 12),
    a=st.integers(-31, 31),
    b=st.integers(-31, 31),
    exponent=st.integers(6, 180),
    w=st.integers(1, 9),
    v=st.integers(1, 9),
)
def test_normalized_loss_order_matches_rational_powers(m, n, a, b, exponent, w, v):
    """Compare w log(p)/m with v log(q)/n without evaluating a logarithm."""
    p = 1 + Fraction(a, 1 << exponent)
    q = 1 + Fraction(b, 1 << exponent)
    left = Loss(p, Fraction(w), 1 << m)
    right = Loss(q, Fraction(v), 1 << n)
    x, y = p ** (w * n), q ** (v * m)
    assert left.compare(right) == (x > y) - (x < y)
