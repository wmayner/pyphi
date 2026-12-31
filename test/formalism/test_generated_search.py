"""Compare IIT 4.0 search results with exhaustive evaluations."""

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import Direction
from pyphi import System
from pyphi import config
from pyphi.conf import presets
from pyphi.formalism.iit4 import _tables
from test.formalism.search_results import assert_same_mip
from test.formalism.search_results import assert_same_sia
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
def test_search_matches_the_general_search(data, preset, dense, stop, direction):
    """The general search evaluates every partition, or stops at the first with φ = 0."""
    with config.override(
        getattr(presets, preset),
        parallel=False,
        progress_bars=False,
        shortcircuit_partitions=stop,
    ):
        system = data.draw(small_system(fully_connected=dense))
        pair = data.draw(mechanism_purview_pair(system))
        mip = system.find_mip(direction, *pair)
        sia = system.sia()
        # A new system has no results from before.
        with _tables.disabled():
            reference = System(system.substrate, system.state)
            assert_same_mip(mip, reference.find_mip(direction, *pair))
            assert_same_sia(sia, reference.sia())
