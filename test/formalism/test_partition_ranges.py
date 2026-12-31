"""A search divided into ranges of partitions gives the result of the undivided one."""

from functools import partial

import pytest
from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st

from pyphi import connectivity
from pyphi import examples
from pyphi.conf import config
from pyphi.conf import presets
from pyphi.direction import Direction
from pyphi.formalism import _queries
from pyphi.formalism._partition_search import combine_ranges
from pyphi.formalism._partition_search import evaluate_range
from pyphi.formalism.iit4 import _tables
from pyphi.partition import mechanism_partitions
from pyphi.system import System
from test.formalism.search_results import assert_same_mip
from test.formalism.search_results import assert_same_sia
from test.formalism.search_results import divided
from test.hypothesis_utils import POSITIVE_LEVELS
from test.hypothesis_utils import example_budget
from test.hypothesis_utils import mechanism_purview_pair
from test.hypothesis_utils import small_system

PIN = {"parallel": False, "progress_bars": False}


def _example(name, state):
    return System(getattr(examples, f"{name}_substrate")(), state)


# With rule 110, several specified states tie, and the one with the smallest φ in one
# range isn't the one with the smallest φ over all the partitions.
@pytest.mark.parametrize("shortcircuit", [False, True])
@pytest.mark.parametrize("version", ["IIT_3_0", "IIT_4_0_2026"])
@pytest.mark.parametrize(
    ("name", "state", "mechanism", "direction", "purview", "starts"),
    [
        ("basic", (1, 0, 0), (0, 1), Direction.EFFECT, (0, 2), (0, 2, 5)),
        ("basic", (1, 0, 0), (0, 1), Direction.CAUSE, (0, 1), (0, 4)),
        ("xor", (0, 0, 0), (0, 1, 2), Direction.EFFECT, (0, 1, 2), (0, 9, 30)),
        ("rule110", (0, 0, 0), (0, 1), Direction.CAUSE, (0, 2), (0, 3, 6)),
        ("rule110", (0, 0, 0), (0, 1), Direction.EFFECT, (0, 1, 2), (0, 5, 11)),
        ("rule110", (0, 0, 0), (0, 2), Direction.CAUSE, (1, 2), (0, 3, 6)),
        ("rule110", (0, 0, 0), (1, 2), Direction.CAUSE, (0, 1), (0, 1, 7)),
    ],
)
def test_mechanism(
    version, name, state, mechanism, direction, purview, starts, shortcircuit
):
    settings = {**PIN, "shortcircuit_partitions": shortcircuit}
    with config.override(presets.by_name[version], **settings), _tables.disabled():
        query = partial(
            _queries.find_mip, _example(name, state), direction, mechanism, purview
        )
        found = divided(query, "mechanism", *starts)
        assert_same_mip(found, query())


@pytest.mark.parametrize("shortcircuit", [False, True])
@pytest.mark.parametrize(
    ("name", "state", "scheme", "starts"),
    [
        ("basic", (1, 0, 0), "DIRECTED_SET_PARTITION", (0, 11)),
        ("xor", (0, 0, 0), "DIRECTED_SET_PARTITION", (0, 7, 14)),
        ("rule110", (0, 0, 0), "DIRECTED_SET_PARTITION", (0, 7, 14)),
        ("iit3_2014_fig5a", (0, 0, 0), "DIRECTED_SET_PARTITION", (0, 7, 14)),
        # Few of the first edge cuts disconnect the system, and the first cuts nothing.
        ("basic", (1, 0, 0), "EDGE_CUT_ALL", (0, 1, 2, 20, 50)),
        ("xor", (0, 0, 0), "EDGE_CUT_BIDIRECTIONAL", (0, 1, 3)),
    ],
)
def test_system(name, state, scheme, starts, shortcircuit):
    settings = {**PIN, "shortcircuit_partitions": shortcircuit}
    with (
        config.override(
            presets.by_name["IIT_4_0_2026"], system_partition_scheme=scheme, **settings
        ),
        _tables.disabled(),
    ):
        query = partial(_queries.sia, _example(name, state))
        found, expected = divided(query, "system", *starts), query()
        assert_same_sia(found, expected)
        assert found.system_state == expected.system_state


@settings(max_examples=example_budget(40), deadline=None)
@given(
    data=st.data(),
    version=st.sampled_from(["IIT_3_0", "IIT_4_0_2023", "IIT_4_0_2026"]),
    ties=st.sampled_from([None, ("NORMALIZED_PHI",), ("PHI",)]),
    shortcircuit=st.booleans(),
)
def test_generated_systems(data, version, ties, shortcircuit):
    settings = {**PIN, "shortcircuit_partitions": shortcircuit}
    if ties is not None:
        settings["mechanism_partition_tie_resolution"] = ties
        if version != "IIT_3_0":
            settings["system_partition_tie_resolution"] = ties
    with config.override(presets.by_name[version], **settings), _tables.disabled():
        system = data.draw(small_system(levels=POSITIVE_LEVELS))
        starts = data.draw(st.lists(st.integers(0, 25), max_size=4))
        mechanism, purview = data.draw(mechanism_purview_pair(system))
        direction = data.draw(st.sampled_from(Direction.both()))
        query = partial(_queries.find_mip, system, direction, mechanism, purview)
        found = divided(query, "mechanism", 0, *sorted(starts))
        assert_same_mip(found, query())
        if version != "IIT_3_0":
            query = partial(_queries.sia, system)
            found = divided(query, "system", 0, *sorted(starts))
            assert_same_sia(found, query())


def test_tied_partitions_keep_their_order():
    settings = {**PIN, "mechanism_partition_tie_resolution": ("NORMALIZED_PHI",)}
    with (
        config.override(presets.by_name["IIT_4_0_2026"], **settings),
        _tables.disabled(),
    ):
        system = _example("basic", (1, 0, 0))
        units = (0, 1, 2)
        query = partial(_queries.find_mip, system, Direction.EFFECT, units, units)
        expected = query()
        partitions = list(mechanism_partitions(units, units, system.unit_labels))
        ties = [partitions.index(tie.partition) for tie in expected.partition_ties]
        assert ties == [9, 40]
        # The second one is the first in its range.
        found = divided(query, "mechanism", 0, 40)
        assert_same_mip(found, expected)


def test_search_that_ends_where_a_range_ends():
    """After a partition with φ = 0, the later ranges don't count."""
    with (
        config.override(presets.by_name["IIT_4_0_2026"], **PIN),
        _tables.disabled(),
    ):
        system = _example("basic", (0, 0, 0))
        mechanism, purview = (0, 1, 2), (1, 2)
        query = partial(_queries.find_mip, system, Direction.EFFECT, mechanism, purview)
        expected = query()
        partitions = list(mechanism_partitions(mechanism, purview, system.unit_labels))
        zeros = [
            i
            for i, partition in enumerate(partitions)
            if not system.evaluate_partition(
                Direction.EFFECT,
                mechanism,
                purview,
                partition,
                state=expected.specified_state,
            )
        ]
        assert zeros == [16]
        assert expected.partition == partitions[16]
        assert expected.partition_margin is None
        end = 17
        for starts in ((0, end), (0, end - 1), (0, end - 1, end), (0, 1, end, end + 1)):
            found = divided(query, "mechanism", *starts)
            assert_same_mip(found, expected)


def test_few_partitions_are_evaluated_twice(monkeypatch):
    with (
        config.override(
            presets.by_name["IIT_4_0_2026"], **PIN, shortcircuit_partitions=False
        ),
        _tables.disabled(),
    ):
        units = (0, 1, 2)
        system = _example("basic", (1, 0, 0))
        query = partial(_queries.find_mip, system, Direction.EFFECT, units, units)
        count = len(list(mechanism_partitions(units, units)))
        outcomes = [
            evaluate_range(query, "mechanism", bounds)
            for bounds in ((0, count // 2), (count // 2, None))
        ]
        evaluated = []
        evaluate = _queries.evaluate_partition
        monkeypatch.setattr(
            _queries,
            "evaluate_partition",
            lambda *args, **kwargs: evaluated.append(args) or evaluate(*args, **kwargs),
        )
        combine_ranges(query, "mechanism", outcomes)
    assert 0 < len(evaluated) < count / 5


def test_tied_states_are_searched_in_the_same_process():
    """Otherwise each range would evaluate all the partitions for these states."""
    with (
        config.override(
            presets.by_name["IIT_4_0_2026"],
            progress_bars=False,
            parallel=True,
            parallel_backend="local",
            parallel_workers=2,
            parallel_mechanism_partition_evaluation={
                "parallel": True,
                "sequential_threshold": 1,
                "chunksize": 1,
            },
        ),
        _tables.disabled(),
    ):
        units = (0, 1, 2)
        query = partial(
            _queries.find_mip, _example("xor", (0, 0, 0)), Direction.CAUSE, units, units
        )
        assert len(query().state_ties) == 2
        assert len(evaluate_range(query, "mechanism", (0, 5))) == 2


def test_only_the_edge_cuts_in_the_range_are_checked(monkeypatch):
    checked = []
    is_strong = connectivity.is_strong

    def record(*args):
        checked.append(args)
        return is_strong(*args)

    monkeypatch.setattr(connectivity, "is_strong", record)
    with config.override(
        presets.by_name["IIT_4_0_2026"],
        **PIN,
        system_partition_scheme="EDGE_CUT_ALL",
        shortcircuit_partitions=False,
    ):
        system = _example("basic", (1, 0, 0))
        evaluate_range(partial(_queries.sia, system), "system", (20, 30))
    # The first check is for the system without a cut.
    assert len(checked) == 1 + 10


def test_search_by_a_faster_method_is_not_divided():
    with config.override(presets.by_name["IIT_4_0_2026"], **PIN):
        query = partial(_queries.sia, _example("basic", (1, 0, 0)))
        assert evaluate_range(query, "system", (0, 5)) == []
        assert_same_sia(divided(query, "system", 0, 5), query())
