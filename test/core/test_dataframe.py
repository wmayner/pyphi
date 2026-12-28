"""A pandas table of probabilities is read by the names of its rows and columns."""

import itertools
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from pyphi import Substrate
from pyphi.substrate_generator import random_substrate

LABELS = ("A", "B", "C")
STATES = list(itertools.product((0, 1), repeat=3))


@pytest.fixture(scope="module")
def substrate():
    return Substrate(random_substrate(3, seed=1).tpm, unit_labels=LABELS)


def by_state(substrate, order=(0, 1, 2)):
    """Return the state-by-state table, with a level for each unit in this order."""
    on = {state: np.array([p for _, p in rows(substrate, state)]) for state in STATES}
    names = [LABELS[i] for i in order]
    index = pd.MultiIndex.from_tuples(
        [tuple(state[i] for i in order) for state in STATES], names=names
    )
    return pd.DataFrame(
        [
            [np.prod(np.where(after, on[now], 1 - on[now])) for after in STATES]
            for now in STATES
        ],
        index=index,
        columns=index,
    )


def rows(substrate, state):
    """Return the probability that each unit is OFF and ON after a state."""
    return [substrate.tpm.compact_factor(i)[state] for i in range(3)]


def shuffled(table, seed=0):
    return table.sample(frac=1, random_state=seed)


@pytest.mark.parametrize(
    "change",
    [
        pd.DataFrame.sort_index,
        shuffled,
        lambda table: table[["C", "A", "B"]],
        lambda table: shuffled(table)[["B", "C", "A"]],
        lambda table: table.sort_index().set_axis(range(3), axis=1),
        lambda table: table.sort_index().rename_axis([None] * 3),
        lambda table: table.reset_index(drop=True),
        lambda table: shuffled(table.reset_index(drop=True)),
        lambda table: table.sort_index()
        .rename_axis([None] * 3)
        .set_axis(range(3), axis=1),
    ],
)
@pytest.mark.parametrize("unit_labels", [None, LABELS, "ABC"])
def test_the_order_of_a_table_makes_no_difference(substrate, change, unit_labels):
    table = change(substrate.tpm.to_pandas())
    found = Substrate(table, unit_labels=unit_labels)
    assert found == substrate
    if unit_labels or any(
        isinstance(n, str) for n in (*table.columns, *table.index.names)
    ):
        assert tuple(found.unit_labels) == LABELS


def test_the_order_of_the_units(substrate):
    """It is that of ``unit_labels``, or else that of the index."""
    table = substrate.tpm.to_pandas()
    found = Substrate(table, unit_labels="CAB")
    assert tuple(found.unit_labels) == ("C", "A", "B")
    reordered = table.reorder_levels(["C", "A", "B"]).sort_index()
    assert Substrate(reordered) == found
    assert tuple(Substrate(reordered).unit_labels) == ("C", "A", "B")
    assert Substrate(reordered, unit_labels=LABELS) == substrate
    pd.testing.assert_frame_equal(
        found.tpm.to_pandas().reorder_levels(LABELS).sort_index()[list(LABELS)],
        table.sort_index(),
    )
    # Levels without names are in the order of the columns.
    unnamed = table.rename_axis([None] * 3)
    assert Substrate(unnamed, unit_labels="CAB") == found
    assert Substrate(table.reset_index(drop=True), unit_labels="CAB") == found


@pytest.mark.parametrize(
    "change",
    [
        lambda table: table,
        lambda table: shuffled(shuffled(table).T, 1).T,
        lambda table: table.reorder_levels(["C", "A", "B"]),
        lambda table: table.reorder_levels(["C", "A", "B"], axis=1),
    ],
)
def test_state_by_state_tables_are_read_by_both_states(substrate, change):
    found = Substrate(change(by_state(substrate)), unit_labels=LABELS)
    assert np.allclose(found.joint_tpm(), substrate.joint_tpm(), rtol=0, atol=1e-12)


def test_a_table_for_one_unit():
    substrate = Substrate([[0.2], [0.7]], unit_labels=("X",))
    table = substrate.tpm.to_pandas()
    for given in (table, table[::-1], table.reset_index(drop=True)):
        found = Substrate(given)
        assert found == substrate
        assert tuple(found.unit_labels) == ("X",)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: t.drop((1, 0, 0)), r"no row for the state \(1, 0, 0\)"),
        (
            lambda t: pd.concat([t, t[:1]]),
            r"more than one row for the state \(0, 0, 0\)",
        ),
        (lambda t: t.add_suffix(" next"), "'A next', .*but the units are 'A', 'B', 'C'"),
        (lambda t: t.rename(columns={"C": "D"}), "but the units are 'A', 'B', 'C'"),
        (lambda t: t.rename(columns={"C": 7}), "must be named after the units"),
        (lambda t: t.set_axis(list("abcdefgh")), "one level for each unit"),
        (lambda t: t.rename({0: "OFF", 1: "ON"}), "one level for each unit"),
    ],
)
def test_names_that_do_not_fit_are_an_error(substrate, change, message):
    with pytest.raises(ValueError, match=message):
        Substrate(change(substrate.tpm.to_pandas()))


def test_a_next_state_without_a_column_is_an_error(substrate):
    with pytest.raises(ValueError, match=r"no column for the state \(1, 1, 1\)"):
        Substrate(by_state(substrate).iloc[:, :-1])


def test_the_table_and_the_given_labels_must_agree(substrate):
    with pytest.raises(ValueError, match="but the units are 'X', 'Y', 'Z'"):
        Substrate(substrate.tpm.to_pandas(), unit_labels="XYZ")


def test_arrays_can_be_used_while_another_thread_imports_pandas(monkeypatch):
    # The module is there from the start of the import, and its classes come later.
    monkeypatch.setitem(sys.modules, "pandas", ModuleType("pandas"))
    assert Substrate(np.full((4, 2), 0.5)).size == 2
