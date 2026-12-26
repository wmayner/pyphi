"""A cause-effect structure as a container of its distinctions.

Covers lookup by position and by mechanism, ``get``, ``in``, ``len`` and
iteration, ``plot``, truthiness, ``components``, unit labels in ``fold`` and
``induce``, and the Φ and φₛ entries of ``diff``.
"""

import dataclasses

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.conf import presets
from pyphi.formalism.iit4 import NullCauseEffectStructure
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.distinction import Distinction
from pyphi.models.distinctions import ResolvedDistinctions
from pyphi.relations import AnalyticalRelations
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relation
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG

# Under IIT 4.0 (2023), ``basic_substrate`` in state (0, 0, 0) specifies the
# distinctions B, C, AB and ABC, and in state (1, 0, 0) only B and C.
MECHANISMS = [(1,), (2,), (0, 1), (0, 1, 2)]


def _analyze(state, **overrides):
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False, **overrides):
        return pyphi.analyze(examples.basic_substrate(), state)


@pytest.fixture(scope="module")
def analysis():
    return _analyze((0, 0, 0))


@pytest.fixture(scope="module")
def ces(analysis):
    assert isinstance(analysis.ces.relations, AnalyticalRelations)
    assert [d.mechanism for d in analysis.ces.distinctions] == MECHANISMS
    return analysis.ces


@pytest.fixture(scope="module")
def smaller():
    return _analyze((1, 0, 0)).ces


@pytest.fixture(scope="module")
def concrete():
    return _analyze((0, 0, 0), relation_computation="CONCRETE").ces


# Lookup
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.mark.parametrize(
    ("key", "mechanism"),
    [
        ("B", (1,)),
        (("B",), (1,)),
        ((1,), (1,)),
        (("A", "B"), (0, 1)),
        ((0, 1), (0, 1)),
        ([0, 1], (0, 1)),
        (("A", 1), (0, 1)),
        (("B", "A"), (0, 1)),
        ((1, 0), (0, 1)),
        (("C", "A", "B"), (0, 1, 2)),
        ((np.int64(0), np.int64(1)), (0, 1)),
    ],
)
def test_lookup_by_mechanism(ces, key, mechanism):
    distinction = ces[key]
    assert isinstance(distinction, Distinction)
    assert distinction.mechanism == mechanism
    assert distinction is ces.distinctions[MECHANISMS.index(mechanism)]


def test_lookup_with_several_labels_needs_no_inner_tuple(ces):
    assert ces["A", "B"] is ces[("A", "B")]
    assert ces["A", "B", "C"].mechanism == (0, 1, 2)


@pytest.mark.parametrize("position", [0, 1, -1, np.int64(2)])
def test_integer_lookup_is_positional(ces, position):
    assert ces[position] is ces.distinctions[int(position)]


def test_integer_lookup_out_of_range(ces):
    with pytest.raises(IndexError):
        ces[len(ces)]


def test_slice_lookup_returns_distinctions(ces):
    head = ces[:2]
    assert isinstance(head, ResolvedDistinctions)
    assert [d.mechanism for d in head] == MECHANISMS[:2]
    assert [d.mechanism for d in ces[1:3]] == MECHANISMS[1:3]
    assert ces[:2] == ces.distinctions[:2]


@pytest.mark.parametrize(
    ("key", "message"),
    [
        ("A", "specifies no distinction"),
        ((0,), "specifies no distinction"),
        (("B", "C"), "specifies no distinction"),
        ("Z", "unknown unit labels"),
        (("A", "Z"), "unknown unit labels"),
        ((9,), "out of range"),
        (("A", "A"), "more than once"),
    ],
)
def test_lookup_of_an_absent_mechanism_raises_key_error(ces, key, message):
    with pytest.raises(KeyError, match="not in this cause-effect structure") as info:
        ces[key]
    assert message in str(info.value)


def test_key_error_names_the_mechanism_by_label(ces):
    with pytest.raises(KeyError) as info:
        ces["B", "C"]
    assert "(1, 2)" in str(info.value)
    assert "(B, C)" in str(info.value)


@pytest.mark.parametrize("key", [1.5, True, None, object()])
def test_lookup_with_a_key_that_is_not_a_mechanism_raises_type_error(ces, key):
    with pytest.raises(TypeError, match="a mechanism is a unit label or a sequence"):
        ces[key]


def test_get(ces):
    assert ces.get(("A", "B")) is ces["A", "B"]
    assert ces.get("B") is ces["B"]
    assert ces.get((0, 1, 2)) is ces[0, 1, 2]
    assert ces.get("A") is None
    assert ces.get(("B", "C"), "missing") == "missing"
    # A mechanism naming no unit of the structure has no distinction either.
    assert ces.get("Z") is None
    assert ces.get((9,), 0) == 0
    with pytest.raises(TypeError):
        ces.get(1)


def test_contains(ces, smaller):
    assert "B" in ces
    assert ("A", "B") in ces
    assert (0, 1) in ces
    assert ["A", "B", "C"] in ces
    assert "A" not in ces
    assert ("B", "C") not in ces
    assert "Z" not in ces
    assert (9,) not in ces
    assert 3 not in ces
    assert None not in ces
    # A distinction is a member when it is one of the structure's own.
    assert ces[0] in ces
    assert ces["A", "B"] in ces
    assert ces["A", "B"] not in smaller
    assert ("A", "B") not in smaller


def test_len_and_iteration(ces, smaller):
    assert len(ces) == 4
    assert len(smaller) == 2
    assert [d.mechanism for d in ces] == MECHANISMS
    assert list(ces) == list(ces.distinctions)
    assert all(isinstance(d, Distinction) for d in ces)


def test_lookup_without_node_labels_takes_indices_only(ces, monkeypatch):
    monkeypatch.setattr(CauseEffectStructure, "_unit_labels", lambda _self: None)
    assert ces[(0, 1)].mechanism == (0, 1)
    assert ces[(1, 0)].mechanism == (0, 1)
    assert (0, 1) in ces
    assert "B" not in ces
    assert ces.get("B") is None
    with pytest.raises(KeyError, match="no node labels"):
        ces["B"]
    with pytest.raises(KeyError, match=r"\(1, 2\) not in this cause-effect structure"):
        ces[(1, 2)]


def test_lookup_on_views(ces):
    fold = ces.fold(["B", ("A", "B")])
    assert fold["A", "B"] is ces["A", "B"]
    assert len(fold) == 2
    assert "C" not in fold
    with pytest.raises(KeyError):
        fold["C"]


# plot
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_plot_delegates_to_plot_ces(ces, monkeypatch):
    import pyphi.visualize

    calls = []

    def plot_ces(structure, **kwargs):
        calls.append((structure, kwargs))
        return "figure"

    monkeypatch.setattr(pyphi.visualize, "plot_ces", plot_ces)
    assert ces.plot() == "figure"
    assert ces.plot(title="x", width=3) == "figure"
    assert calls == [(ces, {}), (ces, {"title": "x", "width": 3})]


def test_importing_the_structure_module_does_not_import_the_plotting_stack():
    import subprocess
    import sys

    code = (
        "import sys, pyphi.models.ces; "
        "assert 'pyphi.visualize' not in sys.modules, 'pyphi.visualize imported'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib imported'; "
        "assert 'plotly' not in sys.modules, 'plotly imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


# Truthiness
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_structure_of_a_reducible_system_with_distinctions_is_truthy():
    # Under IIT 4.0 (2026) the intrinsic-information requirement makes this
    # system reducible (φₛ = 0), yet it specifies distinctions and relations.
    with (
        pyphi.config.override(**presets.iit4_2026),
        pyphi.config.override(progress_bars=False),
    ):
        analysis = pyphi.analyze(examples.basic_substrate(), (0, 0, 0))
    structure = analysis.ces
    assert float(analysis.sia.phi) == 0.0
    assert not analysis.sia
    assert len(structure) == 4
    assert float(structure.big_phi) > 0
    assert bool(structure) is True


def test_structure_truthiness_is_whether_it_has_distinctions(ces):
    assert bool(ces) is True
    empty = dataclasses.replace(
        ces,
        distinctions=ResolvedDistinctions([]),
        relations=AnalyticalRelations(ResolvedDistinctions([])),
    )
    assert len(empty) == 0
    assert bool(empty) is False
    assert bool(NullCauseEffectStructure()) is False
    # A view with members is truthy.
    assert bool(ces.fold(["B"])) is True


# components
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_components_with_analytical_relations(ces, concrete):
    components = list(ces.components)
    distinctions = components[: len(ces)]
    relations = components[len(ces) :]
    assert distinctions == list(ces.distinctions)
    assert len(relations) == ces.relations.num_relations() == 10
    assert all(isinstance(relation, Relation) for relation in relations)
    # The enumerated relations are those a CONCRETE computation stores.
    assert isinstance(concrete.relations, ConcreteRelations)
    assert set(relations) == set(concrete.relations)
    assert sum(float(r.phi) for r in relations) == pytest.approx(
        float(ces.relations.sum_phi())
    )
    # Φ is the sum of φ over the components (Albantakis et al. 2023, Eq. 59).
    assert sum(float(c.phi) for c in components) == pytest.approx(float(ces.big_phi))


def test_components_with_concrete_relations(concrete):
    components = list(concrete.components)
    assert components[: len(concrete)] == list(concrete.distinctions)
    assert set(components[len(concrete) :]) == set(concrete.relations)
    assert len(components) == len(concrete) + len(concrete.relations)


def test_components_of_a_null_structure_is_empty():
    assert list(NullCauseEffectStructure().components) == []


# fold and induce with unit labels
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


@pytest.mark.parametrize("operation", ["fold", "induce"])
def test_views_accept_labels_indices_and_distinctions(ces, operation):
    build = getattr(ces, operation)
    by_index = build([(1,), (0, 1)])
    assert [d.mechanism for d in by_index] == [(1,), (0, 1)]
    for members in (
        ["B", ("A", "B")],
        [("B",), ("B", "A")],
        [("B",), ("A", 1)],
        [ces["B"], ces["A", "B"]],
        ["B", ces[0, 1]],
        [(np.int64(1),), [0, 1]],
    ):
        view = build(members)
        assert view == by_index
        assert hash(view) == hash(by_index)
        assert view.parent is ces


@pytest.mark.parametrize("operation", ["fold", "induce"])
@pytest.mark.parametrize(
    ("members", "message"),
    [
        ([("B", "C")], "specifies no distinction"),
        (["A"], "specifies no distinction"),
        (["Z"], "unknown unit labels"),
        ([(9,)], "out of range"),
    ],
)
def test_views_reject_mechanisms_that_are_not_in_the_structure(
    ces, operation, members, message
):
    with pytest.raises(ValueError, match="not in this cause-effect structure") as info:
        getattr(ces, operation)(members)
    assert message in str(info.value)


@pytest.mark.parametrize("operation", ["fold", "induce"])
def test_views_reject_a_bare_integer(ces, operation):
    # ``fold([1])`` is ambiguous between unit 1 and position 1.
    with pytest.raises(TypeError, match="a mechanism is a unit label or a sequence"):
        getattr(ces, operation)([1])


# diff
# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


def test_diff_reports_structure_and_system_integrated_information(smaller, ces):
    diff = smaller.diff(ces)
    delta_big_phi = float(ces.big_phi) - float(smaller.big_phi)
    delta_phi = float(ces.sia.phi) - float(smaller.sia.phi)
    # The two quantities differ here, so each entry can be told apart.
    assert delta_big_phi == pytest.approx(6.708333333333333)
    assert delta_phi == pytest.approx(1.5849625007211563)

    assert diff.delta_big_phi == pytest.approx(delta_big_phi)
    assert diff.delta_phi == pytest.approx(delta_phi)
    assert diff.delta_phi_symbol == "Δφ_s"
    change = next(c for c in diff.changes if c.kind == "relation_sum_phi")
    assert change.a_value == smaller.relations.sum_phi()
    assert change.b_value == ces.relations.sum_phi()
    assert diff.subject == f"ΔΦ = {pyphi.display.numbers.format_value(delta_big_phi)}"
    assert diff.level == "system"

    card = str(diff)
    lines = {line.split()[1]: line for line in card.splitlines() if "Δ" in line}
    assert "6.70833" in lines["ΔΦ"]
    assert "1.58496" in lines["Δφ_s"]


def test_diff_with_equal_system_phi_still_reports_the_change_in_big_phi():
    # Under IIT 4.0 (2026) both states have φₛ = 0 and different Φ.
    with (
        pyphi.config.override(**presets.iit4_2026),
        pyphi.config.override(progress_bars=False),
    ):
        a = pyphi.analyze(examples.basic_substrate(), (1, 0, 0)).ces
        b = pyphi.analyze(examples.basic_substrate(), (0, 0, 0)).ces
    diff = a.diff(b)
    assert diff.delta_phi == 0.0
    assert diff.delta_big_phi == pytest.approx(float(b.big_phi) - float(a.big_phi))
    assert diff.delta_big_phi == pytest.approx(6.708333333333333)
    assert diff.subject.startswith("ΔΦ = 6.70833")


def test_diff_of_a_structure_with_itself_is_zero(ces):
    diff = ces.diff(ces)
    assert diff.delta_big_phi == 0.0
    assert diff.delta_phi == 0.0
    assert diff.changes == ()
    assert diff.mip_changed is False


def test_diff_is_antisymmetric(smaller, ces):
    forward, backward = smaller.diff(ces), ces.diff(smaller)
    assert forward.delta_big_phi == pytest.approx(-backward.delta_big_phi)
    assert forward.delta_phi == pytest.approx(-backward.delta_phi)


def test_diff_to_pandas_has_both_deltas(smaller, ces):
    frame = smaller.diff(ces).to_pandas()
    categories = list(frame["category"])
    assert categories[:2] == ["delta_big_phi", "delta_phi"]
    assert frame["b"][0] == pytest.approx(6.708333333333333)
    assert frame["b"][1] == pytest.approx(1.5849625007211563)


def test_iit3_structure_diff_reports_the_single_system_phi():
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        a = pyphi.analyze(examples.basic_substrate(), (1, 0, 0))
        b = pyphi.analyze(examples.basic_substrate(), (0, 0, 0))
    diff = a.ces.diff(b.ces)
    delta = float(b.sia.phi) - float(a.sia.phi)
    assert delta == pytest.approx(-2.125, abs=1e-5)
    assert diff.delta_big_phi is None
    assert diff.delta_phi == pytest.approx(delta)
    assert diff.delta_phi_symbol == "ΔΦ"
    assert diff.subject == f"ΔΦ = {pyphi.display.numbers.format_value(delta)}"
    card = str(diff)
    assert "Δφ_s" not in card
    assert "delta_big_phi" not in list(diff.to_pandas()["category"])


def test_diff_between_iit3_and_iit4_structures_is_refused(ces):
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        iit3 = pyphi.analyze(examples.basic_substrate(), (0, 0, 0)).ces
    for first, second in ((ces, iit3), (iit3, ces)):
        with pytest.raises(TypeError, match="different quantities"):
            first.diff(second)


def test_diff_against_another_kind_of_result_is_refused(analysis, ces):
    with pytest.raises(TypeError, match="cannot diff"):
        ces.diff(analysis.sia)
