"""Tests for the unified object-display model (pyphi.display)."""

import dataclasses

import numpy as np
import pytest

import pyphi
from pyphi.display import Displayable
from pyphi.display import render as render_pkg
from pyphi.display.description import Description
from pyphi.display.description import Inline
from pyphi.display.description import Nested
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.description import text_width
from pyphi.display.numbers import format_column
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_value
from pyphi.display.render import ascii as ascii_backend
from pyphi.display.render import html as html_backend
from test.conftest import IIT_4_CONFIG


@pytest.fixture(autouse=True)
def _pin_iit4_2023():
    """Pin the 2023/GID formalism with concrete relations, so φ assertions do
    not depend on the ambient default. This module's relation cards
    (``_xor_relations``) enumerate individual relations to check table and
    per-relation rendering, which the analytical backend does not support.
    Tests that need another formalism or backend override it locally with a
    ``with`` block, which nests inside this pin."""
    with IIT_4_CONFIG, pyphi.config.override(relation_computation="CONCRETE"):
        yield


def test_format_value_rounds_floats_to_6_sig_figs():
    assert format_value(0.41503749927884376) == "0.415037"


def test_format_value_handles_numpy_scalars():
    assert format_value(np.float64(3.0)) == "3.0"


def test_format_value_whole_floats_keep_decimal():
    assert format_value(0.0) == "0.0"
    assert format_value(3.0) == "3.0"
    assert format_value(0.41503749927884376) == "0.415037"


def test_zero_has_no_sign():
    assert format_value(-0.0) == "0.0"
    assert format_value(np.float64(-0.0)) == "0.0"


@pytest.mark.parametrize(
    ("count", "text"),
    [
        (0, "0"),
        (1061, "1,061"),
        (np.int64(10**6), "1,000,000"),
        (10**12 - 1, "999,999,999,999"),
        (10**12, "~1.00e+12"),
        (9_999_999_999_999, "~1.00e+13"),
        # Larger than any float.
        (2**2000, "~1.15e+602"),
    ],
)
def test_counts_have_all_digits_up_to_a_limit(count, text):
    assert format_count(count) == text


def test_format_value_passes_through_non_numbers():
    assert format_value((1, 0, 0)) == "(1, 0, 0)"
    assert format_value(None) == "None"
    assert format_value("A,B,C") == "A,B,C"


def test_format_column_aligns_numbers_on_decimal_point():
    col = format_column([0.119203, 0.5, 0.00111254, 12.0, 3])
    assert col == [
        " 0.119203  ",
        " 0.5       ",
        " 0.00111254",
        "12.0       ",
        " 3         ",
    ]
    assert len({s.index(".") for s in col if "." in s}) == 1


def test_format_column_leaves_mixed_columns_unpadded():
    assert format_column([1, "·", True]) == ["1", "·", "True"]


def test_tables_align_numeric_columns_in_both_backends():
    table = Table(headers=("state", "A"), rows=((("0",), 0.5), (("1",), 0.0054863)))
    _, *body = ascii_backend._format_table(table)
    assert len({line.index("0.") for line in body}) == 1
    assert ">0.5      </td>" in html_backend._table_html(table)


def test_description_is_frozen_and_composes():
    d = Description(
        title="Demo",
        subtitle="x 1",
        sections=(
            Section(label=None, rows=(Row("System", "A,B,C"),)),
            Section(label="Cause", rows=(Row("purview", "(1,1,0)", (("II_c", 3.0),)),)),
            Section(label="List", body=(Table(headers=("a", "b"), rows=(("1", "2"),)),)),
        ),
        compact="Demo(x=1)",
    )
    assert d.title == "Demo"
    assert d.sections[1].rows[0].extra == (("II_c", 3.0),)
    assert d.sections[2].body[0].headers == ("a", "b")
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.title = "no"  # type: ignore[misc]


def test_nested_and_inline_are_components():
    inner = Description(title="Inner", compact="Inner()")
    s = Section(label=None, body=(Nested(inner), Inline(text="x ─── y")))
    assert isinstance(s.body[0], Nested)
    assert s.body[1].text == "x ─── y"


def test_the_frame_is_straight_with_wide_and_combining_characters():
    def card(label, value):
        table = Table(headers=("unit", label), rows=((value, 1), ("longer", 2)))
        rows = (Row(label, 0.5), Row("Units", value))
        section = Section(label=value, rows=rows, body=(table,))
        return repr_of(Description(title=label, sections=(section,)))

    def repr_of(description):
        return ascii_backend.render(description, verbosity=2)

    # A Japanese character is as wide as two letters. An accent that is a character
    # of its own takes no space.
    wide, accented = "視", "e\u0301"
    shown = card(wide, accented)
    assert shown.replace(wide, "ab").replace(accented, "e") == card("ab", "e")


def test_ascii_pad_right():
    assert ascii_backend._pad("ab", 5) == "ab   "
    assert ascii_backend._pad("abcde", 3) == "abcde"


def test_ascii_framed_line_has_borders_and_width():
    line = ascii_backend._framed("hi", 6)
    assert line.startswith("│ ") and line.endswith(" │")
    assert text_width(line) == 6 + 4  # content width + "│ " + " │"


def test_ascii_format_rows_aligns_labels():
    rows = (Row("System", "A,B,C"), Row("φ_s", 0.41503749927884376))
    lines = ascii_backend._format_rows(rows)
    assert lines[0] == "System   A,B,C"
    assert lines[1] == "φ_s      0.415037"


def test_ascii_row_extra_fields_appended():
    rows = (Row("purview", "(1,1,0)", (("II_c", 3.0), ("int.diff", 0.0))),)
    lines = ascii_backend._format_rows(rows)
    assert lines[0] == "purview   (1,1,0)   II_c 3.0   int.diff 0.0"


def test_ascii_format_table_aligns_columns():
    t = Table(
        headers=("dir", "purview", "α"),
        rows=(("CAUSE", "OR", 0.415037), ("EFFECT", "AND", 0.415037)),
    )
    lines = ascii_backend._format_table(t)
    assert lines[0] == "dir      purview   α"
    assert lines[1] == "CAUSE    OR        0.415037"
    assert lines[2] == "EFFECT   AND       0.415037"


def test_ascii_render_full_card():
    d = Description(
        title="Demo",
        subtitle="φ_s 0.415037",
        sections=(
            Section(label=None, rows=(Row("System", "A,B,C"),)),
            Section(label="Cause", rows=(Row("purview", "(1,1,0)", (("II_c", 3.0),)),)),
            Section(label="Links", body=(Table(("a", "b"), (("1", "2"),)),)),
            Section(label="MIP", body=(Inline("{A,BC}"),)),
        ),
    )
    out = ascii_backend.render(d, verbosity=2)
    lines = out.splitlines()
    assert lines[0].startswith("╭─ Demo ") and lines[0].endswith("╮")
    assert lines[-1].startswith("╰") and lines[-1].endswith("╯")
    widths = {text_width(line) for line in lines}
    assert len(widths) == 1  # all lines equal width
    assert "├─ Cause " in out
    assert "II_c 3" in out


def test_html_render_has_scoped_panel_and_escapes():
    d = Description(
        title="Demo<>",
        subtitle="φ_s 0.415037",
        sections=(Section(label="Cause", rows=(Row("purview", "(1,1,0) & <x>"),)),),
    )
    out = html_backend.render(d, verbosity=2)
    assert 'class="pyphi-card"' in out
    assert "pyphi-section" in out
    assert "Demo&lt;&gt;" in out  # title escaped
    assert "&lt;x&gt;" in out  # value escaped
    assert "<style" in out  # style block present


def test_html_style_injected_once_per_render():
    out = html_backend.render(Description(title="A"), verbosity=2)
    assert out.count("<style") == 1


def test_render_dispatches_by_backend_name():
    d = Description(
        title="Demo",
        sections=(Section(label=None, rows=(Row("x", 1),)),),
    )
    assert render_pkg.render(d, backend="ascii", verbosity=2).startswith("╭")
    assert 'class="pyphi-card"' in render_pkg.render(d, backend="html", verbosity=2)


def test_leaf_ascii_render_is_compact_no_box():
    d = Description(title="X", compact="2 parts {A,BC}")
    out = ascii_backend.render(d, verbosity=2)
    assert out == "2 parts {A,BC}"
    assert "╭" not in out


def test_leaf_html_render_has_leaf_not_card():
    d = Description(title="X", compact="2 parts {A,BC}")
    out = html_backend.render(d, verbosity=2)
    assert 'class="pyphi-leaf"' in out
    assert 'class="pyphi-card"' not in out


def test_render_unknown_backend_raises():
    with pytest.raises(KeyError):
        render_pkg.render(Description(title="x"), backend="rich", verbosity=2)


class _Demo(Displayable):
    def _describe(self, verbosity):  # noqa: ARG002
        return Description(
            title="Demo",
            subtitle="x 1",
            sections=(Section(label=None, rows=(Row("x", 1),)),),
            compact="Demo(x=1)",
        )


def test_displayable_repr_and_str_match_ascii_card():
    obj = _Demo()
    assert repr(obj) == str(obj)
    assert repr(obj).startswith("╭─ Demo")


def test_displayable_low_verbosity_uses_compact():
    obj = _Demo()
    with pyphi.config.override(repr_verbosity=0):
        assert repr(obj) == "Demo(x=1)"


def test_displayable_html_and_mimebundle():
    obj = _Demo()
    assert 'class="pyphi-card"' in obj._repr_html_()
    bundle = obj._repr_mimebundle_()
    assert set(bundle) == {"text/plain", "text/html"}


def test_iit4_sia_describe_structure():
    s = pyphi.examples.basic_system()
    sia = s.sia()
    d = sia._describe(2)
    assert d.title == "SystemIrreducibilityAnalysis"
    labels = [r.label for sec in d.sections for r in sec.rows]
    assert "System" in labels
    assert "φ_s" in labels
    section_labels = [sec.label for sec in d.sections]
    assert "Cause" in section_labels and "Effect" in section_labels
    out = repr(sia)
    assert out.startswith("╭─ SystemIrreducibilityAnalysis")
    assert "0.41503749927884376" not in out  # numbers are rounded


def test_iit3_sia_describe_structure():
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    pyphi.config.progress_bars = False
    with pyphi.config.override(**presets.iit3):
        s = pyphi.examples.basic_system()
        sia = iit3.sia(s)

    d = sia._describe(2)
    assert d.title == "IIT3SystemIrreducibilityAnalysis"
    labels = [r.label for sec in d.sections for r in sec.rows]
    assert "Φ" in labels
    assert "System" in labels
    assert "Current state" in labels
    assert "Partition" in labels
    out = repr(sia)
    assert out.startswith("╭")
    assert "pyphi-card" in sia._repr_html_()


def test_iit3_sia_low_verbosity_compact():
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    pyphi.config.progress_bars = False
    with pyphi.config.override(**presets.iit3):
        s = pyphi.examples.basic_system()
        sia = iit3.sia(s)

    with pyphi.config.override(repr_verbosity=0):
        out = repr(sia)
    assert out.startswith("IIT3SystemIrreducibilityAnalysis(Φ=")


def test_ces_describe_structure():
    import pyphi
    from pyphi.conf import presets
    from pyphi.formalism import iit3

    pyphi.config.progress_bars = False
    with pyphi.config.override(**presets.iit3):
        s = pyphi.examples.basic_system()
        ces = iit3.ces(s)

    d = ces._describe(2)
    assert d.title == "CauseEffectStructure"
    section_labels = [sec.label for sec in d.sections]
    assert "Distinctions" in section_labels
    top_row_labels = [r.label for r in d.sections[0].rows]
    assert "Φ" in top_row_labels
    assert "Distinctions" in top_row_labels
    assert "Σφ_d" in top_row_labels
    # IIT 3.0 defines no relations, so the card has no relation rows.
    assert "Relations" not in top_row_labels
    assert "Σφ_r" not in top_row_labels
    out = repr(ces)
    assert out.startswith("╭")
    assert "pyphi-card" in ces._repr_html_()


def test_ces_distinctions_table_has_headers():
    import pyphi
    from pyphi.conf import presets
    from pyphi.display.description import Table
    from pyphi.formalism import iit3

    pyphi.config.progress_bars = False
    with pyphi.config.override(**presets.iit3):
        s = pyphi.examples.basic_system()
        ces = iit3.ces(s)

    d = ces._describe(2)
    distinctions_section = next(sec for sec in d.sections if sec.label == "Distinctions")
    assert len(distinctions_section.body) == 1
    table = distinctions_section.body[0]
    assert isinstance(table, Table)
    assert table.headers == ("Mechanism", "φ_d", "Cause purview", "Effect purview")
    assert len(table.rows) == len(ces.distinctions)


# ---------------------------------------------------------------------------
# Partition display (Steps 2 leaf path)
# ---------------------------------------------------------------------------


def test_partition_nullcut_card_and_concise():
    from pyphi import models
    from pyphi.models.partitions import concise_partition

    cut = models.NullCut((2, 3))
    out = repr(cut)
    assert out.startswith("╭─ NullCut")  # rich card now
    assert "Connections cut" in out
    assert concise_partition(cut) == "NullCut(2,3)"  # concise embedding form
    assert 'class="pyphi-card"' in cut._repr_html_()


def test_partition_directed_bipartition_card_and_grid():
    from pyphi.direction import Direction
    from pyphi.models.partitions import DirectedBipartition
    from pyphi.models.partitions import concise_partition

    p = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))
    out = repr(p)
    assert out.startswith("╭─ DirectedBipartition · effect")
    assert "Severed connections" in out
    assert "✕" in out  # cut grid mark
    c = concise_partition(p)
    assert c == "DirectedBipartition (effect) 0 ━━/ /━━▶ 1,2"
    assert "pyphi-effect" in p._repr_html_()  # directed partition is toned


def test_partition_joint_bipartition_card_and_concise():
    from pyphi.labels import UnitLabels
    from pyphi.models.partitions import JointBipartition
    from pyphi.models.partitions import Part
    from pyphi.models.partitions import concise_partition

    nl = UnitLabels("ABCDE", tuple(range(5)))
    jb = JointBipartition(Part((0,), (0, 4)), Part((), (1,)), unit_labels=nl)
    out = repr(jb)
    assert out.startswith("╭─ JointBipartition")
    assert concise_partition(jb) == "A/AE × ∅/B"
    assert 'class="pyphi-card"' in jb._repr_html_()


def test_cut_grid_marks_match_removed_edges():
    from pyphi.direction import Direction
    from pyphi.models.partitions import DirectedBipartition
    from pyphi.models.partitions import _cut_grid

    p = DirectedBipartition(Direction.EFFECT, (0,), (1, 2))  # severs 0->1, 0->2
    grid = _cut_grid(p)
    assert grid.headers == ("", "0", "1", "2")
    row0 = next(r for r in grid.rows if r[0] == "0")
    assert row0 == ("0", "·", "✕", "✕")
    row1 = next(r for r in grid.rows if r[0] == "1")
    assert row1 == ("1", "·", "·", "·")


def test_sia_embeds_concise_partition_one_line():
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    part_lines = [ln for ln in repr(sia).splitlines() if "Partition" in ln]
    assert len(part_lines) == 1
    assert "╭" not in part_lines[0] and "╰" not in part_lines[0]


def test_sia_html_has_cause_effect_colors():
    pyphi.config.progress_bars = False
    h = pyphi.examples.basic_system().sia()._repr_html_()
    assert "#D55C00" in h and "#009E73" in h
    assert "pyphi-label pyphi-cause" in h
    assert "pyphi-label pyphi-effect" in h


# ---------------------------------------------------------------------------
# RIA display (Step 3)
# ---------------------------------------------------------------------------


def _basic_mic():
    pyphi.config.progress_bars = False
    s = pyphi.examples.basic_system()
    return s.distinctions()[0].cause


def _basic_ria():
    mic = _basic_mic()
    system = pyphi.examples.basic_system()
    return system.find_mip(mic.direction, mic.mechanism, mic.purview)


def test_ria_describe_structure():
    ria = _basic_ria()
    d = ria._describe(2)
    assert d.title == "RepertoireIrreducibilityAnalysis"
    labels = [r.label for sec in d.sections for r in sec.rows]
    assert "φ" in labels
    assert "Direction" in labels
    assert "Mechanism" in labels
    assert "Purview" in labels
    assert "Partition" in labels


def test_ria_repr_is_card():
    ria = _basic_ria()
    out = repr(ria)
    assert out.startswith("╭─ RepertoireIrreducibilityAnalysis")
    assert "CAUSE" in out
    assert "0.41503" not in out  # numbers are rounded


def test_ria_html_is_card():
    assert 'class="pyphi-card"' in _basic_ria()._repr_html_()


def test_ria_low_verbosity_compact():
    ria = _basic_ria()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(ria)
    assert out == (
        "RepertoireIrreducibilityAnalysis(mechanism=b, cause purview=c, φ=1.0)"
    )


# ---------------------------------------------------------------------------
# MICE display (Step 3)
# ---------------------------------------------------------------------------


def test_mice_describe_structure():
    mic = _basic_mic()
    d = mic._describe(2)
    assert d.title.startswith("MaximallyIrreducible")
    labels = [r.label for sec in d.sections for r in sec.rows]
    assert "φ" in labels
    assert "Purview ties" in labels


def test_mice_repr_is_card():
    mic = _basic_mic()
    out = repr(mic)
    assert out.startswith("╭─ MaximallyIrreducibleCause")


def test_mice_html_is_card():
    assert 'class="pyphi-card"' in _basic_mic()._repr_html_()


def test_mice_low_verbosity_compact():
    mic = _basic_mic()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(mic)
    assert out == "MaximallyIrreducibleCause(mechanism=b, cause purview=c, φ=1.0)"


# ---------------------------------------------------------------------------
# Task 14: System, Substrate, Node, and state-spec display
# ---------------------------------------------------------------------------


def _basic_system():
    pyphi.config.progress_bars = False
    return pyphi.examples.basic_system()


def test_system_is_card():
    s = _basic_system()
    out = repr(s)
    assert out.startswith("╭─ System")
    assert "│ State       (1, 0, 0)" in out
    assert 'class="pyphi-card"' in s._repr_html_()
    with pyphi.config.override(repr_verbosity=0):
        assert repr(s) == "System(ABC)"  # compact form retained


def test_system_str_equals_repr():
    s = _basic_system()
    assert str(s) == repr(s)
    with pyphi.config.override(repr_verbosity=0):
        assert str(s) == repr(s) == "System(ABC)"


def test_system_compact_matches_expected_label_subset():
    """The one-line form names the units of the system, not of the substrate."""
    from pyphi.substrate import Substrate
    from pyphi.system import System

    sub = pyphi.examples.basic_substrate()
    sub2 = Substrate(sub.joint_tpm(), unit_labels=("A", "B", "C"))
    sys = System(sub2, (0, 0, 0), subset=("B", "C"))
    with pyphi.config.override(repr_verbosity=0):
        assert str(sys) == "System(BC)"


def test_substrate_is_card():
    s = _basic_system()
    sub = s.substrate
    out = repr(sub)
    assert out.startswith("╭─ Substrate")
    assert "Connectivity" in out  # connectivity grid section
    assert "TPM" in out  # embedded TPM grid section
    assert 'class="pyphi-card"' in sub._repr_html_()
    with pyphi.config.override(repr_verbosity=0):
        assert repr(sub).startswith("Substrate(")  # compact form retained


def test_system_unit_is_leaf():
    s = _basic_system()
    unit = s.units[0]
    out = repr(unit)
    assert out == unit.label
    assert "╭" not in out
    assert 'class="pyphi-leaf"' in unit._repr_html_()
    assert 'class="pyphi-card"' not in unit._repr_html_()


def test_unit_state_is_leaf():
    from pyphi.models.state_specification import UnitState

    us_on = UnitState(0, 1, "A")
    us_off = UnitState(0, 0, "A")
    assert repr(us_on) == "A"
    assert repr(us_off) == "a"
    assert 'class="pyphi-leaf"' in us_on._repr_html_()
    assert 'class="pyphi-card"' not in us_on._repr_html_()


def test_state_specification_is_card():
    s = _basic_system()
    sia = s.sia()
    spec = sia.system_state.cause
    out = repr(spec)
    assert "╭" in out
    assert "Direction" in out
    assert "Purview" in out
    assert "Specified state" in out
    assert 'class="pyphi-card"' in spec._repr_html_()


def test_system_state_specification_is_card():
    s = _basic_system()
    sia = s.sia()
    sys_state = sia.system_state
    out = repr(sys_state)
    assert "╭" in out
    assert "Cause" in out
    assert "Effect" in out
    assert "Purview" in out
    assert "Specified state" in out
    assert 'class="pyphi-card"' in sys_state._repr_html_()


def test_specified_states_low_verbosity_compact():
    from pyphi.models.state_specification import SystemStateSpecification

    system_state = _basic_system().sia().system_state
    cause = system_state.cause
    with pyphi.config.override(repr_verbosity=0):
        assert repr(cause) == (
            "StateSpecification(CAUSE, "
            f"{cause.purview_label}, i_spec={cause.intrinsic_specification})"
        )
        assert repr(system_state) == (
            f"SystemStateSpecification(cause={cause.purview_label}, "
            f"effect={system_state.effect.purview_label})"
        )
        one_side = SystemStateSpecification(cause=cause, effect=None)
        assert repr(one_side).endswith("effect=None)")


# ---------------------------------------------------------------------------
# Task 15: Actual-causation and relations display
# ---------------------------------------------------------------------------


def _ac_transition():
    """Small OR-gate transition used throughout the AC display tests."""
    import numpy as np

    from pyphi import actual
    from pyphi.substrate import Substrate

    pyphi.config.progress_bars = False
    tpm = np.array(
        [
            [0, 0.5, 0.5],
            [0, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
            [1, 0.5, 0.5],
        ]
    )
    cm = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]])
    substrate = Substrate(tpm, cm)
    return actual.Transition(substrate, (0, 1, 1), (1, 0, 0), (1, 2), (0,))


def _ac_account_and_sia():
    from pyphi import actual
    from pyphi.conf import presets

    t = _ac_transition()
    with pyphi.config.override(**presets.iit3):
        acc = actual.account(t)
        acsia = actual.sia(t)
    return acc, acsia


def test_account_is_card():
    acc, _ = _ac_account_and_sia()
    out = repr(acc)
    assert out.startswith("╭")
    assert "Causal links" in out
    assert "Σα" in out


def test_account_html_is_card():
    acc, _ = _ac_account_and_sia()
    assert 'class="pyphi-card"' in acc._repr_html_()


def test_account_html_has_table():
    acc, _ = _ac_account_and_sia()
    html = acc._repr_html_()
    assert "<table" in html
    assert "Direction" in html
    assert "Mechanism" in html


def test_account_low_verbosity_compact():
    acc, _ = _ac_account_and_sia()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(acc)
    assert out.startswith("Account(")
    assert "links" in out


def test_acsia_is_card():
    _, acsia = _ac_account_and_sia()
    out = repr(acsia)
    assert out.startswith("╭")
    assert "│ 𝒜 " in out
    assert "│ α " not in out
    assert "Direction" in out
    assert "System" in out


def test_acsia_html_is_card():
    _, acsia = _ac_account_and_sia()
    assert 'class="pyphi-card"' in acsia._repr_html_()


def test_acsia_low_verbosity_compact():
    _, acsia = _ac_account_and_sia()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(acsia)
    assert out.startswith("AcSystemIrreducibilityAnalysis(𝒜=")


# ---------------------------------------------------------------------------
# Relations display
# ---------------------------------------------------------------------------


def _xor_relations():
    """XOR system with concrete relations (15 relations)."""
    pyphi.config.progress_bars = False
    s = pyphi.examples.xor_system()
    ces = s.ces()
    return ces.relations


def test_concrete_relations_is_card():
    rels = _xor_relations()
    out = repr(rels)
    assert out.startswith("╭")
    assert "Relations" in out
    assert "Σφ_r" in out


def test_concrete_relations_html_is_card():
    rels = _xor_relations()
    assert 'class="pyphi-card"' in rels._repr_html_()


def test_concrete_relations_html_has_table():
    rels = _xor_relations()
    html = rels._repr_html_()
    assert "<table" in html
    assert "φ<sub>r</sub>" in html  # φ_r header rendered as a subscript


def test_the_strongest_relations_are_listed_first():
    ces = pyphi.examples.iit4_2023_fig1a_system().ces()
    fold = ces.fold([(1,)])
    with pyphi.config.override(repr_max_table_rows=9):
        cards = [ces.relations, ces, fold.relations, fold]
        listed = [card._describe(2).sections[-1] for card in cards]
    for section, relations in zip(
        listed, [ces.relations] * 2 + [fold.relations] * 2, strict=True
    ):
        assert section.label.endswith("elations, strongest first")
        (table,) = section.body
        _, phis, degrees = zip(*table.rows, strict=True)
        assert list(phis) == sorted((r.phi for r in relations), reverse=True)[:9]
        assert table.overflow == len(relations) - 9
        # Relations with the same φ_r are in the order of their degree.
        assert sorted(zip([-phi for phi in phis], degrees, strict=True)) == [
            (-phi, degree) for phi, degree in zip(phis, degrees, strict=True)
        ]


def test_the_card_of_a_relation_names_its_distinctions():
    related = {(0, 1), (0, 2), (1, 2)}
    (relation,) = [r for r in _xor_relations() if r.mechanisms == related]
    card = repr(relation)
    assert "│ Relata    ab | ac | bc │\n" in card
    assert "│ φ_r       0.5          │\n" in card


def test_the_card_of_a_face_names_its_causes_and_effects():
    (relation,) = [r for r in _xor_relations() if r.mechanisms == {(0, 1), (0, 1, 2)}]
    assert len(relation.faces) == 9
    for face in relation.faces:
        rows = {row.label: row.value for row in face._describe(2).sections[0].rows}
        shown = {
            (mechanism, side)
            for side in ("CAUSE", "EFFECT")
            for mechanism in rows.get(f"{side.title()}s of", "").split(" | ")
            if mechanism
        }
        assert shown == {(r.mechanism_label, r.direction.name) for r in face}
        assert rows["Degree"] == len(face)


def test_relation_html_is_card():
    rels = _xor_relations()
    r = next(iter(rels))
    assert 'class="pyphi-card"' in r._repr_html_()


def test_relation_low_verbosity_compact():
    rels = _xor_relations()
    r = next(iter(rels))
    with pyphi.config.override(repr_verbosity=0):
        out = repr(r)
    assert out.startswith("Relation(")


# ---------------------------------------------------------------------------
# Distinction, Distinctions, Complex display
# ---------------------------------------------------------------------------


def _basic_distinctions():
    pyphi.config.progress_bars = False
    s = pyphi.examples.basic_system()
    return s.distinctions()


def _basic_distinction():
    return next(iter(_basic_distinctions()))


def _basic_complex():
    pyphi.config.progress_bars = False
    sub = pyphi.examples.basic_substrate()
    return sub.maximal_complex((0, 0, 0))


def test_distinction_describe_structure():
    d = _basic_distinction()
    desc = d._describe(2)
    assert desc.title == "Distinction"
    all_row_labels = [r.label for sec in desc.sections for r in sec.rows]
    assert "Mechanism" in all_row_labels
    assert "φ_d" in all_row_labels
    assert "Purview" in all_row_labels
    assert "Specified state" in all_row_labels
    section_labels = [sec.label for sec in desc.sections]
    assert "Cause" in section_labels
    assert "Effect" in section_labels


def test_distinction_repr_is_card():
    d = _basic_distinction()
    out = repr(d)
    assert out.startswith("╭─ Distinction")
    assert "Mechanism" in out
    assert "φ_d" in out


def test_distinction_html_is_card():
    d = _basic_distinction()
    assert 'class="pyphi-card"' in d._repr_html_()


def test_distinction_low_verbosity_compact():
    d = _basic_distinction()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(d)
    assert out.startswith("Distinction(")
    assert "φ_d=" in out


def test_distinctions_describe_structure():
    dists = _basic_distinctions()
    desc = dists._describe(2)
    # Title should be the concrete subclass name
    assert "Distinctions" in desc.title
    section_labels = [sec.label for sec in desc.sections]
    assert "Distinctions" in section_labels
    top_rows = [r.label for r in desc.sections[0].rows]
    assert "Distinctions" in top_rows
    assert "Σφ_d" in top_rows


def test_distinctions_table_has_headers():
    dists = _basic_distinctions()
    desc = dists._describe(2)
    distinctions_sec = next(sec for sec in desc.sections if sec.label == "Distinctions")
    assert len(distinctions_sec.body) == 1
    table = distinctions_sec.body[0]
    assert isinstance(table, Table)
    assert table.headers == ("Mechanism", "φ_d", "Cause purview", "Effect purview")
    assert len(table.rows) == len(dists)


def test_distinctions_repr_is_card():
    dists = _basic_distinctions()
    out = repr(dists)
    assert out.startswith("╭─")
    assert "Distinctions" in out


def test_distinctions_html_is_card():
    dists = _basic_distinctions()
    assert 'class="pyphi-card"' in dists._repr_html_()


def test_distinctions_low_verbosity_compact():
    dists = _basic_distinctions()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(dists)
    assert "distinctions" in out
    assert "Σφ_d=" in out


def test_complex_describe_structure():
    cx = _basic_complex()
    desc = cx._describe(2)
    assert desc.title == "Complex"
    all_row_labels = [r.label for sec in desc.sections for r in sec.rows]
    # A complex's system-level value is φₛ under IIT 4.0, not Φ.
    assert "φ_s" in all_row_labels
    assert "Units" in all_row_labels
    assert "Maximal complex" in all_row_labels
    assert "Excluded candidates" in all_row_labels


def test_complex_repr_is_card():
    cx = _basic_complex()
    out = repr(cx)
    assert out.startswith("╭─ Complex")
    assert "φ_s" in out
    assert "Maximal complex" in out


def test_complex_html_is_card():
    cx = _basic_complex()
    assert 'class="pyphi-card"' in cx._repr_html_()


def test_complex_low_verbosity_compact():
    cx = _basic_complex()
    with pyphi.config.override(repr_verbosity=0):
        out = repr(cx)
    assert out.startswith("Complex(")
    assert "φ_s=" in out
    assert "is_maximal=" in out


def test_excluded_candidate_is_leaf():
    from pyphi.models.complex import ExcludedCandidate

    ec = ExcludedCandidate((0, 1), 0.25)
    out = repr(ec)
    assert out.startswith("ExcludedCandidate(")
    assert "(0, 1)" in out
    assert "φ=0.25" in out
    assert "╭" not in out
    assert 'class="pyphi-leaf"' in ec._repr_html_()
    assert 'class="pyphi-card"' not in ec._repr_html_()


def _all_displayable_subclasses():
    """Every concrete Displayable subclass reachable after importing pyphi."""
    import pyphi  # noqa: F401  (ensure result modules are imported)
    from pyphi.display import Displayable

    seen, stack, out = set(), list(Displayable.__subclasses__()), []
    while stack:
        cls = stack.pop()
        if cls in seen:
            continue
        seen.add(cls)
        out.append(cls)
        stack.extend(cls.__subclasses__())
    return out


def test_every_displayable_type_overrides_describe():
    """Ship criterion: every result type renders via its own _describe()."""
    from pyphi.display.mixin import Displayable

    offenders = [
        cls.__name__
        for cls in _all_displayable_subclasses()
        if cls._describe is Displayable._describe
    ]
    assert not offenders, f"Displayable types without a _describe(): {offenders}"


_GOLDEN_IIT4_SIA = """\
╭─ SystemIrreducibilityAnalysis ────────────────────────╮
│ φ_s                         0.415037                  │
│ Normalized φ_s              0.207519                  │
│ System                      ABC                       │
│ Current state               (1, 0, 0)                 │
├─ Cause ───────────────────────────────────────────────┤
│ Specified state             (1, 1, 0)                 │
│ Intrinsic specification     3.0                       │
│ Intrinsic differentiation   0.0                       │
├─ Effect ──────────────────────────────────────────────┤
│ Specified state             (0, 0, 1)                 │
│ Intrinsic specification     3.0                       │
│ Intrinsic differentiation   0.0                       │
├─ MIP ─────────────────────────────────────────────────┤
│ Partition                   2 parts: A | BC; cut BC→A │
│ Tied MIPs                   0                         │
│     A   B   C                                         │
│ A   ·   ·   ·                                         │
│ B   ✕   ·   ·                                         │
│ C   ✕   ·   ·                                         │
╰───────────────────────────────────────────────────────╯"""


def test_iit4_sia_ascii_golden():
    """Exact-render anchor for the locked IIT 4.0 SIA card."""
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    assert repr(sia) == _GOLDEN_IIT4_SIA


def test_iit4_sia_full_verbosity_shows_margins():
    """Margin rows appear at FULL verbosity; the default card is unchanged
    (covered by test_iit4_sia_ascii_golden)."""
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    with pyphi.config.override(repr_verbosity=3):
        out = repr(sia)
    assert "Selection margin" in out
    assert "State margin" in out
    assert "Effectively tied" in out


def test_capped_table_respects_config_and_records_overflow():
    from pyphi.display.tables import capped_table

    items = list(range(100))
    with pyphi.config.override(repr_max_table_rows=10):
        t = capped_table(("n",), items, lambda i: (i,), total=len(items))
    assert len(t.rows) == 10
    assert t.overflow == 90


def test_ascii_table_shows_overflow_line():
    t = Table(headers=("n",), rows=(("1",), ("2",)), overflow=98)
    lines = ascii_backend._format_table(t)
    assert lines[-1] == "… 98 more"


def test_html_table_is_scrollable_and_shows_overflow():
    t = Table(headers=("n",), rows=(("1",),), overflow=5)
    out = html_backend._table_html(t)
    assert "pyphi-scroll" in out
    assert "… 5 more" in out


def test_ces_distinctions_table_truncates_under_config_cap():
    pyphi.config.progress_bars = False
    ces = pyphi.examples.basic_system().ces()  # 2 distinctions
    with pyphi.config.override(repr_max_table_rows=1):
        out = repr(ces)
    assert "… 1 more" in out  # 2 distinctions, cap 1 -> 1 hidden


def test_distinctions_table_colors_cause_effect_purview_headers():
    pyphi.config.progress_bars = False
    h = pyphi.examples.basic_system().ces()._repr_html_()
    # Inline color (not just a class) so the tone beats the more-specific
    # ``table.pyphi-table th`` rule and notebook front-ends' own table CSS.
    assert 'style="color:#D55C00">Cause purview' in h
    assert 'style="color:#009E73">Effect purview' in h


def test_unresolved_distinctions_colors_purview_headers():
    from pyphi.models.distinctions import UnresolvedDistinctions

    pyphi.config.progress_bars = False
    distinctions = pyphi.examples.basic_system().ces().distinctions
    unresolved = UnresolvedDistinctions(tuple(distinctions))
    h = unresolved._repr_html_()
    assert 'style="color:#D55C00">Cause purview' in h
    assert 'style="color:#009E73">Effect purview' in h


def test_account_links_table_colors_direction_cells():
    from pyphi import actual

    pyphi.config.progress_bars = False
    account = actual.account(pyphi.examples.prevention_transition())
    h = account._repr_html_()
    # Per-cell direction coloring: CAUSE cells orange, EFFECT cells green.
    assert 'style="color:#D55C00">' in h  # a CAUSE link cell
    assert 'style="color:#009E73">' in h  # an EFFECT link cell


def test_cut_grid_html_uses_inline_alignment():
    from pyphi.direction import Direction
    from pyphi.display.render.html import _table_html
    from pyphi.models.partitions import DirectedBipartition
    from pyphi.models.partitions import _cut_grid

    html = _table_html(_cut_grid(DirectedBipartition(Direction.EFFECT, (0,), (1, 2))))
    assert "pyphi-grid" in html
    assert "text-align:center" in html  # data/header columns centered inline
    assert "text-align:right" in html  # row-label column
    assert "pyphi-scroll" not in html  # grids are not wrapped/scrolled


# ---------------------------------------------------------------------------
# TPM display
# ---------------------------------------------------------------------------


def _binary_factored_tpm():
    pyphi.config.progress_bars = False
    return pyphi.examples.prevention_transition().substrate.tpm


def test_factored_tpm_is_displayable_card():
    tpm = _binary_factored_tpm()
    r = repr(tpm)
    assert r.startswith("╭")  # boxed card, not a one-line repr
    assert "FactoredTPM" in r
    assert "P(next unit on | current state)" in r
    assert "(0, 0, 0)" in r  # a state-by-unit row label
    h = tpm._repr_html_()
    assert "pyphi-grid" in h


def test_joint_tpm_is_displayable_card():
    import numpy as np

    tpm = _binary_factored_tpm()
    joint = pyphi.JointTPM(np.asarray(tpm.to_joint()))  # explicit-alphabet joint
    r = repr(joint)
    assert r.startswith("╭")
    assert "JointTPM" in r
    assert "P(next unit on | current state)" in r
    assert "pyphi-grid" in joint._repr_html_()


def test_factored_tpm_low_verbosity_compact():
    tpm = _binary_factored_tpm()
    with pyphi.config.override(repr_verbosity=0):
        r = repr(tpm)
    assert r == "FactoredTPM(n_units=3, alphabet_sizes=(2, 2, 2))"


def test_tpm_grid_scrolls_and_overflows_when_capped():
    tpm = _binary_factored_tpm()  # 8 states
    with pyphi.config.override(repr_max_table_rows=3):
        r = repr(tpm)
        h = tpm._repr_html_()
    assert "… 5 more" in r  # 8 states, cap 3 -> 5 hidden
    assert "… 5 more" in h
    assert "pyphi-scroll" in h  # tall/overflowing grid scrolls


def test_non_binary_factored_tpm_distribution_grid():
    pyphi.config.progress_bars = False
    # p53-Mdm2: P ternary, Mc/Mn binary -> alphabet_sizes (3, 2, 2); labels P/Mc/Mn
    tpm = pyphi.examples.gomez_p53_mdm2_substrate().tpm
    r = repr(tpm)
    assert r.startswith("╭")
    assert "P(next unit = state | current state)" in r
    assert "P=2" in r  # ternary unit P's third next-state column
    assert "Mc=0" in r  # binary unit Mc's next-state column
    h = tpm._repr_html_()
    assert "pyphi-grid" in h


def _tpm_header_columns(tpm) -> list[str]:
    """The column names from a TPM card's 'state ...' header row."""
    for line in repr(tpm).splitlines():
        cols = line.replace("│", "").split()  # ['state', col0, col1, ...]
        if cols and cols[0] == "state":
            return cols
    raise AssertionError("no state-by-unit header row found")


def test_factored_tpm_uses_substrate_node_labels():
    pyphi.config.progress_bars = False
    # Binary substrate with explicit node labels A/B/F -> labeled columns.
    tpm = pyphi.examples.prevention_transition().substrate.tpm
    assert tpm.unit_labels == ("A", "B", "F")
    assert _tpm_header_columns(tpm) == ["state", "A", "B", "F"]


def test_factored_tpm_without_labels_uses_indices():
    import numpy as np

    pyphi.config.progress_bars = False
    tpm = pyphi.FactoredTPM(factors=[np.full((2, 2, 2), 0.5)] * 2)
    assert tpm.unit_labels is None
    assert _tpm_header_columns(tpm) == ["state", "0", "1"]


def test_factored_tpm_node_labels_survive_pickle():
    import pickle

    pyphi.config.progress_bars = False
    tpm = pyphi.examples.prevention_transition().substrate.tpm
    restored = pickle.loads(pickle.dumps(tpm))
    assert restored.unit_labels == ("A", "B", "F")


def test_factored_tpm_to_xarray():
    pytest.importorskip("xarray")
    import numpy as np

    tpm = _binary_factored_tpm()
    ds = tpm.to_xarray()
    assert list(ds.data_vars) == ["unit_0", "unit_1", "unit_2"]
    # unit i's "on" slot matches the factor's P(on).
    assert np.allclose(np.asarray(ds["unit_2"].isel(u2_next=1)), tpm.factor(2)[..., 1])


def test_joint_tpm_to_xarray():
    pytest.importorskip("xarray")
    import numpy as np

    tpm = _binary_factored_tpm()
    joint = np.asarray(tpm.to_joint())
    da = pyphi.JointTPM(joint).to_xarray()
    assert da.dims == ("u0", "u1", "u2", "unit", "out")
    assert np.allclose(np.asarray(da), joint)


def test_tpm_to_xarray_without_xarray_raises(monkeypatch):
    import builtins

    tpm = _binary_factored_tpm()
    real_import = builtins.__import__

    def _no_xarray(name, *args, **kwargs):
        if name == "xarray":
            raise ImportError("no xarray")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_xarray)
    with pytest.raises(ImportError, match="xarray"):
        tpm.to_xarray()


def test_substrate_card_has_connectivity_and_tpm_grids():
    pyphi.config.progress_bars = False
    h = pyphi.examples.basic_system().substrate._repr_html_()
    assert h.count("pyphi-grid") >= 2  # connectivity grid + embedded TPM grid


def test_sia_mip_embeds_cut_grid():
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    assert "✕" in repr(sia)  # MIP cut grid marks severed edges
    assert "pyphi-grid" in sia._repr_html_()


def test_html_renders_subscripts():
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    assert "φ<sub>s</sub>" in sia._repr_html_()  # φ_s row label
    ces = pyphi.examples.basic_system().ces()
    assert "φ<sub>d</sub>" in ces._repr_html_()  # φ_d table header


def test_ascii_does_not_render_subscripts():
    pyphi.config.progress_bars = False
    out = repr(pyphi.examples.basic_system().sia())
    assert "φ_s" in out  # ASCII keeps the underscore form
    assert "<sub>" not in out


def test_ces_card_embeds_relations_table():
    pyphi.config.progress_bars = False
    ces = pyphi.examples.xor_system().ces()  # 15 concrete relations
    out = repr(ces)
    assert "├─ Relations" in out  # relations section in ASCII card
    assert "Relata (mechanisms)" in out
    h = ces._repr_html_()
    assert "Relata (mechanisms)" in h  # and in HTML


def test_system_card_embeds_conditioned_tpms():
    from pyphi.system import System

    pyphi.config.progress_bars = False
    sub = pyphi.examples.basic_system().substrate
    sys = System(
        sub, (1, 0, 0), subset=(1, 2)
    )  # subset {B,C}; A is background, fixed at 1
    out = repr(sys)
    assert "│ Units              BC" in out
    assert "│ State              (0, 0)" in out
    assert "│ Background units   A" in out
    assert "│ Background state   (1,)" in out
    assert "Connectivity" in out
    assert "Cause TPM" in out and "Effect TPM" in out
    h = sys._repr_html_()
    assert "pyphi-cause" in h and "pyphi-effect" in h  # cause/effect toned


# ---------------------------------------------------------------------------
# Verbosity gating
# ---------------------------------------------------------------------------


def test_system_marginals_gated_to_high_verbosity():
    from pyphi.system import System

    pyphi.config.progress_bars = False
    sub = pyphi.examples.basic_system().substrate
    sysm = System(sub, (1, 0, 0), subset=(1, 2))
    with pyphi.config.override(repr_verbosity=1):  # MEDIUM
        out = repr(sysm)
    assert "Connectivity" in out
    assert "Cause TPM" not in out  # marginals omitted...
    assert "_cause_marginals" not in sysm.__dict__  # ...and not computed
    with pyphi.config.override(repr_verbosity=2):  # HIGH (default)
        assert "Cause TPM" in repr(sysm)
    assert sysm.__dict__.get("_cause_marginals")  # computed only at HIGH


def test_substrate_tpm_grid_gated_to_high_verbosity():
    pyphi.config.progress_bars = False
    sub = pyphi.examples.basic_system().substrate
    with pyphi.config.override(repr_verbosity=1):  # MEDIUM
        out = repr(sub)
        assert "Connectivity" in out and "├─ TPM" not in out
    with pyphi.config.override(repr_verbosity=2):  # HIGH
        assert "├─ TPM" in repr(sub)


def test_low_verbosity_is_compact_leaf_in_both_backends():
    pyphi.config.progress_bars = False
    sia = pyphi.examples.basic_system().sia()
    with pyphi.config.override(repr_verbosity=0):  # LOW
        assert repr(sia).startswith("SystemIrreducibilityAnalysis(")
        assert "╭" not in repr(sia)
        h = sia._repr_html_()
    assert 'class="pyphi-leaf"' in h
    assert 'class="pyphi-card"' not in h


def test_ria_card_groups_sections():
    ria = _basic_ria()
    out = repr(ria)
    assert "├─ MIP" in out
    assert "├─ Ties" in out
    assert "├─ Repertoire" in out


def test_ria_cut_grid_only_at_full_verbosity():
    ria = _basic_ria()  # its MIP severs a connection
    with pyphi.config.override(repr_verbosity=2):  # HIGH
        assert "✕" not in repr(ria)  # concise partition only
    with pyphi.config.override(repr_verbosity=3):  # FULL
        assert "✕" in repr(ria)  # cut-matrix grid shown


def test_mice_purview_ties_in_ties_section():
    out = repr(_basic_mic())
    ties_at = out.index("Ties")
    assert "Purview ties" in out[ties_at:]  # grouped with the other tie counts


def test_repertoire_table_distribution_rows():
    import numpy as np

    from pyphi.models.ria import _repertoire_table

    rep = np.array([0.1, 0.9])
    t = _repertoire_table(rep, None, mark_states=[])
    assert t.headers == ("state", "Pr")
    assert t.rows == (("(0,)", 0.1), ("(1,)", 0.9))
    # paired with a partitioned repertoire of matching shape -> third column
    t2 = _repertoire_table(rep, np.array([0.5, 0.5]), mark_states=[(1,)])
    assert t2.headers == ("state", "Pr", "Pr (cut)")
    assert ("(1,) *", 0.9, 0.5) in t2.rows  # tied state marked


def test_repr_verbosity_3_is_valid_and_maximal():
    with pyphi.config.override(repr_verbosity=3):
        assert pyphi.config.infrastructure.repr_verbosity == 3


def test_ces_embeds_sia_card_at_full_verbosity():
    pyphi.config.progress_bars = False
    ces = pyphi.examples.basic_system().ces()
    with pyphi.config.override(repr_verbosity=2):  # HIGH (default)
        assert "System irreducibility" not in repr(ces)
    with pyphi.config.override(repr_verbosity=3):  # FULL
        out = repr(ces)
        h = ces._repr_html_()
    # The SIA is embedded flat (its sections become CES sections), not as a
    # nested card — matching how every other card embeds a sub-object.
    assert "├─ System irreducibility" in out
    assert "├─ Cause" in out and "├─ Effect" in out and "├─ MIP" in out
    assert "╭─ SystemIrreducibilityAnalysis" not in out  # no nested box
    assert h.count('class="pyphi-card"') == 1  # single card, no nesting


def test_specification_row_label_is_the_same_under_every_version():
    """The per-direction row is "Intrinsic specification" under IIT 4.0 as
    published in 2023 too, where the paper calls the quantity intrinsic
    information: PyPhi uses one name per quantity."""
    from pyphi.conf import presets

    for preset in (presets.iit4_2026, presets.iit4_2023):
        with pyphi.config.override(**preset, progress_bars=False):
            card = repr(pyphi.examples.basic_system().sia())
        assert "Intrinsic specification" in card
        assert "Intrinsic information" not in card


def test_ascii_card_shares_one_label_column_across_sections():
    """Values line up down the whole card, not per section."""
    d = Description(
        title="Demo",
        sections=(
            Section(label=None, rows=(Row("Φ", 1.5), Row("φ_s", 0.4))),
            Section(label="System", rows=(Row("Requirement binds", "x"),)),
        ),
    )
    out = ascii_backend.render(d, verbosity=2)
    lines = out.splitlines()
    value_cols = [line.index("1.5") for line in lines if "1.5" in line]
    value_cols += [
        line.index("x", line.index("binds"))
        for line in lines
        if "Requirement binds" in line
    ]
    assert len(value_cols) == 2
    assert len(set(value_cols)) == 1


def test_html_card_emits_label_column_width():
    d = Description(
        title="Demo",
        sections=(
            Section(label=None, rows=(Row("Φ", 1.5),)),
            Section(label="System", rows=(Row("Requirement binds", "x"),)),
        ),
    )
    out = html_backend.render(d, verbosity=2)
    assert 'class="pyphi-card" style="--pc-kcol:17ch"' in out
    assert out.count('<th scope="row" class="pyphi-k" style="width:var(--pc-kcol)"') == 2


def test_html_card_key_values_are_table_rows():
    """Key/value rows survive HTML-to-text conversion, which drops CSS grids."""
    d = Description(
        title="Demo",
        sections=(Section(label=None, rows=(Row("φ_s", 1.5),)),),
    )
    out = html_backend.render(d, verbosity=2)
    assert '<table class="pyphi-kv"><tr><th scope="row"' in out
    assert 'title="φ_s"' in out  # plain-text hint for the subscripted symbol
    assert "φ<sub>s</sub></th>" in out
    assert '<td class="pyphi-vcell"><span class="pyphi-v">1.5</span></td></tr>' in out


class _Printer:
    """The two parts of IPython's pretty printer that ``_repr_pretty_`` reads."""

    def __init__(self, stack):
        self.stack = stack
        self.out = ""

    def text(self, s):
        self.out += s


def test_repr_pretty_uses_compact_form_only_when_nested():
    substrate = pyphi.examples.basic_substrate()
    sia = pyphi.analyze(substrate, (1, 1, 0), compute="sia")
    alone = _Printer(stack=[sia])
    sia._repr_pretty_(alone, cycle=False)
    assert alone.out.startswith("╭")
    nested = _Printer(stack=[[sia], sia])
    sia._repr_pretty_(nested, cycle=False)
    assert nested.out == sia._compact_repr()


def test_ipython_pretty_prints_compact_form_inside_containers():
    """A list of results prints one compact line per item, not stacked cards."""
    pretty = pytest.importorskip("IPython.lib.pretty").pretty

    substrate = pyphi.examples.basic_substrate()
    sia = pyphi.analyze(substrate, (1, 1, 0), compute="sia")
    alone = pretty(sia)
    listed = pretty([sia, sia])
    assert alone.startswith("╭")
    assert "╭" not in listed
    assert listed.count(sia._compact_repr()) == 2


def test_analysis_card_states_the_system_and_its_specified_states():
    """The System section names the units, the current state, and the states
    the system specifies, before the MIP."""
    analysis = pyphi.analyze(pyphi.examples.basic_substrate(), (1, 1, 0))
    lines = repr(analysis).splitlines()
    labels = [line.split("│")[1].split("  ")[0].strip() for line in lines if "│" in line]
    system_labels = labels[labels.index("Units") :]
    assert system_labels[:5] == [
        "Units",
        "Current state",
        "Specified cause state",
        "Specified effect state",
        "MIP",
    ]
    assert "│ Units                    ABC" in repr(analysis)
    assert "│ Current state            (1, 1, 0)" in repr(analysis)


def test_large_sparse_substrate_and_system_cards_are_capped():
    """64+ unit sparse substrates keep bounded display grids and never crash System repr."""
    n = 70
    parents = [tuple(sorted(((i - 1) % n, (i + 1) % n))) for i in range(n)]
    table = np.array([[[0.9, 0.1], [0.5, 0.5]], [[0.5, 0.5], [0.1, 0.9]]])
    sub = pyphi.Substrate.from_factors([table] * n, parents)

    sub_text = repr(sub)
    sub_lines = sub_text.splitlines()
    assert len(sub_lines) < 100
    assert max(len(line) for line in sub_lines) < 150
    assert "…+54" in sub_text
    assert "Edges" in sub_text
    assert "… ~1.18e+21 more" in sub_text

    tpm_text = repr(sub.tpm)
    assert "~1.18e+21 states" in tpm_text
    assert "…+54" in tpm_text

    with pyphi.config.override(repr_verbosity=0):
        compact_sub = repr(sub)
        compact_tpm = repr(sub.tpm)
    assert "edges=140" in compact_sub
    assert "alphabet=2" in compact_tpm
    assert len(compact_sub) < 120

    sys_obj = pyphi.System(sub, (0,) * n, subset=(0, 1, 2))
    sys_text = repr(sys_obj)
    assert sys_text.startswith("╭─ System")
    # The background input of u0 was ON with a probability of 0.188 (Eq. 4).
    assert "├─ Cause TPM" in sys_text
    assert "(0, 0, 0)   0.175061   0.1   0.175061" in sys_text
    assert "├─ Effect TPM" in sys_text
    assert max(len(line) for line in sys_text.splitlines()) < 120


@pytest.mark.parametrize(
    ("state", "limit", "reason"),
    [
        ((0, 1, 0), 2**27, "undefined, since no state leads to the current one"),
        ((1, 0, 0), 1, "too large to compute"),
    ],
)
def test_system_card_without_a_cause_tpm(monkeypatch, state, limit, reason):
    """A system is displayed even if its cause probabilities cannot be computed."""
    from pyphi.core.tpm import marginalization

    monkeypatch.setattr(marginalization, "_SMALL_PRODUCT", 1)
    monkeypatch.setattr(marginalization, "_MAX_INTERMEDIATE_ELEMENTS", limit)
    # No state leads to (0, 1, 0), and the second unit reads all three.
    tpm = [
        [0, 0, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [1, 1, 1],
        [1, 1, 0],
    ]
    substrate = pyphi.Substrate(np.array(tpm))
    with pyphi.config.override(validate_system_states=False):
        text = repr(pyphi.System(substrate, state, subset=(0, 1)))
    assert f"│ {reason}" in text
    assert "├─ Effect TPM" in text

    # Large non-binary TPM columns are capped as well.
    k_table = np.full((3, 3), 1 / 3)
    k_tpm = pyphi.FactoredTPM.from_factors([k_table] * 20, [(i,) for i in range(20)])
    k_text = repr(k_tpm)
    assert "…+44" in k_text
    assert max(len(line) for line in k_text.splitlines()) < 240

    # Large partition cut grids share the same matrix cap.
    from pyphi.models.partitions import DirectedBipartition
    from pyphi.models.partitions import _cut_grid

    cut = DirectedBipartition(
        pyphi.Direction.EFFECT, tuple(range(10)), tuple(range(10, 25))
    )
    grid = _cut_grid(cut)
    assert grid.overflow == 9
    assert grid.headers[-1] == "…+9"


def test_estimate_and_intrinsic_units_results_render_as_cards():
    sub = pyphi.examples.basic_substrate()
    rng = np.random.default_rng(0)
    states = sub.simulate((1, 0, 0), 30, rng=rng)
    posterior = pyphi.estimate_substrate(
        states, regime="observational", unit_labels=("A", "B", "C")
    )
    iu = pyphi.macro.intrinsic_units(sub, (1, 0, 0))

    for obj, title in (
        (posterior.coverage, "CoverageReport"),
        (posterior, "SubstratePosterior"),
        (iu, "IntrinsicUnitsResult"),
    ):
        text = repr(obj)
        assert text == str(obj)
        assert text.startswith(f"╭─ {title}")
        assert 'class="pyphi-card"' in obj._repr_html_()
        with pyphi.config.override(repr_verbosity=0):
            low = repr(obj)
            assert low.startswith(f"{title}(")
            assert "╭" not in low

    df_post = posterior.to_pandas()
    assert len(df_post) == posterior.n_states * sum(posterior.alphabet)
    assert {"state", "unit", "next_state", "alpha", "mean", "count"} <= set(
        df_post.columns
    )
    df_iu = iu.to_pandas()
    assert len(df_iu) == len(iu.units)
    assert {"micro_constituents", "micro_grain", "mapping"} <= set(df_iu.columns)


def test_format_value_nonfinite_and_format_column_generator():
    from pyphi.display.numbers import format_column
    from pyphi.display.numbers import format_value

    assert format_value(float("inf")) == "inf"
    assert format_value(float("-inf")) == "-inf"
    assert format_value(float("nan")) == "nan"
    assert format_value(3.0) == "3.0"
    assert format_value(1e7) == "1e+07"

    # Generators must not be exhausted before type-checking in format_column.
    assert format_column(x for x in ("a", "bb")) == ["a", "bb"]
    assert format_column(x for x in (1.5, 10.25)) == [" 1.5 ", "10.25"]
