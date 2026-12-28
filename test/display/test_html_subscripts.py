"""HTML cards subscript the symbols PyPhi writes and no other text.

A card's titles, subtitles, section labels, row labels and table headers
carry both symbols written by the library (``φ_s``, ``Σφ_r``) and text the
user supplied, such as node labels. Only the former are rendered with
``<sub>``; an underscore in a node label is part of the label.
"""

from __future__ import annotations

import re
from html import escape

import pytest

import pyphi
from pyphi import examples
from pyphi.display.description import Description
from pyphi.display.description import Row
from pyphi.display.description import Section
from pyphi.display.description import Table
from pyphi.display.render import html as html_backend
from test.conftest import IIT_4_CONFIG

UNDERSCORE_LABELS = ("n_1", "pre_synaptic", "x_y_z")

# Every label that a card writes with an underscore subscript, and its
# rendered form.
LIBRARY_SYMBOLS = {
    "φ_s": "φ<sub>s</sub>",
    "Normalized φ_s": "Normalized φ<sub>s</sub>",
    "φ_s = 0.133873": "φ<sub>s</sub> = 0.133873",
    "Why φ_s = 0": "Why φ<sub>s</sub> = 0",
    "Δφ_s = 0.0": "Δφ<sub>s</sub> = 0.0",
    "ΔΦ_s = +0.10": "ΔΦ<sub>s</sub> = +0.10",
    "Φ_s = 0.0": "Φ<sub>s</sub> = 0.0",
    "φ_d": "φ<sub>d</sub>",
    "Σφ_d": "Σφ<sub>d</sub>",
    "Φ_d (contribution)": "Φ<sub>d</sub> (contribution)",
    "φ_r": "φ<sub>r</sub>",
    "Σφ_r": "Σφ<sub>r</sub>",
    "Σφ_r (apportioned)": "Σφ<sub>r</sub> (apportioned)",
    "Σφ_r lower bound": "Σφ<sub>r</sub> lower bound",
    "Σφ_r upper bound": "Σφ<sub>r</sub> upper bound",
    "φ_c": "φ<sub>c</sub>",
    "φ_e": "φ<sub>e</sub>",
    "φ_cause": "φ<sub>cause</sub>",
    "φ_effect": "φ<sub>effect</sub>",
    "Specified-state margin (i_spec)": "Specified-state margin (i<sub>spec</sub>)",
    "Specified-cause-state margin (i_spec)": (
        "Specified-cause-state margin (i<sub>spec</sub>)"
    ),
    "i_diff": "i<sub>diff</sub>",
}

# Text with an underscore that is not one of the library's symbols.
NOT_SYMBOLS = (
    *UNDERSCORE_LABELS,
    "i_1",  # a unit named like an information term, with another suffix
    "pi_spec",  # the information term inside a longer word
    "i_spec_2",
    "φ_1",  # the library's stem with a subscript it does not write
    "φ_s_1",
    "φ_sx",
    "xφ_s",
    "α_1",
    "A_s",
    "II_c",
    "snake_case_label",
)


@pytest.mark.parametrize(("text", "expected"), list(LIBRARY_SYMBOLS.items()))
def test_library_symbol_is_subscripted(text, expected):
    assert html_backend.subscripts(escape(text)) == expected
    # The underscore spelling travels along as a plain-text hint.
    assert html_backend._sub_title(text) == f' title="{escape(text)}"'


@pytest.mark.parametrize("text", NOT_SYMBOLS)
def test_other_underscores_are_rendered_as_written(text):
    assert html_backend.subscripts(escape(text)) == text
    assert html_backend._sub_title(text) == ""


def test_symbol_is_subscripted_next_to_user_text():
    text = "3 units · n_1, pre_synaptic, φ_s"
    assert html_backend.subscripts(text) == "3 units · n_1, pre_synaptic, φ<sub>s</sub>"


def test_rendered_card_subscripts_only_symbols():
    """Every position the renderer subscripts, with a label in each."""
    label = "pre_synaptic"
    description = Description(
        title=f"Demo {label}",
        compact="",
        subtitle=f"3 units · {label}",
        sections=(
            Section(
                label=f"Section {label}",
                rows=(Row(label, 1.0), Row("φ_s", 0.5)),
                body=(Table(headers=(label, "φ_d"), rows=((1, 2.0),)),),
            ),
        ),
    )
    out = html_backend.render(description)
    assert re.findall(r"<sub>([^<]*)</sub>", out) == ["s", "d"]
    # Title, subtitle, section label, row label, table header.
    assert out.count(label) == 5


def _underscore_labelled_substrate():
    base = examples.iit4_2023_fig1a_substrate()
    return pyphi.Substrate.from_factored(
        base.factored_tpm, cm=base.cm, unit_labels=UNDERSCORE_LABELS
    )


def _cards(substrate, state=(0, 1, 1)):
    """Result objects whose cards show node labels, keyed by name."""
    with IIT_4_CONFIG, pyphi.config.override(relation_computation="CONCRETE"):
        analysis = pyphi.analyze(substrate, state)
    distinction = analysis.ces.distinctions[len(analysis.ces.distinctions) - 1]
    return {
        "substrate": substrate,
        "system": pyphi.System(substrate, state),
        "analysis": analysis,
        "sia": analysis.sia,
        "ces": analysis.ces,
        "distinctions": analysis.ces.distinctions,
        "distinction": distinction,
        "relations": analysis.ces.relations,
        "mice": distinction.cause,
        "ria": analysis.sia.cause,
        "partition": analysis.sia.partition,
        "system_state": analysis.sia.system_state,
        "fold": analysis.ces.fold([distinction]),
        "sia_explanation": analysis.sia.explain(),
        "distinction_explanation": distinction.explain(),
        "sia_diff": analysis.sia.diff(analysis.sia),
        "ces_diff": analysis.ces.diff(analysis.ces),
    }


# The ``(symbol, subscript)`` pairs that may appear in a rendered card.
_ALLOWED_SUBSCRIPTS = {
    (symbol, subscript)
    for symbol in ("φ", "Φ", "Σφ", "ΣΦ", "Δφ", "ΔΦ")
    for subscript in html_backend._PHI_SUBSCRIPTS
} | {("i", subscript) for subscript in html_backend._INFORMATION_SUBSCRIPTS}


@pytest.fixture(scope="module")
def underscore_cards():
    return _cards(_underscore_labelled_substrate())


@pytest.mark.parametrize("verbosity", [1, 2, 3, 4])
def test_cards_leave_underscores_in_node_labels(underscore_cards, verbosity):
    with pyphi.config.override(repr_verbosity=verbosity):
        rendered = {name: obj._repr_html_() for name, obj in underscore_cards.items()}
    for name, out in rendered.items():
        subscripts = set(re.findall(r"(\w*)<sub>([^<]*)</sub>", out))
        assert subscripts <= _ALLOWED_SUBSCRIPTS, (name, subscripts)
        for label in UNDERSCORE_LABELS:
            # No fragment of a label is lifted into a subscript.
            for fragment in label.split("_")[1:]:
                assert f"<sub>{fragment}</sub>" not in out.lower(), (name, label)
    # The cards that list the units show each label whole (state casing may
    # change its case).
    for name in ("substrate", "system", "analysis", "sia", "ces", "distinction"):
        lowered = rendered[name].lower()
        for label in UNDERSCORE_LABELS:
            assert label in lowered, (name, label)


def test_substrate_card_shows_underscore_labels_verbatim():
    out = _underscore_labelled_substrate()._repr_html_()
    assert "<sub>" not in out
    assert "n_1,pre_synaptic,x_y_z" in out


def _subscripted_texts(description):
    """The texts of a description that the HTML backend passes to ``subscripts``."""
    yield description.title
    if description.subtitle:
        yield description.subtitle
    for section in description.sections:
        if section.label:
            yield section.label
        for row in section.rows:
            yield row.label
        for component in section.body:
            if isinstance(component, Row):
                yield component.label
            elif isinstance(component, Table) and not component.grid:
                yield from component.headers


@pytest.mark.parametrize("verbosity", [2, 4])
def test_every_underscore_a_card_writes_is_a_known_symbol(verbosity):
    """With underscore-free node labels, every underscore in a card's labels
    is the library's own and must render as a subscript: a symbol missing
    from the renderer's list would show a raw underscore."""
    cards = _cards(examples.iit4_2023_fig1a_substrate())
    for name, obj in cards.items():
        for text in _subscripted_texts(obj._describe(verbosity)):
            rendered = html_backend.subscripts(escape(str(text)))
            assert "_" not in rendered, (name, text)
