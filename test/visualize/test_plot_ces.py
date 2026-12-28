"""What all views of ``plot_ces`` have in common: which structures and arguments they take."""

import numpy as np
import pytest

import pyphi
from pyphi import examples
from pyphi.formalism.iit4 import NullCauseEffectStructure
from pyphi.models.ces import CauseEffectStructure
from pyphi.visualize import HypergraphGeometry
from pyphi.visualize import highlight_phi_fold
from pyphi.visualize import plot_ces
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend
from test.visualize.structures import example_structure

VIEWS = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"layout": "bogus"}, ValueError, "unknown layout 'bogus'"),
        ({"order": "bogus"}, ValueError, "unknown order 'bogus'"),
        ({"rank": "bogus"}, ValueError, "unknown rank 'bogus'"),
        ({"size_by": "bogus"}, ValueError, "unknown size_by 'bogus'"),
        ({"color_by": "bogus"}, ValueError, "unknown color_by 'bogus'"),
        ({"max_relations": -1}, ValueError, "max_relations must be 0 or more"),
        ({"max_relations": 2.5}, TypeError, "max_relations must be an integer"),
        ({"show": "purviews"}, TypeError, r"pass \('purviews',\)"),
        ({"show": 3}, TypeError, "tuple of element names"),
        ({"show": ("purviews", "bogus")}, ValueError, r"element\(s\) \['bogus'\]"),
        ({"degrees": "2"}, TypeError, "degrees must be an integer"),
        ({"degrees": (2, "3")}, TypeError, "degrees must be an integer"),
        ({"star_min_degree": 7}, ValueError, "star_min_degree must be 2, 3, or 4"),
        ({"geometry": {"max_radius": 2}}, TypeError, "geometry must be a Hyper"),
    ],
)
def test_every_view_checks_every_argument(view, kwargs, error, match):
    # Also those that it does not use, so that a mistake in a name is noticed.
    with pytest.raises(error, match=match):
        plot_ces(example_structure("xor"), view=view, **kwargs)


def test_an_unknown_view_or_placement_is_answered_with_the_known_ones():
    with pytest.raises(ValueError, match="unknown view 'barycentric'") as error:
        plot_ces(example_structure("xor"), view="barycentric")
    assert all(repr(view) in str(error.value) for view in VIEWS)
    with pytest.raises(ValueError, match=r"'bogus'.*'mechanism_anchored', 'polygon'"):
        HypergraphGeometry(endpoint_placement="bogus")
    with pytest.raises(ValueError, match=r"'bogus'.*'mds', 'pca'"):
        HypergraphGeometry(embedding_method="bogus")


def test_an_analysis_is_accepted_and_other_objects_are_explained():
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        analysis = pyphi.analyze(examples.xor_substrate(), (0, 0, 0))
    ces = analysis.ces
    fold = ces.fold([ces.distinctions[0]])
    for plot, args in ((plot_ces, ()), (highlight_phi_fold, (fold,))):
        assert plot(analysis, *args).to_json() == plot(ces, *args).to_json()
    for wrong in (examples.xor_system(), examples.xor_substrate(), analysis.sia, 3):
        with pytest.raises(TypeError, match=r"analysis\.ces, or system\.ces\(\)") as e:
            plot_ces(wrong)
        assert type(wrong).__name__ in str(e.value)
    with pytest.raises(TypeError, match=r"highlight_phi_fold\(fold\)"):
        plot_ces(fold)


def test_the_lattice_refuses_what_only_other_views_can_show():
    ces = example_structure("xor")
    with pytest.raises(ValueError, match=r"'barycentric', 'sorted'$"):
        plot_ces(ces, layout="embedding")
    with pytest.raises(ValueError, match="unknown color_by 'role'"):
        plot_ces(ces, color_by="role")


@pytest.mark.parametrize("view", VIEWS)
def test_a_structure_without_distinctions_gives_an_empty_figure(view):
    fig = plot_ces(NullCauseEffectStructure(), view=view)
    assert not fig.data
    assert fig.layout.title.text == "0 distinctions"
    assert len(fig.layout.annotations) == 1


@pytest.mark.parametrize(
    ("preset", "reason"),
    [
        (pyphi.iit3, "No mechanism has an irreducible cause and effect"),
        (
            pyphi.iit4_2026,
            "No mechanism has an irreducible cause and effect that are congruent with "
            "those of the system",
        ),
    ],
)
def test_an_empty_figure_says_what_the_mechanisms_lack(preset, reason):
    with pyphi.config.override(**preset, progress_bars=False):
        if preset is pyphi.iit3:
            system = pyphi.System(pyphi.Substrate(np.full((4, 2), 0.5)), (0, 0))
            assert not system.all_distinctions()
        else:
            # Both mechanisms are irreducible, but not congruent with the system.
            tpm = [[0.9, 0.1], [0.5, 0.5], [0.5, 0.5], [0.1, 0.9]]
            system = pyphi.System(pyphi.Substrate(tpm), (0, 0))
            assert len(system.all_distinctions()) == 2
        ces = system.ces()
    assert not ces.distinctions
    (text,) = plot_ces(ces).layout.annotations
    assert text.text == reason


@pytest.mark.parametrize(
    ("status", "note"),
    [
        ("unique", None),
        (None, None),
        ("tied", "One of several equivalent structures with the same Φ."),
        ("indeterminate", "One of several different structures with the same Φ."),
        ("unknown", "Other structures may have the same Φ."),
        ("uncertified", "Another choice among ties may give a higher Φ."),
    ],
)
def test_a_note_says_if_ties_allow_other_structures(monkeypatch, status, note):
    ces = example_structure("xor")
    monkeypatch.setattr(CauseEffectStructure, "reading_status", status)
    figures = [plot_ces(ces, view=view) for view in VIEWS]
    figures.append(highlight_phi_fold(ces.fold([(0, 1)])))
    for fig in figures:
        *_, last = fig.layout.title.text.split("<br>")
        assert (last == f'<span style="font-size: 12px">{note}</span>') == bool(note)


@skip_if_no_emd_backend
@pytest.mark.parametrize("view", VIEWS)
def test_a_note_says_that_iit_3_has_no_relations(view):
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        ces = pyphi.formalism.iit3.ces(examples.xor_system())
    title = plot_ces(ces, view=view).layout.title.text
    assert title.endswith(">IIT 3.0 has no relations.</span>")


@pytest.mark.parametrize("view", VIEWS)
def test_partial_structures_and_units_with_three_states(view):
    scope = pyphi.CESScope.up_to_order(2)
    marginals = np.full((2, 3, 3, 3), 0.05)
    for a, b in np.ndindex(3, 3):
        marginals[0, a, b, b] = marginals[1, a, b, (a + b) % 3] = 0.9
    substrate = pyphi.Substrate(marginals=list(marginals), state_space=(0, 1, 2))
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        partial = pyphi.analyze(
            examples.iit4_2023_fig1a_substrate(), (1, 0, 0), scope=scope
        )
        ternary = pyphi.System(substrate, (1, 2)).ces()
    assert ternary.distinctions
    fig = plot_ces(ternary, view=view)
    assert fig.data
    assert "Only part" not in fig.layout.title.text
    title = partial.plot(view=view).layout.title.text
    assert ">Only part of the structure (|M| ≤ 2). Φ is a lower bound.</span>" in title
