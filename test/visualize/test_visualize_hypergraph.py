"""The 3-D view: causes, effects and relation faces, and Φ-folds within a structure.

The tests read the picture back. A line from a cause through a mechanism to an effect says
which markers belong to a distinction, and the lines that lead to a diamond say which
causes and effects overlap in a relation face.
"""

import math
import re
from collections import defaultdict
from itertools import combinations
from itertools import groupby

import numpy as np
import plotly.graph_objects as go
import pytest

import pyphi
from pyphi import examples
from pyphi.visualize import HypergraphGeometry
from pyphi.visualize import Theme
from pyphi.visualize import highlight_phi_fold
from pyphi.visualize import plot_ces
from pyphi.visualize import project_ces
from pyphi.visualize.render._hypergraph_layout import positions_3d
from test.conftest import IIT_3_CONFIG
from test.conftest import IIT_4_CONFIG
from test.conftest import skip_if_no_emd_backend
from test.visualize.structures import chosen_structure
from test.visualize.structures import example_structure
from test.visualize.structures import faces_by_definition
from test.visualize.structures import random_structure

LAYOUTS = ("barycentric", "sorted", "embedding")
THEME = Theme()


@pytest.fixture(
    scope="module", params=["iit4_2023_fig1a", "xor", "grid3", *range(6), "tied"]
)
def structure(request):
    if request.param == "tied":
        return tied_structure()
    if isinstance(request.param, int):
        return random_structure(request.param)
    return example_structure(request.param)


def tied_structure():
    """Four distinctions with the same purviews, whose mechanisms are in two directions
    from these."""
    mechanisms = ((0,), (1,), (0, 1), (2, 3))
    return chosen_structure([(m, 0.5, {0: 1}, {0: 1}) for m in mechanisms])


def draw(ces, **kwargs):
    return plot_ces(ces, view="hypergraph", **kwargs)


# --- Reading a picture --------------------------------------------------------


def points(trace):
    return [tuple(p) for p in np.column_stack([trace.x, trace.y, trace.z])]


def visible(fig):
    """Return the traces of a figure without that of the color bar, which has no points."""
    return [t for t in fig.data if not np.isnan(np.asarray(t.x, dtype=float)).all()]


def paths(trace):
    """Return the paths of a trace of lines. A gap follows each of them."""
    groups = groupby(points(trace), key=lambda point: math.isnan(point[0]))
    return [list(path) for is_gap, path in groups if not is_gap]


def rgba(color):
    """Return the numbers in a color, all from 0 to 1."""
    *channels, alpha = map(float, re.findall(r"[\d.]+", color))
    return (*(channel / 255 for channel in channels), alpha)


class Picture:
    """The distinctions and relation faces that a figure shows.

    Attributes
    ----------
    distinctions : dict
        For each label of a mechanism, those of its cause and its effect.
    faces : dict
        For each set of causes and effects, how their face looks. A cause has the number
        ``2 * i`` and an effect ``2 * i + 1``, where ``i`` is the position of its
        mechanism in ``mechanisms``.
    """

    def __init__(self, fig, mechanisms):
        kinds = defaultdict(list)
        for trace in fig.data:
            kinds[getattr(trace, "mode", trace.type)].append(trace)
        names = {
            point: name
            for trace in kinds["markers+text"] + kinds["text"]
            for point, name in zip(points(trace), trace.text, strict=True)
        }
        n_named = sum(len(t.text) for t in kinds["markers+text"] + kinds["text"])
        self.colors = {
            point: color
            for trace in kinds["markers+text"]
            for point, color in zip(points(trace), trace.textfont.color, strict=True)
        }
        self.number = {}
        self.distinctions = {}
        links = [p for t in kinds["lines"] for p in paths(t)]
        for cause, mechanism, effect in (path for path in links if len(path) == 3):
            i = mechanisms.index(names[mechanism])
            self.number |= {cause: 2 * i, effect: 2 * i + 1}
            assert names[mechanism] not in self.distinctions
            self.distinctions[names[mechanism]] = (names[cause], names[effect])
        # Every marker and every name has a place of its own.
        assert len(self.number) == len(self.colors) == 2 * len(self.distinctions)
        assert len(names) == n_named == 3 * len(self.distinctions)

        self.faces = {}
        for trace in kinds["mesh3d"]:
            corners = points(trace)
            for color, *ids in zip(
                trace.facecolor, trace.i, trace.j, trace.k, strict=True
            ):
                self._add((corners[i] for i in ids), form="triangle", color=rgba(color))
        for trace in kinds["lines"]:
            if trace.hovertext is not None:
                for k, path in enumerate(paths(trace)):
                    color, text = trace.line.color[3 * k], trace.hovertext[3 * k]
                    self._add(path, form="line", color=rgba(color), text=text)
        ends = defaultdict(list)
        for path in links:
            ends[path[0]].append(path[-1])
        for trace in kinds["markers"]:
            if trace.marker.symbol == "diamond":
                marker = trace.marker
                rows = zip(
                    points(trace),
                    marker.size,
                    marker.color,
                    trace.hovertext,
                    strict=True,
                )
                for center, size, color, text in rows:
                    look = {"size": size, "color": rgba(color), "text": text}
                    self._add(ends.pop(center), form="diamond", **look)

    def _add(self, corners, **look):
        members = frozenset(self.number[corner] for corner in corners)
        assert members not in self.faces
        self.faces[members] = look


def read(fig, ces):
    return Picture(fig, [node.label for node in project_ces(ces).nodes])


def name(units):
    """Return the labels of units, in upper case for ON and lower case for OFF."""
    labels = [
        unit.label.upper() if unit.state else unit.label.lower()
        for unit in sorted(units, key=lambda unit: unit.index)
    ]
    return ("" if all(len(label) == 1 for label in labels) else ",").join(labels)


# --- What is drawn -------------------------------------------------------------


@pytest.mark.parametrize("layout", LAYOUTS)
def test_lines_connect_the_cause_and_the_effect_of_each_mechanism(structure, layout):
    picture = read(draw(structure, layout=layout), structure)
    nodes = project_ces(structure).nodes
    assert picture.distinctions == {
        node.label: (name(d.cause.purview_units), name(d.effect.purview_units))
        for node, d in zip(nodes, structure.distinctions, strict=True)
    }
    # The colors of the labels tell causes from effects.
    colors = (THEME.cause_color, THEME.effect_color)
    assert all(picture.colors[p] == colors[i % 2] for p, i in picture.number.items())


@pytest.mark.parametrize("lowest", [2, 3, 4])
def test_every_relation_face_is_drawn_once(structure, lowest):
    expected = faces_by_definition(structure)
    faces = read(draw(structure, star_min_degree=lowest), structure).faces
    assert faces.keys() == set(expected)
    forms = {2: "line", 3: "triangle"}
    for members, look in faces.items():
        degree = len(members)
        assert look["form"] == ("diamond" if degree >= lowest else forms[degree])


@pytest.mark.parametrize("lowest", [2, 4])
def test_faces_are_larger_and_less_transparent_the_higher_their_phi(structure, lowest):
    fig = draw(structure, star_min_degree=lowest)
    expected = faces_by_definition(structure)
    if not expected:
        assert not any("φ<sub>r</sub>" in str(trace) for trace in fig.data)
        return
    highest = max(expected.values())
    low, high = THEME.relation_alpha_range
    small, large = THEME.hub_size_range
    base = np.array(THEME.relation_rgb) / 255
    for members, look in read(fig, structure).faces.items():
        part = expected[members] / highest
        *shown, alpha = look["color"]
        assert alpha == pytest.approx(low + (high - low) * part, abs=1e-3)
        # Plotly adds the colors of points and lines to what is behind them, so faint
        # ones have to be darker. It does this itself for triangles.
        factor = 1 if look["form"] == "triangle" else alpha
        assert shown == pytest.approx(factor * base, abs=3e-3)
        if look["form"] == "diamond":
            assert look["size"] == pytest.approx(small + (large - small) * part)
        if look["form"] != "triangle":
            assert f"φ<sub>r</sub> = {expected[members]:.4g}<br>" in look["text"]
    # The color bar shows the same colors.
    bar = fig.data[-1].marker
    assert bar.colorbar.title.text == "φ<sub>r</sub>"
    assert (bar.cmin, bar.cmax) == (0, pytest.approx(highest))
    assert [rgba(color)[3] for _, color in bar.colorscale] == [low, high]


def test_causes_and_effects_have_the_size_and_color_of_their_phi():
    ces = example_structure("iit4_2023_fig1a")
    (markers,) = [t for t in draw(ces).data if t.mode == "markers+text"]
    phis = [float(side.phi) for d in ces.distinctions for side in (d.cause, d.effect)]
    low, high = THEME.node_size_range
    assert list(markers.marker.size) == pytest.approx(
        [low + (high - low) * phi / max(phis) for phi in phis]
    )
    assert list(markers.marker.color) == pytest.approx(phis)
    assert (markers.marker.cmin, markers.marker.cmax) == (0, max(phis))
    assert markers.marker.colorbar.title.text == "φ"


def test_pointing_at_an_element_shows_what_it_is():
    ces = example_structure("iit4_2023_fig1a")
    fig = draw(ces)
    a, b = ces.distinctions[:2]
    texts = {t.mode: t.hovertext for t in fig.data if t.hovertext is not None}
    assert texts["markers+text"][1].split("<br>") == [
        f"<b>{name(a.effect.purview_units)} (effect)</b>",
        f"φ = {a.effect.phi:.4g}",
        "distinction: a",
        f"φ<sub>d</sub> = {a.phi:.4g}",
        f"cause: {name(a.cause.purview_units)}",
    ]
    assert texts["text"][0].startswith("<b>a</b><br>state of mechanism: (0,)<br>")
    # The effect of a and the cause of B overlap in one unit.
    faces = read(fig, ces).faces
    shared = set(a.effect.purview_units) & set(b.cause.purview_units)
    relation = faces_by_definition(ces)[frozenset({1, 2})]
    assert faces[frozenset({1, 2})]["text"].split("<br>") == [
        f"<b>{name(shared)} (relation face)</b>",
        f"φ<sub>r</sub> = {relation:.4g}",
        "degree = 2",
        f"a, effect: {name(a.effect.purview_units)}",
        f"B, cause: {name(b.cause.purview_units)}",
    ]


# --- What to draw --------------------------------------------------------------


@pytest.mark.parametrize(
    ("element", "kinds"),
    [
        ("purviews", [("markers+text", True)]),
        ("mechanisms", [("text", True)]),
        ("cause_effect_links", [("lines", False)]),
        ("mechanism_purview_links", [("lines", False)]),
        ("two_faces", [("lines", True)]),
        ("three_faces", [("mesh3d", False)]),
        ("higher_faces", [("lines", False), ("markers", True)]),
    ],
)
def test_show_selects_elements(element, kinds):
    ces = example_structure("iit4_2023_fig1a")
    fig = draw(ces, show=(element,), star_min_degree=4)
    assert kinds == [
        (getattr(t, "mode", t.type), t.hovertext is not None) for t in visible(fig)
    ]
    # The text above the figure explains only what is there.
    title = fig.layout.title.text
    assert (">causes</span>" in title) == (element == "purviews")
    assert ("◆" in title) == (element == "higher_faces")
    # The camera stays where it is.
    assert fig.layout.scene == draw(ces).layout.scene


@pytest.mark.parametrize("lowest", [2, 4])
def test_degrees_selects_faces(lowest):
    ces = example_structure("iit4_2023_fig1a")
    everything = faces_by_definition(ces)
    for degrees in (2, 5, (2, 3), [4, 9]):
        chosen = {degrees} if isinstance(degrees, int) else set(degrees)
        fig = draw(ces, degrees=degrees, star_min_degree=lowest)
        found = read(fig, ces).faces.keys()
        assert found == {face for face in everything if len(face) in chosen}


def test_a_limit_keeps_the_strongest_relations():
    ces = example_structure("iit4_2023_fig1a")
    everything = faces_by_definition(ces)
    relations = {
        frozenset(i // 2 for i in face): phi for face, phi in everything.items()
    }
    assert len(relations) == ces.relations.num_relations() == 45
    fig = draw(ces, max_relations=5)
    assert fig.layout.title.text.startswith(
        "6 distinctions, strongest 5 of 45 relations"
    )
    faces = read(fig, ces).faces.keys()
    kept = {frozenset(i // 2 for i in face) for face in faces}
    # All faces of these relations are drawn.
    assert faces == {f for f in everything if frozenset(i // 2 for i in f) in kept}
    strongest = sorted(relations.values(), reverse=True)[:5]
    assert sorted((relations[r] for r in kept), reverse=True) == pytest.approx(strongest)
    for limit in (None, 45, 100):
        title = draw(ces, max_relations=limit).layout.title.text
        assert title.startswith("6 distinctions, 45 relations<br>")
    assert not read(draw(ces, max_relations=0), ces).faces


# --- What Plotly makes of it ------------------------------------------------------


def test_labels_are_drawn_over_everything_else(structure):
    *others, purviews, mechanisms = visible(draw(structure, star_min_degree=4))
    assert (purviews.mode, mechanisms.mode) == ("markers+text", "text")
    # Plotly draws traces with an opacity below 1 after all others, in their order.
    assert 0.9 < purviews.opacity < 1
    assert 0.9 < mechanisms.opacity < 1
    # The alpha of the color of a line has no effect, but the opacity of the trace has.
    lines = [t for t in others if t.type == "scatter3d" and t.hovertext is None]
    assert lines
    assert all(t.opacity < 1 and t.line.color.startswith("rgb(") for t in lines)


def test_lines_get_fainter_the_more_there_are():
    def opacity(ces):
        (spokes,) = [
            t for t in draw(ces, show=("higher_faces",)).data if t.mode == "lines"
        ]
        return spokes.opacity, len(paths(spokes))

    few, n_few = opacity(random_structure(2))
    many, n_many = opacity(example_structure("iit4_2023_fig1a"))
    assert n_few < 30 < n_many
    assert few == pytest.approx(rgba(THEME.spoke_color)[3])
    assert many == pytest.approx(few * max(0.07, math.sqrt(30 / n_many)))


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("geometry", [{}, {"z_spacing": 0}, {"z_spacing": 5}])
def test_everything_is_inside_the_picture(structure, layout, geometry):
    fig = draw(structure, layout=layout, geometry=HypergraphGeometry(**geometry))
    scene = fig.layout.scene
    ranges = np.array([scene[f"{axis}axis"].range for axis in "xyz"])
    lengths = np.ptp(ranges, axis=1)
    # Equal scales, also if all points are in one plane or on one line.
    assert scene.aspectmode == "cube"
    assert lengths == pytest.approx(lengths[0]) and lengths[0] > 0
    drawn = np.concatenate([points(t) for t in visible(fig)])
    drawn = drawn[~np.isnan(drawn[:, 0])]
    assert (abs(drawn - ranges.mean(axis=1)) < lengths / 2).all()
    # Plotly's camera looks at the center of the axes, which it scales to the length 1,
    # and sees 45° from the bottom to the top of the picture.
    eye = np.array([scene.camera.eye[axis] for axis in "xyz"])
    toward = eye / np.linalg.norm(eye)
    right = np.cross([0, 0, 1], toward)
    right /= np.linalg.norm(right)
    seen = (drawn - ranges.mean(axis=1)) / lengths
    depth = np.linalg.norm(eye) - seen @ toward
    height = seen @ np.cross(toward, right) / depth / math.tan(math.radians(22.5))
    width = seen @ right / depth / math.tan(math.radians(22.5))
    assert (depth > 0).all()
    # There is some room for the labels.
    assert abs(height).max() <= 0.9
    assert abs(width).max() <= 0.9 * 1.4


def test_a_given_figure_keeps_its_axes_and_camera():
    ces = example_structure("xor")
    camera = {"eye": {"x": 0, "y": 0, "z": 2}}
    given = go.Figure(layout={"scene": {"camera": camera}})
    assert draw(ces, fig=given) is given
    assert given.layout.scene.camera.eye.z == 2
    assert given.layout.scene.xaxis.range is None
    assert len(given.data) == len(draw(ces).data)


# --- Positions -------------------------------------------------------------------


def test_height_and_radius_show_the_number_of_units(structure):
    geometry = HypergraphGeometry(max_radius=3, z_spacing=0.7, purview_jitter=0.01)
    projection = project_ces(structure)
    ends, mechanisms = positions_3d(projection, geometry)

    def check(found, subsets, shift, tolerance=1e-9):
        sizes = sorted(set(map(len, subsets)))
        for (x, y, z), subset, moved in zip(found, subsets, shift, strict=True):
            assert z == pytest.approx(0.7 * sizes.index(len(subset)))
            alone = len({s for s in subsets if len(s) == len(subset)}) == 1
            radius = 0 if alone else 3 * len(subset) / sizes[-1]
            assert math.hypot(x - moved, y) == pytest.approx(radius, abs=tolerance)

    check(mechanisms, [n.mechanism for n in projection.nodes], [0] * len(mechanisms))
    # Causes are on the left and effects on the right.
    sides = [-geometry.direction_offset, geometry.direction_offset]
    purviews = [e.purview for e in projection.endpoints]
    # Those with the same purview are moved apart by the jitter, and at most by half more.
    check(ends, purviews, sides * len(mechanisms), tolerance=0.015 + 1e-9)


@pytest.mark.parametrize("placement", ["mechanism_anchored", "polygon"])
def test_causes_and_effects_never_have_the_same_place(placement):
    geometry = HypergraphGeometry(endpoint_placement=placement)
    structures = [tied_structure(), *map(random_structure, range(30))]
    for ces in structures:
        for layout in LAYOUTS:
            found, _ = positions_3d(project_ces(ces), geometry, layout=layout)
            distances = [math.dist(a, b) for a, b in combinations(found, 2)]
            assert min(distances) > 0.01


def test_causes_with_one_purview_are_moved_toward_their_mechanisms():
    mechanisms = ((0,), (1,), (2,))
    ces = chosen_structure([(m, 0.5, {0: 1}, {0: 1}) for m in mechanisms])
    ends, at = positions_3d(project_ces(ces), HypergraphGeometry(), layout="sorted")
    # The purview is at the center, and causes are to the left of it.
    center = np.array([-0.3, 0, 0])
    for cause, mechanism in zip(ends[::2], at, strict=True):
        toward = (mechanism - center) / np.linalg.norm(mechanism - center)
        assert cause == pytest.approx(center + 0.1 * toward)


def test_connected_purviews_are_near_each_other():
    # Purviews with a unit in common are opposite each other in the order of the units.
    purviews = [{i: 1, 6 + i % 2: 1} for i in range(4)]
    ces = chosen_structure([((i,), 0.5, p, p) for i, p in enumerate(purviews)])

    def length(layout):
        ends, _ = positions_3d(project_ces(ces), HypergraphGeometry(), layout=layout)
        return sum(
            math.dist(ends[a], ends[b])
            for face in faces_by_definition(ces)
            for a, b in combinations(face, 2)
        )

    assert length("barycentric") < 0.8 * length("sorted")


# --- Φ-folds -----------------------------------------------------------------------


def is_gray(color):
    red, green, blue, _ = rgba(color) if isinstance(color, str) else color
    return red == green == blue


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("name", ["iit4_2023_fig1a", "xor"])
def test_a_fold_is_in_color_and_the_rest_is_gray(name, layout, closed):
    ces = example_structure(name)
    seeds = {0, 2}
    chosen = [ces.distinctions[i] for i in seeds]
    # An induced substructure has only the relations among its own distinctions.
    part = ces.induce(chosen) if closed else ces.fold(chosen)
    fig = highlight_phi_fold(ces, part, layout=layout)
    picture = read(fig, ces)
    # Everything is in the picture once, at the same place as in that of the structure.
    whole = read(draw(ces, layout=layout), ces)
    assert picture.distinctions == whole.distinctions
    assert picture.number == whole.number
    assert picture.faces.keys() == whole.faces.keys()

    in_color = {
        i
        for point, i in picture.number.items()
        if picture.colors[point] in (THEME.cause_color, THEME.effect_color)
    }
    assert in_color == {2 * i + k for i in seeds for k in (0, 1)}
    contained = all if closed else any
    for members, look in picture.faces.items():
        belongs = contained(i // 2 in seeds for i in members)
        assert is_gray(look["color"]) != belongs
        if belongs:
            assert look == whole.faces[members]
    # The color bar belongs to what is in color.
    scales = [t.marker.showscale for t in fig.data if t.mode == "markers+text"]
    assert scales == [False, True]
    n_relations = part.relations.num_relations()
    assert fig.layout.title.text.startswith(
        f"{'Substructure' if closed else 'Φ-fold'}: 2 of {len(ces.distinctions)} "
        f"distinctions, {n_relations} of {ces.relations.num_relations()} relations<br>"
    )


def test_what_a_fold_is_shown_in():
    ces = example_structure("iit4_2023_fig1a")
    chosen = list(ces.distinctions)[:3]
    for part in (ces.fold(chosen), ces.induce(chosen)):
        shown = highlight_phi_fold(part)
        assert shown.to_json() == highlight_phi_fold(ces, part).to_json()
    # A fold of a part of the structure can be shown in that part and in the whole.
    fold = ces.induce(chosen).fold(chosen[:1])
    title = highlight_phi_fold(fold).layout.title.text
    assert title.startswith("Φ-fold: 1 of 3 distinctions, 3 of 5 relations")
    title = highlight_phi_fold(ces, fold).layout.title.text
    assert title.startswith("Φ-fold: 1 of 6 distinctions, 3 of 45 relations")
    with pytest.raises(ValueError, match="from another structure"):
        highlight_phi_fold(ces.induce(chosen), ces.fold(chosen))
    # In another state, B and ABC also specify distinctions, but not the same ones.
    with IIT_4_CONFIG, pyphi.config.override(progress_bars=False):
        other = pyphi.System(examples.iit4_2023_fig1a_substrate(), (0, 0, 1)).ces()
    assert all(d.mechanism in ces.distinctions for d in other.distinctions)
    with pytest.raises(ValueError, match="from another structure"):
        highlight_phi_fold(ces, other.fold(["B"]))
    for wrong in (ces, 3):
        with pytest.raises(TypeError, match=r"such as ces\.fold"):
            highlight_phi_fold(wrong)


def test_a_limit_keeps_the_strongest_relations_of_a_fold():
    # The first distinction has the lowest φ_d, and so have all of its relations.
    specs = [((i,), 0.1 + 0.2 * i, {0: 1}, {0: 1}) for i in range(4)]
    ces = chosen_structure(specs)
    fold = ces.fold([ces.distinctions[0]])

    def relations(limit):
        """Return the relations drawn in color and those in gray."""
        found = {True: set(), False: set()}
        fig = highlight_phi_fold(fold, max_relations=limit)
        for members, look in read(fig, ces).faces.items():
            found[not is_gray(look["color"])].add(frozenset(i // 2 for i in members))
        return found[True], found[False], fig.layout.title.text

    everything = {frozenset(i // 2 for i in face) for face in faces_by_definition(ces)}
    own = {relation for relation in everything if 0 in relation}
    assert (len(own), len(everything)) == (8, 15)
    for limit in (None, 15):
        colored, gray, title = relations(limit)
        assert (colored, gray) == (own, everything - own)
        assert ": 1 of 4 distinctions, 8 of 15 relations<" in title
    # Those of the fold come first, although the others have a higher φ_r.
    colored, gray, title = relations(11)
    assert colored == own
    assert gray == {frozenset({3}), frozenset({2}), frozenset({2, 3})}
    colored, gray, title = relations(2)
    assert colored < own and len(colored) == 2 and not gray
    assert ": 1 of 4 distinctions, strongest 2 of its 8 relations<" in title


def test_a_fold_takes_the_options_of_the_view():
    ces = example_structure("iit4_2023_fig1a")
    fold = ces.fold([ces.distinctions[0]])
    for options in ({"degrees": 2}, {"star_min_degree": 4}, {"degrees": (3, 5)}):
        faces = read(highlight_phi_fold(fold, **options), ces).faces
        whole = read(draw(ces, **options), ces).faces
        assert {f: look["form"] for f, look in faces.items()} == {
            f: look["form"] for f, look in whole.items()
        }
    with pytest.raises(ValueError, match="unknown layout 'bogus'"):
        highlight_phi_fold(fold, layout="bogus")
    with pytest.raises(ValueError, match="star_min_degree must be 2, 3, or 4"):
        highlight_phi_fold(fold, star_min_degree=5)


# --- Unusual structures --------------------------------------------------------------


@skip_if_no_emd_backend
def test_a_structure_of_iit_3_has_no_relations():
    with IIT_3_CONFIG, pyphi.config.override(progress_bars=False):
        ces = pyphi.formalism.iit3.ces(examples.xor_system())
    fig = draw(ces)
    picture = read(fig, ces)
    assert picture.distinctions.keys() == {"ab", "ac", "bc"}
    assert not picture.faces
    assert fig.layout.title.text.startswith("3 distinctions<br>")
    assert "◆" not in fig.layout.title.text


def test_units_with_more_than_two_states():
    rng = np.random.default_rng(5)
    marginals = rng.dirichlet([0.1, 0.1, 0.1], size=(2, 3, 3))
    substrate = pyphi.Substrate(marginals=list(marginals), state_space=(0, 1, 2))
    with IIT_4_CONFIG:
        ces = pyphi.System(substrate, (2, 0)).ces()
    picture = read(draw(ces), ces)
    assert len(picture.distinctions) == len(ces.distinctions) > 0
    assert picture.faces.keys() == set(faces_by_definition(ces))
