"""Plots of cause-effect structures and of Φ-folds within them."""

from __future__ import annotations

import dataclasses
from html import escape
from itertools import islice
from typing import Any

from pyphi._optional import go
from pyphi.display import system_phi_label
from pyphi.models.ces import CauseEffectStructure
from pyphi.models.ces import StructureView
from pyphi.relations import ConcreteRelations
from pyphi.relations import Relation
from pyphi.visualize._labels import count
from pyphi.visualize._plotly import finish
from pyphi.visualize.projection import project_ces
from pyphi.visualize.render._hypergraph_layout import LAYOUTS
from pyphi.visualize.render._hypergraph_layout import HypergraphGeometry
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.common import normalize_degrees
from pyphi.visualize.render.common import normalize_show
from pyphi.visualize.render.hypergraph import ELEMENTS
from pyphi.visualize.render.hypergraph import render_hypergraph
from pyphi.visualize.render.lattice import render_lattice
from pyphi.visualize.render.matrix import render_matrix
from pyphi.visualize.render.scatter import render_scatter
from pyphi.visualize.render.spectrum import render_relation_spectrum
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme

_VIEWS = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")


def _structure_of(obj: Any, function: str) -> CauseEffectStructure:
    """Return the structure given to ``function``, or that of the analysis given to it.

    Raises
    ------
    TypeError
        If it is neither. The message says what was passed and what to pass instead.
    """
    structure = getattr(obj, "ces", obj)
    if isinstance(structure, CauseEffectStructure):
        return structure
    raise TypeError(
        f"{function} draws a cause-effect structure, not a {type(obj).__name__}; pass "
        "the structure itself (analysis.ces, or system.ces())"
    )


def _hypergraph_options(
    geometry: Any, show: Any, degrees: Any, star_min_degree: Any
) -> dict[str, Any]:
    """Return options of the hypergraph as arguments of its function, once checked."""
    if geometry is not None and not isinstance(geometry, HypergraphGeometry):
        raise TypeError(
            f"geometry must be a HypergraphGeometry, not {type(geometry).__name__}"
        )
    if star_min_degree not in (2, 3, 4):
        raise ValueError(
            f"star_min_degree must be 2, 3, or 4, not {star_min_degree!r}; relation "
            "faces of a higher degree are always drawn as diamonds"
        )
    return {
        "geometry": geometry,
        "show": ELEMENTS if show is None else normalize_show(show, ELEMENTS),
        "degrees": normalize_degrees(degrees),
        "star_min_degree": star_min_degree,
    }


# What the figure of a structure says if its causes and effects had to be chosen among
# several that tie, by ``CauseEffectStructure.reading_status``.
_TIES = {
    "tied": "One of several equivalent structures with the same Φ.",
    "indeterminate": "One of several different structures with the same Φ.",
    "unknown": "Other structures may have the same Φ.",
    "uncertified": "Another choice among ties may give a higher Φ.",
}


def _add_notes(figure: Any, structure: CauseEffectStructure) -> Any:
    """Say below the title if a structure is partial, or not the only one possible."""
    notes = []
    if structure.scope is not None:
        scope = escape(structure.scope.summary())
        notes.append(f"Only part of the structure ({scope}).")
        if structure.big_phi_is_lower_bound:
            notes.append("Φ is a lower bound.")
    if structure.reading_status in _TIES:
        notes.append(_TIES[structure.reading_status])
    if notes:
        size = figure.layout.font.size
        text = " ".join(notes)
        figure.layout.title.text += (
            f'<br><span style="font-size: {size}px">{text}</span>'
        )
        figure.update_layout(margin_t=90)
    return figure


def plot_ces(
    ces_: Any,
    *,
    view: str = "lattice",
    theme: Theme | None = None,
    unit_labels: Any = None,
    fig: Any = None,
    layout: str = "barycentric",
    order: str = "mechanism",
    rank: str = "chain",
    size_by: str | None = "sum_phi_relations",
    color_by: str | None = None,
    geometry: HypergraphGeometry | None = None,
    show: Any = None,
    degrees: Any = None,
    star_min_degree: int = 2,
    max_relations: int | None = None,
) -> Any:
    """Plot a cause-effect structure in one of five interactive views.

    ``"lattice"``, the default
        Shows which distinctions include which others. Each marker is a distinction,
        labeled with its mechanism. Its size shows Σφ_r, the sum of φ_r over its
        relations, and its color φ_d. A line leads down to each distinction whose units
        are a subset of its own, unless a third distinction comes between them. Height
        shows how many distinctions are nested below it (see ``rank``). Horizontal
        position has no meaning.
    ``"hypergraph"``
        Shows causes, effects and relations in three dimensions. Each distinction has a
        marker for its cause purview (brown label) and one for its effect purview (green
        label). Their size and color show the φ of that cause or effect. Lines connect
        the two to each other and to the name of the mechanism. Each diamond is a
        relation face, connected by lines to the causes and effects that overlap in it.
        It is larger and more opaque the higher its φ_r. The more units a purview or a
        mechanism has, the higher up it is.
    ``"scatter"``
        Shows which distinctions consist of similar units. Those with similar mechanisms
        and purviews are near each other: the position is given by the first two
        principal components of the units in them. Size shows Σφ_r. Color shows whether
        the units in a distinction's purviews include those of another distinction
        (blue), are included in those of another (red), both (yellow) or neither (gray).
        A circle is a distinction related to another one, and an open diamond a
        distinction that is not.
    ``"matrix"``
        Shows how strongly each pair of distinctions is related: a heatmap of the sum of
        φ_r over the relations that contain both. The diagonal shows the φ_r of the
        relation between a distinction's own cause and effect. Distinctions are in order
        of the size of their mechanisms.
    ``"spectrum"``
        Shows how Σφ_r is distributed over relations of different degree (the number of
        distinctions in a relation), as a bar for each degree.

    Labels are in upper case for units that are ON and lower case for units that are OFF.
    Hover over an element to see its values. If the structure covers only some
    mechanisms, or if ties allow other structures, a note below the title says so.

    Parameters
    ----------
    ces_ : CauseEffectStructure or pyphi.Analysis
        The structure, or a full analysis, whose structure is plotted.
    view : {"lattice", "hypergraph", "scatter", "matrix", "spectrum"}, optional
        Which view to draw. Default ``"lattice"``.
    theme : Theme, optional
        Colors, sizes and fonts.
    unit_labels : UnitLabels, optional
        Labels to use instead of those of the substrate.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.
    layout : {"barycentric", "sorted", "embedding"}, optional
        The arrangement of the lattice and the hypergraph. ``"barycentric"``, the
        default, puts connected elements near each other. ``"sorted"`` puts those at the
        same height in the order of their labels. ``"embedding"``, only for the
        hypergraph, puts causes and effects that consist of similar units near each
        other, whatever their size.
    order : {"mechanism", "purview_union"}, optional
        What the lattice compares to decide whether one distinction includes another: the
        units of their mechanisms (the default), or those of their cause and effect
        purviews combined.
    rank : {"chain", "size"}, optional
        What height in the lattice shows. With ``"chain"``, the default, it is the length
        of the longest series of distinctions below, each including the next. With
        ``"size"`` it is the number of units that ``order`` compares.
    size_by : {"sum_phi_relations", "phi"} or None, optional
        What the size of the markers shows in the lattice and the scatter view: Σφ_r (the
        default), φ_d or, if None, nothing.
    color_by : {"phi", "sum_phi_relations", "role"}, optional
        What the color of the markers shows in the lattice and the scatter view: φ_d (the
        default of the lattice), Σφ_r or, only in the scatter view, the overlap of
        purviews described above (its default).
    geometry : HypergraphGeometry, optional
        Distances between the elements of the hypergraph.
    show : tuple of str, optional
        What to draw in the hypergraph: any of ``"purviews"``, ``"mechanisms"``,
        ``"cause_effect_links"``, ``"mechanism_purview_links"``, ``"two_faces"``,
        ``"three_faces"`` and ``"higher_faces"``. The default is everything. Faces drawn
        as diamonds, by default all of them, belong to ``"higher_faces"`` whatever their
        degree.
    degrees : int or tuple of int, optional
        The degrees of the relation faces to draw in the hypergraph. The degree of a face
        is the number of causes and effects that overlap in it. The default is every
        degree.
    star_min_degree : {2, 3, 4}, optional
        The lowest degree of the relation faces that are drawn as diamonds in the
        hypergraph. Below it, a face of degree 2 is a line and one of degree 3 a
        triangle. Default 2.
    max_relations : int, optional
        How many relations to draw in the hypergraph. If there are more, those with the
        highest φ_r are drawn, and the title says how many that is. The default is 1000,
        unless the structure holds a list of its relations
        (:class:`~pyphi.relations.ConcreteRelations`), which are then all drawn. The
        other views always cover every relation.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If ``ces_`` is not a structure or a full analysis, or if it is a Φ-fold, for
        which :func:`highlight_phi_fold` is the function to use. Also if ``show``,
        ``degrees``, ``geometry`` or ``max_relations`` has the wrong type.
    ValueError
        If an argument is not one of the values above. This is checked even for arguments
        that the view does not use.

    Examples
    --------
    >>> from pyphi import examples
    >>> ces = examples.grid3_system().ces()
    >>> fig = plot_ces(ces, view="matrix")
    """
    structure = _structure_of(ces_, "plot_ces")
    if not structure.relation_closed:
        raise TypeError(
            "cannot plot a view that is not relation-closed (e.g. a PhiFold); "
            "use highlight_phi_fold(fold) to render a fold against its parent "
            "structure"
        )
    check_choice("view", view, _VIEWS)
    lattice = view == "lattice"
    check_choice("layout", layout, LAYOUTS[:2] if lattice else LAYOUTS)
    check_choice("order", order, ("mechanism", "purview_union"))
    check_choice("rank", rank, ("chain", "size"))
    check_choice("size_by", size_by, (None, *CHANNEL_TITLES))
    colors = CHANNEL_TITLES if lattice else (*CHANNEL_TITLES, "role")
    check_choice("color_by", color_by, (None, *colors))
    options = _hypergraph_options(geometry, show, degrees, star_min_degree)
    theme = theme or DEFAULT_THEME
    if not structure.distinctions:
        figure = go.Figure() if fig is None else fig
        empty = "No mechanism has an irreducible cause and effect"
        if system_phi_label(structure.config, structure.sia) != "Φ":  # not IIT 3.0
            empty += " that are congruent with those of the system"
        figure = finish(figure, theme, count(0, "distinction"), empty=empty)
        return _add_notes(figure, structure)
    projection = project_ces(
        structure, unit_labels=unit_labels, max_relations=max_relations
    )
    if view == "lattice":
        figure = render_lattice(
            projection,
            theme,
            fig,
            layout=layout,
            order=order,
            rank=rank,
            size_by=size_by,
            color_by=color_by or "phi",
        )
    elif view == "hypergraph":
        figure = render_hypergraph(projection, theme, fig, layout=layout, **options)
    elif view == "scatter":
        figure = render_scatter(
            projection, theme, fig, size_by=size_by, color_by=color_by or "role"
        )
    elif view == "matrix":
        figure = render_matrix(projection, theme, fig)
    else:
        figure = render_relation_spectrum(projection, theme, fig)
    return _add_notes(figure, structure)


def highlight_phi_fold(
    ces_: Any,
    phi_fold: Any = None,
    *,
    theme: Theme | None = None,
    unit_labels: Any = None,
    fig: Any = None,
    geometry: HypergraphGeometry | None = None,
    show: Any = None,
    layout: str = "barycentric",
    degrees: Any = None,
    star_min_degree: int = 2,
    max_relations: int | None = None,
) -> Any:
    """Plot a cause-effect structure in gray, with one Φ-fold in color.

    A Φ-fold is a set of distinctions together with every relation that contains at least
    one of them. The figure is the hypergraph view of :func:`plot_ces`, in which the
    distinctions of the Φ-fold and the faces of its relations are in color. Its relations
    can contain distinctions outside the Φ-fold, so a colored face can be connected to
    gray markers.

    Parameters
    ----------
    ces_ : PhiFold or InducedSubstructure or CauseEffectStructure or pyphi.Analysis
        The Φ-fold, which is shown within the structure it was taken from. An
        :class:`~pyphi.models.ces.InducedSubstructure` has only the relations among its
        own distinctions, and only these are then in color. Alternatively the structure,
        with the part to highlight as ``phi_fold``.
    phi_fold : PhiFold or InducedSubstructure, optional
        The part of ``ces_`` to highlight. Its distinctions are found in ``ces_`` by
        their mechanisms.
    theme : Theme, optional
        Colors, sizes and fonts. The rest of the structure has the ``neutral_color``.
    unit_labels, fig, geometry, show, layout, degrees, star_min_degree
        As in :func:`plot_ces`.
    max_relations : int, optional
        How many relations to draw: the strongest of the Φ-fold, and if it has fewer,
        the strongest of the others. The default is that of :func:`plot_ces`.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If the part to highlight is neither a Φ-fold nor an induced substructure, or if
        the structure is neither a structure nor a full analysis.
    ValueError
        If the structure has no distinctions, or not all of those that the Φ-fold was
        taken from.

    Examples
    --------
    >>> from pyphi import examples
    >>> ces = examples.grid3_system().ces()
    >>> fig = highlight_phi_fold(ces.fold([(0, 1)]))
    """
    if phi_fold is None:
        phi_fold, ces_ = ces_, getattr(ces_, "parent", None)
    if not isinstance(phi_fold, StructureView):
        raise TypeError(
            "highlight_phi_fold needs the part to highlight, such as ces.fold(...), "
            f"not a {type(phi_fold).__name__}"
        )
    structure = _structure_of(ces_, "highlight_phi_fold")
    check_choice("layout", layout, LAYOUTS)
    options = _hypergraph_options(geometry, show, degrees, star_min_degree)
    projection = project_ces(
        structure, unit_labels=unit_labels, max_relations=max_relations
    )
    missing = [
        tuple(d.mechanism)
        for d in phi_fold.parent.distinctions
        if structure.get(d.mechanism) is None
    ]
    if missing:
        raise ValueError(
            f"phi_fold is from another structure: ces_ has no distinction of the "
            f"mechanism {missing[0]}"
        )
    mechanisms = {tuple(d.mechanism) for d in phi_fold.distinctions}
    source = {tuple(d.mechanism) for d in phi_fold.parent.distinctions}

    def belongs(relation: Relation) -> bool:
        if phi_fold.relation_closed:
            return relation.mechanisms <= mechanisms
        return relation.mechanisms <= source and bool(relation.mechanisms & mechanisms)

    # The strongest relations of the part come first, and others only if there is room.
    limit = projection.max_relations
    own = list(phi_fold.relations.strongest(limit))
    others = (r for r in structure.relations.strongest(limit) if not belongs(r))
    room = None if limit is None else limit - len(own)
    drawn = dataclasses.replace(
        projection,
        relations=ConcreteRelations([*own, *islice(others, room)]),
        max_relations=None,
    )
    total = phi_fold.relations.num_relations()
    relations = f"{count(total)} of {count(projection.num_relations, 'relation')}"
    if len(own) < total:
        relations = f"strongest {len(own):,} of its {count(total, 'relation')}"
    title = "{}: {} of {}, {}".format(
        "Substructure" if phi_fold.relation_closed else "Φ-fold",
        count(len(mechanisms)),
        count(len(projection.nodes), "distinction"),
        relations,
    )
    ids = {node.mechanism: node.id for node in projection.nodes}
    figure = render_hypergraph(
        drawn,
        theme or DEFAULT_THEME,
        fig,
        layout=layout,
        highlight=(
            {ids[mechanism] for mechanism in mechanisms},
            {frozenset(ids[m] for m in relation.mechanisms) for relation in own},
        ),
        title=title,
        **options,
    )
    return _add_notes(figure, structure)
