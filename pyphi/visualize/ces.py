"""Plots of cause-effect structures and of Φ-folds within them."""

from __future__ import annotations

import dataclasses
from html import escape
from typing import Any

from pyphi.models.ces import PhiFold
from pyphi.visualize.projection import project_ces
from pyphi.visualize.render._hypergraph_layout import _ELEMENTS as ELEMENTS
from pyphi.visualize.render._hypergraph_layout import LAYOUTS
from pyphi.visualize.render._hypergraph_layout import HypergraphGeometry
from pyphi.visualize.render._hypergraph_layout import check_star_min_degree
from pyphi.visualize.render.common import CHANNEL_TITLES
from pyphi.visualize.render.common import check_choice
from pyphi.visualize.render.common import normalize_degrees
from pyphi.visualize.render.common import normalize_show
from pyphi.visualize.render.hypergraph import render_hypergraph
from pyphi.visualize.render.lattice import render_lattice
from pyphi.visualize.render.matrix import render_matrix
from pyphi.visualize.render.scatter import render_scatter
from pyphi.visualize.render.spectrum import render_relation_spectrum
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme

_VIEWS = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")


def _as_structure(obj: Any, function: str) -> Any:
    """Return the cause-effect structure in ``obj``, for use by ``function``.

    A structure (anything with ``distinctions`` and ``relations``) is returned as it is,
    and a full analysis gives its ``ces``.

    Raises
    ------
    TypeError
        For anything else. The message says what was passed and what to pass instead.
    """
    distinctions = getattr(obj, "distinctions", None)
    if (
        distinctions is not None
        and not callable(distinctions)
        and hasattr(obj, "relations")
    ):
        return obj
    try:
        ces = getattr(obj, "ces", None)
    except Exception:  # an analysis computed without its structure
        ces = None
    if ces is not None and not callable(ces) and hasattr(ces, "distinctions"):
        return ces
    raise TypeError(
        f"{function} draws a cause-effect structure, not a "
        f"{type(obj).__name__}; pass the structure itself (analysis.ces, or "
        "system.ces())"
    )


def plot_ces(
    ces_: Any,
    *,
    view: str = "lattice",
    theme: Theme = DEFAULT_THEME,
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
    star_min_degree: int | None = None,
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
    mechanisms, or is one of several tied ones, a note above the figure says so.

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
        If the structure has no distinctions, or if an argument is not one of the values
        above. This is checked even for arguments that the view does not use.

    Examples
    --------
    >>> from pyphi import examples
    >>> ces = examples.grid3_system().ces()
    >>> fig = plot_ces(ces, view="matrix")
    """
    ces_ = _as_structure(ces_, "plot_ces")
    if not getattr(ces_, "relation_closed", True):
        raise TypeError(
            "cannot plot a view that is not relation-closed (e.g. a PhiFold); "
            "use highlight_phi_fold(fold) to render a fold against its parent "
            "structure"
        )
    check_choice("view", view, _VIEWS)
    check_choice("layout", layout, LAYOUTS)
    check_choice("order", order, ("mechanism", "purview_union"))
    check_choice("rank", rank, ("chain", "size"))
    check_choice("size_by", size_by, (None, *CHANNEL_TITLES))
    check_choice("color_by", color_by, (None, *CHANNEL_TITLES, "role"))
    if show is not None:
        show = normalize_show(show, ELEMENTS)
    degrees = normalize_degrees(degrees)
    check_star_min_degree(star_min_degree)
    if geometry is not None and not isinstance(geometry, HypergraphGeometry):
        raise TypeError(
            f"geometry must be a HypergraphGeometry, not {type(geometry).__name__}"
        )
    projection = project_ces(ces_, unit_labels=unit_labels, max_relations=max_relations)
    if view == "lattice":
        figure = render_lattice(
            projection,
            theme,
            fig=fig,
            layout=layout,
            order=order,
            rank=rank,
            size_by=size_by,
            color_by="phi" if color_by is None else color_by,
        )
    elif view == "hypergraph":
        kwargs: dict[str, Any] = {}
        if geometry is not None:
            kwargs["geometry"] = geometry
        if show is not None:
            kwargs["show"] = show
        if degrees is not None:
            kwargs["degrees"] = degrees
        if star_min_degree is not None:
            kwargs["star_min_degree"] = star_min_degree
        figure = render_hypergraph(projection, theme, fig=fig, layout=layout, **kwargs)
    elif view == "scatter":
        figure = render_scatter(
            projection,
            theme,
            fig=fig,
            size_by=size_by,
            color_by="role" if color_by is None else color_by,
        )
    elif view == "matrix":
        figure = render_matrix(projection, theme, fig=fig)
    elif view == "spectrum":
        figure = render_relation_spectrum(projection, theme, fig=fig)
    else:
        raise AssertionError(f"unhandled view {view!r}")
    return _label_coverage(figure, ces_)


def _label_coverage(figure: Any, structure: Any) -> Any:
    """Add a note to ``figure`` if ``structure`` is partial or one of several."""
    labels = []
    scope = getattr(structure, "scope", None)
    if scope is not None:
        labels.append("Scope " + escape(scope.summary()))
        if getattr(structure, "big_phi_is_lower_bound", False):
            labels.append("Φ lower bound")
    status = getattr(structure, "reading_status", None)
    if status in ("indeterminate", "unknown", "tied"):
        labels.append(f"Representative shown ({status} readings)")
    elif status == "uncertified":
        labels.append("Greedy reading, Φ uncertified")
    if labels:
        figure.add_annotation(
            x=0,
            y=1.01,
            xref="paper",
            yref="paper",
            xanchor="left",
            yanchor="bottom",
            text=" · ".join(labels),
            showarrow=False,
        )
        margin = figure.layout.margin.t or 0
        figure.update_layout(margin_t=max(65, margin))
    return figure


def highlight_phi_fold(
    ces_: Any,
    phi_fold: Any = None,
    *,
    theme: Theme = DEFAULT_THEME,
    unit_labels: Any = None,
    fig: Any = None,
    geometry: HypergraphGeometry | None = None,
    show: Any = None,
    layout: str = "barycentric",
    degrees: Any = None,
    star_min_degree: int | None = None,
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
    ces_ : PhiFold or CauseEffectStructure or pyphi.Analysis
        The Φ-fold, which is shown within the structure it was taken from. Alternatively
        the structure, with the part to highlight as ``phi_fold``.
    phi_fold : PhiFold or InducedSubstructure, optional
        The part of ``ces_`` to highlight. Its distinctions are found in ``ces_`` by
        their mechanisms. For an :class:`~pyphi.models.ces.InducedSubstructure`, which
        has only the relations among its own distinctions, only those are highlighted.
    theme : Theme, optional
        Colors, sizes and fonts of the highlighted part.
    unit_labels, fig, geometry, show, layout, degrees, star_min_degree
        As in :func:`plot_ces`.
    max_relations : int, optional
        How many relations of the structure to draw, as in :func:`plot_ces`. Relations of
        the Φ-fold that are not among them are missing from the figure; raise the limit
        to see them.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If ``phi_fold`` is not given and ``ces_`` is not a Φ-fold, or if ``ces_`` is not
        a structure or a full analysis.
    ValueError
        If the structure has no distinctions.

    Examples
    --------
    >>> from pyphi import examples
    >>> ces = examples.grid3_system().ces()
    >>> fig = highlight_phi_fold(ces.fold([(0, 1)]))
    """
    if phi_fold is None:
        if not isinstance(ces_, PhiFold):
            raise TypeError(
                "single-argument highlight_phi_fold requires a PhiFold; pass "
                "(ces, phi_fold) otherwise"
            )
        phi_fold = ces_
        ces_ = phi_fold.parent
    ces_ = _as_structure(ces_, "highlight_phi_fold")

    projection = project_ces(ces_, unit_labels=unit_labels, max_relations=max_relations)
    dimmed = dataclasses.replace(
        theme,
        colorscale="Greys",
        face_colorscale="Greys",
        cause_color="#999999",
        effect_color="#999999",
        edge_color="rgba(150, 150, 150, 0.2)",
        face_opacity=theme.face_opacity * 0.25,
        relation_rgb=(170, 170, 170),
        relation_alpha_range=(0.0, theme.relation_alpha_range[1] * 0.3),
        spoke_color="rgba(170, 170, 170, 0.15)",
    )
    kwargs: dict[str, Any] = {"layout": layout}
    if geometry is not None:
        kwargs["geometry"] = geometry
    if show is not None:
        kwargs["show"] = show
    if degrees is not None:
        kwargs["degrees"] = degrees
    if star_min_degree is not None:
        kwargs["star_min_degree"] = star_min_degree
    figure = render_hypergraph(
        projection, dimmed, fig=fig, show_colorbars=False, **kwargs
    )
    fold_mechanisms = {tuple(d.mechanism) for d in phi_fold.distinctions}
    fold_ids = {n.id for n in projection.nodes if n.mechanism in fold_mechanisms}
    return render_hypergraph(
        projection,
        theme,
        fig=figure,
        only_distinctions=fold_ids,
        # A fold's relations are those incident to its distinctions; a
        # relation-closed object's are those contained in it.
        incident_faces=not getattr(phi_fold, "relation_closed", False),
        **kwargs,
    )
