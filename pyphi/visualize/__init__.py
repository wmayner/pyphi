# visualize/__init__.py
"""Visualization capabilities for PyPhi objects.

Pure projection and styling primitives (:func:`project_ces`, :class:`Theme`,
:data:`DEFAULT_THEME`, :class:`HypergraphGeometry`) require no plotting
packages. Backend renderers load only the optional libraries they actually use
(``plotly`` for interactive figures, ``matplotlib`` plus ``networkx`` or
``seaborn`` where needed for static figures), raising
:class:`~pyphi.exceptions.MissingOptionalDependenciesError` only if a required
backend package is absent.
"""

from __future__ import annotations

import dataclasses
import importlib
from typing import TYPE_CHECKING
from typing import Any

from .projection import project_ces
from .render._hypergraph_layout import _ELEMENTS as ELEMENTS
from .render._hypergraph_layout import LAYOUTS
from .render._hypergraph_layout import HypergraphGeometry
from .render._hypergraph_layout import check_star_min_degree
from .render.common import CHANNEL_TITLES
from .render.common import check_choice
from .render.common import normalize_degrees
from .render.common import normalize_show
from .theme import DEFAULT_THEME
from .theme import Theme

if TYPE_CHECKING:
    from . import ising
    from .connectivity import plot_graph
    from .connectivity import plot_system
    from .connectivity import plot_tpm
    from .connectivity import state_by_state
    from .distribution import plot_distribution
    from .distribution import plot_repertoires
    from .dynamics import plot_dynamics
    from .render.summary import plot_complexes
    from .render.summary import plot_diff
    from .render.summary import plot_differentiation
    from .render.summary import plot_matching
    from .render.summary import plot_perception
    from .render.workflows import plot_coverage
    from .render.workflows import plot_edge_probability
    from .render.workflows import plot_landscape
    from .render.workflows import plot_optimization
    from .render.workflows import plot_phi_posterior
    from .render.workflows import plot_sweep
    from .render.workflows import plot_trajectory

_VIEWS = ("lattice", "hypergraph", "scatter", "matrix", "spectrum")

# Lazy re-exports: attribute name -> (submodule, attr_name_or_None_for_module)
_LAZY_EXPORTS: dict[str, tuple[str, str | None]] = {
    "ising": ("pyphi.visualize.ising", None),
    "plot_graph": ("pyphi.visualize.connectivity", "plot_graph"),
    "plot_system": ("pyphi.visualize.connectivity", "plot_system"),
    "plot_tpm": ("pyphi.visualize.connectivity", "plot_tpm"),
    "state_by_state": ("pyphi.visualize.connectivity", "state_by_state"),
    "plot_distribution": ("pyphi.visualize.distribution", "plot_distribution"),
    "plot_repertoires": ("pyphi.visualize.distribution", "plot_repertoires"),
    "plot_dynamics": ("pyphi.visualize.dynamics", "plot_dynamics"),
    "plot_landscape": ("pyphi.visualize.render.workflows", "plot_landscape"),
    "plot_optimization": ("pyphi.visualize.render.workflows", "plot_optimization"),
    "plot_phi_posterior": ("pyphi.visualize.render.workflows", "plot_phi_posterior"),
    "plot_coverage": ("pyphi.visualize.render.workflows", "plot_coverage"),
    "plot_edge_probability": (
        "pyphi.visualize.render.workflows",
        "plot_edge_probability",
    ),
    "plot_sweep": ("pyphi.visualize.render.workflows", "plot_sweep"),
    "plot_trajectory": ("pyphi.visualize.render.workflows", "plot_trajectory"),
    "plot_complexes": ("pyphi.visualize.render.summary", "plot_complexes"),
    "plot_diff": ("pyphi.visualize.render.summary", "plot_diff"),
    "plot_differentiation": ("pyphi.visualize.render.summary", "plot_differentiation"),
    "plot_matching": ("pyphi.visualize.render.summary", "plot_matching"),
    "plot_perception": ("pyphi.visualize.render.summary", "plot_perception"),
}

__all__ = [
    "DEFAULT_THEME",
    "HypergraphGeometry",
    "Theme",
    "highlight_phi_fold",
    "ising",
    "plot_ces",
    "plot_complexes",
    "plot_coverage",
    "plot_diff",
    "plot_differentiation",
    "plot_distribution",
    "plot_dynamics",
    "plot_edge_probability",
    "plot_graph",
    "plot_landscape",
    "plot_matching",
    "plot_optimization",
    "plot_perception",
    "plot_phi_posterior",
    "plot_repertoires",
    "plot_sweep",
    "plot_system",
    "plot_tpm",
    "plot_trajectory",
    "project_ces",
    "state_by_state",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        module_name, attr_name = target
        module = importlib.import_module(module_name)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


def _as_structure(obj: Any, function: str) -> Any:
    """The cause-effect structure ``function`` was asked to draw.

    A structure (anything carrying ``distinctions`` and ``relations``) is
    returned as it is, and a full analysis gives its ``ces``.

    Raises
    ------
    TypeError
        For anything else, naming the object that was passed and what to
        pass in its place.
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
    """Plot a :class:`~pyphi.models.ces.CauseEffectStructure`.

    Parameters
    ----------
    ces_ : CauseEffectStructure or ~pyphi.Analysis
        The cause-effect structure to plot (distinctions and relations). A
        full analysis is accepted in its place and its ``ces`` is plotted.
    view : str, optional
        Which rendering of the structure to produce.

        ``"lattice"``
            An inclusion partial order over the distinctions drawn as a 2-D
            Hasse diagram, with marker size given by each distinction's total
            relation φ and color by its φ.
        ``"hypergraph"``
            The 3-D view with cause/effect purviews as vertices and relation
            faces drawn as star expansions (hub + spokes) by default; raise
            ``star_min_degree`` to keep degree-2 faces as line segments and
            degree-3 faces as triangles.
        ``"scatter"``
            Distinctions on a deterministic PCA embedding of their unit
            composition, sized by total relation φ and colored by relational
            role.
        ``"matrix"``
            A distinctions-by-distinctions heatmap of shared relation φ, with
            self-relation strength on the diagonal. Every relation of the
            structure is counted, in closed form.
        ``"spectrum"``
            A 2-D bar panel of relation count and sum of φ per relation degree,
            summarizing the high-degree structure.
    theme : Theme, optional
        Visual theme.
    unit_labels : UnitLabels, optional
        Labels for substrate units. Defaults to the labels carried by the
        distinctions.
    fig : plotly.graph_objects.Figure, optional
        An existing plotly figure to draw into.
    layout : str, optional
        Within-level ordering. In the lattice view, ``"barycentric"`` orders
        each rank by the mean position of its cover neighbors to reduce edge
        crossings; in the hypergraph view it orders each shell ring so subsets
        connected by drawn elements sit at nearby angles, shortening edges.
        ``"sorted"`` orders by label in both views. ``"embedding"`` (hypergraph
        view) ignores the shells and positions each MICE by a deterministic
        embedding of its composition (``HypergraphGeometry.embedding_method``
        selects ``"mds"``, the default, or ``"pca"``), so proximity reflects
        compositional similarity.
    order : str, optional
        Which partial order the lattice view shows: ``"mechanism"`` orders
        distinctions by subset relation on their mechanisms; ``"purview_union"``
        by subset relation on the unions of their cause and effect purviews.
    rank : str, optional
        Vertical placement in the lattice view: ``"chain"`` places each
        distinction at its longest-down-chain rank (compact); ``"size"`` at the
        cardinality of its mechanism or purview union, leaving gaps at sizes
        with no distinctions.
    size_by : str, optional
        Marker size encoding (lattice and scatter views):
        ``"sum_phi_relations"``, ``"phi"``, or ``None`` for uniform markers.
    color_by : str, optional
        Marker color encoding (lattice and scatter views). ``None`` (the
        default) uses the view's default — ``"phi"`` for the lattice, ``"role"``
        for the scatter. Both views accept ``"phi"`` and ``"sum_phi_relations"``;
        the scatter additionally accepts ``"role"``.
    geometry : HypergraphGeometry, optional
        Layout knobs for the hypergraph view.
    show : tuple of str, optional
        Element classes the hypergraph view draws, from ``"purviews"``,
        ``"mechanisms"``, ``"cause_effect_links"``,
        ``"mechanism_purview_links"``, ``"two_faces"``, ``"three_faces"`` and
        ``"higher_faces"``. Defaults to all of them.
    degrees : int or tuple of int, optional
        Restrict the hypergraph view to relation faces of these degrees.
        Defaults to all degrees present.
    star_min_degree : int, optional
        In the hypergraph view, the lowest relation-face degree drawn as a star
        expansion (hub + spokes); lower degrees keep their geometric form
        (degree-2 lines, degree-3 triangles). Must be 2, 3, or 4. ``2`` (the
        default) draws every face as a star; ``4`` keeps degree-2 lines and
        degree-3 triangles.
    max_relations : int, optional
        Draw only the strongest ``max_relations`` relations by φ_r as relation
        faces in the hypergraph view, which says so in its title. If None,
        every relation is drawn when the set is enumerable; analytically
        computed relations (not enumerable) default to the strongest 1000.
        Only the hypergraph view draws individual relations. Marker sizes
        and symbols, the matrix and the spectrum are totals over every
        relation of the structure and do not depend on this limit.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If ``ces_`` is neither a cause-effect structure nor a full analysis;
        if it is not relation-closed (e.g. a :class:`PhiFold`; use
        :func:`highlight_phi_fold` to render a fold against its parent
        structure); or if ``show``, ``degrees``, ``geometry`` or
        ``max_relations`` has the wrong type.
    ValueError
        If ``view``, ``layout``, ``order``, ``rank``, ``size_by``,
        ``color_by``, ``star_min_degree`` or an element of ``show`` is not
        one of the values listed above, or ``max_relations`` is negative.
        The arguments are checked whichever view is drawn.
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
        from .render.lattice import render_lattice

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
        from .render.hypergraph import render_hypergraph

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
        from .render.scatter import render_scatter

        figure = render_scatter(
            projection,
            theme,
            fig=fig,
            size_by=size_by,
            color_by="role" if color_by is None else color_by,
        )
    elif view == "matrix":
        from .render.matrix import render_matrix

        figure = render_matrix(projection, theme, fig=fig)
    elif view == "spectrum":
        from .render.spectrum import render_relation_spectrum

        figure = render_relation_spectrum(projection, theme, fig=fig)
    else:
        raise AssertionError(f"unhandled view {view!r}")
    return _label_coverage(figure, ces_)


def _label_coverage(figure: Any, structure: Any) -> Any:
    """Identify a restricted or representative structure on the exported plot."""
    labels = []
    scope = getattr(structure, "scope", None)
    if scope is not None:
        from html import escape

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
    """Plot a cause-effect structure dimmed, highlighting a Φ-fold.

    The whole structure is drawn in grey in the hypergraph view, and over it,
    in the theme's colors, the fold: its distinctions and the faces of every
    relation that contains at least one of them. Those relations reach
    distinctions outside the fold, so a highlighted face may end on a
    purview that stays grey.

    Call with a single :class:`PhiFold` to highlight it against its own
    ``parent``, or with ``(ces_, phi_fold)`` to highlight any object with a
    ``distinctions`` attribute against an explicit structure.

    Parameters
    ----------
    ces_ : CauseEffectStructure or PhiFold
        The full cause-effect structure, or a fold (whose ``parent`` supplies
        the background).
    phi_fold : object, optional
        An object with a ``distinctions`` attribute giving the distinctions to
        highlight; they are matched to the structure's by mechanism. Omit when
        ``ces_`` is a fold. For a relation-closed object (an
        :class:`InducedSubstructure`), only the faces whose relata all belong
        to it are highlighted, since those are its relations.
    theme : Theme, optional
        Visual theme for the highlighted fold; the dimmed background style is
        derived from it.
    unit_labels : UnitLabels, optional
        Labels for substrate units.
    fig : plotly.graph_objects.Figure, optional
        An existing plotly figure to draw into.
    geometry : HypergraphGeometry, optional
        Layout knobs.
    show : tuple of str, optional
        Element classes to draw.
    layout : str, optional
        ``"barycentric"``, ``"sorted"`` or ``"embedding"``, as in the
        hypergraph view of :func:`plot_ces`.
    degrees : int or tuple of int, optional
        Restrict both passes to relation faces of these degrees.
    star_min_degree : int, optional
        The lowest relation-face degree drawn as a star expansion, as in
        :func:`plot_ces`.
    max_relations : int, optional
        Draw only the strongest ``max_relations`` relations of the structure
        by φ_r; defaults to the strongest 1000 for analytically-computed
        relations. The fold's relations are highlighted among those drawn,
        so a fold whose relations are all weaker than the limit admits shows
        no highlighted face; raise the limit to see them.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    TypeError
        If called with a single argument that is not a :class:`PhiFold`.
    """
    from pyphi.models.ces import PhiFold

    from .render.hypergraph import render_hypergraph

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
