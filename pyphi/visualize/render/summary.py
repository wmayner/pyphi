"""Plots of complexes, differences between results, perception and matching."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._deps import require_plotly_subplots
from pyphi.visualize.render.workflows import _apply_base_layout
from pyphi.visualize.render.workflows import _empty_annotation
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go


def _unit_decomposition_label(units: Any, unit_indices: tuple[int, ...]) -> str:
    """Label a system with the micro units and the update grain of each of its units."""
    if not units:
        return str(unit_indices)
    parts = [
        "{"
        + ",".join(map(str, u.micro_constituents))
        + "}"
        + (f"@τ={u.micro_grain}" if getattr(u, "micro_grain", 1) > 1 else "")
        for u in units
    ]
    return " ".join(parts)


# ---------------------------------------------------------------------------
# ComplexesResult
# ---------------------------------------------------------------------------


def plot_complexes(
    result: Any,
    *,
    show_candidates: bool = True,
    max_candidates: int = 25,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the complexes that a search found, and the candidates that are not complexes.

    Each row is a candidate system. A green bar shows the φₛ of a complex, and a gray bar
    the φₛ of a candidate that is not a complex. An open diamond shows an upper bound on
    φₛ, for a candidate whose φₛ was not computed because the bound is below the φₛ of an
    overlapping complex.

    A row is labeled with the micro units that each unit of the system consists of, by
    index: ``{0,1} {2}`` is a system of two units, one that consists of the micro units
    0 and 1 and one that is the micro unit 2. ``@τ=2`` after a unit means that its update
    grain is two micro updates.

    Parameters
    ----------
    result : ComplexesResult
        The result of :func:`pyphi.macro.complexes`, or of :func:`pyphi.analyze` with
        ``grains``.
    show_candidates : bool, optional
        Whether to show the candidates that are not complexes. Default True. Those whose
        units consist of the same micro units as the units of a complex are left out,
        even if their update grain is different.
    max_candidates : int, optional
        The largest number of rows. Default 25. All complexes are shown, even if there
        are more, and then the candidates with the highest values.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    figure = go.Figure() if fig is None else fig

    accepted_keys = {
        (c.unit_indices, tuple(u.micro_constituents for u in (c.macro_units or ())))
        for c in result.complexes
    }

    rows: list[dict[str, Any]] = []
    for c in result.complexes:
        label = _unit_decomposition_label(c.macro_units, c.unit_indices)
        rows.append(
            {
                "label": label,
                "value": float(c.phi),
                "kind": "complex",
                "hover": (
                    f"<b>Complex {label}</b><br>units: {c.unit_indices}"
                    f"<br>φₛ = {float(c.phi):.4g}"
                    f"<br>excluded rivals: {len(c.excluded)}"
                ),
            }
        )

    if show_candidates and result.records:
        candidates: list[dict[str, Any]] = []
        for rec in result.records:
            sys_units = getattr(rec.system, "macro_units", ())
            indices = tuple(sorted({i for u in sys_units for i in u.micro_constituents}))
            key = (indices, tuple(u.micro_constituents for u in sys_units))
            if key in accepted_keys:
                continue
            label = _unit_decomposition_label(sys_units, indices)
            if rec.gated:
                ceil = rec.ii_ceiling
                if ceil is None or not math.isfinite(ceil):
                    continue
                candidates.append(
                    {
                        "label": f"{label} [gated]",
                        "value": float(ceil),
                        "kind": "gated",
                        "hover": (
                            f"<b>{label}</b> (gated)<br>"
                            f"certified ceiling ≤ {float(ceil):.4g}"
                        ),
                    }
                )
            elif rec.phi is not None:
                val = float(rec.phi)
                candidates.append(
                    {
                        "label": label,
                        "value": val,
                        "kind": "candidate",
                        "hover": (
                            f"<b>{label}</b> (excluded candidate)<br>"
                            f"nodes: {indices}<br>φₛ = {val:.4g}"
                        ),
                    }
                )
        # Keep the highest-value candidates within the display cap.
        candidates.sort(key=lambda r: r["value"], reverse=True)
        budget = max(0, max_candidates - len(rows))
        rows.extend(candidates[:budget])

    if not rows:
        _empty_annotation(figure, "No complexes or positive candidates found", theme)
        _apply_base_layout(figure, theme, title="Complexes search (0 complexes)")
        return figure

    # Order bottom-to-top for horizontal bars (largest at top).
    rows.sort(key=lambda r: (r["kind"] == "complex", r["value"]))
    # Ensure unique y labels if two grains share identical text.
    seen_counts: dict[str, int] = {}
    for row in rows:
        base = row["label"]
        cnt = seen_counts.get(base, 0)
        seen_counts[base] = cnt + 1
        if cnt:
            row["label"] = f"{base} (#{cnt + 1})"

    for kind, name, color in (
        ("complex", "accepted complex", theme.effect_color),
        ("candidate", "excluded candidate", "#b0b0b0"),
    ):
        subset = [r for r in rows if r["kind"] == kind]
        if subset:
            figure.add_trace(
                go.Bar(
                    y=[r["label"] for r in subset],
                    x=[r["value"] for r in subset],
                    orientation="h",
                    name=name,
                    marker={"color": color},
                    hovertext=[r["hover"] for r in subset],
                    hoverinfo="text",
                )
            )

    gated_rows = [r for r in rows if r["kind"] == "gated"]
    if gated_rows:
        figure.add_trace(
            go.Scatter(
                y=[r["label"] for r in gated_rows],
                x=[r["value"] for r in gated_rows],
                mode="markers",
                name="gated (certified ceiling)",
                marker={
                    "symbol": "diamond-open",
                    "size": 10,
                    "color": theme.cause_color,
                    "line": {"width": 2, "color": theme.cause_color},
                },
                hovertext=[r["hover"] for r in gated_rows],
                hoverinfo="text",
            )
        )

    figure.update_xaxes(title_text="φₛ (or certified ceiling)")
    figure.update_yaxes(categoryorder="array", categoryarray=[r["label"] for r in rows])
    _apply_base_layout(
        figure,
        theme,
        title=(
            f"Complexes ({len(result.complexes)} accepted, "
            f"{len(result.records)} candidates)"
        ),
    )
    return figure


# ---------------------------------------------------------------------------
# ResultDiff
# ---------------------------------------------------------------------------


def _numeric_delta(change: Any) -> float | None:
    """Return the value in ``b`` minus the value in ``a``, or None if not numbers.

    A value that one of the results lacks counts as 0.
    """
    a_val = change.a_value
    b_val = change.b_value
    a_num = (
        float(a_val)
        if isinstance(a_val, (int, float, np.number)) and not isinstance(a_val, bool)
        else None
    )
    b_num = (
        float(b_val)
        if isinstance(b_val, (int, float, np.number)) and not isinstance(b_val, bool)
        else None
    )
    if a_num is not None and b_num is not None:
        return b_num - a_num
    if b_num is not None and a_val is None:
        return b_num
    if a_num is not None and b_val is None:
        return -a_num
    return None


def plot_diff(
    diff: Any,
    *,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the differences between two results, as one bar for each.

    A green bar to the right means that the value is higher in the second result, and a
    red bar to the left that it is lower. The bars at the top show the differences in φₛ
    and Φ, or in the quantity by which such results are compared. The others show the
    distinctions, relations or causal links that were gained, lost or changed. One that
    is in only one of the results counts with its full value.

    Differences that are not numbers, such as a different purview, are not in the plot.
    Display the :class:`~pyphi.models.diff.ResultDiff` to see them.

    Parameters
    ----------
    diff : ResultDiff
        The differences, from ``a.diff(b)``.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    figure = go.Figure() if fig is None else fig

    entries: list[tuple[str, float, str]] = []
    if diff.delta_phi is not None and isinstance(
        diff.delta_phi, (int, float, np.number)
    ):
        val = float(diff.delta_phi)
        if math.isfinite(val):
            entries.append(
                (
                    diff.delta_phi_symbol,
                    val,
                    f"<b>{diff.delta_phi_symbol}</b> = {val:+.4g}"
                    f"<br>MIP changed: {diff.mip_changed}",
                )
            )
    if diff.delta_big_phi is not None and isinstance(
        diff.delta_big_phi, (int, float, np.number)
    ):
        val = float(diff.delta_big_phi)
        if math.isfinite(val):
            entries.append(
                (
                    "ΔΦ",
                    val,
                    f"<b>ΔΦ</b> = {val:+.4g}",
                )
            )

    for change in diff.changes:
        if change.kind == "big_phi":
            continue
        delta = _numeric_delta(change)
        if delta is None or not math.isfinite(delta):
            continue
        label = f"{change.kind}: {change.key}" if change.key is not None else change.kind
        hover = (
            f"<b>{label}</b><br>a = {change.a_value}<br>b = {change.b_value}"
            f"<br>Δ = {delta:+.4g}"
        )
        entries.append((label, delta, hover))

    if not entries:
        _empty_annotation(figure, "No numeric changes to plot", theme)
        _apply_base_layout(figure, theme, title=diff.subject)
        return figure

    entries.reverse()
    labels = [e[0] for e in entries]
    deltas = [e[1] for e in entries]
    hovers = [e[2] for e in entries]
    colors = [
        theme.effect_color if d > 0 else ("#d85a46" if d < 0 else "#b0b0b0")
        for d in deltas
    ]
    figure.add_trace(
        go.Bar(
            y=labels,
            x=deltas,
            orientation="h",
            marker={"color": colors},
            hovertext=hovers,
            hoverinfo="text",
            showlegend=False,
        )
    )
    figure.add_vline(x=0.0, line_color="rgba(100, 100, 100, 0.6)", line_width=1)
    figure.update_xaxes(title_text="change (b − a)")
    _apply_base_layout(figure, theme, title=diff.subject)
    return figure


# ---------------------------------------------------------------------------
# MatchingResult / ExactMatchingResult / Perception / Differentiation
# ---------------------------------------------------------------------------


def plot_matching(
    result: Any,
    *,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot a matching result: perceptual differentiation for the world and for noise.

    Matching is the difference between the two. For a
    :class:`~pyphi.matching.MatchingResult`, there is a point for each trial: the
    perceptual differentiation D_p of its world sequence (green) and of its noise
    sequence (brown, dashed). The title gives matching with its standard error. For an
    :class:`~pyphi.matching.ExactMatchingResult`, two bars show the expected values of
    D_p.

    If windows of different lengths were compared, a second panel shows the difference
    for each length, with a star at the length that was chosen.

    Parameters
    ----------
    result : MatchingResult or ExactMatchingResult
        The result of :func:`pyphi.matching.matching` or
        :func:`pyphi.matching.exact_matching`.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, or if there is a second panel, a new one
        is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    is_sampled = hasattr(result, "n_trials") and isinstance(
        result.world_differentiation, tuple
    )
    has_lengths = bool(result.gap_by_length)
    figure: Any
    if has_lengths:
        subplots = require_plotly_subplots()
        left_title = (
            "Per-trial differentiation"
            if is_sampled
            else "Expected perceptual differentiation"
        )
        figure = subplots.make_subplots(
            rows=1,
            cols=2,
            subplot_titles=(left_title, "Matching gap by window length"),
            horizontal_spacing=0.12,
        )
    else:
        figure = go.Figure() if fig is None else fig

    col_kw: dict[str, Any] = {"row": 1, "col": 1} if has_lengths else {}
    if is_sampled:
        trials = list(range(len(result.world_differentiation)))
        figure.add_trace(
            go.Scatter(
                x=trials,
                y=list(result.world_differentiation),
                mode="lines+markers",
                name="world",
                line={"color": theme.effect_color, "width": theme.edge_width},
                marker={"size": 6, "color": theme.effect_color},
            ),
            **col_kw,
        )
        figure.add_trace(
            go.Scatter(
                x=trials,
                y=list(result.noise_differentiation),
                mode="lines+markers",
                name="noise",
                line={
                    "color": theme.cause_color,
                    "width": theme.edge_width,
                    "dash": "dash",
                },
                marker={"size": 6, "color": theme.cause_color},
            ),
            **col_kw,
        )
    else:
        world_scalar: Any = result.world_differentiation
        noise_scalar: Any = result.noise_differentiation
        figure.add_trace(
            go.Bar(
                x=["world", "noise"],
                y=[float(world_scalar), float(noise_scalar)],
                marker={"color": [theme.effect_color, theme.cause_color]},
                hovertemplate="%{x}<br>E[D_p] = %{y:.4g}<extra></extra>",
                showlegend=False,
            ),
            **col_kw,
        )

    if has_lengths:
        lengths = sorted(result.gap_by_length)
        gaps = [result.gap_by_length[k] for k in lengths]
        figure.add_trace(
            go.Scatter(
                x=lengths,
                y=gaps,
                mode="lines+markers",
                name="gap",
                line={"color": "#2f6fdb", "width": theme.edge_width},
                marker={"size": 7, "color": "#2f6fdb"},
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        if result.window_length in result.gap_by_length:
            figure.add_trace(
                go.Scatter(
                    x=[result.window_length],
                    y=[result.gap_by_length[result.window_length]],
                    mode="markers",
                    name=f"winning k={result.window_length}",
                    marker={
                        "symbol": "star",
                        "size": 13,
                        "color": theme.cause_color,
                    },
                ),
                row=1,
                col=2,
            )
        figure.update_xaxes(
            title_text="trial" if is_sampled else "distribution", row=1, col=1
        )
        figure.update_yaxes(
            title_text="differentiation" if is_sampled else "E[D_p]", row=1, col=1
        )
        figure.update_xaxes(title_text="window length", dtick=1, row=1, col=2)
        figure.update_yaxes(title_text="world − noise", row=1, col=2)
    else:
        figure.update_xaxes(title_text="trial" if is_sampled else "distribution")
        figure.update_yaxes(title_text="differentiation" if is_sampled else "E[D_p]")

    if is_sampled:
        se = result.standard_error
        se_str = f" ± {se:.3g}" if np.isfinite(se) else ""
        title = (
            f"Matching = {float(result.value):.4g}{se_str} ({result.n_trials} trials)"
        )
    else:
        title = f"Exact matching = {float(result.value):.4g} (k = {result.k})"
    _apply_base_layout(figure, theme, title=title)
    return figure


def plot_perception(
    perception: Any,
    *,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot how strongly a stimulus triggered each distinction of a structure.

    Each row is a distinction, labeled with its mechanism (by index) and the state of the
    mechanism. The gray bar shows φ_d, and the colored bar over it the perception value,
    which is φ_d times the triggering coefficient t(x, m). Color shows the triggering
    coefficient, on a scale from 0 to 1. Distinctions with a higher perception value are
    higher up. The title gives the perceptual richness P of the structure.

    Parameters
    ----------
    perception : Perception
        The structure that a stimulus triggered, from :meth:`PerceptualSystem.perceptions
        <pyphi.matching.PerceptualSystem.perceptions>`.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    figure = go.Figure() if fig is None else fig
    df = perception.to_pandas()
    if not len(df):
        _empty_annotation(figure, "No distinctions in triggered structure", theme)
        _apply_base_layout(
            figure, theme, title=f"Perception for stimulus {perception.stimulus}"
        )
        return figure

    labels = [
        f"{mech} = {state}"
        for mech, state in zip(df["mechanism"], df["mechanism_state"], strict=True)
    ]
    phis = df["phi"].to_numpy(dtype=float)
    percs = df["distinction_perception"].to_numpy(dtype=float)
    ts = df["triggering"].to_numpy(dtype=float)
    order = np.argsort(percs, kind="stable")

    ord_labels = [labels[int(i)] for i in order]
    ord_phis = phis[order]
    ord_percs = percs[order]
    ord_ts = ts[order]
    hover = [
        (
            f"<b>{ord_labels[k]}</b><br>φ_d = {ord_phis[k]:.4g}"
            f"<br>t(x, m) = {ord_ts[k]:.4g}"
            f"<br>p(x, d) = {ord_percs[k]:.4g}"
        )
        for k in range(len(order))
    ]

    figure.add_trace(
        go.Bar(
            y=ord_labels,
            x=ord_phis,
            orientation="h",
            name="φ_d",
            marker={"color": "rgba(176, 176, 176, 0.45)"},
            hovertext=hover,
            hoverinfo="text",
        )
    )
    figure.add_trace(
        go.Bar(
            y=ord_labels,
            x=ord_percs,
            orientation="h",
            name="t(x, m) · φ_d",
            marker={
                "color": ord_ts,
                "cmin": 0.0,
                "cmax": 1.0,
                "colorscale": theme.colorscale,
                "colorbar": {"title": "t(x, m)"},
            },
            hovertext=hover,
            hoverinfo="text",
        )
    )
    figure.update_layout(barmode="overlay")
    figure.update_xaxes(title_text="φ_d / distinction perception")
    richness_str = (
        f", P = {float(perception.richness):.4g}"
        if hasattr(perception.ces, "relations")
        else ""
    )
    _apply_base_layout(
        figure,
        theme,
        title=f"Perception for stimulus {perception.stimulus}{richness_str}",
    )
    return figure


def plot_differentiation(
    differentiation: Any,
    *,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the perceptual richness of each structure, and the differentiation of all.

    Each bar shows the perceptual richness P of the structure that one stimulus
    triggered. The solid line shows the perceptual differentiation D_p of all the
    structures together, and the dotted line their differentiation D. To avoid
    enumerating relations, the plot can use bounds on D_p instead of its value. The line
    is then midway between them, and its label gives both.

    Parameters
    ----------
    differentiation : Differentiation
        The structures, such as those for a sequence of stimuli.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.
    """
    go = require_plotly()
    figure = go.Figure() if fig is None else fig
    df = differentiation.to_pandas(by="structure")
    if not len(df):
        _empty_annotation(figure, "No perceptual structures", theme)
        _apply_base_layout(figure, theme, title="Differentiation (empty)")
        return figure

    labels = [
        f"stimulus {stim}" if stim is not None else f"structure {idx}"
        for idx, stim in zip(df["index"], df["stimulus"], strict=True)
    ]
    richness = df["richness"].to_numpy(dtype=float)
    figure.add_trace(
        go.Bar(
            x=labels,
            y=richness,
            name="richness P_i",
            marker={"color": theme.effect_color},
            hovertemplate="%{x}<br>P = %{y:.4g}<extra></extra>",
        )
    )

    if differentiation._shared is not None:
        d_val = differentiation.analytical_differentiation
        lo, hi = differentiation.perceptual_differentiation_bounds
        dp_val = 0.5 * (lo + hi)
        dp_label = (
            f"D_p = {lo:.4g}"
            if math.isclose(lo, hi, rel_tol=1e-9, abs_tol=1e-12)
            else f"D_p ∈ [{lo:.4g}, {hi:.4g}]"
        )
    else:
        d_val = differentiation.differentiation
        dp_val = differentiation.perceptual_differentiation
        dp_label = f"D_p = {dp_val:.4g}"

    if math.isfinite(dp_val):
        figure.add_hline(
            y=dp_val,
            line_dash="solid",
            line_color=theme.cause_color,
            annotation_text=dp_label,
            annotation_position="top left",
        )
    if math.isfinite(d_val):
        figure.add_hline(
            y=d_val,
            line_dash="dot",
            line_color="#2f6fdb",
            annotation_text=f"D = {d_val:.4g}",
            annotation_position="top right",
        )

    figure.update_xaxes(title_text="triggered structure")
    figure.update_yaxes(title_text="perceptual richness / differentiation")
    _apply_base_layout(
        figure,
        theme,
        title=f"Differentiation ({len(df)} structures, {dp_label})",
    )
    return figure
