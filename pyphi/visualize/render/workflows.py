"""Plots of sweeps, trajectories, landscapes, optimizations and estimates from data."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi.visualize._deps import require_plotly
from pyphi.visualize._deps import require_plotly_subplots
from pyphi.visualize.theme import DEFAULT_THEME
from pyphi.visualize.theme import Theme

if TYPE_CHECKING:
    import plotly.graph_objects as go

# Ordered preference when auto-selecting a numeric y column from sweep/trajectory tables.
_PREFERRED_NUMERIC_COLS = (
    "phi",
    "big_phi",
    "signed_phi",
    "normalized_phi",
    "n_distinctions",
    "sum_phi_d",
    "sum_phi_r",
    "value",
)
_SWEEP_AXES = ("substrate", "formalism", "subset", "state")
_LANDSCAPE_Y_LABELS = {
    "phi": "φₛ",
    "signed_phi": "signed φₛ",
    "normalized_phi": "normalized φₛ",
    "signed_normalized_phi": "signed normalized φₛ",
    "cause_phi": "cause φ",
    "effect_phi": "effect φ",
    "intrinsic_information": "ii(s)",
    "big_phi": "Φ",
}


def _apply_base_layout(
    figure: Any,
    theme: Theme,
    *,
    title: str | None = None,
) -> Any:
    layout: dict[str, Any] = {
        "plot_bgcolor": theme.background,
        "paper_bgcolor": theme.background,
        "font": {"family": theme.font_family, "size": theme.text_size},
    }
    if title is not None:
        layout["title"] = {"text": title, "font": {"size": theme.text_size + 2}}
    figure.update_layout(**layout)
    return figure


def _empty_annotation(figure: Any, message: str, theme: Theme) -> Any:
    figure.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"family": theme.font_family, "size": theme.text_size + 1},
    )
    return figure


def _format_cell(value: Any) -> str:
    if isinstance(value, tuple):
        return "(" + ",".join(map(str, value)) + ")"
    return str(value)


def _select_numeric_column(
    df: Any,
    y: str | None,
    *,
    exclude: frozenset[str],
    caller: str,
) -> str:
    """Return the column to plot: ``y`` if it is a column, or else a numeric one."""
    if y is not None:
        if y not in df.columns:
            available = ", ".join(map(str, df.columns))
            raise ValueError(
                f"{caller}: unknown column {y!r}; available columns: {available}"
            )
        return y
    for candidate in _PREFERRED_NUMERIC_COLS:
        if candidate in df.columns and candidate not in exclude:
            return candidate
    numeric = [
        col for col in df.select_dtypes(include="number").columns if col not in exclude
    ]
    if numeric:
        return str(numeric[0])
    raise ValueError(
        f"{caller}: no numeric column found to plot; pass y=<column> explicitly"
    )


def _state_labels_for_alphabet(alphabet: tuple[int, ...]) -> list[str]:
    from pyphi import utils

    sep = "" if max(alphabet) <= 10 else ","
    return [sep.join(map(str, s)) for s in utils.all_states(alphabet)]


# ---------------------------------------------------------------------------
# LandscapeSection
# ---------------------------------------------------------------------------


def plot_landscape(
    section: Any,
    *,
    y: str | Sequence[str] = "phi",
    show_boundaries: bool = True,
    show_margins: bool = False,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot φₛ against a parameter of the substrate.

    The line shows φₛ, or the columns in ``y``, at each parameter value θ. Dashed
    vertical lines mark where the regime changes: another partition becomes the minimum
    partition, another state is specified, or another term becomes the smallest and so
    determines φₛ. The curve can bend or jump there. Open diamonds mark values at which
    two partitions or two states are effectively tied, and gray crosses at 0 mark values
    at which the state cannot be reached.

    Parameters
    ----------
    section : LandscapeSection
        The result of :func:`pyphi.landscape_section`. Its attributes explain the terms
        used here.
    y : str or Sequence[str], optional
        One or more columns of ``section.df``. The default is ``"phi"``. Use
        ``"signed_phi"`` to see how the integration varies where it is negative and φₛ is
        therefore 0.
    show_boundaries : bool, optional
        Whether to mark where the regime changes. Default True.
    show_margins : bool, optional
        Whether to add a second panel that shows how far the next best partition, cause
        state and effect state were from being selected. Default False.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, or with ``show_margins``, a new one is
        made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``y`` is empty or contains something that is not a column.
    """
    go = require_plotly()
    df = section.df
    columns = [y] if isinstance(y, str) else list(y)
    if not columns:
        raise ValueError("plot_landscape requires at least one column name in y")
    for col in columns:
        if col not in df.columns:
            available = ", ".join(map(str, df.columns))
            raise ValueError(
                f"plot_landscape: unknown column {col!r}; available columns: {available}"
            )

    figure: Any
    if show_margins:
        subplots = require_plotly_subplots()
        figure = subplots.make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.68, 0.32],
        )
    else:
        figure = go.Figure() if fig is None else fig

    if not len(df):
        _empty_annotation(figure, "No reachable grid points", theme)
        _apply_base_layout(figure, theme, title="Landscape section")
        figure.update_xaxes(title_text="θ")
        return figure

    thetas = df["theta"].to_numpy(dtype=float)
    regimes = df["regime"].to_numpy() if "regime" in df.columns else np.zeros(len(df))
    palette = [theme.effect_color, theme.cause_color, "#2f6fdb", "#e6b422", "#d85a46"]

    def _hover_rows(col: str) -> list[str]:
        rows: list[str] = []
        for idx in range(len(df)):
            val = df[col].iloc[idx]
            val_str = f"{float(val):.4g}" if np.isfinite(val) else str(val)
            parts = [f"<b>θ = {thetas[idx]:.4g}</b>", f"{col} = {val_str}"]
            if "regime" in df.columns:
                parts.append(f"regime {int(regimes[idx])}")
            if "binding" in df.columns and df["binding"].iloc[idx] is not None:
                parts.append(f"binding: {df['binding'].iloc[idx]}")
            if "partition" in df.columns and df["partition"].iloc[idx] is not None:
                parts.append(f"MIP: {df['partition'].iloc[idx]}")
            if "partition_margin" in df.columns:
                pm = df["partition_margin"].iloc[idx]
                if pm is not None and np.isfinite(pm):
                    parts.append(f"partition margin = {float(pm):.4g}")
            rows.append("<br>".join(parts))
        return rows

    row_kw: dict[str, Any] = {"row": 1, "col": 1} if show_margins else {}
    for k, col in enumerate(columns):
        vals = df[col].to_numpy(dtype=float)
        color = palette[k % len(palette)]
        figure.add_trace(
            go.Scatter(
                x=thetas,
                y=vals,
                mode="lines+markers",
                name=_LANDSCAPE_Y_LABELS.get(col, col),
                line={"color": color, "width": theme.edge_width},
                marker={"size": 6, "color": color},
                hovertext=_hover_rows(col),
                hoverinfo="text",
            ),
            **row_kw,
        )

    if "effectively_tied" in df.columns:
        tied_mask = df["effectively_tied"].fillna(False).to_numpy(dtype=bool)
        if tied_mask.any():
            primary = df[columns[0]].to_numpy(dtype=float)
            figure.add_trace(
                go.Scatter(
                    x=thetas[tied_mask],
                    y=primary[tied_mask],
                    mode="markers",
                    name="effectively tied",
                    marker={
                        "symbol": "diamond-open",
                        "size": 11,
                        "color": "#d85a46",
                        "line": {"width": 2, "color": "#d85a46"},
                    },
                    hovertemplate="θ = %{x:.4g}<br>effectively tied<extra></extra>",
                ),
                **row_kw,
            )

    if section.skipped:
        skipped = np.asarray(section.skipped, dtype=float)
        figure.add_trace(
            go.Scatter(
                x=skipped,
                y=np.zeros(len(skipped)),
                mode="markers",
                name="unreachable",
                marker={"symbol": "x", "size": 9, "color": "#888888"},
                hovertemplate="θ = %{x:.4g}<br>unreachable<extra></extra>",
            ),
            **row_kw,
        )

    if show_boundaries:
        for left, right in section.boundaries:
            mid = 0.5 * (float(left) + float(right))
            figure.add_vline(
                x=mid,
                line_dash="dash",
                line_color="rgba(120, 120, 120, 0.55)",
                line_width=1,
            )

    if show_margins:
        margin_specs = (
            ("partition_margin", "partition margin", "#2f6fdb"),
            ("cause_state_margin", "cause-state margin", theme.cause_color),
            ("effect_state_margin", "effect-state margin", theme.effect_color),
        )
        for col, label, color in margin_specs:
            if col in df.columns:
                vals = df[col].to_numpy(dtype=float)
                if np.isfinite(vals).any():
                    figure.add_trace(
                        go.Scatter(
                            x=thetas,
                            y=vals,
                            mode="lines+markers",
                            name=label,
                            line={"color": color, "width": 1.5},
                            marker={"size": 4, "color": color},
                        ),
                        row=2,
                        col=1,
                    )
        figure.update_yaxes(title_text="selection margin", row=2, col=1)
        figure.update_xaxes(title_text="θ", row=2, col=1)
    else:
        figure.update_xaxes(title_text="θ")

    y_title = (
        _LANDSCAPE_Y_LABELS.get(columns[0], columns[0]) if len(columns) == 1 else "value"
    )
    if show_margins:
        figure.update_yaxes(title_text=y_title, row=1, col=1)
    else:
        figure.update_yaxes(title_text=y_title)

    n_regimes = int(df["regime"].nunique()) if "regime" in df.columns else 0
    _apply_base_layout(
        figure,
        theme,
        title=f"Landscape section ({len(df)} points, {n_regimes} regimes)",
    )
    return figure


# ---------------------------------------------------------------------------
# OptimizationResult
# ---------------------------------------------------------------------------


def plot_optimization(
    result: Any,
    *,
    show_population: bool = True,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the candidates that a search tried, and the best value so far.

    Candidates are in the order in which they were tried. Each gray dot shows the value
    of the optimized quantity for one of them. The line shows the best value so far, and
    the star the best of all. A red cross is a candidate whose state cannot be reached.
    It has no value, and is drawn at the level of the lowest one.

    Parameters
    ----------
    result : pyphi.OptimizationResult
        The result of :func:`pyphi.optimize`.
    show_population : bool, optional
        Whether to show each candidate, and not only the best value so far. Default True.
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
    df = result.trajectory
    if not len(df):
        _empty_annotation(figure, "No evaluations recorded", theme)
        _apply_base_layout(figure, theme, title="Optimization trajectory")
        return figure

    evals = df["eval"].to_numpy(dtype=int)
    objectives = df["objective"].to_numpy(dtype=float)
    reachable = (
        df["reachable"].to_numpy(dtype=bool)
        if "reachable" in df.columns
        else np.isfinite(objectives)
    )
    finite_mask = reachable & np.isfinite(objectives)
    param_cols = [c for c in df.columns if c.startswith("p") and c[1:].isdigit()]

    def _param_summary(idx: int) -> str:
        if not param_cols:
            return ""
        return (
            "<br>params: ("
            + ", ".join(f"{float(df[c].iloc[idx]):.4g}" for c in param_cols)
            + ")"
        )

    if show_population and finite_mask.any():
        r_idx = np.flatnonzero(finite_mask)
        hover = [
            (
                f"eval {int(evals[i])}"
                + (
                    f" (gen {int(df['generation'].iloc[i])})"
                    if "generation" in df.columns
                    else ""
                )
                + f"<br>{result.quantity_name} = {objectives[i]:.4g}"
                + _param_summary(int(i))
            )
            for i in r_idx
        ]
        figure.add_trace(
            go.Scatter(
                x=evals[r_idx],
                y=objectives[r_idx],
                mode="markers",
                name="evaluations",
                marker={
                    "size": 6,
                    "color": "rgba(100, 100, 100, 0.35)",
                },
                hovertext=hover,
                hoverinfo="text",
            )
        )

    if finite_mask.any():
        r_idx = np.flatnonzero(finite_mask)
        r_evals = evals[r_idx]
        r_obj = objectives[r_idx]
        best_so_far = (
            np.maximum.accumulate(r_obj)
            if result.goal == "maximize"
            else np.minimum.accumulate(r_obj)
        )
        figure.add_trace(
            go.Scatter(
                x=r_evals,
                y=best_so_far,
                mode="lines",
                name="best so far",
                line={"color": theme.effect_color, "width": theme.edge_width + 0.5},
                hovertemplate=(
                    "eval %{x}<br>best "
                    f"{result.quantity_name} = "
                    "%{y:.4g}<extra></extra>"
                ),
            )
        )
        win_pos = (
            int(np.argmax(r_obj)) if result.goal == "maximize" else int(np.argmin(r_obj))
        )
        win_eval = int(r_evals[win_pos])
        win_val = float(r_obj[win_pos])
        figure.add_trace(
            go.Scatter(
                x=[win_eval],
                y=[win_val],
                mode="markers",
                name="best",
                marker={
                    "symbol": "star",
                    "size": 14,
                    "color": theme.cause_color,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate=(
                    f"best at eval {win_eval}<br>"
                    f"{result.quantity_name} = {win_val:.4g}<extra></extra>"
                ),
            )
        )
    else:
        _empty_annotation(figure, "No reachable candidate found", theme)

    unreach_mask = ~reachable
    if unreach_mask.any():
        u_evals = evals[unreach_mask]
        y_base = float(np.nanmin(objectives[finite_mask])) if finite_mask.any() else 0.0
        figure.add_trace(
            go.Scatter(
                x=u_evals,
                y=np.full(len(u_evals), y_base),
                mode="markers",
                name="unreachable",
                marker={"symbol": "x", "size": 8, "color": "#d85a46"},
                hovertemplate="eval %{x}<br>unreachable<extra></extra>",
            )
        )

    best_str = (
        f"{float(result.best_objective):.4g}"
        if np.isfinite(result.best_objective)
        else "none"
    )
    figure.update_xaxes(title_text="evaluation")
    figure.update_yaxes(title_text=result.quantity_name)
    _apply_base_layout(
        figure,
        theme,
        title=f"Optimization ({result.goal} {result.quantity_name}; best = {best_str})",
    )
    return figure


# ---------------------------------------------------------------------------
# PhiPosterior, CoverageReport, edge probabilities
# ---------------------------------------------------------------------------


def plot_phi_posterior(
    posterior: Any,
    *,
    threshold: float | None = None,
    show_complexes: bool = True,
    bins: int = 30,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the distribution of φₛ over the substrates that are compatible with the data.

    The gray bar at 0 shows the fraction of substrates in which φₛ is 0, and the green
    histogram shows how φₛ is distributed in the others. The heights add up to 1.
    Vertical lines mark the median (solid) and the 5% and 95% quantiles (dotted) of the
    positive values alone. Substrates in which the state cannot be reached are left out,
    and the title says how many there are.

    A second panel shows how often each set of units is the maximal complex, as a
    fraction of all substrates drawn.

    Parameters
    ----------
    posterior : PhiPosterior
        The result of :func:`pyphi.phi_posterior`.
    threshold : float, optional
        A value of φₛ to mark with a dashed line. In the second panel, only complexes
        whose φₛ exceeds it are then counted, if their φₛ was recorded.
    show_complexes : bool, optional
        Whether to add the second panel. Default True. It is left out if the search for
        the maximal complex was skipped (``posterior.screened``).
    bins : int, optional
        The largest number of bars in the histogram. Default 30.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, or if there is a second panel, a new one
        is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``threshold`` is negative or not a number.
    """
    go = require_plotly()
    if threshold is not None and (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float, np.number))
        or math.isnan(float(threshold))
        or float(threshold) < 0.0
    ):
        raise ValueError(f"threshold must be a nonnegative number, got {threshold!r}")

    if show_complexes and posterior.complex_identity is not None:
        if threshold is not None and posterior.complex_phi_samples is not None:
            identities = posterior.complex_identity_above(float(threshold))
        else:
            identities = posterior.complex_identity
    else:
        identities = None

    has_complex_panel = bool(identities)
    figure: Any
    if has_complex_panel:
        subplots = require_plotly_subplots()
        figure = subplots.make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.62, 0.38],
            subplot_titles=("Posterior distribution of φₛ", "Maximal complex identity"),
            horizontal_spacing=0.12,
        )
    else:
        figure = go.Figure() if fig is None else fig

    reachable = posterior._reachable()
    tol = posterior._tolerance()
    n_total = len(posterior.samples)
    n_reach = int(reachable.size)
    col_kw: dict[str, Any] = {"row": 1, "col": 1} if has_complex_panel else {}

    if n_reach == 0:
        _empty_annotation(figure, "No reachable posterior draws", theme)
    else:
        positive = reachable[reachable > tol]
        zero_frac = float(n_reach - positive.size) / n_reach
        if zero_frac > 0.0:
            figure.add_trace(
                go.Bar(
                    x=[0.0],
                    y=[zero_frac],
                    name=f"φₛ = 0 ({zero_frac:.1%})",
                    marker={"color": "#b0b0b0"},
                    hovertemplate=(
                        f"φₛ = 0<br>fraction = {zero_frac:.3f}<extra></extra>"
                    ),
                ),
                **col_kw,
            )
        if positive.size > 0:
            # Normalize positive histogram weights by total reachable draws so
            # bar heights + the zero-mass bar sum to 1 (a proper probability mixture).
            counts, edges = np.histogram(positive, bins=max(1, min(bins, positive.size)))
            centers = 0.5 * (edges[:-1] + edges[1:])
            widths = edges[1:] - edges[:-1]
            probs = counts / n_reach
            figure.add_trace(
                go.Bar(
                    x=centers,
                    y=probs,
                    width=widths * 0.92,
                    name=f"φₛ > 0 ({positive.size / n_reach:.1%})",
                    marker={"color": theme.effect_color},
                    hovertemplate="φₛ ≈ %{x:.4g}<br>fraction = %{y:.3f}<extra></extra>",
                ),
                **col_kw,
            )
            q05, q50, q95 = posterior.conditional_quantiles([0.05, 0.5, 0.95])
            for qval, qname, dash in (
                (float(q50), "cond. median", "solid"),
                (float(q05), "cond. 5% / 95%", "dot"),
                (float(q95), None, "dot"),
            ):
                figure.add_vline(
                    x=qval,
                    line_dash=dash,
                    line_color=theme.cause_color,
                    line_width=1.5,
                    **col_kw,
                )
                if qname is not None:
                    figure.add_annotation(
                        x=qval,
                        y=1.0,
                        yref="y domain",
                        text=f"{qname}: {qval:.3g}",
                        showarrow=False,
                        yanchor="bottom",
                        font={
                            "size": max(9, theme.text_size - 2),
                            "color": theme.cause_color,
                        },
                        **col_kw,
                    )
        if threshold is not None:
            t_val = float(threshold)
            figure.add_vline(
                x=t_val,
                line_dash="dash",
                line_color="#d85a46",
                line_width=1.5,
                **col_kw,
            )

    if has_complex_panel and identities is not None:
        ordered = sorted(identities.items(), key=lambda kv: (kv[1], kv[0]))
        labels = [
            "∅ (none)" if not units else _format_cell(units) for units, _ in ordered
        ]
        fracs = [frac for _, frac in ordered]
        colors = ["#b0b0b0" if not units else "#2f6fdb" for units, _ in ordered]
        figure.add_trace(
            go.Bar(
                y=labels,
                x=fracs,
                orientation="h",
                name="complex identity",
                marker={"color": colors},
                hovertemplate="%{y}<br>fraction = %{x:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        figure.update_xaxes(title_text="fraction of draws", range=[0, 1], row=1, col=2)

    p_pos_str = (
        f"{posterior.p_positive:.1%}" if np.isfinite(posterior.p_positive) else "nan"
    )
    unreach_note = (
        f", {posterior.p_unreachable:.1%} unreachable"
        if posterior.p_unreachable > 0
        else ""
    )
    if has_complex_panel:
        figure.update_xaxes(title_text="φₛ", row=1, col=1)
        figure.update_yaxes(title_text="fraction of reachable draws", row=1, col=1)
    else:
        figure.update_xaxes(title_text="φₛ")
        figure.update_yaxes(title_text="fraction of reachable draws")
    _apply_base_layout(
        figure,
        theme,
        title=f"φₛ posterior ({n_total} draws, P(φₛ > 0) = {p_pos_str}{unreach_note})",
    )
    return figure


def plot_coverage(
    coverage: Any,
    *,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot how many transitions were observed from each state.

    Each bar is a current state, written as the states of the units, first unit first. A
    state without a bar was never observed, so the data say nothing about the transitions
    from it. For more than 64 states, the counts are drawn as a line, with a red dot for
    each state that was never observed.

    Parameters
    ----------
    coverage : CoverageReport
        The counts: the ``coverage`` of the :class:`~pyphi.estimate.SubstratePosterior`
        that :func:`pyphi.estimate_substrate` returns.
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
    counts = np.asarray(coverage.counts, dtype=int)
    n_states = int(counts.size)
    if n_states <= 64:
        x_labels: Any = _state_labels_for_alphabet(coverage.alphabet)
        colors = ["#d85a46" if c == 0 else theme.effect_color for c in counts.tolist()]
        figure.add_trace(
            go.Bar(
                x=x_labels,
                y=counts,
                marker={"color": colors},
                hovertemplate="state %{x}<br>count = %{y}<extra></extra>",
                showlegend=False,
            )
        )
        figure.update_xaxes(title_text="current state (little-endian)")
    else:
        idx = np.arange(n_states)
        figure.add_trace(
            go.Scatter(
                x=idx,
                y=counts,
                mode="lines",
                line={"color": theme.effect_color, "width": 1.5},
                name="observations",
                hovertemplate="state #%{x}<br>count = %{y}<extra></extra>",
            )
        )
        zero_idx = np.flatnonzero(counts == 0)
        if zero_idx.size:
            figure.add_trace(
                go.Scatter(
                    x=zero_idx,
                    y=np.zeros(zero_idx.size),
                    mode="markers",
                    name="uncovered",
                    marker={"color": "#d85a46", "size": 5},
                    hovertemplate="state #%{x}<br>uncovered (0)<extra></extra>",
                )
            )
        figure.update_xaxes(title_text="current state index")

    figure.update_yaxes(title_text="observed transitions")
    pct = 100.0 * coverage.fraction_covered
    total = int(counts.sum())
    _apply_base_layout(
        figure,
        theme,
        title=(
            f"State coverage ({int(np.count_nonzero(counts))}/{n_states} states, "
            f"{pct:.1f}%, {total:,} transitions)"
        ),
    )
    return figure


def plot_edge_probability(
    matrix: Any,
    *,
    unit_labels: Sequence[str] | None = None,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot how probable it is that each unit affects each other unit.

    Each row is the unit that affects and each column the unit that is affected. Color
    shows the probability, on a scale from 0 to 1.

    Parameters
    ----------
    matrix : array_like
        The probabilities, from :meth:`SubstratePosterior.edge_probability
        <pyphi.estimate.SubstratePosterior.edge_probability>`. This is a square array in
        which ``matrix[i][j]`` is the probability that unit ``i`` affects unit ``j``.
    unit_labels : Sequence[str], optional
        Labels of the units. By default they are numbered.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``matrix`` is not square, or ``unit_labels`` has another length.
    """
    go = require_plotly()
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(
            f"edge probability matrix must be a square 2-D array; got shape {arr.shape}"
        )
    n = arr.shape[0]
    labels = (
        [str(lbl) for lbl in unit_labels]
        if unit_labels is not None
        else [str(i) for i in range(n)]
    )
    if len(labels) != n:
        raise ValueError(
            f"unit_labels length ({len(labels)}) must match matrix size ({n})"
        )
    figure = go.Figure() if fig is None else fig
    figure.add_trace(
        go.Heatmap(
            z=arr,
            x=labels,
            y=labels,
            zmin=0.0,
            zmax=1.0,
            colorscale=theme.colorscale,
            colorbar={"title": "Pr(edge)"},
            hovertemplate="%{y} → %{x}<br>Pr(edge) = %{z:.3f}<extra></extra>",
        )
    )
    figure.update_xaxes(title_text="target unit")
    figure.update_yaxes(title_text="source unit", autorange="reversed")
    _apply_base_layout(figure, theme, title="Posterior edge probability")
    return figure


# ---------------------------------------------------------------------------
# SweepResult
# ---------------------------------------------------------------------------


def plot_sweep(
    result: Any,
    *,
    y: str | None = None,
    x: str | None = None,
    color: str | None = None,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot one column of a sweep's table against what differs between its rows.

    Rows can differ in ``substrate``, ``formalism``, ``subset`` (the system) and
    ``state``. How many of these take more than one value determines what is drawn:

    - One: a bar for each row.
    - Two: a heatmap, in which color shows the values of ``y``.
    - Three or four: bars, in a different color for each value of the first. The others
      are combined in the labels of the horizontal axis.

    Where there would be more than 32 bars of one color, a line is drawn instead.

    Parameters
    ----------
    result : pyphi.SweepResult
        The result of :func:`pyphi.sweep`, or the collected results of a campaign that
        ran a sweep.
    y : str, optional
        The column to plot. The default is the first of these that the table has:
        ``"phi"``, ``"big_phi"``, ``"signed_phi"``, ``"normalized_phi"``,
        ``"n_distinctions"``, ``"sum_phi_d"``, ``"sum_phi_r"``, ``"value"``. If it has
        none of them, the first column of numbers is used.
    x : str, optional
        The column on the horizontal axis. For a heatmap, choose one of the two columns
        that vary; the default is the second. For bars, rows with the same value are
        drawn at the same place, one over the other, unless ``color`` separates them.
    color : str, optional
        The column that determines the color of the bars. If it is given, bars are drawn
        instead of a heatmap.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, a new one is made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``y``, ``x`` or ``color`` is not a column, or if ``y`` is omitted and the
        table has no column of numbers.
    """
    go = require_plotly()
    figure = go.Figure() if fig is None else fig
    df = result.df
    if not len(df):
        _empty_annotation(figure, "Sweep result is empty", theme)
        _apply_base_layout(figure, theme, title="Sweep result")
        return figure

    y_col = _select_numeric_column(
        df, y, exclude=frozenset(_SWEEP_AXES), caller="plot_sweep"
    )
    present_axes = [a for a in _SWEEP_AXES if a in df.columns]
    varying = [a for a in present_axes if df[a].nunique(dropna=False) > 1]
    for opt_name, opt_val in (("x", x), ("color", color)):
        if opt_val is not None and opt_val not in df.columns:
            available = ", ".join(map(str, df.columns))
            raise ValueError(
                f"plot_sweep: unknown {opt_name} column {opt_val!r}; "
                f"available columns: {available}"
            )

    y_label = _LANDSCAPE_Y_LABELS.get(y_col, y_col)

    # 2-axis heatmap when two axes vary and the caller did not force a color split.
    if len(varying) == 2 and color is None:
        x_axis = x if x is not None else varying[1]
        y_axis = varying[0] if x_axis == varying[1] else varying[1]
        x_vals = list(dict.fromkeys(df[x_axis]))
        y_vals = list(dict.fromkeys(df[y_axis]))
        x_idx = {v: i for i, v in enumerate(x_vals)}
        y_idx = {v: i for i, v in enumerate(y_vals)}
        grid = np.full((len(y_vals), len(x_vals)), np.nan, dtype=float)
        for row_x, row_y, val in zip(df[x_axis], df[y_axis], df[y_col], strict=True):
            grid[y_idx[row_y], x_idx[row_x]] = float(val) if val is not None else np.nan
        x_labels = [_format_cell(v) for v in x_vals]
        y_labels = [_format_cell(v) for v in y_vals]
        figure.add_trace(
            go.Heatmap(
                z=grid,
                x=x_labels,
                y=y_labels,
                colorscale=theme.colorscale,
                colorbar={"title": y_label},
                hovertemplate=(
                    f"{y_axis}: %{{y}}<br>{x_axis}: %{{x}}<br>"
                    f"{y_label} = %{{z:.4g}}<extra></extra>"
                ),
            )
        )
        figure.update_xaxes(title_text=x_axis)
        figure.update_yaxes(title_text=y_axis, autorange="reversed")
        _apply_base_layout(
            figure, theme, title=f"Sweep: {y_label} by {y_axis} × {x_axis}"
        )
        return figure

    # 1-D or grouped bar/line plot.
    if x is not None:
        x_cols = [x]
    elif len(varying) <= 1:
        x_cols = varying or (present_axes[-1:] if present_axes else [])
    else:
        group_col = color if color is not None else varying[0]
        x_cols = [a for a in varying if a != group_col]
        if color is None:
            color = group_col

    def _x_label_row(sub_df: Any) -> list[str]:
        if not x_cols:
            return [str(i) for i in range(len(sub_df))]
        if len(x_cols) == 1:
            return [_format_cell(v) for v in sub_df[x_cols[0]]]
        return [
            " | ".join(_format_cell(v) for v in tup)
            for tup in zip(*(sub_df[c] for c in x_cols), strict=True)
        ]

    palette = [theme.effect_color, theme.cause_color, "#2f6fdb", "#e6b422", "#d85a46"]
    if color is not None:
        groups = list(dict.fromkeys(df[color]))
        for k, grp in enumerate(groups):
            sub = df[df[color] == grp]
            xs = _x_label_row(sub)
            ys = sub[y_col].to_numpy(dtype=float)
            c = palette[k % len(palette)]
            if len(xs) > 32:
                figure.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        name=_format_cell(grp),
                        line={"color": c},
                    )
                )
            else:
                figure.add_trace(
                    go.Bar(
                        x=xs,
                        y=ys,
                        name=_format_cell(grp),
                        marker={"color": c},
                    )
                )
        figure.update_layout(barmode="group")
    else:
        xs = _x_label_row(df)
        ys = df[y_col].to_numpy(dtype=float)
        if len(xs) > 32:
            figure.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    line={"color": theme.effect_color, "width": theme.edge_width},
                    showlegend=False,
                )
            )
        else:
            figure.add_trace(
                go.Bar(
                    x=xs,
                    y=ys,
                    marker={"color": theme.effect_color},
                    showlegend=False,
                )
            )

    figure.update_xaxes(title_text=" × ".join(x_cols) if x_cols else "cell")
    figure.update_yaxes(title_text=y_label)
    _apply_base_layout(figure, theme, title=f"Sweep: {y_label} ({len(df)} cells)")
    return figure


# ---------------------------------------------------------------------------
# TrajectoryAnalysis
# ---------------------------------------------------------------------------


def plot_trajectory(
    trajectory: Any,
    *,
    y: str | Sequence[str] | None = None,
    show_states: bool = True,
    theme: Theme = DEFAULT_THEME,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot the results for a sequence of states against time.

    Each line shows one column of the table, by default φₛ if it was computed. Red
    crosses at 0 mark the time steps that were not analyzed because their state cannot be
    reached. A second panel shows the state of each unit at each time step, by color.
    There the units are called ``u0``, ``u1`` and so on.

    Parameters
    ----------
    trajectory : pyphi.TrajectoryAnalysis
        The result of :func:`pyphi.analyze_trajectory`.
    y : str or Sequence[str], optional
        One or more columns of ``trajectory.df``. The default is chosen as in
        :func:`plot_sweep`.
    show_states : bool, optional
        Whether to add the second panel. Default True.
    theme : Theme, optional
        Colors, sizes and fonts.
    fig : plotly.graph_objects.Figure, optional
        A figure to add the plot to. By default, or with ``show_states``, a new one is
        made.

    Returns
    -------
    plotly.graph_objects.Figure
        The figure.

    Raises
    ------
    ValueError
        If ``y`` is empty or contains something that is not a column, or if it is omitted
        and the table has no column of numbers.
    """
    go = require_plotly()
    df = trajectory.df
    has_states = show_states and bool(trajectory.states)

    figure: Any
    if has_states:
        subplots = require_plotly_subplots()
        figure = subplots.make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.68, 0.32],
        )
    else:
        figure = go.Figure() if fig is None else fig

    if not len(df):
        _empty_annotation(figure, "Trajectory is empty", theme)
        _apply_base_layout(figure, theme, title="Trajectory analysis")
        return figure

    exclude = frozenset({"time", "formalism", "subset", "state", "reachable"})
    if y is None:
        columns = [
            _select_numeric_column(df, None, exclude=exclude, caller="plot_trajectory")
        ]
    elif isinstance(y, str):
        columns = [
            _select_numeric_column(df, y, exclude=exclude, caller="plot_trajectory")
        ]
    else:
        columns = [
            _select_numeric_column(df, col, exclude=exclude, caller="plot_trajectory")
            for col in y
        ]
        if not columns:
            raise ValueError("plot_trajectory requires at least one column name in y")

    times = df["time"].to_numpy(dtype=int)
    reachable = (
        df["reachable"].to_numpy(dtype=bool)
        if "reachable" in df.columns
        else np.ones(len(df), dtype=bool)
    )
    row_kw: dict[str, Any] = {"row": 1, "col": 1} if has_states else {}
    palette = [theme.effect_color, theme.cause_color, "#2f6fdb", "#e6b422"]

    for k, col in enumerate(columns):
        vals = df[col].to_numpy(dtype=float)
        color = palette[k % len(palette)]
        figure.add_trace(
            go.Scatter(
                x=times,
                y=vals,
                mode="lines+markers" if len(times) <= 100 else "lines",
                name=_LANDSCAPE_Y_LABELS.get(col, col),
                line={"color": color, "width": theme.edge_width},
                marker={"size": 5, "color": color},
            ),
            **row_kw,
        )

    if (~reachable).any():
        u_times = times[~reachable]
        figure.add_trace(
            go.Scatter(
                x=u_times,
                y=np.zeros(len(u_times)),
                mode="markers",
                name="unreachable",
                marker={"symbol": "x", "size": 8, "color": "#d85a46"},
                hovertemplate="t = %{x}<br>unreachable<extra></extra>",
            ),
            **row_kw,
        )

    if has_states:
        state_arr = np.asarray(trajectory.states, dtype=int).T  # (units, timesteps)
        n_units = state_arr.shape[0]
        unit_labels = [f"u{i}" for i in range(n_units)]
        figure.add_trace(
            go.Heatmap(
                z=state_arr,
                x=times,
                y=unit_labels,
                colorscale=theme.colorscale,
                showscale=False,
                hovertemplate="t = %{x}<br>%{y} = %{z}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        figure.update_yaxes(title_text="unit", row=2, col=1)
        figure.update_xaxes(title_text="time", row=2, col=1)
        figure.update_yaxes(
            title_text=(
                _LANDSCAPE_Y_LABELS.get(columns[0], columns[0])
                if len(columns) == 1
                else "value"
            ),
            row=1,
            col=1,
        )
    else:
        figure.update_xaxes(title_text="time")
        figure.update_yaxes(
            title_text=(
                _LANDSCAPE_Y_LABELS.get(columns[0], columns[0])
                if len(columns) == 1
                else "value"
            )
        )

    _apply_base_layout(
        figure,
        theme,
        title=(
            f"Trajectory analysis ({len(times)} steps, "
            f"{len(trajectory.unique_results)} distinct states)"
        ),
    )
    return figure
