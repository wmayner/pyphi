"""Plots of results: sweeps, trajectories, estimates, complexes, matching and others."""

from __future__ import annotations

import math
from collections.abc import Iterable
from collections.abc import Sequence
from numbers import Real
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import pandas as pd

from pyphi import utils
from pyphi.models.fmt import fmt_units
from pyphi.visualize._deps import require_plotly
from pyphi.visualize._deps import require_plotly_subplots
from pyphi.visualize._labels import quantity_label
from pyphi.visualize._labels import state_labels
from pyphi.visualize._labels import unit_labels_of
from pyphi.visualize._plotly import NAMES
from pyphi.visualize._plotly import finish
from pyphi.visualize._plotly import line
from pyphi.visualize._plotly import panels
from pyphi.visualize._plotly import series_colors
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


def _check_columns(df: Any, columns: Iterable[str], caller: str) -> None:
    """Raise an error unless ``columns`` are columns of the table."""
    for column in columns:
        if column not in df.columns:
            available = ", ".join(map(str, df.columns))
            raise ValueError(
                f"{caller}: unknown column {column!r}; available columns: {available}"
            )


def _columns_to_plot(
    df: Any, y: str | Sequence[str] | None, caller: str, exclude: Iterable[str] = ()
) -> dict[str, np.ndarray]:
    """Return the values of the columns to plot, by the name of the column.

    ``y`` is a column or several. Without it, the first of ``_PREFERRED_NUMERIC_COLS``
    that the table has is used, or else its first column of numbers that isn't in
    ``exclude``.
    """
    if y is None:
        numeric = df.select_dtypes(include="number").columns.difference(
            list(exclude), sort=False
        )
        candidates = [*_PREFERRED_NUMERIC_COLS, *numeric]
        y = next((column for column in candidates if column in df.columns), None)
        if y is None:
            raise ValueError(
                f"{caller}: no numeric column found to plot; pass y=<column> explicitly"
            )
    columns = [y] if isinstance(y, str) else list(y)
    if not columns:
        raise ValueError(f"{caller} requires at least one column name in y")
    _check_columns(df, columns, caller)
    try:
        return {column: df[column].to_numpy(dtype=float) for column in columns}
    except (TypeError, ValueError):
        raise ValueError(
            f"{caller}: not all values of {', '.join(columns)} are numbers"
        ) from None


def _state_labels_for_alphabet(alphabet: tuple[int, ...]) -> list[str]:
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


def _substrates_are_values(result: Any) -> bool:
    """Whether a sweep labels its substrates with the values of a parameter.

    The labels of substrates that were given as a sequence are numbers too, but these
    are only positions: 0, 1, 2 and so on.
    """
    labels = {*result.df["substrate"], *(cell[0] for cell in result.skipped)}
    return all(isinstance(label, Real) for label in labels) and labels != set(
        range(len(labels))
    )


def _row_names(result: Any, columns: Iterable[str]) -> list[str]:
    """Return, for each row of a sweep, its values in ``columns`` as one text."""
    names = []
    for column in columns:
        values = result.df[column]
        if column == "state":
            names.append(state_labels(values))
        elif column == "subset":
            labels = {unit_labels_of(item) for item in result.results}
            unit_labels = labels.pop() if len(labels) == 1 else None
            names.append([fmt_units(units, unit_labels) for units in values])
        else:
            names.append([str(value) for value in values])
    return [" | ".join(row) for row in zip(*names, strict=True)] or [""] * len(result.df)


def plot_sweep(
    result: Any,
    *,
    y: str | None = None,
    x: str | None = None,
    color: str | None = None,
    theme: Theme | None = None,
    fig: go.Figure | None = None,
) -> go.Figure:
    """Plot one column of a sweep's table against what differs between its rows.

    Rows can differ in ``substrate``, ``formalism``, ``subset`` (the system) and
    ``state``. How many of these take more than one value determines what is drawn:

    - One: a bar for each row.
    - Two: a heatmap, in which color shows the values of ``y``.
    - Three or four: bars, in a different color for each value of the first. The others
      are combined in the labels of the horizontal axis.

    Everything that differs is shown in one of these ways, so a bar never stands for
    several combinations. A combination that was given more than once is drawn once. If
    its values differ, because a function with a random result was used, their mean is
    drawn.

    If the substrates are labeled with the values of a parameter, these are the
    horizontal axis, and lines are drawn instead of bars. Lines are also drawn where
    there would be more than 32 bars of one color.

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
        that vary; the default is the second. For bars, the other columns that vary then
        determine the color. If ``x`` is one of the results, such as ``"big_phi"``,
        there is a point for each row.
    color : str, optional
        The column that determines the color of the bars, lines or points. If it is
        given, no heatmap is drawn.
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
    theme = theme or DEFAULT_THEME
    figure, _ = panels(fig)
    df = result.df
    if not len(df):
        return finish(figure, theme, "Sweep", empty="The sweep has no results")
    ((quantity, values),) = _columns_to_plot(df, y, "plot_sweep", _SWEEP_AXES).items()
    _check_columns(df, [c for c in (x, color) if c is not None], "plot_sweep")

    axes = [axis for axis in _SWEEP_AXES if axis in df.columns]
    varying = [axis for axis in axes if df[axis].nunique(dropna=False) > 1]
    has_parameter = "substrate" in varying and _substrates_are_values(result)
    if x is None and has_parameter and color != "substrate":
        x = "substrate"
    points = x is not None and x not in _SWEEP_AXES
    # Every column that varies goes to the horizontal axis or to the color.
    rest = [axis for axis in varying if axis not in (x, color)]
    split = [] if color is None else [color]
    if x is not None:
        across, split = [x], split if points else split + rest
    elif split or len(rest) < 2:
        across = rest or axes[-1:]
    else:
        across, split = rest[1:], rest[:1]
    numeric = points or (has_parameter and across == ["substrate"])

    table = pd.DataFrame(
        {
            "color": _row_names(result, split),
            "x": df[across[0]].to_numpy(dtype=float)
            if numeric
            else _row_names(result, across),
            "row": _row_names(result, varying or axes[-1:]),
            "y": values,
        }
    )
    groups = list(dict.fromkeys(table["color"]))
    if not points:
        # Rows with the same names repeat one combination.
        table = (
            table.groupby(["color", "x", "row"], sort=False)["y"].mean().reset_index()
        )
    if numeric:
        table = table.sort_values("x", kind="stable")

    label = quantity_label(quantity, df)
    title = f"Sweep: {label}"
    if result.skipped:
        title += f" ({len(result.skipped)} unreachable, not shown)"
    x_title = quantity_label(across[0], df) if points else " × ".join(across)
    figure.update_xaxes(title_text=x_title, **({} if numeric else NAMES))
    if color is None and len(varying) == 2 and {*across, *split} == {*varying}:
        # Not ``unstack(sort=False)``, which puts values into the wrong cells.
        grid = table.pivot(index="color", columns="x", values="y")
        grid = grid.loc[groups, list(dict.fromkeys(table["x"]))]
        figure.add_trace(
            go.Heatmap(
                z=grid,
                x=grid.columns,
                y=grid.index,
                colorscale=theme.colorscale,
                colorbar={"title": label},
                hovertemplate=(
                    f"%{{y}} | %{{x}}<br>{label} = %{{z:.4g}}<extra></extra>"
                ),
            )
        )
        figure.update_yaxes(title_text=split[0], autorange="reversed", **NAMES)
        return finish(figure, theme, title)

    for name, tint in zip(groups, series_colors(theme, len(groups)), strict=True):
        rows = table[table["color"] == name]
        x_line = f"{x_title} = %{{x:.4g}}<br>" if points else ""
        options = {
            "x": rows["x"],
            "y": rows["y"],
            "name": name,
            "showlegend": bool(split),
            "hovertext": rows["row"],
            "hovertemplate": (
                f"%{{hovertext}}<br>{x_line}{label} = %{{y:.4g}}<extra></extra>"
            ),
        }
        if points:
            trace = line(color=tint, theme=theme, mode="markers", **options)
        elif numeric or len(rows) > 32:
            trace = line(color=tint, theme=theme, **options)
        else:
            trace = go.Bar(marker={"color": tint}, **options)
        figure.add_trace(trace)
    figure.update_layout(legend_title_text=" × ".join(split))
    figure.update_yaxes(title_text=label)
    return finish(figure, theme, title)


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
