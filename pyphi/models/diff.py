# models/diff.py
"""Comparisons of two results, returned by ``a.diff(b)``.

A :class:`ResultDiff` gives the change in φ, whether the minimum partition
changed, the distinctions, relations or causal links that were gained, lost or
changed (each a :class:`Change`), and the settings that differ. To see what
determined a single result, use ``result.explain()``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pyphi import numerics
from pyphi.data_structures import FrozenMap
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import Table


@dataclass(frozen=True)
class Change:
    """One item that differs between two results.

    Attributes
    ----------
    kind : str
        What changed. For distinctions, relations and causal links:
        ``"distinction_gained"``, ``"distinction_lost"``,
        ``"distinction_changed"``, ``"relation_gained"``, ``"relation_lost"``,
        ``"link_gained"``, ``"link_lost"`` or ``"link_changed"``. For a single
        mechanism: ``"purview_changed"``. For totals: ``"big_phi"`` (Φ),
        ``"relation_count"`` (the number of relations), ``"relation_sum_phi"``
        (the sum of their φ_r) or ``"relation_degree"`` (the number and summed
        φ_r of the relations of one degree).
    key : Any
        Which item it is: the mechanism of a distinction, the mechanisms of a
        relation, the direction, mechanism and purview of a causal link, or a
        degree. ``None`` for the other totals of relations.
    a_value : Any
        Its value in the first result, usually φ or α, or ``None`` if the first
        result does not have it.
    b_value : Any
        Its value in the second result, or ``None`` if the second does not have
        it.
    tone : str or None
        ``"cause"`` or ``"effect"``, to color it when it is shown in a notebook.
    """

    kind: str
    key: Any
    a_value: Any = None
    b_value: Any = None
    tone: str | None = None


@dataclass(frozen=True, repr=False)
class ResultDiff(Displayable):
    """What changes from one result to another.

    ``a.diff(b)`` returns one for two results of the same type, such as two
    analyses, cause-effect structures or distinctions. All differences are the
    value in ``b`` minus the value in ``a``. Display it for a summary, or call
    :meth:`to_pandas` or :meth:`plot`.

    Attributes
    ----------
    subject : str
        A one-line summary, such as ``"Δφ_s = 0.1"``.
    level : str
        ``"system"`` or ``"mechanism"``.
    delta_phi : float
        The difference in the quantity by which such results are compared: φₛ for
        a system analysis or cause-effect structure, Φ for one under IIT 3.0, φ
        for a distinction, cause or effect, 𝒜 or α in actual causation, and the
        sum of α for an account. :attr:`delta_phi_symbol` says which.
    mip_changed : bool
        Whether the minimum partition changed. It is false if the minimum
        partition of ``b`` ties with that of ``a`` in ``a``, because either could
        have been chosen there. For a causal link, ties are not considered, and it
        is true only if α changed too. It is always false for an account.
    binding_direction_changed : bool or None
        Whether the direction with the smaller φ changed. ``None`` where this was
        not compared.
    changes : tuple[Change, ...]
        The items that were gained, lost or changed.
    config_diff : Mapping[str, tuple] or None
        The settings that differ, each with its value in ``a`` and in ``b``.
    substrate_note : str or None
        A warning if the two results are for different units or substrates.
    delta_big_phi : float or None
        The difference in Φ, the structure integrated information, between two
        analyses or cause-effect structures under IIT 4.0. ``None`` for other
        results.
    delta_phi_label : str or None
        The symbol for ``delta_phi``, or ``None`` to choose it from ``level``.
    """

    subject: str
    level: str
    delta_phi: Any
    mip_changed: bool
    binding_direction_changed: bool | None = None
    changes: tuple[Change, ...] = ()
    config_diff: Mapping[str, tuple[Any, Any]] | None = None
    substrate_note: str | None = None
    delta_big_phi: Any = None
    delta_phi_label: str | None = None

    def __post_init__(self) -> None:
        if self.config_diff is not None and not isinstance(self.config_diff, FrozenMap):
            object.__setattr__(self, "config_diff", FrozenMap(self.config_diff))

    @property
    def delta_phi_symbol(self) -> str:
        """The symbol of the quantity in ``delta_phi``, such as ``"Δφ_s"``."""
        if self.delta_phi_label is not None:
            return self.delta_phi_label
        return "Δφ_s" if self.level == "system" else "Δφ"

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        summary = []
        if self.delta_big_phi is not None:
            summary.append(Row("ΔΦ", self.delta_big_phi))
        summary += [
            Row(self.delta_phi_symbol, self.delta_phi),
            Row("MIP changed", self.mip_changed),
        ]
        if self.binding_direction_changed is not None:
            summary.append(
                Row("Binding direction changed", self.binding_direction_changed)
            )
        if self.substrate_note:
            summary.append(Row("Note", self.substrate_note))
        sections = [Section(label="Summary", rows=tuple(summary))]
        if self.changes:
            sections.append(
                Section(
                    label="Changes",
                    body=(
                        Table(
                            headers=("Change", "Key", "a", "b"),
                            rows=tuple(
                                (c.kind, c.key, c.a_value, c.b_value)
                                for c in self.changes
                            ),
                            row_tones=tuple(
                                (c.tone, None, None, None) for c in self.changes
                            ),
                        ),
                    ),
                )
            )
        if self.config_diff:
            sections.append(
                Section(
                    label="Config differences",
                    body=(
                        Table(
                            headers=("Setting", "a", "b"),
                            rows=tuple(
                                (path, a, b) for path, (a, b) in self.config_diff.items()
                            ),
                        ),
                    ),
                )
            )
        return Description(
            title=self.subject, sections=tuple(sections), compact=self.subject
        )

    def to_pandas(self):
        """Return the differences as a table with one row each.

        Returns
        -------
        pandas.DataFrame
            The columns are ``category``, ``key``, ``a`` and ``b``. The first rows
            give ``delta_big_phi`` (if it was computed), ``delta_phi`` and
            ``mip_changed`` in column ``b``. The others give each change, with its
            ``kind`` as the category, and each setting that differs, with the
            category ``config``.
        """
        from pyphi.models.pandas import records_to_frame

        rows: list[dict[str, Any]] = [
            {"category": "delta_phi", "key": None, "a": None, "b": self.delta_phi},
            {"category": "mip_changed", "key": None, "a": None, "b": self.mip_changed},
        ]
        if self.delta_big_phi is not None:
            rows.insert(
                0,
                {
                    "category": "delta_big_phi",
                    "key": None,
                    "a": None,
                    "b": self.delta_big_phi,
                },
            )
        rows.extend(
            {"category": c.kind, "key": c.key, "a": c.a_value, "b": c.b_value}
            for c in self.changes
        )
        if self.config_diff:
            rows.extend(
                {"category": "config", "key": path, "a": a, "b": b}
                for path, (a, b) in self.config_diff.items()
            )
        return records_to_frame(rows, columns=["category", "key", "a", "b"])

    def plot(self, **kwargs: Any) -> Any:
        """Plot the differences as a bar chart.

        Parameters
        ----------
        **kwargs
            Passed to :func:`pyphi.visualize.plot_diff`.

        Returns
        -------
        plotly.graph_objects.Figure
            The figure.
        """
        from pyphi.visualize import plot_diff

        return plot_diff(self, **kwargs)


def _phi_of(result: Any) -> Any:
    """Return the value by which results of this type are compared, φ or α."""
    return getattr(result, "alpha", None) if hasattr(result, "alpha") else result.phi


def _lazy_partition_ties_of(result: Any) -> Any:
    """Return the tied partitions of a result if they are generated on demand.

    Returns ``None`` if the result stores them, or has none.
    """
    from pyphi.models._lazy_ties import MappedMiceTieSequence
    from pyphi.models._lazy_ties import PartitionTieSequence

    pties = getattr(result, "_partition_ties", None)
    if isinstance(pties, (PartitionTieSequence, MappedMiceTieSequence)):
        return pties
    ria = getattr(result, "_ria", None)
    if ria is not None:
        ria_pties = getattr(ria, "_partition_ties", None)
        if isinstance(ria_pties, PartitionTieSequence):
            return ria_pties
    return None


def _mip_changed(a: Any, b: Any) -> bool:
    """Return whether the minimum partition of ``b`` could not have been that of ``a``.

    It could if it cuts the same connections as one of the partitions that tie
    in ``a``. If ``a`` does not record ties, the minimum partition counts as
    changed only when the partition and φ both differ.
    """
    a_part = getattr(a, "partition", None)
    b_part = getattr(b, "partition", None)
    if a_part is None or b_part is None:
        return a_part is not b_part
    lazy_pties = _lazy_partition_ties_of(a)
    if lazy_pties is not None:
        if lazy_pties.contains_cut(b_part):
            return False
        b_key = b_part.lex_key()
        state_ties = getattr(a, "state_ties", None) or ()
        return all(
            t.partition is None or t.partition.lex_key() != b_key for t in state_ties
        )
    ties = getattr(a, "ties", None)
    if ties:
        a_tie_keys = {t.partition.lex_key() for t in ties if t.partition is not None}
        return b_part.lex_key() not in a_tie_keys
    # Fallback: a real change only if the partition differs AND phi differs.
    if b_part.lex_key() == a_part.lex_key():
        return False
    return not numerics.eq(float(_phi_of(a)), float(_phi_of(b)))


def _config_diff(a: Any, b: Any) -> dict[str, tuple[Any, Any]]:
    a_cfg = getattr(a, "config", None)
    b_cfg = getattr(b, "config", None)
    if a_cfg is None or b_cfg is None:
        return {}
    return a_cfg.diff(b_cfg)


def _substrate_note(a: Any, b: Any) -> str | None:
    a_idx = getattr(a, "unit_indices", None)
    b_idx = getattr(b, "unit_indices", None)
    if a_idx is not None and b_idx is not None and a_idx != b_idx:
        return f"substrates differ ({a_idx} vs {b_idx}); deltas keyed by mechanism"
    return None


def _diff_common(a: Any, b: Any) -> dict[str, Any]:
    """Return the differences that every type of result has."""
    delta = float(_phi_of(b)) - float(_phi_of(a))
    return {
        "delta_phi": delta,
        "mip_changed": _mip_changed(a, b),
        "config_diff": _config_diff(a, b),
        "substrate_note": _substrate_note(a, b),
    }
