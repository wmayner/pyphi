# models/diff.py
"""Comparisons of two results, returned by ``a.diff(b)``.

A :class:`ResultDiff` reports the change in φ, whether the minimum partition
changed, the distinctions, relations, or causal links that were gained, lost, or
changed (each a :class:`Change`), and the settings that differ. To see what
determined a single result, use ``result.explain()``.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from pyphi import numerics
from pyphi.data_structures import FrozenMap
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import Table
from pyphi.display import capped_table
from pyphi.display import tone_of
from pyphi.display.numbers import format_count
from pyphi.display.numbers import format_value
from pyphi.models.pandas import records_to_frame
from pyphi.provenance import _use_recorded_precision

from . import cmp
from . import fmt

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels

# The cards name the kinds of changes in words. Those of single items follow the
# pattern of ``distinction_lost``; these are the totals.
_TOTALS = {
    "big_phi": "Φ",
    "relation_sum_phi": "Σφ_r",
    "relation_count": "number of relations",
    "relation_degree": "relations of degree",
}


@dataclass(frozen=True)
class Change:
    """One item that differs between two results.

    Attributes
    ----------
    kind : str
        What changed. For distinctions, relations, and causal links:
        ``"distinction_gained"``, ``"distinction_lost"``,
        ``"distinction_changed"``, and the same with ``relation`` or ``link`` in
        place of ``distinction``. For the cause or effect of a mechanism:
        ``"purview_changed"``,
        ``"specified_state_changed"`` (another state of the same purview), or
        ``"repertoire_changed"`` (other probabilities of the same purview and
        state). For a system: ``"specified_state_changed"``. For totals:
        ``"big_phi"`` (Φ), ``"relation_count"`` (the number of relations),
        ``"relation_sum_phi"`` (the sum of their φ_r), or ``"relation_degree"``
        (the number and summed φ_r of the relations of one degree).
    key : Any
        Which item changed: the mechanism of a distinction; the mechanisms of a
        relation; the direction, mechanism, and purview of a causal link; a
        degree; or ``"CAUSE"`` or ``"EFFECT"`` for a purview, specified state,
        or repertoire. ``None`` for the other totals of relations.
    a_value : Any
        Its value in the first result: usually φ or α, a purview, or a state.
        ``None`` if the first result does not have it, and for a repertoire.
    b_value : Any
        Its value in the second result, or ``None`` if the second does not have
        it, and for a repertoire.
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
    analyses, cause-effect structures, or distinctions. All differences are the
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
        a system analysis or cause-effect structure; Φ for one under IIT 3.0; φ
        for a distinction, cause, or effect; 𝒜 or α in actual causation; and the
        sum of α for an account. :attr:`delta_phi_symbol` identifies which
        quantity is reported.
    mip_changed : bool
        Whether the minimum partition changed. It is false if both results are
        reducible, or if the minimum partition of ``b`` is among the ties recorded
        in ``a``, because either could have been chosen there. It is always false for
        an account.
    binding_direction_changed : bool or None
        Whether the direction with the smaller φ changed. ``None`` where this was
        not compared.
    changes : tuple[Change, ...]
        The items that were gained, lost, or changed.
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
    unit_labels : UnitLabels or None
        The labels of the units of both results, for display. ``None`` if a unit has
        another label in the second one, and then units are shown by index.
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
    unit_labels: Any = field(default=None, compare=False)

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
            table = capped_table(
                ("Change", "Item", "a", "b"),
                self.changes,
                self._cells,
                total=len(self.changes),
                cell_tones=lambda change: (change.tone, None, None, None),
            )
            sections.append(Section(label="Changes", body=(table,)))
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

    def _cells(self, change: Change) -> tuple[Any, ...]:
        """Return a change as a row of the card: what, which item, before, and after."""

        def cell(value):
            if value is None:
                return ""
            if change.kind == "relation_count":
                return format_count(value)
            if change.kind == "relation_degree":
                number, sum_phi = value
                return f"{format_count(number)} (Σφ_r = {format_value(sum_phi)})"
            if change.kind == "purview_changed":
                return _purview_label(value, self.unit_labels)
            return value

        what = _TOTALS.get(change.kind) or change.kind.replace("_", " ")
        item = self._item_label(change)
        return (what, item, cell(change.a_value), cell(change.b_value))

    def _item_label(self, change: Change) -> str:
        """Return which item changed, such as ``"AB"`` or ``"effect of A: BC"``."""
        key, labels = change.key, self.unit_labels
        if change.kind.startswith("distinction"):
            return fmt.fmt_units(key, labels)
        if change.kind in ("relation_gained", "relation_lost", "relation_changed"):
            return fmt.fmt_groups(key, labels)
        if change.kind.startswith("link"):
            direction, mechanism, purview = key
            return (
                f"{direction.lower()} of {fmt.fmt_units(mechanism, labels)}: "
                f"{_purview_label(purview, labels)}"
            )
        return "" if key is None or change.kind == "big_phi" else str(key).lower()

    def to_pandas(self):
        """Return the differences as a table with one row each.

        Returns
        -------
        pandas.DataFrame
            The columns are ``category``, ``key``, ``a``, and ``b``. The first
            rows give ``delta_big_phi`` (if computed), ``delta_phi``, and
            ``mip_changed`` in column ``b``. The others give each change, with
            its ``kind`` as the category, and each setting that differs, with
            the category ``config``.
        """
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


def _mip_changed(a: Any, b: Any) -> bool:
    """Return whether the minimum partition of ``b`` could not have been that of ``a``.

    It could if it cuts the same connections as one of the partitions that tie
    in ``a``. Between two reducible results it never counts as changed: either
    partition only shows that φ is 0.
    """
    if not a and not b:
        return False
    a_part = getattr(a, "partition", None)
    b_part = getattr(b, "partition", None)
    if a_part is None or b_part is None:
        return a_part is not b_part
    ties = {t.partition.lex_key() for t in a.ties if t.partition is not None}
    return b_part.lex_key() not in ties


def _config_diff(a: Any, b: Any) -> dict[str, tuple[Any, Any]]:
    a_cfg = getattr(a, "config", None)
    b_cfg = getattr(b, "config", None)
    if a_cfg is None or b_cfg is None:
        return {}
    return a_cfg.diff(b_cfg)


def _substrate_note(a: Any, b: Any) -> str | None:
    a_idx = getattr(a, "unit_indices", None)
    b_idx = getattr(b, "unit_indices", None)
    if a_idx is None or b_idx is None or a_idx == b_idx:
        return None
    a_units = fmt.fmt_units(a_idx, getattr(a, "unit_labels", None))
    b_units = fmt.fmt_units(b_idx, getattr(b, "unit_labels", None))
    return f"Different units: {a_units} and {b_units}."


def _purview_label(purview: Any, unit_labels: Any) -> str:
    """Return a purview as text, or several purviews that tie."""
    several = bool(purview) and isinstance(purview[0], tuple)
    purviews = purview if several else (purview or (),)
    return " or ".join(fmt.fmt_units(units, unit_labels) for units in purviews)


def _difference(a: Any, b: Any) -> float:
    """Return ``b - a``, or 0 if the two are equal up to rounding error."""
    a, b = float(a), float(b)
    return 0.0 if numerics.eq(a, b) else b - a


def _combined_labels(found: Iterable[UnitLabels | None]) -> UnitLabels | None:
    """Return the labels of all the units that several results are about.

    ``None`` if a result has no labels, or if the results label a unit differently.
    """
    distinct = set(found)
    if len(distinct) == 1:
        return distinct.pop()
    names: dict[int, str] = {}
    for labels in distinct:
        if labels is None:
            return None
        for unit, label in zip(labels.unit_indices, labels, strict=True):
            if names.setdefault(unit, label) != label:
                return None
    # ``pyphi.labels`` imports this package.
    from pyphi.labels import UnitLabels

    units = sorted(names)
    try:
        return UnitLabels([names[unit] for unit in units], units)
    except ValueError:  # Two units have the same label.
        return None


def _diff_common(a: Any, b: Any) -> dict[str, Any]:
    """Return the fields of a :class:`ResultDiff` that every type of result has."""
    with _use_recorded_precision(a, b):
        return {
            "unit_labels": _combined_labels(
                getattr(result, "unit_labels", None) for result in (a, b)
            ),
            "delta_phi": _difference(_phi_of(a), _phi_of(b)),
            "mip_changed": _mip_changed(a, b),
            "config_diff": _config_diff(a, b),
            "substrate_note": _substrate_note(a, b),
        }


def _state_changes(a: Any, b: Any) -> tuple[Change, ...]:
    """Return the change between two specified states of the same purview, if any."""
    if a is None or b is None or a.purview != b.purview or a.state == b.state:
        return ()
    return (
        Change(
            "specified_state_changed",
            str(a.direction),
            a.state,
            b.state,
            tone_of(a.direction),
        ),
    )


def _system_state_changes(a: Any, b: Any) -> tuple[Change, ...]:
    """Return the changes in the cause and effect states of two system analyses."""
    mine, theirs = getattr(a, "system_state", None), getattr(b, "system_state", None)
    if mine is None or theirs is None:
        return ()
    return tuple(
        change
        for direction in Direction.both()
        for change in _state_changes(mine[direction], theirs[direction])
    )


def _purview_changes(a: Any, b: Any) -> tuple[Change, ...]:
    """Return what differs between two causes, or two effects, of a mechanism.

    This is the purview, its specified state, or its repertoire: only the first
    that differs, because the others depend on it.
    """
    key, tone = str(a.direction), tone_of(a.direction)
    if a.purview != b.purview:
        return (Change("purview_changed", key, a.purview, b.purview, tone),)
    if states := _state_changes(a.specified_state, b.specified_state):
        return states
    if a.repertoire is None or b.repertoire is None:
        # Not computed, because φ was known to be 0 without it.
        return ()
    if cmp.same_array(a.repertoire, b.repertoire):
        return ()
    return (Change("repertoire_changed", key, tone=tone),)


def _item_changes(
    item: str,
    a: Iterable[Any],
    b: Iterable[Any],
    key: Callable[[Any], Any],
    differ: Callable[[Any, Any], Any] = lambda x, y: False,  # noqa: ARG005
) -> list[Change]:
    """Return which items of two results were lost, gained, or changed.

    ``item`` is ``"distinction"``, ``"relation"``, or ``"link"``, and ``key``
    returns what identifies one. An item that both results have is changed if
    its φ or α differs, or if ``differ`` returns a truthy value. The items of
    ``a`` come first, in their order.
    """
    mine, theirs = ({key(x): x for x in items} for items in (a, b))
    changes = []
    for which in mine | theirs:
        x, y = mine.get(which), theirs.get(which)
        if x is None:
            changes.append(Change(f"{item}_gained", which, b_value=_phi_of(y)))
        elif y is None:
            changes.append(Change(f"{item}_lost", which, a_value=_phi_of(x)))
        elif not numerics.eq(float(_phi_of(x)), float(_phi_of(y))) or differ(x, y):
            changes.append(Change(f"{item}_changed", which, _phi_of(x), _phi_of(y)))
    return changes


def _distinction_changes(a: Any, b: Any) -> list[Change]:
    """Return the distinctions of ``a`` and ``b`` that were lost, gained, or changed."""
    return _item_changes(
        "distinction",
        a,
        b,
        key=lambda distinction: distinction.mechanism,
        differ=lambda x, y: (
            _purview_changes(x.cause, y.cause) or _purview_changes(x.effect, y.effect)
        ),
    )


def _relation_changes(a: Any, b: Any) -> list[Change]:
    """Return the relations of ``a`` and ``b`` that were lost, gained, or changed."""

    def mechanisms(relation):
        return tuple(sorted(relation.mechanisms))

    return _item_changes(
        "relation",
        # The relations of a structure are a set, which has no order.
        *(sorted(group, key=lambda r: (len(r), mechanisms(r))) for group in (a, b)),
        key=mechanisms,
        differ=lambda x, y: x.purview != y.purview,
    )
