"""The differentiation of the structures that a set of stimuli triggers."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

from ._overlap import FEW_ROWS
from ._overlap import PooledStructures
from .perception import Perception

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator

    import pandas as pd

    from ._overlap import ValueBlock


def _optional(values) -> tuple[int, ...]:
    """Encode an optional sequence of integers as a sortable tuple.

    ``None`` and the empty sequence stay distinct, and every encoding
    compares with every other, so keys built from them can be sorted.
    """
    return (0,) if values is None else (1, *(int(value) for value in values))


def _specified_state(side):
    """The state a cause or effect specifies over its purview, or ``None``."""
    specification = getattr(side, "specified_state", None) if side is not None else None
    return getattr(specification, "state", None) if specification is not None else None


def _structural_key(distinction) -> tuple:
    """The exactly compared part of a distinction's identity.

    The mechanism, its state, the cause and effect purviews, and the states
    the cause and effect specify over them. Repertoires are not part of it.
    """
    return (
        tuple(int(unit) for unit in distinction.mechanism),
        _optional(distinction.mechanism_state),
        _optional(distinction.cause_purview),
        _optional(_specified_state(distinction.cause)),
        _optional(distinction.effect_purview),
        _optional(_specified_state(distinction.effect)),
    )


def _cluster_maxima(values: Iterable[float]) -> list[float]:
    """Group values that are equal within tolerance; return each group's maximum.

    Two values share a group when a chain of values joins them in which
    neighbours are equal up to ``config.numerics.precision``. That relation is
    transitive, unlike equality within tolerance itself, so the grouping does
    not depend on the order of the values. The maxima are increasing.
    """
    ordered = sorted(values)
    maxima = [ordered[0]]
    for value in ordered[1:]:
        if numerics.eq(maxima[-1], value):
            maxima[-1] = value
        else:
            maxima.append(value)
    return maxima


class _DistinctionIdentity:
    """Decide which distinctions of a set of structures are the same component.

    Two distinctions are the same component when they agree in mechanism,
    mechanism state, cause and effect purviews and specified cause and effect
    states, and their φ_d values fall in one tolerance group (see
    :func:`_cluster_maxima`). Their repertoires are not compared.
    """

    def __init__(self, distinctions: Iterable):
        values: dict[tuple, list[float]] = {}
        for distinction in distinctions:
            values.setdefault(_structural_key(distinction), []).append(
                float(distinction.phi)
            )
        self._maxima = {key: _cluster_maxima(phis) for key, phis in values.items()}

    def key(self, distinction) -> tuple:
        """The canonical key of a distinction: equal keys, same component."""
        structural = _structural_key(distinction)
        # Each group is the interval between consecutive maxima, so the group
        # of a value is the first one whose maximum is not below it.
        rank = bisect_left(self._maxima[structural], float(distinction.phi))
        return (structural, rank)

    def phi(self, key: tuple) -> float:
        """The φ_d of a component: the largest among its instances."""
        structural, rank = key
        return self._maxima[structural][rank]


@dataclass(frozen=True, repr=False)
class Differentiation(Displayable, ToPandasMixin, Serializable):
    """How rich and diverse the structures triggered by a set of stimuli are.

    The distinctions and relations of the given perceptions are pooled, and each
    unique one is counted once (Mayner, Juel & Tononi 2024, Eq. 15), so the order
    of the stimuli and their repetitions do not matter. :attr:`differentiation` D
    is the sum of their φ, and :attr:`perceptual_differentiation` D_p the sum of
    the largest perception value that each one has.

    Parameters
    ----------
    perceptions : tuple of Perception
        The perceptions that the stimuli trigger, such as values of
        :meth:`.PerceptualSystem.perceptions`.

    Notes
    -----
    The paper counts "every unique component" but does not say when a component
    of one structure is the same as a component of another. The rule used here:

    - Two distinctions are the same when their mechanisms, purviews and specified
      states are the same and their φ_d are equal up to
      ``config.numerics.precision``. Their repertoires are not compared, because
      no quantity here depends on them.
    - Two relations are the same when they bind the same distinctions.
    """

    perceptions: tuple[Perception, ...]

    @cached_property
    def _pooled(self) -> PooledStructures | None:
        """The components of the structures, for the closed forms.

        ``None`` if a structure may lack some of the relations among its
        distinctions, so that its relations have to be listed.
        """
        if not all(
            isinstance(perception, Perception) and perception._has_every_relation
            for perception in self.perceptions
        ):
            return None
        # Rounding errors then don't depend on the order of the perceptions.
        ordered = sorted(self.perceptions, key=lambda perception: perception.stimulus)
        return PooledStructures(ordered, self._identity.key)

    @cached_property
    def _identity(self) -> _DistinctionIdentity:
        """The component identity of every distinction in the structures."""
        return _DistinctionIdentity(
            distinction
            for perception in self.perceptions
            for distinction in perception.ces.distinctions
        )

    @cached_property
    def _components(self) -> dict[Any, list]:
        """Map each unique component to ``[instance, φ, maximum perception,
        perception by structure]``.

        Distinctions are keyed by a serial number of their canonical key and
        relations by the set of their relata's serial numbers. The instance
        kept is the first one met. The last entry maps the position of each
        structure that holds the component to its perception value there.
        """
        identity = self._identity
        serials: dict[tuple, int] = {}
        components: dict[Any, list] = {}

        def record(key, component, phi: float, value: float, position: int) -> None:
            entry = components.get(key)
            if entry is None:
                components[key] = [component, phi, value, {position: value}]
                return
            # Exact maxima: instances of one component differ at most within
            # tolerance in φ, and the largest value is the one reported.
            entry[1] = max(entry[1], phi)
            entry[2] = max(entry[2], value)
            entry[3][position] = max(entry[3].get(position, value), value)

        for position, perception in enumerate(self.perceptions):
            # A structure holds one distinction per mechanism.
            by_mechanism: dict[tuple, int] = {}
            for distinction in perception.ces.distinctions:
                key = identity.key(distinction)
                serial = serials.setdefault(key, len(serials))
                by_mechanism[tuple(distinction.mechanism)] = serial
                record(
                    serial,
                    distinction,
                    identity.phi(key),
                    perception.distinction_perception(distinction),
                    position,
                )
            for relation in perception._relations:
                key = frozenset(
                    by_mechanism[tuple(relatum.mechanism)] for relatum in relation
                )
                record(
                    key,
                    relation,
                    float(relation.phi),
                    perception.relation_perception(relation),
                    position,
                )
        return components

    @cached_property
    def projection(self) -> dict:
        """The largest perception value of each unique distinction and relation.

        The keys are the distinctions and relations themselves. One that occurs in
        several structures appears once.
        """
        return {entry[0]: entry[2] for entry in self._components.values()}

    @cached_property
    def differentiation(self) -> float:
        """D, the sum of φ over the unique distinctions and relations.

        This is Eq. 16 of Mayner, Juel & Tononi (2024). It is ``inf`` if it exceeds
        the floating-point range.

        Notes
        -----
        With ``relation_computation="ANALYTICAL"``, the default, no relation is
        enumerated. φ_r is a sum over the purview units that the distinctions share,
        in which each unit contributes the smallest φ_d per purview unit among them.
        For each unit, the distinctions are taken in decreasing order of that ratio,
        and each is the smallest in a number of relations that can be counted. The
        counts are kept for each combination of structures that occurs, of which there
        are at most 2ᴷ for K structures.
        """
        if self._pooled is not None:
            return self._pooled.differentiation()
        return math.fsum(entry[1] for entry in self._components.values())

    @cached_property
    def perceptual_differentiation(self) -> float:
        """D_p, the largest perception values summed over distinctions and relations.

        Each unique distinction and relation contributes the largest perception value
        it has for any of the stimuli (Mayner, Juel & Tononi 2024, Eq. 19). D_p is at
        most D.

        Raises
        ------
        WorkLimitExceeded
            If the structures have more than about a billion relations in common and
            :attr:`perceptual_differentiation_bounds` are not equal.

        Notes
        -----
        With ``relation_computation="ANALYTICAL"``, the default, D_p is the sum of the
        perceptual richness of the structures, less what is counted more than once.
        Only the relations that two or more structures have in common are enumerated
        for that. Structures without a common distinction, or with the same distinctions
        and triggering coefficients, cost almost nothing. Otherwise the number of common
        relations can double with each distinction that the structures share. If there
        are many, the bounds are computed first, and no relation is enumerated if they
        are equal.
        """
        pooled = self._pooled
        if pooled is None:
            return math.fsum(entry[2] for entry in self._components.values())
        if pooled.n_rows > FEW_ROWS:
            lower, upper = self.perceptual_differentiation_bounds
            if numerics.eq(lower, upper):
                return lower
        return math.fsum(pooled.richness) - pooled.excess()

    @cached_property
    def perceptual_differentiation_bounds(self) -> tuple[float, float]:
        """Lower and upper bounds on D_p that need no enumeration of relations.

        Returns
        -------
        tuple[float, float]
            The lower and the upper bound. They are equal, up to rounding, when no
            two structures share a distinction, and when, among the structures that
            share a set of relations, one has the largest triggering coefficient for
            every distinction involved. If the relations were computed with
            ``relation_computation="CONCRETE"``, both are D_p itself.

        Notes
        -----
        The relations that several structures share are grouped by the set of
        structures that share them. For each group, the sum of the largest perception
        values is at least the largest of the structures' own sums. It is at most the
        sum obtained by giving each distinction its largest triggering coefficient
        among the structures. Both have closed forms.

        The bounds hold up to ``config.numerics.precision``. If the number of
        relations exceeds the floating-point range, they are the largest richness and
        the total richness of the structures.
        """
        pooled = self._pooled
        if pooled is None:
            value = self.perceptual_differentiation
            return value, value
        if not pooled.richness:
            return 0.0, 0.0
        total = math.fsum(pooled.richness)
        least, most = max(pooled.richness), total
        excess_lower, excess_upper = pooled.excess_bounds()
        if not (math.isfinite(excess_lower) and math.isfinite(excess_upper)):
            return least, most
        lower = min(max(total - excess_upper, least), most)
        upper = max(min(total - excess_lower, most), lower)
        return lower, upper

    def _value_blocks(
        self,
    ) -> tuple[list[int], tuple[float, ...], Iterator[ValueBlock]]:
        """The structures, their richness, and the shared components' values.

        Returns
        -------
        tuple
            The structure of each perception, as an index into the other two
            entries; the perceptual richness of each structure; and an iterator
            over blocks ``(columns, values, multiplicity)`` that together list
            every component held by two or more structures: ``values[r, c]`` is
            the perception value of component ``r`` in the structure
            ``columns[c]`` (or ``columns[r, c]``), and each row counts
            ``multiplicity`` times.
        """
        pooled = self._pooled
        if pooled is not None:
            structures = [pooled.column[id(p)] for p in self.perceptions]
            return structures, pooled.richness, pooled.blocks()
        richness = [[] for _ in self.perceptions]
        rows: dict[int, list[dict[int, float]]] = {}
        for entry in self._components.values():
            values = entry[3]
            for position, value in values.items():
                richness[position].append(value)
            if len(values) > 1:
                rows.setdefault(len(values), []).append(values)
        blocks = (
            (
                np.array([list(values) for values in group]),
                np.array([list(values.values()) for values in group]),
                1,
            )
            for group in rows.values()
        )
        return (
            list(range(len(self.perceptions))),
            tuple(math.fsum(values) for values in richness),
            blocks,
        )

    def _to_pandas(self, *, by: str = "structure") -> pd.DataFrame:
        """Export per-structure or per-component differentiation data."""
        if by == "structure":
            columns = ["index", "stimulus", "n_distinctions", "richness"]
            rows = []
            for idx, p in enumerate(self.perceptions):
                rows.append(
                    {
                        "index": idx,
                        "stimulus": getattr(p, "stimulus", None),
                        "n_distinctions": len(p.ces.distinctions),
                        "richness": float(p.richness)
                        if hasattr(p, "richness")
                        else math.nan,
                    }
                )
            return records_to_frame(rows, columns=columns)
        if by == "component":
            columns = ["kind", "phi", "max_perception", "n_structures"]
            rows = []
            for key, entry in self._components.items():
                rows.append(
                    {
                        "kind": "distinction" if isinstance(key, int) else "relation",
                        "phi": float(entry[1]),
                        "max_perception": float(entry[2]),
                        "n_structures": len(entry[3]),
                    }
                )
            return records_to_frame(rows, columns=columns)
        raise ValueError(f"unknown by {by!r}; expected 'structure' or 'component'")

    def to_pandas(self, *, by: str = "structure") -> pd.DataFrame:
        """Return a table of the structures, or of their distinctions and relations.

        Parameters
        ----------
        by : {"structure", "component"}, optional
            ``"structure"``, the default, gives one row per perception.
            ``"component"`` gives one row per unique distinction and relation, which
            enumerates the relations.

        Returns
        -------
        pandas.DataFrame
        """
        return self._to_pandas(by=by)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        n = len(self.perceptions)
        differentiation = self.differentiation
        lower, upper = self.perceptual_differentiation_bounds
        if numerics.eq(lower, upper):
            perceptual = Row("Perceptual D_p", lower)
            dp_str = format_value(lower)
        else:
            dp_str = f"[{format_value(lower)}, {format_value(upper)}]"
            perceptual = Row("Perceptual D_p bounds", dp_str)
        rows = (
            Row("Structures", n),
            Row("Differentiation D", differentiation),
            perceptual,
        )
        compact = (
            f"Differentiation({n} structures, D={format_value(differentiation)}, "
            f"D_p={dp_str})"
        )
        return Description(
            title="Differentiation",
            sections=(Section(rows=rows),),
            compact=compact,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the differentiation with :func:`pyphi.visualize.plot_differentiation`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`pyphi.visualize.plot_differentiation`.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        from pyphi.visualize import plot_differentiation

        return plot_differentiation(self, **kwargs)
