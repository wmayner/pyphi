"""The differentiation of the structures that a set of stimuli triggers."""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import combinatorics
from pyphi import numerics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

from ._overlap import SharedComponents
from ._overlap import accumulate_union_relation_sum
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


def _has_specified_states(distinction) -> bool:
    """Whether both sides of a distinction specify a purview state."""
    return (
        _specified_state(distinction.cause) is not None
        and _specified_state(distinction.effect) is not None
    )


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
    def _shared(self) -> SharedComponents | None:
        """The components two or more structures hold, when the structures
        allow the closed forms; ``None`` when a structure's relations have
        to be enumerated."""
        if not all(
            isinstance(perception, Perception) and perception._has_every_relation
            for perception in self.perceptions
        ):
            return None
        # One entry per structure, in the order of the stimuli.
        unique = {id(perception): perception for perception in self.perceptions}
        ordered = sorted(unique.values(), key=lambda perception: perception.stimulus)
        return SharedComponents(ordered, self._identity.key)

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

        This is Eq. 16 of Mayner, Juel & Tononi (2024). It enumerates every relation;
        :attr:`analytical_differentiation` gives the same value without doing so.
        """
        return math.fsum(entry[1] for entry in self._components.values())

    @cached_property
    def perceptual_differentiation(self) -> float:
        """D_p, the largest perception values summed over distinctions and relations.

        Each unique distinction and relation contributes the largest perception value
        it has for any of the stimuli (Mayner, Juel & Tononi 2024, Eq. 19). D_p is at
        most D.

        Notes
        -----
        With ``relation_computation="ANALYTICAL"``, the default, D_p is the sum of the
        perceptual richness of the structures, less what is counted more than once.
        Only the relations that two or more structures have in common are enumerated
        for that, so structures without a common distinction cost almost nothing. The
        number of common relations can double with each distinction that the
        structures share. :attr:`perceptual_differentiation_bounds` avoids that cost.
        """
        shared = self._shared
        if shared is None:
            return math.fsum(entry[2] for entry in self._components.values())
        return math.fsum(shared.richness) - shared.excess()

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
        shared = self._shared
        if shared is None:
            value = self.perceptual_differentiation
            return value, value
        if not shared.richness:
            return 0.0, 0.0
        total = math.fsum(shared.richness)
        least, most = max(shared.richness), total
        excess_lower, excess_upper = shared.excess_bounds()
        if not (math.isfinite(excess_lower) and math.isfinite(excess_upper)):
            return least, most
        lower = min(max(total - excess_upper, least), most)
        upper = max(min(total - excess_lower, most), lower)
        return lower, upper

    def _value_blocks(
        self,
    ) -> tuple[tuple[Perception, ...], tuple[float, ...], Iterator[ValueBlock]]:
        """The structures, their richness, and the shared components' values.

        Returns
        -------
        tuple
            The structures in the order the other two entries index them;
            the perceptual richness of each; and an iterator over blocks
            ``(columns, values, multiplicity)`` that together list every
            component held by two or more structures: ``values[r, c]`` is
            the perception value of component ``r`` in the structure
            ``columns[c]`` (or ``columns[r, c]``), and each row counts
            ``multiplicity`` times.
        """
        shared = self._shared
        if shared is not None:
            return shared.perceptions, shared.richness, shared.blocks()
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
            self.perceptions,
            tuple(math.fsum(values) for values in richness),
            blocks,
        )

    @cached_property
    def analytical_differentiation(self) -> float:
        """D, the sum of φ over distinctions and relations, without listing relations.

        This equals :attr:`differentiation` when the structures hold every relation
        among their distinctions, as they do by default, and is much faster when there
        are many.

        Returns
        -------
        float
            D, which is ``inf`` if it exceeds the floating-point range. Structures
            computed under IIT 3.0 have no relations, and D is then the sum over
            concepts alone.

        Raises
        ------
        ValueError
            If some distinctions specify purview states and others do not, as when
            structures from IIT 3.0 and IIT 4.0 are combined.

        Notes
        -----
        φ_r is a sum over the purview units that the distinctions share, in which
        each unit contributes the smallest φ_d per purview unit among them. For each
        unit, the distinctions are taken in decreasing order of that ratio, and each
        is the smallest in a number of relations that can be counted. The counts are
        exact integers. They are kept for each combination of structures that occurs,
        of which there are at most 2ᴷ for K unique structures.
        """
        if not self.perceptions:
            return 0.0

        identity = self._identity
        # One instance per component; among instances, one of largest φ_d.
        instances: dict[tuple, Any] = {}
        structures: set[frozenset] = set()
        for perception in self.perceptions:
            keys = []
            for distinction in perception.ces.distinctions:
                key = identity.key(distinction)
                keys.append(key)
                # The component's φ_d is the largest among its instances, so
                # an instance attaining it has exactly that value.
                # numerics: exact — picks the instance holding the maximum
                if key not in instances and float(distinction.phi) == identity.phi(key):
                    instances[key] = distinction
            # Duplicate structures do not change the union.
            structures.add(frozenset(keys))

        total = combinatorics.ScaledSum()
        # Distinction union term: Σφ_d over the unique distinctions.
        total.add([identity.phi(key) for key in instances])

        with_states = [_has_specified_states(d) for d in instances.values()]
        if not any(with_states):
            # No specified purview states, so no relations (IIT 3.0).
            return combinatorics.scaled_to_float(*total.result())
        if not all(with_states):
            raise ValueError(
                "analytical_differentiation needs a specified cause and effect "
                "state for every distinction (IIT 4.0) or for none (IIT 3.0), "
                "but these structures mix the two"
            )

        # Relation union term. The structures are numbered in a canonical
        # order so that the result does not depend on the order of the
        # perceptions.
        ordered = sorted(structures, key=sorted)
        masks: dict[tuple, int] = dict.fromkeys(instances, 0)
        for bit, structure in enumerate(ordered):
            for key in structure:
                masks[key] |= 1 << bit
        density = {}
        on_unit: dict[Any, list[tuple]] = {}
        self_relations = []
        for key in sorted(instances):
            distinction = instances[key]
            atoms = distinction.purview_union
            density[key] = identity.phi(key) / len(atoms)
            for atom in atoms:
                on_unit.setdefault(atom, []).append(key)
            # A self-relation's purview is what the cause and effect specify
            # in a common state.
            own = frozenset(distinction.cause.purview_units) & frozenset(
                distinction.effect.purview_units
            )
            self_relations.append(len(own) * density[key])
        total.add(self_relations)
        full = (1 << len(ordered)) - 1
        for members in on_unit.values():
            if len(members) > 1:
                accumulate_union_relation_sum(
                    total,
                    [density[key] for key in members],
                    [masks[key] for key in members],
                    full,
                )
        return combinatorics.scaled_to_float(*total.result())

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
        rows: list[Row] = [Row("Structures", n)]
        if n == 0:
            rows.extend([Row("Differentiation D", 0.0), Row("Perceptual D_p", 0.0)])
            compact = "Differentiation(0 structures, D=0, D_p=0)"
        elif self._shared is not None:
            # Closed-form path: never force relation materialization on repr.
            d_val = self.analytical_differentiation
            lo, hi = self.perceptual_differentiation_bounds
            rows.append(Row("Differentiation D", d_val))
            if numerics.eq(lo, hi):
                rows.append(Row("Perceptual D_p", lo))
                dp_str = format_value(lo)
            else:
                rows.append(
                    Row(
                        "Perceptual D_p bounds",
                        f"[{format_value(lo)}, {format_value(hi)}]",
                    )
                )
                dp_str = f"[{format_value(lo)}, {format_value(hi)}]"
            compact = (
                f"Differentiation({n} structures, D={format_value(d_val)}, D_p={dp_str})"
            )
        else:
            d_val = self.differentiation
            dp_val = self.perceptual_differentiation
            rows.extend(
                [
                    Row("Differentiation D", d_val),
                    Row("Perceptual D_p", dp_val),
                ]
            )
            compact = (
                f"Differentiation({n} structures, D={format_value(d_val)}, "
                f"D_p={format_value(dp_val)})"
            )
        return Description(
            title="Differentiation",
            sections=(Section(rows=tuple(rows)),),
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
