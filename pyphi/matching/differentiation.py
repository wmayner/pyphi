"""Differentiation across the structures triggered by a set of stimuli."""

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
    """The union of components across the structures triggered by a sequence.

    A view over ``Perception`` objects realizing the differentiation structure
    C_D (Eq. 15): the distinctions and relations of the structures are pooled,
    each unique component is counted once, and it carries the maximum
    perception it attains in any of the structures. Duplicate structures
    collapse in the union, so sequence order and repeats do not affect the
    result.

    Attributes
    ----------
    perceptions : tuple of Perception
        The perceptual structures triggered by the stimuli in the sequence.

    Notes
    -----
    The paper counts "every unique component" of the triggered structures
    without stating when two components of different structures are the same
    one. The rule used here:

    - Two distinctions are the same component when they have the same
      mechanism, mechanism state, cause purview, specified cause state,
      effect purview and specified effect state, and equal φ_d up to
      ``config.numerics.precision``. Their cause and effect repertoires are
      not compared.
    - Two relations are the same component when they relate the same
      distinctions in that sense.

    Distinctions that agree under this rule are interchangeable in everything
    Eqs. 15 to 19 use: they have the same φ_d, the same triggering coefficient
    (which depends only on the mechanism and its state), and the same
    relations with any other distinction (a relation is determined by its
    relata's purview units, specified states and φ_d). Comparing repertoires
    as well would count such a pair twice whenever the stimuli change a
    repertoire that does not set φ_d.

    Equality up to a tolerance is not transitive, so φ_d values are grouped
    by chaining: values join one group when consecutive values, in sorted
    order, are equal within tolerance. A component's φ is the largest among
    its instances, and its perception the largest perception among them, so
    perceptual differentiation never exceeds differentiation. Sums are
    correctly rounded (``math.fsum``). Together these make every quantity
    here independent of the order of the structures.

    When every structure holds a closed-form relation summary
    (``AnalyticalRelations``), perceptual differentiation is computed
    without enumerating the structures' relations: it is the sum of the
    structures' perceptual richness values less what the components held by
    two or more structures add beyond their largest perception value, and
    only the relations among distinctions that two or more structures share
    are enumerated. The structures are then taken in the order of their
    stimuli.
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
        """Mapping ``{component: maximum perception across structures}``.

        Each unique distinction or relation maps to the largest perception
        value it attains in any triggered structure containing it. A
        component found in several structures is represented by one of its
        instances; see the class notes for when two instances are the same
        component.
        """
        return {entry[0]: entry[2] for entry in self._components.values()}

    @cached_property
    def differentiation(self) -> float:
        """Differentiation D (Eq. 16): summed φ of the unique components."""
        return math.fsum(entry[1] for entry in self._components.values())

    @cached_property
    def perceptual_differentiation(self) -> float:
        """Perceptual differentiation D_p (Eq. 19): summed maximum perception.

        The sum over unique components of the maximum perception value each
        attains across the triggered structures.

        Notes
        -----
        Summing the perceptual richness P_i of every structure counts a
        component once for each structure that holds it, so

        .. math::

            D_p = \\sum_i P_i - \\sum_{c : |T(c)| \\geq 2} \\Bigl[
            \\sum_{i \\in T(c)} p_i(c) - \\max_{i \\in T(c)} p_i(c) \\Bigr]

        where T(c) are the structures that hold the component c and p_i(c)
        is its perception value in structure i. When every structure holds a
        closed-form relation summary this is how D_p is computed: the
        richness values need no enumeration (:attr:`Perception.richness`),
        and the bracket needs only the relations among distinctions that two
        or more structures share. Structures that share no distinction cost
        nothing beyond their richness values. Structures that share most of
        their distinctions cost about as much as enumerating their
        relations: the maximum of a relation's perception values over
        structures is not a linear function of its relata's triggering
        coefficients, and no closed form is known for its sum.
        :attr:`perceptual_differentiation_bounds` brackets D_p without that
        enumeration.

        With enumerated relation sets, every relation of every structure is
        visited.
        """
        shared = self._shared
        if shared is None:
            return math.fsum(entry[2] for entry in self._components.values())
        return math.fsum(shared.richness) - shared.excess()

    @cached_property
    def perceptual_differentiation_bounds(self) -> tuple[float, float]:
        """Lower and upper bounds on D_p (Eq. 19), with no relation enumerated.

        Returns
        -------
        tuple[float, float]
            ``(lower, upper)`` with ``lower ≤ D_p ≤ upper``. The two are
            equal up to rounding when the structures share no distinction,
            and when, among the structures that share a set of relations,
            one has the largest triggering coefficient for every
            distinction involved. With enumerated relation sets both are
            :attr:`perceptual_differentiation`.

        Notes
        -----
        Group the relations that two or more structures share by the set T
        of structures that hold them, purview unit by purview unit. The
        largest perception value of a relation r among T is φ_r times the
        largest, over the structures of T, of the mean triggering
        coefficient of its relata. Summed over a group, that is at least the
        largest of the structures' own sums, and at most the sum taken with
        each relatum's largest coefficient among T. Both are sums of a
        linear weight over subsets of distinctions, which have closed forms
        (:func:`pyphi.matching._overlap.relation_class_sums`). Shared
        distinctions and self-relations enter exactly.

        Instances of one component may differ in φ within
        ``config.numerics.precision``; the bounds take the relatum of
        smallest density from one ordering for all structures, so they hold
        up to that precision. If a count of subsets exceeds the
        floating-point range, the bounds fall back to the largest richness
        and the summed richness.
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
        """Differentiation D (Eq. 16) in closed form, without concrete relations.

        Equal to :attr:`differentiation` wherever that is computable, but reads
        only each structure's ``distinctions`` (never ``relations``), so it is
        the cheap path when the structures carry ``AnalyticalRelations``: it never
        enumerates a relation, where the concrete properties would first materialize
        the relation sets. D splits into the distinction-union term Σφ_d plus
        the relation-union term, the summed φ_r of the sets of distinctions
        that share a purview unit and all lie in one structure.

        Returns
        -------
        float
            The differentiation D, ``0.0`` when there are no perceptions.
            Structures whose distinctions specify no purview states (IIT 3.0
            concepts) have no relations, and D is then the distinction term
            alone. ``inf`` when D exceeds the floating-point range.

        Raises
        ------
        ValueError
            If some distinctions specify purview states and others do not.
            The closed form needs a specified cause and effect state for
            every distinction (IIT 4.0) or for none (IIT 3.0).

        Notes
        -----
        A relation's φ_r is the number of purview units its relata share
        times the smallest density among them (φ_d per purview unit), so the
        relation term is summed unit by unit. Give each distinction a
        presence mask with one bit per unique structure; a set of
        distinctions lies in one structure when the intersection of the
        masks is not empty. For each purview unit the distinctions on it are
        taken from the largest density down, with a table that counts the
        subsets already formed by the intersection of their masks
        (:func:`pyphi.matching._overlap.accumulate_union_relation_sum`).
        Each distinction is then the smallest-density member of a counted
        number of relations. Every term is non-negative and the counts are
        exact integers, so the result is the correctly rounded sum whatever
        the number of structures and however much they share. The table
        holds the mask intersections that occur, of which there are at most
        ``2**K`` for ``K`` unique structures.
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
        """Return a DataFrame summarizing this differentiation.

        Parameters
        ----------
        by : {"structure", "component"}, optional
            ``"structure"`` (default) returns one row per perception structure
            without forcing concrete relation enumeration. ``"component"``
            returns one row per unique distinction or relation in the pooled
            union.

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
        """Plot this differentiation with :func:`pyphi.visualize.plot_differentiation`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_differentiation`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_differentiation`.
        """
        from pyphi.visualize import plot_differentiation

        return plot_differentiation(self, **kwargs)
