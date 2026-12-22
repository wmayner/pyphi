"""Perception: the portion of a cause-effect structure triggered by a stimulus."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyphi import combinatorics
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display.numbers import format_value
from pyphi.display.tables import capped_table
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.serializable import Serializable

from .triggering import triggering_coefficient

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.ces import PhiFold
    from pyphi.relations import ConcreteRelations

    from .triggered_tpm import TriggeredTPM


@dataclass(frozen=True, repr=False)
class Perception(Displayable, ToPandasMixin, Serializable):
    """The triggering coefficients and perception values for one stimulus.

    A view over a cause-effect structure that computes how much of the
    structure's cause-effect power was triggered by ``stimulus``, without
    modifying the structure. ``ces`` must be the structure triggered by
    ``stimulus``: its system state must be a state the stimulus triggers
    (one of ``triggered_tpm.argmax_states(stimulus)``, which holds several
    states when the most probable ones are tied), which ``__post_init__``
    checks against ``triggered_tpm``.

    Attributes
    ----------
    ces : CauseEffectStructure
        The Φ-structure unfolded from the triggered system state. An analytical
        relation summary is materialized on first use of any per-relation quantity.
    triggered_tpm : TriggeredTPM
        The fixed-lag response distribution supplying triggering coefficients.
    stimulus : tuple of int
        The sensory-interface state that triggered ``ces``.
    """

    ces: CauseEffectStructure
    triggered_tpm: TriggeredTPM
    stimulus: tuple[int, ...]

    def __post_init__(self) -> None:
        sia = self.ces.sia
        if tuple(sia.unit_indices) != tuple(self.triggered_tpm.system_indices):
            raise ValueError(
                "ces system nodes do not match the triggered TPM system units"
            )
        triggered = self.triggered_tpm.argmax_states(self.stimulus)
        if tuple(sia.current_state) not in triggered:
            expected = ", ".join(str(tuple(state)) for state in triggered)
            raise ValueError(
                f"ces system state {tuple(sia.current_state)} is not the state "
                f"triggered by stimulus {self.stimulus} ({expected})"
            )

    @cached_property
    def triggering_coefficients(self) -> dict:
        """Mapping ``{mechanism: TriggeringCoefficient}``, one per distinction.

        Keyed by each distinction's mechanism, evaluated at that distinction's
        mechanism state for this stimulus.
        """
        return {
            d.mechanism: triggering_coefficient(
                self.triggered_tpm, d.mechanism, d.mechanism_state, self.stimulus
            )
            for d in self.ces.distinctions
        }

    @cached_property
    def _relations(self) -> ConcreteRelations:
        """The enumerable relation set of ``ces``.

        Per-relation perception values (Eqs. 9-13, 19) require individual
        relations; an analytical relation summary is materialized here on
        first use, at the same cost as computing the structure with the
        concrete backend.
        """
        from pyphi.relations import AnalyticalRelations

        relations = self.ces.relations
        if isinstance(relations, AnalyticalRelations):
            return relations.materialize()
        # Declared as the base ``Relations``; an analytical set is materialized above.
        return relations  # pyright: ignore[reportReturnType]

    def distinction_perception(self, distinction) -> float:
        """Perception value of a distinction, t(x, m) · φ_d (Eq. 8)."""
        t = self.triggering_coefficients[distinction.mechanism].value
        return t * float(distinction.phi)

    def relation_perception(self, relation) -> float:
        """Perception value of a relation, t(x, r(d)) · φ_r (Eqs. 9-10).

        The relation's triggering coefficient t(x, r(d)) is the unweighted mean
        of the triggering coefficients of the distinctions it binds (Eq. 9), so
        the perception value is the full relation φ_r times that mean (Eq. 10).
        """
        tc = self.triggering_coefficients
        mean_t = math.fsum(tc[rel.mechanism].value for rel in relation) / len(relation)
        return float(relation.phi) * mean_t

    def fold_perception(self, fold: PhiFold) -> float:
        """Perception value of a single distinction's Φ-fold (Eq. 11).

        For the Φ-fold of a mechanism m — the distinction and every relation
        involving it — returns the seed's triggering coefficient t(x, m)
        times the fold's contribution to Φ (Eq. 3): the distinction's φ plus
        each incident relation's φ divided by its degree. ``fold`` must
        contain exactly one distinction (its seed).
        """
        (seed,) = fold.distinctions
        t = self.triggering_coefficients[seed.mechanism].value
        return t * fold.big_phi_contribution

    @cached_property
    def _has_every_relation(self) -> bool:
        """Whether ``ces`` holds every relation among its distinctions.

        True for a closed-form relation summary over the structure's own
        distinctions, which stands for all of them. An enumerated relation
        set may have been filtered by degree or φ_r, and a Φ-fold's summary
        covers only the relations incident on its seeds, so neither
        qualifies.
        """
        from pyphi.relations import AnalyticalRelations

        return type(self.ces.relations) is AnalyticalRelations

    @cached_property
    def _instances(self) -> tuple[DistinctionInstance, ...]:
        """The quantities of each distinction that perception values use."""
        from pyphi.relations import AnalyticalRelations

        relations = self.ces.relations
        distinctions = self.ces.distinctions
        if self._has_every_relation and isinstance(relations, AnalyticalRelations):
            # The distinctions the summary was built over.
            distinctions = relations.distinctions
        return tuple(
            DistinctionInstance(
                distinction=distinction,
                triggering=self.triggering_coefficients[distinction.mechanism].value,
                phi=float(distinction.phi),
                atoms=frozenset(distinction.purview_union),
                self_overlap=len(
                    frozenset(distinction.cause.purview_units)
                    & frozenset(distinction.effect.purview_units)
                ),
            )
            for distinction in distinctions
        )

    @cached_property
    def richness(self) -> float:
        """Total perceptual richness P(x, y), summed over the structure (Eq. 13).

        The sum of the perception values of every distinction and relation in
        ``ces``: the quantity of intrinsic meaning the stimulus triggered.

        Notes
        -----
        When ``ces`` holds a closed-form relation summary, no relation is
        enumerated. Write q_d for the density of a distinction d (φ_d divided
        by the number of units in the union of its purviews) and Z(n) for the
        distinctions whose purviews contain the state-tagged unit n. A set of
        two or more distinctions is a relation when some Z(n) contains it,
        with φ_r equal to the number of such units times the smallest density
        in the set [1]_, so the relation term of Eq. 13 is, for each n, the
        sum over the subsets S of Z(n) of ``min q(S) · mean t(S)``. Ranking
        the densities of Z(n) as v₁ ≤ … ≤ v_m, with a = m − i distinctions
        ranked above position i and T_i the sum of their triggering
        coefficients, the subsets whose minimum is at position i contribute

        .. math::

            v_i \\left( t_i \\, \\frac{2^{a+1} - a - 2}{a + 1}
            + T_i \\, \\frac{(a - 1)\\, 2^a + 1}{a (a + 1)} \\right)

        (the coefficients are derived in
        :func:`pyphi.combinatorics.accumulate_marked_share_of_minimum_among_subsets`).
        Every term is non-negative. The cost is one sort of each Z(n), and
        the result equals Eq. 14, the sum of the Φ-fold perception values.

        With an enumerated relation set the sum runs over the relations the
        structure holds.

        References
        ----------
        .. [1] Albantakis L, Barbosa L, Findlay G, Grasso M, et al. (2023).
           Integrated information theory (IIT) 4.0. PLoS Computational
           Biology 19(10): e1011465, S3 Text.
        """
        if self._has_every_relation:
            return closed_form_richness(self._instances)
        distinctions = math.fsum(
            self.distinction_perception(d) for d in self.ces.distinctions
        )
        relations = math.fsum(self.relation_perception(r) for r in self._relations)
        return distinctions + relations

    def _to_pandas(self) -> pd.DataFrame:
        """One row per distinction with its triggering coefficient and perception."""
        columns = [
            "mechanism",
            "mechanism_state",
            "phi",
            "triggering",
            "connectedness",
            "p",
            "q",
            "distinction_perception",
        ]
        distinctions = getattr(self.ces, "distinctions", ())
        tc_map = self.triggering_coefficients if distinctions else {}
        rows = []
        for d in distinctions:
            tc = tc_map[d.mechanism]
            d_phi = float(d.phi)
            rows.append(
                {
                    "mechanism": tuple(d.mechanism),
                    "mechanism_state": tuple(d.mechanism_state),
                    "phi": d_phi,
                    "triggering": float(tc.value),
                    "connectedness": float(tc.connectedness),
                    "p": float(tc.p),
                    "q": float(tc.q),
                    "distinction_perception": float(tc.value) * d_phi,
                }
            )
        return records_to_frame(rows, columns=columns)

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        distinctions = tuple(getattr(self.ces, "distinctions", ()))
        n_dist = len(distinctions)
        rows = [
            Row("Stimulus", self.stimulus),
            Row("System state", tuple(self.ces.sia.current_state)),
            Row("System units", tuple(self.ces.sia.unit_indices)),
            Row("Distinctions", n_dist),
        ]
        richness_val: float | None = None
        if hasattr(self.ces, "relations"):
            richness_val = self.richness
            rows.append(Row("Perceptual richness P", richness_val))
        sections = [Section(rows=tuple(rows))]
        if distinctions:
            tc_map = self.triggering_coefficients
            sections.append(
                Section(
                    label="Distinctions",
                    body=(
                        capped_table(
                            ("Mechanism", "State", "φ_d", "t(x, m)", "p(x, d)"),
                            distinctions,
                            lambda d: (
                                tuple(d.mechanism),
                                tuple(d.mechanism_state),
                                float(d.phi),
                                tc_map[d.mechanism].value,
                                tc_map[d.mechanism].value * float(d.phi),
                            ),
                            total=n_dist,
                        ),
                    ),
                )
            )
        summary = (
            f"Perception(stimulus={self.stimulus}, P={format_value(richness_val)})"
            if richness_val is not None
            else f"Perception(stimulus={self.stimulus})"
        )
        return Description(
            title="Perception",
            sections=tuple(sections),
            compact=summary,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot this perception with :func:`pyphi.visualize.plot_perception`.

        Parameters
        ----------
        **kwargs : Any
            Passed to :func:`pyphi.visualize.plot_perception`.

        Returns
        -------
        Any
            The Plotly figure returned by :func:`pyphi.visualize.plot_perception`.
        """
        from pyphi.visualize import plot_perception

        return plot_perception(self, **kwargs)


@dataclass(frozen=True)
class DistinctionInstance:
    """What one structure's perception values need of one of its distinctions.

    Attributes
    ----------
    distinction : Distinction
        The distinction.
    triggering : float
        Its triggering coefficient for the structure's stimulus (Eq. 7).
    phi : float
        Its φ_d.
    atoms : frozenset
        The union of its cause and effect purviews, as units tagged with
        their specified states.
    self_overlap : int
        The number of units its cause and effect specify in a common state:
        the purview of its self-relation, which is empty when this is 0.
    """

    distinction: object
    triggering: float
    phi: float
    atoms: frozenset
    self_overlap: int

    @property
    def density(self) -> float:
        """φ_d per unit of the union of the cause and effect purviews."""
        return self.phi / len(self.atoms)

    @property
    def self_relation_phi(self) -> float:
        """φ_r of the distinction's self-relation; 0 when it has none."""
        return self.self_overlap * self.density


def closed_form_richness(instances) -> float:
    """Perceptual richness (Eq. 13) of a structure holding every relation.

    Parameters
    ----------
    instances : Iterable[DistinctionInstance]
        The structure's distinctions.

    Returns
    -------
    float
        The summed perception of the distinctions, their self-relations and
        every relation among two or more of them, with no relation
        enumerated; see :attr:`Perception.richness`. ``inf`` when the sum
        exceeds the floating-point range.
    """
    instances = tuple(instances)
    total = combinatorics.ScaledSum()
    # Distinctions (Eq. 8) and self-relations, whose only relatum sets the
    # relation's triggering coefficient (Eq. 9).
    total.add(
        [instance.triggering * instance.phi for instance in instances]
        + [instance.triggering * instance.self_relation_phi for instance in instances]
    )
    groups: dict[object, list[int]] = {}
    for index, instance in enumerate(instances):
        for atom in instance.atoms:
            groups.setdefault(atom, []).append(index)
    density = np.array([instance.density for instance in instances], dtype=float)
    triggering = np.array([instance.triggering for instance in instances], dtype=float)
    for members in groups.values():
        if len(members) < 2:
            continue
        accumulate_mean_weighted_minimum_among_subsets(
            total, density[members], triggering[members]
        )
    return combinatorics.scaled_to_float(*total.result())


def _suffix_fsum(values: Sequence[float]) -> list[float]:
    """Return ``[math.fsum(values[i + 1 :]) for i in range(len(values) - 1)]`` in O(m).

    Maintains a Shewchuk non-overlapping expansion in reverse order so every
    suffix sum is correctly rounded to the exact same float as ``math.fsum``.
    """
    n = len(values)
    out = [0.0] * (n - 1)
    partials: list[float] = []
    for pos in range(n - 2, -1, -1):
        x = values[pos + 1]
        i = 0
        for term in partials:
            y = term
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo:
                partials[i] = lo
                i += 1
            x = hi
        partials[i:] = [x]
        out[pos] = math.fsum(partials)
    return out


def accumulate_mean_weighted_minimum_among_subsets(total, values, weights) -> None:
    """Add to ``total`` the sum of ``min(S) · mean w(S)`` over subsets ``|S| > 1``.

    ``min(S)`` is the smallest of the values of the subset and ``mean w(S)``
    the mean of its weights.

    Parameters
    ----------
    total : pyphi.combinatorics.ScaledSum
        The accumulator that receives the terms.
    values : array_like of float
        The non-negative values.
    weights : array_like of float
        The non-negative weights, aligned with ``values``.

    Notes
    -----
    Rank the values ascending and let ``aᵢ`` be the number ranked above
    position ``i``. A subset with its minimum at ``i`` is ``i`` together
    with a non-empty set ``U`` of higher ranks. Summing ``1 / |S|`` over the
    sets ``U`` gives ``K(a) = (2^(a+1) − a − 2) / (a + 1)``, and summing it
    over the sets ``U`` that contain one given higher rank gives
    ``L(a) = ((a − 1) · 2^a + 1) / (a (a + 1))``, so the coefficient of
    ``vᵢ`` is ``wᵢ · K(aᵢ) + Wᵢ · L(aᵢ)`` with ``Wᵢ`` the summed weight of
    the higher ranks. Each power of two is applied exactly.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if values.size < 2:
        return
    order = np.argsort(values, kind="stable")
    ordered = values[order][:-1]
    own = weights[order]
    above = np.arange(values.size - 1, 0, -1, dtype=np.int64)
    higher = np.array(_suffix_fsum(own.tolist()), dtype=float)
    own = own[:-1]
    first = ordered * own / (above + 1)
    total.add(first, shifts=above + 1)
    total.add(first, coefficients=(-(above + 2)).tolist())
    second = ordered * higher / (above * (above + 1))
    total.add(second, shifts=above, coefficients=(above - 1).tolist())
    total.add(second)
