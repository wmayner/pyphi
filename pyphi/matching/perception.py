"""Perception: the portion of a cause-effect structure triggered by a stimulus."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from pyphi import combinatorics

from .triggering import triggering_coefficient

if TYPE_CHECKING:
    from pyphi.models.ces import CauseEffectStructure
    from pyphi.models.ces import PhiFold
    from pyphi.relations import ConcreteRelations

    from .triggered_tpm import TriggeredTPM


@dataclass(frozen=True)
class Perception:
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

    def __post_init__(self):
        sia = self.ces.sia
        if tuple(sia.node_indices) != tuple(self.triggered_tpm.system_indices):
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
        mean_t = float(
            np.mean(
                [self.triggering_coefficients[rel.mechanism].value for rel in relation]
            )
        )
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
        distinctions = sum(self.distinction_perception(d) for d in self.ces.distinctions)
        relations = sum(self.relation_perception(r) for r in self._relations)
        return distinctions + relations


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
    # Summed weight of the higher ranks, each a correctly rounded sum.
    ranked = own.tolist()
    higher = np.array(
        [math.fsum(ranked[position + 1 :]) for position in range(values.size - 1)]
    )
    own = own[:-1]
    first = ordered * own / (above + 1)
    total.add(first, shifts=above + 1)
    total.add(first, coefficients=(-(above + 2)).tolist())
    second = ordered * higher / (above * (above + 1))
    total.add(second, shifts=above, coefficients=(above - 1).tolist())
    total.add(second)
