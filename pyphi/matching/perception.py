"""How much of a system's cause-effect structure a stimulus triggered."""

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
from pyphi.models import fmt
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
    """A cause-effect structure weighted by how far a stimulus triggered it.

    The paper calls this a *perceptual structure* (Mayner, Juel & Tononi 2024,
    Section 2.3.2). Each distinction and relation has a *perception value*, which
    is its φ times its triggering coefficient, and :attr:`richness` is their sum.
    Obtain perceptions from :meth:`.PerceptualSystem.perceptions`.

    Attributes
    ----------
    ces : CauseEffectStructure
        The structure the system specifies in its response to the stimulus.
    triggered_tpm : TriggeredTPM
        The probability of each response of the system to each stimulus.
    stimulus : tuple[int, ...]
        The state of each unit of the sensory interface.

    Raises
    ------
    ValueError
        If ``ces`` belongs to other units than ``triggered_tpm``, or if its state
        is not a most probable response to ``stimulus``.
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

    @property
    def _n_tied_responses(self) -> int:
        """How many other responses to the stimulus are as probable as this one."""
        return len(self.triggered_tpm.argmax_states(self.stimulus)) - 1

    @cached_property
    def triggering_coefficients(self) -> dict:
        """The triggering coefficient of each distinction, keyed by its mechanism."""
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
        """p(x, d), the perception value of a distinction.

        This is φ_d times the triggering coefficient of the distinction's mechanism
        (Mayner, Juel & Tononi 2024, Eq. 8).

        Parameters
        ----------
        distinction : Distinction
            A distinction in ``ces``.

        Returns
        -------
        float
        """
        t = self.triggering_coefficients[distinction.mechanism].value
        return t * float(distinction.phi)

    def relation_perception(self, relation) -> float:
        """p(x, r), the perception value of a relation.

        This is φ_r times the mean triggering coefficient of the distinctions that
        the relation binds (Mayner, Juel & Tononi 2024, Eqs. 9 and 10).

        Parameters
        ----------
        relation : Relation
            A relation among distinctions in ``ces``.

        Returns
        -------
        float
        """
        tc = self.triggering_coefficients
        mean_t = math.fsum(tc[rel.mechanism].value for rel in relation) / len(relation)
        return float(relation.phi) * mean_t

    def fold_perception(self, fold: PhiFold) -> float:
        """P_d(x, m), the perception value of a distinction's Φ-fold.

        The Φ-fold of a distinction is the distinction together with every relation
        that involves it. The value is the distinction's triggering coefficient times
        Φ_d, the Φ-fold's contribution to Φ: φ_d plus the φ_r of each relation divided
        by the number of distinctions it binds (Mayner, Juel & Tononi 2024, Eqs. 3 and
        11). Summed over all distinctions it gives :attr:`richness` (Eq. 14).

        Parameters
        ----------
        fold : PhiFold
            The Φ-fold of a single distinction in ``ces``.

        Returns
        -------
        float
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
        """P(x, y), the perceptual richness of the structure.

        This is the sum of the perception values of all the distinctions and relations
        in ``ces`` (Mayner, Juel & Tononi 2024, Eq. 13). It is at most Φ, and equal to
        Φ when every triggering coefficient is 1.

        Notes
        -----
        If ``ces`` was computed with ``relation_computation="ANALYTICAL"``, the
        default, no relation is enumerated. φ_r is a sum over the purview units that
        the distinctions share, in which each unit contributes the smallest φ_d per
        purview unit among them [1]_. The relations' perception values are therefore
        summed unit by unit over sets of distinctions, which has a closed form. The
        cost is that of sorting the distinctions on each unit.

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
        sia = self.ces.sia
        rows = [
            Row("Stimulus", self.stimulus),
            Row("System units", fmt.fmt_units(sia.unit_indices, sia.unit_labels)),
            Row("System state", sia.current_state),
        ]
        if self._n_tied_responses:
            rows.append(Row("Tied responses", self._n_tied_responses))
        rows.append(Row("Distinctions", n_dist))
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
                            ("Mechanism", "φ_d", "t(x, m)", "p(x, d)"),
                            distinctions,
                            lambda d: (
                                d.mechanism_label,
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
        """Plot the perception with :func:`pyphi.visualize.plot_perception`.

        Parameters
        ----------
        **kwargs
            Passed to :func:`pyphi.visualize.plot_perception`.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        from pyphi.visualize import plot_perception

        return plot_perception(self, **kwargs)


@dataclass(frozen=True)
class DistinctionInstance:
    """The quantities of one distinction that its perception values depend on.

    Attributes
    ----------
    distinction : Distinction
        The distinction.
    triggering : float
        Its triggering coefficient for the structure's stimulus.
    phi : float
        Its φ_d.
    atoms : frozenset
        The union of its cause and effect purviews, as units with their specified
        states.
    self_overlap : int
        The number of units that its cause and its effect specify in the same
        state. These are the purview of its self-relation, which exists only if
        there are any.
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
    """Perceptual richness P of a structure that holds every relation.

    :attr:`Perception.richness` is the same quantity for a perception.

    Parameters
    ----------
    instances : Iterable[DistinctionInstance]
        The structure's distinctions.

    Returns
    -------
    float
        The sum of the perception values of the distinctions, their
        self-relations and every relation among two or more of them. ``inf`` when
        it exceeds the floating-point range.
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
