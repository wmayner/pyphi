"""How much of a system's cause-effect structure a stimulus triggered."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING
from typing import Any

from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import capped_table
from pyphi.display.numbers import format_value
from pyphi.models import fmt
from pyphi.models.pandas import ToPandasMixin
from pyphi.models.pandas import records_to_frame
from pyphi.relations import AnalyticalRelations
from pyphi.serializable import Serializable

from .triggering import triggering_coefficient

if TYPE_CHECKING:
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
        If ``ces`` belongs to other units than ``triggered_tpm``, if its state is not
        a most probable response to ``stimulus``, or if it is a Φ-fold. For the
        perception value of a Φ-fold, use :meth:`fold_perception`.
    """

    ces: CauseEffectStructure
    triggered_tpm: TriggeredTPM
    stimulus: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.ces.relation_closed:
            raise ValueError(
                "ces is a Φ-fold, whose relations can bind distinctions outside it; "
                "make a Perception of the whole structure and use fold_perception()"
            )
        sia = self.ces.sia
        if tuple(sia.unit_indices) != tuple(self.triggered_tpm.system_indices):
            raise ValueError(
                f"ces is for the units {tuple(sia.unit_indices)}, but triggered_tpm "
                f"is for the units {tuple(self.triggered_tpm.system_indices)}"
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

        A closed-form summary stands for all of them. An enumerated relation set may
        have been filtered by degree or φ_r.
        """
        return isinstance(self.ces.relations, AnalyticalRelations)

    @cached_property
    def _instances(self) -> tuple[DistinctionInstance, ...]:
        """The quantities of each distinction that perception values use."""
        relations = self.ces.relations
        distinctions = self.ces.distinctions
        if isinstance(relations, AnalyticalRelations):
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

        It is ``inf`` if it exceeds the floating-point range.

        Notes
        -----
        It is computed from the Φ-folds of the distinctions (Eq. 14), as the sum of
        their contributions to Φ
        (:meth:`~pyphi.models.ces.CauseEffectStructure.distinction_importance`), each
        times the triggering coefficient. If ``ces`` was computed with
        ``relation_computation="ANALYTICAL"``, the default, these contributions have a
        closed form, and no relation is enumerated. Under IIT 3.0, which has no
        relations, a distinction contributes only its own φ.
        """
        distinctions = self.ces.distinctions
        shares = self.ces.relations._shares_by_distinction(distinctions.mechanisms)
        terms = []
        for distinction in distinctions:
            t = self.triggering_coefficients[distinction.mechanism].value
            # An infinite contribution counts only if it was triggered.
            if t:
                terms.append(t * (distinction.phi + shares[distinction.mechanism]))
        try:
            return math.fsum(terms)
        except OverflowError:
            return math.inf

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
