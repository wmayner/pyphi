# models/state_specification.py
"""Specified states and the per-unit ``UnitState`` value type used in
mechanism-level analysis.

``UnitState`` is the per-step (node, state) value used by
:class:`StateSpecification` and related formatting code. It is distinct
from :class:`pyphi.core.unit.Unit`, which is the substrate-level identity
of a node (without a state value).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import FrozenInstanceError
from dataclasses import dataclass
from functools import total_ordering
from typing import TYPE_CHECKING
from typing import Any

from numpy.typing import ArrayLike

from pyphi import numerics
from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.measures.distribution import DistanceResult
from pyphi.registry import Registry
from pyphi.serializable import Serializable
from pyphi.validate import state_indices

from . import cmp
from .frozen import set_fields
from .pandas import ToDictMixin
from .pandas import ToPandasMixin

if TYPE_CHECKING:
    from .partitions import _PartitionBase


@total_ordering
@dataclass(frozen=True, repr=False)
class UnitState(Displayable, ToPandasMixin):
    """A node together with its current state value.

    Distinct from :class:`pyphi.core.unit.Unit`, which is the
    substrate-level identity of a node (``index``, ``label``); a
    ``UnitState`` adds the per-step ``state`` value, used by
    :class:`StateSpecification` and related formatting code.
    """

    index: int
    state: int
    label: str | None = None

    def __hash__(self) -> int:
        return hash((self.index, self.state))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnitState):
            return NotImplemented
        return (self.index, self.state) == (other.index, other.state)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, UnitState):
            return NotImplemented
        return (self.index, self.state) < (other.index, other.state)

    def _pandas_record(self):
        label = str(self.index) if self.label is None else self.label
        return {"unit": label, "state": self.state}

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        from pyphi.labels import label_with_state

        label = str(self.index) if self.label is None else self.label
        compact = label_with_state(label, self.state)
        return Description(title="UnitState", compact=compact)


@dataclass(init=False, eq=False, repr=False)
class StateSpecification(Displayable, ToDictMixin, ToPandasMixin, Serializable):
    """The state of a purview that a mechanism or system maximally specifies
    in one direction, together with its intrinsic specification.

    A specification is immutable: assigning to any of its fields raises
    :class:`dataclasses.FrozenInstanceError`. Two pieces of bookkeeping that
    take no part in equality or hashing are attached after construction:
    the tie family (:meth:`set_ties`) and the display labels
    (:attr:`unit_labels`, which can be set once on a specification built
    without labels).

    Attributes
    ----------
    direction : Direction
        Whether the purview state is specified in the cause or effect
        direction.
    purview : tuple[int, ...]
        The purview node indices whose state is specified.
    state : tuple[int, ...]
        The specified purview state: the state that maximizes the intrinsic
        specification over ``purview``.
    intrinsic_specification : float or DistanceResult
        The intrinsic specification of the specified state: the product of
        its selectivity and informativeness (Mayner et al. 2026, Eqs. 7 and
        9). Albantakis et al. (2023, Eqs. 5 and 7) call the same quantity
        intrinsic information; Mayner et al. (2026, Eq. 13) reserve that
        name for the minimum of intrinsic specification and intrinsic
        differentiation, which a system analysis exposes as
        ``sia.intrinsic_information``.
    repertoire : ArrayLike
        The constrained cause or effect repertoire over ``purview``.
    unconstrained_repertoire : ArrayLike
        The unconstrained repertoire over ``purview`` (the repertoire under
        maximum uncertainty about the mechanism).
    runner_up_state : tuple[int, ...] or None
        The best competing purview state, if any.
    runner_up_intrinsic_specification : float or DistanceResult or None
        The intrinsic specification of ``runner_up_state``; ``None`` when
        there was no competing state.
    """

    direction: Direction
    purview: tuple[int, ...]
    state: tuple[int, ...]
    intrinsic_specification: float | DistanceResult
    repertoire: ArrayLike
    unconstrained_repertoire: ArrayLike
    _ties: tuple[StateSpecification, ...] = ()
    runner_up_state: tuple[int, ...] | None = None
    runner_up_intrinsic_specification: float | DistanceResult | None = None
    # Display-only node labels, stamped by the substrate/system layer (the
    # kernel that builds this value stays label-free). Excluded from equality,
    # hashing, to_dict, and serialization by the leading-underscore convention.
    _unit_labels: Any = None

    def __init__(
        self,
        direction: Direction,
        purview: tuple[int, ...],
        state: tuple[int, ...],
        intrinsic_specification: float | DistanceResult,
        repertoire: ArrayLike,
        unconstrained_repertoire: ArrayLike,
        _ties: tuple[StateSpecification, ...] = (),
        runner_up_state: tuple[int, ...] | None = None,
        runner_up_intrinsic_specification: float | DistanceResult | None = None,
        _unit_labels: Any = None,
    ) -> None:
        if not isinstance(intrinsic_specification, DistanceResult):
            intrinsic_specification = float(intrinsic_specification)
        if runner_up_intrinsic_specification is not None and not isinstance(
            runner_up_intrinsic_specification, DistanceResult
        ):
            runner_up_intrinsic_specification = float(runner_up_intrinsic_specification)
        set_fields(
            self,
            direction=direction,
            purview=purview,
            state=state_indices(state),
            intrinsic_specification=intrinsic_specification,
            repertoire=repertoire,
            unconstrained_repertoire=unconstrained_repertoire,
            _ties=_ties,
            runner_up_state=(
                None if runner_up_state is None else state_indices(runner_up_state)
            ),
            runner_up_intrinsic_specification=runner_up_intrinsic_specification,
            _unit_labels=_unit_labels,
        )

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "unit_labels":
            # Display labels are attached by the layer that knows them, after
            # the label-free kernel has built the specification.
            if self._unit_labels is not None and value is not self._unit_labels:
                raise FrozenInstanceError(
                    "cannot assign to field 'unit_labels': this "
                    "StateSpecification already has node labels"
                )
            set_fields(self, _unit_labels=value)
            return
        raise FrozenInstanceError(
            f"cannot assign to field {name!r}: StateSpecification is immutable"
        )

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(
            f"cannot delete field {name!r}: StateSpecification is immutable"
        )

    def set_ties(self, ties: Iterable[StateSpecification]) -> None:
        """Record the family of states tied with this one (see :attr:`ties`)."""
        set_fields(self, _ties=tuple(ties))

    @property
    def unit_labels(self) -> Any:
        """The substrate node labels, if the labeled layer stamped them; else
        ``None``. Display-only — the kernel builds this value without labels.

        Assignable once, on a specification that has no labels yet; a
        specification that has labels refuses other ones.
        """
        return self._unit_labels

    @unit_labels.setter
    def unit_labels(self, value: Any) -> None:
        # Routed through ``__setattr__``, which holds the rule.
        self.__setattr__("unit_labels", value)

    @property
    def purview_label(self) -> Any:
        """The purview node labels cased by the specified state (see
        :meth:`pyphi.labels.UnitLabels.label_string`), or the bare purview
        indices when no labels are attached."""
        if self._unit_labels is None:
            return self.purview
        return self._unit_labels.label_string(self.purview, self.state)

    @property
    def ties(self) -> tuple[StateSpecification, ...]:
        """The full family of states tied at maximum intrinsic specification,
        including this one — even those a later escalation (per-state φₛ, Φ) separated.
        The whole family is retained: congruence checks accept a match against any
        of the tied states."""
        return self._ties

    @property
    def state_margin(self) -> float | None:
        """The intrinsic-specification gap between this specified state and
        the best competing state over the same purview.

        Zero when another state ties exactly; ``None`` when there was no
        competing state. A margin within ``config.numerics.precision`` of
        zero means the state selection is effectively tied.

        System-level analyses aggregate this per-direction as
        ``SystemIrreducibilityAnalysis.state_margins`` (alongside
        ``partition_margin`` and ``tied_selections``); mechanism-level
        analyses surface it as
        ``RepertoireIrreducibilityAnalysis.state_margin``.
        """
        if self.runner_up_intrinsic_specification is None:
            return None
        # Clamps the reported gap to non-negative; the winning state was
        # already selected upstream.
        # numerics: exact — reported margin, not a selection.
        return max(
            0.0,
            float(self.intrinsic_specification)
            - float(self.runner_up_intrinsic_specification),
        )

    def __getitem__(self, i: int) -> int:
        return self.state[i]

    def __eq__(self, other: object) -> bool:  # noqa: PLR0911
        if not isinstance(other, StateSpecification):
            return NotImplemented
        if self.direction != other.direction:
            return False
        if self.purview != other.purview:
            return False
        if self.state != other.state:
            return False
        if not numerics.eq(self.intrinsic_specification, other.intrinsic_specification):
            return False
        if not cmp.numpy_aware_eq(self.repertoire, other.repertoire):
            return False
        return cmp.numpy_aware_eq(
            self.unconstrained_repertoire, other.unconstrained_repertoire
        )

    def __hash__(self) -> int:
        return hash((self.direction, self.purview, self.state))

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        direction_label = str(self.direction)
        tone = tone_of(self.direction)
        return Description(
            title=f"Specified {direction_label}",
            tone=tone,
            sections=(
                Section(
                    rows=(
                        Row("Direction", direction_label, tone=tone),
                        Row("Purview", self.purview_label),
                        Row("Specified state", self.state),
                        Row("Intrinsic specification", self.intrinsic_specification),
                    ),
                ),
            ),
        )

    def is_congruent(self, other: StateSpecification) -> bool:
        if self.direction != other.direction:
            return False
        ours = dict(zip(self.purview, self.state, strict=False))
        return all(
            ours[node] == state
            for node, state in zip(other.purview, other.state, strict=False)
            if node in ours
        )

    def _to_pandas(self):
        from .pandas import _DISTRIBUTION_COLUMNS
        from .pandas import distribution_rows
        from .pandas import records_to_frame

        rows = []
        for kind, rep in (
            ("repertoire", self.repertoire),
            ("unconstrained", self.unconstrained_repertoire),
        ):
            rows.extend(
                distribution_rows(
                    self.direction, kind, self.purview, rep, self._unit_labels
                )
            )
        return records_to_frame(rows, columns=_DISTRIBUTION_COLUMNS)


class DistinctionPhiNormalizationRegistry(Registry):
    """Storage for distinction φ normalizations."""

    desc = "functions for normalizing distinction φ values"


distinction_phi_normalizations = DistinctionPhiNormalizationRegistry()


@distinction_phi_normalizations.register("NONE")
def _(partition: _PartitionBase | None) -> int:  # noqa: ARG001
    return 1


@distinction_phi_normalizations.register("NUM_CONNECTIONS_CUT")
def _(partition: _PartitionBase | None) -> int | float | None:
    # A null/unconstrained analysis carries no partition; there is nothing to
    # normalize against, so normalization is undefined (None).
    if partition is None:
        return None
    num = partition.num_connections_cut()
    # A partition that severs no connections has no normalization scale.
    return 1 / num if num else 1


def normalization_factor(partition: _PartitionBase | None) -> int | float | None:
    key = config.formalism.iit.distinction_phi_normalization
    func = distinction_phi_normalizations[key]
    return func(partition)


@dataclass(frozen=True, repr=False)
class SystemStateSpecification(Displayable, ToDictMixin, ToPandasMixin, Serializable):
    """A pair of cause/effect ``StateSpecification`` instances.

    Used at the system level (IIT 4.0 ``SIA`` and ``CauseEffectStructure``) to
    bundle the maximally-specifying cause and effect states. A single-direction
    analysis leaves the other direction unset.
    """

    cause: StateSpecification | None
    effect: StateSpecification | None

    def require(self, direction: Direction) -> StateSpecification:
        """Return the specified state in the requested direction.

        Raises
        ------
        ValueError
            If the analysis omitted this direction.
        """
        spec = self[direction]
        if spec is None:
            raise ValueError(f"no specified system state for {direction}")
        return spec

    def __getitem__(self, direction: Direction) -> StateSpecification | None:
        if direction == Direction.CAUSE:
            return self.cause
        if direction == Direction.EFFECT:
            return self.effect
        raise KeyError("Invalid direction")

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        sections = []
        for direction, spec in (("Cause", self.cause), ("Effect", self.effect)):
            tone = direction.lower()
            if spec is not None:
                sections.append(
                    Section(
                        label=direction,
                        tone=tone,
                        rows=(
                            Row("Purview", spec.purview_label),
                            Row("Specified state", spec.state),
                            Row(
                                "Intrinsic specification",
                                spec.intrinsic_specification,
                            ),
                        ),
                    )
                )
            else:
                sections.append(
                    Section(label=direction, tone=tone, rows=(Row("State", None),))
                )
        return Description(
            title="Specified System State",
            sections=tuple(sections),
        )

    def __hash__(self) -> int:
        return hash((self.cause, self.effect))

    def _to_pandas(self):
        from .pandas import _DISTRIBUTION_COLUMNS
        from .pandas import records_to_frame

        frames = [
            spec.to_pandas() for spec in (self.cause, self.effect) if spec is not None
        ]
        if not frames:
            return records_to_frame([], columns=_DISTRIBUTION_COLUMNS)
        import pandas as pd

        return pd.concat(frames, ignore_index=True)
