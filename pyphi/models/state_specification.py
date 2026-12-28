# models/state_specification.py
"""The states that mechanisms and systems specify.

A mechanism or a system *specifies* one state of its cause purview and one of
its effect purview: those that it picks out most strongly and selectively.
:class:`StateSpecification` holds one such state,
:class:`SystemStateSpecification` the cause and effect states of a system, and
:class:`UnitState` one unit in a given state.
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
from pyphi.display.numbers import format_value
from pyphi.measures.distribution import DistanceResult
from pyphi.registry import Registry
from pyphi.serializable import Serializable
from pyphi.validate import state_indices

from . import cmp
from . import fmt
from .frozen import set_fields
from .pandas import ToDictMixin
from .pandas import ToPandasMixin

if TYPE_CHECKING:
    from .partitions import _PartitionBase


@total_ordering
@dataclass(frozen=True, repr=False)
class UnitState(Displayable, ToPandasMixin):
    """A unit in a particular state.

    The purviews of distinctions and relations are sets of these. The same unit
    in two different states is two different ``UnitState`` objects.

    Parameters
    ----------
    index : int
        The index of the unit in the substrate.
    state : int
        The state of the unit.
    label : str, optional
        The label of the unit, used only for display.

    Notes
    -----
    Two are equal when their index and state are equal. They sort by index, then
    by state. :class:`pyphi.core.unit.Unit` identifies a unit apart from its
    state.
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
    """The state of a purview that a mechanism or a system specifies.

    ``distinction.cause.specified_state`` is one for a mechanism and
    ``sia.system_state.cause`` one for a system, and likewise for ``effect``.
    :meth:`System.intrinsic_specification()
    <pyphi.system.System.intrinsic_specification>` computes one.

    The specified state is the purview state with the greatest *intrinsic
    specification*, which measures how strongly and selectively a state is picked
    out. If other states have the same value, they are in :attr:`ties`.

    Attributes
    ----------
    direction : Direction
        Whether it is the state of a cause or of an effect.
    purview : tuple[int, ...]
        The indices of the units in the purview.
    state : tuple[int, ...]
        The state specified for each unit in ``purview``.
    intrinsic_specification : float
        The intrinsic specification of that state, in ibits (Mayner et al. 2026,
        Eqs. 7 and 9). Albantakis et al. (2023, Eqs. 5 and 7) call it intrinsic
        information. In Mayner et al. (2026), and in ``sia.intrinsic_information``,
        that name means the smaller of intrinsic specification and intrinsic
        differentiation.
    repertoire : numpy.ndarray
        For an effect, the probability of each purview state given the state of
        the mechanism. For a cause, the probability of the mechanism's state
        given each purview state.
    unconstrained_repertoire : numpy.ndarray
        The same probabilities by chance: averaged over all states of the
        mechanism for an effect, and over all states of the purview for a cause.
    runner_up_state : tuple[int, ...] or None
        The state with the next greatest intrinsic specification, or ``None`` if
        there is no other state. If states tie, this is one of them.
    runner_up_intrinsic_specification : float or None
        The intrinsic specification of ``runner_up_state``.

    Notes
    -----
    A specification is immutable. The ties, the runner-up and the labels are not
    compared for equality.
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
        """Record the states that tie with this one.

        Parameters
        ----------
        ties : Iterable[StateSpecification]
            All the tied states, including this one.
        """
        set_fields(self, _ties=tuple(ties))

    @property
    def unit_labels(self) -> Any:
        """The labels of the units, or ``None``.

        They are used only for display. They can be assigned once, on a
        specification that has none.
        """
        return self._unit_labels

    @unit_labels.setter
    def unit_labels(self, value: Any) -> None:
        # Routed through ``__setattr__``, which holds the rule.
        self.__setattr__("unit_labels", value)

    @property
    def purview_label(self) -> str:
        """The labels of the purview, showing the state specified for each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`. Without
        labels, the unit indices take their place.
        """
        return fmt.fmt_units(self.purview, self._unit_labels, self.state)

    @property
    def ties(self) -> tuple[StateSpecification, ...]:
        """All the states with the greatest intrinsic specification, this one included.

        A state stays in this list even if a later rule, such as comparing φₛ,
        chose between them. It is empty for a specification created by hand.
        """
        return self._ties

    @property
    def state_margin(self) -> float | None:
        """How far the nearest competing state was from being specified instead.

        The difference between the intrinsic specification of this state and the
        largest of any other state of the purview. It is 0 when another state
        ties, and ``None`` when there is no other state.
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
            compact=(
                f"StateSpecification({direction_label}, {self.purview_label}, "
                f"i_spec={format_value(self.intrinsic_specification)})"
            ),
        )

    def is_congruent(self, other: StateSpecification) -> bool:
        """Return whether this state agrees with another specified state.

        Parameters
        ----------
        other : StateSpecification
            A specified state in the same direction, such as
            ``sia.system_state.cause``.

        Returns
        -------
        bool
            True if the two have the same direction and give the same state to
            every unit that they share.
        """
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
    """The rules for normalizing the φ of a mechanism over a partition.

    ``config.formalism.iit.distinction_phi_normalization`` names the one in use.
    Each is a function that takes a partition and returns the number by which φ is
    multiplied when partitions are compared.
    """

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
    """Return the number by which φ is multiplied when partitions are compared.

    Parameters
    ----------
    partition : JointPartition or None
        A partition of a mechanism and purview.

    Returns
    -------
    float or None
        1 divided by the number of connections cut under
        ``"NUM_CONNECTIONS_CUT"``, or 1 under ``"NONE"``; see
        ``config.formalism.iit.distinction_phi_normalization``. ``None`` if
        there is no partition to count connections in.

    Notes
    -----
    This rule is for binary units. For units with more states, φ is divided
    by ``partition.max_possible_phi(...)``.
    """
    key = config.formalism.iit.distinction_phi_normalization
    func = distinction_phi_normalizations[key]
    return func(partition)


@dataclass(frozen=True, repr=False)
class SystemStateSpecification(Displayable, ToDictMixin, ToPandasMixin, Serializable):
    """The cause state and the effect state that a system specifies.

    ``sia.system_state`` is one. Only the distinctions whose causes and effects
    agree with it belong to the system's cause-effect structure.
    ``system_state[direction]`` gives the state in one direction.

    Attributes
    ----------
    cause : StateSpecification or None
        The specified cause state, or ``None`` if only effects were analyzed.
    effect : StateSpecification or None
        The specified effect state, or ``None`` if only causes were analyzed.
    """

    cause: StateSpecification | None
    effect: StateSpecification | None

    def require(self, direction: Direction) -> StateSpecification:
        """Return the specified state in one direction, or raise if there is none.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.

        Returns
        -------
        StateSpecification
            The specified state.

        Raises
        ------
        ValueError
            If that direction was not analyzed.
        """
        spec = self[direction]
        if spec is None:
            raise ValueError(f"no specified system state for {direction}")
        return spec

    __iter__ = None  # non-iterable: supports Direction lookup via __getitem__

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
        cause, effect = (
            None if spec is None else spec.purview_label
            for spec in (self.cause, self.effect)
        )
        return Description(
            title="Specified System State",
            sections=tuple(sections),
            compact=f"SystemStateSpecification(cause={cause}, effect={effect})",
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
