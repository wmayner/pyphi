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
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from numpy.typing import ArrayLike

from pyphi.conf import config
from pyphi.direction import Direction
from pyphi.display import Description
from pyphi.display import Displayable
from pyphi.display import Row
from pyphi.display import Section
from pyphi.display import tone_of
from pyphi.display.numbers import format_value
from pyphi.registry import Registry
from pyphi.serializable import Serializable
from pyphi.validate import state_indices

from . import cmp
from . import fmt
from .frozen import set_fields
from .pandas import _DISTRIBUTION_COLUMNS
from .pandas import ToDictMixin
from .pandas import ToPandasMixin
from .pandas import distribution_rows
from .pandas import records_to_frame

if TYPE_CHECKING:
    from pyphi.labels import UnitLabels

    from .partitions import _PartitionBase


@dataclass(frozen=True, order=True, repr=False)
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
    label: str | None = field(default=None, compare=False)

    def _pandas_record(self):
        label = str(self.index) if self.label is None else self.label
        return {"unit": label, "state": self.state}

    def _describe(self, verbosity: int) -> Description:  # noqa: ARG002
        from pyphi.labels import label_with_state

        label = str(self.index) if self.label is None else self.label
        compact = label_with_state(label, self.state)
        return Description(title="UnitState", compact=compact)


@dataclass(frozen=True, eq=False, repr=False)
class StateSpecification(
    Displayable, cmp.EqualByFields, ToDictMixin, ToPandasMixin, Serializable
):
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
        there is no other state. If other states tie with this one, it is one of them.
    runner_up_intrinsic_specification : float or None
        The intrinsic specification of ``runner_up_state``.
    unit_labels : UnitLabels or None
        The labels of the system's units, used only for display.

    Notes
    -----
    A specification is immutable. The ties, the runner-up and the labels are not
    compared for equality.
    """

    direction: Direction
    purview: tuple[int, ...]
    state: tuple[int, ...]
    intrinsic_specification: float = field(hash=False)
    repertoire: ArrayLike = field(hash=False)
    unconstrained_repertoire: ArrayLike = field(hash=False)
    runner_up_state: tuple[int, ...] | None = field(default=None, compare=False)
    runner_up_intrinsic_specification: float | None = field(default=None, compare=False)
    unit_labels: UnitLabels | None = field(default=None, compare=False)
    # None if no other state ties with this one, and empty if it isn't known.
    _ties: tuple[StateSpecification, ...] | None = field(default=(), compare=False)

    def __post_init__(self) -> None:
        state, value = self.runner_up_state, self.runner_up_intrinsic_specification
        set_fields(
            self,
            state=state_indices(self.state),
            intrinsic_specification=float(self.intrinsic_specification),
            runner_up_state=None if state is None else state_indices(state),
            runner_up_intrinsic_specification=None if value is None else float(value),
        )

    def set_ties(self, ties: Iterable[StateSpecification]) -> None:
        """Record the states that tie with this one.

        Parameters
        ----------
        ties : Iterable[StateSpecification]
            All the tied states, including this one.
        """
        ties = tuple(ties)
        # An object that refers to itself would stay in memory for longer.
        set_fields(self, _ties=None if ties == (self,) else ties)

    def set_unit_labels(self, labels: UnitLabels) -> None:
        """Give labels to the units of this state and of the states tied with it.

        Labels that are already there are kept.

        Parameters
        ----------
        labels : UnitLabels
            The labels of the units.
        """
        for tie in (self, *self.ties):
            if tie.unit_labels is None:
                set_fields(tie, unit_labels=labels)

    @property
    def purview_label(self) -> str:
        """The labels of the purview, showing the state specified for each unit.

        A unit is in upper case if its state is 1 (ON) and in lower case if it is
        0 (OFF); see :meth:`pyphi.labels.UnitLabels.label_string`. Without
        labels, the unit indices take their place.
        """
        return fmt.fmt_units(self.purview, self.unit_labels, self.state)

    @property
    def ties(self) -> tuple[StateSpecification, ...]:
        """All the states with the greatest intrinsic specification, this one included.

        A state stays in this list even if a later rule, such as comparing φₛ,
        chose between them. It is empty for a specification created by hand.
        """
        return (self,) if self._ties is None else self._ties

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
        rows = []
        for kind, rep in (
            ("repertoire", self.repertoire),
            ("unconstrained", self.unconstrained_repertoire),
        ):
            rows.extend(
                distribution_rows(
                    self.direction, kind, self.purview, rep, self.unit_labels
                )
            )
        return records_to_frame(rows, columns=_DISTRIBUTION_COLUMNS)


class DistinctionPhiNormalizationRegistry(Registry):
    """The rules for normalizing the φ of a mechanism over a partition.

    ``config.formalism.iit.distinction_phi_normalization`` names the one in use. Each is
    a function with the parameters of :func:`normalization_factor`.
    """

    desc = "functions for normalizing distinction φ values"


distinction_phi_normalizations = DistinctionPhiNormalizationRegistry()


@distinction_phi_normalizations.register("NONE")
def _no_normalization(*_: Any) -> float:
    return 1.0


@distinction_phi_normalizations.register("NUM_CONNECTIONS_CUT")
def _num_connections_cut(
    partition: _PartitionBase,
    alphabet_sizes: Sequence[int] | None,
    direction: Direction | None,
) -> float:
    return partition.normalization_factor(alphabet_sizes, direction)


def normalization_factor(
    partition: _PartitionBase,
    alphabet_sizes: Sequence[int] | None = None,
    direction: Direction | None = None,
) -> float:
    """Return the number by which a mechanism's φ is multiplied to compare partitions.

    Parameters
    ----------
    partition : JointPartition
        A partition of the mechanism and the purview.
    alphabet_sizes : Sequence[int], optional
        The number of states of each unit, indexed by unit index. By default every unit
        is taken to be binary.
    direction : Direction, optional
        ``Direction.CAUSE`` or ``Direction.EFFECT``. Needed with ``alphabet_sizes``.

    Returns
    -------
    float
        1 divided by ``partition.max_possible_phi(alphabet_sizes, direction)``, or 1 if
        ``config.formalism.iit.distinction_phi_normalization`` is ``"NONE"``.
    """
    rule = config.formalism.iit.distinction_phi_normalization
    return distinction_phi_normalizations[rule](partition, alphabet_sizes, direction)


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

    def _to_pandas(self):
        frames = [
            spec.to_pandas() for spec in (self.cause, self.effect) if spec is not None
        ]
        if not frames:
            return records_to_frame([], columns=_DISTRIBUTION_COLUMNS)
        import pandas as pd

        return pd.concat(frames, ignore_index=True)
