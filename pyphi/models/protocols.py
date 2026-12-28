# pyright: strict
"""What the results of all formalisms have in common.

These protocols list the attributes that code can rely on for a result of any
version of the theory. ``isinstance()`` works with them, but checks only that
the attributes exist. For the attributes of one version, such as
``normalized_phi`` under IIT 4.0, see its result class.
"""

from __future__ import annotations

from typing import Any
from typing import Protocol
from typing import runtime_checkable


@runtime_checkable
class SIAInterface(Protocol):
    """What every system irreducibility analysis has.

    :class:`pyphi.formalism.iit4.SystemIrreducibilityAnalysis` and
    :class:`pyphi.models.sia.IIT3SystemIrreducibilityAnalysis` satisfy it. A null
    analysis, with φₛ = 0, is false in a boolean test.

    Attributes
    ----------
    phi : float
        φₛ, the system integrated information, or Φ under IIT 3.0.
    partition : DirectedSetPartition or other partition
        The minimum partition.
    current_state : tuple[int, ...] or None
        The current state of the system's units.
    unit_indices : tuple[int, ...] or None
        The indices of the system's units.
    unit_labels : UnitLabels or None
        Their labels.
    config : ConfigSnapshot or None
        The settings used for the computation.
    """

    phi: Any
    partition: Any
    current_state: tuple[int, ...] | None
    unit_indices: tuple[int, ...] | None
    unit_labels: Any
    config: Any

    def order_by(self) -> Any:
        """Return the values that comparison operators use."""
        ...

    def __bool__(self) -> bool: ...


@runtime_checkable
class CauseEffectStructureInterface(Protocol):
    """What every cause-effect structure has.

    :class:`pyphi.models.ces.CauseEffectStructure` satisfies it, and is used for
    both IIT 4.0 and IIT 3.0.

    Attributes
    ----------
    sia : SIAInterface
        The irreducibility analysis of the system.
    distinctions : Distinctions
        The distinctions.
    relations : Relations
        The relations among them. IIT 3.0 has none.
    config : ConfigSnapshot or None
        The settings used for the computation.
    """

    sia: SIAInterface
    distinctions: Any
    relations: Any
    config: Any


@runtime_checkable
class AcSIAInterface(Protocol):
    """What every irreducibility analysis of a transition has.

    :class:`pyphi.models.actual_causation.AcSystemIrreducibilityAnalysis` satisfies
    it, and describes the attributes in more detail.

    Attributes
    ----------
    alpha : float
        𝒜, the irreducibility of the causal account.
    direction : Direction
        The direction or directions of the causal links.
    account : Account
        The causal links of the transition.
    partitioned_account : Account
        The causal links under the partition.
    partition : DirectedJointPartition
        The minimum information partition.
    before_state : tuple[int, ...]
        The state of the substrate before the transition.
    after_state : tuple[int, ...]
        The state of the substrate after the transition.
    unit_indices : tuple[int, ...] or None
        The indices of all units in the transition.
    cause_indices : tuple[int, ...] or None
        The indices of the units considered as causes.
    effect_indices : tuple[int, ...] or None
        The indices of the units considered as effects.
    unit_labels : UnitLabels or None
        The labels of the units.
    config : ConfigSnapshot or None
        The settings used for the computation.
    """

    alpha: Any
    direction: Any
    account: Any
    partitioned_account: Any
    partition: Any
    before_state: tuple[int, ...]
    after_state: tuple[int, ...]
    unit_indices: tuple[int, ...] | None
    cause_indices: tuple[int, ...] | None
    effect_indices: tuple[int, ...] | None
    unit_labels: Any
    config: Any
