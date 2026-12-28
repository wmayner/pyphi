# pyright: strict
"""What the objects that PyPhi exchanges with your own code must provide.

:class:`MechanismPartitionScheme` and :class:`SystemPartitionScheme` describe the
functions that generate partitions, and :class:`MechanismPartition` and
:class:`SystemPartitionLike` the partitions themselves. Read them if you write
your own set of partitions; the registries that take them are in
:mod:`pyphi.partition`. The same for measures is in :mod:`pyphi.measures.protocols`,
and for versions of IIT in :mod:`pyphi.formalism.base`.

Each class here is a :class:`typing.Protocol`: an object conforms by having the
members listed, without inheriting from the class.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any
from typing import Protocol
from typing import runtime_checkable

__all__ = [
    "MechanismPartition",
    "MechanismPartitionScheme",
    "SystemPartitionLike",
    "SystemPartitionScheme",
]


# =============================================================================
# Partitions
# =============================================================================
@runtime_checkable
class MechanismPartition(Protocol):
    """A partition of a mechanism and its purview.

    Iterating over it gives its parts, each a
    :class:`~pyphi.models.partitions.Part`. The partitions that PyPhi generates are
    of the class :class:`~pyphi.models.partitions.JointPartition` or one of its
    subclasses. They are used to compute the φ of distinctions (Albantakis et al.
    2023, Eq. 38). Partitions of a system are different; see
    :class:`SystemPartitionLike`.

    Attributes
    ----------
    mechanism : tuple[int, ...]
        The unit indices of the mechanism.
    purview : tuple[int, ...]
        The unit indices of the purview.
    """

    mechanism: Any
    purview: Any

    def __iter__(self) -> Any: ...

    def __len__(self) -> int: ...


@runtime_checkable
class SystemPartitionLike(Protocol):
    """A partition of a system, which cuts some of the connections among its units.

    The partitions that PyPhi generates are
    :class:`~pyphi.models.partitions.DirectedBipartition`,
    :class:`~pyphi.models.partitions.DirectedSetPartition` and
    :class:`~pyphi.models.partitions.EdgeCut` objects. They are used to compute φₛ, or
    Φ in IIT 3.0.
    """

    def cut_matrix(self, n: int) -> Any:
        """Return the connections that are cut, as a matrix.

        Parameters
        ----------
        n : int
            The number of units in the substrate.

        Returns
        -------
        numpy.ndarray
            An ``n`` × ``n`` matrix. Entry ``[a, b]`` is 1 if the connection from unit
            ``a`` to unit ``b`` is cut, and 0 otherwise.
        """
        ...

    @property
    def indices(self) -> tuple[int, ...]:
        """The indices of the units that the partition divides."""
        ...


# =============================================================================
# Partition schemes
# =============================================================================
class MechanismPartitionScheme(Protocol):
    """A function that generates the partitions of a mechanism and its purview.

    The minimum partition is the one of these that makes the least difference.
    Register your own in :data:`pyphi.partition.partition_types`;
    :class:`~pyphi.partition.PartitionRegistry` has an example.
    """

    def __call__(
        self,
        mechanism: Any,
        purview: Any,
        unit_labels: Any = None,
    ) -> Iterable[MechanismPartition]:
        """Return or yield the partitions.

        Parameters
        ----------
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.
        purview : tuple[int, ...]
            The unit indices of the purview.
        unit_labels : UnitLabels, optional
            Labels for displaying the partitions.
        """
        ...


class SystemPartitionScheme(Protocol):
    """A function that generates the partitions of a system.

    The minimum partition is the one of these that makes the least difference.
    Register your own in :data:`pyphi.partition.system_partition_types`;
    :class:`~pyphi.partition.SystemPartitionRegistry` has an example.
    """

    def __call__(
        self,
        nodes: Any,
        unit_labels: Any = None,
    ) -> Iterable[SystemPartitionLike]:
        """Return or yield the partitions.

        Parameters
        ----------
        nodes : tuple[int, ...]
            The unit indices of the system.
        unit_labels : UnitLabels, optional
            Labels for displaying the partitions.
        """
        ...
