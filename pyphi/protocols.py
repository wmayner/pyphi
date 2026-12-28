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

from collections.abc import Callable
from collections.abc import Iterable
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
from typing import runtime_checkable

if TYPE_CHECKING:
    from pyphi.direction import Direction

__all__ = [
    "PUBLIC_SYSTEM_ATTRS",
    "DistanceMetric",
    "MechanismPartition",
    "MechanismPartitionScheme",
    "RepertoireProvider",
    "SystemInternalInterface",
    "SystemPartitionLike",
    "SystemPartitionScheme",
    "SystemPublicInterface",
]


# =============================================================================
# Distance metrics
# =============================================================================
@runtime_checkable
class DistanceMetric(Protocol):
    """A function that compares two probability distributions.

    The first two arguments are the distributions. PyPhi itself describes its measures
    by the more specific classes in :mod:`pyphi.measures.protocols`, which the
    registries of measures use.
    """

    def __call__(self, p: Any, q: Any, *args: Any, **kwargs: Any) -> Any: ...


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
@runtime_checkable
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


@runtime_checkable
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


# =============================================================================
# System public surface
# =============================================================================
PUBLIC_SYSTEM_ATTRS: frozenset[str] = frozenset(
    {
        # Construction-time attributes
        "cause_marginal",
        "cm",
        "partition",
        "effect_marginal",
        "external_indices",
        "background_conditioning",
        "background_state",
        "substrate",
        "unit_indices",
        "subset",
        "unit_labels",
        "units",
        "proper_cause_marginal",
        "proper_cm",
        "proper_effect_marginal",
        "state",
        # Properties
        "connectivity_matrix",
        "fingerprint",
        "partition_indices",
        "partitioned_mechanisms",
        "partition_unit_labels",
        "is_partitioned",
        "null_distinction",
        "proper_state",
        "size",
        "tpm_size",
        # Repertoire computation
        "cause_repertoire",
        "effect_repertoire",
        "repertoire",
        "partitioned_repertoire",
        "unconstrained_cause_repertoire",
        "unconstrained_effect_repertoire",
        "unconstrained_repertoire",
        "expand_cause_repertoire",
        "expand_effect_repertoire",
        "expand_repertoire",
        "forward_cause_repertoire",
        "forward_effect_repertoire",
        "forward_repertoire",
        "forward_cause_probability",
        "forward_effect_probability",
        "forward_probability",
        "unconstrained_forward_cause_repertoire",
        "unconstrained_forward_effect_repertoire",
        "unconstrained_forward_repertoire",
        # Mechanism-level info (kernel)
        "cause_info",
        "effect_info",
        "cause_effect_info",
        "intrinsic_specification",
        # Formalism-level convenience dispatchers
        "sia",
        "ces",
        "distinctions",
        "find_mip",
        "cause_mip",
        "effect_mip",
        "phi_cause_mip",
        "phi_effect_mip",
        "phi",
        "find_mice",
        "mic",
        "mie",
        "phi_max",
        "distinction",
        "all_distinctions",
        "evaluate_partition",
        # Utilities
        "apply_partition",
        "from_indices",
        "inactivate",
        "potential_purviews",
        "indices2units",
        "cache_info",
        "clear_caches",
        "plot",
        "to_networkx",
        # Labeled export (ToPandasMixin)
        "to_pandas",
        # Serialization (Serializable mixin)
        "save",
        "load",
    }
)
"""The names of the public attributes and methods of :class:`~pyphi.system.System`.

``test/test_system_surface.py`` fails if this set and the class differ."""


@runtime_checkable
class RepertoireProvider(Protocol):
    """An object that can compute repertoires, such as a system.

    This is all that a rule for partitioned repertoires in actual causation needs (see
    :mod:`pyphi.formalism.actual_causation.compute`). It is given a
    :class:`~pyphi.actual.TransitionSystem`.
    """

    def repertoire(
        self, direction: Direction, mechanism: tuple[int, ...], purview: tuple[int, ...]
    ) -> Any:
        """Return the repertoire of a mechanism over a purview.

        Parameters
        ----------
        direction : Direction
            ``Direction.CAUSE`` or ``Direction.EFFECT``.
        mechanism : tuple[int, ...]
            The unit indices of the mechanism.
        purview : tuple[int, ...]
            The unit indices of the purview.

        Returns
        -------
        numpy.ndarray
            The distribution over the states of the purview.
        """
        ...


@runtime_checkable
class SystemPublicInterface(Protocol):
    """The public attributes and methods of :class:`~pyphi.system.System`.

    It has the same names as :data:`PUBLIC_SYSTEM_ATTRS`, so that a type checker can
    check code that uses only these. See :class:`~pyphi.system.System` for what they
    do.
    """

    # Construction-time attributes
    cause_marginal: Any
    cm: Any
    partition: Any
    effect_marginal: Any
    external_indices: Any
    background_conditioning: Any
    background_state: Any
    substrate: Any
    unit_indices: Any
    subset: Any
    unit_labels: Any
    units: Any
    proper_cause_marginal: Any
    proper_cm: Any
    proper_effect_marginal: Any
    state: Any
    # Properties
    connectivity_matrix: Any
    fingerprint: str
    partition_indices: Any
    partitioned_mechanisms: Any
    partition_unit_labels: Any
    is_partitioned: Any
    null_distinction: Any
    proper_state: Any
    size: Any
    tpm_size: Any
    # Repertoire computation (callables)
    cause_repertoire: Callable[..., Any]
    effect_repertoire: Callable[..., Any]
    repertoire: Callable[..., Any]
    partitioned_repertoire: Callable[..., Any]
    unconstrained_cause_repertoire: Callable[..., Any]
    unconstrained_effect_repertoire: Callable[..., Any]
    unconstrained_repertoire: Callable[..., Any]
    expand_cause_repertoire: Callable[..., Any]
    expand_effect_repertoire: Callable[..., Any]
    expand_repertoire: Callable[..., Any]
    forward_cause_repertoire: Callable[..., Any]
    forward_effect_repertoire: Callable[..., Any]
    forward_repertoire: Callable[..., Any]
    forward_cause_probability: Callable[..., Any]
    forward_effect_probability: Callable[..., Any]
    forward_probability: Callable[..., Any]
    unconstrained_forward_cause_repertoire: Callable[..., Any]
    unconstrained_forward_effect_repertoire: Callable[..., Any]
    unconstrained_forward_repertoire: Callable[..., Any]
    # Mechanism-level info (kernel)
    cause_info: Callable[..., Any]
    effect_info: Callable[..., Any]
    cause_effect_info: Callable[..., Any]
    intrinsic_specification: Callable[..., Any]
    # Formalism-level convenience dispatchers
    sia: Callable[..., Any]
    ces: Callable[..., Any]
    distinctions: Callable[..., Any]
    find_mip: Callable[..., Any]
    cause_mip: Callable[..., Any]
    effect_mip: Callable[..., Any]
    phi_cause_mip: Callable[..., Any]
    phi_effect_mip: Callable[..., Any]
    phi: Callable[..., Any]
    find_mice: Callable[..., Any]
    mic: Callable[..., Any]
    mie: Callable[..., Any]
    phi_max: Callable[..., Any]
    distinction: Callable[..., Any]
    all_distinctions: Callable[..., Any]
    evaluate_partition: Callable[..., Any]
    # Utilities
    apply_partition: Callable[..., Any]
    from_indices: Callable[..., Any]
    inactivate: Callable[..., Any]
    potential_purviews: Callable[..., Any]
    indices2units: Callable[..., Any]
    cache_info: Callable[..., Any]
    clear_caches: Callable[..., Any]
    plot: Callable[..., Any]
    to_networkx: Callable[..., Any]
    # Labeled export (ToPandasMixin)
    to_pandas: Callable[..., Any]
    # Serialization (Serializable mixin)
    save: Callable[..., Any]
    load: Callable[..., Any]


class SystemInternalInterface(Protocol):
    """Members of a system for the single steps of an analysis, such as ``find_mip``.

    All of them are also in :class:`SystemPublicInterface`. For a complete analysis,
    use ``system.sia()``, ``system.distinctions()`` or ``system.ces()``.
    """

    cause_info: Callable[..., Any]
    cause_mip: Callable[..., Any]
    distinction: Callable[..., Any]
    effect_info: Callable[..., Any]
    effect_mip: Callable[..., Any]
    find_mice: Callable[..., Any]
    find_mip: Callable[..., Any]
    forward_cause_probability: Callable[..., Any]
    forward_effect_probability: Callable[..., Any]
    forward_probability: Callable[..., Any]
    indices2units: Callable[..., Any]
    phi_cause_mip: Callable[..., Any]
    phi_effect_mip: Callable[..., Any]
    phi_max: Callable[..., Any]
    potential_purviews: Callable[..., Any]
    proper_cause_marginal: Any
    proper_effect_marginal: Any
    tpm_size: Any
    unconstrained_cause_repertoire: Callable[..., Any]
    unconstrained_effect_repertoire: Callable[..., Any]
    unconstrained_forward_cause_repertoire: Callable[..., Any]
    unconstrained_forward_effect_repertoire: Callable[..., Any]
    unconstrained_forward_repertoire: Callable[..., Any]
    unconstrained_repertoire: Callable[..., Any]
