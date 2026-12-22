# pyright: strict
"""Runtime-checkable Protocols for PyPhi's dispatch points and core abstractions.

Defines the structural contracts that registered measures, partition schemes,
and phi formalisms must satisfy. The corresponding registries
(the typed measure registries in :mod:`pyphi.measures.distribution`,
``pyphi.partition.partition_types``) validate registered objects against
these Protocols at registration time, so wrong-shape registrations fail
at import — not at the bottom of a long phi computation.

Also declares the public-surface contract for ``System`` as
:class:`SystemPublicInterface`.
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
    """Callable that computes a distance between probability distributions.

    The signature varies between metric families:

    - **Distribution metrics** (e.g., ``EMD``, ``KLD``, ``L1``): take two
      repertoires and return a scalar — ``f(p, q) -> float``.
    - **State-aware metrics** (e.g., ``GENERALIZED_INTRINSIC_DIFFERENCE``,
      ``INTRINSIC_INFORMATION``): take additional ``state``, ``selectivity``,
      and partitioned-repertoire arguments and return a scalar or
      ``DistanceResult``.

    The minimum common contract is callability with positional repertoires
    and arbitrary keyword arguments. This Protocol documents that minimum
    shape, and the registry validates registered metrics against it.
    """

    def __call__(self, p: Any, q: Any, *args: Any, **kwargs: Any) -> Any: ...


# =============================================================================
# Partitions
# =============================================================================
@runtime_checkable
class MechanismPartition(Protocol):
    """A partition of a mechanism over a purview.

    Concrete realizations are :class:`pyphi.models.partitions.JointBipartition`,
    :class:`pyphi.models.partitions.JointTripartition`, and the more general
    :class:`pyphi.models.partitions.JointPartition`. The partition exposes the union
    of indices on each side via ``mechanism`` and ``purview`` properties; it
    is iterable over its constituent :class:`pyphi.models.partitions.Part` objects.

    This Protocol distinguishes mechanism-level partitions (the
    "disintegrating" partitions Θ(M, Z) of Albantakis et al. 2023, Eq. 38,
    used by ``System.find_mip`` for distinctions) from system-level directional
    partitions (Eqs. 14-18, used by SIA). The two have different mathematical
    roles and different probability constructions.
    """

    mechanism: Any
    purview: Any

    def __iter__(self) -> Any: ...

    def __len__(self) -> int: ...


@runtime_checkable
class SystemPartitionLike(Protocol):
    """A directional partition of a set of system nodes.

    Concrete realizations are :class:`pyphi.models.partitions.DirectedBipartition`
    (with explicit ``Direction``) and the general
    set-partition variants (:class:`pyphi.models.partitions.EdgeCut`,
    :class:`pyphi.models.partitions.DirectedSetPartition`).

    All system-level partitions expose ``cut_matrix(n)`` for applying the
    cut to a connectivity matrix and ``indices`` for the partitioned nodes.
    """

    def cut_matrix(self, n: int) -> Any: ...

    @property
    def indices(self) -> tuple[int, ...]: ...


# =============================================================================
# Partition schemes
# =============================================================================
@runtime_checkable
class MechanismPartitionScheme(Protocol):
    """Callable that yields mechanism-level partitions of a (mechanism, purview) pair.

    Concrete schemes registered in ``pyphi.partition.partition_types``
    (``BI``, ``TRI``, ``ALL``, etc.) all share this signature. Each yields
    an iterable of :class:`MechanismPartition` instances — concrete types
    are :class:`pyphi.models.partitions.JointBipartition`,
    :class:`pyphi.models.partitions.JointTripartition`, and
    :class:`pyphi.models.partitions.JointPartition` — that the MIP search enumerates.

    Distinct from :class:`SystemPartitionScheme` because mechanism-level
    partitions are over a (mechanism, purview) pair rather than a single
    set of nodes.
    """

    def __call__(
        self,
        mechanism: Any,
        purview: Any,
        unit_labels: Any = None,
    ) -> Iterable[MechanismPartition]: ...


@runtime_checkable
class SystemPartitionScheme(Protocol):
    """Callable that yields the system-level partitions of a set of nodes.

    Concrete schemes registered in
    ``pyphi.partition.system_partition_types``
    (``DIRECTED_BI``, ``SET_UNI/BI``, ``GENERAL``, etc.). Yields
    :class:`SystemPartitionLike` instances.

    Distinct from :class:`MechanismPartitionScheme` because system-level
    partitions are over a single set of nodes rather than a (mechanism,
    purview) pair, and include a ``Direction`` per partition.
    """

    def __call__(
        self,
        nodes: Any,
        unit_labels: Any = None,
    ) -> Iterable[SystemPartitionLike]: ...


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
"""Names that must remain on ``System``'s public surface.

Maintained in lockstep with the class via ``test/test_system_surface.py``,
which fails CI on any drift. Tighten or expand this set deliberately as part
of an explicit refactor; do not let drift accumulate."""


@runtime_checkable
class RepertoireProvider(Protocol):
    """The distribution operation required by a product of partition parts.

    Both a System and a directional TransitionSystem can provide it.
    No IIT-specific mechanism or system analysis is required.
    """

    def repertoire(
        self, direction: Direction, mechanism: tuple[int, ...], purview: tuple[int, ...]
    ) -> Any: ...


@runtime_checkable
class SystemPublicInterface(Protocol):
    """The cross-module contract for ``System``.

    Lists the ``System`` members that other modules in ``pyphi/`` access. Internal-only
    members (callable from inside ``System`` itself but not by external callers) are kept
    on the class but excluded from this Protocol.

    The members are typed ``Any``. The Protocol's role is structural
    conformance and drift detection: the type system enforces that any caller
    annotated against ``SystemPublicInterface`` only touches names that
    ``System`` actually exposes.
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
    """Internal-only members of ``System`` — not part of the cross-module
    contract.

    These names are referenced only from ``System`` itself (and the
    macro/actual-causation modules that subclass it), so they may be renamed,
    restructured, or removed without affecting external callers. They are
    listed here so that additions or removals are intentional rather than
    incidental.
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
