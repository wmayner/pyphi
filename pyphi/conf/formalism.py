"""The options that define how φ, Φ and α are computed.

- :class:`IITConfig`: the options of integrated information theory, in
  ``pyphi.config.formalism.iit``.
- :class:`ActualCausationConfig`: the options of actual causation, in
  ``pyphi.config.formalism.actual_causation``.
- :class:`FormalismConfig`: both, in ``pyphi.config.formalism``.

A change to one of these options can change results. See :doc:`/howto/configure`
for how to set options, and :doc:`/howto/earlier-versions` for how to compute
with an earlier version of IIT.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field

from pyphi.conf._helpers import read_only
from pyphi.conf._helpers import yaml_repr
from pyphi.exceptions import ConfigurationError

_VALID_BACKGROUND_CONDITIONING = frozenset(
    {"CAUSAL_MARGINALIZATION", "CONDITION_CURRENT_STATE"}
)
_VALID_MIP_SEARCH = frozenset({"EXACT", "UPPER_BOUND"})

_IIT_SEQ_FIELDS = (
    "purview_state_tie_resolution",
    "mechanism_partition_tie_resolution",
    "purview_tie_resolution",
    "system_partition_tie_resolution",
)
_IIT_BOOL_FIELDS = (
    "assume_partitions_cannot_create_new_concepts",
    "system_partition_include_total",
    "shortcircuit_partitions",
    "shortcircuit_distinctions",
    "single_micro_units_with_selfloops_have_phi",
)


@read_only
@dataclass(frozen=True)
class IITConfig:
    """The options that define how φ and Φ are computed.

    They choose the version of IIT, the measures and partitions that it uses,
    and how ties are resolved. Read an option by its name, as in
    ``pyphi.config.system_phi_measure``, or in this group,
    ``pyphi.config.formalism.iit``.

    Each version of IIT needs its own values for several of these options, so
    change the version with a preset, which sets all of them together::

        with pyphi.config.override(**pyphi.iit4_2023):
            analysis = pyphi.analyze(substrate, state)

    :func:`pyphi.analyze` and similar functions also accept a version, as in
    ``formalism="IIT_4_0_2023"``. A preset replaces every value here except
    ``relation_computation``, which does not affect results. To compute with one
    option of a version changed, write that option after the preset in the same
    ``override``.

    ``version`` and ``mechanism_partition_scheme`` are also the names of options
    of actual causation, so they are set by their path, as in
    ``pyphi.config["iit.mechanism_partition_scheme"] = "WEDGE_TRIPARTITION"``.

    See :doc:`/reference/configuration` for what each option does.
    """

    version: str = "IIT_4_0_2026"
    """Which version of IIT to use. ``"IIT_4_0_2026"`` (default) is that of
    Albantakis et al. (2023) with the intrinsic-information requirement of
    Mayner et al. (2026), ``"IIT_4_0_2023"`` is that of Albantakis et al.
    (2023), and ``"IIT_3_0"`` is that of Oizumi et al. (2014). Change it with a
    preset (``pyphi.iit4_2026``, ``pyphi.iit4_2023`` or ``pyphi.iit3``) or with
    the ``formalism`` argument of :func:`pyphi.analyze`. These also set the
    other options that the version needs. Setting this option by itself raises
    an error, because the measures would not match the version."""
    mechanism_phi_measure: str = "GENERALIZED_INTRINSIC_DIFFERENCE"
    """The measure that compares a mechanism's repertoire with its partitioned
    repertoire, which gives the φ of a distinction. IIT 4.0 accepts only
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` (default). IIT 3.0 accepts ``"EMD"``
    (the earth mover's distance of Oizumi et al. 2014, set by the ``iit3``
    preset), ``"KLD"``, ``"L1"``, ``"ENTROPY_DIFFERENCE"``, ``"ID"``, ``"AID"``,
    ``"PSQ2"`` and ``"MP2Q"``. :mod:`pyphi.measures.distribution` describes
    them."""
    system_phi_measure: str = "INTRINSIC_INFORMATION"
    """How φₛ is computed under IIT 4.0. ``"INTRINSIC_INFORMATION"`` (default)
    gives φₛ = min(φ_c, φ_e, ii(s)), which includes the intrinsic-information
    requirement (Mayner et al. 2026, Eq. 23).
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` gives φₛ = min(φ_c, φ_e), the
    definition of 2023. The value has to match ``version``, so change both with
    a preset. IIT 3.0 does not use this option."""
    specification_measure: str = "GENERALIZED_INTRINSIC_DIFFERENCE"
    """The measure that chooses the specified state of a system, or of a
    mechanism's purview, under IIT 4.0: the state with the largest value.
    ``"GENERALIZED_INTRINSIC_DIFFERENCE"`` (default, also accepted as
    ``"INTRINSIC_SPECIFICATION"``) uses the state's intrinsic specification.
    ``"INTRINSIC_INFORMATION"`` uses the smaller of its intrinsic specification
    and its intrinsic differentiation. IIT 3.0 does not use this option."""
    ces_measure: str = "SUM_SMALL_PHI"
    """How IIT 3.0 compares the cause-effect structure of a system with that of the
    partitioned system, which gives the system's Φ. ``"SUM_SMALL_PHI"``
    (default) is the absolute difference between their summed φ (Gomez et al. 2021).
    ``"EMD"`` is the earth mover's distance of Oizumi et al. (2014), set by the
    ``iit3`` preset. IIT 4.0 does not use this option and accepts only the
    default."""
    mechanism_partition_scheme: str = "JOINT_PARTITION_ALL"
    """The partitions of a mechanism and its purview that are compared to find the
    minimum partition. ``"JOINT_PARTITION_ALL"`` (default, the IIT 4.0
    definition) divides them into any number of parts. ``"JOINT_BIPARTITION"``
    (the IIT 3.0 definition, set by the ``iit3`` preset) divides them into two.
    ``"WEDGE_TRIPARTITION"`` divides the mechanism into two and can also cut off
    a part of the purview from both. :mod:`pyphi.partition` shows how to add a
    scheme."""
    system_partition_scheme: str = "DIRECTED_SET_PARTITION"
    """The partitions of a system that are compared to find the minimum partition.
    ``"DIRECTED_SET_PARTITION"`` (default, the IIT 4.0 definition) divides the
    units into any number of parts and cuts the inputs of each part, its
    outputs, or both. ``"DIRECTED_BIPARTITION"`` (the IIT 3.0 definition, set by
    the ``iit3`` preset) cuts all connections from one part to the rest, and
    ``"DIRECTED_BIPARTITION_CUT_ONE"`` does so only where one side is a single
    unit. IIT 3.0 accepts these two. The others are
    ``"DIRECTED_BIPARTITION_SEQUENTIAL"``, ``"EDGE_CUT_ALL"`` and
    ``"EDGE_CUT_BIDIRECTIONAL"``. Under IIT 4.0, φₛ follows the published
    definition only with the default scheme. :mod:`pyphi.partition` describes
    each scheme and shows how to add one."""
    system_partition_include_total: bool = False
    """Whether ``"DIRECTED_SET_PARTITION"`` also includes the partition that cuts
    every connection, even those from a unit to itself (default ``False``). For
    a system of one unit it always does, because there is no other partition."""
    mip_search: str = "EXACT"
    """How the minimum partition of a system is searched for under IIT 4.0.
    ``"EXACT"`` (default) finds the minimum over every partition of the scheme.
    ``"UPPER_BOUND"`` is for systems that are too large for that. It evaluates
    only the partitions that a faster search comes across, and can miss the
    minimum. ``sia.partition_margin`` is then ``None``, and
    ``sia.partition_score`` is an upper bound on the smallest normalized φ for the
    specified state, before the intrinsic-information requirement; ``sia.phi``
    itself is not a bound. Systems of up to 12 units are searched exactly in any
    case, because that takes no longer, and so are mechanisms. See :doc:`the guide
    to large systems </howto/large-systems>`."""
    distinction_phi_normalization: str = "NUM_CONNECTIONS_CUT"
    """What the φ of a mechanism over each partition is divided by when partitions
    are compared to find the minimum. ``"NUM_CONNECTIONS_CUT"`` (default) is the
    largest φ possible over the partition, whatever the TPM, as in IIT 4.0
    (Albantakis et al. 2023, Eq. 43). For binary units this is the number of
    connections that the partition cuts. In general, a connection from a unit
    with k states counts as log₂ k. ``"NONE"`` compares φ itself, and is set by
    the ``iit3`` preset. The reported φ is not normalized. Other rules can be
    registered in
    ``pyphi.models.state_specification.distinction_phi_normalizations``."""
    background_conditioning: str = "CAUSAL_MARGINALIZATION"
    """How the units outside a system (its background) are treated in the system's
    cause repertoires. ``"CAUSAL_MARGINALIZATION"`` (default, the IIT 4.0
    definition) averages over their past states, weighted by the probability of
    each given the current state of the substrate (Albantakis et al. 2023, Eq.
    4). ``"CONDITION_CURRENT_STATE"`` keeps them in their current state, which
    is the convention of PyPhi 1.x; the ``iit3`` preset sets it, and IIT 3.0
    accepts no other. In effect repertoires the background is always in its
    current state. This option has no effect on a system that is the whole
    substrate, which has no background, nor in actual causation and in
    :meth:`.PerceptualSystem.perceptions`, which hold the background in a given
    state."""
    relation_computation: str = "ANALYTICAL"
    """How the relations of a Φ-structure are computed. ``"ANALYTICAL"`` (default)
    finds their number and their summed φ with a formula, so single relations
    cannot be listed. ``"CONCRETE"`` lists every relation, which can take time
    and memory that grow exponentially with the number of distinctions. Both
    give the same Φ, so a preset leaves this option as it is. Others can be
    registered in ``pyphi.relations.relation_computations``. See
    :mod:`pyphi.relations`."""
    assume_partitions_cannot_create_new_concepts: bool = False
    """Whether IIT 3.0 looks for the concepts of a partitioned system only among
    the mechanisms that specify one in the intact system (default ``False``).
    ``True`` is faster, but misses the concepts that a partition creates, which
    can change Φ."""
    shortcircuit_partitions: bool = True
    """Whether the search for the minimum partition of a system or a mechanism can
    stop as soon as φ is known to be 0 (default ``True``). For a given specified
    state φ is the same either way. When it is 0, a search that stopped early
    can report another partition and another ``signed_phi``, and has no
    ``partition_margin``. With ``False``, the search always goes on until the
    margin is known, and for a system it reports the partition with the lowest
    value. For a mechanism, it can report any partition over which φ isn't
    positive, unless ``mechanism_partition_tie_resolution`` contains
    ``"SIGNED_NORMALIZED_PHI"``. In actual causation, this is about the partitions of a
    transition, and about 𝒜. The search for a system's Φ under IIT 3.0 has its own rules
    for stopping early, which this option does not change. See :doc:`the guide to ties
    </howto/tie-breaking>`."""
    shortcircuit_distinctions: bool = True
    """Whether to skip the rest of the search for a mechanism's cause and effect
    once one of them is known to have φ = 0 (default ``True``). The mechanism
    then specifies no distinction whatever the other one is, so cause-effect
    structures are the same either way. With ``False``, both sides are computed
    for every mechanism, which is useful for examining one that specifies no
    distinction."""
    single_micro_units_with_selfloops_have_phi: bool = True
    """Whether a system of one unit that has a connection to itself can have
    positive φₛ (default ``True``). ``False`` defines its φₛ as 0, which is the
    convention of PyPhi 1.x and is set by the ``iit3`` preset. A single unit
    without such a connection has φₛ = 0 in any case."""
    purview_state_tie_resolution: str | Sequence[str] = "PHI"
    """How to choose when several states of a purview tie as the one that a
    mechanism specifies, under IIT 4.0. The value is the name of a rule, or a
    list of names that are applied in order, each keeping the states with the
    largest value. ``"PHI"`` (default) keeps those with the largest φ. If
    several remain, the result records them all. The rules are ``"PHI"``,
    ``"NORMALIZED_PHI"``, ``"SIGNED_NORMALIZED_PHI"``, ``"PURVIEW_SIZE"``,
    ``"PARTITION_LEX"``, and ``"NEGATIVE_PHI"``, ``"NEGATIVE_NORMALIZED_PHI"``
    and ``"NEGATIVE_PURVIEW_SIZE"``, which reverse the order. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    mechanism_partition_tie_resolution: Sequence[str] = field(
        default_factory=lambda: ("NORMALIZED_PHI", "NEGATIVE_PHI")
    )
    """How the minimum partition of a mechanism is chosen. The value is a list of
    rules that are applied in order, each keeping the partitions with the
    smallest value. The default, ``("NORMALIZED_PHI", "NEGATIVE_PHI")``, keeps
    those with the smallest normalized φ, and among them those with the largest
    φ. The ``iit3`` preset uses ``("PHI", "PARTITION_LEX")``. The names are
    those of ``purview_state_tie_resolution``, but φ is that over the partition with the
    smallest value, so the first has to be ``"NORMALIZED_PHI"``,
    ``"SIGNED_NORMALIZED_PHI"`` or ``"PHI"``. See
    :doc:`the guide to ties </howto/tie-breaking>`."""
    purview_tie_resolution: str | Sequence[str] = "PHI"
    """How the purview of a mechanism's cause or effect is chosen. The value is a
    rule, or a list of rules that are applied in order, each keeping the
    purviews with the largest value. The default, ``"PHI"``, keeps those with
    the largest φ, and the result records every purview that ties. The ``iit3``
    preset uses ``("PHI", "PURVIEW_SIZE")``, which then keeps the largest
    purview, as in PyPhi 1.x. The names are those of ``purview_state_tie_resolution``.
    See :doc:`the guide to ties </howto/tie-breaking>`."""
    system_partition_tie_resolution: Sequence[str] = field(
        default_factory=lambda: (
            "NORMALIZED_PHI",
            "SIGNED_NORMALIZED_PHI",
            "NEGATIVE_PHI",
            "PARTITION_LEX",
        )
    )
    """How the minimum partition of a system is chosen. The value is a list of
    rules that are applied in order, each keeping the partitions with the
    smallest value. The default is
    ``("NORMALIZED_PHI", "SIGNED_NORMALIZED_PHI", "NEGATIVE_PHI", "PARTITION_LEX")``.
    It keeps the partitions with the smallest normalized φ; then, among those
    where φ is 0, the ones with the lowest value before negative values are
    replaced by 0; then the ones with the largest φ; and then the first in an
    order that does not depend on how the units are numbered. Under IIT 4.0, two
    values are equal if they differ by no more than the rounding of the stored
    probabilities can explain, whatever ``precision`` is, and a φ of exactly 0
    never equals a positive one. The ``iit3`` preset uses
    ``("PHI", "PARTITION_LEX")``. The names are those of
    ``purview_state_tie_resolution``, without the two for the size of a purview, and
    the first has to be one of those for ``mechanism_partition_tie_resolution``. IIT 3.0
    accepts only ``"PHI"`` and ``"PARTITION_LEX"`` of them. See
    :doc:`the guide to ties </howto/tie-breaking>`."""

    __repr__ = yaml_repr

    def __post_init__(self) -> None:
        # A frozen config must not share mutable containers with callers,
        # presets, or snapshots; sequence-valued fields are stored as tuples.
        for name in _IIT_SEQ_FIELDS:
            value = getattr(self, name)
            if type(value) is list:
                object.__setattr__(self, name, tuple(value))
        for name in _IIT_BOOL_FIELDS:
            value = getattr(self, name)
            if type(value) is not bool:
                raise ValueError(f"{name} must be bool; got {type(value).__name__}")
        if (
            type(self.background_conditioning) is not str
            or self.background_conditioning not in _VALID_BACKGROUND_CONDITIONING
        ):
            raise ConfigurationError(
                f"formalism.iit.background_conditioning="
                f"{self.background_conditioning!r} is not one of "
                f"{sorted(_VALID_BACKGROUND_CONDITIONING)}."
            )
        if type(self.mip_search) is not str or self.mip_search not in _VALID_MIP_SEARCH:
            raise ConfigurationError(
                f"formalism.iit.mip_search={self.mip_search!r} is not one of "
                f"{sorted(_VALID_MIP_SEARCH)}."
            )


@read_only
@dataclass(frozen=True)
class ActualCausationConfig:
    """The options that define how actual causation is computed.

    They choose the measure of causal strength α and the partitions that
    :mod:`pyphi.actual` uses. The defaults are the definitions of Albantakis et
    al. (2019). They do not affect φ or Φ. Read them in
    ``pyphi.config.formalism.actual_causation``, and set them on
    ``pyphi.config``::

        with pyphi.config.override(actual_causation_measure="WPMI"):
            account = pyphi.actual.account(transition)

    ``mechanism_partition_scheme`` is also the name of an option of IIT, so it is
    set by its path, as in
    ``pyphi.config["actual_causation.mechanism_partition_scheme"]``.

    See :doc:`/reference/configuration` for what each option does.
    """

    actual_causation_measure: str = "PMI"
    """The measure that gives the strength α of a causal link. ``"PMI"`` (default,
    the published definition) is log₂(p / q), where p is the probability that an
    occurrence gives to its cause or effect, and q is the same probability under
    the minimum partition. ``"WPMI"`` is the same value multiplied by p."""
    mechanism_partition_scheme: str = "JOINT_PARTITION_ALL"
    """The partitions of an occurrence and its candidate cause or effect that are
    compared to find the minimum partition. ``"JOINT_PARTITION_ALL"`` (default)
    is the published definition (Albantakis et al. 2019, Eq. 7 and Fig. 3B).
    ``"JOINT_BIPARTITION"`` divides them into two. For an occurrence of one
    unit, the published definition allows only the partition that cuts it off
    completely; ``"JOINT_BIPARTITION"`` allows others, which can lower α.
    ``"WEDGE_TRIPARTITION"`` is described in :mod:`pyphi.partition`. The option
    of the same name for IIT is separate."""
    partitioned_repertoire_scheme: str = "PRODUCT"
    """How the probability of an occurrence under a partition is computed.
    ``"PRODUCT"`` (default) multiplies the repertoires of the parts. Others can
    be registered in
    ``pyphi.formalism.actual_causation.compute.partitioned_repertoire_schemes``."""

    __repr__ = yaml_repr


@read_only
@dataclass(frozen=True)
class FormalismConfig:
    """The options that define how φ, Φ and α are computed.

    This is ``pyphi.config.formalism``. It has two groups, one for IIT and one
    for actual causation.
    """

    iit: IITConfig = field(default_factory=IITConfig)
    """The options of integrated information theory."""
    actual_causation: ActualCausationConfig = field(
        default_factory=ActualCausationConfig
    )
    """The options of actual causation."""

    __repr__ = yaml_repr

    def __post_init__(self) -> None:
        if not isinstance(self.iit, IITConfig):
            raise ValueError(f"iit must be IITConfig; got {type(self.iit).__name__}")
        if not isinstance(self.actual_causation, ActualCausationConfig):
            raise ValueError(
                f"actual_causation must be ActualCausationConfig; "
                f"got {type(self.actual_causation).__name__}"
            )
