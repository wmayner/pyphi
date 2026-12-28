"""msgspec schema types for serializing PyPhi results.

Each serializable type has one frozen ``msgspec.Struct`` carrying a unique
string ``tag``. ``Schema`` is the tagged union of all of them; msgspec uses the
tag to validate and dispatch on decode. Adding a type means adding its Struct
here and registering its converter in :mod:`pyphi.serialize.convert`.
"""

from typing import Any
from typing import Literal

import msgspec

from pyphi._composition_evidence import CompositionEvidence
from pyphi._composition_evidence import StateTieEvidence


class DirectionSchema(msgspec.Struct, frozen=True, tag="direction"):
    name: str


# --- Simple value types -------------------------------------------------------


class NonFiniteSchema(msgspec.Struct, frozen=True, tag="nonfinite"):
    """A floating-point value with no JSON numeric representation."""

    value: Literal["nan", "inf", "-inf"]


NumberSchema = float | NonFiniteSchema


class DistanceResultSchema(msgspec.Struct, frozen=True, tag="distance_result"):
    value: NumberSchema
    aux: dict[str, Any] = msgspec.field(default_factory=dict)


# A φ value is either a native float or a distance result with auxiliary data;
# the Struct tag distinguishes the latter, so a bare number decodes as a float.
PhiSchema = NumberSchema | DistanceResultSchema


class UnitLabelsSchema(
    msgspec.Struct, frozen=True, tag="unit_labels", omit_defaults=True
):
    labels: tuple[str, ...]
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    # Legacy field name; read on decode, never written.
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET


class NodeLabelsSchema(msgspec.Struct, frozen=True, tag="node_labels"):
    """Legacy v1-v3 tag for :class:`UnitLabelsSchema`; read on decode, never written."""

    labels: tuple[str, ...]
    node_indices: tuple[int, ...]


class NoUnitLabelsSchema(msgspec.Struct, frozen=True, tag="no_unit_labels"):
    """Marker for an object whose ``unit_labels`` was ``None`` at encode time.

    Within a document, a stored ``None`` means "inherit the document's label
    frame"; this marker records that the object genuinely carried no labels,
    so decode does not attach the frame to it.
    """


class NoNodeLabelsSchema(msgspec.Struct, frozen=True, tag="no_node_labels"):
    """Legacy v1-v3 marker for :class:`NoUnitLabelsSchema`; read on decode."""


# A stored per-object ``unit_labels``: the labels themselves, the explicit
# no-labels marker, or ``None`` meaning "inherit the document frame".
UnitLabelsField = (
    UnitLabelsSchema | NodeLabelsSchema | NoUnitLabelsSchema | NoNodeLabelsSchema | None
)


class StateSpecificationSchema(
    msgspec.Struct, frozen=True, tag="state_specification", omit_defaults=True
):
    direction: DirectionSchema
    purview: tuple[int, ...]
    state: tuple[int, ...]
    # A peer inherits the owner's array when its field is None.
    repertoire: bytes | None
    unconstrained_repertoire: bytes | None
    # Tri-state: None = ties never computed; () = computed, no peers (the
    # tie family is just this specification); otherwise the peer tuple.
    tie_peers: tuple["StateSpecificationSchema", ...] | None = ()
    tie_index: int | None = 0
    runner_up_state: tuple[int, ...] | None = None
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    # Always written; absent only from files saved by 2.0.0rc1 to rc3, which
    # use the field names below instead.
    intrinsic_specification: PhiSchema | msgspec.UnsetType = msgspec.UNSET
    runner_up_intrinsic_specification: PhiSchema | None | msgspec.UnsetType = (
        msgspec.UNSET
    )
    # Field names written by 2.0.0rc1 to rc3; read on decode, never written.
    intrinsic_information: PhiSchema | msgspec.UnsetType = msgspec.UNSET
    runner_up_intrinsic_information: PhiSchema | None | msgspec.UnsetType = msgspec.UNSET


class SystemStateSpecificationSchema(
    msgspec.Struct, frozen=True, tag="system_state_specification"
):
    cause: StateSpecificationSchema | None
    effect: StateSpecificationSchema | None


StateSpecSchema = StateSpecificationSchema | SystemStateSpecificationSchema


# --- Partitions and edge cuts -------------------------------------------------


class PartSchema(msgspec.Struct, frozen=True, tag="part", omit_defaults=True):
    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class NullCutSchema(msgspec.Struct, frozen=True, tag="null_cut", omit_defaults=True):
    indices: tuple[int, ...]
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class DirectedBipartitionSchema(
    msgspec.Struct, frozen=True, tag="directed_bipartition", omit_defaults=True
):
    direction: DirectionSchema
    from_units: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    to_units: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    from_nodes: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    to_nodes: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class JointPartitionSchema(
    msgspec.Struct, frozen=True, tag="joint_partition", omit_defaults=True
):
    parts: tuple[PartSchema, ...]
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class JointBipartitionSchema(
    msgspec.Struct, frozen=True, tag="joint_bipartition", omit_defaults=True
):
    part0: PartSchema
    part1: PartSchema
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class JointTripartitionSchema(
    msgspec.Struct, frozen=True, tag="joint_tripartition", omit_defaults=True
):
    parts: tuple[PartSchema, ...]
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


JointPartitionSchemas = (
    JointPartitionSchema | JointBipartitionSchema | JointTripartitionSchema
)


class DirectedJointPartitionSchema(
    msgspec.Struct, frozen=True, tag="directed_joint_partition", omit_defaults=True
):
    direction: DirectionSchema
    partition: JointPartitionSchemas
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class EdgeCutSchema(msgspec.Struct, frozen=True, tag="edge_cut", omit_defaults=True):
    cut_matrix: bytes
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class TotalCutSchema(msgspec.Struct, frozen=True, tag="total_cut", omit_defaults=True):
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class DirectedSetPartitionSchema(
    msgspec.Struct, frozen=True, tag="directed_set_partition", omit_defaults=True
):
    cut_matrix: bytes
    set_partition: tuple[tuple[int, ...], ...]
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


# Any concrete partition / edge cut (the building-block Part is separate).
PartitionSchema = (
    NullCutSchema
    | DirectedBipartitionSchema
    | DirectedJointPartitionSchema
    | EdgeCutSchema
    | TotalCutSchema
    | DirectedSetPartitionSchema
    | JointPartitionSchema
    | JointBipartitionSchema
    | JointTripartitionSchema
)


# --- RIA and MICE -------------------------------------------------------------


class SpecifiedStateRefSchema(msgspec.Struct, frozen=True, tag="state_ref"):
    """A specification already stored in an earlier RIA or its state family."""

    ria: int
    tie: int | None = None


class TieTableSchema[Peer, Link](msgspec.Struct, frozen=True, omit_defaults=True):
    """Local references to ordered tie groups, with the owner at position zero.

    Each link row identifies the groups for one object. Its type fixes the
    number of groups and which of them may be absent for this result type.
    """

    peers: tuple[Peer, ...]
    groups: tuple[tuple[int, ...], ...]
    links: tuple[Link, ...]
    # System analyses expose some groups as lists and others as tuples.
    list_groups: tuple[int, ...] = ()


class PartitionOwnerSchema(msgspec.Struct, frozen=True, tag="partition_owner"):
    """Local row holding the first member of a symbolic partition family."""

    row: int


class AllJointPartitionsTiesSchema(
    msgspec.Struct, frozen=True, tag="symbolic_ties_all_joint", omit_defaults=True
):
    """Every partition in ``all_joint_partitions(mechanism, purview)`` is tied."""

    zero_loss: bool = True


class ComponentPreservingTiesSchema(
    msgspec.Struct, frozen=True, tag="symbolic_ties_components", omit_defaults=True
):
    """Partitions keeping every ``(mechanism_slice, purview_slice)`` component intact."""

    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    zero_loss: bool = True


SymbolicPartitionTiesSchema = (
    AllJointPartitionsTiesSchema | ComponentPreservingTiesSchema
)


class RIASchema(msgspec.Struct, frozen=True, tag="ria", omit_defaults=True):
    phi: PhiSchema
    direction: DirectionSchema
    mechanism: tuple[int, ...]
    mechanism_state: tuple[int, ...] | None
    purview: tuple[int, ...]
    partition: PartitionSchema
    repertoire: bytes | None
    partitioned_repertoire: bytes | None
    specified_state: StateSpecificationSchema | SpecifiedStateRefSchema | None
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    precision: int | None = None
    # A symbolic partition link names the winning row.
    ties: (
        TieTableSchema["RIASchema", tuple[int, int | PartitionOwnerSchema | None]] | None
    ) = None
    symbolic_partition_ties: SymbolicPartitionTiesSchema | None = None
    # Earlier layouts embedded only the first layer of each family.
    partition_tie_peers: tuple["RIASchema", ...] = ()
    state_tie_peers: tuple["RIASchema", ...] = ()
    partition_margin: PhiSchema | None = None
    signed_phi: PhiSchema | None = None
    selectivity: NumberSchema | None = None
    reasons: tuple[str, ...] | None = None
    signed_normalized_phi: NumberSchema | None = None
    current_state: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    # Field name written by 2.0.0rc1 to rc3; read on decode, never written.
    purview_state: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET


class MICESchema(msgspec.Struct, frozen=True, tag="mice", omit_defaults=True):
    # Peers reference a row in the owner's RIA table.
    ria: RIASchema | int
    purview_margin: PhiSchema | None = None
    # State, partition and purview groups.
    ties: (
        TieTableSchema[
            "MICEAnySchema",
            tuple[int | None, int | PartitionOwnerSchema | None, int | None],
        ]
        | None
    ) = None
    purview_tie_peers: tuple["MICEAnySchema", ...] | None = None
    # Whether the MICE is itself a member of its purview-tie tuple (a
    # state- or partition-tie MICE carries the winner's tuple without
    # being a member). Defaults True for payloads written before the field
    # existed.
    purview_tie_member: bool = True


class MICECauseSchema(MICESchema, frozen=True, tag="mice_cause"):
    pass


class MICEEffectSchema(MICESchema, frozen=True, tag="mice_effect"):
    pass


MICEAnySchema = MICESchema | MICECauseSchema | MICEEffectSchema


# --- Distinctions -------------------------------------------------------------


class DistinctionSchema(msgspec.Struct, frozen=True, tag="distinction"):
    mechanism: tuple[int, ...] | None
    cause: MICEAnySchema
    effect: MICEAnySchema


# IIT 3.0 terminology calls a distinction a "concept".
ConceptSchema = DistinctionSchema


# A standalone collection carries its own settings. A nested collection
# may refer to its enclosing SIA or structure. None always means unknown.
DistinctionsConfig = dict[str, Any] | Literal["parent"] | None


class DistinctionsSchema(
    msgspec.Struct, frozen=True, tag="distinctions", omit_defaults=True
):
    concepts: tuple[DistinctionSchema, ...]
    scope: "CESScopeSchema | None" = None
    config: DistinctionsConfig = None
    resolution_state: tuple[tuple[int, int, int], ...] | None = None
    system_fingerprint: str | None = None


class UnresolvedDistinctionsSchema(
    msgspec.Struct, frozen=True, tag="unresolved_distinctions", omit_defaults=True
):
    concepts: tuple[DistinctionSchema, ...]
    scope: "CESScopeSchema | None" = None
    config: DistinctionsConfig = None
    resolution_state: tuple[tuple[int, int, int], ...] | None = None
    system_fingerprint: str | None = None


class ResolvedDistinctionsSchema(
    msgspec.Struct, frozen=True, tag="resolved_distinctions", omit_defaults=True
):
    concepts: tuple[DistinctionSchema, ...]
    resolution_method: str | None = None
    composition: CompositionEvidence | None = None
    scope: "CESScopeSchema | None" = None
    config: DistinctionsConfig = None
    resolution_state: tuple[tuple[int, int, int], ...] | None = None
    system_fingerprint: str | None = None


DistinctionsAnySchema = (
    DistinctionsSchema | UnresolvedDistinctionsSchema | ResolvedDistinctionsSchema
)


# --- Provenance, excluded candidates, and SIAs --------------------------------


class ProvenanceSchema(msgspec.Struct, frozen=True, tag="provenance"):
    pyphi_version: str
    git_sha: str | None
    git_dirty: bool | None
    timestamp: str
    python_version: str
    numpy_version: str
    scipy_version: str
    platform: str
    wall_time: NumberSchema | None = None
    seed: int | None = None
    note: str | None = None
    estimator: dict | None = None


class MacroUnitSchema(msgspec.Struct, frozen=True, tag="macro_unit"):
    constituents: tuple["MacroUnitSchema | int", ...]
    update_grain: int
    mapping: tuple[int, ...]
    background_apportionment: tuple[int, ...] = ()


class ExcludedCandidateSchema(
    msgspec.Struct, frozen=True, tag="excluded_candidate", omit_defaults=True
):
    phi: NumberSchema | None
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    macro_units: tuple[MacroUnitSchema, ...] | None | msgspec.UnsetType = msgspec.UNSET
    units: tuple[MacroUnitSchema, ...] | None | msgspec.UnsetType = msgspec.UNSET
    ii_ceiling: NumberSchema | None = None
    gated: bool = False


class RunnerUpSchema(msgspec.Struct, frozen=True, tag="runner_up"):
    partition: PartitionSchema
    phi: PhiSchema
    normalized_phi: PhiSchema | None = None
    gap: NumberSchema | None = None


class IIT3SIASchema(msgspec.Struct, frozen=True, tag="iit3_sia", omit_defaults=True):
    phi: PhiSchema | None
    distinctions: DistinctionsAnySchema | None
    partitioned_distinctions: DistinctionsAnySchema | None
    partition: PartitionSchema | None
    current_state: tuple[int, ...] | None
    system_fingerprint: str | None = None
    search_domain: str | None = None
    unit_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    ties: TieTableSchema["IIT3SIASchema", tuple[int]] | None = None
    tie_peers: tuple["IIT3SIASchema", ...] = ()
    runner_up: RunnerUpSchema | None = None
    reasons: tuple[str, ...] | None = None
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


# Direction-keyed phi dict (e.g. intrinsic_differentiation) as ordered pairs.
DirectionPhiPairs = tuple[tuple[DirectionSchema, PhiSchema], ...]


class IIT4SIASchema(msgspec.Struct, frozen=True, tag="iit4_sia", omit_defaults=True):
    phi: PhiSchema
    partition: PartitionSchema
    normalized_phi: PhiSchema
    cause: RIASchema | None
    effect: RIASchema | None
    system_state: SystemStateSpecificationSchema | None
    current_state: tuple[int, ...] | None
    intrinsic_differentiation: DirectionPhiPairs | None
    reasons: tuple[str, ...] | None
    signed_phi: PhiSchema | None
    signed_normalized_phi: PhiSchema | None
    system_fingerprint: str | None = None
    search_domain: str | None = None
    unit_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None
    ties: TieTableSchema["IIT4SIASchema | NullIIT4SIASchema", tuple[int]] | None = None
    tie_peers: tuple["IIT4SIASchema", ...] = ()
    specified_state_certified: bool | None = None
    state_tie: StateTieEvidence | None = None
    partition_score: NumberSchema | None = None
    pre_specificity_phi: NumberSchema | None = None
    partition_margin: PhiSchema | None = None
    runner_up: RunnerUpSchema | None = None


class NullIIT4SIASchema(IIT4SIASchema, frozen=True, tag="null_iit4_sia"):
    pass


SIASchema = IIT3SIASchema | IIT4SIASchema | NullIIT4SIASchema


# --- Relations (standalone) ---------------------------------------------------

# A standalone relation embeds its member distinctions in full. Inside a
# CauseEffectStructure the distinctions are stored once and relations reference
# them by index (see the normalized CES schema below).


class RelationSchema(msgspec.Struct, frozen=True, tag="relation"):
    distinctions: tuple[DistinctionSchema, ...]


class ConcreteRelationsSchema(msgspec.Struct, frozen=True, tag="concrete_relations"):
    # Earlier standalone collections embedded a distinction for every use.
    relations: "ConcreteRelationsRefSchema | tuple[RelationSchema, ...]"
    distinctions: tuple[DistinctionSchema, ...] | None = None


class NullRelationsSchema(msgspec.Struct, frozen=True, tag="null_relations"):
    pass


class AnalyticalRelationsSchema(msgspec.Struct, frozen=True, tag="analytical_relations"):
    distinctions: DistinctionsAnySchema


RelationsSchema = (
    ConcreteRelationsSchema | NullRelationsSchema | AnalyticalRelationsSchema
)


# --- Normalized cause-effect structure ----------------------------------------

# Within a CES the distinctions are stored once in a table; each relation
# references its members by their index into that table, removing the dominant
# redundancy of embedding every distinction in every relation.


class RelationRefSchema(msgspec.Struct, frozen=True, tag="relation_ref"):
    distinction_indices: tuple[int, ...]


class ConcreteRelationsRefSchema(
    msgspec.Struct, frozen=True, tag="concrete_relations_ref"
):
    relations: tuple[RelationRefSchema, ...]


class NullRelationsRefSchema(msgspec.Struct, frozen=True, tag="null_relations_ref"):
    pass


class AnalyticalRelationsRefSchema(
    msgspec.Struct, frozen=True, tag="analytical_relations_ref"
):
    pass


RelationsRefSchema = (
    ConcreteRelationsRefSchema | NullRelationsRefSchema | AnalyticalRelationsRefSchema
)


class PrecomputedReadingsSchema(msgspec.Struct, frozen=True):
    """The reading method for a scope inherited from precomputed input."""

    resolution_method: str | None


class CESSchema(msgspec.Struct, frozen=True, tag="ces", omit_defaults=True):
    sia: SIASchema
    distinctions: DistinctionsAnySchema
    relations: RelationsRefSchema
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None
    scope: "CESScopeSchema | None" = None
    precomputed: PrecomputedReadingsSchema | None = None


class NullCESSchema(CESSchema, frozen=True, tag="null_ces"):
    pass


# --- Substrate, system, transition --------------------------------------------


StateSpaceSchema = tuple[tuple[int | str | float | bool, ...], ...]


class SubstrateSchema(msgspec.Struct, frozen=True, tag="substrate", omit_defaults=True):
    """Alphabet-general substrate encoding.

    One conditional factor array per unit plus the per-unit state space, so
    substrates with any alphabet sizes round-trip.
    """

    factors: tuple[bytes, ...]
    state_space: StateSpaceSchema
    cm: bytes
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    factors_trimmed: tuple[bool, ...] | None = None
    parents: tuple[tuple[int, ...], ...] | None = None


class SystemSchema(msgspec.Struct, frozen=True, tag="system", omit_defaults=True):
    substrate: SubstrateSchema
    state: tuple[int, ...]
    partition: PartitionSchema
    external_indices: tuple[int, ...]
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    background_conditioning: str | None = None
    background_state: tuple[int, ...] | None = None
    # Reachability at construction, separate from an explicit permanent pin.
    checked_conditioning: str | None = None


class TransitionSchema(msgspec.Struct, frozen=True, tag="transition"):
    substrate: SubstrateSchema
    before_state: tuple[int, ...]
    after_state: tuple[int, ...]
    cause_indices: tuple[int, ...]
    effect_indices: tuple[int, ...]
    partition: PartitionSchema
    noise_background: bool = False


class TransitionSystemSchema(msgspec.Struct, frozen=True, tag="transition_system"):
    substrate: SubstrateSchema
    before_state: tuple[int, ...]
    after_state: tuple[int, ...]
    cause_indices: tuple[int, ...]
    effect_indices: tuple[int, ...]
    direction: DirectionSchema
    partition: PartitionSchema
    noise_background: bool = False


# --- Actual causation ---------------------------------------------------------


class AcRIASchema(msgspec.Struct, frozen=True, tag="ac_ria", omit_defaults=True):
    # ``purview``, ``partition``, and the probabilities are None for the
    # null RIA of a reducible causal link.
    alpha: NumberSchema
    state: tuple[int, ...]
    direction: DirectionSchema
    mechanism: tuple[int, ...]
    purview: tuple[int, ...] | None
    partition: PartitionSchema | None
    # String form preserves positive values outside the normal float range.
    probability: float | str | None
    partitioned_probability: float | str | None
    ties: TieTableSchema["AcRIASchema", tuple[int | None]] | None = None
    partition_tie_peers: tuple["AcRIASchema", ...] = ()
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    reasons: tuple[str, ...] | None = None


class CausalLinkSchema(
    msgspec.Struct, frozen=True, tag="causal_link", omit_defaults=True
):
    ria: AcRIASchema
    extended_purview: tuple[tuple[int, ...], ...] | None
    purview_ties: tuple[int, ...] | None = None
    purview_tie_peers: tuple[AcRIASchema, ...] = ()


class AccountSchema(msgspec.Struct, frozen=True, tag="account"):
    causal_links: tuple[CausalLinkSchema, ...]


class DirectedAccountSchema(msgspec.Struct, frozen=True, tag="directed_account"):
    causal_links: tuple[CausalLinkSchema, ...]


AccountAnySchema = AccountSchema | DirectedAccountSchema


class AcSIASchema(msgspec.Struct, frozen=True, tag="ac_sia", omit_defaults=True):
    alpha: NumberSchema | None
    direction: DirectionSchema | None
    account: AccountAnySchema | None
    partitioned_account: AccountAnySchema | None
    partition: PartitionSchema | None
    before_state: tuple[int, ...] | None
    after_state: tuple[int, ...] | None
    size: int | None
    cause_indices: tuple[int, ...] | None
    effect_indices: tuple[int, ...] | None
    unit_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    reasons: tuple[str, ...] | None = None
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None
    # Partition and nexus groups.
    ties: TieTableSchema["AcSIASchema", tuple[int | None, int | None]] | None = None
    tie_peers: tuple["AcSIASchema", ...] = ()
    # None outside a nexus. An empty tuple denotes a unique maximum.
    nexus_tie_peers: tuple["AcSIASchema", ...] | None = None


# --- Complex (embeds a substrate, hence after the substrate schema) -----------


class AnalysisSchema(msgspec.Struct, frozen=True, tag="analysis"):
    system: "SystemSchema | MacroSystemSchema"
    # Files written by the 2.0.0 release candidates store an IIT 3.0
    # cause-effect structure as the bare distinction sequence; the decoder
    # wraps it.
    ces: "CESSchema | NullCESSchema | DistinctionsAnySchema"
    # Before v3 the SIA also appeared outside the structure.
    sia: SIASchema | msgspec.UnsetType = msgspec.UNSET


class ComplexSchema(msgspec.Struct, frozen=True, tag="complex", omit_defaults=True):
    sia: SIASchema
    substrate: SubstrateSchema
    is_maximal: bool
    excluded: tuple[ExcludedCandidateSchema, ...]
    macro_units: tuple[MacroUnitSchema, ...] | None | msgspec.UnsetType = msgspec.UNSET
    units: tuple[MacroUnitSchema, ...] | None | msgspec.UnsetType = msgspec.UNSET
    unit_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | None | msgspec.UnsetType = msgspec.UNSET


class ComplexesSchema(msgspec.Struct, frozen=True, tag="complexes"):
    complexes: tuple[ComplexSchema, ...]
    ties: tuple[tuple[ExcludedCandidateSchema, ...], ...] = ()


# --- Macro systems and the grain search ---------------------------------------


class MacroSystemSchema(
    msgspec.Struct, frozen=True, tag="macro_system", omit_defaults=True
):
    """A :class:`~pyphi.macro.system.MacroSystem`.

    Carries the System fields over the synthetic macro substrate plus the
    macro construction: the macro units, the micro universe and history, and
    the construction's cause TPM (stored as factors like a substrate, since it
    is not derivable from the macro substrate).
    """

    substrate: SubstrateSchema
    state: tuple[int, ...]
    partition: PartitionSchema
    external_indices: tuple[int, ...]
    micro_substrate: SubstrateSchema
    micro_history: tuple[tuple[int, ...], ...]
    cause_factors: tuple[bytes, ...]
    cause_factors_trimmed: tuple[bool, ...]
    cause_state_space: StateSpaceSchema
    unit_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    node_indices: tuple[int, ...] | msgspec.UnsetType = msgspec.UNSET
    macro_units: tuple[MacroUnitSchema, ...] | msgspec.UnsetType = msgspec.UNSET
    units: tuple[MacroUnitSchema, ...] | msgspec.UnsetType = msgspec.UNSET
    background_conditioning: str | None = None
    background_state: tuple[int, ...] | None = None


class EvaluationRecordSchema(msgspec.Struct, frozen=True, tag="evaluation_record"):
    system: MacroSystemSchema
    phi: NumberSchema | None
    ii_ceiling: NumberSchema | None = None
    gated: bool = False


class ComplexesResultSchema(msgspec.Struct, frozen=True, tag="complexes_result"):
    complexes: tuple[ComplexSchema, ...]
    records: tuple[EvaluationRecordSchema, ...]
    ties: tuple[tuple[MacroSystemSchema, ...], ...]


# --- Estimation-layer posteriors ----------------------------------------------


class CoverageReportSchema(msgspec.Struct, frozen=True, tag="coverage_report"):
    counts: bytes
    n_units: int
    # Number of states of each unit; ``None`` when every unit is binary.
    alphabet: tuple[int, ...] | None = None


class SubstratePosteriorSchema(
    msgspec.Struct, frozen=True, tag="substrate_posterior", omit_defaults=True
):
    # An all-binary posterior is held as ``alpha_on`` and ``alpha_off``; any
    # other as ``alpha``, one array of Dirichlet parameters per unit.
    alpha_on: bytes | None
    alpha_off: bytes | None
    regime: str
    prior: NumberSchema
    coverage: CoverageReportSchema
    provenance: ProvenanceSchema
    unit_labels: tuple[str, ...] | None | msgspec.UnsetType = msgspec.UNSET
    node_labels: tuple[str, ...] | None | msgspec.UnsetType = msgspec.UNSET
    alpha: tuple[bytes, ...] | None | msgspec.UnsetType = msgspec.UNSET


class PhiPosteriorSchema(msgspec.Struct, frozen=True, tag="phi_posterior"):
    samples: bytes
    complex_samples: tuple[tuple[int, ...], ...]
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    seed: int
    regime: str
    coverage: CoverageReportSchema
    provenance: ProvenanceSchema
    screen_margin: NumberSchema | None = None
    screened: bool = False
    reference_margins: dict[str, NumberSchema | None] | None = None
    complex_phi_samples: bytes | None = None
    reference_complex: tuple[int, ...] | None = None
    mean_margins: dict[str, NumberSchema | None] | None = None
    config: dict[str, Any] | None = None


# --- Batch-run results --------------------------------------------------------


class DataFrameSchema(msgspec.Struct, frozen=True, tag="dataframe"):
    """A pandas DataFrame as embedded parquet.

    ``index_columns`` names the index levels reset to columns before the
    parquet write; ``tuple_columns`` names the object columns whose non-null
    cells are restored as tuples on decode (parquet represents them as
    lists).
    """

    parquet: bytes
    index_columns: tuple[str, ...] = ()
    tuple_columns: tuple[str, ...] = ()


class SweepResultSchema(msgspec.Struct, frozen=True, tag="sweep_result"):
    df: DataFrameSchema
    results: tuple["Value | None", ...]
    skipped: tuple[tuple["str | int", str, tuple[int, ...], tuple[int, ...]], ...]
    provenance: ProvenanceSchema | None = None


class TrajectoryAnalysisSchema(msgspec.Struct, frozen=True, tag="trajectory_analysis"):
    states: tuple[tuple[int, ...], ...]
    unique_states: tuple[tuple[int, ...], ...]
    unique_results: tuple["Value | None", ...]
    skipped: tuple[tuple[int, ...], ...]
    df: DataFrameSchema
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class LandscapeSectionSchema(msgspec.Struct, frozen=True, tag="landscape_section"):
    df: DataFrameSchema
    sias: tuple["Schema", ...]
    skipped: tuple[NumberSchema, ...]
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class PerturbationSchema(msgspec.Struct, frozen=True, tag="perturbation"):
    """A :func:`~pyphi.perturb` outcome.

    Earlier versions used None to denote an unavailable (NaN) derivative
    or margin.
    """

    theta: NumberSchema
    h: NumberSchema
    quantity: str
    value: NumberSchema | None
    derivative: NumberSchema | None
    left_derivative: NumberSchema | None
    right_derivative: NumberSchema | None
    margins: dict[str, NumberSchema | None]
    margin_derivatives: dict[str, NumberSchema | None]
    same_regime: bool
    sias: tuple["Schema", ...]
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class CampaignMissingSchema(msgspec.Struct, frozen=True, tag="campaign_missing"):
    """An unavailable result in a partial map."""


class CampaignScalarSchema(msgspec.Struct, frozen=True, tag="campaign_scalar"):
    """A scalar wrapped by the format 2 campaign writer."""

    value: bool | int | float | str


class CampaignBytesSchema(msgspec.Struct, frozen=True, tag="campaign_bytes"):
    """Raw bytes carried by a campaign map or callable."""

    data: bytes


class CampaignSpecialFloatSchema(
    msgspec.Struct, frozen=True, tag="campaign_special_float"
):
    """Non-finite float (``nan``, ``inf``, ``-inf``) for JSON-safe round-trips."""

    kind: Literal["nan", "inf", "-inf"]


class CampaignArraySchema(msgspec.Struct, frozen=True, tag="campaign_array"):
    """NumPy ndarray carried by a campaign map or callable."""

    data: bytes


class CampaignTupleSchema(msgspec.Struct, frozen=True, tag="campaign_tuple"):
    """A tuple wrapped by the format 2 campaign writer."""

    items: "tuple[Schema | None, ...]"


class CampaignListSchema(msgspec.Struct, frozen=True, tag="campaign_list"):
    """A list wrapped by the format 2 campaign writer."""

    items: "tuple[Schema | None, ...]"


class CampaignDictSchema(msgspec.Struct, frozen=True, tag="campaign_dict"):
    """Mapping of arbitrary campaign payloads (key/value pairs)."""

    items: "tuple[tuple[Value | None, Value | None], ...]"


class MapSharedPayloadSchema(msgspec.Struct, frozen=True, tag="campaign_shared_payload"):
    """Shared keyword arguments serialized once for a map campaign."""

    kwargs: CampaignDictSchema


class RunnerCandidateSchema(
    msgspec.Struct, frozen=True, tag="campaign_runner_candidate"
):
    """Compact candidate retained by an SIA stride for exact runner-up merging."""

    index: int
    phi: NumberSchema
    normalized_phi: NumberSchema
    partition: "Schema"


class StrideSummarySchema(msgspec.Struct, frozen=True, tag="campaign_stride_summary"):
    """Compact O(1) cross-stride merge metadata for one partition sweep."""

    stride: tuple[int, int]
    partition_count: int
    evaluated_count: int
    tie_indices: tuple[int, ...] = ()
    extra_candidates: "tuple[tuple[int, Schema], ...]" = ()
    min_scores: tuple[tuple[int, NumberSchema], ...] = ()
    all_scores_present: bool = True
    stop_index: int | None = None
    runner_candidates: tuple[RunnerCandidateSchema, ...] = ()
    scheme: str = ""
    pin_key: str | None = None
    pair_key: tuple[tuple[int, ...] | None, tuple[int, ...] | None] | None = None
    short_circuit: bool = False
    whole_sia: bool = False
    winner_tie_index: int | None = None


class AxisScopeSchema(msgspec.Struct, frozen=True, tag="axis_scope"):
    explicit: tuple[tuple[int | str, ...], ...] | None
    min_order: int | None
    max_order: int | None
    containing: tuple[int | str, ...] | None
    within: tuple[int | str, ...] | None


class CESScopeSchema(msgspec.Struct, frozen=True, tag="ces_scope"):
    mechanisms: AxisScopeSchema
    cause_purviews: AxisScopeSchema
    effect_purviews: AxisScopeSchema
    max_purview_order_by_mechanism_order: tuple[tuple[int, int], ...] | None = None


class CampaignTaskSchema(msgspec.Struct, frozen=True, tag="campaign_task"):
    task_id: int
    kind: str
    compute: "str | None"
    compute_ref: "str | None"
    config_overrides: dict[str, Any]
    cells: tuple[tuple["str | int", str | None, tuple[int, ...], tuple[int, ...]], ...]
    skip_uncomputable: bool
    scope: CESScopeSchema | None = None
    congruent: bool = True


class MapTaskSchema(msgspec.Struct, frozen=True, tag="campaign_map_task"):
    task_id: int
    kind: str
    fn_ref: str
    config_overrides: dict[str, Any]
    item_indices: tuple[int, ...]
    items: "tuple[Value | None, ...]"
    has_shared: bool = False


class CellOutputSchema(msgspec.Struct, frozen=True, tag="campaign_cell_output"):
    status: str
    result: "Value | None" = None
    traceback: "str | None" = None
    summary: StrideSummarySchema | None = None


class CampaignTaskOutputSchema(msgspec.Struct, frozen=True, tag="campaign_task_output"):
    task_id: int
    pyphi_version: str
    entries: tuple[CellOutputSchema, ...]
    metrics: dict[str, Any] | None = None


class MechanismsShardSpecSchema(
    msgspec.Struct, frozen=True, tag="shard_spec_mechanisms"
):
    mechanisms: tuple[tuple[int, ...], ...]
    units: NumberSchema = 0.0
    memory_bytes: int = 0


class PurviewRangeShardSpecSchema(
    msgspec.Struct, frozen=True, tag="shard_spec_purview_range"
):
    mechanism: tuple[int, ...]
    direction: str
    purviews: tuple[tuple[int, ...], ...]
    units: NumberSchema = 0.0
    memory_bytes: int = 0


class PartitionStrideShardSpecSchema(
    msgspec.Struct, frozen=True, tag="shard_spec_partition_stride"
):
    mechanism: tuple[int, ...]
    direction: str
    purview: tuple[int, ...]
    stride: tuple[int, int]
    units: NumberSchema = 0.0
    memory_bytes: int = 0


class SIAShardSpecSchema(msgspec.Struct, frozen=True, tag="shard_spec_sia"):
    mode: str = "stride"
    stride: tuple[int, int] | None = None
    units: NumberSchema = 0.0
    memory_bytes: int = 0


CESShardSpecSchema = (
    MechanismsShardSpecSchema
    | PurviewRangeShardSpecSchema
    | PartitionStrideShardSpecSchema
)
ShardSpecSchema = CESShardSpecSchema | SIAShardSpecSchema


class CESShardTaskSchema(msgspec.Struct, frozen=True, tag="campaign_ces_task"):
    task_id: int
    kind: str
    substrate_label: "str | int"
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    scope: CESScopeSchema
    config_overrides: dict[str, Any]
    formalism: str | None
    spec: CESShardSpecSchema
    ordering: "str | None" = None


class SIAShardTaskSchema(msgspec.Struct, frozen=True, tag="campaign_sia_task"):
    task_id: int
    kind: str
    substrate_label: "str | int"
    state: tuple[int, ...]
    subset: tuple[int, ...] | None
    config_overrides: dict[str, Any]
    formalism: str | None
    mode: str = "stride"
    stride: tuple[int, int] | None = None


class OptimizationResultSchema(msgspec.Struct, frozen=True, tag="optimization_result"):
    """An :func:`~pyphi.optimize` outcome.

    Earlier versions used None for the NaN objective of a run with no
    reachable candidate.
    """

    best_params: bytes
    best_objective: NumberSchema | None
    best_substrate: SubstrateSchema
    best_sia: SIASchema | None
    trajectory: DataFrameSchema
    bounds: tuple[tuple[NumberSchema, NumberSchema], ...]
    seed: int
    settings: dict[str, Any]
    config_snapshot: dict[str, Any]
    n_evaluations: int
    n_unreachable: int
    # Always written; absent only from files saved by 2.0.0rc1 to rc3, which
    # use the field names below instead.
    goal: str | msgspec.UnsetType = msgspec.UNSET
    quantity_name: str | msgspec.UnsetType = msgspec.UNSET
    # Field names written by 2.0.0rc1 to rc3; read on decode, never written.
    direction: str | msgspec.UnsetType = msgspec.UNSET
    objective_name: str | msgspec.UnsetType = msgspec.UNSET
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class TriggeringCoefficientSchema(
    msgspec.Struct, frozen=True, tag="triggering_coefficient"
):
    value: NumberSchema
    connectedness: NumberSchema
    p: NumberSchema
    q: NumberSchema


class TriggeredTPMSchema(
    msgspec.Struct, frozen=True, tag="triggered_tpm", omit_defaults=True
):
    array: bytes
    sensory_indices: tuple[int, ...]
    system_indices: tuple[int, ...]
    unit_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET
    node_labels: UnitLabelsField | msgspec.UnsetType = msgspec.UNSET


class PerceptionSchema(msgspec.Struct, frozen=True, tag="perception"):
    ces: CESSchema | NullCESSchema
    triggered_tpm: TriggeredTPMSchema
    stimulus: tuple[int, ...]


class DifferentiationSchema(msgspec.Struct, frozen=True, tag="differentiation"):
    perceptions: tuple[PerceptionSchema, ...]


class MatchingResultSchema(
    msgspec.Struct, frozen=True, tag="matching_result", omit_defaults=True
):
    value: NumberSchema
    seed: int
    n_trials: int
    k: int
    world_differentiation: tuple[NumberSchema, ...]
    noise_differentiation: tuple[NumberSchema, ...]
    window_length: int | None = None
    gap_by_length: tuple[tuple[int, NumberSchema], ...] | None = None
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class ExactMatchingResultSchema(
    msgspec.Struct, frozen=True, tag="exact_matching_result", omit_defaults=True
):
    value: NumberSchema
    k: int
    world_differentiation: NumberSchema
    noise_differentiation: NumberSchema
    window_length: int | None = None
    gap_by_length: tuple[tuple[int, NumberSchema], ...] | None = None
    config: dict[str, Any] | None = None
    provenance: ProvenanceSchema | None = None


class PerceptualSystemSchema(msgspec.Struct, frozen=True, tag="perceptual_system"):
    substrate: SubstrateSchema
    system_indices: tuple[int, ...]
    sensory_indices: tuple[int, ...]


class MatchingAnalysisSchema(msgspec.Struct, frozen=True, tag="matching_analysis"):
    perceptions: tuple[tuple[tuple[int, ...], PerceptionSchema], ...]
    world_distribution: tuple[tuple[tuple[int, ...], NumberSchema], ...]


class SequenceSchema(msgspec.Struct, frozen=True, tag="sequence"):
    """A tuple or list of results, including scalar or missing values."""

    items: "tuple[Value | None, ...]"
    is_list: bool = False


# The tagged union grows one member per serializable type.
Schema = (
    DirectionSchema
    | NonFiniteSchema
    | DistanceResultSchema
    | UnitLabelsSchema
    | NodeLabelsSchema
    | StateSpecificationSchema
    | SystemStateSpecificationSchema
    | PartSchema
    | NullCutSchema
    | DirectedBipartitionSchema
    | DirectedJointPartitionSchema
    | EdgeCutSchema
    | TotalCutSchema
    | DirectedSetPartitionSchema
    | JointPartitionSchema
    | JointBipartitionSchema
    | JointTripartitionSchema
    | RIASchema
    | MICESchema
    | MICECauseSchema
    | MICEEffectSchema
    | DistinctionSchema
    | DistinctionsSchema
    | UnresolvedDistinctionsSchema
    | ResolvedDistinctionsSchema
    | ProvenanceSchema
    | RunnerUpSchema
    | ExcludedCandidateSchema
    | MacroUnitSchema
    | IIT3SIASchema
    | IIT4SIASchema
    | NullIIT4SIASchema
    | RelationSchema
    | ConcreteRelationsSchema
    | NullRelationsSchema
    | AnalyticalRelationsSchema
    | CESSchema
    | NullCESSchema
    | SubstrateSchema
    | SystemSchema
    | TransitionSchema
    | TransitionSystemSchema
    | AcRIASchema
    | CausalLinkSchema
    | AccountSchema
    | DirectedAccountSchema
    | AcSIASchema
    | ComplexSchema
    | ComplexesSchema
    | MacroSystemSchema
    | EvaluationRecordSchema
    | ComplexesResultSchema
    | AnalysisSchema
    | CoverageReportSchema
    | SubstratePosteriorSchema
    | PhiPosteriorSchema
    | DataFrameSchema
    | SweepResultSchema
    | TrajectoryAnalysisSchema
    | LandscapeSectionSchema
    | PerturbationSchema
    | OptimizationResultSchema
    | TriggeringCoefficientSchema
    | TriggeredTPMSchema
    | PerceptionSchema
    | DifferentiationSchema
    | MatchingResultSchema
    | ExactMatchingResultSchema
    | PerceptualSystemSchema
    | MatchingAnalysisSchema
    | CampaignMissingSchema
    | CampaignScalarSchema
    | CampaignBytesSchema
    | CampaignSpecialFloatSchema
    | CampaignArraySchema
    | CampaignTupleSchema
    | CampaignListSchema
    | CampaignDictSchema
    | MapSharedPayloadSchema
    | RunnerCandidateSchema
    | StrideSummarySchema
    | CampaignTaskSchema
    | MapTaskSchema
    | CellOutputSchema
    | CampaignTaskOutputSchema
    | AxisScopeSchema
    | CESScopeSchema
    | MechanismsShardSpecSchema
    | PurviewRangeShardSpecSchema
    | PartitionStrideShardSpecSchema
    | SIAShardSpecSchema
    | CESShardTaskSchema
    | SIAShardTaskSchema
    | SequenceSchema
)

Value = Schema | float | int | bool | str
